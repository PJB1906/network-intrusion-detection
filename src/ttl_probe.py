"""TTL shortcut probe (EXPLORATORY, NOT pre-registered; added 2026-12-16).

Two checks behind the working title "Explainable Analysis Exposes Shortcut Learning in Hybrid Deep-Learning Intrusion
Detectors". Read-only with respect to every existing result: outputs go to experiments/ttl_probe/ only.

Check 1 (attribution, no computation): reads the group-Shapley attribution saved by src/train.py (attribution(),
P(attack), in-period flows, 3 benign backgrounds) in experiments/results_v5/clean_temporal/<model>/seed{0..4}/
metrics.json, the negative-control run clean_temporal_negctl, and the February-novel / in-period macro-F1 of the
artifact ladder (L0 = clean_temporal, L1 = temporal_L1_no_ttl, L2 = temporal_L2_no_ttl_sep, size-matched random-drop
controls temporal_ctrl_rand2 / rand5).
    -> experiments/ttl_probe/attribution_summary.json

Check 2 (test-time TTL perturbation of the SAVED clean_temporal models, seeds 0-4; no retraining):
  RAW (MIN_TTL, MAX_TTL) are recovered from the store's sign-log1p encoding (store.py: slog = sign(v) log1p|v| in
  float64, cast to float32; raw = rint(expm1(slog)), verified to re-encode bit-exactly), perturbed, re-encoded with the
  same formula, and only then passed through each model's own frozen transform (data.apply_frozen_transform: train-
  fitted median imputation + standardisation + top-20 selection, split cache data/processed/splits_v5/).
  Perturbations (TTL value 0 = no IP TTL observed is left unchanged by shifts and swaps):
    shift_{d}      d in {-8,-4,-2,-1,+1,+2,+4,+8}, clip to [1, 255]        (different path length)
    resample_benign each flow's (MIN_TTL, MAX_TTL) pair replaced by a pair drawn uniformly from the BENIGN January
                   TRAINING flows of the same seed (numpy default_rng(RESAMPLE_RNG + 1000*seed + part offset); the
                   same draws for every model)                              (TTL information removed at test time)
    os_64_128      initial-TTL family swap 64 <-> 128 keeping hops: v in [33,64] -> v+64, v in [65,128] -> v-64
    os_32_64       initial-TTL family swap 32 <-> 64 keeping hops: v in [1,32] -> v+32, v in [33,64] -> v-32
                   (added because benign UNSW traffic sits in the 32 family, see README)
  Metrics on February-novel (primary) and in-period (reference): Menon-adjusted argmax with the saved tau and the
  saved training priors -> macro-F1 over supported classes (metrics.mc_metrics); binary decisions on the attack
  log-odds at the saved frozen VALIDATION thresholds (rules max_ba, fpr_0.001, fpr_0.0001) as the EXPECTED value of the
  randomised rule (1[s > t] + gamma 1[s == t]) -> DR, benign FPR, DR per attack initial-TTL family; AUROC.
  Sanity: unperturbed scores are re-computed from the saved models and compared with the saved metrics.json (macro-F1,
  confusion counts with the original rng replay, AUROC) and the saved per-row scores (outputs.npz).
    -> experiments/ttl_probe/perturbation.json
Runs on CPU only (CUDA_VISIBLE_DEVICES=""), BelowNormal priority, chunked inference.
Usage:  python -m src.ttl_probe --check 1
        python -m src.ttl_probe --check 2 [--seeds 0 1] [--models xgboost ...] [--smoke 20000]
"""
from __future__ import annotations
import os
DEVICE = os.environ.get("TTL_PROBE_DEVICE", "cpu")           # "cuda" ONLY for the post-Stage-C DL follow-up
if DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""                  # CPU only: never touch the GPU (Stage C is running)
import argparse, ctypes, json, pathlib, platform, subprocess, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results_v5"
OUT = ROOT / "experiments" / "ttl_probe"
SEEDS = (0, 1, 2, 3, 4)
HYBRIDS = ["cnn_lstm_blocks_halbouni2022", "cnn_bilstm_bensaid2023", "cnn_lstm_du2023", "dlnid_fu2022",
           "inception_akgun2022", "tree_cnn_arya2025"]
DL_MODELS = HYBRIDS + ["mlp_tuned"]
TREE_MODELS = ["xgboost", "lightgbm", "random_forest", "shallow_tree"]
PROBE_MODELS = DL_MODELS + ["xgboost", "lightgbm", "random_forest", "logistic_regression"]
FAMILY = {**{m: "DL" for m in DL_MODELS}, **{m: "tree" for m in TREE_MODELS}, "logistic_regression": "LR"}
LADDER = {"L0": "clean_temporal", "L1_no_ttl": "temporal_L1_no_ttl", "L2_no_ttl_sep": "temporal_L2_no_ttl_sep",
          "ctrl_rand2": "temporal_ctrl_rand2", "ctrl_rand5": "temporal_ctrl_rand5"}
SHIFTS = (-8, -4, -2, -1, 1, 2, 4, 8)
RESAMPLE_RNG = 424_242
RUN_SUFFIX = ""          # "@<tag>" to probe tagged re-runs (e.g. the held-out confirmatory seeds 5-9); set by --run-tag
RULES = ("max_ba", "fpr_0.001", "fpr_0.0001")
N_THREADS = 6
CHUNK = 65_536                 # rows per chunk for trees / transforms
DL_CHUNK = 8_192               # rows per DL forward pass (keeps conv/LSTM activations ~100 MB)


# ======================================================================================== process hygiene
def lower_priority():
    """src/__init__.py raises every project interpreter to High; this probe must run BelowNormal."""
    if os.name == "nt":
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        k.GetPriorityClass.argtypes = (ctypes.c_void_p,)
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)          # BELOW_NORMAL_PRIORITY_CLASS
        return hex(k.GetPriorityClass(k.GetCurrentProcess()))
    os.nice(5)
    return "nice+5"


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def peak_mem_gb():
    """(peak working set, peak private commit) of this process in GB (Windows), else ru_maxrss."""
    if os.name == "nt":
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype = ctypes.c_void_p
        c = _PMC()
        c.cb = ctypes.sizeof(_PMC)
        ctypes.WinDLL("psapi").GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(c), c.cb)
        return round(c.PeakWorkingSetSize / 1e9, 3), round(c.PeakPagefileUsage / 1e9, 3)
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 3), None


def env_info():
    import scipy, sklearn, xgboost, lightgbm, torch
    git = None
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=10).stdout.strip() or None
    except Exception:
        pass
    return dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__, xgboost=xgboost.__version__,
                lightgbm=lightgbm.__version__, torch=torch.__version__, torch_threads=torch.get_num_threads(),
                flush_denormal=True, probe_device=DEVICE,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), git_commit=git)


def _jd(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o.item() if hasattr(o, "item") else str(o)


def save_json(obj, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_jd)
    os.replace(tmp, path)


def msd(v):
    """mean and sample sd (ddof=1) over a list; None entries dropped."""
    v = [float(x) for x in v if x is not None]
    if not v:
        return dict(mean=None, sd=None, n=0)
    return dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v))


# ======================================================================================== check 1
def _metrics(protocol, model, seed):
    f = RES / protocol / model / f"seed{seed}" / "metrics.json"
    return json.load(open(f)) if f.exists() else None


def check1():
    t0 = time.time()
    base = RES / "clean_temporal"
    models = sorted(p.name for p in base.iterdir() if p.is_dir())
    per_model, sources = {}, []
    for model in models:
        rows = []
        for s in SEEDS:
            m = _metrics("clean_temporal", model, s)
            a = (m or {}).get("metrics", {}).get("attribution")
            if not a or "share_attack_mean" not in a:
                continue
            rows.append(dict(seed=s, shares=a["share_attack_mean"], sd_bg=a.get("share_attack_sd_backgrounds"),
                             groups=a["groups"]))
            sources.append(f"experiments/results_v5/clean_temporal/{model}/seed{s}/metrics.json")
        if not rows:
            continue
        groups = sorted({g for r in rows for g in r["shares"]})
        per_model[model] = dict(
            family=FAMILY.get(model, "DL-component/ablation"), n_seeds=len(rows), seeds=[r["seed"] for r in rows],
            group_members=rows[0]["groups"],
            share={g: msd([r["shares"].get(g) for r in rows]) for g in groups},
            per_seed={r["seed"]: r["shares"] for r in rows})
    # family means: mean over models of the per-model seed means; sd across models
    fam = {}
    for name, members in (("DL (6 hybrids + mlp_tuned)", DL_MODELS), ("hybrids only", HYBRIDS),
                          ("tree (xgboost, lightgbm, random_forest, shallow_tree)", TREE_MODELS),
                          ("tree boosted (xgboost, lightgbm)", ["xgboost", "lightgbm"]),
                          ("LR", ["logistic_regression"])):
        have = [m for m in members if m in per_model]
        fam[name] = dict(models=have, **{g: msd([per_model[m]["share"].get(g, {}).get("mean") for m in have])
                                         for g in ("ttl", "sep", "behavioural")})
        pooled = {g: msd([per_model[m]["per_seed"][s].get(g) for m in have for s in per_model[m]["per_seed"]])
                  for g in ("ttl", "sep", "behavioural")}
        fam[name]["pooled_model_x_seed"] = pooled
    # negative control (permuted MIN_TTL copy as an extra input)
    neg = {}
    for p in sorted((RES / "clean_temporal_negctl").iterdir()):
        rows = [(_metrics("clean_temporal_negctl", p.name, s) or {}).get("metrics", {}).get("attribution") for s in SEEDS]
        rows = [r for r in rows if r and "share_attack_mean" in r]
        if rows:
            gs = sorted({g for r in rows for g in r["share_attack_mean"]})
            neg[p.name] = dict(n_seeds=len(rows), share={g: msd([r["share_attack_mean"].get(g) for r in rows])
                                                         for g in gs})
    # ladder: February-novel (test) and in-period macro-F1 (Menon-adjusted, supported classes)
    ladder = {}
    lmodels = sorted({p.name for proto in LADDER.values() if (RES / proto).exists()
                      for p in (RES / proto).iterdir() if p.is_dir()})
    for model in lmodels:
        rec = {}
        for rung, proto in LADDER.items():
            ms = {s: _metrics(proto, model, s) for s in SEEDS}
            ms = {s: m for s, m in ms.items() if m and "adj" in m.get("metrics", {}).get("test", {})}
            if not ms:
                continue
            ttl_in = sorted({f for m in ms.values() for f in m["data"]["features"] if f in ("MIN_TTL", "MAX_TTL")})
            rec[rung] = dict(protocol=proto, seeds=sorted(ms), ttl_inputs=ttl_in,
                             feb_novel_mf1={s: m["metrics"]["test"]["adj"]["macro_f1_supported"] for s, m in ms.items()},
                             inperiod_mf1={s: m["metrics"]["inperiod"]["adj"]["macro_f1_supported"]
                                           for s, m in ms.items()},
                             feb_novel_dr_fpr1e3={s: m["metrics"]["test"]["bin"]["fpr_0.001"]["dr"] for s, m in ms.items()},
                             feb_novel_fpr_fpr1e3={s: m["metrics"]["test"]["bin"]["fpr_0.001"]["fpr"]
                                                   for s, m in ms.items()})
            for k in ("feb_novel_mf1", "inperiod_mf1", "feb_novel_dr_fpr1e3", "feb_novel_fpr_fpr1e3"):
                rec[rung][k + "_summary"] = msd(list(rec[rung][k].values()))
            a = [m["metrics"].get("attribution", {}).get("share_attack_mean") for m in ms.values()]
            a = [x for x in a if x]
            if a:
                rec[rung]["attribution_share"] = {g: msd([x.get(g) for x in a]) for g in sorted({g for x in a for g in x})}
        if "L0" in rec:
            for rung in [r for r in rec if r != "L0"]:
                common = sorted(set(rec["L0"]["seeds"]) & set(rec[rung]["seeds"]))
                rec[rung]["delta_vs_L0_feb_novel_mf1_paired"] = msd(
                    [rec[rung]["feb_novel_mf1"][s] - rec["L0"]["feb_novel_mf1"][s] for s in common])
        ladder[model] = dict(family=FAMILY.get(model, "other"), rungs=rec)
    lad_fam = {}
    for name, members in (("DL (6 hybrids + mlp_tuned)", DL_MODELS), ("hybrids only", HYBRIDS),
                          ("tree (xgboost, lightgbm, random_forest, shallow_tree)", TREE_MODELS),
                          ("LR", ["logistic_regression"])):
        lad_fam[name] = {rung: msd([ladder[m]["rungs"][rung]["feb_novel_mf1_summary"]["mean"] for m in members
                                    if m in ladder and rung in ladder[m]["rungs"]]) for rung in LADDER}
    out = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"), status="EXPLORATORY summary of saved results (no new training)",
        attribution_definition=("exact group-level interventional Shapley of P(attack) (train.group_shapley); "
                                "explained flows: 250 benign + 250 attack in-period (January held-out) flows; "
                                "backgrounds: 3 x 200 benign training flows; share = sum |phi_g| over attack flows / "
                                "sum over all groups (train.attribution: share_attack_mean = mean over backgrounds). "
                                "Here: mean and sample sd (ddof=1) of that share over seeds 0-4."),
        identifiers_note=("identifier group is absent: clean_temporal drops identifiers from the inputs (drop_ids=True), "
                          "so no identifier share exists for these models"),
        negctl_note="clean_temporal_negctl adds a randomly permuted copy of MIN_TTL (carries no label information)",
        family_aggregation="mean over models of the per-model seed means, sd across models; also pooled model x seed",
        ladder_definition=("macro-F1 over supported classes after the validation-fitted Menon logit adjustment "
                           "(metrics.test.adj.macro_f1_supported = February-novel; metrics.inperiod.adj = in-period); "
                           "L1 = L0 inputs minus MIN_TTL/MAX_TTL with the feature set otherwise FIXED; ctrl_rand2 = L0 "
                           "minus 2 random behavioural features (size-matched control for L1)"),
        per_model=per_model, family=fam, negative_control=neg, ladder=ladder, ladder_family=lad_fam,
        n_source_files=len(sources), seconds=round(time.time() - t0, 1))
    save_json(out, OUT / "attribution_summary.json")
    print_check1(out)
    return out


def print_check1(o):
    print("\n=== Check 1: group-Shapley share of P(attack) (clean_temporal, seeds 0-4), mean +- sd ===")
    print(f"{'model':32s} {'fam':6s} {'n':>2s} {'TTL':>15s} {'separators':>15s} {'behavioural':>15s}")
    f = lambda d: f"{d['mean']:.3f} +- {d['sd']:.3f}" if d and d.get("mean") is not None else "-"
    for m, r in o["per_model"].items():
        print(f"{m:32s} {r['family'][:6]:6s} {r['n_seeds']:>2d} {f(r['share'].get('ttl')):>15s} "
              f"{f(r['share'].get('sep')):>15s} {f(r['share'].get('behavioural')):>15s}")
    for n, r in o["family"].items():
        print(f"  FAMILY {n:50s} TTL {f(r['ttl'])}  sep {f(r['sep'])}  beh {f(r['behavioural'])}")
    for m, r in o["negative_control"].items():
        print(f"  NEGCTL {m:28s} " + "  ".join(f"{g} {f(v)}" for g, v in r["share"].items()))
    print("\n--- ladder: February-novel macro-F1 (adj, supported) mean +- sd ---")
    for m, r in o["ladder"].items():
        print(f"{m:32s} " + "  ".join(f"{rung} {f(v['feb_novel_mf1_summary'])}" for rung, v in r["rungs"].items()))


# ======================================================================================== check 2: data
def ttl_family(v):
    """initial-TTL family of an observed TTL value: 0 -> 0 (none), 1-32 -> 32, 33-64 -> 64, 65-128 -> 128, else 255."""
    v = np.asarray(v)
    return np.select([v <= 0, v <= 32, v <= 64, v <= 128], [0, 32, 64, 128], 255).astype(np.int64)


def slog(v):
    """store.py encoding: sign-log1p in float64, cast to float32."""
    v = np.asarray(v, np.float64)
    return (np.sign(v) * np.log1p(np.abs(v))).astype(np.float32)


def unslog_int(s):
    s = np.asarray(s, np.float64)
    return np.rint(np.expm1(np.abs(s)) * np.sign(s))


def _swap(v, a, b):
    """initial-TTL family swap a <-> b keeping hops (a < b, consecutive families)."""
    f = ttl_family(v)
    out = v.copy()
    out[f == a] = v[f == a] + (b - a)
    out[f == b] = v[f == b] - (b - a)
    return np.clip(out, 0, 255)


def perturbations():
    P = {"none": None}
    for d in SHIFTS:
        P[f"shift_{d:+d}"] = ("shift", d)
    P["resample_benign"] = ("resample", None)
    P["os_64_128"] = ("swap", (64, 128))
    P["os_32_64"] = ("swap", (32, 64))
    return P


def perturb(kind, mn, mx, ctx):
    """mn, mx: raw integer TTL (float64). Returns new (mn, mx)."""
    if kind is None:
        return mn, mx
    k, arg = kind
    if k == "shift":
        f = lambda v: np.where(v == 0, 0.0, np.clip(v + arg, 1, 255))
        return f(mn), f(mx)
    if k == "swap":
        return _swap(mn, *arg), _swap(mx, *arg)
    if k == "resample":
        idx = ctx["resample_idx"]
        return ctx["ben_min"][idx], ctx["ben_max"][idx]
    raise KeyError(k)


# ======================================================================================== check 2: models (CPU)
class Scorer:
    """Saved clean_temporal model -> log class probabilities on CPU. Mirrors indomain.frozen_scorer (which is
    hard-wired to CUDA): DL state_dict via models_dl.build; XGBoost with iteration_range=(0, train_info.n_trees);
    LightGBM num_iteration=n_trees; LR from model.lr.npz."""

    def __init__(self, model, seed, dl_mode, D=None):
        from .indomain import _pad, _margin_logp
        from .decision import log_softmax
        self.model, self.seed, self.dir = model, seed, RES / "clean_temporal" / model / f"seed{seed}{RUN_SUFFIX}"
        self.m = json.load(open(self.dir / "metrics.json"))
        info, meta = self.m["train_info"], self.m["data"]
        self.C, k = len(meta["classes"]), len(meta["features"])
        present = np.flatnonzero(np.asarray(meta["class_counts_train"]) > 0)
        cc = np.asarray(meta["class_counts_train"], np.float64)
        self.log_prior = np.log(np.maximum(cc / cc.sum(), 1e-12))            # == train.run log_prior
        self.tau, self.rules = info["tau"]["tau"], info["rules"]
        self.extra = {}
        if model in DL_MODELS:
            import torch
            from .models_dl import build as build_dl
            net = build_dl(model, k, self.C, info["config"])
            net.load_state_dict(torch.load(self.dir / "model.pt", map_location="cpu", weights_only=True))
            net.eval()
            self.extra.update(n_params=int(sum(p.numel() for p in net.parameters())), dl_mode=dl_mode, device=DEVICE)
            if DEVICE == "cuda":      # exact original inference path (train.DLModel: bf16 autocast, batch 16384)
                from .train import DLModel
                torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False   # as train.set_seed
                self.extra["dl_mode"] = "cuda bf16 autocast (train.DLModel)"
                self.logp = DLModel(net.to("cuda")).logp
                return

            def lp(x):
                outs = []
                with torch.no_grad():
                    for i in range(0, len(x), DL_CHUNK):
                        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + DL_CHUNK]))
                        if dl_mode == "bf16":
                            with torch.autocast("cpu", dtype=torch.bfloat16):
                                z = net(xb)
                        else:
                            z = net(xb)
                        outs.append(z.float().numpy())
                return log_softmax(np.concatenate(outs) if outs else np.zeros((0, self.C), np.float32))
        elif model == "xgboost":
            import xgboost as xgb
            bst = xgb.Booster()
            bst.load_model(str(self.dir / "model.xgb.json"))
            bst.set_param({"device": "cpu", "nthread": N_THREADS})
            n_trees = int(info["n_trees"])
            self.extra.update(n_trees_used=n_trees, booster_rounds=int(bst.num_boosted_rounds()))

            def lp(x):
                return np.concatenate([_pad(_margin_logp(bst.inplace_predict(
                    np.ascontiguousarray(x[i:i + 4 * CHUNK]), iteration_range=(0, n_trees), predict_type="margin")),
                    present, self.C) for i in range(0, len(x), 4 * CHUNK)])
        elif model == "lightgbm":
            import lightgbm as lgb
            bst = lgb.Booster(model_file=str(self.dir / "model.lgb.txt"))
            n_trees = info.get("n_trees")
            num_it = int(n_trees) if n_trees and int(n_trees) > 0 else None
            self.extra.update(n_trees_used=num_it, booster_rounds=int(bst.current_iteration()))

            def lp(x):
                return np.concatenate([_pad(_margin_logp(bst.predict(x[i:i + 4 * CHUNK], raw_score=True,
                                                                     num_iteration=num_it, num_threads=N_THREADS)),
                                            present, self.C) for i in range(0, len(x), 4 * CHUNK)])
        elif model == "random_forest":
            # not saved by train.py: re-trained with train.fit_tab from the saved config and seed on the SAME split
            # (cached clean_temporal train/val rows, frozen transform); RandomForestClassifier(random_state=seed) is
            # deterministic, and the sanity check compares the result with the saved metrics/outputs.
            from . import train as T
            from .data import apply_frozen_transform
            from .decision import smooth_logp
            assert D is not None and "x_train_tf" in D
            d = dict(x_train=D["x_train_tf"], y_train=D["y_train"], x_val=D["x_val_tf"], y_val=D["y_val"])
            T.set_seed(seed)
            t0 = time.time()
            M, _ = T.fit_tab("random_forest", d, info["config"], seed, self.C)
            M.m.n_jobs = N_THREADS
            self.extra.update(retrained=True, retrain_seconds=round(time.time() - t0, 1), fit_n_jobs=T.CPU_THREADS,
                              predict_n_jobs=N_THREADS)

            def lp(x):
                return np.concatenate([M.logp(x[i:i + 4 * CHUNK]) for i in range(0, len(x), 4 * CHUNK)])
        elif model == "logistic_regression":
            with np.load(self.dir / "model.lr.npz") as z:
                W, b, pres = z["W"], z["b"], z["present"]
            lp = lambda x: _pad(log_softmax(np.asarray(x, np.float64) @ W + b), pres, self.C)
        else:
            raise KeyError(model)
        self.logp = lp


# ======================================================================================== check 2: metrics
def eval_set(lp, y, att_fam, sc):
    """Perturbation metrics on one evaluation set (expected decisions of the randomised rule)."""
    from .decision import attack_logodds, predict_adjusted
    from .metrics import mc_metrics
    from sklearn.metrics import roc_auc_score
    s = attack_logodds(lp)
    yb = y != 0
    adj = mc_metrics(y, predict_adjusted(lp, sc.log_prior, sc.tau), sc.C)
    out = dict(macro_f1_sup=adj["macro_f1_supported"], macro_f1=adj["macro_f1"], macro_recall=adj["macro_recall"],
               recall_per_class=adj["per_class"]["recall"], auroc=float(roc_auc_score(yb, s)) if yb.any() and (~yb).any()
               else None, rules={})
    for r in RULES:
        t, g = sc.rules[r]["t"], sc.rules[r]["gamma"]
        e = (s > t).astype(np.float64) + g * (s == t)
        out["rules"][r] = dict(dr=float(e[yb].mean()), fpr=float(e[~yb].mean()),
                               dr_by_attack_ttl_family={str(int(f)): float(e[yb & (att_fam == f)].mean())
                                                        for f in np.unique(att_fam[yb])})
    return out, s


def replay_check(sc, scores, ys, saved_parts):
    """Unperturbed sanity check against the saved metrics.json: macro-F1 (adj + raw argmax), binary confusion counts
    with the ORIGINAL rng sequence (train.run: rng = default_rng(10000 + seed), consumed by apply_threshold over the
    parts val, test, inperiod in that order and the rules in saved order), AUROC."""
    from .decision import apply_threshold, predict_adjusted
    from .metrics import mc_metrics, bin_metrics
    rng = np.random.default_rng(10_000 + sc.seed)
    res = {}
    for part in ("val", "test", "inperiod"):
        s, lp, y = scores[part]["s"], scores[part]["lp"], ys[part]
        saved = sc.m["metrics"][part]
        new_bin = {k: bin_metrics(y, s, apply_threshold(s, r, rng)) for k, r in sc.rules.items()}
        if part == "val":
            continue
        adj = mc_metrics(y, predict_adjusted(lp, sc.log_prior, sc.tau), sc.C)
        raw = mc_metrics(y, lp.argmax(1), sc.C)
        d = dict(macro_f1_sup_adj=(adj["macro_f1_supported"], saved["adj"]["macro_f1_supported"]),
                 macro_f1_adj=(adj["macro_f1"], saved["adj"]["macro_f1"]),
                 macro_f1_sup_raw=(raw["macro_f1_supported"], saved["raw"]["macro_f1_supported"]),
                 confusion_adj_equal=adj["confusion"] == saved["adj"]["confusion"])
        for k in sc.rules:
            nb, sb = new_bin[k], saved["bin"][k]
            d[f"bin_{k}"] = dict(new=[nb[c] for c in ("tp", "fp", "tn", "fn")], saved=[sb[c] for c in ("tp", "fp", "tn", "fn")],
                                 auroc=(nb["auroc"], sb["auroc"]))
        sv = saved_parts.get(part)
        if sv is not None:
            new32 = s.astype(np.float32).astype(np.float64)
            d["score_vs_outputs_npz"] = dict(max_abs_diff=float(np.nanmax(np.abs(new32 - sv))),
                                             flips_max_ba=int(((s > sc.rules["max_ba"]["t"]) != (sv > sc.rules["max_ba"]["t"])).sum()),
                                             flips_fpr_0001=int(((s > sc.rules["fpr_0.001"]["t"]) != (sv > sc.rules["fpr_0.001"]["t"])).sum()))
        mf = [abs(a - b) for a, b in (d["macro_f1_sup_adj"], d["macro_f1_adj"], d["macro_f1_sup_raw"])]
        cnt = [abs(a - b) for k in sc.rules for a, b in zip(d[f"bin_{k}"]["new"], d[f"bin_{k}"]["saved"])]
        d["max_abs_macro_f1_diff"] = max(mf)
        d["max_abs_count_diff"] = max(cnt)
        d["exact"] = bool(max(mf) <= 1e-12 and max(cnt) == 0 and d["confusion_adj_equal"])
        res[part] = d
    return res


# ======================================================================================== check 2: driver
def load_seed_data(seed, S, smoke=None):
    from .data import _cache_path, DATA_VERSION
    from .protocol import PROTOCOLS
    p = PROTOCOLS["clean_temporal"]
    f = _cache_path(p, seed)
    with np.load(f, allow_pickle=True) as z:
        meta = json.loads(str(z["meta"]))
        assert meta["version"] == DATA_VERSION and meta["protocol"] == p.to_dict(), f"split cache {f} mismatch"
        D = dict(meta=meta, tf=dict(tf_med=z["tf_med"], tf_mu=z["tf_mu"], tf_sd=z["tf_sd"], tf_feat_idx=z["tf_feat_idx"]),
                 rows={k: z[f"ids_{k}"] for k in ("train", "val", "test", "inperiod")})
        assert len(z["synth_y"]) == 0
    cols = S["meta"]["feat_cols"]
    assert meta["cols"] == cols, "clean_temporal inputs must be exactly the 46 store feature columns"
    D["jmin"], D["jmax"] = cols.index("MIN_TTL"), cols.index("MAX_TTL")
    D["features"] = meta["features"]
    for part in ("val", "test", "inperiod"):
        r = D["rows"][part]
        if smoke:
            r = r[:smoke]
            D["rows"][part] = r
        D[f"x_{part}"] = np.asarray(S["feat"][r])                     # (n, 46) float32 sign-log1p
        D[f"y_{part}"] = np.asarray(S["y"][r]).astype(np.int64)
    tr = D["rows"]["train"]
    ytr = np.asarray(S["y"][tr])
    ben = tr[ytr == 0]
    fb = np.asarray(S["feat"][ben])
    D["ben_min"], D["ben_max"] = unslog_int(fb[:, D["jmin"]]), unslog_int(fb[:, D["jmax"]])
    del fb
    return D


def raw_ttl(D, part):
    mn, mx = unslog_int(D[f"x_{part}"][:, D["jmin"]]), unslog_int(D[f"x_{part}"][:, D["jmax"]])
    assert np.array_equal(slog(mn), D[f"x_{part}"][:, D["jmin"]]) and np.array_equal(slog(mx), D[f"x_{part}"][:, D["jmax"]]), \
        "raw TTL recovery does not re-encode bit-exactly"
    return mn, mx


def build_inputs(D, part, kind, ctx):
    from .data import apply_frozen_transform
    mn, mx = raw_ttl(D, part)
    nm, nx = perturb(kind, mn, mx, ctx)
    out = np.empty((len(mn), len(D["tf"]["tf_feat_idx"])), np.float32)
    x = D[f"x_{part}"]
    for i in range(0, len(mn), 4 * CHUNK):
        xs = x[i:i + 4 * CHUNK].copy()
        xs[:, D["jmin"]] = slog(nm[i:i + 4 * CHUNK])
        xs[:, D["jmax"]] = slog(nx[i:i + 4 * CHUNK])
        out[i:i + 4 * CHUNK] = apply_frozen_transform(xs, D["tf"])
    changed = float(np.mean((nm != mn) | (nx != mx)))
    return out, changed, nm, nx


def check2(a):
    import torch
    torch.set_num_threads(N_THREADS)
    torch.set_flush_denormal(True)       # trained conv weights produce subnormals: 5x slower on CPU otherwise; outputs
    from . import store                  # were identical with/without flushing on a 20k-row check (seed 0)
    t_start = time.time()
    S = store.load("unsw")
    P = perturbations()
    if a.perts:
        P = {k: v for k, v in P.items() if k in a.perts or k == "none"}
    out_f = OUT / (a.out_name or ("perturbation_smoke.json" if a.smoke else "perturbation.json"))
    old = json.load(open(out_f)) if (out_f.exists() and not a.force) else None
    runs = old["runs"] if old else {}
    sanity = old["sanity"] if old else {}
    data_info = old["data"] if old else {}
    log = open(OUT / "log.txt", "a")

    def say(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n"); log.flush()

    say(f"check2 start seeds={a.seeds} models={a.models} perts={list(P)} smoke={a.smoke} dl_mode={a.dl_mode} "
        f"priority={a.priority}")
    for seed in a.seeds:
        todo = [m for m in a.models if not all(part in runs.get(f"{m}|{seed}|{k}", {}) for k in P
                                               for part in ("test", "inperiod"))]
        if not todo:
            say(f"seed {seed}: done already")
            continue
        D = load_seed_data(seed, S, a.smoke)
        scs = {}
        for m in todo:
            sd = RES / "clean_temporal" / m / f"seed{seed}{RUN_SUFFIX}"
            if not (sd / "metrics.json").exists():
                say(f"  SKIP {m} s{seed}: no metrics.json")
                continue
            if m == "random_forest" and "x_train_tf" not in D:
                from .data import apply_frozen_transform
                xtr = np.asarray(S["feat"][D["rows"]["train"]])
                D["x_train_tf"] = apply_frozen_transform(xtr, D["tf"])
                D["y_train"] = np.asarray(S["y"][D["rows"]["train"]]).astype(np.int64)
                del xtr
                D["x_val_tf"] = apply_frozen_transform(D["x_val"], D["tf"])
            sc = Scorer(m, seed, a.dl_mode, D)
            if sc.m["data"]["features"] != D["features"] or sc.m["data"]["cols"] != D["meta"]["cols"]:
                raise RuntimeError(f"{m} s{seed}: saved features differ from the split cache")
            scs[m] = sc
        att_fam = {part: np.where(D[f"y_{part}"] != 0, ttl_family(raw_ttl(D, part)[0]), -1) for part in ("test", "inperiod")}
        ctx = {"ben_min": D["ben_min"], "ben_max": D["ben_max"]}
        data_info[str(seed)] = dict(n_test=len(D["y_test"]), n_inperiod=len(D["y_inperiod"]), n_val=len(D["y_val"]),
                                    n_benign_train_pool=len(D["ben_min"]), features=D["features"],
                                    ttl_inputs=[f for f in D["features"] if f in ("MIN_TTL", "MAX_TTL")])
        # ---- sanity check (unperturbed; includes val for the rng replay)
        if not all(f"{m}|{seed}" in sanity for m in scs) or a.sanity_only:
            xin = {part: build_inputs(D, part, None, ctx)[0] for part in ("val", "test", "inperiod")}
            for m, sc in scs.items():
                key = f"{m}|{seed}"
                t0 = time.time()
                from .decision import attack_logodds
                scores = {}
                for part in ("val", "test", "inperiod"):
                    lp = sc.logp(xin[part])
                    scores[part] = dict(lp=lp, s=attack_logodds(lp))
                saved_parts = {}
                if not a.smoke:
                    with np.load(sc.dir / "outputs.npz") as z:
                        for part in ("test", "inperiod"):
                            assert np.array_equal(z[f"{part}_row"], D["rows"][part]), f"{m} s{seed} {part} rows differ"
                            saved_parts[part] = z[f"{part}_score"].astype(np.float64)
                    sanity[key] = replay_check(sc, scores, {p_: D[f"y_{p_}"] for p_ in scores}, saved_parts)
                    sanity[key]["scorer"] = sc.extra
                    ok = all(v["exact"] for k, v in sanity[key].items() if k in ("test", "inperiod"))
                    say(f"  sanity {m} s{seed}: exact={ok} " + " | ".join(
                        f"{p_}: dF1={v['max_abs_macro_f1_diff']:.2e} dCount={v['max_abs_count_diff']} "
                        f"maxdScore={v['score_vs_outputs_npz']['max_abs_diff']:.2e}"
                        for p_, v in sanity[key].items() if p_ in ("test", "inperiod")) + f" ({time.time() - t0:.0f}s)")
                for part in ("test", "inperiod"):                 # unperturbed perturbation-table row
                    ev, _ = eval_set(scores[part]["lp"], D[f"y_{part}"], att_fam[part], sc)
                    ev["frac_rows_ttl_changed"] = 0.0
                    runs.setdefault(f"{m}|{seed}|none", dict(model=m, seed=seed, family=FAMILY[m],
                                                             perturbation="none"))[part] = ev
                del scores
            del xin
            save_json(dict(runs=runs, sanity=sanity, data=data_info), out_f)
            if not a.smoke and a.stop_on_mismatch:
                bad = [k for k, v in sanity.items() if k.endswith(f"|{seed}") and
                       any(v[p_]["max_abs_macro_f1_diff"] > a.tol_f1 or v[p_]["max_abs_count_diff"] > a.tol_count
                           for p_ in ("test", "inperiod"))]
                if bad:
                    say(f"STOP: sanity mismatch beyond tolerance for {bad}")
                    return
        if a.sanity_only:
            continue
        # ---- perturbations
        for pname, kind in P.items():
            for part in ("test", "inperiod"):
                if kind is not None and kind[0] == "resample":
                    rng = np.random.default_rng(RESAMPLE_RNG + 1000 * seed + (0 if part == "test" else 1))
                    ctx["resample_idx"] = rng.integers(0, len(D["ben_min"]), len(D[f"y_{part}"]))
                if all(part in runs.get(f"{m}|{seed}|{pname}", {}) for m in scs):
                    continue
                t0 = time.time()
                X, changed, nm, _ = build_inputs(D, part, kind, ctx)
                for m, sc in scs.items():
                    key = f"{m}|{seed}|{pname}"
                    if key in runs and part in runs[key]:
                        continue
                    lp = sc.logp(X)
                    ev, _ = eval_set(lp, D[f"y_{part}"], att_fam[part], sc)
                    ev["frac_rows_ttl_changed"] = changed
                    runs.setdefault(key, dict(model=m, seed=seed, family=FAMILY[m], perturbation=pname))[part] = ev
                say(f"  s{seed} {pname:16s} {part:9s} changed={changed:.3f} ({time.time() - t0:.0f}s) peak={peak_mem_gb()}")
                del X
            save_json(dict(runs=runs, sanity=sanity, data=data_info), out_f)
        del D, scs
    res = dict(runs=runs, sanity=sanity, data=data_info)
    if not a.smoke and not a.sanity_only and set(a.seeds) == set(SEEDS):
        res["summary"] = summarise(runs, sanity)
    res.update(created=time.strftime("%Y-%m-%d %H:%M:%S"), status="EXPLORATORY, NOT pre-registered",
               definition=__doc__, perturbations={k: v for k, v in P.items()}, env=env_info(),
               runtime_seconds_this_call=round(time.time() - t_start, 1), peak_memory_gb_this_call=peak_mem_gb(),
               dl_mode=a.dl_mode, smoke=a.smoke)
    save_json(res, out_f)
    say(f"check2 done ({time.time() - t_start:.0f}s, peak working set / commit GB {peak_mem_gb()}) -> {out_f}")
    log.close()
    return res


def l1_reference():
    """February-novel macro-F1 of the L1 (no-TTL) models: invariant to every TTL perturbation by construction (their
    inputs contain neither MIN_TTL nor MAX_TTL; asserted)."""
    ref = {}
    for m in PROBE_MODELS + ["random_forest"]:
        v, vin = [], []
        for s in SEEDS:
            r = _metrics("temporal_L1_no_ttl", m, s)
            if not r:
                continue
            assert not {"MIN_TTL", "MAX_TTL"} & set(r["data"]["features"]), f"L1 {m} s{s} has TTL inputs"
            v.append(r["metrics"]["test"]["adj"]["macro_f1_supported"])
            vin.append(r["metrics"]["test"]["bin"]["fpr_0.001"]["dr"])
        if v:
            ref[m] = dict(feb_novel_mf1=msd(v), feb_novel_dr_fpr1e3=msd(vin))
    return ref


def summarise(runs, sanity):
    perts = list(perturbations())
    out = dict(per_model={}, per_family={}, l1_reference=l1_reference())
    models = sorted({r["model"] for r in runs.values()}, key=lambda m: PROBE_MODELS.index(m))
    get = lambda r, part, path: (r[part]["rules"][path[1]][path[2]] if path[0] == "rules" else r[part][path[0]])
    metrics = {"macro_f1_sup": ("macro_f1_sup",), "auroc": ("auroc",),
               **{f"{k}_{r}": ("rules", r, k) for r in ("max_ba", "fpr_0.001") for k in ("dr", "fpr")}}
    for m in models:
        seeds = sorted({r["seed"] for r in runs.values() if r["model"] == m})
        pm = {}
        for p in perts:
            pm[p] = {}
            for part in ("test", "inperiod"):
                d = {}
                for name, path in metrics.items():
                    vals, drops = [], []
                    for s in seeds:
                        r, r0 = runs.get(f"{m}|{s}|{p}"), runs.get(f"{m}|{s}|none")
                        if r and part in r and r0 and part in r0:
                            vals.append(get(r, part, path))
                            drops.append(get(r0, part, path) - get(r, part, path))
                    d[name] = msd(vals)
                    d[name + "_drop"] = msd(drops)
                if part == "test":
                    for rr in ("max_ba", "fpr_0.001"):
                        fams = sorted({f for s in seeds for f in runs.get(f"{m}|{s}|{p}", {}).get(part, {})
                                       .get("rules", {}).get(rr, {}).get("dr_by_attack_ttl_family", {})})
                        d[f"dr_{rr}_by_attack_ttl_family"] = {f: msd([runs[f"{m}|{s}|{p}"][part]["rules"][rr]
                                                                      ["dr_by_attack_ttl_family"].get(f) for s in seeds
                                                                      if f"{m}|{s}|{p}" in runs]) for f in fams}
                pm[p][part] = d
        out["per_model"][m] = dict(family=FAMILY[m], seeds=seeds, perts=pm)
    for fam, members in (("DL (6 hybrids + mlp_tuned)", DL_MODELS), ("hybrids only", HYBRIDS),
                         ("tree (xgboost, lightgbm, random_forest)", ["xgboost", "lightgbm", "random_forest"]), ("LR", ["logistic_regression"])):
        have = [m for m in members if m in out["per_model"]]
        out["per_family"][fam] = {p: {part: {name: msd([out["per_model"][m]["perts"][p][part][name]["mean"] for m in have])
                                             for name in list(metrics) + [k + "_drop" for k in metrics]}
                                      for part in ("test", "inperiod")} for p in perts}
        out["per_family"][fam]["models"] = have
    out["family_aggregation"] = "mean over models of per-model seed means; sd across models"
    out["sanity_all_exact"] = all(v[p]["exact"] for v in sanity.values() for p in ("test", "inperiod"))
    out["sanity_worst"] = dict(
        macro_f1=max(v[p]["max_abs_macro_f1_diff"] for v in sanity.values() for p in ("test", "inperiod")),
        count=max(v[p]["max_abs_count_diff"] for v in sanity.values() for p in ("test", "inperiod")))
    return out


def print_check2(path=None):
    o = json.load(open(path or OUT / "perturbation.json"))
    sm = o.get("summary")
    if not sm:
        print("no summary in", path)
        return
    f = lambda d: "-" if d is None or d.get("mean") is None else f"{d['mean']:.3f}+-{d['sd']:.3f}"
    f4 = lambda d: "-" if d is None or d.get("mean") is None else f"{d['mean']:.4f}+-{d['sd']:.4f}"
    print(f"\n=== Check 2 (EXPLORATORY): February-novel, mean+-sd over seeds; sanity all exact: {sm['sanity_all_exact']} "
          f"(worst |dF1| {sm['sanity_worst']['macro_f1']:.1e}, worst |dcount| {sm['sanity_worst']['count']}) ===")
    hdr = (f"{'model':20s} {'perturbation':16s} {'macroF1':>13s} {'dF1 drop':>13s} {'DR@maxBA':>13s} {'FPR@maxBA':>15s} "
           f"{'DR@fpr1e-3':>13s} {'FPR@fpr1e-3':>15s} {'AUROC':>15s}  DR@maxBA by attack TTL family (64 / 255)")
    for m, r in sm["per_model"].items():
        print(hdr)
        for p_, d in r["perts"].items():
            t = d["test"]
            fam = t.get("dr_max_ba_by_attack_ttl_family", {})
            print(f"{m:20s} {p_:16s} {f(t['macro_f1_sup']):>13s} {f(t['macro_f1_sup_drop']):>13s} {f(t['dr_max_ba']):>13s} "
                  f"{f4(t['fpr_max_ba']):>15s} {f(t['dr_fpr_0.001']):>13s} {f4(t['fpr_fpr_0.001']):>15s} "
                  f"{f4(t['auroc']):>15s}  {f(fam.get('64'))} / {f(fam.get('255'))}")
    print("\n--- families (mean over models of seed means; sd across models): February-novel ---")
    for fam, d in sm["per_family"].items():
        if not d.get("models"):
            continue
        print(f"{fam}  models={d['models']}")
        for p_ in [k for k in d if k != "models"]:
            t = d[p_]["test"]
            print(f"   {p_:16s} mF1 {f(t['macro_f1_sup'])} drop {f(t['macro_f1_sup_drop'])}  DR@maxBA {f(t['dr_max_ba'])} "
                  f"FPR@maxBA {f4(t['fpr_max_ba'])}  DR@fpr1e-3 {f(t['dr_fpr_0.001'])} FPR@fpr1e-3 {f4(t['fpr_fpr_0.001'])}")
    print("\n--- in-period (reference): macro-F1 drop / DR@maxBA ---")
    for m, r in sm["per_model"].items():
        print(f"{m:20s} " + "  ".join(f"{p_}:{r['perts'][p_]['inperiod']['macro_f1_sup_drop']['mean']:+.3f}/"
                                       f"{r['perts'][p_]['inperiod']['dr_max_ba']['mean']:.3f}" for p_ in r["perts"]))
    print("\n--- L1 (no TTL inputs; invariant to TTL perturbation by construction) February-novel ---")
    for m, d in sm["l1_reference"].items():
        print(f"{m:30s} mF1 {f(d['feb_novel_mf1'])}  DR@fpr1e-3 {f(d['feb_novel_dr_fpr1e3'])}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, choices=(1, 2, 3), required=True, help="3 = print check-2 tables")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--models", nargs="+", default=PROBE_MODELS, choices=PROBE_MODELS)
    ap.add_argument("--perts", nargs="+", default=None)
    ap.add_argument("--smoke", type=int, default=None, help="first N rows of each set; outputs to *_smoke.json")
    ap.add_argument("--dl-mode", default="fp32", choices=("bf16", "fp32"),
                    help="fp32 (default): CPU bf16 autocast is emulated on this CPU (4-60x slower)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--run-tag", default=None, help="probe seed<k>@<tag> run directories instead of seed<k>")
    ap.add_argument("--sanity-only", action="store_true")
    ap.add_argument("--out-name", default=None)
    ap.add_argument("--stop-on-mismatch", action="store_true", default=True)
    ap.add_argument("--tol-f1", type=float, default=1e-3)
    ap.add_argument("--tol-count", type=int, default=50)
    a = ap.parse_args(argv)
    if a.run_tag:
        global RUN_SUFFIX
        RUN_SUFFIX = f"@{a.run_tag}"
    a.priority = lower_priority()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.check == 1:
        check1()
    elif a.check == 3:
        print_check2(OUT / a.out_name if a.out_name else None)
    else:
        check2(a)


if __name__ == "__main__":
    main()
