"""Attribution sanity checks (docs/PREREGISTRATION.md s5 "Attribution validity checks"; docs/DEVIATIONS.md D15, D15a).

Protocol clean_temporal, seeds 0-4, the main study's explain set and benign-only backgrounds (train.attribution,
rng 1000 + seed). Checks:
  randomisation  weight-randomised deep models (6 hybrids + mlp_tuned; 3 draws, torch seed 20000 + 100*seed + draw),
                 scored in fp32 (autocast off, TF32 off) on BOTH sides of the comparison (D15a/B1);
                 label-shuffled XGBoost (rng 30000 + seed): governing arm = n_estimators fixed to the trained n_trees,
                 no early stopping (D15a/M1); the registered early-stopping arm is kept as `draws_es`
  cascade        cascading randomisation, explicit output -> input order per model, seed 0, fp32 (descriptive)
  background     trained models with 3 stratified backgrounds (rng 40000 + seed) and 3 class-balanced backgrounds
                 (100 benign + 100 attack real training flows, rng 50000 + seed) (descriptive)
  support        on-support diagnostic of the composite samples, by explained class (data only)
The trained model's shares are first recomputed with the main-study code path and must match metrics.json within 1e-3.
Every output stores the SHA-256 of this file; a finished file is reused only if the hash matches.
The original D15 run (bf16) is archived in experiments/attrib_checks/registered_bf16/ and summarised side by side.
Usage: python -m src.attrib_checks [--checks ...] [--models ...] [--seeds ...] | --summarise
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, platform, time
import numpy as np
import torch

from . import train as T
from .data import prepare
from .decision import log_softmax
from .models_dl import REGISTRY as DL, build as build_dl, HYBRIDS
from .protocol import PROTOCOLS
from .indomain import _pad, _margin_logp
from .recipes import class_weights

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PROT = "clean_temporal"
OUT = T.ROOT / "experiments" / "attrib_checks"
REGISTERED = OUT / "registered_bf16"
DL_MODELS = HYBRIDS + ["mlp_tuned"]
TAB_MODELS = ["xgboost", "lightgbm", "logistic_regression"]
SEEDS = [0, 1, 2, 3, 4]
DRAWS = 3
RELOAD_TOL = 1e-3
DROP_MIN = 0.10           # D15 (b): one-sided 95% t lower bound of the mean TTL-share drop must exceed this
T95_DF4 = 2.131846786326649
CODE_SHA = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
CASCADE_ORDER = {         # output -> input; modules unused in forward() are not listed (D15a M4/m1)
    "cnn_lstm_blocks_halbouni2022": ["head", "lstms.2", "bns.2", "convs.2", "lstms.1", "bns.1", "convs.1",
                                     "lstms.0", "bns.0", "convs.0"],
    "dlnid_fu2022": ["head", "bilstm", "att", "conv", "encoder"],
    "cnn_bilstm_bensaid2023": ["head", "bilstm", "conv"],
    "cnn_lstm_du2023": ["head", "l2", "l1", "conv"],
    "inception_akgun2022": ["head", "conv", "b2", "b1"],
    "tree_cnn_arya2025": ["head", "conv"],
}


def _env():
    import xgboost, lightgbm, sklearn
    return dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                xgboost=xgboost.__version__, lightgbm=lightgbm.__version__, sklearn=sklearn.__version__,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, code_sha256=CODE_SHA)


def _save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = dict(obj, code_sha256=CODE_SHA)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    os.replace(tmp, path)


def _done(path):
    if not path.exists():
        return False
    try:
        return json.load(open(path)).get("code_sha256") == CODE_SHA
    except Exception:
        return False


def _metrics(model, seed):
    return json.load(open(T.RESULTS / PROT / model / f"seed{seed}" / "metrics.json"))


def fp32_logp(net):
    """Deep-model log-probabilities in full precision (no autocast, TF32 disabled), float64 softmax (D15a/B1)."""
    net = net.to("cuda").eval()

    @torch.no_grad()
    def lp(x, bs=16384):
        outs = [net(torch.from_numpy(np.ascontiguousarray(x[i:i + bs], np.float32)).cuda()).double().cpu().numpy()
                for i in range(0, len(x), bs)]
        return log_softmax(np.concatenate(outs) if outs else np.zeros((0, 1)))
    return lp


def load_trained(model, seed):
    """(main-study logp fn, metrics.json, net or None) for a saved clean_temporal model (as indomain.frozen_scorer)."""
    sd = T.RESULTS / PROT / model / f"seed{seed}"
    m = _metrics(model, seed)
    info, meta = m["train_info"], m["data"]
    C, k = len(meta["classes"]), len(meta["features"])
    present = np.flatnonzero(np.asarray(meta["class_counts_train"]) > 0)
    if model in DL:
        net = build_dl(model, k, C, info["config"])
        net.load_state_dict(torch.load(sd / "model.pt", map_location="cpu", weights_only=True))
        return T.DLModel(net.to("cuda")).logp, m, net
    if model == "xgboost":
        import xgboost as xgb
        bst = xgb.Booster(); bst.load_model(str(sd / "model.xgb.json")); bst.set_param({"device": "cuda"})
        n = int(info["n_trees"])
        return (lambda x: _pad(_margin_logp(bst.inplace_predict(np.ascontiguousarray(x), iteration_range=(0, n),
                                                                predict_type="margin")), present, C)), m, None
    if model == "lightgbm":
        import lightgbm as lgb
        bst = lgb.Booster(model_file=str(sd / "model.lgb.txt"))
        n = info.get("n_trees"); n = int(n) if n and int(n) > 0 else None
        return (lambda x: _pad(_margin_logp(bst.predict(x, raw_score=True, num_iteration=n)), present, C)), m, None
    if model == "logistic_regression":
        with np.load(sd / "model.lr.npz") as z:
            W, b, pl = z["W"], z["b"], z["present"]
        return (lambda x: _pad(log_softmax(np.asarray(x, np.float64) @ W + b), pl, C)), m, None
    raise KeyError(model)


def _explain_and_backgrounds(d, seed, mode):
    """Explain idx exactly as train.attribution (rng 1000 + seed); 3 backgrounds: 'benign' = the main study's draws
    (same rng stream), 'stratified' = class-proportional real training flows (rng 40000 + seed), 'balanced' = 100
    benign + 100 attack real training flows (rng 50000 + seed)."""
    part = "inperiod" if "x_inperiod" in d else "test"
    y, syn = d[f"y_{part}"], d[f"synthetic_{part}"]
    rng = np.random.default_rng(1000 + seed)
    ben, att = np.where((y == 0) & ~syn)[0], np.where((y != 0) & ~syn)[0]
    idx = np.concatenate([rng.choice(ben, min(250, len(ben)), replace=False),
                          rng.choice(att, min(250, len(att)), replace=False)])
    real, yt = ~d["synthetic_train"], d["y_train"]
    if mode == "benign":
        tr_ben = np.where((yt == 0) & real)[0]
        bgs = [rng.choice(tr_ben, 200, replace=False) for _ in range(3)]
    elif mode == "stratified":
        rb = np.random.default_rng(40000 + seed)
        cls, cnt = np.unique(yt[real], return_counts=True)
        q = 200 * cnt / cnt.sum()
        n = np.floor(q).astype(int)
        n[np.argsort(-(q - n))[:200 - n.sum()]] += 1                     # largest remainder -> exactly 200
        bgs = [np.concatenate([rb.choice(np.where((yt == c) & real)[0], k, replace=False)
                               for c, k in zip(cls, n) if k > 0]) for _ in range(3)]
    elif mode == "balanced":
        rb = np.random.default_rng(50000 + seed)
        tb, ta = np.where((yt == 0) & real)[0], np.where((yt != 0) & real)[0]
        bgs = [np.concatenate([rb.choice(tb, 100, replace=False), rb.choice(ta, 100, replace=False)])
               for _ in range(3)]
    else:
        raise KeyError(mode)
    return part, idx, bgs


def _groups(d):
    feats = d["meta"]["features"]
    from . import store
    from .protocol import NEGCTL_COL
    g = {k: [] for k in ("identifiers", "ttl", "sep", "negctl", "behavioural")}
    for j, f in enumerate(feats):
        if f in set(store.ID_ENC): g["identifiers"].append(j)
        elif f in T.ARTIFACT_GROUPS["ttl"]: g["ttl"].append(j)
        elif f in T.ARTIFACT_GROUPS["sep"]: g["sep"].append(j)
        elif f == NEGCTL_COL: g["negctl"].append(j)
        else: g["behavioural"].append(j)
    return g


def attribute(logp, d, seed, mode="benign"):
    """Mirror of train.attribution with a selectable background; 'benign' reproduces it exactly. Also stores the
    attribution magnitude and the P(attack) range on the explain set (D15a/M2)."""
    part, idx, bgs = _explain_and_backgrounds(d, seed, mode)
    xe, a = d[f"x_{part}"][idx], d[f"y_{part}"][idx] != 0
    gmap = _groups(d)
    pa = lambda z: -np.expm1(logp(z)[:, 0])
    p_ex = pa(xe)
    shares, mag = [], []
    for bi in bgs:
        phi, names = T.group_shapley(pa, xe, d["x_train"][bi], gmap)
        tot = np.abs(phi[a]).sum()
        shares.append({g: (float(np.abs(phi[a, i]).sum() / tot) if tot > 0 else None) for i, g in enumerate(names)})
        mag.append(float(tot / max(int(a.sum()), 1)))
    groups = list(shares[0])
    mean = {}
    for g in groups:
        v = [s[g] for s in shares if s.get(g) is not None]
        mean[g] = float(np.mean(v)) if v else None
    return dict(background=mode, share_attack_mean=mean, per_background=shares, mean_abs_phi_attack=mag,
                p_attack_explain_min=float(p_ex.min()), p_attack_explain_max=float(p_ex.max()),
                p_attack_explain_span=float(p_ex.max() - p_ex.min()))


def _reload_ok(m, recomputed):
    att = m.get("metrics", {}).get("attribution", {})
    saved = att.get("share_attack_mean")
    if not saved:
        return dict(ok=False, reason=f"no saved shares ({att.get('error', 'missing')})")
    diffs = [abs(saved[g] - recomputed[g]) for g in saved if saved[g] is not None]
    if any(recomputed.get(g) is None for g in saved) or not diffs:
        return dict(ok=False, reason="recomputed share missing", saved=saved)
    diff = max(diffs)
    return dict(ok=bool(diff <= RELOAD_TOL), max_abs_diff=float(diff), tolerance=RELOAD_TOL, saved=saved)


def _reset(module, seed):
    torch.manual_seed(seed)
    for sub in module.modules():
        if hasattr(sub, "reset_parameters"):
            sub.reset_parameters()


def fit_xgb_fixed(d, cfg, seed, C, n_rounds):
    """XGBoost with the selected config, n_estimators fixed, NO early stopping (D15a/M1); same weights as fit_tab."""
    import xgboost as xgb
    x, y = d["x_train"], d["y_train"]
    present = np.unique(y)
    remap = np.full(C, -1); remap[present] = np.arange(len(present))
    w = class_weights(y, C, cfg.get("beta", 1.0))
    m = xgb.XGBClassifier(n_estimators=int(n_rounds), learning_rate=cfg["learning_rate"], max_depth=cfg["max_depth"],
                          min_child_weight=cfg["min_child_weight"], subsample=cfg["subsample"],
                          colsample_bytree=cfg["colsample_bytree"], tree_method="hist", device="cuda",
                          random_state=seed)
    m.fit(x, remap[y], sample_weight=w[y], verbose=False)
    acc = float((m.predict(x) == remap[y]).mean())
    return T.TabModel("xgboost", m, present, C), acc


def run_seed(seed, checks, models):
    t0 = time.time()
    T.set_seed(seed)
    d = prepare(PROTOCOLS[PROT], seed)
    C = len(d["meta"]["classes"])
    print(f"[seed {seed}] data ready ({time.time() - t0:.0f}s)", flush=True)
    if "support" in checks:
        f = OUT / "support" / f"seed{seed}.json"
        if not _done(f):
            _save(dict(seed=seed, **support(d, seed), env=_env()), f)
    for model in models:
        need = []
        if "randomisation" in checks and (model in DL_MODELS or model == "xgboost"):
            need.append("randomisation")
        if "background" in checks:
            need.append("background")
        if "cascade" in checks and model in HYBRIDS and seed == 0:
            need.append("cascade")
        need = [c for c in need if not _done(OUT / c / model / f"seed{seed}.json")]
        if not need:
            continue
        ts = time.time()
        logp, m, net = load_trained(model, seed)
        trained = attribute(logp, d, seed, "benign")
        rel = _reload_ok(m, trained["share_attack_mean"])
        print(f"  {model} s{seed}: reload ok={rel['ok']} ({rel.get('max_abs_diff', rel.get('reason'))})", flush=True)
        base = dict(protocol=PROT, model=model, seed=seed, trained=trained, reload_check=rel, env=_env())
        if not rel["ok"]:
            _save(dict(base, error="reload check failed; check not run"), OUT / "errors" / model / f"seed{seed}.json")
            continue
        if model in DL:                                  # comparison side in fp32 (D15a/B1)
            base["trained_fp32"] = attribute(fp32_logp(net), d, seed, "benign")
            base["trained_cmp"] = base["trained_fp32"]
            base["fp32_vs_bf16_max_abs_diff"] = max(abs(base["trained_fp32"]["share_attack_mean"][g] -
                                                        trained["share_attack_mean"][g])
                                                    for g in trained["share_attack_mean"]
                                                    if trained["share_attack_mean"][g] is not None)
        else:
            base["trained_cmp"] = trained
        for c in need:
            t1 = time.time()
            if c == "background":
                res = dict(base, check=c, stratified=attribute(logp, d, seed, "stratified"),
                           balanced=attribute(logp, d, seed, "balanced"))
            elif c == "randomisation" and model in DL:
                k = len(m["data"]["features"])
                draws = []
                for r in range(DRAWS):
                    ts_ = 20000 + 100 * seed + r
                    torch.manual_seed(ts_)
                    rnet = build_dl(model, k, C, m["train_info"]["config"])
                    draws.append(dict(torch_seed=ts_, precision="fp32", **attribute(fp32_logp(rnet), d, seed, "benign")))
                    del rnet
                res = dict(base, check=c, kind="weight_randomised", draws=draws)
            elif c == "randomisation":                                  # label-shuffled XGBoost
                d2 = dict(d)
                d2["y_train"] = np.random.default_rng(30000 + seed).permutation(d["y_train"])
                cfg, n_tr = m["train_info"]["config"], int(m["train_info"]["n_trees"])
                T.set_seed(seed)
                Mf, acc = fit_xgb_fixed(d2, cfg, seed, C, n_tr)
                draws = [dict(arm="fixed_rounds", label_rng=30000 + seed, n_trees=n_tr, train_acc_permuted=acc,
                              **attribute(Mf.logp, d, seed, "benign"))]
                T.set_seed(seed)
                Me, info = T.fit_tab("xgboost", d2, cfg, seed, C)
                draws_es = [dict(arm="early_stopping_registered", label_rng=30000 + seed, n_trees=info.get("n_trees"),
                                 **attribute(Me.logp, d, seed, "benign"))]
                res = dict(base, check=c, kind="label_shuffled", draws=draws, draws_es=draws_es)
            elif c == "cascade":
                order = CASCADE_ORDER[model]
                steps = []
                for j, name in enumerate(order):
                    _reset(net.get_submodule(name), 25000 + j)
                    steps.append(dict(randomised_upto=name, n_randomised=j + 1, precision="fp32",
                                      **attribute(fp32_logp(net), d, seed, "benign")))
                res = dict(base, check=c, module_order_output_to_input=order, cascade_seeds="25000 + step",
                           steps=steps)
            res["seconds"] = round(time.time() - t1, 1)
            _save(res, OUT / c / model / f"seed{seed}.json")
            print(f"    {c}: {res['seconds']}s", flush=True)
        print(f"  {model} s{seed} done ({time.time() - ts:.0f}s)", flush=True)
        del net
        torch.cuda.empty_cache()


def support(d, seed):
    """Fraction of composite samples whose (TTL tuple, explained-flow label) never occurs in real training flows,
    by explained class (D15a/m2). Half of the 2^G coalitions take TTL from the explained flow, half from the bg."""
    gmap = _groups(d)
    tc = gmap["ttl"]
    if not tc:
        return dict(note="no TTL feature selected")
    real = ~d["synthetic_train"]
    key = lambda X: [r.tobytes() for r in np.ascontiguousarray(X[:, tc], np.float32)]
    seen = set(zip(key(d["x_train"][real]), d["y_train"][real].tolist()))
    out = {}
    for mode in ("benign", "stratified", "balanced"):
        part, idx, bgs = _explain_and_backgrounds(d, seed, mode)
        xe, ye = d[f"x_{part}"][idx], d[f"y_{part}"][idx]
        own = np.array([(k, int(y)) not in seen for k, y in zip(key(xe), ye)])
        fb = np.mean([np.array([[(kb, int(y)) not in seen for kb in key(d["x_train"][bi])] for y in ye])
                      for bi in bgs], 0)                                   # (n_explain, 200), mean over backgrounds
        res = {}
        for cname, msk in (("attack_rows", ye != 0), ("benign_rows", ye == 0)):
            res[cname] = dict(ttl_from_explained=float(own[msk].mean()), ttl_from_background=float(fb[msk].mean()),
                              all_composites=float(0.5 * own[msk].mean() + 0.5 * fb[msk].mean()))
        out[mode] = res
    return dict(ttl_columns=[d["meta"]["features"][j] for j in tc], **out)


# ======================================================================================== summary (D15 rules)
def _spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def _rand_summary(root, model, draws_key="draws"):
    fs = [root / "randomisation" / model / f"seed{s}.json" for s in SEEDS]
    if not all(f.exists() for f in fs):
        return dict(status="incomplete", n_seeds=sum(f.exists() for f in fs))
    R = [json.load(open(f)) for f in fs]
    tkey = lambda r: r.get("trained_cmp", r["trained"])
    groups = [g for g, v in tkey(R[0])["share_attack_mean"].items() if v is not None]
    tr = np.array([[tkey(r)["share_attack_mean"].get(g) or 0.0 for g in groups] for r in R])
    rd = np.array([[[dr["share_attack_mean"].get(g) if dr["share_attack_mean"].get(g) is not None else np.nan
                     for g in groups] for dr in r[draws_key]] for r in R])              # seeds x draws x G
    tr_m, rd_m = tr.mean(0), np.nanmean(rd, (0, 1))
    rho = _spearman(tr_m, rd_m)
    it = groups.index("ttl")
    drop = tr[:, it] - np.nanmean(rd[:, :, it], 1)
    lb = drop.mean() - T95_DF4 * drop.std(ddof=1) / np.sqrt(len(drop))
    top = np.nanargmax(np.nan_to_num(rd, nan=-1), 2) == it
    spans = [dr.get("p_attack_explain_span") for r in R for dr in r[draws_key]]
    out = dict(kind=R[0].get("kind"), groups=groups, trained_mean=dict(zip(groups, tr_m.round(4).tolist())),
               randomised_mean=dict(zip(groups, rd_m.round(4).tolist())), spearman_rho=rho,
               rule_a_rho_le_0_5=bool(rho <= 0.5), ttl_drop_per_seed=drop.round(4).tolist(),
               ttl_drop_mean=float(drop.mean()), ttl_drop_lb95=float(lb), rule_b_lb_gt_0_10=bool(lb > DROP_MIN),
               passed=bool(rho <= 0.5 and lb > DROP_MIN), ttl_top_rate_randomised=float(top.mean()),
               tvd=float(0.5 * np.abs(tr_m - rd_m).sum()),
               randomised_p_attack_span_min=None if None in spans else float(min(spans)),
               randomised_p_attack_span_median=None if None in spans else float(np.median(spans)))
    if model == "xgboost":
        out["n_trees"] = [dr.get("n_trees") for r in R for dr in r[draws_key]]
        out["train_acc_permuted"] = [dr.get("train_acc_permuted") for r in R for dr in r[draws_key]]
    return out


def _consequence(models):
    hy = [models.get(h, {}).get("passed") for h in HYBRIDS]
    n_fail = sum(p is False for p in hy)
    complete = all(p is not None for p in hy)
    return dict(hybrids_passed=sum(p is True for p in hy), hybrids_complete=complete,
                title_consequence=(None if not complete else "keep title (all hybrids pass)" if n_fail == 0 else
                                   "keep title with 1 failure reported, claim restricted" if n_fail == 1 else
                                   "title not supported: switch to re-evaluation-first title"))


def summarise():
    res = dict(rule="docs/DEVIATIONS.md D15 (pass rules) + D15a (corrected computation governs)", corrected={},
               registered={}, xgboost_registered_es_arm_in_corrected_run=None, background={}, support={}, cascade={})
    for model in DL_MODELS + ["xgboost"]:
        res["corrected"][model] = _rand_summary(OUT, model)
        res["registered"][model] = _rand_summary(REGISTERED, model)
    res["xgboost_registered_es_arm_in_corrected_run"] = _rand_summary(OUT, "xgboost", "draws_es")
    res["corrected_consequence"] = _consequence(res["corrected"])
    res["registered_consequence"] = _consequence(res["registered"])
    xg = res["corrected"].get("xgboost", {})
    res["trees_same_shortcut_claim"] = None if "passed" not in xg else ("supported" if xg["passed"] else "drop")
    for model in DL_MODELS + TAB_MODELS:
        fs = [OUT / "background" / model / f"seed{s}.json" for s in SEEDS]
        if not all(f.exists() for f in fs):
            res["background"][model] = dict(status="incomplete"); continue
        R = [json.load(open(f)) for f in fs]
        row = {}
        for mode, get in (("benign", lambda r: r["trained"]), ("stratified", lambda r: r["stratified"]),
                          ("balanced", lambda r: r["balanced"])):
            g = [k for k, v in get(R[0])["share_attack_mean"].items() if v is not None]
            row[mode] = {k: float(np.mean([get(r)["share_attack_mean"][k] for r in R
                                           if get(r)["share_attack_mean"].get(k) is not None])) for k in g}
            row[f"ttl_largest_{mode}"] = max(row[mode], key=row[mode].get) == "ttl"
        res["background"][model] = row
    bg = res["background"].values()
    res["background_robust_stratified"] = (None if any("status" in v for v in bg) else
                                           all(v["ttl_largest_benign"] and v["ttl_largest_stratified"] for v in bg))
    res["background_ttl_largest_balanced"] = (None if any("status" in v for v in bg) else
                                              sum(v["ttl_largest_balanced"] for v in bg))
    for s in SEEDS:
        f = OUT / "support" / f"seed{s}.json"
        if f.exists():
            res["support"][f"seed{s}"] = {k: v for k, v in json.load(open(f)).items() if k not in ("env", "code_sha256")}
    for h in HYBRIDS:
        f = OUT / "cascade" / h / "seed0.json"
        if f.exists():
            J = json.load(open(f))
            res["cascade"][h] = [dict(upto=st["randomised_upto"], ttl=st["share_attack_mean"].get("ttl"),
                                      span=st["p_attack_explain_span"]) for st in J["steps"]]
    _save(res, OUT / "summary.json")
    L = ["# Attribution sanity checks (D15 rules; D15a corrected computation governs)", ""]
    for tag in ("corrected", "registered"):
        L += [f"## {tag} ({'fp32, fixed-rounds XGBoost' if tag == 'corrected' else 'bf16, early-stopping XGBoost'})",
              "", "| model | kind | trained TTL | randomised TTL | rho | rule a | TTL drop LB95 | rule b | PASS |",
              "|---|---|---|---|---|---|---|---|---|"]
        for mname, v in res[tag].items():
            if "passed" in v:
                L.append(f"| {mname} | {v['kind']} | {v['trained_mean']['ttl']:.3f} | {v['randomised_mean']['ttl']:.3f}"
                         f" | {v['spearman_rho']:.2f} | {v['rule_a_rho_le_0_5']} | {v['ttl_drop_lb95']:.3f} | "
                         f"{v['rule_b_lb_gt_0_10']} | **{v['passed']}** |")
            else:
                L.append(f"| {mname} | incomplete | | | | | | | |")
        c = res[f"{tag}_consequence"]
        L += ["", f"Hybrids passed: {c['hybrids_passed']}/6 -> {c['title_consequence']}", ""]
    L += [f"Trees 'same shortcut' claim (fixed-rounds arm governs): {res['trees_same_shortcut_claim']}",
          f"Background robust (TTL largest, benign and stratified, every model): {res['background_robust_stratified']}",
          f"Models with TTL largest under the class-balanced background: {res['background_ttl_largest_balanced']}"
          f"/{len(res['background'])}"]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", nargs="+", default=["randomisation", "background", "support", "cascade"])
    ap.add_argument("--models", nargs="+", default=DL_MODELS + TAB_MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args(argv)
    if a.summarise:
        summarise(); return
    for s in a.seeds:
        run_seed(s, a.checks, a.models)


if __name__ == "__main__":
    main()
