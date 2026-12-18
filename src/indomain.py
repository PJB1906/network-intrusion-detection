"""In-domain target controls for RQ4 transfer (docs/PREREGISTRATION.md section 6).

Models trained and tested INSIDE each external corpus (NF-ToN-IoT-v3, NF-CICIDS2018-v3) are the reference against which
the frozen UNSW-trained models are judged, family by family, on the SAME target test window.
Data: the full external memmaps of src/external.py (46 sign-log1p features, fine family codes, flow start times,
distinct-vector ids). No subsampling: every flow of every window is used (only --dry-run slices, see below).

Stages:  python -m src.indomain --corpus ton_iot|cicids2018 [both] --stage split|search|train|frozen [options]
  split   Once per corpus, seed-independent.
          1. De-duplicate on (distinct feature vector, fine family): keep the EARLIEST flow of each pair (smallest
             FLOW_START_MILLISECONDS, ties -> lowest row index; ToN-IoT is stored in time order, so this is also the
             first row; CIC-IDS2018 is not exactly time-sorted).
          2. Per-family chronological 60/20/20 split, every attack family and benign separately: sort by (start time,
             row), cut at floor(0.6 n) and floor(0.8 n), purge g = max(1, floor(0.005 n)) rows on EACH side of EACH cut.
          3. Support check: families with < 30 flows in any window are flagged and excluded from per-family
             comparisons (still reported one by one with Clopper-Pearson intervals). The matched families
             (train.MATCHED) are checked and printed BEFORE any training.
          -> data/processed/indomain_<corpus>/split.npz (row indices into the external memmaps) + split.json
  search  XGBoost, the 12 candidates of recipes.candidates("xgboost"), seed 100; selection on target-VALIDATION macro-F1
          over supported classes after the validation-fitted logit adjustment (decision.fit_tau), ties -> lowest index
          (same rule as src/search.py). The test window is never loaded. Resumable per candidate.
          -> data/processed/indomain_<corpus>/search_xgboost.json
  train   XGBoost (selected config) and the tuned MLP (config = the UNSW-temporal selection; NO target search), seeds
          0-4, via train.fit_tab / train.fit_dl. Decision rules fitted on the target VALIDATION window only.
          -> experiments/indomain/<corpus>/<model>/seed<k>.json (+ seed<k>.npz: per-row float32 val/test attack
             log-odds and per-(family, 15-min block) counts for the seeds x blocks bootstrap)
  frozen  Every UNSW clean_temporal model with a saved file (model.pt / model.xgb.json / model.lgb.txt / model.lr.npz),
          Random Forest re-trained deterministically from its saved config and seed, and the TTL rule, applied with
          the frozen UNSW transform and the frozen UNSW-validation thresholds to the SAME target test window, plus
          threshold-free per-family AUROC. A reload check compares the re-computed UNSW validation scores with the
          main study's saved outputs.npz.
          -> experiments/indomain/<corpus>/frozen/<model>/seed<k>.json (+ .npz)
Pipeline (identical to the main study, src/data.py): median imputation + standardisation fitted on the target TRAIN
window; XGBoost top-20 feature selection on the train window (data._select_features, random_state = seed); class
weights with the tuned power beta (inside fit_tab / fit_dl). Fitted per seed (as in the main study) and cached.
Labels: ToN-IoT = its 10 families (0 = Benign); CIC-IDS2018 = the 7 merged classes of store.CIC_MAP (order of
store.CIC_CLASSES). Fine family codes are kept for every per-family metric.
--dry-run: a tiny time slice (first --dry-n flows of every family in every window), few candidates/epochs, outputs
only under --out-root (default: a new temp dir). Code-path smoke test only; never a reported number.
"""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, gc, hashlib, json, pathlib, platform, subprocess, tempfile, time
import numpy as np

from . import external as EXT
from . import store
from . import train as T
from .data import apply_frozen_transform, prepare, _impute, _select_features, DATA_VERSION
from .decision import attack_logodds, fit_tau, fit_thresholds, apply_threshold, predict_adjusted, log_softmax
from .metrics import mc_metrics
from .models_dl import REGISTRY as DL, build as build_dl
from .protocol import PROTOCOLS
from .recipes import candidates, config_hash, SEARCH_SEED

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "experiments" / "indomain"
CORPORA = tuple(EXT.SOURCES)                 # ("ton_iot", "cicids2018")
INDOMAIN_VERSION = 1
MIN_FLOWS = 30                               # support rule (pre-registration s0 / s6)
N_FEATURES = 20                              # top-k by XGBoost gain, as clean_temporal
SEEDS = (0, 1, 2, 3, 4)
WINDOWS = ("train", "val", "test")
MODELS = ("xgboost", "mlp_tuned")
CHUNK = 1_000_000
EVAL_RNG = 20_000                            # rng seed offset of the randomised Neyman-Pearson rule at the threshold
FROZEN_PROTOCOL = "clean_temporal"
SPLIT_RULE = dict(
    dedup="(distinct feature vector id from external.build_unique, fine family); keep the earliest flow "
          "(FLOW_START_MILLISECONDS, ties -> lowest row index)",
    windows="per fine family (benign included): sort by (start time, row); train = [0, floor(0.6n) - g), "
            "val = [floor(0.6n) + g, floor(0.8n) - g), test = [floor(0.8n) + g, n)",
    purge="g = max(1, floor(0.005 n)) rows removed on each side of each cut (n = the family's de-duplicated rows)",
    support=f"families with < {MIN_FLOWS} flows in any window are flagged; excluded from per-family comparisons",
)


# ======================================================================================== small utilities
def _jdefault(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pathlib.Path):
        return str(o)
    return o.item() if hasattr(o, "item") else str(o)


def _atomic_json(obj, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_jdefault)
    os.replace(tmp, path)


def _atomic_npz(path, **arrays):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")       # ends in .npz -> numpy keeps the name
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _sha(*arrays):
    h = hashlib.sha1()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def _rel(p):
    p = pathlib.Path(p)
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _iso(ms):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ms // 1000)) + f".{int(ms) % 1000:03d}"


def _env():
    import scipy, sklearn, xgboost, lightgbm, torch
    git = None
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=10).stdout.strip() or None
    except Exception:
        pass
    return dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__, xgboost=xgboost.__version__,
                lightgbm=lightgbm.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), git_commit=git)


def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def split_dir(corpus):
    return PROC / f"indomain_{corpus}"


def class_map(corpus, families):
    """(training class names, lookup fine-family code -> training class code)."""
    assert families[0] == "Benign", families
    if corpus == "ton_iot":
        return list(families), np.arange(len(families), dtype=np.int64)
    classes = list(store.CIC_CLASSES)
    assert classes[0] == "Benign"
    return classes, np.array([classes.index(store.CIC_MAP[f]) for f in families], dtype=np.int64)


def window_bounds(n):
    """Per-family chronological 60/20/20 cut with purge gaps on the time-sorted rows 0..n-1.
    Returns (a, b, c, e, g): train = [0, a), val = [b, c), test = [e, n), purged = [a, b) + [c, e)."""
    c1, c2, g = (6 * n) // 10, (8 * n) // 10, max(1, (5 * n) // 1000)
    a, b = max(0, c1 - g), min(n, c1 + g)
    c = max(b, c2 - g)
    e = min(n, max(c, c2 + g))
    return a, b, c, e, g


def _fingerprint(corpus, rows):
    h = hashlib.sha1(corpus.encode())
    for w in WINDOWS:
        h.update(w.encode())
        h.update(np.ascontiguousarray(rows[w], dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


# ======================================================================================== stage 1: split
def build_split(corpus, save=True):
    t_start = time.time()
    _, _, cols = EXT.build_full(corpus)
    fam_mm, t_mm, families = EXT.build_family(corpus)
    _, inv_mm = EXT.build_unique(corpus)
    F = len(families)
    classes, lut = class_map(corpus, families)
    fam = np.asarray(fam_mm)                                  # int16 fine family code (0 = Benign)
    t = np.asarray(t_mm)                                      # int64 FLOW_START_MILLISECONDS
    inv = np.asarray(inv_mm)                                  # int32 distinct-vector id
    n = len(fam)
    n_vec = int(inv.max()) + 1
    # ---- 1. de-duplicate on (vector, family): earliest flow; ties -> lowest row (stable sort, stable np.unique)
    time_sorted = bool(np.all(t[1:] >= t[:-1]))
    order = None if time_sorted else np.argsort(t, kind="stable")
    key = inv.astype(np.int64) * F + fam
    _, first = np.unique(key if order is None else key[order], return_index=True)   # mergesort: first occurrence
    del key
    first.sort()
    kept = first if order is None else order[first]           # kept rows in (time, row) order
    del first, order
    famk = fam[kept]
    # ---- 2. per-family chronological windows with purge gaps
    n_raw = np.bincount(fam, minlength=F)
    win = {w: [] for w in WINDOWS + ("purged",)}
    table = []
    for f in range(F):
        rf = kept[famk == f]                                  # time-ordered rows of family f
        nf = len(rf)
        a, b, c, e, g = window_bounds(nf)
        parts = dict(train=rf[:a], val=rf[b:c], test=rf[e:], purged=np.concatenate([rf[a:b], rf[c:e]]))
        for w, r in parts.items():
            win[w].append(r)
        span = {w: [_iso(int(t[parts[w][0]])), _iso(int(t[parts[w][-1]]))] if len(parts[w]) else None for w in WINDOWS}
        ties = [f"{w1}->{w2}" for w1, w2 in (("train", "val"), ("val", "test"))
                if len(parts[w1]) and len(parts[w2]) and t[parts[w1][-1]] >= t[parts[w2][0]]]
        table.append(dict(family=families[f], code=f, train_class=classes[lut[f]], n_raw=int(n_raw[f]), n_dedup=nf,
                          gap=g, **{f"n_{w}": int(len(parts[w])) for w in WINDOWS + ("purged",)}, time_span=span,
                          same_start_ms_across_cut=ties))
    rows = {w: np.sort(np.concatenate(win[w])).astype(np.int64) for w in win}
    counts = {r["family"]: {w: r[f"n_{w}"] for w in WINDOWS} for r in table}
    flagged = [r["family"] for r in table if min(counts[r["family"]].values()) < MIN_FLOWS]
    supported = [families[f] for f in range(1, F) if families[f] not in flagged]
    # ---- 3. matched-family support check (BEFORE any training)
    matched = {}
    for u, fs in T.MATCHED.get(corpus, {}).items():
        mem = []
        for x in fs:
            c = counts.get(x)
            mem.append(dict(family=x, present=c is not None, **(c or {w: 0 for w in WINDOWS}),
                            passes=c is not None and min(c.values()) >= MIN_FLOWS))
        pooled = {w: int(sum(m[w] for m in mem)) for w in WINDOWS}
        matched[u] = dict(members=mem, all_members_pass=all(m["passes"] for m in mem), pooled=pooled,
                          pooled_passes=min(pooled.values()) >= MIN_FLOWS)
    # ---- diagnostics: label conflicts among kept rows; cross-window copies of feature vectors
    vk = inv[kept].astype(np.int64)
    att = famk != 0
    several = int((np.bincount(vk, minlength=n_vec) > 1).sum())
    both = int(((np.bincount(vk[att], minlength=n_vec) > 0) & (np.bincount(vk[~att], minlength=n_vec) > 0)).sum())
    _, cnt_lbl = np.unique(vk * len(classes) + lut[famk], return_counts=True)
    conflicts = dict(vectors_in_several_families=several, vectors_benign_and_attack=both,
                     extra_rows_same_training_label=int((cnt_lbl - 1).sum()),
                     note="dedup is per (vector, fine family): a vector may remain once per family. "
                          "extra_rows_same_training_label > 0 only for CIC (fine families merged into one class).")
    del vk, att, cnt_lbl

    def keys(r, kind):
        v = inv[r].astype(np.int64)
        if kind == "any":
            return v
        if kind == "label":
            return v * len(classes) + lut[fam[r]]
        return v * 2 + (fam[r] != 0)

    cross, novel = {}, {}
    for w in ("val", "test"):
        fw = fam[rows[w]]
        cross[w] = {}
        for kind in ("any", "label", "binary"):
            m = np.isin(keys(rows[w], kind), keys(rows["train"], kind))
            per = np.bincount(fw[m], minlength=F)
            cross[w][kind] = dict(total=int(m.sum()), by_family={families[f]: int(per[f]) for f in range(F)})
            if kind == "any":
                novel[w] = ~m
    cross["definition"] = ("number of val/test-window flows whose feature vector also occurs in the TRAIN window: "
                           "any = with any family; label = with the same training label; binary = with the same "
                           "benign/attack label")
    t_min, t_max = int(t.min()), int(t.max())
    n_blocks = (t_max - t_min) // T.BLOCK_MS + 1
    blk_test = ((t[rows["test"]] - t_min) // T.BLOCK_MS).astype(np.int32)
    fp = _fingerprint(corpus, rows)
    meta = dict(indomain_version=INDOMAIN_VERSION, corpus=corpus, source=EXT.SOURCES[corpus], fingerprint=fp,
                created=time.strftime("%Y-%m-%d %H:%M:%S"), rule=SPLIT_RULE, min_flows=MIN_FLOWS, cols=list(cols),
                n_rows=int(n), n_distinct_vectors=n_vec, file_time_sorted=time_sorted, n_kept=int(len(kept)),
                n_removed_duplicates=int(n - len(kept)), families=list(families), classes=classes,
                class_of_family=lut.tolist(), window_sizes={w: int(len(r)) for w, r in rows.items()},
                counts=counts, flagged=flagged, supported_attack_families=supported,
                benign_supported=families[0] not in flagged, matched=matched, per_family=table,
                label_conflicts=conflicts, cross_window=cross,
                n_test_novel_vs_train=int(novel["test"].sum()), n_val_novel_vs_train=int(novel["val"].sum()),
                block_ms=T.BLOCK_MS, t_min_ms=t_min, n_blocks=int(n_blocks), seconds=round(time.time() - t_start, 1))
    if save:
        d = split_dir(corpus)
        _atomic_npz(d / "split.npz", **{f"rows_{w}": r for w, r in rows.items()},
                    fam_test=fam[rows["test"]].astype(np.int16), blk_test=blk_test, test_novel=novel["test"],
                    val_novel=novel["val"], meta=np.array(json.dumps(meta, default=_jdefault)))
        _atomic_json(meta, d / "split.json")
    print_support(meta)
    if save:
        print(f"saved {_rel(split_dir(corpus) / 'split.npz')} + split.json (fingerprint {fp})", flush=True)
    return meta


def print_support(meta):
    print(f"\n=== {meta['corpus']}: {meta['n_rows']:,} flows -> {meta['n_kept']:,} after (vector, family) "
          f"de-duplication ({meta['n_removed_duplicates']:,} removed); per-family chronological 60/20/20, "
          f"purge max(1, floor(0.5%)) rows per side of each cut", flush=True)
    print(f"{'family':26s} {'class':13s} {'raw':>11s} {'dedup':>10s} {'train':>10s} {'val':>9s} {'test':>9s} "
          f"{'purged':>7s} {'gap':>6s}  flag")
    for r in meta["per_family"]:
        flag = f"< {MIN_FLOWS} in a window: excluded from per-family metrics" if r["family"] in meta["flagged"] else ""
        if r["same_start_ms_across_cut"]:
            flag += (" | " if flag else "") + "same start ms across " + ",".join(r["same_start_ms_across_cut"])
        print(f"{r['family']:26s} {r['train_class']:13s} {r['n_raw']:>11,} {r['n_dedup']:>10,} {r['n_train']:>10,} "
              f"{r['n_val']:>9,} {r['n_test']:>9,} {r['n_purged']:>7,} {r['gap']:>6,}  {flag}")
    ws = meta["window_sizes"]
    print(f"{'TOTAL':26s} {'':13s} {meta['n_rows']:>11,} {meta['n_kept']:>10,} {ws['train']:>10,} {ws['val']:>9,} "
          f"{ws['test']:>9,} {ws['purged']:>7,}")
    lc, cw = meta["label_conflicts"], meta["cross_window"]
    print(f"label conflicts: {lc['vectors_in_several_families']:,} vectors in >1 family "
          f"({lc['vectors_benign_and_attack']:,} benign+attack); extra same-label rows "
          f"{lc['extra_rows_same_training_label']:,}")
    print(f"test flows whose vector occurs in train: any {cw['test']['any']['total']:,} | same label "
          f"{cw['test']['label']['total']:,} | same binary label {cw['test']['binary']['total']:,}  "
          f"(test novel vs train: {meta['n_test_novel_vs_train']:,} of {ws['test']:,})")
    print(f"Matched-family support check (>= {MIN_FLOWS} flows in EVERY window), before any training:")
    for u, v in meta["matched"].items():
        for m in v["members"]:
            print(f"  UNSW {u:15s} <- {m['family']:26s} train {m['train']:>9,}  val {m['val']:>8,}  "
                  f"test {m['test']:>8,}   {'PASS' if m['passes'] else 'FAIL'}")
        p = v["pooled"]
        print(f"  UNSW {u:15s}    pooled{'':20s} train {p['train']:>9,}  val {p['val']:>8,}  test {p['test']:>8,}   "
              f"{'PASS' if v['pooled_passes'] else 'FAIL'} (all members pass: {v['all_members_pass']})")
    print(f"flagged (< {MIN_FLOWS} in some window): {meta['flagged'] or 'none'}", flush=True)


def load_split(corpus, verify=True):
    f = split_dir(corpus) / "split.npz"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing: run `python -m src.indomain --corpus {corpus} --stage split` first")
    with np.load(f) as z:
        meta = json.loads(str(z["meta"]))
        S = {k: z[k] for k in z.files if k != "meta"}
    if meta.get("indomain_version") != INDOMAIN_VERSION:
        raise RuntimeError(f"{f}: indomain_version {meta.get('indomain_version')} != {INDOMAIN_VERSION}; re-run split")
    if verify and _fingerprint(corpus, {w: S[f"rows_{w}"] for w in WINDOWS}) != meta["fingerprint"]:
        raise RuntimeError(f"{f}: row-index fingerprint mismatch")
    S["meta"], S["lut"] = meta, np.array(meta["class_of_family"], dtype=np.int64)
    return S


# ======================================================================================== data for one seed
def _dry_slice(rows, fam_mm, t_mm, n_per_family):
    """DRY RUN ONLY: the first n flows (in time) of every family in a window. Never used for a reported number."""
    fam, t = np.asarray(fam_mm[rows]), np.asarray(t_mm[rows])
    keep = []
    for f in np.unique(fam):
        i = np.flatnonzero(fam == f)
        keep.append(i[np.lexsort((rows[i], t[i]))][:n_per_family])
    return np.sort(rows[np.concatenate(keep)]) if keep else rows[:0]


def _test_aux(S, rows):
    """Family code, 15-min block and novelty flag of the given test-window rows (aligned with S['rows_test'])."""
    pos = np.searchsorted(S["rows_test"], rows)
    assert len(rows) == 0 or (pos.max() < len(S["rows_test"]) and np.array_equal(S["rows_test"][pos], rows))
    return S["fam_test"][pos].astype(np.int64), S["blk_test"][pos], S["test_novel"][pos]


def _gather(x_mm, rows, chunk=CHUNK):
    out = np.empty((len(rows), x_mm.shape[1]), np.float32)
    for s in range(0, len(rows), chunk):
        out[s:s + chunk] = np.asarray(x_mm[rows[s:s + chunk]])
    return out


def _transform(x_mm, rows, tf, chunk=CHUNK):
    out = np.empty((len(rows), len(tf["tf_feat_idx"])), np.float32)
    for s in range(0, len(rows), chunk):
        out[s:s + chunk] = apply_frozen_transform(np.asarray(x_mm[rows[s:s + chunk]]), tf)
    return out


def target_transform(S, seed, rows_train, x_mm, fam_mm, cache_dir):
    """Median imputation + standardisation + XGBoost top-20 selection fitted on the target TRAIN window, with the
    exact operations of data._build for the clean protocols; cached per (train rows, seed).
    Returns (tf dict for data.apply_frozen_transform, transformed train matrix or None when loaded from cache)."""
    rsha = _sha(rows_train)
    f = pathlib.Path(cache_dir) / f"tf_s{seed}.npz"
    if f.exists():
        with np.load(f) as z:
            m = json.loads(str(z["meta"]))
            if (m.get("indomain_version") == INDOMAIN_VERSION and m.get("rows_train_sha") == rsha
                    and m.get("seed") == seed):
                return dict(tf_med=z["tf_med"], tf_mu=z["tf_mu"], tf_sd=z["tf_sd"], tf_feat_idx=z["tf_feat_idx"],
                            meta=m), None
    t0 = time.time()
    xf = _gather(x_mm, rows_train)
    yf = S["lut"][np.asarray(fam_mm[rows_train]).astype(np.int64)]
    med = np.nanmedian(xf, axis=0)
    med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
    xf = _impute(xf, med)
    mu, sd = xf.mean(0).astype(np.float32), xf.std(0).astype(np.float32)
    sd = np.where(sd < 1e-8, 1.0, sd).astype(np.float32)
    xf -= mu                                                  # in place: same float32 values as (xf - mu) / sd
    xf /= sd
    fidx, gains = _select_features(xf, yf, N_FEATURES, seed)
    cols = S["meta"]["cols"]
    meta = dict(indomain_version=INDOMAIN_VERSION, seed=seed, rows_train_sha=rsha, n_train=int(len(rows_train)),
                features=[cols[j] for j in fidx],
                feature_gains=None if gains is None else {cols[j]: float(gains[j]) for j in fidx},
                fitted_on="target TRAIN window", seconds=round(time.time() - t0, 1))
    _atomic_npz(f, tf_med=med, tf_mu=mu, tf_sd=sd, tf_feat_idx=fidx, meta=np.array(json.dumps(meta)))
    x_train = np.ascontiguousarray(xf[:, fidx])               # == apply_frozen_transform(raw train rows)
    del xf
    return dict(tf_med=med, tf_mu=mu, tf_sd=sd, tf_feat_idx=fidx, meta=meta), x_train


def load_target(corpus, S, seed, parts, cache_dir, dry_n=None):
    x_mm, _, cols = EXT.build_full(corpus)
    assert list(cols) == S["meta"]["cols"]
    fam_mm, t_mm, _ = EXT.build_family(corpus)
    rows = {w: S[f"rows_{w}"] for w in WINDOWS}
    if dry_n:
        rows = {w: _dry_slice(r, fam_mm, t_mm, dry_n) for w, r in rows.items()}
    tf, x_train = target_transform(S, seed, rows["train"], x_mm, fam_mm, cache_dir)
    d = dict(tf=tf, features=tf["meta"]["features"])
    for w in parts:
        r = rows[w]
        d[f"x_{w}"] = x_train if (w == "train" and x_train is not None) else _transform(x_mm, r, tf)
        fam = np.asarray(fam_mm[r]).astype(np.int64)
        d[f"fam_{w}"], d[f"y_{w}"], d[f"row_{w}"] = fam, S["lut"][fam], r
    del x_train
    return d


# ======================================================================================== evaluation
def _cp(k, n, alpha=0.05):
    """Clopper-Pearson interval for k successes out of n."""
    from scipy.stats import beta
    k, n = int(k), int(n)
    if n <= 0:
        return None
    lo = 0.0 if k <= 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def _rank(score, pos, neg):
    """Exact AUROC / average precision (train._weighted_rank_metrics) of pos vs neg rows; non-finite scores dropped."""
    m = (pos | neg) & np.isfinite(score)
    if not (pos & m).any() or not (neg & m).any():
        return None, None
    return T._weighted_rank_metrics(score[m], pos[m].astype(np.float64), neg[m].astype(np.float64))


def summarise(score, fam, preds, S):
    """Per-family test-window metrics. score: attack log-odds; fam: fine family codes; preds: rule -> bool decisions."""
    meta = S["meta"]
    families, F = meta["families"], len(meta["families"])
    supported = set(meta["supported_attack_families"])
    n_f = np.bincount(fam, minlength=F)
    ben = fam == 0
    auroc, ap = _rank(score, ~ben, ben)
    fams = {}
    for f in range(1, F):
        if n_f[f]:
            fams[families[f]] = dict(n=int(n_f[f]), supported=families[f] in supported,
                                     auroc_vs_benign=_rank(score, fam == f, ben)[0])
    matched = {}
    for u, fs in T.MATCHED.get(meta["corpus"], {}).items():
        codes = [families.index(x) for x in fs if x in families]
        mm = np.isin(fam, codes)
        matched[u] = dict(members=[families[c] for c in codes],
                          members_supported=[families[c] for c in codes if families[c] in supported],
                          n=int(mm.sum()), auroc_vs_benign_pooled=_rank(score, mm, ben)[0])
    rules = {}
    for k, pr in preds.items():
        p_f = np.bincount(fam[pr], minlength=F)
        dr = {families[f]: dict(dr=float(p_f[f] / n_f[f]), k=int(p_f[f]), n=int(n_f[f]), ci95=_cp(p_f[f], n_f[f]),
                                supported=families[f] in supported) for f in range(1, F) if n_f[f]}
        big = [x for x in dr if dr[x]["n"] >= MIN_FLOWS]
        sup = [x for x in dr if dr[x]["supported"]]
        n_att = int(n_f[1:].sum())
        rules[k] = dict(
            benign_fpr=float(p_f[0] / n_f[0]) if n_f[0] else None, benign_fp=int(p_f[0]),
            benign_fpr_ci95=_cp(p_f[0], n_f[0]), dr_by_family=dr,
            macro_dr=float(np.mean([dr[x]["dr"] for x in big])) if big else None, macro_dr_families=big,
            macro_dr_supported=float(np.mean([dr[x]["dr"] for x in sup])) if sup else None,
            macro_dr_supported_families=sup,
            dr_all_attacks=float(p_f[1:].sum() / n_att) if n_att else None,
            matched_dr_pooled={u: (float(sum(p_f[families.index(x)] for x in v["members"]) / v["n"]) if v["n"]
                                   else None) for u, v in matched.items()})
    return dict(n=int(len(fam)), n_benign=int(n_f[0]), n_attack=int(n_f[1:].sum()),
                n_nonfinite_scores=int((~np.isfinite(score)).sum()), auroc=auroc, pr_auc=ap, families=fams,
                matched=matched, rules=rules)


def evaluate_window(score, fam, blk, novel, rules, seed, S):
    """Apply frozen rules to the test window; per-family metrics on all rows (primary) and on the rows whose feature
    vector never occurs in the target train window (descriptive); per-(family, 15-min block) counts for the bootstrap."""
    score = np.asarray(score, np.float64)
    rng = np.random.default_rng(EVAL_RNG + seed)
    preds = {k: apply_threshold(score, r, rng).astype(bool) for k, r in rules.items()}
    out = summarise(score, fam, preds, S)
    if novel is not None and novel.any():
        sub = summarise(score[novel], fam[novel], {k: p[novel] for k, p in preds.items()}, S)
        sub["definition"] = "test-window flows whose feature vector never occurs in the target TRAIN window"
        out["sub_novel_vs_train"] = sub
    key = fam.astype(np.int64) * S["meta"]["n_blocks"] + blk
    uk, inv = np.unique(key, return_inverse=True)
    arrays = dict(block_keys=uk, block_tot=np.bincount(inv, minlength=len(uk)).astype(np.int64),
                  **{f"block_pos_{k}": np.bincount(inv[p], minlength=len(uk)).astype(np.int64)
                     for k, p in preds.items()})
    return out, arrays


def _brief(ev, rule_keys=("max_ba", "fpr_0.001")):
    fam_s = ", ".join(f"{f}:{v['auroc_vs_benign']:.3f}" if v["auroc_vs_benign"] is not None else f"{f}:-"
                      for f, v in ev["families"].items() if v["supported"])
    parts = [f"AUROC {ev['auroc']:.4f}" if ev["auroc"] is not None else "AUROC -"]
    for k in rule_keys:
        r = ev["rules"].get(k)
        if r:
            parts.append(f"{k}: FPR {r['benign_fpr']:.2e} macroDR {r['macro_dr']:.3f}" if r["macro_dr"] is not None
                         else f"{k}: FPR {r['benign_fpr']:.2e}")
    return " | ".join(parts) + f" | family AUROC {fam_s}"


def _done(path, expect):
    path = pathlib.Path(path)
    if not path.exists() or not path.with_suffix(".npz").exists():
        return False
    try:
        r = json.load(open(path))
    except Exception:
        return False
    return all(r.get(k) == v for k, v in expect.items())


def _cache_dir(corpus, a):
    return (a.out_root / "_cache" / corpus) if a.dry_run else split_dir(corpus)


def _log_prior(y, C):
    return np.log(np.maximum(np.bincount(y, minlength=C) / len(y), 1e-12))


# ======================================================================================== stage 2: search
def stage_search(corpus, a):
    S = load_split(corpus)
    meta, fp = S["meta"], S["meta"]["fingerprint"]
    cache = _cache_dir(corpus, a)
    out, part = cache / "search_xgboost.json", cache / "search_xgboost.partial.json"
    seed = SEARCH_SEED
    cands = candidates("xgboost")
    if a.dry_run:
        cands = cands[:a.dry_cands]
    if out.exists() and not a.force:
        r = json.load(open(out))
        if r.get("split_fingerprint") == fp and r.get("n_candidates") == len(cands):
            print(f"[{corpus}] search done already: selected candidate {r['selected_index']} ({_rel(out)})")
            return r
    rows = []
    if part.exists() and not a.force:
        p = json.load(open(part))
        if p.get("split_fingerprint") == fp:
            rows = [r for r in p["rows"] if r["index"] < len(cands)
                    and r["config_hash"] == config_hash(cands[r["index"]])]
    done = {r["index"] for r in rows}
    C = len(meta["classes"])
    t0 = time.time()
    d = load_target(corpus, S, seed, ("train", "val"), cache, a.dry_n if a.dry_run else None)
    log_prior = _log_prior(d["y_train"], C)
    print(f"[{corpus}] search: train {len(d['y_train']):,} / val {len(d['y_val']):,} flows, features {d['features']} "
          f"(data {time.time() - t0:.0f}s); test window NOT loaded", flush=True)
    for i, cfg in enumerate(cands):
        if i in done:
            continue
        T.set_seed(seed)
        t1 = time.time()
        M, info = T.fit_tab("xgboost", d, cfg, seed, C)
        fit_s = time.time() - t1
        lp = M.logp(d["x_val"])
        tau = fit_tau(lp, d["y_val"], log_prior)
        adj = mc_metrics(d["y_val"], predict_adjusted(lp, log_prior, tau["tau"]), C)
        raw = mc_metrics(d["y_val"], lp.argmax(1), C)
        rows.append(dict(index=i, config=cfg, config_hash=config_hash(cfg), val_mf1_sup_adj=adj["macro_f1_supported"],
                         val_mf1_sup_raw=raw["macro_f1_supported"], val_macro_recall_adj=adj["macro_recall"],
                         tau=tau["tau"], supported_val_classes=tau["supported"], n_trees=info["n_trees"],
                         fit_seconds=round(fit_s, 1), seconds=round(time.time() - t1, 1)))
        _atomic_json(dict(split_fingerprint=fp, rows=rows), part)
        print(f"  [{corpus}] xgboost cand {i}: val macroF1_sup(adj)={adj['macro_f1_supported']:.4f} "
              f"trees={info['n_trees']} ({time.time() - t1:.0f}s)", flush=True)
        del M, lp
        _free_gpu()
    rows.sort(key=lambda r: r["index"])
    vals = np.array([r["val_mf1_sup_adj"] if r["val_mf1_sup_adj"] is not None else -1.0 for r in rows])
    sel = int(rows[int(np.flatnonzero(vals == vals.max())[0])]["index"])
    res = dict(indomain_version=INDOMAIN_VERSION, corpus=corpus, model="xgboost", search_seed=seed,
               split_fingerprint=fp, features=d["features"], n_candidates=len(cands), selected_index=sel,
               candidates=cands, rows=rows,
               selection="target VALIDATION macro-F1 over supported classes (>= 30 validation flows) after the "
                         "validation-fitted logit adjustment (decision.fit_tau); ties -> lowest index (src/search.py)",
               test_window_used=False, dry_run=bool(a.dry_run), env=_env(), seconds=round(time.time() - t0, 1))
    _atomic_json(res, out)
    part.unlink(missing_ok=True)
    print(f"[{corpus}] selected candidate {sel} -> {_rel(out)}", flush=True)
    return res


# ======================================================================================== stage 3: train
def _xgb_config(corpus, S, a):
    f = _cache_dir(corpus, a) / "search_xgboost.json"
    if f.exists():
        s = json.load(open(f))
        if s.get("split_fingerprint") != S["meta"]["fingerprint"]:
            raise RuntimeError(f"{f} was run on a different split; re-run --stage search")
        i = s["selected_index"]
        return s["candidates"][i], f"target search (B={s['n_candidates']}, seed {s['search_seed']}, target validation): candidate {i}"
    if a.dry_run:
        return dict(candidates("xgboost")[0]), "DRY RUN: anchor candidate 0 (no search file)"
    raise FileNotFoundError(f"{f} missing: run `python -m src.indomain --corpus {corpus} --stage search` first")


def _mlp_config(a):
    try:
        i, cfg = T.selected_config("unsw_temporal", "mlp_tuned")
        return cfg, (f"UNSW temporal selection, candidate {i} (experiments/search_v5/unsw_temporal/mlp_tuned.json); "
                     "NOT re-tuned on the target (pre-registration s6: tuned MLP, no target search)")
    except FileNotFoundError:
        if a.dry_run:
            return dict(candidates("mlp_tuned")[0]), "DRY RUN: anchor candidate 0 (unsw_temporal search not finished)"
        raise


def stage_train(corpus, a):
    S = load_split(corpus)
    meta, fp = S["meta"], S["meta"]["fingerprint"]
    cache = _cache_dir(corpus, a)
    C = len(meta["classes"])
    cfgs = {}
    if "xgboost" in a.models:
        cfgs["xgboost"] = _xgb_config(corpus, S, a)
    if "mlp_tuned" in a.models:
        cfgs["mlp_tuned"] = _mlp_config(a)
    for seed in a.seeds:
        outs = {m: a.out_root / corpus / m / f"seed{seed}.json" for m in a.models}
        expect = {m: dict(indomain_version=INDOMAIN_VERSION, split_fingerprint=fp, config_hash=config_hash(cfgs[m][0]),
                          dry_run=bool(a.dry_run)) for m in a.models}
        todo = [m for m in a.models if a.force or not _done(outs[m], expect[m])]
        if not todo:
            print(f"[{corpus}] seed {seed}: done already ({', '.join(a.models)})")
            continue
        T.set_seed(seed)
        t0 = time.time()
        d = load_target(corpus, S, seed, WINDOWS, cache, a.dry_n if a.dry_run else None)
        fam_t, blk_t, nov_t = _test_aux(S, d["row_test"])
        assert np.array_equal(fam_t, d["fam_test"])
        log_prior = _log_prior(d["y_train"], C)
        data_s = time.time() - t0
        print(f"[{corpus}] seed {seed}: train {len(d['y_train']):,} / val {len(d['y_val']):,} / test "
              f"{len(d['y_test']):,}; features {d['features']} ({data_s:.0f}s)", flush=True)
        for model in todo:
            cfg, src = cfgs[model]
            T.set_seed(seed)
            t1 = time.time()
            notes = []
            if model == "xgboost":
                M, info = T.fit_tab("xgboost", d, cfg, seed, C)
            else:
                M, info, p4 = T.fit_dl("mlp_tuned", d, cfg, seed, C, "val", max_epochs=a.max_epochs)
                del p4
                notes.append("train.fit_dl was called with p4_part='val': the test window is never read during "
                             "training; the checkpoint is chosen on validation macro-F1 and the test window is "
                             "scored once, after training.")
            fit_s = time.time() - t1
            lp_val = M.logp(d["x_val"])
            s_val = attack_logodds(lp_val)
            tau = fit_tau(lp_val, d["y_val"], log_prior)
            rules = fit_thresholds(s_val, d["y_val"])
            t2 = time.time()
            lp_test = M.logp(d["x_test"])                         # the test window is scored ONCE per final config
            infer_s = time.time() - t2
            s_test = attack_logodds(lp_test)
            ev, arrays = evaluate_window(s_test, fam_t, blk_t, nov_t, rules, seed, S)
            ev["mc"] = dict(adj=mc_metrics(d["y_test"], predict_adjusted(lp_test, log_prior, tau["tau"]), C),
                            raw=mc_metrics(d["y_test"], lp_test.argmax(1), C))
            info = dict(info, fit_seconds=round(fit_s, 1), test_inference_seconds=round(infer_s, 2),
                        latency_us_per_flow=1e6 * infer_s / max(len(s_test), 1), data_seconds=round(data_s, 1))
            if model == "mlp_tuned" and not src.startswith("DRY RUN"):
                notes.append("MLP configuration taken from the UNSW-temporal search; no target search (stated).")
            if a.dry_run:
                notes.append(f"DRY RUN on a tiny time slice (first {a.dry_n} flows per family and window); "
                             f"max_epochs={a.max_epochs}; NOT a reported number.")
            res = dict(indomain_version=INDOMAIN_VERSION, stage="train", corpus=corpus, model=model, seed=seed,
                       split_fingerprint=fp, dry_run=bool(a.dry_run), config=cfg, config_hash=config_hash(cfg),
                       config_source=src, notes=notes, classes=meta["classes"], families=meta["families"],
                       features=d["features"], transform=d["tf"]["meta"], n_classes=C,
                       n=dict(train=len(d["y_train"]), val=len(d["y_val"]), test=len(d["y_test"])),
                       class_counts_train=np.bincount(d["y_train"], minlength=C).tolist(),
                       train_info=info, decision=dict(fitted_on="target VALIDATION window", tau=tau, rules=rules),
                       val=dict(adj=mc_metrics(d["y_val"], predict_adjusted(lp_val, log_prior, tau["tau"]), C)),
                       test=ev, env=_env(), seconds=round(time.time() - t1, 1))
            _atomic_npz(outs[model].with_suffix(".npz"), score_val=s_val.astype(np.float32),
                        score_test=s_test.astype(np.float32), row_test=d["row_test"], **arrays)
            _atomic_json(res, outs[model])                           # JSON last = completion marker
            print(f"  [{corpus}] {model} s{seed}: {_brief(ev)} (fit {fit_s:.0f}s) -> {_rel(outs[model])}", flush=True)
            del M, lp_val, lp_test
            _free_gpu()
        del d
        gc.collect()


# ======================================================================================== stage 4: frozen
def discover_frozen(src_root, seeds, tag=None, only=None):
    """Saved UNSW clean_temporal models: (found entries, skipped entries with reasons)."""
    base = pathlib.Path(src_root) / FROZEN_PROTOCOL
    found, skipped = [], []
    if not base.exists():
        return found, [dict(model=None, seed=None, reason=f"{base} does not exist")]
    sfx = f"@{tag}" if tag else ""
    for mdir in sorted(p for p in base.iterdir() if p.is_dir()):
        model = mdir.name
        if only and model not in only:
            continue
        for s in seeds:
            sd = mdir / f"seed{s}{sfx}"
            if not (sd / "metrics.json").exists():
                if sd.exists():
                    skipped.append(dict(model=model, seed=s, reason="no metrics.json (run incomplete)"))
                continue
            if model in DL and (sd / "model.pt").exists():
                kind = "dl"
            elif model == "xgboost" and (sd / "model.xgb.json").exists():
                kind = "xgboost"
            elif model == "lightgbm" and (sd / "model.lgb.txt").exists():
                kind = "lightgbm"
            elif model == "logistic_regression" and (sd / "model.lr.npz").exists():
                kind = "logistic_regression"
            elif model == "random_forest":
                kind = "rf_retrain"
            elif model == "ttl_rule":
                kind = "ttl_rule"
            else:
                err = sd / "model_save_error.txt"
                skipped.append(dict(model=model, seed=s, reason=(f"model save error: {err.read_text()[:300]}"
                                                                 if err.exists() else "no saved model file")))
                continue
            found.append(dict(model=model, seed=s, kind=kind, dir=sd))
    return found, skipped


def _check_source(m, seed):
    probs = []
    if m.get("protocol") != FROZEN_PROTOCOL:
        probs.append(f"protocol {m.get('protocol')} != {FROZEN_PROTOCOL}")
    if m.get("seed") != seed:
        probs.append(f"seed {m.get('seed')} != {seed}")
    if m.get("data", {}).get("version") != DATA_VERSION:
        probs.append(f"data version {m.get('data', {}).get('version')} != {DATA_VERSION}")
    if m.get("train_version") != T.TRAIN_VERSION:
        probs.append(f"train_version {m.get('train_version')} != {T.TRAIN_VERSION}")
    if not m.get("train_info", {}).get("rules"):
        probs.append("no frozen validation rules in train_info")
    return probs


def _pad(lp, present, C):
    out = np.full((len(lp), C), T.NEG_LOGP)
    out[:, np.asarray(present)] = lp
    return out


def _margin_logp(z):
    z = np.asarray(z, np.float64)
    if z.ndim == 1:                                           # binary objective: margin = log-odds of class 1
        z = np.stack([np.zeros_like(z), z], 1)
    return log_softmax(z)


def _rules_equal(r1, r2, tol=1e-9):
    if set(r1) != set(r2):
        return False
    for k in r1:
        for f in ("t", "gamma"):
            x, y = float(r1[k][f]), float(r2[k][f])
            if not (x == y or abs(x - y) <= tol * max(1.0, abs(x))):
                return False
    return True


def _reload_check(run_dir, d_unsw, val_score, rules):
    """Re-computed UNSW validation scores vs the main study's saved float32 val_score (outputs.npz)."""
    f = pathlib.Path(run_dir) / "outputs.npz"
    if not f.exists():
        return dict(available=False, ok=None, reason="no outputs.npz")
    with np.load(f) as z:
        if "val_score" not in z.files:
            return dict(available=False, ok=None, reason="no val_score in outputs.npz")
        saved, rows = z["val_score"].astype(np.float64), z["val_row"] if "val_row" in z.files else None
    if rows is not None and not np.array_equal(rows, d_unsw["row_val"]):
        return dict(available=True, ok=False, reason="UNSW validation rows differ from the saved run (split changed)")
    if len(saved) != len(val_score):
        return dict(available=True, ok=False, reason=f"length {len(saved)} != {len(val_score)}")
    new32 = val_score.astype(np.float32).astype(np.float64)
    diff = np.abs(saved - new32)
    both_nan = np.isnan(saved) & np.isnan(new32)
    diff[both_nan] = 0.0
    mx = float(np.nanmax(diff)) if len(diff) else 0.0
    t = rules["max_ba"]["t"]
    flips = int(((saved > t) != (new32 > t)).sum())
    return dict(available=True, ok=bool(mx <= 1e-3 and np.isfinite(mx)), n=int(len(saved)), max_abs_diff=mx,
                n_max_ba_decision_flips=flips, tolerance=1e-3)


def frozen_scorer(e, m, d_unsw, seed):
    """Returns (fn: sign-log1p rows in UNSW meta.cols order -> float64 attack log-odds, rules, extra info)."""
    kind, model, sd = e["kind"], e["model"], pathlib.Path(e["dir"])
    info, meta = m["train_info"], m["data"]
    C, k = len(meta["classes"]), len(meta["features"])
    rules = info["rules"]
    present = np.flatnonzero(np.asarray(meta["class_counts_train"]) > 0)
    extra = dict(kind=kind)
    if kind == "ttl_rule":
        direc = info.get("direction")
        if direc not in ("attack if MIN_TTL >= t", "attack if MIN_TTL <= t"):
            raise ValueError(f"unknown TTL direction {direc!r}")
        sign = 1.0 if direc == "attack if MIN_TTL >= t" else -1.0
        j = meta["cols"].index("MIN_TTL")
        fn = lambda xs: sign * np.rint(np.expm1(np.abs(xs[:, j])) * np.sign(xs[:, j])).astype(np.float64)
        val_score = sign * np.asarray(d_unsw["ttl_val"], np.float64)
        extra.update(direction=direc, score="sign * raw MIN_TTL = rint(expm1(|slog|)) * sign(slog)")
    else:
        if kind == "dl":
            import torch
            net = build_dl(model, k, C, info["config"])
            net.load_state_dict(torch.load(sd / "model.pt", map_location="cpu", weights_only=True))
            M = T.DLModel(net.to("cuda"))
            lp = M.logp
            extra["n_params"] = int(sum(p.numel() for p in net.parameters()))
        elif kind == "xgboost":
            import xgboost as xgb
            bst = xgb.Booster()
            bst.load_model(str(sd / "model.xgb.json"))
            bst.set_param({"device": "cuda"})
            n_trees = int(info["n_trees"])
            best = bst.attr("best_iteration")
            extra.update(n_trees_used=n_trees, booster_best_iteration=None if best is None else int(best),
                         booster_rounds=int(bst.num_boosted_rounds()),
                         note="saved booster holds every round incl. the early-stopping tail; scored with "
                              "iteration_range=(0, n_trees) as the sklearn wrapper did in the main study")
            if best is not None and int(best) + 1 != n_trees:
                extra["warning"] = f"booster best_iteration+1={int(best) + 1} != train_info.n_trees={n_trees}"

            def lp(x):
                z = bst.inplace_predict(np.ascontiguousarray(x), iteration_range=(0, n_trees), predict_type="margin")
                return _pad(_margin_logp(z), present, C)
        elif kind == "lightgbm":
            import lightgbm as lgb
            bst = lgb.Booster(model_file=str(sd / "model.lgb.txt"))
            n_trees = info.get("n_trees")
            num_it = int(n_trees) if n_trees and int(n_trees) > 0 else None
            extra.update(n_trees_used=num_it, booster_rounds=int(bst.current_iteration()))
            lp = lambda x: _pad(_margin_logp(bst.predict(x, raw_score=True, num_iteration=num_it)), present, C)
        elif kind == "logistic_regression":
            with np.load(sd / "model.lr.npz") as z:
                W, b, present_lr = z["W"], z["b"], z["present"]
            lp = lambda x: _pad(log_softmax(np.asarray(x, np.float64) @ W + b), present_lr, C)
        elif kind == "rf_retrain":
            T.set_seed(seed)
            t0 = time.time()
            M, _ = T.fit_tab("random_forest", d_unsw, info["config"], seed, C)
            extra["retrain_seconds"] = round(time.time() - t0, 1)
            lp = M.logp
        else:
            raise KeyError(kind)
        fn = lambda xs: attack_logodds(lp(apply_frozen_transform(xs, d_unsw)))
        val_score = attack_logodds(lp(d_unsw["x_val"]))
    if kind == "rf_retrain":                                 # rules of the re-trained model, re-fitted on UNSW val
        refit = fit_thresholds(val_score, d_unsw["y_val"])
        extra.update(rules_saved=rules, rules_refit_equal_saved=_rules_equal(refit, rules),
                     rules_note="Random Forest is not saved by train.py; it is re-trained with the saved config and "
                                "seed, and its thresholds are re-fitted on the same UNSW validation split")
        rules = refit
    extra["reload_check"] = _reload_check(sd, d_unsw, val_score, rules)
    return fn, rules, extra


def stage_frozen(corpora, a):
    src_root = pathlib.Path(a.results_root) if a.results_root else T.RESULTS
    tag = a.src_tag
    sfx = f"@{tag}" if tag else ""
    Ss = {c: load_split(c) for c in corpora}
    entries, skipped = discover_frozen(src_root, a.seeds, tag, a.frozen_models)
    inv_doc = dict(source_root=_rel(src_root), protocol=FROZEN_PROTOCOL, tag=tag, seeds=list(a.seeds),
                   found=[dict(model=e["model"], seed=e["seed"], kind=e["kind"], dir=_rel(e["dir"])) for e in entries],
                   skipped=skipped, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    for c in corpora:
        _atomic_json(inv_doc, a.out_root / c / "frozen" / f"_inventory{sfx}.json")
    print(f"frozen: {len(entries)} model-seed runs found under {_rel(src_root)}/{FROZEN_PROTOCOL} "
          f"({len(skipped)} skipped)", flush=True)
    for s in skipped:
        print(f"  skipped {s['model']} seed {s['seed']}: {s['reason']}")
    if not entries:
        return
    X = {}
    for c in corpora:                                          # the SAME target test window for every model
        x_mm, _, ext_cols = EXT.build_full(c)
        rows = Ss[c]["rows_test"]
        if a.dry_run:
            fam_mm, t_mm, _ = EXT.build_family(c)
            rows = _dry_slice(rows, fam_mm, t_mm, a.dry_n)
        fam_t, blk_t, nov_t = _test_aux(Ss[c], rows)
        X[c] = dict(x=_gather(x_mm, rows), cols=list(ext_cols), fam=fam_t, blk=blk_t, novel=nov_t, rows=rows, sel={})
        print(f"  [{c}] target test window: {len(rows):,} flows", flush=True)
    for seed in a.seeds:
        es = [e for e in entries if e["seed"] == seed]
        d_unsw = None
        for e in es:
            mfile = pathlib.Path(e["dir"]) / "metrics.json"
            msha = hashlib.sha1(mfile.read_bytes()).hexdigest()[:16]
            m = json.load(open(mfile))
            outs = {c: a.out_root / c / "frozen" / e["model"] / f"seed{seed}{sfx}.json" for c in corpora}
            exp = {c: dict(indomain_version=INDOMAIN_VERSION, split_fingerprint=Ss[c]["meta"]["fingerprint"],
                           source_metrics_sha1=msha, dry_run=bool(a.dry_run)) for c in corpora}
            if not a.force and all(_done(outs[c], exp[c]) for c in corpora):
                print(f"  {e['model']} s{seed}: done already")
                continue
            probs = _check_source(m, seed)
            if probs:
                print(f"  SKIP {e['model']} s{seed}: {'; '.join(probs)}", flush=True)
                continue
            if d_unsw is None:
                d_unsw = prepare(PROTOCOLS[FROZEN_PROTOCOL], seed)
            cols_u = d_unsw["meta"]["cols"]
            feats = [cols_u[j] for j in d_unsw["tf_feat_idx"]]
            if cols_u != m["data"]["cols"] or feats != m["data"]["features"]:
                print(f"  SKIP {e['model']} s{seed}: UNSW transform/features differ from the saved run", flush=True)
                continue
            t0 = time.time()
            try:
                fn, rules, extra = frozen_scorer(e, m, d_unsw, seed)
            except Exception as ex:
                print(f"  ERROR {e['model']} s{seed}: {ex!r}", flush=True)
                continue
            rc = extra["reload_check"]
            if rc.get("ok") is False:
                print(f"  WARNING {e['model']} s{seed}: reload check FAILED {rc}", flush=True)
            for c in corpora:
                Xc = X[c]
                key = tuple(cols_u)
                if key not in Xc["sel"]:
                    Xc["sel"][key] = np.ascontiguousarray(Xc["x"][:, [Xc["cols"].index(col) for col in cols_u]])
                xs = Xc["sel"][key]
                t1 = time.time()
                score = (np.concatenate([fn(xs[s:s + CHUNK]) for s in range(0, len(xs), CHUNK)]) if len(xs)
                         else np.zeros(0))
                infer_s = time.time() - t1
                ev, arrays = evaluate_window(score, Xc["fam"], Xc["blk"], Xc["novel"], rules, seed, Ss[c])
                res = dict(indomain_version=INDOMAIN_VERSION, stage="frozen", corpus=c, model=e["model"], seed=seed,
                           split_fingerprint=Ss[c]["meta"]["fingerprint"], dry_run=bool(a.dry_run),
                           source=dict(dir=_rel(e["dir"]), tag=tag, protocol=FROZEN_PROTOCOL, kind=e["kind"],
                                       train_version=m.get("train_version"), config=m["train_info"].get("config"),
                                       config_source=m["train_info"].get("config_source")),
                           source_metrics_sha1=msha,
                           thresholds=("frozen UNSW clean_temporal VALIDATION rules (train_info.rules)"
                                       if e["kind"] != "rf_retrain" else
                                       "UNSW clean_temporal VALIDATION rules of the re-trained Random Forest"),
                           rules=rules, unsw_features=m["data"]["features"], scorer=extra,
                           test=ev, test_inference_seconds=round(infer_s, 2),
                           notes=(["DRY RUN on a tiny time slice of the test window; NOT a reported number."]
                                  if a.dry_run else []),
                           env=_env(), seconds=round(time.time() - t0, 1))
                _atomic_npz(outs[c].with_suffix(".npz"), score_test=score.astype(np.float32), row_test=Xc["rows"],
                            **arrays)
                _atomic_json(res, outs[c])
                print(f"  [{c}] {e['model']} s{seed} ({e['kind']}; reload ok={rc.get('ok')}): {_brief(ev)}",
                      flush=True)
            del fn
            _free_gpu()
        del d_unsw
        gc.collect()


# ======================================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="In-domain target controls (pre-registration s6).")
    ap.add_argument("--corpus", nargs="+", required=True, choices=CORPORA)
    ap.add_argument("--stage", required=True, choices=("split", "search", "train", "frozen"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS, help="train stage")
    ap.add_argument("--frozen-models", nargs="+", default=None, help="frozen stage: restrict to these model names")
    ap.add_argument("--src-tag", default=None, help="frozen stage: read seed<k>@<tag> run directories (smoke tests)")
    ap.add_argument("--results-root", default=None, help="frozen stage: source root (default experiments/results_v5)")
    ap.add_argument("--out-root", default=None, help="output root (default experiments/indomain)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="tiny time slice per family and window; outputs only under --out-root (or a new temp dir)")
    ap.add_argument("--dry-n", type=int, default=2000)
    ap.add_argument("--dry-cands", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=None)
    a = ap.parse_args(argv)
    if a.dry_run and a.out_root is None:
        a.out_root = tempfile.mkdtemp(prefix="indomain_dryrun_")
    a.out_root = pathlib.Path(a.out_root) if a.out_root else OUT
    if a.max_epochs is None:
        a.max_epochs = 2 if a.dry_run else T.MAX_EPOCHS
    if a.dry_run:
        print(f"DRY RUN: outputs under {a.out_root}", flush=True)
    t0 = time.time()
    if a.stage == "frozen":
        stage_frozen(a.corpus, a)
    else:
        for c in a.corpus:
            if a.stage == "split":
                build_split(c, save=not a.dry_run)
            elif a.stage == "search":
                stage_search(c, a)
            else:
                stage_train(c, a)
    print(f"done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
