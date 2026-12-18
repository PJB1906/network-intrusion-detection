"""Data preparation per Protocol (design v5) on top of the encoded stores (src/store.py).

Order of operations (each step's position is set by the protocol):
  rows: [dedup (P1 off): first occurrence of (46 raw features + target)] -> [SMOTE on the pool (P3)] -> split
        (random: stratified 70/15/15; temporal: January 70/15/15 = train/val/in-period test, February = test)
  -> [SMOTE on train only (P3b)] -> median imputation + standardisation + XGBoost top-k feature selection fitted on
  the training split (or on the whole pool under P2) -> transform.
Inputs: the 46 non-identifier features in sign-log1p space, minus removed artifact groups; identifiers (P5) are
encoded WITHOUT sign-log1p (seconds since capture start, IPv4 octets, raw ports and DNS id; review M2).
No subsampling anywhere: every real record is used. Splits are cached as store row indices (+ the synthetic rows of
P3/P3b + the fitted transform), not as data copies.
Temporal test sets (UNSW): PRIMARY = February flows de-duplicated within February and whose raw feature vector never
occurs in January ("February-novel"); SECONDARY = all February flows ("February-natural", operational estimand);
IN-PERIOD = held-out January test (same model -> P6 = in-period minus February-novel; review C1).
Row ids: >= 0 = store row; < 0 = synthetic SMOTE row (never part of any reported "real rows" metric).
"""
from __future__ import annotations
import json, os, pathlib, time
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

from . import store
from .protocol import GROUPS, NEGCTL_COL, Protocol, PROTOCOLS

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPLIT_CACHE = ROOT / "data" / "processed" / "splits_v5"
DATA_VERSION = 5
SMOTE_TARGET = 20_000         # P3/P3b only: classes below this count are raised to it
EVAL_PARTS = ("test", "inperiod", "test_natural")


def row_hash(a) -> np.ndarray:
    """64-bit hash per row (NaN-safe)."""
    return pd.util.hash_pandas_object(pd.DataFrame(np.asarray(a)), index=False).to_numpy()


def _first_occurrence(h, idx):
    """Subset of idx (sorted) keeping the first occurrence of each hash value."""
    _, first = np.unique(np.asarray(h)[idx], return_index=True)
    return np.sort(idx[first])


def _impute(x, med):
    x = np.array(x, dtype=np.float32, copy=True)
    r, c = np.where(np.isnan(x))
    x[r, c] = med[c]
    return x


def _smote(x, y, seed, n_classes, target=0):
    """Return ONLY the synthetic rows SMOTE adds (classes below the target are raised to it).
    target: 0 -> SMOTE_TARGET; -1 -> the size of the largest ATTACK class (class 0 = benign excluded)."""
    counts = np.bincount(y, minlength=n_classes)
    tgt = SMOTE_TARGET if target == 0 else (int(counts[1:].max()) if target == -1 else int(target))
    strategy = {k: tgt for k, n in enumerate(counts) if 1 < n < tgt}
    if not strategy:
        return np.zeros((0, x.shape[1]), np.float32), np.zeros(0, np.int64)
    k = max(1, min(5, min(counts[c] for c in strategy) - 1))
    xs, ys = SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=seed).fit_resample(x, y)
    return xs[len(y):].astype(np.float32), ys[len(y):].astype(np.int64)


def _select_features(x, y, k, seed):
    import xgboost as xgb
    if k >= x.shape[1]:
        return np.arange(x.shape[1]), None
    present = np.unique(y)
    remap = np.full(int(y.max()) + 1, -1); remap[present] = np.arange(len(present))
    clf = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist", device="cuda",
                            random_state=seed)
    clf.fit(x, remap[y])
    imp = clf.get_booster().get_score(importance_type="gain")
    gains = np.array([imp.get(f"f{i}", 0.0) for i in range(x.shape[1])])
    return np.sort(np.argsort(-gains)[:k]), gains


def columns(S, p):
    """(indices of kept store feature columns, input column names) for a protocol."""
    drop = set() if p.ladder_base else {c for g in p.drop_groups for c in GROUPS[g]}
    feat_cols = S["meta"]["feat_cols"]
    keep = np.array([i for i, c in enumerate(feat_cols) if c not in drop])
    return keep, [feat_cols[i] for i in keep] + ([] if p.drop_ids else list(S["meta"]["id_cols"]))


class Rows:
    """Gathers rows by id: real rows from the store (in the protocol's column set), synthetic rows from matrices."""

    def __init__(self, S, p, synth_x, synth_y):
        self.S, self.p = S, p
        self.keep, self.cols = columns(S, p)
        self.sx, self.sy = synth_x, synth_y
        self.ttl_col = self.cols.index("MIN_TTL") if "MIN_TTL" in self.cols else None

    def _real(self, idx):
        f = np.asarray(self.S["feat"][idx])[:, self.keep]
        if not self.p.drop_ids:
            f = np.concatenate([f, np.asarray(self.S["ids"][idx])], 1)
        return f.astype(np.float32)

    def x(self, ids):
        out = np.empty((len(ids), len(self.cols)), np.float32)
        r = ids >= 0
        if r.any(): out[r] = self._real(ids[r])
        if (~r).any(): out[~r] = self.sx[-ids[~r] - 1]
        return out

    def y(self, ids):
        out = np.empty(len(ids), np.int64)
        r = ids >= 0
        if r.any(): out[r] = np.asarray(self.S["y"][ids[r]])
        if (~r).any(): out[~r] = self.sy[-ids[~r] - 1]
        return out

    def ttl(self, ids):
        """Raw MIN_TTL; synthetic rows: inverse sign-log1p rounded to an integer (review m5)."""
        out = np.zeros(len(ids), np.float32)
        r = ids >= 0
        if r.any(): out[r] = np.asarray(self.S["ttl"][ids[r]])
        if (~r).any() and self.ttl_col is not None:
            s = self.sx[-ids[~r] - 1][:, self.ttl_col]
            out[~r] = np.rint(np.expm1(np.abs(s)) * np.sign(s))
        return out


def _cache_path(p, seed):
    return SPLIT_CACHE / f"{p.name}_s{seed}.npz"


def _build(S, p, seed, n_classes):
    t0 = time.time()
    if p.split in ("temporal", "feb_forward"):
        part = np.asarray(S["part"])
        if p.split == "temporal":                    # January -> February
            jan, feb = np.where(part == 0)[0], np.where(part == 1)[0]
        else:                                        # second replicate: early February -> late February (median cut)
            fe = np.where(part == 1)[0]
            tt = np.asarray(S["t"])[fe]
            cut = np.median(tt)
            jan, feb = fe[tt < cut], fe[tt >= cut]
        pool = _first_occurrence(S["h_fl"], jan) if p.dedup else jan
        feb_d = _first_occurrence(S["h_fl"], feb) if p.dedup else feb
        feb_novel = feb_d[~np.isin(np.asarray(S["h_f"])[feb_d], np.unique(np.asarray(S["h_f"])[jan]))]
    else:
        allr = np.arange(len(S["y"]))
        pool = _first_occurrence(S["h_fl"], allr) if p.dedup else allr
    empty = (np.zeros((0, len(columns(S, p)[1])), np.float32), np.zeros(0, np.int64))
    R0 = Rows(S, p, *empty)
    synth_x, synth_y = empty
    if p.oversample == "all":                         # P3: SMOTE on the pool (pool-median imputation = part of P3)
        xp = R0.x(pool)
        synth_x, synth_y = _smote(_impute(xp, np.nan_to_num(np.nanmedian(xp, 0))), R0.y(pool), seed, n_classes,
                                  p.smote_target)
        del xp
    comb = np.concatenate([pool, -(np.arange(len(synth_y)) + 1)])
    R = Rows(S, p, synth_x, synth_y)
    yc = R.y(comb)
    i = np.arange(len(comb))
    tr, rest = train_test_split(i, test_size=0.30, stratify=yc, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=yc[rest], random_state=seed)
    ids = dict(train=comb[tr], val=comb[va], test=comb[te])
    if p.split in ("temporal", "feb_forward"):
        ids = dict(train=comb[tr], val=comb[va], inperiod=comb[te], test=feb_novel, test_natural=feb)
    synth_tr_x, synth_tr_y = empty
    if p.oversample == "train":                       # P3b: SMOTE on the training split only
        xt = R.x(ids["train"])
        synth_tr_x, synth_tr_y = _smote(_impute(xt, np.nan_to_num(np.nanmedian(xt, 0))), R.y(ids["train"]), seed,
                                        n_classes, p.smote_target)
        del xt
        off = len(synth_y)                            # train-only synthetic rows get ids after the pool synthetics
        synth_x, synth_y = np.concatenate([synth_x, synth_tr_x]), np.concatenate([synth_y, synth_tr_y])
        ids["train"] = np.concatenate([ids["train"], -(off + np.arange(len(synth_tr_y)) + 1)])
        R = Rows(S, p, synth_x, synth_y)
    # P2: fit on every row the practitioner has (the whole pool incl. P3 synthetics; temporal: also February test)
    fit_ids = ids["train"]
    if p.fit_scope == "all":
        fit_ids = comb if p.split == "random" else np.concatenate([comb, ids["test"]])
    xf, yf = R.x(fit_ids), R.y(fit_ids)
    med = np.nanmedian(xf, axis=0)
    med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
    xf = _impute(xf, med)
    mu, sd = xf.mean(0).astype(np.float32), xf.std(0).astype(np.float32)
    sd = np.where(sd < 1e-8, 1.0, sd).astype(np.float32)
    feat_idx, gains = _select_features((xf - mu) / sd, yf, p.n_features, seed)
    del xf
    cols = R.cols
    meta = dict(version=DATA_VERSION, protocol=p.to_dict(), seed=seed, dataset=p.dataset,
                classes=S["meta"]["classes"], cols=cols, features=[cols[j] for j in feat_idx],
                smote_target=SMOTE_TARGET, n_pool=int(len(pool)), n_synthetic=int(len(synth_y)),
                feature_gains=None if gains is None else {cols[j]: float(gains[j]) for j in feat_idx},
                seconds_build=round(time.time() - t0, 1))
    return ids, synth_x, synth_y, med, mu, sd, feat_idx, meta


def _ladder(p, seed):
    """Ladder rung / control / negative control derived from the base protocol's per-seed split WITHOUT re-selecting
    features: the base's selected input set is kept FIXED and only the specified columns are removed (or a permuted
    MIN_TTL copy is added). Pre-registration section 5."""
    base = prepare(PROTOCOLS[p.ladder_base], seed)
    feats = list(base["meta"]["features"])
    shortcut = {c for g in GROUPS.values() for c in g}
    if p.random_drop:
        rng = np.random.default_rng(5000 + seed)
        pool = [f for f in feats if f not in shortcut]
        dropped = sorted(rng.choice(pool, p.random_drop, replace=False).tolist())
    else:
        dropped = sorted(f for g in p.drop_groups for f in GROUPS[g] if f in feats)
    keep = np.array([i for i, f in enumerate(feats) if f not in dropped])
    if p.order_seed:                                  # feature-order sensitivity: same inputs, permuted order
        keep = np.random.default_rng(9000 + p.order_seed).permutation(keep)
    d = dict(base)
    for k in [k for k in base if k.startswith("x_")]:
        d[k] = base[k][:, keep]
    d["tf_feat_idx"] = base["tf_feat_idx"][keep]
    meta = dict(base["meta"], protocol=p.to_dict(), features=[feats[i] for i in keep], ladder_dropped=dropped,
                ladder_base=p.ladder_base)
    if p.negctl:                                      # permuted MIN_TTL copy: carries no label information
        j = feats.index("MIN_TTL")
        rng = np.random.default_rng(7000 + seed)
        for k in [k for k in d if k.startswith("x_")]:
            col = base[k][:, j].copy()
            d[k] = np.concatenate([d[k], rng.permutation(col)[:, None]], 1)
        meta["features"] = meta["features"] + [NEGCTL_COL]
        meta["negctl"] = True
    d["meta"] = meta
    return d


def prepare(p: Protocol, seed: int, use_cache: bool = True) -> dict:
    if p.ladder_base:
        return _ladder(p, seed)
    S = store.load(p.dataset)
    n_classes = len(S["meta"]["classes"])
    cache = _cache_path(p, seed)
    z = None
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        m = json.loads(str(z["meta"]))
        if not (m.get("version") == DATA_VERSION and m.get("protocol") == p.to_dict()
                and m.get("smote_target") == SMOTE_TARGET):
            z = None
    if z is None:
        ids, sx, sy, med, mu, sd, fidx, meta = _build(S, p, seed, n_classes)
        SPLIT_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")          # atomic: concurrent workers are safe
        np.savez(tmp, **{f"ids_{k}": v for k, v in ids.items()}, synth_x=sx, synth_y=sy, tf_med=med, tf_mu=mu,
                 tf_sd=sd, tf_feat_idx=fidx, meta=json.dumps(meta))
        try:
            os.replace(tmp, cache)
        except PermissionError:
            # Windows refuses to replace a file another worker has open (np.load keeps the handle). That worker built
            # the same (protocol, seed) split first, so reuse its file; the version check below still guards it.
            if not cache.exists():
                raise
            tmp.unlink(missing_ok=True)
        z = np.load(cache, allow_pickle=True)
        m = json.loads(str(z["meta"]))
        if not (m.get("version") == DATA_VERSION and m.get("protocol") == p.to_dict()
                and m.get("smote_target") == SMOTE_TARGET):
            raise RuntimeError(f"split cache {cache.name} does not match this protocol after a concurrent write")
    meta = json.loads(str(z["meta"]))
    R = Rows(S, p, z["synth_x"], z["synth_y"])
    med, mu, sd, fidx = z["tf_med"], z["tf_mu"], z["tf_sd"], z["tf_feat_idx"]
    tf = lambda x: ((_impute(x, med) - mu) / sd)[:, fidx].astype(np.float32)
    out = dict(meta=meta, tf_med=med, tf_mu=mu, tf_sd=sd, tf_feat_idx=fidx)
    for k in [f[4:] for f in z.files if f.startswith("ids_")]:
        ids = z[f"ids_{k}"]
        out[f"x_{k}"], out[f"y_{k}"], out[f"ttl_{k}"] = tf(R.x(ids)), R.y(ids), R.ttl(ids)
        out[f"row_{k}"], out[f"synthetic_{k}"] = ids, ids < 0
    # novelty / copy diagnostics for every evaluation set
    tr = out["row_train"][out["row_train"] >= 0]
    tr_hf = np.unique(np.asarray(S["h_f"])[tr])
    tr_in = row_hash(out["x_train"])
    for k in [k for k in EVAL_PARTS if f"x_{k}" in out]:
        rows = out[f"row_{k}"]
        seen = np.zeros(len(rows), bool)
        seen[rows >= 0] = np.isin(np.asarray(S["h_f"])[rows[rows >= 0]], tr_hf)
        out[f"rawseen_{k}"] = seen                                     # raw feature vector occurs in training
        out[f"novel_{k}"] = ~np.isin(row_hash(out[f"x_{k}"]), tr_in)   # model-input vector unseen in training
        meta[f"n_rawseen_{k}"], meta[f"n_inputseen_{k}"] = int(seen.sum()), int((~out[f"novel_{k}"]).sum())
    for k in [k[2:] for k in out if k.startswith("y_")]:
        meta[f"n_{k}"] = int(len(out[f"y_{k}"]))
        meta[f"n_synthetic_{k}"] = int(out[f"synthetic_{k}"].sum())
        meta[f"class_counts_{k}"] = np.bincount(out[f"y_{k}"], minlength=len(meta["classes"])).tolist()
    return out


def apply_frozen_transform(x_slog, d):
    """Apply a prepared split's frozen imputation/scaling/selection to new sign-log1p data (external corpora)."""
    return ((_impute(x_slog, d["tf_med"]) - d["tf_mu"]) / d["tf_sd"])[:, d["tf_feat_idx"]].astype(np.float32)
