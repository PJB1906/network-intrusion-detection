"""Single-feature stump scan for the artifact groups (pre-registration section 5; critique methods-15, validity-1).

PASS 1 (January only, run BEFORE any ladder run): for each of the 46 non-identifier features, fit the best single
threshold on January TRAIN (both directions, maximum balanced accuracy over all distinct cut points), choose the
direction on train, report balanced accuracy on January VALIDATION, plus the host criterion eta^2 = share of the
feature's within-class variance explained by the source host (IPv4 source address), averaged over benign/attack
weighted by class size. Uses the tuning split (seed 100); February and external corpora are NOT touched.
Artifact rule (pre-registered): val BA >= 0.95 AND eta^2 >= 0.9. (Amendment 1: the eta^2 criterion could not be
operationalised; the groups are defined by the January-only stump rule alone.)
PASS 2 (allowed only after the groups were frozen and logged in DECISIONS.md: done 2026-12-10, see pass2()): every
pass-1 stump, with its threshold and direction FIXED from January train (no refitting), scored on February-novel,
February-natural (the temporal protocol's own row sets, read from src/data.py's cached split) and on both external
corpora, all flows and the distinct-vector view (Amendment 2). Balanced accuracy, detection rate and false-positive
rate per stump (+ per class / family). DESCRIPTIVE only (prereg s9): no interpretation is attached here.
Output: experiments/stump_scan/pass1.json and pass2.json.
Usage: python -m src.stump_scan            (pass 1)
       python -m src.stump_scan --pass2    (pass 2; ~minutes, CPU only, bounded memory)
"""
import argparse, ctypes, datetime, hashlib, json, os, pathlib, platform, sys, time
import numpy as np
import pandas as pd

from . import data as D
from .data import prepare, columns
from .protocol import PROTOCOLS, GROUPS
from .recipes import SEARCH_SEED
from . import store
from . import external as EXT

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "stump_scan"
PASS2_CHUNK = 500_000             # rows per read: 500k x 46 float32 = 92 MB (memory stays bounded)
MIN_SUPPORT = 30                  # prereg s0 / Amendment 2: >= 30 flows (all-flows) or distinct (family, vector) pairs


def best_stump(x, yb):
    """Max balanced accuracy over cut points, both directions. x: 1-D feature (NaN -> lowest), yb: 0/1."""
    x = np.where(np.isnan(x), -np.inf, x)
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], yb[order]
    P, N = ys.sum(), len(ys) - ys.sum()
    brk = np.r_[np.nonzero(np.diff(xs))[0], len(xs) - 1]
    pos_le, neg_le = np.cumsum(ys)[brk], np.cumsum(1 - ys)[brk]          # counts with x <= cut
    # rule "attack if x > cut": TPR = (P - pos_le)/P, TNR = neg_le/N ; rule "attack if x <= cut": TPR = pos_le/P, TNR = (N-neg_le)/N
    ba_gt = 0.5 * ((P - pos_le) / P + neg_le / N)
    ba_le = 0.5 * (pos_le / P + (N - neg_le) / N)
    i_gt, i_le = int(np.argmax(ba_gt)), int(np.argmax(ba_le))
    if ba_gt[i_gt] >= ba_le[i_le]:
        return dict(direction=">", cut=float(xs[brk[i_gt]]), train_ba=float(ba_gt[i_gt]))
    return dict(direction="<=", cut=float(xs[brk[i_le]]), train_ba=float(ba_le[i_le]))


def apply_stump(x, st):
    x = np.where(np.isnan(x), -np.inf, x)
    return (x > st["cut"]) if st["direction"] == ">" else (x <= st["cut"])


def ba(yb, pred):
    return 0.5 * (pred[yb == 1].mean() + (~pred[yb == 0]).mean())


def eta2(x, host, yb):
    vals = []
    for c in (0, 1):
        m = (yb == c) & np.isfinite(x)
        if m.sum() < 2:
            continue
        df = pd.DataFrame(dict(x=x[m], h=host[m]))
        tot = ((df.x - df.x.mean()) ** 2).sum()
        if tot <= 0:
            vals.append((1.0, m.sum())); continue
        g = df.groupby("h").x.agg(["mean", "size"])
        between = (g["size"] * (g["mean"] - df.x.mean()) ** 2).sum()
        vals.append((float(between / tot), m.sum()))
    w = np.array([v[1] for v in vals], float)
    return float(np.sum([v[0] for v in vals] * w) / w.sum()) if vals else None


def pass1():
    p = PROTOCOLS["clean_temporal"]
    S = store.load("unsw")
    d = prepare(p, SEARCH_SEED)
    feat_cols = S["meta"]["feat_cols"]
    rows_tr, rows_va = d["row_train"], d["row_val"]
    xtr, xva = np.asarray(S["feat"][rows_tr]), np.asarray(S["feat"][rows_va])        # sign-log1p (monotone)
    ytr, yva = (d["y_train"] != 0).astype(int), (d["y_val"] != 0).astype(int)
    ids = np.asarray(S["ids"][rows_tr])
    # 2026-12-21 fix (docs/DEVIATIONS.md D20): the host ID was computed in float32 here, which merged the 38 January
    # source addresses into 7 "hosts". The archived pass1.json (2026-12-10) carries those invalid host_eta2 values; the
    # eta^2 criterion was dropped by Amendment 1 and never used. Exact int64 IDs from now on.
    host = store.source_host_id(ids)
    res = []
    for j, f in enumerate(feat_cols):
        st = best_stump(xtr[:, j], ytr)
        res.append(dict(feature=f, **st, val_ba=float(ba(yva, apply_stump(xva[:, j], st))),
                        host_eta2=eta2(xtr[:, j], host, ytr)))
    res.sort(key=lambda r: -r["val_ba"])
    for r in res:
        r["artifact_rule_pass"] = bool(r["val_ba"] >= 0.95 and (r["host_eta2"] or 0) >= 0.9)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(split="clean_temporal seed 100 (January train/val)", rule="val BA >= 0.95 AND host eta^2 >= 0.9",
                   features=res), open(OUT / "pass1.json", "w"), indent=1)
    return res


# ======================================================================================== pass 2
class NpyRows:
    """Contiguous row blocks of a C-ordered .npy file read with plain file reads (private, bounded memory; no
    memory-mapped pages accumulate in the working set)."""

    def __init__(self, path):
        mm = np.load(path, mmap_mode="r")
        assert mm.flags["C_CONTIGUOUS"], path
        self.path, self.shape, self.dtype, self.offset = str(path), mm.shape, mm.dtype, int(mm.offset)
        self.width = int(np.prod(mm.shape[1:])) if mm.ndim > 1 else 1
        del mm

    def __len__(self):
        return int(self.shape[0])

    def read(self, start, stop):
        n = stop - start
        a = np.fromfile(self.path, dtype=self.dtype, count=n * self.width,
                        offset=self.offset + start * self.width * self.dtype.itemsize)
        return a.reshape((n,) + tuple(self.shape[1:]))


def stump_matrix(x, stumps, cols):
    """Decisions (n, k) of k fixed stumps; x: (n, d) sign-log1p float32, cols[i] = column of stump i in x."""
    out = np.empty((len(x), len(stumps)), dtype=bool)
    for i, (st, j) in enumerate(zip(stumps, cols)):
        out[:, i] = apply_stump(x[:, j], st)
    return out


def rates(flagged, total, labels, support=None, min_support=MIN_SUPPORT):
    """flagged (L, k) positives per label (row 0 = benign), total (L,) -> per stump: benign FPR, DR over all
    attacks, BA = (DR + 1 - FPR) / 2, per-label DR with counts, macro DR over labels with support >= min_support.
    support: (L,) counts defining 'supported' (default: total)."""
    flagged, total = np.asarray(flagged, dtype=np.float64), np.asarray(total, dtype=np.float64)
    support = total if support is None else np.asarray(support)
    sup = [f for f in range(1, len(labels)) if support[f] >= min_support]
    out = []
    for i in range(flagged.shape[1]):
        fpr = flagged[0, i] / total[0] if total[0] else None
        na = total[1:].sum()
        dr = flagged[1:, i].sum() / na if na else None
        per = {labels[f]: dict(k=int(flagged[f, i]), n=int(total[f]), dr=float(flagged[f, i] / total[f]))
               for f in range(1, len(labels)) if total[f] > 0}
        out.append(dict(ba=None if fpr is None or dr is None else float(0.5 * (dr + 1.0 - fpr)),
                        dr=None if dr is None else float(dr), fpr=None if fpr is None else float(fpr),
                        n_benign=int(total[0]), n_attack=int(na), benign_flagged=int(flagged[0, i]),
                        attack_flagged=int(flagged[1:, i].sum()), dr_by_label=per,
                        macro_dr_supported=float(np.mean([flagged[f, i] / total[f] for f in sup])) if sup else None))
    return out, [labels[f] for f in sup]


def pair_counts(fam, inv, n_u, dec_u, n_fam):
    """Amendment 2 distinct-vector view: every (family, distinct feature vector) pair counts ONCE (as
    train._distinct_view). fam, inv: per-flow family code and distinct-vector id; dec_u (n_u, k) stump decision per
    distinct vector. Returns (flagged pairs (F, k), pairs per family (F,), flagged flows (F, k) and flows per family
    (F,) re-derived from the pair multiplicities - the latter two must equal the streamed all-flows counts)."""
    key = fam.astype(np.int64) * int(n_u) + inv.astype(np.int64)
    key, cnt = np.unique(key, return_counts=True)
    pf, pu = key // n_u, key % n_u
    del key
    nd = np.bincount(pf, minlength=n_fam)
    k = dec_u.shape[1]
    fd, ff = np.zeros((n_fam, k), np.int64), np.zeros((n_fam, k), np.int64)
    for i in range(k):
        dv = dec_u[pu, i]
        fd[:, i] = np.bincount(pf[dv], minlength=n_fam)
        ff[:, i] = np.bincount(pf[dv], weights=cnt[dv], minlength=n_fam).astype(np.int64)
    return fd, nd, ff, np.bincount(pf, weights=cnt, minlength=n_fam).astype(np.int64)


def _peak_memory_mb():
    """Peak working set and peak private (pagefile-backed) bytes of this process, MB (Windows); ru_maxrss elsewhere."""
    if os.name != "nt":
        import resource
        return dict(peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    if not k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return {}
    return dict(peak_working_set_mb=round(c.PeakWorkingSetSize / 2 ** 20, 1),
                peak_private_mb=round(c.PeakPagefileUsage / 2 ** 20, 1))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def february_sets():
    """February-novel and February-natural store rows EXACTLY as src/data.py's temporal protocol defines them
    (data._build: natural = every February flow; novel = February de-duplicated on features+label, minus vectors
    seen in January). They do not depend on the seed. Read from the cached clean_temporal split of the pass-1 seed
    (100), validated with prepare()'s own rule; the cache is never rebuilt here (a rebuild runs the GPU feature
    selection)."""
    p = PROTOCOLS["clean_temporal"]
    f = D._cache_path(p, SEARCH_SEED)
    if not f.exists():
        raise SystemExit(f"{f} missing: run the clean_temporal seed-{SEARCH_SEED} split first (src.data.prepare)")
    with np.load(f, allow_pickle=True) as z:
        m = json.loads(str(z["meta"]))
        if not (m.get("version") == D.DATA_VERSION and m.get("protocol") == p.to_dict()
                and m.get("smote_target") == D.SMOTE_TARGET):
            raise SystemExit(f"{f} is stale for data version {D.DATA_VERSION}; refusing to rebuild it here")
        sets = dict(february_novel=z["ids_test"].astype(np.int64), february_natural=z["ids_test_natural"].astype(np.int64))
    for k, v in sets.items():
        assert (v >= 0).all(), f"{k}: synthetic rows in a February set"
    return sets, f


def pass2(out_dir=OUT, max_rows=None, chunk=PASS2_CHUNK):
    """Pass 2 (descriptive). Allowed: the artifact groups were frozen from the January-only pass 1 and logged before
    any February/external stump metric existed - docs/DECISIONS.md, entry '2026-12-10 - PRE-RUN AMENDMENT (before any
    ladder run and before any February/external stump metric)', = docs/PREREGISTRATION.md Amendment 1.
    max_rows: SMOKE ONLY (first rows of each corpus; refused for experiments/stump_scan/)."""
    out_dir = pathlib.Path(out_dir)
    smoke = max_rows is not None
    if smoke and out_dir.resolve() == OUT.resolve():
        raise ValueError("smoke settings (max_rows) must not write to experiments/stump_scan/")
    t_all, timing = time.time(), {}
    p1_path = OUT / "pass1.json"
    P1 = json.loads(p1_path.read_text(encoding="utf-8"))
    feats = [r["feature"] for r in P1["features"]]                       # pass-1 order (validation BA, descending)
    stumps = [dict(direction=r["direction"], cut=float(r["cut"])) for r in P1["features"]]
    amend1 = GROUPS["ttl"] + GROUPS["sep"]
    top15 = [r["feature"] for r in sorted(P1["features"], key=lambda r: -r["val_ba"])[:15]]
    assert set(amend1) <= set(feats)
    res = {f: dict(feature=f, direction=s["direction"], cut=s["cut"], pass1_rank=i + 1,
                   group=next((g for g, cs in GROUPS.items() if f in cs), None), amendment1=f in amend1,
                   top15_pass1=f in top15, jan_train_ba=P1["features"][i]["train_ba"],
                   jan_val_ba=P1["features"][i]["val_ba"], results={})
           for i, (f, s) in enumerate(zip(feats, stumps))}
    datasets, checks = {}, {}

    # ---------------------------------------------------------------- February (UNSW store)
    t0 = time.time()
    S = store.load("unsw")
    classes = S["meta"]["classes"]
    sets, split_file = february_sets()
    cols = [S["meta"]["feat_cols"].index(f) for f in feats]
    X, Y = NpyRows(store.store_dir("unsw") / "feat.npy"), NpyRows(store.store_dir("unsw") / "y.npy")
    n = len(X) if not smoke else min(len(X), max_rows)
    C = len(classes)
    masks = {k: np.zeros(len(X), dtype=bool) for k in sets}
    for k, v in sets.items():
        masks[k][v] = True
    acc = {k: [np.zeros((C, len(feats)), np.int64), np.zeros(C, np.int64)] for k in sets}
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        x, y = X.read(start, stop), Y.read(start, stop).astype(np.int64)
        for k in sets:
            sel = masks[k][start:stop]
            if not sel.any():
                continue
            dec, yc = stump_matrix(x[sel], stumps, cols), y[sel]
            for c in np.unique(yc):
                acc[k][0][c] += dec[yc == c].sum(0)
            acc[k][1] += np.bincount(yc, minlength=C)
    for k in sets:
        r, sup = rates(acc[k][0], acc[k][1], classes)
        for f, x_ in zip(feats, r):
            res[f]["results"][k] = x_
        datasets[k] = dict(n_rows=int(acc[k][1].sum()), class_counts=dict(zip(classes, acc[k][1].tolist())),
                           supported_classes=sup, source=str(split_file.relative_to(ROOT)),
                           definition={"february_novel": "PRIMARY temporal test: February de-duplicated (features + "
                                                         "label), vectors seen in January removed (data._build)",
                                       "february_natural": "every February flow (operational estimand)"}[k])
    timing["february"] = round(time.time() - t0, 1)

    # ---------------------------------------------------------------- external corpora
    for name in EXT.SOURCES:
        t0 = time.time()
        d = EXT._dir(name)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        ecols = [meta["cols"].index(f) for f in feats]
        fam_mm, _, families = EXT.build_family(name)                     # existing one-off arrays (no rebuild)
        uniq_mm, inv_mm = EXT.build_unique(name)
        XE = NpyRows(d / "x.npy")
        N = len(XE) if not smoke else min(len(XE), max_rows)
        F, k = len(families), len(feats)
        uniq = np.asarray(uniq_mm, dtype=np.int64)
        n_u = len(uniq) if not smoke else int(np.searchsorted(uniq, N))
        uniq = uniq[:n_u]
        fl, tot = np.zeros((F, k), np.int64), np.zeros(F, np.int64)
        dec_u = np.zeros((n_u, k), dtype=bool)
        for start in range(0, N, chunk * 2):
            stop = min(N, start + chunk * 2)
            x = XE.read(start, stop)
            fam = np.asarray(fam_mm[start:stop]).astype(np.int64)
            dec = stump_matrix(x, stumps, ecols)
            for f in np.unique(fam):
                fl[f] += dec[fam == f].sum(0)
            tot += np.bincount(fam, minlength=F)
            lo, hi = np.searchsorted(uniq, [start, stop])
            dec_u[lo:hi] = dec[uniq[lo:hi] - start]                     # decision of each distinct vector
            del x, dec
        fam_all = np.asarray(fam_mm[:N]).astype(np.int64)
        inv_all = np.asarray(inv_mm[:N]).astype(np.int64)
        if smoke:                                                        # ids of vectors first seen within N rows
            assert inv_all.max() < n_u
        fd, nd, ff, tf = pair_counts(fam_all, inv_all, n_u, dec_u, F)
        del fam_all, inv_all, dec_u
        checks[f"{name}: all-flows counts re-derived from (family, vector) pair multiplicities equal the streamed "
               "counts"] = bool(np.array_equal(ff, fl) and np.array_equal(tf, tot))
        assert checks[f"{name}: all-flows counts re-derived from (family, vector) pair multiplicities equal the "
                      "streamed counts"]
        r_all, sup_all = rates(fl, tot, families)
        r_dis, sup_dis = rates(fd, nd, families)
        for f, a, b in zip(feats, r_all, r_dis):
            res[f]["results"][f"{name}_all_flows"] = a
            res[f]["results"][f"{name}_distinct"] = b
        datasets[name] = dict(n_flows=int(tot.sum()), n_distinct_vectors=int(n_u), families=families,
                              family_flows=dict(zip(families, tot.tolist())),
                              family_distinct_pairs=dict(zip(families, nd.tolist())),
                              supported_families_all_flows=sup_all, supported_families_distinct=sup_dis,
                              source=str(d.relative_to(ROOT)), source_rows=int(meta["rows"]),
                              matched_unsw_families={"ton_iot": {"DoS": ["dos", "ddos"], "Reconnaissance": ["scanning"],
                                                                 "Backdoor": ["Backdoor"]},
                                                     "cicids2018": {"DoS": [f for f in families
                                                                            if f.startswith(("DoS", "DDoS", "DDOS"))]}
                                                     }[name])
        timing[name] = round(time.time() - t0, 1)

    out = dict(
        pass_=2, status="DESCRIPTIVE (prereg s9): reported without interpretation",
        allowed_by="docs/DECISIONS.md 2026-12-10 PRE-RUN AMENDMENT = docs/PREREGISTRATION.md Amendment 1 (groups frozen "
                   "from the January-only pass 1 before any February/external stump metric)",
        stump_rule="threshold and direction fitted on January TRAIN (clean_temporal seed 100) in pass 1; applied here "
                   "WITHOUT refitting; NaN -> -inf (as in pass 1); values in the stores' float32 sign-log1p space",
        metrics="BA = (DR + 1 - FPR) / 2; DR over all attack flows (rows) or attack (family, vector) pairs; FPR over "
                "benign flows or benign pairs; macro DR over labels with >= 30 flows (all-flows) or >= 30 distinct "
                "pairs (distinct view, Amendment 2)",
        views={"february_novel": "UNSW February-novel (primary temporal test set)",
               "february_natural": "UNSW February, all flows",
               "<corpus>_all_flows": "every flow of the external corpus (primary external view)",
               "<corpus>_distinct": "Amendment 2 sensitivity: every (family, distinct feature vector) pair once"},
        feature_sets=dict(amendment1=amend1, groups=GROUPS, top15_pass1=top15, reported=feats),
        stumps_source=dict(path=str(p1_path.relative_to(ROOT)), sha256=_sha256(p1_path), split=P1.get("split")),
        datasets=datasets, checks=checks, features=[res[f] for f in feats],
        run=dict(seconds_total=round(time.time() - t_all, 1), seconds_by_stage=timing, chunk_rows=chunk,
                 smoke_max_rows=max_rows, **_peak_memory_mb()),
        reportable=not smoke, generated=datetime.datetime.now().isoformat(timespec="seconds"),
        code_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), command=" ".join(sys.argv),
        env=dict(python=platform.python_version(), platform=platform.platform(),
                 **{m: getattr(__import__(m), "__version__", None) for m in ("numpy", "pandas", "pyarrow")}))
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / "pass2.json"
    tmp = f.with_name(f"pass2.{os.getpid()}.tmp.json")
    tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    os.replace(tmp, f)
    return out, f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass2", action="store_true")
    ap.add_argument("--out", default=str(OUT), help="pass 2 output directory")
    ap.add_argument("--max-rows", type=int, default=None, help="SMOKE ONLY: first rows of each corpus")
    a = ap.parse_args()
    if a.pass2:
        # The former guard ("pass 2 runs only after the artifact groups are logged in DECISIONS.md") is lifted: the
        # groups were frozen and logged in docs/DECISIONS.md, entry "2026-12-10 - PRE-RUN AMENDMENT (before any ladder
        # run and before any February/external stump metric)", i.e. docs/PREREGISTRATION.md Amendment 1.
        out, f = pass2(a.out, a.max_rows)
        print(f"pass 2 -> {f}  ({out['run']})")
        for r in out["features"]:
            if r["amendment1"] or r["top15_pass1"]:
                rr = r["results"]
                print(f"{r['feature']:28s} " + "  ".join(
                    f"{k}: BA {rr[k]['ba']:.4f}" for k in ("february_novel", "february_natural", "ton_iot_all_flows",
                                                           "ton_iot_distinct", "cicids2018_all_flows",
                                                           "cicids2018_distinct") if rr[k]["ba"] is not None))
    else:
        for r in pass1()[:15]:
            print(f"{r['feature']:28s} val BA={r['val_ba']:.4f} train BA={r['train_ba']:.4f} eta2={r['host_eta2']:.3f} "
                  f"{r['direction']}{r['cut']:.3f} {'ARTIFACT' if r['artifact_rule_pass'] else ''}")
