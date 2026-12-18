"""External NetFlow-v3 corpora for frozen-model transfer tests (binary attack vs benign), using EVERY flow.

The read-only source Parquet files are converted once into float32 sign-log1p arrays (memory-mapped .npy) holding all
non-identifier feature columns, plus a binary label vector. Frozen models are then applied in chunks, so the full
27.5M-flow ToN-IoT-v3 and 20.1M-flow CICIDS2018-v3 corpora are scored without any sampling.
"""
import json, pathlib
import numpy as np
import pyarrow.parquet as pq

from .store import ID_RAW as ID_COLS, LABELS as LABEL_COLS

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = {
    "ton_iot": r"C:\Users\PJB\Desktop\NIDS\study\data\NF-ToN-IoT-v3.parquet",
    "cicids2018": r"C:\Users\PJB\Desktop\NIDS\study\data\NF-CICIDS2018-v3.parquet",
}
CHUNK = 1_000_000


def _dir(name):
    return ROOT / "data" / "processed" / f"external_{name}_full"


def build_full(name):
    """One-off conversion of the full corpus; returns (x memmap, y memmap, column names)."""
    d = _dir(name)
    if (d / "meta.json").exists():
        meta = json.load(open(d / "meta.json"))
        return (np.load(d / "x.npy", mmap_mode="r"), np.load(d / "y.npy", mmap_mode="r"), meta["cols"])
    from .data import slog
    pf = pq.ParquetFile(SOURCES[name])
    cols = [c for c in pf.schema_arrow.names if c not in ID_COLS and c not in LABEL_COLS]
    n = pf.metadata.num_rows
    d.mkdir(parents=True, exist_ok=True)
    x = np.lib.format.open_memmap(d / "x.npy", mode="w+", dtype=np.float32, shape=(n, len(cols)))
    y = np.lib.format.open_memmap(d / "y.npy", mode="w+", dtype=np.int8, shape=(n,))
    pos = 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=cols + ["Label"]).to_pandas()
        v = t[cols].to_numpy(np.float64, copy=True)
        v[~np.isfinite(v)] = np.nan
        x[pos:pos + len(t)] = slog(v).astype(np.float32)
        y[pos:pos + len(t)] = (t["Label"].to_numpy() != 0).astype(np.int8)
        pos += len(t)
    assert pos == n
    x.flush(); y.flush()
    json.dump(dict(source=SOURCES[name], rows=n, cols=cols, attack_share=float(np.asarray(y).mean())),
              open(d / "meta.json", "w"), indent=1)
    return np.load(d / "x.npy", mmap_mode="r"), np.load(d / "y.npy", mmap_mode="r"), cols


def build_family(name):
    """One-off: attack-family codes (int16; 0 = Benign) and flow start times (int64 ms) for every flow, plus a check
    that the binary Label agrees with the family name on every row. Returns (fam memmap, t memmap, family names)."""
    d = _dir(name)
    meta = json.load(open(d / "meta.json"))
    if "families" in meta:
        return (np.load(d / "fam.npy", mmap_mode="r"), np.load(d / "t.npy", mmap_mode="r"), meta["families"])
    pf = pq.ParquetFile(SOURCES[name])
    n = pf.metadata.num_rows
    fam = np.lib.format.open_memmap(d / "fam.npy", mode="w+", dtype=np.int16, shape=(n,))
    tt = np.lib.format.open_memmap(d / "t.npy", mode="w+", dtype=np.int64, shape=(n,))
    families, pos, bad = ["Benign"], 0, 0
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=["Attack", "Label", "FLOW_START_MILLISECONDS"]).to_pandas()
        att = t["Attack"].astype(str).to_numpy()
        for a in np.unique(att):
            if a not in families:
                families.append(a)
        code = {a: i for i, a in enumerate(families)}
        fam[pos:pos + len(t)] = np.array([code[a] for a in att], dtype=np.int16)
        bad += int(((t["Label"].to_numpy() != 0) != (att != "Benign")).sum())
        tt[pos:pos + len(t)] = t["FLOW_START_MILLISECONDS"].to_numpy(np.int64)
        pos += len(t)
    assert pos == n
    fam.flush(); tt.flush()
    meta.update(families=families, label_family_mismatches=bad,
                family_counts={f: int(c) for f, c in zip(families, np.bincount(np.asarray(fam), minlength=len(families)))})
    json.dump(meta, open(d / "meta.json", "w"), indent=1)
    return np.load(d / "fam.npy", mmap_mode="r"), np.load(d / "t.npy", mmap_mode="r"), families


def build_unique(name, chunk=CHUNK):
    """One-off: distinct feature vectors (in the stored float32 sign-log1p space, i.e. exactly what a model sees) of
    the whole corpus. Returns (uniq_idx: first-occurrence row of each distinct vector, sorted; inverse: row -> unique
    id). Scoring only the distinct vectors and expanding by `inverse` gives identical per-flow scores and metrics for
    EVERY flow (no flow is dropped; this is exact de-duplicated computation, not sampling)."""
    d = _dir(name)
    if (d / "uniq_idx.npy").exists():
        return np.load(d / "uniq_idx.npy", mmap_mode="r"), np.load(d / "inverse.npy", mmap_mode="r")
    import pandas as pd
    x, y, _ = build_full(name)
    h = np.empty(len(y), np.uint64)
    for s in range(0, len(y), chunk):
        h[s:s + chunk] = pd.util.hash_pandas_object(pd.DataFrame(np.asarray(x[s:s + chunk])), index=False).to_numpy()
    _, first, inv = np.unique(h, return_index=True, return_inverse=True)
    order = np.argsort(first)                       # renumber unique ids by first occurrence (ascending row index)
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    uniq_idx, inverse = first[order].astype(np.int64), rank[inv].astype(np.int32)
    np.save(d / "uniq_idx.npy", uniq_idx); np.save(d / "inverse.npy", inverse)
    meta = json.load(open(d / "meta.json"))
    meta["n_unique_vectors"] = int(len(uniq_idx))
    json.dump(meta, open(d / "meta.json", "w"), indent=1)
    return np.load(d / "uniq_idx.npy", mmap_mode="r"), np.load(d / "inverse.npy", mmap_mode="r")


def iter_unique(name, model_cols, chunk=CHUNK):
    """Yield (x_slog of distinct vectors restricted to model_cols) chunk by chunk, in unique-id order."""
    x, _, cols = build_full(name)
    uniq, _ = build_unique(name)
    j = [cols.index(c) for c in model_cols]
    for s in range(0, len(uniq), chunk):
        idx = np.asarray(uniq[s:s + chunk])
        yield np.asarray(x[idx])[:, j]


def iter_chunks(name, model_cols):
    """Yield (x_slog chunk restricted to model_cols in that order, y chunk) over the whole corpus."""
    x, y, cols = build_full(name)
    j = [cols.index(c) for c in model_cols]
    for s in range(0, len(y), CHUNK):
        yield np.asarray(x[s:s + CHUNK][:, j]), np.asarray(y[s:s + CHUNK])


if __name__ == "__main__":
    for nm in SOURCES:
        x, y, c = build_full(nm)
        print(nm, x.shape, "attack share", round(float(np.asarray(y).mean()), 4))
