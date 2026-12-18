"""Novel-input masks of a prepared split (DECISIONS.md 2026-12-10; paper method section, "novel-input subset").

A test flow is NOVEL-INPUT when its model input (the run's frozen imputation + standardisation + top-k selection,
data.prepare) does not occur among the training inputs of the same (protocol, seed). src/data.py computes this mask
(out["novel_<part>"]) and src/train.py stores the metrics of the novel subset (metrics.<part>.sub_novel_input), but the
per-row mask itself is not saved. src/stats.py needs it for two analyses the stored metrics cannot give:
  * F-RQ1 P3 arm: real (non-SMOTE) AND novel-input rows (sub_novel_input includes the synthetic SMOTE test rows);
  * F-RQ2: per-15-minute-block confusion matrices of the novel subset (crossed seeds x blocks bootstrap).
The mask is recomputed with the same code (data.prepare on the cached split; deterministic, CPU only) and cached in
experiments/stats/cache/novel_masks/<protocol>_s<seed>_<part>.npz, keyed by the split-cache file's size and mtime and
DATA_VERSION. Callers check the novel count against metrics.json (data.n_<part> - data.n_inputseen_<part>).
"""
from __future__ import annotations

import hashlib
import os
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "experiments" / "stats" / "cache" / "novel_masks"
FORMAT = 1


def _split_fingerprint(protocol, seed):
    from .data import _cache_path, DATA_VERSION
    from .protocol import PROTOCOLS
    f = _cache_path(PROTOCOLS[protocol], seed)
    if not f.exists():
        raise FileNotFoundError(f"split cache {f} not found (run data.prepare first)")
    st = f.stat()
    return f"v{FORMAT}|data{DATA_VERSION}|{f.name}|{st.st_size}|{st.st_mtime_ns}"


def novel_mask(protocol, seed, part="test", cache_dir=CACHE):
    """(rows, novel) for one prepared split: store row ids of `part` (negative = synthetic SMOTE row) and the boolean
    novel-input mask, in the row order of data.prepare (= outputs.npz <part>_row)."""
    fp = _split_fingerprint(protocol, seed)
    cf = pathlib.Path(cache_dir) / f"{protocol}_s{int(seed)}_{part}.npz"
    if cf.exists():
        try:
            with np.load(cf, allow_pickle=False) as z:
                if str(z["fingerprint"]) == fp:
                    return z["rows"].astype(np.int64), z["novel"].astype(bool)
        except Exception as e:                       # a corrupt cache file is rebuilt (never silently used)
            print(f"  .. novel-mask cache {cf.name} unreadable ({e!r}); rebuilding", flush=True)
    from . import data
    from .protocol import PROTOCOLS
    d = data.prepare(PROTOCOLS[protocol], int(seed))
    rows, novel = np.asarray(d[f"row_{part}"], dtype=np.int64), np.asarray(d[f"novel_{part}"], dtype=bool)
    n_seen = d["meta"].get(f"n_inputseen_{part}")
    if n_seen is not None and int((~novel).sum()) != int(n_seen):
        raise RuntimeError(f"{protocol} s{seed} {part}: recomputed novel mask disagrees with the split meta")
    cf.parent.mkdir(parents=True, exist_ok=True)
    tmp = cf.with_name(f"{cf.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, rows=rows, novel=novel, fingerprint=np.array(fp),
                        rows_sha=np.array(hashlib.sha1(rows.tobytes()).hexdigest()[:20]))
    os.replace(tmp, cf)
    return rows, novel
