"""Encoded, memory-mapped store per SOURCE dataset (built once; read-only inputs are never modified).

Per dataset, data/processed/store_<name>/ holds:
  feat.npy   (n, 46) float32  sign-log1p of the 46 non-identifier NetFlow features (NaN for non-finite values)
  ids.npy    (n, 13) float32  identifiers encoded WITHOUT sign-log1p (review M2): FLOW_START/END as seconds since the
                              dataset's first flow; IPv4 src/dst as 4 octets each; L4 ports and DNS_QUERY_ID raw
  y.npy      (n,)    int16    target class code (dataset-specific class list; 0 = Benign)
  ttl.npy    (n,)    float32  raw MIN_TTL (integer-valued) for the TTL rule (review m5: no float reconstruction)
  h_fl.npy   (n,)    uint64   hash of raw features + target label  -> duplicate definition (protocol-independent)
  h_f.npy    (n,)    uint64   hash of raw features only            -> temporal novelty (flow seen in another period)
  t.npy      (n,)    int64    FLOW_START_MILLISECONDS
  part.npy   (n,)    int8     period code (UNSW: 0 = January, 1 = February; CIC: capture-day index)
  meta.json                   columns, classes, class map, counts, checks (incl. Label == (Attack != Benign))
"""
import json, pathlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[1]
ID_RAW = ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "IPV4_SRC_ADDR", "L4_SRC_PORT",
          "IPV4_DST_ADDR", "L4_DST_PORT", "DNS_QUERY_ID"]
ID_ENC = (["FLOW_START_S", "FLOW_END_S"] + [f"IPV4_SRC_O{i}" for i in range(1, 5)] + ["L4_SRC_PORT"]
          + [f"IPV4_DST_O{i}" for i in range(1, 5)] + ["L4_DST_PORT", "DNS_QUERY_ID"])
LABELS = ["Label", "Attack"]


def source_host_id(ids) -> np.ndarray:
    """Exact IPv4 source address (int64) from the encoded identifier columns IPV4_SRC_O1..O4 of ids.npy.

    The octets are stored as float32. Combine them in int64 only: a float32 cannot hold a 32-bit address (at these
    magnitudes only multiples of 16 to 256 are representable), so float arithmetic merges neighbouring addresses into one
    "host". This was the bug found on 2026-12-21 in src/stump_scan.py (7 instead of 38 January source hosts;
    docs/DEVIATIONS.md D20)."""
    j = ID_ENC.index("IPV4_SRC_O1")
    o = np.rint(np.asarray(ids)[:, j:j + 4]).astype(np.int64)
    assert o.min(initial=0) >= 0 and o.max(initial=0) <= 255, "IPv4 octets out of range"
    return (o[:, 0] << 24) | (o[:, 1] << 16) | (o[:, 2] << 8) | o[:, 3]


def ip_str(h) -> str:
    """Dotted-quad text of an int64 IPv4 address from source_host_id."""
    h = int(h)
    return ".".join(str((h >> s) & 255) for s in (24, 16, 8, 0))

UNSW_CLASSES = ["Benign", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance",
                "Shellcode", "Worms"]
CIC_MAP = {  # pre-registered merge of CIC-IDS2018 families (several collapse to 1 distinct flow after dedup)
    "Benign": "Benign",
    "DoS_attacks-GoldenEye": "DoS", "DoS_attacks-Slowloris": "DoS", "DoS_attacks-SlowHTTPTest": "DoS",
    "DoS_attacks-Hulk": "DoS",
    "DDoS_attacks-LOIC-HTTP": "DDoS", "DDOS_attack-LOIC-UDP": "DDoS", "DDOS_attack-HOIC": "DDoS",
    "FTP-BruteForce": "BruteForce", "SSH-Bruteforce": "BruteForce",
    "Brute_Force_-Web": "WebAttack", "Brute_Force_-XSS": "WebAttack", "SQL_Injection": "WebAttack",
    "Bot": "Bot", "Infilteration": "Infiltration",
}
CIC_CLASSES = ["Benign", "DoS", "DDoS", "BruteForce", "WebAttack", "Bot", "Infiltration"]

DATASETS = {
    "unsw": dict(source=str(ROOT / "data" / "processed" / "nf_unsw_nb15_v3.parquet"), classes=UNSW_CLASSES,
                 class_map={c: c for c in UNSW_CLASSES}, period="month"),
    "cic2018": dict(source=r"C:\Users\PJB\Desktop\NIDS\study\data\NF-CICIDS2018-v3.parquet", classes=CIC_CLASSES,
                    class_map=CIC_MAP, period="day"),
}


def store_dir(name):
    return ROOT / "data" / "processed" / f"store_{name}"


def _octets(s: pd.Series) -> np.ndarray:
    return s.astype(str).str.split(".", expand=True).astype(np.int64).to_numpy()


def build(name):
    cfg, d = DATASETS[name], store_dir(name)
    if (d / "meta.json").exists():
        return json.load(open(d / "meta.json"))
    pf = pq.ParquetFile(cfg["source"])
    all_cols = pf.schema_arrow.names
    feat_cols = [c for c in all_cols if c not in ID_RAW and c not in LABELS and c != "row_id"]
    n = pf.metadata.num_rows
    d.mkdir(parents=True, exist_ok=True)
    mm = lambda f, dt, shp: np.lib.format.open_memmap(d / f, mode="w+", dtype=dt, shape=shp)
    feat, ids = mm("feat.npy", np.float32, (n, len(feat_cols))), mm("ids.npy", np.float32, (n, len(ID_ENC)))
    y, ttl, part = mm("y.npy", np.int16, (n,)), mm("ttl.npy", np.float32, (n,)), mm("part.npy", np.int8, (n,))
    h_fl, h_f, tms = mm("h_fl.npy", np.uint64, (n,)), mm("h_f.npy", np.uint64, (n,)), mm("t.npy", np.int64, (n,))
    code = {c: i for i, c in enumerate(cfg["classes"])}
    t0 = min(pq.read_metadata(cfg["source"]).row_group(g).column(all_cols.index("FLOW_START_MILLISECONDS"))
             .statistics.min for g in range(pf.num_row_groups))
    days, pos, label_mismatch, unknown = {}, 0, 0, set()
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g).to_pandas()
        m = len(t)
        att = t["Attack"].astype(str)
        unknown |= set(att.unique()) - set(cfg["class_map"])
        tgt = att.map(cfg["class_map"])
        y[pos:pos + m] = tgt.map(code).to_numpy(np.int16)
        label_mismatch += int(((t["Label"].to_numpy() != 0) != (att.to_numpy() != "Benign")).sum())
        raw = t[feat_cols].to_numpy(np.float64, copy=True)
        raw[~np.isfinite(raw)] = np.nan
        feat[pos:pos + m] = (np.sign(raw) * np.log1p(np.abs(raw))).astype(np.float32)
        fr = pd.DataFrame(raw)
        h_f[pos:pos + m] = pd.util.hash_pandas_object(fr, index=False).to_numpy()
        fr["__y"] = y[pos:pos + m]
        h_fl[pos:pos + m] = pd.util.hash_pandas_object(fr, index=False).to_numpy()
        ttl[pos:pos + m] = t["MIN_TTL"].to_numpy(np.float32)
        st = t["FLOW_START_MILLISECONDS"].to_numpy(np.int64)
        tms[pos:pos + m] = st
        ids[pos:pos + m, 0] = (st - t0) / 1000.0
        ids[pos:pos + m, 1] = (t["FLOW_END_MILLISECONDS"].to_numpy(np.int64) - t0) / 1000.0
        ids[pos:pos + m, 2:6] = _octets(t["IPV4_SRC_ADDR"])
        ids[pos:pos + m, 6] = t["L4_SRC_PORT"].to_numpy(np.float64)
        ids[pos:pos + m, 7:11] = _octets(t["IPV4_DST_ADDR"])
        ids[pos:pos + m, 11] = t["L4_DST_PORT"].to_numpy(np.float64)
        ids[pos:pos + m, 12] = t["DNS_QUERY_ID"].to_numpy(np.float64)
        ts = pd.to_datetime(st, unit="ms")
        if cfg["period"] == "month":
            part[pos:pos + m] = (ts.month != 1).astype(np.int8)          # 0 = January, 1 = February
        else:
            keys = ts.strftime("%m-%d")
            for k in np.unique(keys):
                days.setdefault(k, len(days))
            part[pos:pos + m] = np.array([days[k] for k in keys], dtype=np.int8)
        pos += m
    assert pos == n and not unknown, (pos, n, unknown)
    assert label_mismatch == 0, f"{label_mismatch} rows where Label disagrees with Attack"
    for a in (feat, ids, y, ttl, part, h_fl, h_f, tms):
        a.flush()
    yc = np.bincount(np.asarray(y), minlength=len(cfg["classes"]))
    meta = dict(name=name, source=cfg["source"], rows=n, feat_cols=feat_cols, id_cols=ID_ENC,
                classes=cfg["classes"], class_map=cfg["class_map"], class_counts=dict(zip(cfg["classes"], yc.tolist())),
                capture_start_ms=int(t0), periods=days or {"Jan": 0, "Feb": 1},
                label_attack_mismatches=label_mismatch,
                n_distinct_features_label=int(len(np.unique(np.asarray(h_fl)))),
                n_distinct_features=int(len(np.unique(np.asarray(h_f)))))
    json.dump(meta, open(d / "meta.json", "w"), indent=1)
    return meta


def load(name):
    """Return dict of memmapped arrays + meta for a built store."""
    meta = build(name)
    d = store_dir(name)
    arr = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in ("feat", "ids", "y", "ttl", "part", "h_fl", "h_f", "t")}
    return arr | {"meta": meta}


if __name__ == "__main__":
    import sys
    for nm in (sys.argv[1:] or list(DATASETS)):
        m = build(nm)
        print(nm, m["rows"], "rows |", m["n_distinct_features_label"], "distinct (features+label) |",
              m["class_counts"])
