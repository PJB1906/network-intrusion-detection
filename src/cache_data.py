"""Convert the read-only source CSV to a typed Parquet cache in data/processed (source file is never modified)."""
import hashlib, sys, json, pathlib
import pandas as pd

SRC = r"C:\Users\PJB\Desktop\NIDS\NF-UNSW-NB15-v3.csv"
EXPECTED_SHA256 = "4ebb97bd74412d566137d95a6fc3ffd8f374f1cf8cfe204d007848e7a668f9b5"
OUT = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed" / "nf_unsw_nb15_v3.parquet"

def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()

if __name__ == "__main__":
    digest = sha256(SRC)
    if digest != EXPECTED_SHA256:
        sys.exit(f"SHA-256 mismatch: {digest}")
    df = pd.read_csv(SRC, low_memory=False)
    df["row_id"] = range(len(df))          # original file order, for traceability
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    json.dump({"source": SRC, "sha256": digest, "rows": len(df), "cols": df.shape[1]},
              open(OUT.with_suffix(".json"), "w"), indent=2)
    print("cached", df.shape, "->", OUT)
