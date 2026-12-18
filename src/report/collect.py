"""Collect every experiments/results/**/metrics.json into one tidy CSV (the only source for paper tables/figures).

Usage: python -m src.report.collect  ->  experiments/summary/runs.csv and summary.csv (mean, std, n per protocol x model)
"""
import json, pathlib
import pandas as pd
from ..protocol import ID_COLS, ARTIFACT_COLS, PROTOCOLS
from ..data import DATA_VERSION

ROOT = pathlib.Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "experiments" / "results", ROOT / "experiments" / "summary"
KEYS = ["macro_f1", "accuracy", "balanced_accuracy", "mcc", "bin_f1", "bin_fpr", "bin_recall", "bin_precision",
        "bin_balanced_accuracy", "bin_pr_auc", "bin_dr_at_1pct_fpr"]


def main():
    rows, stale = [], []
    for f in RES.glob("*/*/seed*/metrics.json"):
        d = json.load(open(f))
        m, info, data = d["metrics"], d["train_info"], d["data"]
        if (data.get("version") != DATA_VERSION or d["protocol"] not in PROTOCOLS
                or data["protocol"] != PROTOCOLS[d["protocol"]].to_dict()):
            stale.append(str(f)); continue                             # never mix results from older pipelines
        r = dict(protocol=d["protocol"], model=d["model"], seed=d["seed"],
                 fit_seconds=info.get("fit_seconds", info.get("train_seconds")), n_params=info.get("n_params"),
                 best_epoch=info.get("best_epoch"), n_train=data["n_train"], n_test=data["n_test"],
                 n_test_synthetic=data["n_test_synthetic"], n_test_copies_of_train=data["n_test_copies_of_train"],
                 n_test_copies_model_input=data.get("n_test_copies_of_train_model_input"),
                 shap_error=info.get("shap_error"))
        r.update({k: m.get(k) for k in KEYS})
        if "real_rows_only" in m:
            r.update({f"real_{k}": m["real_rows_only"].get(k) for k in KEYS})
        for c, v in m.get("per_class", {}).items():
            r[f"f1_{c}"] = v["f1"]
        for k in KEYS:
            if "natural_test" in m:                                    # temporal: all February flows (secondary)
                r[f"natural_{k}"] = m["natural_test"].get(k)
            if "novel_input_only" in m:                                # test flows unseen in model-input space
                r[f"novel_{k}"] = m["novel_input_only"].get(k)
        r["novel_n"] = m.get("novel_input_only", {}).get("n")
        for ext, em in m.get("external", {}).items():                 # frozen transfer (temporal protocols)
            for k in ("bin_balanced_accuracy", "bin_fpr", "bin_recall", "bin_pr_auc", "bin_f1"):
                r[f"{ext}_{k}"] = em.get(k)
        share = info.get("shap_share")
        if share:                                                      # where the model's attribution goes
            r["shap_identifier_share"] = sum(v for f, v in share.items() if f in ID_COLS)
            r["shap_ttl_share"] = sum(v for f, v in share.items() if f in ARTIFACT_COLS)
            r["shap_top_feature"] = max(share, key=share.get)
        rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows).sort_values(["protocol", "model", "seed"])
    runs.to_csv(OUT / "runs.csv", index=False)
    if stale:
        print(f"WARNING: ignored {len(stale)} stale result files from older pipeline versions")
    num = [c for c in runs.columns if c not in ("protocol", "model", "seed", "shap_top_feature", "shap_error")]
    summ = runs.groupby(["protocol", "model"])[num].agg(["mean", "std", "count"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(OUT / "summary.csv")
    print(f"{len(runs)} runs -> {OUT}")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(runs.groupby(["protocol", "model"])[["macro_f1", "bin_f1", "bin_fpr"]].mean().round(4))


if __name__ == "__main__":
    main()
