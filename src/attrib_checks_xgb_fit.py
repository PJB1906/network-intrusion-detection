"""Supplementary evidence for docs/DEVIATIONS.md D15a (review N2): did the fixed-rounds label-shuffled XGBoost fit the
permuted labels beyond the majority class? Re-fits it exactly as src/attrib_checks.fit_xgb_fixed (same data, rng
30000 + seed, n_estimators = trained n_trees, no early stopping), checks that its attribution shares reproduce the
stored experiments/attrib_checks/randomisation/xgboost/seed<k>.json, and reports, on the PERMUTED training labels:
majority-class rate, accuracy, balanced accuracy and attack recall (+ the same for the trained model on the true labels).
Also checks that the corrected run's registered-arm draws (draws_es) equal the archived registered_bf16 draws (N5).
Output: experiments/attrib_checks/xgb_label_fit.json.   Usage: python -m src.attrib_checks_xgb_fit
"""
import json
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from . import attrib_checks as A
from . import train as T
from .data import prepare
from .protocol import PROTOCOLS


def main():
    out = dict(script="src/attrib_checks_xgb_fit.py", seeds={})
    for s in A.SEEDS:
        stored = json.load(open(A.OUT / "randomisation" / "xgboost" / f"seed{s}.json"))
        reg = json.load(open(A.REGISTERED / "randomisation" / "xgboost" / f"seed{s}.json"))
        T.set_seed(s)
        d = prepare(PROTOCOLS[A.PROT], s)
        C = len(d["meta"]["classes"])
        m = A._metrics("xgboost", s)
        yp = np.random.default_rng(30000 + s).permutation(d["y_train"])
        d2 = dict(d, y_train=yp)
        T.set_seed(s)
        M, acc = A.fit_xgb_fixed(d2, m["train_info"]["config"], s, C, int(m["train_info"]["n_trees"]))
        pred = M.logp(d["x_train"]).argmax(1)
        att = yp != 0
        sh = A.attribute(M.logp, d, s, "benign")["share_attack_mean"]
        sh_st = stored["draws"][0]["share_attack_mean"]
        es_new, es_reg = stored["draws_es"][0], reg["draws"][0]
        out["seeds"][f"seed{s}"] = dict(
            majority_rate=float(np.mean(yp == np.bincount(yp).argmax())), accuracy_permuted=float(np.mean(pred == yp)),
            balanced_accuracy_permuted=float(balanced_accuracy_score(yp, pred)),
            attack_recall_permuted=float(np.mean(pred[att] != 0)),
            n_attack_predicted=int(np.sum(pred != 0)),
            shares_reproduce_stored=bool(max(abs(sh[g] - sh_st[g]) for g in sh_st) <= 1e-6),
            max_share_diff_vs_stored=float(max(abs(sh[g] - sh_st[g]) for g in sh_st)),
            registered_arm_reproduced=bool(es_new["n_trees"] == es_reg["n_trees"] and
                                           max(abs(es_new["share_attack_mean"][g] - es_reg["share_attack_mean"][g])
                                               for g in es_reg["share_attack_mean"]) <= 1e-6),
            registered_arm_n_trees=es_new["n_trees"])
        print(s, out["seeds"][f"seed{s}"], flush=True)
    A._save(out, A.OUT / "xgb_label_fit.json")


if __name__ == "__main__":
    main()
