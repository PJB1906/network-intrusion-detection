"""Run matrix of the FULL v5.1 plan (docs/PREREGISTRATION.md; user-approved 2026-12-10), written as resumable job
lists for src/run_batch.py. Seed-major order, so complete seeds accumulate first.
Usage: python -m src.plan   ->  experiments/plans/{stageB_unsw.json, stageC_cic.json} + a size/estimate summary
"""
import json, pathlib
from .models_dl import HYBRIDS, COMPONENTS

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "plans"

BASE = ["dummy", "ttl_rule", "shallow_tree", "logistic_regression", "xgboost", "lightgbm", "random_forest",
        "mlp_tuned"]
PAPER13 = ["cnn_akgun2022", "lstm_akgun2022", "mlp_akgun2022"]
ABLATIONS = [m for h in HYBRIDS for m in COMPONENTS[h] if m not in ("xgboost",) and m not in PAPER13]
PITFALLS = ["p1_duplicates", "p2_prefit", "p3_oversample_first", "p3b_oversample_train_only", "p5_identifiers",
            "all_leaky"]
FACTORIAL = [f"fx_{a}_{b}" for a, b in (("p1", "p2"), ("p1", "p3"), ("p1", "p5"), ("p2", "p3"), ("p2", "p5"),
                                         ("p3", "p5"))] + \
            [f"fx_{a}_{b}_{c}" for a, b, c in (("p1", "p2", "p3"), ("p1", "p2", "p5"), ("p1", "p3", "p5"),
                                               ("p2", "p3", "p5"))]
FAST4 = ["logistic_regression", "xgboost", "lightgbm", "ttl_rule"]
LADDER = ["temporal_L1_no_ttl", "temporal_L2_no_ttl_sep", "temporal_ctrl_rand2", "temporal_ctrl_rand5"]
TEN, FIVE = list(range(10)), list(range(5))


def jobs(protocols, models, seeds, **extra):
    return [dict(protocol=p, model=m, seed=s, **extra) for s in seeds for p in protocols for m in models]


FAST = [m for m in BASE if m != "mlp_tuned"]            # dummy, TTL rule, shallow tree, LR, XGBoost, LightGBM, RF
DLB = ["mlp_tuned"] + HYBRIDS                            # tuned MLP + 6 hybrids
A_PRIORI2 = ["cnn_lstm_du2023", "dlnid_fu2022"]          # the two deep models fixed a priori (negative control)
SEEDS_LO, SEEDS_HI = FIVE, list(range(5, 10))


def stage_b():
    """Amendment 3 (2026-12-11; user limit: total run <= 7-8 days). Every pre-registered confirmatory cell is kept;
    descriptive extras are trimmed. Jobs carry a priority tier: tier 1 = confirmatory core (seeds 0-4), tier 2 =
    extra seeds of key cells + second temporal replicate, tier 3 = descriptive sensitivities. Ordered tier-major,
    then seed-major, so a deadline stop (experiments/runner/DEADLINE) can only lose tier-3/late-tier-2 work."""
    J = []
    # ---- tier 1: confirmatory core, seeds 0-4 ----
    J += jobs(["clean_temporal"], BASE + ["knn1"] + HYBRIDS + PAPER13 + ABLATIONS, SEEDS_LO, tier=1)  # F-RQ2/P6/RQ3
    J += jobs(LADDER, [m for m in BASE if m != "ttl_rule"] + HYBRIDS, FIVE, tier=1)                 # F-RQ3 ladder
    J += jobs(["clean_temporal_negctl"], ["xgboost"] + A_PRIORI2, FIVE, tier=1)                     # attribution check
    J += jobs(["clean_temporal_all46"], ["tree_cnn_arya2025"], FIVE, tier=1)                        # [16] component
    J += jobs(PITFALLS, BASE + HYBRIDS, FIVE, tier=1)          # F-RQ1, incl. P3b for ALL models (the P3 price is P3-P3b)
    J += jobs(["p1_duplicates", "all_leaky"], ["knn1"], FIVE, tier=1)
    J += jobs(FACTORIAL, FAST4, FIVE, tier=1)                                                       # F-RQ1 factorial
    J += jobs(["clean_random"], FAST + ["knn1"] + DLB + PAPER13, SEEDS_LO, tier=1)                  # companion
    # ---- tier 2: 10 seeds for the key clean_temporal cells; fast models 10 seeds on clean_random; replicate ----
    J += jobs(["clean_temporal"], BASE + ["knn1"] + HYBRIDS, SEEDS_HI, tier=2)
    J += jobs(["clean_random"], FAST + ["knn1"], SEEDS_HI, tier=2)
    J += jobs(["feb_forward"], BASE + HYBRIDS, FIVE, tier=2)            # prereg s3: fast + RF + 6 hybrids + MLP
    # ---- tier 3: descriptive sensitivities ----
    J += jobs(["temporal_p5"], ["logistic_regression", "xgboost", "lightgbm"] + A_PRIORI2, FIVE, tier=3)
    J += jobs(["p3_smote5k", "p3_smote_max"], FAST4, FIVE, tier=3)
    J += jobs(["clean_temporal_k10"], ["tree_cnn_arya2025", "xgboost"] + A_PRIORI2, FIVE, tier=3)  # M5 (reduced)
    J += jobs(["clean_temporal_all46"], ["xgboost"] + A_PRIORI2, FIVE, tier=3)
    J += jobs(["temporal_order_r1"], ["cnn_lstm_du2023", "cnn_lstm_du2023__convonly", "cnn_lstm_blocks_halbouni2022",
                                      "cnn_lstm_blocks_halbouni2022__convonly"], FIVE, tier=3)
    J += jobs(["clean_temporal"], ["cnn_lstm_blocks_halbouni2022", "cnn_bilstm_bensaid2023", "cnn_lstm_du2023",
                                   "inception_akgun2022"], FIVE, paper=True, tier=3)       # fidelity arm
    return J


def stage_c(best_hybrid):
    """NF-CICIDS2018-v3 price-list replication (prereg s8). best_hybrid: chosen on UNSW clean_random seed-100
    validation among the 6 hybrids (fixed before any CIC run)."""
    cic = ["cic_clean_random"] + [f"cic_{p}" for p in PITFALLS]
    J = jobs(cic, BASE[:-1], FIVE, tier=1)                # fast models + RF (no tuned MLP)
    # Amendment 3: the best hybrid only (CIC replicates the F-RQ1 price list; hybrid-vs-component is a UNSW temporal
    # question). Its deep runs use the equal sample budget (train.sample_budget_epochs).
    J += jobs(cic, [best_hybrid], FIVE, tier=1)
    return J


def order_seed_major(J):
    return sorted(J, key=lambda j: (j.get("tier", 1), j["seed"], j["protocol"], j["model"], j.get("paper", False)))


if __name__ == "__main__":
    import sys
    OUT.mkdir(parents=True, exist_ok=True)
    B = order_seed_major(stage_b())
    json.dump(B, open(OUT / "stageB_unsw.json", "w"), indent=0)
    print(f"stage B (UNSW): {len(B)} jobs")
    if len(sys.argv) > 1:
        C = order_seed_major(stage_c(sys.argv[1]))
        json.dump(C, open(OUT / "stageC_cic.json", "w"), indent=0)
        print(f"stage C (CIC, best hybrid {sys.argv[1]}): {len(C)} jobs")
    from collections import Counter
    print("jobs per protocol:", dict(Counter(j["protocol"] for j in B)))
