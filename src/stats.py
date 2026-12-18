"""Confirmatory statistics of docs/PREREGISTRATION.md (design v5.1): sections 0, 2-5 and Amendment 1.

Input : experiments/results_v5/<protocol>/<model>/seed<k>/{metrics.json, outputs.npz, external_<corpus>.npz}
        written by src/train.py (TRAIN_VERSION 5). Reported runs = UNTAGGED seed directories, seeds 0-9.
Output: experiments/stats/<family>.json (every number, with the run files it came from) and <family>.md (tables
        generated from the same objects; no number is typed by hand). Per-(run, 15-min block) confusion matrices and
        binary counts are cached as compact arrays in experiments/stats/cache/.
CLI   : python -m src.stats --family rq1|rq2|p6|rq3|cic|coverage|all
        Missing or stale result cells are skipped and listed (never fatal); analyses use whatever exists.
        --tag/--seeds/--allow-stale/--n-boot/--n-perm/--results run the same code on other runs (smoke, pilot) for
        AUDITING only: the output goes to experiments/stats/dev_<tag>/ and every file says NOT REPORTABLE.

Run matrix (Amendment 3, 2026-12-11): every cell an analysis looks up is checked against plan_cells(), a mirror of
src/plan.py (stage_b tiers, stage_c) and src/stages.py (stage_b2) that tests/test_stats.py compares with those modules.
  * tier 1 / tier 2 / Stage C cells are REQUIRED: a missing one is listed under "missing" (never fatal);
  * tier 3 cells (descriptive sensitivities) and Stage B2 ('asp') cells are OPTIONAL (a deadline stop may cut them):
    a missing one is listed under "missing_optional" and never breaks an analysis;
  * a cell the plan does not schedule is never read and never counted as missing; any analysis look-up of such a
    cell is listed under "not_scheduled" (by design; this list is empty when the analyses match the plan).
  Amendment 3 consequences built in: clean_temporal key cells 10 seeds, components ([13] baselines, ablations) seeds
  0-4 (hybrid-vs-component contrasts use the common seeds 0-4); clean_random deep models seeds 0-4, fast models 0-9;
  P3b for ALL models (Amendment 3.2 as corrected on 2026-12-11, so the pre-registered P3 price P3 - P3b is estimable
  for every family; the NOT-ESTIMABLE/substitute path below only triggers if a P3b cell is missing); feb_forward
  without components; CIC best hybrid only.

Families
  rq1  F-RQ1 (s2) price of each pitfall, random-split family. Nadeau-Bengio corrected resampled t-test (variance factor
       1/J + n_test/n_train, n_test/n_train = 0.15/0.70): paired for P2, P5, P4 (and P3b - clean), Welch-type with
       per-arm corrected variances for P1 and P3 (= P3 on real test rows - P3b). One-sided minimum-effect test
       H0: price <= +0.02, Holm over 5 pitfalls x 2 families; the Bayesian correlated t-test posterior
       P(price > +0.02) is the same Student-t re-expressed (= 1 - p). P4 = (i) + (iii), a LOWER bound. Exact Shapley
       decomposition of ALL_LEAKY - clean over the 16 cells of {P1, P2, P3, P5}, two-way contrasts, additivity verdict;
       as-practised (re-tuned) sensitivity; binary prices at the FPR-1e-4 rule (secondary).
  rq2  F-RQ2 (s3) each hybrid vs its best own component and vs the best tree (12 tests; comparators chosen on
       validation) and vs the tuned MLP (6, descriptive) on February-novel macro-F1: crossed seeds x February-block
       bootstrap (Owen 2007), Holm, verdicts vs the ROPE; 30/60-min block sensitivity; second temporal replicate
       (feb_forward); in-distribution companion (clean_random, Nadeau-Bengio, descriptive).
  p6   P6 (s4) in-period - February-novel per model: macro-recall (primary), macro-F1, prevalence-reweighted macro-F1,
       detection rate at the validation FPR-1e-3 rule; seeds crossed with February blocks (January side: seeds only).
  rq3  F-RQ3 (s5 + Amendment 1) ladder contrasts L0-L1, L1-L2 for the DL and tree families on February-novel macro-F1
       (crossed bootstrap) and ToN-IoT / CICIDS2018 AUROC (see LIMITATION), Holm over 12, two-sided; per-rung family
       levels (for the ladder figure); Mundlak architecture-level association with a within-family permutation test;
       sign-agreement conclusion rule; negative-control check.
  cic  s8 replication of the F-RQ1 price list on NF-CICIDS2018-v3 (fast models + RF; DL "family" = the best hybrid
       only, Amendment 3.5). Same tests as rq1; Holm within this replication family (not part of the s2 family).
  coverage  every cell of the Amendment-3 run matrix: found / missing / stale per stage, tier and protocol.

Conventions
  * ROPE / margin +-0.02 (s0). alpha = 0.05 two-sided; every one-sided test is run at alpha/2 = 0.025, so each verdict
    can be read off the reported two-sided 95% interval.
  * Fixed class sets (s0): the classes with >= 30 flows in EVERY set compared, fixed before resampling. Macro metrics
    are always recomputed from SUMMED confusion matrices restricted to that set (they are not additive over blocks).
    In a bootstrap replicate a class with no true flow (possible only for rare, time-clustered classes) is skipped by
    that replicate's macro average; the number of non-finite replicates is reported.
  * Decision rules exactly as frozen on validation by src/train.py: adjusted prediction = argmax(logp - tau*log prior)
    (tau = train_info.tau.tau; prior = data.class_counts_train / n_train). Binary rates are the EXPECTED rates of the
    randomised Neyman-Pearson rule (attack if score > t, with probability gamma at score == t), compared in float32
    because scores are saved as float32. P4 binary terms use metrics.json (the test-selected checkpoint's scores are
    not saved).
  * LIMITATION (external AUROC): external_<corpus>.npz holds score histograms per family over ALL blocks, and
    per-block counts only at the three frozen thresholds, so a block-level AUROC cannot be recomputed. The
    pre-registered seeds x target-block interval for AUROC is therefore over SEEDS only. Since 2026-12-16 (audit B2,
    docs/DEVIATIONS.md D1) the VERDICT BASIS of every external AUROC contrast is the seed-level Student t-interval /
    t-test (df = n_seeds - 1, seed_t_test); the seeds-only percentile bootstrap is kept as secondary information
    (ci_bootstrap_seeds). A seeds x target-block bootstrap of the balanced accuracy at the frozen max-BA threshold is
    reported as a supplementary, block-aware check.
  * Two external views (Amendment 2.2; audit B1): 'flow' = corpus-wide AUROC over all flows (PRIMARY) and 'distinct' =
    each (family, feature vector) pair once (metrics.external[c].distinct, train._distinct_view; sensitivity). Every
    external contrast is computed on both; a contrast whose governing verdict differs is flagged
    'VIEW-DEPENDENT CONCLUSION' (rq3: ladder.view_comparison, external_transfer, sign_agreement.rows_distinct).
  * Sub-chance AUROC (audit M1): every reported external AUROC carries |AUROC - 0.5| and 'inverted' (mean < 0.5 and
    seed t-interval upper bound < 0.5). A contrast with an inverted arm gets the verdict 'inverted ranking', never
    'better'.
  * Governing verdict (reviewer M5): verdict_precedence(), better > worse > equivalent > not better > inconclusive;
    Holm governs significance, the interval + ROPE governs equivalence. Every table reports its verdict counts,
    including the number of inconclusive verdicts. Minimum detectable effects (reviewer M6): min_detectable_effect().
  * RQ3 conclusion rule (reviewer M3): sign_rule(), a single boolean agree_in_sign per comparison.
  * Excluded-class recall (audit M6): exact Clopper-Pearson PER SEED on distinct flows (recall_report), never pooled.
  * No silent drops (audit M7): any run file that exists but fails to load is printed, listed under load_failures and
    makes the family NOT REPORTABLE (settings.reportable = False); affected rows are flagged NOT REPORTABLE.

No synthetic or dummy data is used anywhere in this module. Its unit tests (tests/test_stats.py) use small
hand-constructed arrays only to check closed-form arithmetic.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import json
import math
import os
import pathlib
import platform
import sys
import traceback
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import factorial
from typing import Callable

import numpy as np
from scipy import stats as sps

from .protocol import PROTOCOLS

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results_v5"
STATS_DIR = ROOT / "experiments" / "stats"

TRAIN_VERSION = 5            # = src.train.TRAIN_VERSION (not imported: that loads torch); checked by tests/test_stats.py
DATA_VERSION = 5             # = src.data.DATA_VERSION; checked by tests/test_stats.py
ROPE = 0.02                  # s0: +-0.02 macro-F1; +-0.02 for binary rates
ALPHA = 0.05                 # two-sided; one-sided tests at ALPHA / 2
ALPHA_ONE_SIDED = ALPHA / 2
MIN_SUPPORT = 30             # s0 fixed-class-set rule
MIN_REPORT_SEEDS = 5         # s0: >= 5 seeds for every reported number
N_BOOT = 10_000              # s3
N_PERM = 10_000              # s5
NB_RHO = 0.15 / 0.70         # s2: n_test / n_train of the 70/15/15 random split
BASE_BLOCK_MS = 15 * 60 * 1000
BLOCK_MINUTES = (15, 30, 60)
SEEDS_10 = tuple(range(10))
SEEDS_5 = tuple(range(5))
RNG_ROOT = 20261210          # root of every bootstrap / permutation stream (fixed => reproducible)
_CHUNK = 1000                # bootstrap replicates per block-weight matrix (fixed: results do not depend on memory)
CACHE_FORMAT = 1
RULES = ("max_ba", "fpr_0.001", "fpr_0.0001")

# ----------------------------------------------------------------------------------------- pre-registered model sets
HYBRIDS = ["cnn_lstm_blocks_halbouni2022", "cnn_bilstm_bensaid2023", "cnn_lstm_du2023", "dlnid_fu2022",
           "inception_akgun2022", "tree_cnn_arya2025"]
REF = dict(zip(HYBRIDS, ["[3]", "[4]", "[5]", "[8]", "[13]", "[16]"]))
ABLATION_VARIANTS = {"cnn_lstm_blocks_halbouni2022": ("convonly", "reconly"),
                     "cnn_bilstm_bensaid2023": ("convonly", "reconly"),
                     "cnn_lstm_du2023": ("convonly", "reconly"),
                     "dlnid_fu2022": ("convonly", "reconly", "nocbam", "noenc")}
ABLATIONS = [f"{h}__{v}" for h, vs in ABLATION_VARIANTS.items() for v in vs]
PAPER13 = ["cnn_akgun2022", "lstm_akgun2022", "mlp_akgun2022"]
DL_FAMILY = HYBRIDS + ["mlp_tuned"]                     # s2: 6 published hybrids + tuned MLP
TREE_FAMILY = ["xgboost", "lightgbm", "random_forest"]  # s2
FAMILIES = {"DL": DL_FAMILY, "trees": TREE_FAMILY}
FAST4 = ["logistic_regression", "xgboost", "lightgbm", "ttl_rule"]   # s2 factorial models
PARENT = {f"{h}__{v}": h for h, vs in ABLATION_VARIANTS.items() for v in vs}
PARENT.update({m: "inception_akgun2022" for m in PAPER13})
ALL46 = "clean_temporal_all46"
# s3 components: (model, {base protocol: protocol of that component's runs}); an empty map = the base protocol itself.
RQ2_COMPONENTS = {h: [(f"{h}__{v}", {}) for v in vs] for h, vs in ABLATION_VARIANTS.items()}
RQ2_COMPONENTS["inception_akgun2022"] = [(m, {}) for m in PAPER13]                   # [13]: paper baselines
RQ2_COMPONENTS["tree_cnn_arya2025"] = [("tree_cnn_arya2025", {"clean_temporal": ALL46})]  # [16]: CNN on all 46
TEMPORAL_MODELS = (["dummy", "shallow_tree", "logistic_regression", "knn1", "xgboost", "lightgbm", "random_forest",
                    "mlp_tuned"] + HYBRIDS + PAPER13 + ABLATIONS)
RQ1_MAIN = ["clean_random", "p1_duplicates", "p2_prefit", "p3_oversample_first", "p3b_oversample_train_only",
            "p5_identifiers", "all_leaky"]
PITFALL_SPECS = {"P1": ("welch", "p1_duplicates", "clean_random"),
                 "P2": ("paired", "p2_prefit", "clean_random"),
                 "P3": ("welch", "p3_oversample_first", "p3b_oversample_train_only"),
                 "P4": ("p4", None, "clean_random"),
                 "P5": ("paired", "p5_identifiers", "clean_random")}
PLAYERS = ("P1", "P2", "P3", "P5")
RUNGS = {"L0": "clean_temporal", "L1": "temporal_L1_no_ttl", "L2": "temporal_L2_no_ttl_sep",
         "ctrl2": "temporal_ctrl_rand2", "ctrl5": "temporal_ctrl_rand5"}
LADDER_CONTRASTS = [("L0-L1", "L0", "L1"), ("L1-L2", "L1", "L2")]
LADDER_DESCRIPTIVE = [("L0-ctrl2", "L0", "ctrl2"), ("L0-ctrl5", "L0", "ctrl5"),
                      ("ctrl2-L1", "ctrl2", "L1"), ("ctrl5-L2", "ctrl5", "L2")]
CORPORA = ("ton_iot", "cicids2018")
SHORTCUT_GROUPS = ("ttl", "sep")       # Amendment 1: TTL + single-feature separators (replaces "TTL + packet")
MUNDLAK_PRIMARY = DL_FAMILY + TREE_FAMILY + ["logistic_regression", "shallow_tree"]
NEGCTL_PROTOCOL, NEGCTL_MODELS = "clean_temporal_negctl", ["xgboost", "cnn_lstm_du2023", "dlnid_fu2022"]


def _factorial_cells():
    cells = {frozenset(): "clean_random", frozenset(PLAYERS): "all_leaky",
             frozenset({"P1"}): "p1_duplicates", frozenset({"P2"}): "p2_prefit",
             frozenset({"P3"}): "p3_oversample_first", frozenset({"P5"}): "p5_identifiers"}
    for r in (2, 3):
        for combo in itertools.combinations(PLAYERS, r):
            cells[frozenset(combo)] = "fx_" + "_".join(c.lower() for c in combo)
    return cells


FACTORIAL_CELLS = _factorial_cells()     # coalition of pitfalls -> protocol name (16 cells)


# ======================================================================================== 0. run matrix (Amendment 3)
# Written out here because importing src.plan loads torch (via src.models_dl). tests/test_stats.py checks that
# plan_cells() equals src.plan.stage_b() + src.plan.stage_c(best) + the job list of src.stages.stage_b2().
PLAN_SOURCE = ("docs/PREREGISTRATION.md Amendment 3 (2026-12-11); src/plan.py stage_b (tiers 1-3) and stage_c; "
               "src/stages.py stage_b2 (as-practised, tag 'asp')")
PLAN_BASE = ["dummy", "ttl_rule", "shallow_tree", "logistic_regression", "xgboost", "lightgbm", "random_forest",
             "mlp_tuned"]
PLAN_FAST = [m for m in PLAN_BASE if m != "mlp_tuned"]          # dummy, TTL rule, shallow tree, LR, XGB, LGBM, RF
PITFALL_PROTOCOLS = ["p1_duplicates", "p2_prefit", "p3_oversample_first", "p3b_oversample_train_only",
                     "p5_identifiers", "all_leaky"]
FACTORIAL_PROTOCOLS = [n for n in FACTORIAL_CELLS.values() if n.startswith("fx_")]
LADDER_PROTOCOLS = [RUNGS[k] for k in ("L1", "L2", "ctrl2", "ctrl5")]
A_PRIORI2 = ["cnn_lstm_du2023", "dlnid_fu2022"]                   # the two deep models fixed a priori
BEST_HYBRID_FILE = ROOT / "experiments" / "plans" / "stageC_best_hybrid.json"   # written by src.stages before Stage C
CIC_PREFIX = "cic_"


def plan_cells(best_hybrid=None):
    """{(protocol, model, seed, tag): dict(stage, tier, optional)} for every scheduled run (tag None = the main run;
    'paper' = fidelity paper-recipe arm; 'asp' = as-practised re-tuned arm). best_hybrid: the Stage C hybrid (None
    while it is not chosen yet: the CIC hybrid cells are then absent). Optional = tier 3 or Stage B2."""
    cells = {}

    def add(protocols, models, seeds, stage, tier, tag=None):
        for p in protocols:
            for m in models:
                for s in seeds:
                    k = (p, m, int(s), tag)
                    if k not in cells or tier < cells[k]["tier"]:
                        cells[k] = dict(stage=stage, tier=tier, optional=tier == 3 or stage == "B2")

    s5, s_hi = range(5), range(5, 10)
    dlb = ["mlp_tuned"] + HYBRIDS
    # ---- Stage B, tier 1: confirmatory core, seeds 0-4
    add(["clean_temporal"], PLAN_BASE + ["knn1"] + HYBRIDS + PAPER13 + ABLATIONS, s5, "B", 1)
    add(LADDER_PROTOCOLS, [m for m in PLAN_BASE if m != "ttl_rule"] + HYBRIDS, s5, "B", 1)
    add([NEGCTL_PROTOCOL], ["xgboost"] + A_PRIORI2, s5, "B", 1)
    add([ALL46], ["tree_cnn_arya2025"], s5, "B", 1)
    add(PITFALL_PROTOCOLS, PLAN_BASE + HYBRIDS, s5, "B", 1)       # Amendment 3.2 corrected: P3b for all models
    add(["p1_duplicates", "all_leaky"], ["knn1"], s5, "B", 1)
    add(FACTORIAL_PROTOCOLS, FAST4, s5, "B", 1)
    add(["clean_random"], PLAN_FAST + ["knn1"] + dlb + PAPER13, s5, "B", 1)
    # ---- Stage B, tier 2: seeds 5-9 of the key clean_temporal cells; fast models on clean_random; replicate
    add(["clean_temporal"], PLAN_BASE + ["knn1"] + HYBRIDS, s_hi, "B", 2)
    add(["clean_random"], PLAN_FAST + ["knn1"], s_hi, "B", 2)
    add(["feb_forward"], PLAN_BASE + HYBRIDS, s5, "B", 2)
    # ---- Stage B, tier 3: descriptive sensitivities (prereg s9; may be cut by the deadline)
    add(["temporal_p5"], ["logistic_regression", "xgboost", "lightgbm"] + A_PRIORI2, s5, "B", 3)
    add(["p3_smote5k", "p3_smote_max"], FAST4, s5, "B", 3)
    add(["clean_temporal_k10"], ["tree_cnn_arya2025", "xgboost"] + A_PRIORI2, s5, "B", 3)
    add([ALL46], ["xgboost"] + A_PRIORI2, s5, "B", 3)
    add(["temporal_order_r1"], ["cnn_lstm_du2023", "cnn_lstm_du2023__convonly", "cnn_lstm_blocks_halbouni2022",
                                "cnn_lstm_blocks_halbouni2022__convonly"], s5, "B", 3)
    add(["clean_temporal"], ["cnn_lstm_blocks_halbouni2022", "cnn_bilstm_bensaid2023", "cnn_lstm_du2023",
                             "inception_akgun2022"], s5, "B", 3, tag="paper")
    # ---- Stage B2: as-practised (xgboost, lightgbm re-tuned per pitfall protocol), seeds 0-4
    add(PITFALL_PROTOCOLS, ["xgboost", "lightgbm"], s5, "B2", 1, tag="asp")
    # ---- Stage C: CIC price-list replication (fast models + RF; best hybrid only, Amendment 3.5)
    cic = [CIC_PREFIX + "clean_random"] + [CIC_PREFIX + p for p in PITFALL_PROTOCOLS]
    add(cic, PLAN_FAST, s5, "C", 1)
    if best_hybrid:
        add(cic, [best_hybrid], s5, "C", 1)
    return cells


def read_best_hybrid(path=BEST_HYBRID_FILE):
    """The pre-registered Stage C hybrid (s8), recorded by src.stages before any CIC run; None if not chosen yet."""
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8")).get("best_hybrid")
    except (OSError, ValueError):
        return None


# ======================================================================================== 1. class sets
def fixed_class_set(sets_counts, min_support=MIN_SUPPORT):
    """s0: the classes with >= min_support flows in EVERY set compared (one class-count vector per evaluated set,
    e.g. every seed x arm). Returns (classes, excluded) as sorted lists of class indices."""
    rows = [np.asarray(c, dtype=np.float64).ravel() for c in sets_counts]
    if not rows:
        raise ValueError("fixed_class_set needs at least one class-count vector")
    a = np.vstack(rows)
    ok = (a >= min_support).all(axis=0)
    return [int(c) for c in np.flatnonzero(ok)], [int(c) for c in np.flatnonzero(~ok)]


def clopper_pearson(k, n, alpha=ALPHA):
    """Exact (Clopper-Pearson) two-sided 1 - alpha interval for a binomial proportion k / n."""
    k, n = int(k), int(n)
    if n <= 0:
        return None, None
    lo = 0.0 if k <= 0 else float(sps.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(sps.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def recall_report(cms, classes, class_names=None, alpha=ALPHA, flows_distinct=True):
    """Recall with Clopper-Pearson intervals for classes EXCLUDED from a fixed class set (s0).

    cms: {label (seed): (C, C) counts of ONE evaluation of the test set}. The exact interval is computed PER SEED on
    that seed's test flows of the class (audit M6, docs/DEVIATIONS.md D2): in every de-duplicated protocol each test
    flow is a distinct feature vector, so k/n are independent Bernoulli trials within one seed. Seeds are NOT pooled:
    the same flows evaluated by several seeds are repeated measurements, not new trials (pooling made the interval
    about sqrt(n_seeds) too narrow). flows_distinct=False marks protocols that keep duplicates (P1, ALL_LEAKY), where
    even the per-seed interval is optimistic (repeated vectors are not independent).

    Per class:
      per_label    : {seed: k, n, recall, ci (exact 1 - alpha)}
      seed_summary : n_seeds, recall median / min / max over seeds, the per-seed CP bounds' medians
                     ('ci_median_bounds') and envelope [min lower, max upper] ('ci_envelope'),
                     n flows per seed (min / max)
      pooled       : k, n, recall over seeds = mean recall weighted by flows (a POINT estimate only; no interval)."""
    out = {}
    for c in classes:
        per, K, N = {}, 0, 0
        for lab, cm in cms.items():
            cm = np.asarray(cm)
            k, n = int(cm[c, c]), int(cm[c].sum())
            K, N = K + k, N + n
            per[str(lab)] = dict(k=k, n=n, recall=k / n if n else None, ci=list(clopper_pearson(k, n, alpha)))
        name = class_names[c] if class_names else str(c)
        ok = [v for v in per.values() if v["n"] > 0]
        rec = np.array([v["recall"] for v in ok], dtype=np.float64)
        los = np.array([v["ci"][0] for v in ok], dtype=np.float64)
        his = np.array([v["ci"][1] for v in ok], dtype=np.float64)
        summ = dict(n_seeds=len(ok), flows_distinct=bool(flows_distinct), alpha=alpha,
                    recall_median=float(np.median(rec)) if ok else None,
                    recall_min=float(rec.min()) if ok else None, recall_max=float(rec.max()) if ok else None,
                    ci_median_bounds=[float(np.median(los)), float(np.median(his))] if ok else None,
                    ci_envelope=[float(los.min()), float(his.max())] if ok else None,
                    n_per_seed_min=int(min(v["n"] for v in ok)) if ok else 0,
                    n_per_seed_max=int(max(v["n"] for v in ok)) if ok else 0,
                    note="exact Clopper-Pearson per seed on that seed's distinct test flows; seeds not pooled"
                         + ("" if flows_distinct else "; this protocol KEEPS DUPLICATES, so the per-seed interval is "
                                                      "optimistic"))
        out[name] = dict(class_index=int(c), per_label=per, seed_summary=summ,
                         pooled=dict(k=K, n=N, recall=K / N if N else None,
                                     note="point estimate only: seeds re-evaluate the same flows, so no pooled "
                                          "interval is reported"))
    return out


DUPLICATE_KEEPING = ("p1_duplicates", "all_leaky")      # P1 in the coalition: the test split keeps duplicate vectors


def _flows_distinct(protocol):
    """False for protocols whose test split keeps duplicate feature vectors (P1 and every coalition containing it)."""
    p = protocol[len(CIC_PREFIX):] if protocol.startswith(CIC_PREFIX) else protocol
    return not (p in DUPLICATE_KEEPING or (p.startswith("fx_") and "p1" in p.split("_")))


# ======================================================================================== 2. metrics from summed counts
def _nanmean(a, axis=-1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def _nanvar(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float((a - a[0]).var(ddof=1)) if a.size > 1 else None   # shift: exactly 0 for constant replicates


def _div(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def class_scores(cm):
    """Per-class precision, recall, F1 and support from confusion matrices (..., C, C), rows = true class.
    Precision of a never-predicted class is 0 (sklearn zero_division=0); recall and F1 of a class without true flows
    are NaN (undefined), so macro averages skip it."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    sup, pred = cm.sum(-1), cm.sum(-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(pred > 0, tp / pred, 0.0)
        recall = np.where(sup > 0, tp / sup, np.nan)
        f1 = np.where(sup > 0, 2.0 * tp / (sup + pred), np.nan)
    return precision, recall, f1, sup


def macro_f1(cm, classes):
    """Macro-F1 over a FIXED class set from a (summed) confusion matrix; equals sklearn
    f1_score(labels=classes, average='macro', zero_division=0) when every class in the set has true flows."""
    return _nanmean(class_scores(cm)[2][..., list(classes)])


def macro_recall(cm, classes):
    """Macro-recall (balanced accuracy over the fixed class set; prevalence-invariant)."""
    return _nanmean(class_scores(cm)[1][..., list(classes)])


def reweight_rows(cm, target_counts):
    """Prevalence reweighting with weights pi_target / pi_source: row c keeps its conditional prediction distribution
    and is rescaled to target_counts[c] flows (the overall scale does not affect F1 or recall). Rows without flows
    stay 0. target_counts (..., C) broadcasts, e.g. (R, C) -> (R, C, C)."""
    cm = np.asarray(cm, dtype=np.float64)
    n = cm.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = np.where(n > 0, cm / n, 0.0)
    return cond * np.asarray(target_counts, dtype=np.float64)[..., :, None]


def balanced_accuracy_counts(v):
    """v[..., 4] = (benign flagged, benign total, attack flagged, attack total) -> balanced accuracy."""
    v = np.asarray(v, dtype=np.float64)
    return 0.5 * (_div(v[..., 2], v[..., 3]) + 1.0 - _div(v[..., 0], v[..., 1]))


def rate_counts(v):
    """v[..., 2] = (expected positives, total) -> rate."""
    v = np.asarray(v, dtype=np.float64)
    return _div(v[..., 0], v[..., 1])


# ======================================================================================== 3. tests on per-seed values
def _t_summary(est, se, df, margin=ROPE, alpha=ALPHA):
    out = dict(estimate=float(est), se=float(se), df=float(df), margin=margin)
    if se > 0 and np.isfinite(se):
        T = sps.t
        tq = float(T.ppf(1 - alpha / 2, df))
        z_m, z_n = (est - margin) / se, (est + margin) / se
        out.update(ci=[float(est - tq * se), float(est + tq * se)],
                   p_one_sided_margin=float(T.sf(z_m, df)),                 # H0: diff <= +margin
                   p_below_margin=float(T.cdf(z_m, df)),                    # H0: diff >= +margin
                   p_worse_margin=float(T.cdf(z_n, df)),                    # H0: diff >= -margin
                   p_tost=float(max(T.cdf(z_m, df), T.sf(z_n, df))),        # H0: |diff| >= margin
                   p_two_sided_zero=float(min(1.0, 2.0 * T.sf(abs(est) / se, df))),
                   t_margin=float(z_m))
    else:                                                                   # every seed gives the same value
        out.update(ci=[float(est), float(est)], p_one_sided_margin=0.0 if est > margin else 1.0,
                   p_below_margin=0.0 if est < margin else 1.0, p_worse_margin=0.0 if est < -margin else 1.0,
                   p_tost=0.0 if -margin < est < margin else 1.0,
                   p_two_sided_zero=0.0 if est != 0 else 1.0, t_margin=None, zero_variance=True)
    out["bctt_posterior_gt_margin"] = 1.0 - out["p_one_sided_margin"]
    return out


def nb_paired(d, rho=NB_RHO, margin=ROPE, alpha=ALPHA):
    """Nadeau & Bengio (2003) corrected resampled t-test on per-seed PAIRED differences d (same split per seed):
    var = (1/J + n_test/n_train) * s^2 with J - 1 df. One-sided minimum-effect p for H0: diff <= margin, p for
    H0: diff >= margin, TOST p, two-sided p for zero, and the Bayesian correlated t-test (Corani & Benavoli 2015;
    Benavoli et al. 2017) posterior P(diff > margin), which is the same Student-t re-expressed (= 1 - p)."""
    d = np.asarray(d, dtype=np.float64)
    J = int(d.size)
    if J < 2:
        return dict(n=J, estimate=float(d.mean()) if J else None, error="needs >= 2 seeds", kind="paired")
    var = float(d.var(ddof=1))
    out = _t_summary(float(d.mean()), math.sqrt((1.0 / J + rho) * var), J - 1, margin, alpha)
    out.update(n=J, sd=math.sqrt(var), rho=rho, var_factor=1.0 / J + rho, kind="paired")
    return out


def nb_welch(a, b, rho=NB_RHO, margin=ROPE, alpha=ALPHA):
    """Unpaired (Welch-type) Nadeau-Bengio test of mean(a) - mean(b) for arms drawn from DIFFERENT pools: each arm
    gets its own corrected variance (1/J_k + rho) s_k^2; Welch-Satterthwaite df; pairing is not claimed. The posterior
    re-expression uses the same Student-t (an approximation for the unpaired case)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ja, jb = int(a.size), int(b.size)
    if ja < 2 or jb < 2:
        return dict(n_a=ja, n_b=jb, error="needs >= 2 seeds per arm", kind="welch",
                    estimate=float(a.mean() - b.mean()) if ja and jb else None)
    va, vb = (1.0 / ja + rho) * float(a.var(ddof=1)), (1.0 / jb + rho) * float(b.var(ddof=1))
    df = (va + vb) ** 2 / (va ** 2 / (ja - 1) + vb ** 2 / (jb - 1)) if va + vb > 0 else float(ja + jb - 2)
    out = _t_summary(float(a.mean() - b.mean()), math.sqrt(va + vb), df, margin, alpha)
    out.update(n_a=ja, n_b=jb, var_a=va, var_b=vb, rho=rho, kind="welch")
    return out


def t_interval(x, alpha=ALPHA):
    """Plain Student-t interval of the mean (no Nadeau-Bengio correction); None with < 2 values."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return None
    se = float(x.std(ddof=1)) / math.sqrt(x.size)
    q = float(sps.t.ppf(1 - alpha / 2, x.size - 1))
    return [float(x.mean() - q * se), float(x.mean() + q * se)]


def holm(pvals):
    """Holm (1979) step-down adjusted p-values. Missing tests (None/NaN) keep the pre-registered family size: they
    enter with p = 1 (conservative) and are returned as None."""
    p = np.array([np.nan if v is None else float(v) for v in pvals], dtype=np.float64)
    m = p.size
    q = np.where(np.isnan(p), 1.0, p)
    order = np.argsort(q, kind="mergesort")
    adj, run = np.empty(m), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * q[j]))
        adj[j] = run
    return [None if np.isnan(p[j]) else float(adj[j]) for j in range(m)]


def verdict(lo, hi, margin=ROPE):
    """s3 verdict for a contrast (hybrid - comparator) from its two-sided 95% interval [lo, hi]."""
    if lo is None or hi is None:
        return None
    if lo > margin:
        return "better"
    if -margin < lo and hi < margin:
        return "equivalent"
    if hi < margin:
        return "not better"
    return "inconclusive"


def verdict_two_sided(lo, hi, margin=ROPE):
    """ROPE classification of a two-sided contrast: 'greater' / 'less' (interval beyond +-margin), 'equivalent'
    (inside), else 'inconclusive'."""
    if lo is None or hi is None:
        return None
    if lo > margin:
        return "greater"
    if hi < -margin:
        return "less"
    if -margin < lo and hi < margin:
        return "equivalent"
    return "inconclusive"


def holm_verdicts(p_better, p_not_better, p_tost, alpha_one=ALPHA_ONE_SIDED):
    """Family-wise s3 verdicts: Holm over the family separately for H0: diff <= +margin ('better'),
    H0: diff >= +margin ('not better') and the TOST H0: |diff| >= margin ('equivalent'), each at alpha/2.
    Returns (verdicts, holm p_better, holm p_not_better, holm p_tost)."""
    hb, hn, he = holm(p_better), holm(p_not_better), holm(p_tost)
    out = []
    for b, n, e in zip(hb, hn, he):
        if b is None:
            out.append(None)
        elif b < alpha_one:
            out.append("better")
        elif e is not None and e < alpha_one:
            out.append("equivalent")
        elif n is not None and n < alpha_one:
            out.append("not better")
        else:
            out.append("inconclusive")
    return out, hb, hn, he


# ---------------------------------------------------------------------- governing verdict (reviewer M5, 2026-12-16)
VERDICT_ORDER = ("better", "worse", "equivalent", "not better", "inconclusive")
INVERTED_LABEL = "inverted ranking"
NOT_REPORTABLE = "NOT REPORTABLE"


def verdict_precedence(holm_p_better, holm_p_worse, ci, margin=ROPE, alpha_test=ALPHA_ONE_SIDED, two_sided=False):
    """THE governing verdict of a contrast (A - B). One mechanical rule, applied in this order (first match wins):

        better > worse > equivalent > not better > inconclusive

      * better       : Holm-adjusted p of the 'better' hypothesis test < alpha_test
      * worse        : Holm-adjusted p of the 'worse' hypothesis test < alpha_test
      * equivalent   : the two-sided 95% interval lies strictly inside (-margin, +margin)   (ROPE = +-0.02)
      * not better   : the interval's upper bound < +margin   (one-sided families only; two_sided=True skips it,
                       because a two-sided contrast such as a ladder rung difference has no preferred direction)
      * inconclusive : otherwise

    Which evidence governs when Holm and the interval disagree: HOLM GOVERNS SIGNIFICANCE (better / worse); the
    INTERVAL + ROPE GOVERNS EQUIVALENCE and 'not better'. So a Holm-significant contrast whose interval also lies inside
    the ROPE is 'better' (precedence), and a contrast whose unadjusted interval clears the margin but whose Holm p does
    not is NOT 'better' (it falls through to the interval rules).

    The caller passes Holm-adjusted p-values of the family's own directional hypotheses:
      * minimum-effect families (F-RQ1 prices, F-RQ2 hybrid - comparator): p_better for H0: diff <= +margin and
        p_worse for H0: diff >= -margin, each Holm-adjusted over the family, alpha_test = alpha/2 (one-sided);
      * two-sided families (F-RQ3 ladder, test of zero): the Holm-adjusted two-sided p is passed as p_better when the
        estimate is > 0 and as p_worse when it is < 0 (None for the other), alpha_test = alpha.
    A None p-value counts as 'not significant'. Returns None when neither a p-value nor an interval is available."""
    lo, hi = (ci or (None, None))[:2] if ci else (None, None)
    if holm_p_better is None and holm_p_worse is None and (lo is None or hi is None):
        return None
    if holm_p_better is not None and holm_p_better < alpha_test:
        return "better"
    if holm_p_worse is not None and holm_p_worse < alpha_test:
        return "worse"
    if lo is not None and hi is not None:
        if -margin < lo and hi < margin:
            return "equivalent"
        if not two_sided and hi < margin:
            return "not better"
    return "inconclusive"


def apply_precedence(rows, p_better_key="p_one_sided_margin", p_worse_key="p_worse_margin", ci_key="ci",
                     margin=ROPE, alpha_test=ALPHA_ONE_SIDED, adjust=True, prefix=""):
    """Holm-adjust the two directional p-values over `rows` (one family; a row without a p-value keeps the family size,
    see holm()) and write {prefix}holm_p_better, {prefix}holm_p_worse and {prefix}verdict into every row.
    adjust=False: descriptive rows, unadjusted p-values (the keys say so). Returns verdict_counts(rows)."""
    pb = [r.get(p_better_key) for r in rows]
    pw = [r.get(p_worse_key) for r in rows]
    hb, hw = (holm(pb), holm(pw)) if adjust else (pb, pw)
    tag = "holm_" if adjust else "unadjusted_"
    for r, b, w in zip(rows, hb, hw):
        r[f"{prefix}{tag}p_better"], r[f"{prefix}{tag}p_worse"] = b, w
        r[f"{prefix}verdict"] = verdict_precedence(b, w, r.get(ci_key), margin, alpha_test, two_sided=False)
    return verdict_counts(rows, f"{prefix}verdict")


def verdict_counts(rows, key="verdict"):
    """Count of every verdict label in one table (reviewer M5: the number of inconclusive verdicts is reported)."""
    c = Counter("not computed" if r.get(key) is None else r.get(key) for r in rows)
    return dict(n_rows=len(rows), n_inconclusive=int(c.get("inconclusive", 0)),
                n_not_reportable=int(sum(1 for r in rows if r.get("not_reportable"))),
                counts={k: int(c[k]) for k in sorted(c, key=lambda k: (VERDICT_ORDER.index(k)
                                                                       if k in VERDICT_ORDER else 99, k))})


def seed_t_test(per_seed, margin=ROPE, alpha=ALPHA):
    """Seed-level one-sample Student t test / interval on per-seed contrast values (df = n_seeds - 1; no Nadeau-Bengio
    correction: the external corpora are a FIXED test set scored by every seed, so the seeds are the only replicated
    unit). Same output keys as nb_paired (ci, p_two_sided_zero, p_one_sided_margin, p_worse_margin, p_tost, se, df).
    This is the VERDICT BASIS for external AUROC contrasts (audit B2, docs/DEVIATIONS.md D1): a 5-seed percentile
    bootstrap can take at most C(9, 5) = 126 distinct values and under-covers."""
    x = np.asarray(per_seed, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(x.size)
    if n < 2:
        return dict(n=n, estimate=float(x.mean()) if n else None, error="needs >= 2 seeds",
                    kind="seed t (df = n - 1)")
    sd = float(x.std(ddof=1))
    out = _t_summary(float(x.mean()), sd / math.sqrt(n), n - 1, margin, alpha)
    out.update(n=n, sd=sd, kind="seed t (df = n - 1)")
    return out


def inversion(per_seed, alpha=ALPHA):
    """Sub-chance AUROC check (audit M1). inverted = mean AUROC < 0.5 AND the seed t-interval's upper bound < 0.5 (the
    score ranks benign flows ABOVE attacks, beyond seed noise). |AUROC - 0.5| = distance from chance (separability
    regardless of direction), mean over seeds of the per-seed distance."""
    x = np.asarray(per_seed, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return dict(auroc=None, abs_auroc_minus_half=None, ci_t=None, inverted=None, n=0)
    ci = t_interval(x, alpha)
    m = float(x.mean())
    return dict(auroc=m, abs_auroc_minus_half=float(np.abs(x - 0.5).mean()), ci_t=ci, n=int(x.size),
                inverted=bool(m < 0.5 and ci is not None and ci[1] < 0.5))


def min_detectable_effect(se, df=None, alpha=ALPHA, power=0.80, m_tests=1, margin=None):
    """Minimum detectable effect (reviewer M6): the smallest true difference delta that a test with the OBSERVED
    standard error `se` and `df` degrees of freedom would detect with probability `power`.

    Method: plug-in power analysis. The SE (observed seed variance, Nadeau-Bengio corrected where the test is; the
    bootstrap SD for bootstrap-based tests, with df=None = normal reference) is treated as known; power is evaluated
    EXACTLY from the noncentral t distribution with noncentrality delta / se (normal when df is None) and delta is found
    by root finding. Two levels are reported by the callers: alpha (unadjusted; also the LAST Holm step) and
    alpha / m_tests (Bonferroni = the FIRST, most stringent Holm step), which bracket the Holm-adjusted MDE.
      * 'two_sided_vs_zero': two-sided test of zero at alpha / m_tests (both rejection tails counted);
      * 'one_sided_vs_margin' (margin given): the minimum-effect test H0: diff <= +margin at alpha / (2 m_tests), so the
        detectable TRUE difference is margin + delta_1 (delta_1 = one-sided shift beyond the margin).
    Returns None values when se is not positive/finite."""
    out = dict(se=None if se is None else float(se), df=None if df is None else float(df), power=power,
               alpha=alpha, m_tests=int(m_tests), alpha_eff=alpha / m_tests, two_sided_vs_zero=None,
               one_sided_vs_margin=None, margin=margin)
    if se is None or not np.isfinite(se) or se <= 0:
        return out
    a = alpha / m_tests
    use_t = df is not None and np.isfinite(df) and df > 0
    if use_t:
        crit2, crit1 = float(sps.t.ppf(1 - a / 2, df)), float(sps.t.ppf(1 - a / 2, df))
        pw2 = lambda nc: float(sps.nct.sf(crit2, df, nc) + sps.nct.cdf(-crit2, df, nc))
        pw1 = lambda nc: float(sps.nct.sf(crit1, df, nc))
    else:
        crit2, crit1 = float(sps.norm.ppf(1 - a / 2)), float(sps.norm.ppf(1 - a / 2))
        pw2 = lambda nc: float(sps.norm.sf(crit2 - nc) + sps.norm.cdf(-crit2 - nc))
        pw1 = lambda nc: float(sps.norm.sf(crit1 - nc))
    from scipy.optimize import brentq

    def solve(pw):
        """Smallest noncentrality with power >= target (power is increasing in nc; scipy's nct can return NaN far in
        the upper tail, where the power is 1, so the bracket is grown from just above the critical value)."""
        f = lambda nc: (lambda v: (1.0 if nc > crit2 else 0.0) if not np.isfinite(v) else v)(pw(nc)) - power
        hi = crit2 + 1.0
        while f(hi) < 0:
            hi *= 1.5
        return float(brentq(f, 0.0, hi, xtol=1e-10))
    out["two_sided_vs_zero"] = solve(pw2) * float(se)
    if margin is not None:
        out["one_sided_vs_margin"] = float(margin) + solve(pw1) * float(se)
    return out


def attach_mde(rows, m_tests, se_key="se", df_key="df", margin=None, bootstrap=False):
    """Attach the MDE at alpha (unadjusted) and at alpha / m_tests (first Holm step) to every row of one family and
    return a family summary (min / median / max over rows). bootstrap=True: se = the crossed-bootstrap SD (boot_sd),
    normal reference (df None)."""
    vals = []
    for r in rows:
        se = r.get("boot_sd") if bootstrap else r.get(se_key)
        df = None if bootstrap else r.get(df_key)
        u = min_detectable_effect(se, df, m_tests=1, margin=margin)
        h = min_detectable_effect(se, df, m_tests=m_tests, margin=margin)
        r["mde"] = dict(se_basis="crossed-bootstrap SD (normal reference)" if bootstrap else f"{se_key} with {df_key}",
                        unadjusted=u, holm_first_step=h)
        key = "one_sided_vs_margin" if margin is not None else "two_sided_vs_zero"
        if h[key] is not None:
            vals.append((u[key], h[key]))
    if not vals:
        return dict(n_rows=len(rows), m_tests=m_tests, note="no row with a usable standard error")
    a = np.array(vals)
    return dict(n_rows=len(rows), n_with_se=len(vals), m_tests=m_tests, power=0.80, alpha=ALPHA,
                quantity="true difference detectable with 80% power: " + (
                    f"margin ({margin}) + one-sided shift (minimum-effect test)" if margin is not None
                    else "two-sided test of zero"),
                unadjusted=dict(min=float(a[:, 0].min()), median=float(np.median(a[:, 0])), max=float(a[:, 0].max())),
                holm_first_step=dict(min=float(a[:, 1].min()), median=float(np.median(a[:, 1])),
                                     max=float(a[:, 1].max())),
                method="min_detectable_effect(): plug-in SE, exact noncentral t (normal for bootstrap SDs)")


def boot_summary(point, reps, margin=ROPE, alpha=ALPHA):
    """Percentile interval and bootstrap p-values (percentile inversion, +1 corrected) from replicate contrasts."""
    reps = np.asarray(reps, dtype=np.float64)
    r = reps[np.isfinite(reps)]
    R = int(r.size)
    if R == 0:
        return dict(estimate=float(point), error="no finite bootstrap replicate", n_boot=0)
    lo, hi = np.quantile(r, [alpha / 2, 1 - alpha / 2])
    frac = lambda mask: (1.0 + float(np.sum(mask))) / (R + 1.0)
    return dict(estimate=float(point), ci=[float(lo), float(hi)],
                p_one_sided_margin=frac(r <= margin),                       # H0: diff <= +margin
                p_below_margin=frac(r >= margin),                           # H0: diff >= +margin
                p_worse_margin=frac(r >= -margin),                          # H0: diff >= -margin
                p_tost=max(frac(r >= margin), frac(r <= -margin)),          # H0: |diff| >= margin
                p_two_sided_zero=min(1.0, 2.0 * (1.0 + float(min(np.sum(r <= 0), np.sum(r >= 0)))) / (R + 1.0)),
                n_boot=R, n_nonfinite=int(reps.size - R), boot_mean=float(r.mean()),
                boot_sd=float(r.std(ddof=1)) if R > 1 else 0.0, margin=margin)


# ======================================================================================== 4. crossed bootstrap
@dataclass
class Arm:
    """One evaluated series of a fixed-test bootstrap.
    seeds: seed labels (column order); full: (S,) metric on the whole test set per seed;
    fn: W (r, B) block multiplicities -> (r, S) per-seed metric of the block-reweighted test set
        (None: the arm does not depend on the test blocks, e.g. the January side of P6, an external AUROC)."""
    seeds: list
    full: np.ndarray
    fn: Callable | None = None


def block_arm(seeds, blocks, metric):
    """Arm from per-(seed, block) count arrays `blocks` (S, B, *shape) and a metric of SUMMED counts (..., *shape)."""
    blocks = np.asarray(blocks, dtype=np.float64)
    S, B = blocks.shape[:2]
    shape = blocks.shape[2:]
    X = blocks.reshape(S, B, -1)
    full = np.asarray(metric(blocks.sum(1)), dtype=np.float64).reshape(S)

    def fn(W):
        return np.stack([np.asarray(metric((W @ X[s]).reshape((len(W),) + shape)), dtype=np.float64)
                         for s in range(S)], axis=1)
    return Arm(list(seeds), full, fn)


def fixed_arm(seeds, values):
    return Arm(list(seeds), np.asarray(values, dtype=np.float64), None)


def crossed_bootstrap(arms, contrasts, n_blocks, n_boot=N_BOOT, margin=ROPE, alpha=ALPHA, rng_seed=RNG_ROOT):
    """Owen (2007) pigeonhole bootstrap for a FIXED test set evaluated by several seeds (s3).

    Every replicate draws ONE multiset of the n_blocks test blocks (multinomial counts W, shared by EVERY arm) and ONE
    multiset of the seeds (counts V, shared by every arm of a contrast; one stream per distinct seed set). An arm's
    replicate value is the mean over the drawn seeds of the metric recomputed from the W-weighted SUM of that seed's
    per-block counts. A contrast {arm: coefficient} (e.g. {hybrid: 1, comparator: -1}) uses the seeds common to its
    arms. Returns per contrast: point estimate (all blocks once, all seeds), percentile CI, bootstrap p-values
    (H0: diff <= margin; H0: diff >= margin; TOST; two-sided zero), per-seed values with a t-interval, and the
    variances of three bootstraps built from the same draws: crossed, seeds only (blocks fixed), blocks only (seeds
    fixed) = the seed and block variance components (Owen 2007: crossed ~ seed + block + interaction)."""
    rng_b = np.random.default_rng([rng_seed, 1])
    pv = np.full(int(n_blocks), 1.0 / n_blocks)
    M = {a: np.empty((n_boot, len(arm.seeds))) for a, arm in arms.items()}
    for start in range(0, n_boot, _CHUNK):
        r = min(_CHUNK, n_boot - start)
        W = rng_b.multinomial(int(n_blocks), pv, size=r).astype(np.float64)
        for a, arm in arms.items():
            M[a][start:start + r] = arm.fn(W) if arm.fn is not None else arm.full[None, :]
    v_cache, out = {}, {}
    for name, coefs in contrasts.items():
        absent = [a for a in coefs if a not in arms]
        if absent:
            out[name] = dict(error=f"missing arms: {absent}")
            continue
        common = sorted(set.intersection(*(set(arms[a].seeds) for a in coefs)))
        if not common:
            out[name] = dict(error="no seed common to all arms")
            continue
        S = len(common)
        if tuple(common) not in v_cache:
            rs = np.random.default_rng([rng_seed, 2, *[int(s) for s in common]])
            v_cache[tuple(common)] = rs.multinomial(S, np.full(S, 1.0 / S), size=n_boot).astype(np.float64)
        V = v_cache[tuple(common)]
        crossed, seed_only, block_only = np.zeros(n_boot), np.zeros(n_boot), np.zeros(n_boot)
        point, per_seed = 0.0, np.zeros(S)
        for a, c in coefs.items():
            idx = [arms[a].seeds.index(s) for s in common]
            ma, fa = M[a][:, idx], arms[a].full[idx]
            crossed += c * (V * ma).sum(1) / S
            block_only += c * ma.mean(1)
            seed_only += c * (V @ fa) / S
            point += c * float(fa.mean())
            per_seed += c * fa
        res = boot_summary(point, crossed, margin, alpha)
        vc, vs, vb = _nanvar(crossed), _nanvar(seed_only), _nanvar(block_only)
        res.update(seeds=common, n_seeds=S, n_blocks=int(n_blocks), per_seed=per_seed.tolist(),
                   t_interval_over_seeds=t_interval(per_seed, alpha), var_crossed=vc, var_seed=vs, var_block=vb,
                   var_interaction_residual=None if None in (vc, vs, vb) else vc - vs - vb,
                   reportable=S >= MIN_REPORT_SEEDS)
        out[name] = res
    return out


def aggregate_blocks(block_ids, arr, factor):
    """Merge consecutive 15-min blocks into 15*factor-min blocks (ids are relative to the period start, so
    id // factor is exactly the longer block). arr: (B, ...) counts. Returns (new ids, summed arr)."""
    new = np.asarray(block_ids) // int(factor)
    u, inv = np.unique(new, return_inverse=True)
    out = np.zeros((len(u),) + np.asarray(arr).shape[1:], dtype=np.asarray(arr).dtype)
    np.add.at(out, inv, arr)
    return u, out


# ======================================================================================== 5. Shapley over the factorial
def shapley_values(v, players=PLAYERS):
    """Exact Shapley values of the game g(S) = v(S) - v(empty) from all 2^n coalition values v[frozenset] (values may
    be arrays, e.g. per seed). Efficiency: sum_i phi_i = v(all) - v(empty)."""
    n = len(players)
    phi = {}
    for i in players:
        others = [p for p in players if p != i]
        tot = 0.0
        for r in range(n):
            w = factorial(r) * factorial(n - r - 1) / factorial(n)
            for S in itertools.combinations(others, r):
                S = frozenset(S)
                tot = tot + w * (v[S | {i}] - v[S])
        phi[i] = tot
    return phi


def shapley_interaction(v, players=PLAYERS):
    """Pairwise Shapley interaction index (Grabisch & Roubens 1999): weighted mean over coalitions S of the other
    players of v(S+ij) - v(S+i) - v(S+j) + v(S), weights |S|! (n-|S|-2)! / (n-1)!."""
    n = len(players)
    out = {}
    for i, j in itertools.combinations(players, 2):
        others = [p for p in players if p not in (i, j)]
        tot = 0.0
        for r in range(n - 1):
            w = factorial(r) * factorial(n - r - 2) / factorial(n - 1)
            for S in itertools.combinations(others, r):
                S = frozenset(S)
                tot = tot + w * (v[S | {i, j}] - v[S | {i}] - v[S | {j}] + v[S])
        out[f"{i}x{j}"] = tot
    return out


def pairwise_at_base(v, players=PLAYERS):
    """Classical 2x2 interaction contrast with every other pitfall off: v(ij) - v(i) - v(j) + v(empty)."""
    e = frozenset()
    return {f"{i}x{j}": v[frozenset({i, j})] - v[frozenset({i})] - v[frozenset({j})] + v[e]
            for i, j in itertools.combinations(players, 2)}


def additivity_contrast(v, players=PLAYERS):
    """s2: [v(all) - v(empty)] - sum_i [v({i}) - v(empty)] (the one-at-a-time main effects)."""
    e = frozenset()
    return (v[frozenset(players)] - v[e]) - sum(v[frozenset({p})] - v[e] for p in players)


def _seed_boot_ci(per_seed, n_boot, rng_seed, alpha=ALPHA):
    """Percentile intervals of seed-bootstrap means for every column of per_seed (J, K) using ONE set of draws."""
    per_seed = np.asarray(per_seed, dtype=np.float64)
    J = per_seed.shape[0]
    idx = np.random.default_rng([rng_seed, 4]).integers(0, J, size=(n_boot, J))
    means = per_seed[idx].mean(1)                                          # (n_boot, K)
    return np.quantile(means, [alpha / 2, 1 - alpha / 2], axis=0).T        # (K, 2)


def shapley_analysis(games, players=PLAYERS, n_boot=N_BOOT, rng_seed=RNG_ROOT):
    """games: {seed: {frozenset: value}} with all 2^n cells. Per-seed Shapley values, interaction indices, 2x2
    contrasts at the clean base and the additivity contrast; mean over seeds with (a) a seed-bootstrap percentile
    interval (s2 'bootstrap intervals'; ignores the overlap correlation of random re-splits) and (b) the paired
    Nadeau-Bengio interval; additivity verdict from (b) against the ROPE."""
    seeds = sorted(games)
    if not seeds:
        return dict(error="no seed with all 16 cells")
    quantities = {}
    for s in seeds:
        v = games[s]
        row = {f"phi_{k}": x for k, x in shapley_values(v, players).items()}
        row.update({f"interaction_{k}": x for k, x in shapley_interaction(v, players).items()})
        row.update({f"pairwise_at_clean_{k}": x for k, x in pairwise_at_base(v, players).items()})
        row["additivity"] = additivity_contrast(v, players)
        row["total_all_minus_clean"] = v[frozenset(players)] - v[frozenset()]
        row["efficiency_gap"] = sum(row[f"phi_{p}"] for p in players) - row["total_all_minus_clean"]
        quantities[s] = row
    names = list(quantities[seeds[0]])
    per = np.array([[quantities[s][k] for k in names] for s in seeds], dtype=np.float64)
    boot = _seed_boot_ci(per, n_boot, rng_seed) if len(seeds) > 1 else None
    out = dict(seeds=seeds, n_seeds=len(seeds), reportable=len(seeds) >= MIN_REPORT_SEEDS,
               max_abs_efficiency_gap=float(np.abs(per[:, names.index("efficiency_gap")]).max()), quantities={})
    for j, k in enumerate(names):
        if k == "efficiency_gap":
            continue
        nb = nb_paired(per[:, j])
        out["quantities"][k] = dict(estimate=float(per[:, j].mean()), per_seed=per[:, j].tolist(),
                                    ci_seed_bootstrap=None if boot is None else boot[j].tolist(),
                                    ci_nadeau_bengio=nb.get("ci"), p_two_sided_zero_nb=nb.get("p_two_sided_zero"))
    ci = out["quantities"]["additivity"]["ci_nadeau_bengio"]
    out["additivity_verdict"] = {"greater": "super-additive", "less": "sub-additive", "equivalent": "additive",
                                 "inconclusive": "inconclusive", None: None}[verdict_two_sided(*(ci or (None, None)))]
    return out


# ======================================================================================== 6. Mundlak association
def mundlak_design(share, cov, fam_codes, covariate=True):
    """share, cov: (M, S) balanced panels (models x seeds); fam_codes (M,) integer family codes. Columns: intercept,
    between (model-mean share), within (share - model mean), covariate, family dummies (first family = reference).
    covariate=False (sensitivity): the covariate column is left out."""
    share, cov = np.asarray(share, dtype=np.float64), np.asarray(cov, dtype=np.float64)
    M, S = share.shape
    sbar = share.mean(1, keepdims=True)
    cols = [np.ones(M * S), np.repeat(sbar[:, 0], S), (share - sbar).ravel()] + ([cov.ravel()] if covariate else [])
    names = ["intercept", "between", "within"] + (["covariate"] if covariate else [])
    for f in np.unique(fam_codes)[1:]:
        cols.append(np.repeat((np.asarray(fam_codes) == f).astype(np.float64), S))
        names.append(f"family_{int(f)}")
    return np.column_stack(cols), names


def cluster_robust_se(X, resid, clusters):
    """CR1 sandwich standard errors with clusters (e.g. parent architecture)."""
    n, k = X.shape
    bread = np.linalg.pinv(X.T @ X)
    meat = np.zeros((k, k))
    groups = np.unique(clusters)
    for g in groups:
        s = X[clusters == g].T @ resid[clusters == g]
        meat += np.outer(s, s)
    G = len(groups)
    if G < 2 or n <= k:
        return np.full(k, np.nan)
    c = G / (G - 1) * (n - 1) / (n - k)
    return np.sqrt(np.clip(np.diag(c * bread @ meat @ bread), 0, None))


def within_family_permutations(fam_codes, n_perm, rng):
    """All within-family permutations of the models when there are at most n_perm of them (exact test), else n_perm
    random ones. Row p maps model m to the model whose predictor series m receives."""
    fam_codes = np.asarray(fam_codes)
    groups = [np.flatnonzero(fam_codes == f) for f in np.unique(fam_codes)]
    total = math.prod(math.factorial(len(g)) for g in groups)
    M = len(fam_codes)
    if total <= n_perm:
        perms = []
        for combo in itertools.product(*[itertools.permutations(g) for g in groups]):
            p = np.arange(M)
            for g, pg in zip(groups, combo):
                p[g] = pg
            perms.append(p)
        return np.array(perms), True, total
    perms = np.empty((n_perm, M), dtype=np.int64)
    for i in range(n_perm):
        p = np.arange(M)
        for g in groups:
            p[g] = rng.permutation(g)
        perms[i] = p
    return perms, False, total


def _invert_test(p_at, est, scale, alpha=ALPHA, max_steps=400):
    """Confidence set {b0: p_at(b0) >= alpha} of a test, as [lower, upper] around the estimate: walk outwards in steps
    of scale/20 (growing 10% per step) until a b0 is rejected, then bisect each boundary to 1e-6 * scale. A side that is
    never rejected is unbounded (+-inf). Returns None when the estimate itself is rejected (degenerate)."""
    if p_at(est) < alpha:
        return None
    out = []
    for sgn in (-1.0, 1.0):
        inside, step, x = est, scale / 20.0, None
        for _ in range(max_steps):
            cand = inside + sgn * step
            if p_at(cand) < alpha:
                x = cand
                break
            inside, step = cand, step * 1.1
        if x is None:
            out.append(sgn * math.inf)
            continue
        a, b = inside, x                            # a accepted, b rejected
        while abs(b - a) > 1e-6 * scale:
            mid = 0.5 * (a + b)
            a, b = (mid, b) if p_at(mid) >= alpha else (a, mid)
        out.append(float(a))
    return out


def mundlak_test(share, y, cov, fam_codes, clusters=None, n_perm=N_PERM, rng_seed=RNG_ROOT, covariate=True):
    """s5 association: OLS of y on [between share, within deviation, covariate, family FE] (Mundlak 1978) with the
    two-sided within-family permutation test of the BETWEEN slope (shares permuted across models within family; each
    model's whole seed series moves together). CR1 standard errors clustered by `clusters` are descriptive.
    covariate=False: the same fit and inference without the in-period covariate (sensitivity; k_b one smaller)."""
    share, y, cov = (np.asarray(a, dtype=np.float64) for a in (share, y, cov))
    X, names = mundlak_design(share, cov, fam_codes, covariate)
    yv = y.ravel()
    if X.shape[0] <= X.shape[1] or np.linalg.matrix_rank(X) < X.shape[1]:
        return dict(error="design not of full rank: between slope not identified", columns=names,
                    n_obs=int(X.shape[0]), n_models=int(share.shape[0]))
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    resid = yv - X @ beta
    perms, exact, total = within_family_permutations(fam_codes, n_perm, np.random.default_rng([rng_seed, 3]))
    # The between slope of any response z under permuted design X_p is the linear map Cp[p] @ z (row 1 of pinv(X_p) =
    # the least-squares solution), so the null slopes for y and for the test-inversion shifts below share one matrix.
    Cp = np.array([np.linalg.pinv(mundlak_design(share[p], cov, fam_codes, covariate)[0])[1] for p in perms])
    null = Cp @ yv
    tol = 1e-12 * max(1.0, abs(beta[1]))
    ge = int(np.sum(np.abs(null) >= abs(beta[1]) - tol))
    p = ge / len(perms) if exact else (1.0 + ge) / (len(perms) + 1.0)
    se = cluster_robust_se(X, resid, np.repeat(clusters, share.shape[1])) if clusters is not None else None
    sst = float(((yv - yv.mean()) ** 2).sum())
    M = int(share.shape[0])
    k_b = (3 if covariate else 2) + (len(np.unique(fam_codes)) - 1)
    G = len(np.unique(clusters)) if clusters is not None else 0
    df_b = min(G - 1, M - k_b) if clusters is not None else M - k_b
    se_b = None if se is None else float(se[1])
    # (1) PRIMARY between-slope 95% interval (reviewer M3 sign rule; docs/DEVIATIONS.md D4): inversion of the
    #     pre-registered within-family permutation test. H0: beta_between = b0 is tested by the same permutations on
    #     y - b0 * sbar (the observed slope becomes beta - b0; permuted slopes Cp @ y - b0 * Cp @ sbar); the interval
    #     is the set of b0 not rejected at alpha. Its p at b0 = 0 IS p_permutation_between, so 'interval excludes 0'
    #     <=> 'permutation p < alpha' (consistent with the pre-registered inference).
    sbar_col = X[:, 1]
    g = Cp @ sbar_col

    def p_at(b0):
        stat = abs(beta[1] - b0)
        k = int(np.sum(np.abs(null - b0 * g) >= stat - 1e-12 * max(1.0, stat)))
        return k / len(perms) if exact else (1.0 + k) / (len(perms) + 1.0)
    perm_ci = _invert_test(p_at, float(beta[1]), se_b if se_b and np.isfinite(se_b) and se_b > 0
                           else max(abs(float(beta[1])), 1e-3))
    if perm_ci is not None and p_at(0.0) >= ALPHA and not perm_ci[0] <= 0.0 <= perm_ci[1]:
        perm_ci = [min(perm_ci[0], 0.0), max(perm_ci[1], 0.0)]     # non-monotone p: keep 'excludes 0' <=> p < alpha
    # (2) SECONDARY: CR1 SE (clusters = parent architecture) with a t reference on df_between = min(G - 1, M - k_b),
    #     k_b = model-level parameters (intercept, between slope, family dummies, covariate): the slope is identified
    #     from M model means only (about 7 df for 12 models in 3 families). With so few clusters CR1 can be badly
    #     biased, so it is descriptive only.
    if se_b is not None and np.isfinite(se_b) and se_b > 0 and df_b is not None and df_b >= 1:
        q = float(sps.t.ppf(1 - ALPHA / 2, df_b))
        cr1_ci = [float(beta[1] - q * se_b), float(beta[1] + q * se_b)]
    else:
        cr1_ci = None
    # Minimum detectable slope (reviewer M3/M6): SE-equivalent of the permutation interval (half-width / t quantile,
    # df_between) when both bounds are finite, else the CR1 SE; then min_detectable_effect().
    se_eq, basis = None, None
    if perm_ci is not None and all(np.isfinite(perm_ci)) and df_b is not None and df_b >= 1:
        se_eq, basis = (perm_ci[1] - perm_ci[0]) / 2.0 / float(sps.t.ppf(1 - ALPHA / 2, df_b)), \
            "half-width of the permutation interval / t(0.975, df_between)"
    elif se_b is not None and np.isfinite(se_b) and se_b > 0:
        se_eq, basis = se_b, "CR1 SE"
    mde_b = None if se_eq is None or df_b is None or df_b < 1 else dict(
        min_detectable_effect(se_eq, df_b), se_basis=basis)
    return dict(between=float(beta[1]), within=float(beta[2]), covariate=float(beta[3]) if covariate else None,
                between_ci=perm_ci, between_ci_df=df_b,
                between_ci_method="inversion of the within-family permutation test (pre-registered inference); "
                                  "excludes 0 <=> permutation p < 0.05",
                between_ci_cr1=cr1_ci, between_se=se_b,
                between_ci_cr1_method="CR1 SE (clusters = parent architecture), t(df = min(G - 1, M - k_b)); "
                                      "descriptive (few clusters)",
                between_mde=mde_b,
                coefficients=dict(zip(names, map(float, beta))),
                se_cluster_robust=None if se is None else dict(zip(names, map(float, se))),
                p_permutation_between=float(p), permutation_exact=bool(exact), n_permutations=int(len(perms)),
                n_within_family_permutations_total=int(total),
                r2=1.0 - float((resid ** 2).sum()) / sst if sst > 0 else None,
                n_obs=int(X.shape[0]), n_models=int(share.shape[0]), n_seeds=int(share.shape[1]))


def _mixedlm(share, y, cov, fam_codes, parents):
    """Optional: (1 | parent architecture) random-intercept Mundlak model via statsmodels, if it is installed."""
    try:
        import pandas as pd
        import statsmodels.formula.api as smf
    except ImportError:
        return dict(available=False, note="statsmodels not installed: OLS + family FE + within-family permutation "
                                          "test (the pre-registered inference) only; no random intercept fitted")
    try:
        share, y, cov = (np.asarray(a, dtype=np.float64) for a in (share, y, cov))
        M, S = share.shape
        sbar = share.mean(1, keepdims=True)
        df = pd.DataFrame(dict(y=y.ravel(), between=np.repeat(sbar[:, 0], S), within=(share - sbar).ravel(),
                               cov=cov.ravel(), family=np.repeat(np.asarray(fam_codes), S).astype(str),
                               parent=np.repeat(np.asarray(parents), S)))
        f = "y ~ between + within + cov" + (" + C(family)" if df["family"].nunique() > 1 else "")
        fit = smf.mixedlm(f, df, groups=df["parent"]).fit(reml=True)
        return dict(available=True, between=float(fit.params["between"]), se=float(fit.bse["between"]),
                    p_wald=float(fit.pvalues["between"]), converged=bool(getattr(fit, "converged", True)))
    except Exception as e:                       # never fatal: the permutation test is the pre-registered inference
        return dict(available=True, error=repr(e))


# ======================================================================================== 7. result access
def _stale_reason(m, protocol):
    """Same validity rule as src/train.py's skip check (versions + protocol definition)."""
    if m.get("train_version") != TRAIN_VERSION:
        return f"train_version {m.get('train_version')} != {TRAIN_VERSION}"
    data = m.get("data") or {}
    if data.get("version") != DATA_VERSION:
        return f"data version {data.get('version')} != {DATA_VERSION}"
    if protocol not in PROTOCOLS:
        return f"unknown protocol {protocol}"
    if data.get("protocol") != PROTOCOLS[protocol].to_dict():
        return "protocol definition differs from src/protocol.py (src/train.py would re-run it)"
    return None


def _seed_ranges(seeds):
    s = sorted(set(int(x) for x in seeds))
    out, i = [], 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[j] + 1:
            j += 1
        out.append(str(s[i]) if i == j else f"{s[i]}-{s[j]}")
        i = j + 1
    return ",".join(out)


class Runs:
    """Read-only access to the result directories. Records every requested, missing, stale and output-less cell.

    schedule: plan_cells() (the Amendment-3 run matrix) or None (no plan check: every cell counts as required).
    match_seeds: True = a cell is scheduled only at the plan's seeds (reported runs); False = AUDIT runs with
    overridden seeds (e.g. seed 100 smoke runs): a (protocol, model, tag) scheduled at any seed counts, with its
    lowest tier. The run namespace tag (self.tag, e.g. 'smoke') maps to the plan's main-run tag None; explicit tags
    ('asp', 'paper') map to themselves."""

    def __init__(self, root=RESULTS, tag=None, allow_stale=False, schedule=None, match_seeds=True, best_hybrid=None):
        self.root, self.tag, self.allow_stale = pathlib.Path(root), tag, allow_stale
        self._cache, self.requested, self.optional = {}, set(), set()
        self.missing, self.stale, self.no_outputs, self.memo = set(), {}, set(), {}
        self.schedule, self.match_seeds, self.best_hybrid = schedule, match_seeds, best_hybrid
        self.not_scheduled, self.entry = set(), {}
        self.load_errors = {}            # audit M7: '<protocol>/<model>/seed<k>[@tag]/<file>' -> repr(error)
        self._pm = defaultdict(list)
        for (p, m, s, t), e in (schedule or {}).items():
            self._pm[(p, m, t)].append(e)

    def path(self, protocol, model, seed, tag=None):
        tag = tag if tag is not None else self.tag
        return self.root / protocol / model / (f"seed{seed}" + (f"@{tag}" if tag else ""))

    def plan_entry(self, protocol, model, seed, tag=None):
        """The plan entry {stage, tier, optional} of a cell, or None if the plan does not schedule it."""
        if self.schedule is None:
            return dict(stage=None, tier=None, optional=False)
        t = tag if tag is not None else self.tag
        t = None if t == self.tag else t
        if self.match_seeds:
            return self.schedule.get((protocol, model, int(seed), t))
        es = self._pm.get((protocol, model, t))
        return min(es, key=lambda e: e["tier"]) if es else None

    def scheduled(self, protocol, model, seed, tag=None):
        return self.plan_entry(protocol, model, seed, tag) is not None

    def sched_seeds(self, protocol, model, seeds, tag=None):
        """The seeds of `seeds` at which the plan schedules (protocol, model[, tag])."""
        return [s for s in seeds if self.scheduled(protocol, model, s, tag)]

    def get(self, protocol, model, seed, tag=None, optional=None):
        """A cell the plan does not schedule is never read (returns None; listed under not_scheduled). Optional =
        the plan says optional (tier 3, Stage B2) or the caller declares optional=True."""
        cell = (protocol, model, int(seed), tag if tag is not None else self.tag)
        e = self.plan_entry(protocol, model, seed, tag)
        if e is None:
            self.not_scheduled.add(cell)
            return None
        if cell not in self.requested:
            self.requested.add(cell)
            self.entry[cell] = e
        if e["optional"] or optional:
            self.optional.add(cell)
        if cell in self._cache:
            return self._cache[cell]
        run, f = None, self.path(protocol, model, seed, tag) / "metrics.json"
        if not f.exists():
            self.missing.add(cell)
        else:
            try:
                m = json.loads(f.read_text(encoding="utf-8"))
                why = _stale_reason(m, protocol)
            except Exception as e:
                m, why = None, f"unreadable metrics.json: {e!r}"
                self.record_failure(protocol, model, seed, tag, "metrics.json", e)
            if why and (m is None or not self.allow_stale):
                self.stale[cell] = why
            else:
                run = m
                if why:
                    run["_accepted_stale"] = why
        self._cache[cell] = run
        return run

    def cell_key(self, protocol, model, seed, tag=None):
        t = tag if tag is not None else self.tag
        return f"{protocol}/{model}/seed{int(seed)}" + (f"@{t}" if t else "")

    def record_failure(self, protocol, model, seed, tag, what, err):
        """Audit M7: a run file that exists but cannot be loaded is PRINTED, counted and listed; every family that
        requested it is marked NOT REPORTABLE (run_family) and every contrast using its (protocol, model) is flagged."""
        k = f"{self.cell_key(protocol, model, seed, tag)}/{what}"
        if k not in self.load_errors:
            print(f"  !! LOAD FAILURE {k}: {err!r}", flush=True)
        self.load_errors[k] = repr(err)

    def outputs_path(self, protocol, model, seed, tag=None):
        f = self.path(protocol, model, seed, tag) / "outputs.npz"
        if not f.exists():
            self.no_outputs.add((protocol, model, int(seed), tag if tag is not None else self.tag))
            return None
        return f

    def report(self):
        def compress(cells):
            g = defaultdict(list)
            for p, m, s, t in cells:
                g[f"{p}/{m}" + (f"@{t}" if t else "")].append(s)
            return {k: _seed_ranges(v) for k, v in sorted(g.items())}
        req = self.missing - self.optional
        opt = self.missing & self.optional
        order = lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3] or "")
        used = {f"{p}/{m}/seed{s}" + (f"@{t}" if t else ""): dict(config_hash=r.get("config_hash"),
                                                                   config_source=r.get("train_info", {}).get(
                                                                       "config_source"),
                                                                   accepted_stale=r.get("_accepted_stale"))
                for (p, m, s, t), r in sorted(self._cache.items(), key=order) if r is not None}

        def by_tier(cells):
            c = Counter(f"stage {self.entry[x]['stage']} tier {self.entry[x]['tier']}" for x in cells
                        if x in self.entry and self.entry[x].get("stage"))
            return dict(sorted(c.items()))
        plan = None if self.schedule is None else dict(
            source=PLAN_SOURCE, match_seeds=self.match_seeds, best_hybrid=self.best_hybrid,
            note="tier 3 and Stage B2 cells are optional; cells the plan does not schedule are never read")
        return dict(n_requested=len(self.requested), n_found=len(used), n_missing=len(req),
                    n_missing_optional=len(opt), n_stale=len(self.stale),
                    n_without_outputs=len(self.no_outputs), n_not_scheduled=len(self.not_scheduled),
                    missing=compress(req), missing_optional=compress(opt), missing_by_tier=by_tier(req),
                    missing_optional_by_tier=by_tier(opt), without_outputs=compress(self.no_outputs),
                    not_scheduled=compress(self.not_scheduled), plan=plan,
                    stale={f"{p}/{m}/seed{s}" + (f"@{t}" if t else ""): why
                           for (p, m, s, t), why in sorted(self.stale.items(), key=order)},
                    runs_used=used)


def _cm_view(run, view="real", part="test"):
    """Adjusted-rule confusion matrix from metrics.json. view: 'all' = every row of the part as written; 'real' = real
    (non-SMOTE) rows only (differs from 'all' only when SMOTE rows entered the test split, i.e. P3 cells);
    'raw_unseen' = rows whose raw feature vector never occurs in training."""
    T = (run.get("metrics") or {}).get(part) or {}
    meta = run.get("data") or {}
    if view == "all":
        node = T.get("adj")
    elif view == "real":
        node = (T.get("sub_real") or {}).get("adj") if meta.get(f"n_synthetic_{part}", 0) else T.get("adj")
    elif view == "raw_unseen":
        node = (T.get("sub_raw_unseen") or {}).get("adj") if meta.get(f"n_rawseen_{part}", 0) else T.get("adj")
    else:
        raise KeyError(view)
    return None if node is None else np.asarray(node["confusion"], dtype=np.int64)


def _expected_rate(R, protocol, model, seed, rule="fpr_0.0001", real_only=True, tag=None, part="test"):
    """Expected detection rate and FPR of the frozen randomised rule from outputs.npz (float32 comparison)."""
    run = R.get(protocol, model, seed, tag)
    if run is None:
        return None
    f = R.outputs_path(protocol, model, seed, tag)
    r = (run.get("train_info") or {}).get("rules", {}).get(rule)
    if f is None or r is None:
        return None
    key = ("rate", str(f), rule, real_only, part)
    if key not in R.memo:
        try:
            with np.load(f) as z:
                y, s, rows = z[f"{part}_y"], z[f"{part}_score"].astype(np.float32), z[f"{part}_row"]
        except Exception as e:                   # audit M7: printed, counted, family marked NOT REPORTABLE
            R.record_failure(protocol, model, seed, tag, f"outputs.npz ({part} scores)", e)
            return None
        keep = rows >= 0 if real_only else np.ones(len(rows), dtype=bool)
        th = np.float32(r["t"])
        dec = (s > th).astype(np.float64) + float(r["gamma"]) * (s == th)
        att, ben = keep & (y != 0), keep & (y == 0)
        R.memo[key] = dict(dr=float(dec[att].mean()) if att.any() else None,
                           fpr=float(dec[ben].mean()) if ben.any() else None, n_attack=int(att.sum()),
                           n_benign=int(ben.sum()))
    return R.memo[key]


def _adjusted_pred(run, logp):
    """Adjusted-rule prediction from saved float16 log-probabilities (same formula as BlockCache._build)."""
    meta = run["data"]
    prior = np.asarray(meta["class_counts_train"], dtype=np.float64) / float(meta["n_train"])
    tau = float(run["train_info"]["tau"]["tau"])
    return np.argmax(np.asarray(logp, dtype=np.float64) - tau * np.log(np.maximum(prior, 1e-12)), axis=1)


def _novel_audit(R, key, rec):
    R.memo.setdefault("novel_audit", {})[key] = rec


def novel_audit_summary(R):
    a = R.memo.get("novel_audit", {})
    fr = [(k, v["fraction_differing"]) for k, v in a.items() if v.get("fraction_differing") is not None]
    worst = max(fr, key=lambda kv: kv[1]) if fr else (None, None)
    sub = [v["l0_novel_not_novel_for_arm"] for v in a.values() if v.get("l0_novel_not_novel_for_arm") is not None]
    return dict(n_runs_recomputed=len(a), n_runs_checked_against_metrics_json=len(fr),
                max_fraction_rows_differing=worst[1], worst_run=worst[0],
                runs_over_0_1_percent=[k for k, f in fr if f > 1e-3],
                max_l0_novel_rows_not_novel_for_arm=max(sub) if sub else None,
                note="novel-input confusion matrices recomputed from outputs.npz (float16 log-probabilities, frozen "
                     "tau) with the mask of src/novel_masks.py, compared with metrics.json <part>.sub_novel_input.adj "
                     "(float64) on the run's own novel-input rows; for arms on another protocol (all-46 component) "
                     "the number of L0-novel rows whose own input is NOT novel is recorded (0 = the L0 subset lies "
                     "inside the arm's own novel-input subset)")


def _novel_input_cm(R, protocol, model, seed, run, part="test"):
    """Adjusted-rule confusion matrix of one run on its NOVEL-INPUT subset (test rows whose model input does not occur
    among the run's own training inputs; DECISIONS.md 2026-12-10), real rows only.
      * no synthetic rows in the part: metrics.json <part>.sub_novel_input.adj (float64, written by train.py); if no
        row of the part is an input copy, the whole part (<part>.adj); if every row is a copy, None;
      * synthetic SMOTE rows in the part (P3): real AND novel-input rows, recomputed from outputs.npz (float16
        log-probabilities, frozen tau) with the mask of src/novel_masks.py, checked against metrics.json."""
    key = ("novel_cm", protocol, model, int(seed), part)
    if key in R.memo:
        return R.memo[key]
    T = (run.get("metrics") or {}).get(part) or {}
    meta = run.get("data") or {}
    n, n_seen, n_syn = meta.get(f"n_{part}"), meta.get(f"n_inputseen_{part}"), meta.get(f"n_synthetic_{part}", 0)
    cm = None
    if n is None or n_seen is None:
        cm = None
    elif not n_syn:
        if n_seen == 0:
            node = T.get("adj")
        elif n_seen >= n:
            node = None
        else:
            node = (T.get("sub_novel_input") or {}).get("adj")
        cm = None if node is None else np.asarray(node["confusion"], dtype=np.int64)
    else:
        f = R.outputs_path(protocol, model, seed)
        if f is not None:
            from .novel_masks import novel_mask
            try:
                with np.load(f) as z:
                    rows, y, logp = z[f"{part}_row"].astype(np.int64), z[f"{part}_y"].astype(np.int64), \
                        z[f"{part}_logp"]
            except Exception as e:                   # audit M7: printed, counted, family marked NOT REPORTABLE
                R.record_failure(protocol, model, seed, None, f"outputs.npz ({part} log-probabilities)", e)
                R.memo[key] = None
                return None
            rows_m, nov = novel_mask(protocol, seed, part)
            if not np.array_equal(rows_m, rows):
                raise ValueError(f"{protocol}/{model}/seed{seed}: novel mask rows differ from outputs.npz rows")
            if int((~nov).sum()) != int(n_seen):
                raise ValueError(f"{protocol}/{model}/seed{seed}: novel mask disagrees with metrics.json "
                                 f"n_inputseen_{part}")
            C = len(meta["classes"])
            pred = _adjusted_pred(run, logp)
            keep = nov & (rows >= 0)
            cm = np.bincount(y[keep] * C + pred[keep], minlength=C * C).reshape(C, C).astype(np.int64)
            allnov = np.bincount(y[nov] * C + pred[nov], minlength=C * C).reshape(C, C)
            ref = ((T.get("sub_novel_input") or {}).get("adj") or {}).get("confusion")
            diff = None if ref is None else float(np.abs(allnov - np.asarray(ref)).sum() / 2.0) / max(int(nov.sum()), 1)
            _novel_audit(R, f"{protocol}/{model}/seed{seed}/{part}", dict(
                n_novel=int(nov.sum()), n_novel_real=int(keep.sum()), fraction_differing=diff))
    R.memo[key] = cm
    return cm


def _novel_block_item(ctx, base, protocol, model, seed, part="test"):
    """Per-15-min-block adjusted confusion matrices of one run restricted to the novel-input rows of the BASE
    protocol's split of the same seed (F-RQ2 sensitivity). Every clean_temporal arm of a seed shares that split's
    transform, so the subset is each arm's own novel-input subset; an arm on another protocol ([16]'s all-46
    component) is evaluated on the same base subset (common rows, as the paired bootstrap requires), and the number of
    those rows whose own all-46 input is NOT novel is recorded (novel_audit_summary)."""
    R, BC = ctx.runs, ctx.blocks
    key = ("novel_block", base, protocol, model, int(seed), part)
    if key in R.memo:
        return R.memo[key]
    run = R.get(protocol, model, seed)
    fo = None if run is None else R.outputs_path(protocol, model, seed)
    if fo is None:
        R.memo[key] = None
        return None
    from .novel_masks import novel_mask
    try:
        with np.load(fo) as z:
            rows, y, logp = z[f"{part}_row"].astype(np.int64), z[f"{part}_y"].astype(np.int64), z[f"{part}_logp"]
    except Exception as e:                           # audit M7
        R.record_failure(protocol, model, seed, None, f"outputs.npz ({part} log-probabilities)", e)
        R.memo[key] = None
        return None
    rows_b, nov = novel_mask(base, seed, part)
    if not np.array_equal(rows_b, rows):
        raise ValueError(f"{protocol}/{model}/seed{seed}: {part} rows differ from the {base} split")
    meta = run["data"]
    rec = dict(n_novel=int(nov.sum()))
    C = len(meta["classes"])
    pred = _adjusted_pred(run, logp)
    if protocol == base:
        if int((~nov).sum()) != int(meta[f"n_inputseen_{part}"]):
            raise ValueError(f"{protocol}/{model}/seed{seed}: novel mask disagrees with metrics.json")
        ref = ((run["metrics"][part].get("sub_novel_input") or {}).get("adj") or {}).get("confusion")
        allnov = np.bincount(y[nov] * C + pred[nov], minlength=C * C).reshape(C, C)
        rec["fraction_differing"] = None if ref is None else \
            float(np.abs(allnov - np.asarray(ref)).sum() / 2.0) / max(int(nov.sum()), 1)
    else:
        rows_o, nov_o = novel_mask(protocol, seed, part)
        if not np.array_equal(rows_o, rows) or int((~nov_o).sum()) != int(meta[f"n_inputseen_{part}"]):
            raise ValueError(f"{protocol}/{model}/seed{seed}: own novel mask inconsistent with outputs/metrics.json")
        rec["l0_novel_not_novel_for_arm"] = int((nov & ~nov_o).sum())
    _novel_audit(R, f"{protocol}/{model}/seed{seed}/{part} (base {base})", rec)
    t, period, origin = BC._store_arrays()
    if (rows < 0).any():
        raise ValueError(f"{fo}: block analysis needs real store rows only")
    codes = np.unique(period[rows])
    if len(codes) != 1:
        raise ValueError(f"{fo}: {part} rows span several capture periods {codes.tolist()}")
    blk = (t[rows[nov]] - origin[int(codes[0])]) // BASE_BLOCK_MS
    ub, inv = np.unique(blk, return_inverse=True)
    cm = np.bincount((inv * C + y[nov]) * C + pred[nov], minlength=len(ub) * C * C).reshape(len(ub), C, C)
    item = dict(blocks=ub.astype(np.int64), cm=cm.astype(np.int32), n_rows=int(nov.sum()),
                rows_sha=hashlib.sha1(rows.tobytes()).hexdigest()[:20])     # sha of the FULL test rows (pairing check)
    R.memo[key] = item
    return item


class BlockCache:
    """Per-(run, part) 15-min-block confusion matrices of the adjusted rule and expected binary counts of the three
    frozen rules, built from outputs.npz + the store's FLOW_START timestamps (block = (t - first flow of the period)
    // 15 min) and cached as compact arrays (int32 confusion counts) keyed by the source files' size and mtime."""

    def __init__(self, runs, cache_dir=STATS_DIR / "cache"):
        self.runs, self.dir, self._store, self._mem, self.audit = runs, pathlib.Path(cache_dir), None, {}, {}
        self.errors = {}

    def _store_arrays(self):
        if self._store is None:
            from . import store                      # lazy: pandas/pyarrow only when block data are needed
            S = store.load("unsw")
            t, per = np.asarray(S["t"]), np.asarray(S["part"])
            self._store = (t, per, {int(c): int(t[per == c].min()) for c in np.unique(per)})
        return self._store

    def get(self, protocol, model, seed, part="test", tag=None):
        run = self.runs.get(protocol, model, seed, tag)
        if run is None:
            return None
        fo = self.runs.outputs_path(protocol, model, seed, tag)
        if fo is None:
            return None
        d = fo.parent
        so, sm = fo.stat(), (d / "metrics.json").stat()
        fp = f"v{CACHE_FORMAT}|{part}|{so.st_size}|{so.st_mtime_ns}|{sm.st_size}|{sm.st_mtime_ns}"
        cf = self.dir / protocol / model / f"{d.name}_{part}.npz"
        if str(cf) in self._mem:
            return self._mem[str(cf)]
        item = None
        if cf.exists():
            try:
                with np.load(cf, allow_pickle=False) as z:
                    if str(z["fingerprint"]) == fp:
                        item = {k: z[k] for k in z.files}
            except Exception as e:                  # a corrupt cache file is rebuilt from the run (not a drop)
                print(f"  .. block cache {cf.name} unreadable ({e!r}); rebuilding from the run files", flush=True)
                item = None
        if item is None:
            try:
                item = self._build(run, fo, part)
            except Exception as e:                  # audit M7: printed, counted, family marked NOT REPORTABLE
                k = f"{protocol}/{model}/{d.name}/{part}"
                self.errors[k] = repr(e)
                print(f"  !! BLOCK CACHE FAILURE {k}: {e!r}", flush=True)
                return None
            if item is None:
                return None
            item["fingerprint"] = np.array(fp)
            cf.parent.mkdir(parents=True, exist_ok=True)
            tmp = cf.with_name(f"{cf.stem}.{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, **item)
            os.replace(tmp, cf)
        item = {k: (v.item() if isinstance(v, np.ndarray) and v.ndim == 0 else v) for k, v in item.items()}
        item["audit"] = json.loads(item["audit"])
        self.audit[f"{protocol}/{model}/{d.name}/{part}"] = item["audit"]
        self._mem[str(cf)] = item
        return item

    def _build(self, run, fo, part):
        t, period, origin = self._store_arrays()
        with np.load(fo) as z:
            if f"{part}_row" not in z.files:
                return None
            rows = z[f"{part}_row"].astype(np.int64)
            y = z[f"{part}_y"].astype(np.int64)
            score = z[f"{part}_score"].astype(np.float32)
            logp = z[f"{part}_logp"] if f"{part}_logp" in z.files else None
        if len(rows) == 0 or (rows < 0).any():
            raise ValueError(f"{fo}: block analysis needs real store rows only")
        codes = np.unique(period[rows])
        if len(codes) != 1:
            raise ValueError(f"{fo}: {part} rows span several capture periods {codes.tolist()}")
        blk = (t[rows] - origin[int(codes[0])]) // BASE_BLOCK_MS
        ub, inv = np.unique(blk, return_inverse=True)
        nb = len(ub)
        item = dict(blocks=ub.astype(np.int64), n_rows=np.array(len(rows)),
                    rows_sha=np.array(hashlib.sha1(rows.tobytes()).hexdigest()[:20]))
        audit = {}
        if logp is not None:
            meta = run["data"]
            C = len(meta["classes"])
            prior = np.asarray(meta["class_counts_train"], dtype=np.float64) / float(meta["n_train"])
            tau = float(run["train_info"]["tau"]["tau"])
            pred = np.argmax(logp.astype(np.float64) - tau * np.log(np.maximum(prior, 1e-12)), axis=1)
            cm = np.bincount((inv * C + y) * C + pred, minlength=nb * C * C).reshape(nb, C, C)
            item["cm"] = cm.astype(np.int32)
            ref = ((run["metrics"].get(part) or {}).get("adj") or {}).get("confusion")
            if ref is not None:
                diff = float(np.abs(cm.sum(0) - np.asarray(ref)).sum() / 2.0)
                audit.update(rows_differing_from_metrics_json=diff, fraction_differing=diff / len(rows))
        rules = (run.get("train_info") or {}).get("rules", {})
        yb = (y != 0).astype(np.float64)
        b = np.full((nb, len(RULES), 4), np.nan)
        for k, name in enumerate(RULES):
            r = rules.get(name)
            if r is None:
                continue
            th = np.float32(r["t"])
            dec = (score > th).astype(np.float64) + float(r["gamma"]) * (score == th)
            b[:, k, 0] = np.bincount(inv, weights=dec * yb, minlength=nb)
            b[:, k, 1] = np.bincount(inv, weights=yb, minlength=nb)
            b[:, k, 2] = np.bincount(inv, weights=dec * (1 - yb), minlength=nb)
            b[:, k, 3] = np.bincount(inv, weights=1 - yb, minlength=nb)
            realised = ((run["metrics"].get(part) or {}).get("bin") or {}).get(name)
            if realised and b[:, k, 1].sum() > 0:
                audit[f"expected_minus_realised_dr_{name}"] = float(b[:, k, 0].sum() / b[:, k, 1].sum()
                                                                    - realised["dr"])
        item["bin"] = b
        item["audit"] = np.array(json.dumps(audit))
        return item


def _block_stack(items_by_arm, key, factor=1, select=None):
    """Put every arm's per-seed block arrays on ONE common block grid. items_by_arm: {arm: {seed: cache item}}.
    Returns (block ids, {arm: (seeds, array (S, B, ...))})."""
    ids = np.unique(np.concatenate([np.asarray(it["blocks"]) // factor
                                    for d in items_by_arm.values() for it in d.values()]))
    out = {}
    for a, d in items_by_arm.items():
        seeds = sorted(d)
        first = np.asarray(d[seeds[0]][key])
        if select is not None:
            first = first[select]
        arr = np.zeros((len(seeds), len(ids)) + first.shape[1:], dtype=np.float64)
        for i, s in enumerate(seeds):
            v = np.asarray(d[s][key], dtype=np.float64)
            if select is not None:
                v = v[select]
            np.add.at(arr[i], np.searchsorted(ids, np.asarray(d[s]["blocks"]) // factor), v)
        out[a] = (seeds, arr)
    return ids, out


def _same_rows(items_by_arm):
    """Keep the arms whose test rows equal the most common row set (identical blocks are required for pairing)."""
    shas = Counter(it["rows_sha"] for d in items_by_arm.values() for it in d.values())
    if not shas:
        return items_by_arm, None, []
    ref = shas.most_common(1)[0][0]
    bad = [a for a, d in items_by_arm.items() if any(it["rows_sha"] != ref for it in d.values())]
    return {a: d for a, d in items_by_arm.items() if a not in bad}, ref, bad


def _audit_summary(bc):
    fr = [(k, a.get("fraction_differing")) for k, a in bc.audit.items() if a.get("fraction_differing") is not None]
    worst = max(fr, key=lambda kv: kv[1]) if fr else (None, None)
    dr = [abs(v) for a in bc.audit.values() for k, v in a.items() if k.startswith("expected_minus_realised_dr")]
    return dict(n_runs_checked=len(fr), max_fraction_rows_differing=worst[1], worst_run=worst[0],
                runs_over_0_1_percent=[k for k, f in fr if f > 1e-3],
                max_abs_expected_minus_realised_dr=max(dr) if dr else None, block_build_errors=dict(bc.errors),
                note="rows whose adjusted prediction recomputed from the float16 log-probabilities differs from "
                     "metrics.json (float64); expected (randomised-rule) minus realised detection rates")


def _failure_index(runs, blocks):
    """Audit M7: {(protocol, model): [failed file keys]} from Runs.load_errors and BlockCache.errors."""
    idx = defaultdict(list)
    for k in list(runs.load_errors) + list(blocks.errors):
        p, m = k.split("/")[:2]
        idx[(p, m)].append(k)
    return idx


def flag_not_reportable(rows, pairs_fn, idx, verdict_keys=("verdict",)):
    """Audit M7: every row whose (protocol, model) pairs (pairs_fn(row) -> iterable) include a run that failed to load
    is marked NOT REPORTABLE (its statistical verdict is kept under '<key>_if_reportable'). A failed run would otherwise
    silently shrink the row's seed or model set. Returns the number of rows flagged."""
    n = 0
    for r in rows:
        bad = sorted({k for pm in pairs_fn(r) for k in idx.get(tuple(pm), [])})
        if not bad:
            continue
        n += 1
        r["not_reportable"] = f"{NOT_REPORTABLE}: {len(bad)} run file(s) failed to load"
        r["load_failures"] = bad
        r["reportable"] = False
        for vk in verdict_keys:
            if vk in r:
                r[f"{vk}_if_reportable"], r[vk] = r[vk], NOT_REPORTABLE
    return n


# ======================================================================================== 8. families
@dataclass
class Ctx:
    runs: Runs
    blocks: BlockCache
    seeds10: tuple
    seeds5: tuple
    n_boot: int
    n_perm: int
    reportable: bool


def _family_series(vals, members, seeds):
    """vals {model: {seed: value}} -> ({seed: mean over models}, models used, models missing): the models with any
    value, on the seeds common to all of them."""
    present = [m for m in members if vals.get(m)]
    if not present:
        return {}, [], list(members)
    common = sorted(set.intersection(*(set(vals[m]) for m in present)) & set(seeds))
    return ({s: float(np.mean([vals[m][s] for m in present])) for s in common}, present,
            [m for m in members if m not in present])


def _pair_series(va, vb, members):
    """Family means of two arms on the SAME models (present in both) and the seeds common to all of them."""
    present = [m for m in members if va.get(m) and vb.get(m)]
    if not present:
        return {}, {}, [], list(members)
    common = sorted(set.intersection(*(set(va[m]) & set(vb[m]) for m in present)))
    A = {s: float(np.mean([va[m][s] for m in present])) for s in common}
    B = {s: float(np.mean([vb[m][s] for m in present])) for s in common}
    return A, B, present, [m for m in members if m not in present]


def _nb_test(kind, A, B=None, margin=ROPE):
    common = sorted(set(A) & set(B)) if B is not None else sorted(A)
    if kind == "paired":
        res = nb_paired([A[s] - B[s] for s in common], margin=margin)
    elif kind == "welch":
        res = nb_welch([A[s] for s in common], [B[s] for s in common], margin=margin)
    else:                                        # A already holds per-seed prices
        res = nb_paired([A[s] for s in common], margin=margin)
    res.update(seeds=common, reportable=len(common) >= MIN_REPORT_SEEDS)
    return res


def _p4_price(run, classes, metric="mf1"):
    """s2 P4 on one clean run: (i) checkpoint/iteration chosen on test + (iii) decision rule fitted on test, each
    against the clean (validation-selected) estimate on the same test set. (i) is 0 for models without a
    checkpoint/iteration sequence (RF, LR, shallow tree). A LOWER bound ((ii) configuration choice not included)."""
    if run is None:
        return None
    p4 = (run.get("metrics") or {}).get("p4")
    if not p4 or p4.get("part") != "test" or "rule_on_test" not in p4:
        return None
    if metric == "mf1":
        g = lambda node: float(macro_f1(np.asarray(node["adj"]["confusion"]), classes))
    else:                                         # realised DR at the FPR-1e-4 rule (scores of (i) are not saved)
        g = lambda node: float(node["bin"]["fpr_0.0001"]["dr"])
    clean, rule = g(run["metrics"]["test"]), g(p4["rule_on_test"])
    ck = p4.get("ckpt_on_test")
    if metric != "mf1":
        # Binary: (iii) only. train.py's ckpt_on_test applies the validation THRESHOLDS of the selected checkpoint to
        # another checkpoint's scores (different score scale), so a binary (i) is not defined from the saved outputs.
        out = dict(clean=clean, i=None, iii=rule - clean, total=rule - clean, i_applicable=False)
    else:
        ckv = g(ck) if ck is not None else clean
        out = dict(clean=clean, i=ckv - clean, iii=rule - clean, total=(ckv - clean) + (rule - clean),
                   i_applicable=ck is not None)
    if p4.get("ckpt_and_rule_on_test") is not None:
        out["combined_oracle"] = g(p4["ckpt_and_rule_on_test"]) - clean
    return out


def _section(out, name, fn, *args):
    """Run one analysis section; an exception is recorded prominently instead of losing the other sections."""
    try:
        out[name] = fn(*args)
    except Exception as e:
        out[name] = dict(section_error=repr(e), traceback=traceback.format_exc())
        print(f"  !! section '{name}' failed: {e!r}", flush=True)


# ----------------------------------------------------------------------------------------------- F-RQ1 (+ s8 CIC)
def _rq1_spec(ds, best_hybrid=None):
    """Price-list specification: 'unsw' = s2 (F-RQ1); 'cic' = the s8 replication on NF-CICIDS2018-v3 (fast models +
    RF; the DL 'family' is the best hybrid only, Amendment 3.5; no factorial, no as-practised arm)."""
    if ds == "unsw":
        return dict(family="rq1", prefix="", families=dict(FAMILIES), factorial=True, as_practised=True,
                    title="F-RQ1: price of each evaluation pitfall (random-split family)",
                    models=DL_FAMILY + TREE_FAMILY + ["logistic_regression", "ttl_rule"],
                    per_model=DL_FAMILY + TREE_FAMILY + ["logistic_regression"])
    dl = [best_hybrid] if best_hybrid else []
    return dict(family="cic", prefix=CIC_PREFIX, families={"DL": dl, "trees": list(TREE_FAMILY)}, factorial=False,
                as_practised=False, best_hybrid=best_hybrid,
                title="s8: F-RQ1 price list replicated on NF-CICIDS2018-v3 (DL family = the best hybrid only)",
                models=dl + TREE_FAMILY + ["logistic_regression", "ttl_rule"],
                per_model=dl + TREE_FAMILY + ["logistic_regression"])


def family_rq1(ctx):
    return _price_list(ctx, _rq1_spec("unsw"))


def family_cic(ctx):
    out = _price_list(ctx, _rq1_spec("cic", ctx.runs.best_hybrid))
    _section(out, "convergence", _cic_convergence, ctx)
    return out


def _cic_convergence(ctx):
    """Amendment 3.5 epoch budget on CIC (same number of training samples seen as on UNSW): per deep-model run of the
    CIC price list, epochs run vs the cap (train_info.max_epochs_sample_budget). 'stopped early' = early stopping (no
    >= 1% relative validation-loss gain in 10 epochs, src/train.py) ended training before the cap; otherwise the run
    reached the cap."""
    rows = []
    for (p, m, s, t), r in sorted(ctx.runs._cache.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        if r is None or not p.startswith(CIC_PREFIX) or t is not None:
            continue
        ti = r.get("train_info") or {}
        if "epochs_run" not in ti:                        # not a deep model
            continue
        cap = ti.get("max_epochs_sample_budget")
        rows.append(dict(protocol=p, model=m, seed=int(s), epochs_run=int(ti["epochs_run"]),
                         epoch_cap=None if cap is None else int(cap), best_epoch=ti.get("best_epoch"),
                         stopped_early=None if cap is None else int(ti["epochs_run"]) < int(cap)))
    by = defaultdict(lambda: dict(n=0, stopped_early=0, reached_cap=0, cap=set()))
    for x in rows:
        d = by[x["protocol"]]
        d["n"] += 1
        d["stopped_early" if x["stopped_early"] else "reached_cap"] += 1
        d["cap"].add(x["epoch_cap"])
    return dict(rule=" ".join(_cic_convergence.__doc__.split()), runs=rows, n_runs=len(rows),
                n_stopped_early=sum(1 for x in rows if x["stopped_early"]),
                n_reached_cap=sum(1 for x in rows if x["stopped_early"] is False),
                n_cap_unknown=sum(1 for x in rows if x["stopped_early"] is None),
                models=sorted({x["model"] for x in rows}),
                by_protocol={k: dict(n=v["n"], stopped_early=v["stopped_early"], reached_cap=v["reached_cap"],
                                     epoch_cap=sorted(c for c in v["cap"] if c is not None))
                             for k, v in sorted(by.items())})


def _price_list(ctx, spec):
    R = ctx.runs
    s5, s10 = list(ctx.seeds5), list(ctx.seeds10)
    P = lambda name: spec["prefix"] + name
    FAMS, models = spec["families"], spec["models"]
    main = [P(p) for p in RQ1_MAIN]
    clean = P("clean_random")
    specs = {k: (kind, None if pa is None else P(pa), P(pb)) for k, (kind, pa, pb) in PITFALL_SPECS.items()}
    fx_names = [n for n in FACTORIAL_CELLS.values() if n not in RQ1_MAIN] if spec["factorial"] else []
    for p in main:
        for m in models:
            for s in R.sched_seeds(p, m, s10 if p == clean else s5):
                R.get(p, m, s)
    for p in fx_names:
        for m in FAST4:
            for s in R.sched_seeds(p, m, s5):
                R.get(p, m, s)
    if spec["as_practised"]:
        for p in main[1:]:
            for m in ("xgboost", "lightgbm"):
                for s in R.sched_seeds(p, m, s5, "asp"):
                    R.get(p, m, s, tag="asp", optional=True)
    out = dict(family=spec["family"], title=spec["title"])
    if spec["family"] == "cic":
        out["best_hybrid"] = spec.get("best_hybrid")
        out["note"] = ("s8 replication of the s2 price list on NF-CICIDS2018-v3; Holm within this replication family "
                       "(not part of the s2 confirmatory family). DL family = the best hybrid only (Amendment 3.5)"
                       + ("" if spec.get("best_hybrid") else "; the best hybrid is NOT CHOSEN YET "
                          "(experiments/plans/stageC_best_hybrid.json absent), so the DL rows are empty"))
    sets = [cm.sum(1) for c, r in R._cache.items() if r is not None and c[1] != "ttl_rule"
            and c[0] in main + fx_names and (cm := _cm_view(r, "real")) is not None]
    if not sets:
        out["error"] = f"no multi-class {spec['family'].upper()} price-list result is available yet"
        return out
    classes, excluded = fixed_class_set(sets)
    names = next(r for r in R._cache.values() if r is not None)["data"]["classes"]
    out["class_set"] = dict(classes=classes, names=[names[c] for c in classes], excluded=[names[c] for c in excluded],
                            n_sets=len(sets), rule=f">= {MIN_SUPPORT} flows in every real-row test set of every "
                                                   "price-list run (main protocols + factorial cells)")

    def sched_models(p, members, tag=None):
        return [m for m in members if R.sched_seeds(p, m, s10, tag)]

    def mf1(p, m, s, view="real", tag=None, cls=None):
        r = R.get(p, m, s, tag)
        if view == "novel_input":                     # sensitivity: the run's own novel-input real rows
            cm = None if r is None else _novel_input_cm(R, p, m, s, r)
        else:
            cm = None if r is None else _cm_view(r, view)
        return None if cm is None else float(macro_f1(cm, classes if cls is None else cls))

    def dr4(p, m, s, view="real", tag=None):
        e = _expected_rate(R, p, m, s, "fpr_0.0001", real_only=view != "all", tag=tag)
        return None if e is None else e["dr"]

    def vals(p, members, view="real", metric="mf1", tag=None, seeds=None, cls=None):
        f = (lambda m, s: mf1(p, m, s, view, tag, cls)) if metric == "mf1" else (lambda m, s: dr4(p, m, s, view, tag))
        return {m: {s: v for s in R.sched_seeds(p, m, seeds or s5, tag) if (v := f(m, s)) is not None}
                for m in members}

    def p4_vals(members, metric="mf1", part="total"):
        o = {}
        for m in members:
            for s in R.sched_seeds(clean, m, s10):           # s2: emulated on EVERY (scheduled) clean seed
                pr = _p4_price(R.get(clean, m, s), classes, metric)
                if pr is not None and pr.get(part) is not None:
                    o.setdefault(m, {})[s] = pr[part]
        return o

    def price(kind, pa, pb, members, view_a="real", view_b="real", metric="mf1", tag_a=None, tag_b=None, cls=None):
        base = dict(models_used=[], models_missing=list(members), complete=False, seeds=[], reportable=False)
        if not members:
            return dict(base, error="no model in this family" + ("" if spec["family"] != "cic" else
                                                                 " (the CIC best hybrid is not chosen yet)"))
        arms = [(pb, tag_b)] if kind == "p4" else [(pa, tag_a), (pb, tag_b)]
        unsched = [p + (f"@{t}" if t else "") for p, t in arms if not sched_models(p, members, t)]
        if unsched:
            why = ("; P3b is scheduled for ALL models (Amendment 3.2 as corrected on 2026-12-11), so this cell is "
                   "unexpectedly absent from the plan" if any("p3b" in u for u in unsched) else "")
            return dict(base, not_scheduled_by_design=True,
                        error=f"NOT ESTIMABLE as pre-registered: {', '.join(unsched)} not scheduled for "
                              f"{', '.join(members)}{why}")
        if kind == "p4":
            A, used, miss = _family_series(p4_vals(members, metric), members, s10)
            res = _nb_test("p4", A)
        else:
            A, B, used, miss = _pair_series(vals(pa, members, view_a, metric, tag_a, cls=cls),
                                            vals(pb, members, view_b, metric, tag_b, cls=cls), members)
            res = _nb_test(kind, A, B)
        res.update(models_used=used, models_missing=miss, complete=not miss)
        return res

    def confirmatory(view="real", cls=None):
        tests = []
        for fam, members in FAMS.items():
            for pit, (kind, pa, pb) in specs.items():
                t = dict(family=fam, pitfall=pit, design={"p4": "paired (emulated on each clean run)"}.get(kind, kind),
                         arm=pa, reference=pb)
                if view == "real":
                    t.update(price(kind, pa, pb, members))
                elif kind == "p4":
                    t.update(models_used=[], models_missing=list(members), complete=False, seeds=[], reportable=False,
                             not_re_estimable=True,
                             error="NOT RE-ESTIMABLE on the novel-input subset: P4 (i) needs the scores of the "
                                   "test-selected checkpoint/iteration, which train.py does not save (only its "
                                   "full-test metrics); enters Holm with p = 1 (family size stays 10)")
                else:
                    t.update(price(kind, pa, pb, members, view, view, cls=cls))
                if pit == "P4":
                    t["label"] = "lower bound: (i) checkpoint/iteration on test + (iii) rule on test"
                tests.append(t)
        hp = holm([t.get("p_one_sided_margin") for t in tests])
        for t, h in zip(tests, hp):
            t["holm_p"] = h
            t["decision"] = None if h is None else ("price > +ROPE" if h < ALPHA_ONE_SIDED else "not established")
            t["rope_verdict"] = verdict(*(t.get("ci") or (None, None)))
        apply_precedence(tests)          # governing verdict: 'better' = price > +ROPE (Holm), 'worse' = price < -ROPE
        mde = attach_mde(tests, len(tests), margin=ROPE)
        flag_not_reportable(tests, lambda t: [(p, m) for p in (t.get("arm"), t.get("reference")) if p
                                              for m in FAMS.get(t["family"], [])], _failure_index(R, ctx.blocks))
        return dict(test="one-sided minimum-effect test H0: price <= +0.02 (Nadeau-Bengio); Holm over 10 tests at "
                         f"alpha/2 = {ALPHA_ONE_SIDED}; a test that cannot be computed (missing runs, or not "
                         "estimable by design) enters Holm with p = 1, so the family size stays 10",
                    verdict_rule="verdict_precedence(): better (Holm p of H0 price <= +0.02 < alpha/2) > worse (Holm "
                                 "p of H0 price >= -0.02 < alpha/2) > equivalent (N-B 95% interval inside +-0.02) > "
                                 "not better (upper bound < +0.02) > inconclusive. Here 'better' reads 'price > +ROPE'",
                    verdict_counts=verdict_counts(tests), mde_summary=mde,
                    metric="test macro-F1, fixed class set, adjusted rule", tests=tests)

    def secondary():
        rows = []
        for fam, members in FAMS.items():
            sp = [("P3b - clean (SMOTE on train only)", "paired", P("p3b_oversample_train_only"), clean,
                   "real", "real", "mf1"),
                  ("P3 as reported (all test rows incl. SMOTE rows) - P3b", "welch", P("p3_oversample_first"),
                   P("p3b_oversample_train_only"), "all", "real", "mf1"),
                  ("P3 total = P3 (real test rows) - clean [descriptive; NOT the pre-registered P3 leakage price, "
                   "which is P3 - P3b]", "welch", P("p3_oversample_first"), clean, "real", "real",
                   "mf1")]
            sp += [(f"{pit} binary DR at the FPR-1e-4 rule" + (" ((iii) only: threshold fitted on test)"
                                                                  if pit == "P4" else ""), kind, pa, pb, "real",
                    "real", "dr4") for pit, (kind, pa, pb) in specs.items()]
            for name, kind, pa, pb, va, vb, metric in sp:
                r = dict(family=fam, test=name)
                r.update(price(kind, pa, pb, members, va, vb, metric))
                rows.append(r)
            # P1 on rows whose raw vector never occurs in training (own fixed class set)
            ru = [cm.sum(1) for c, r_ in R._cache.items() if r_ is not None and c[0] in (P("p1_duplicates"), clean)
                  and c[1] in members and (cm := _cm_view(r_, "raw_unseen")) is not None]
            if ru:
                cls_ru, _ = fixed_class_set(ru)
                r = dict(family=fam, test="P1 on raw-unseen test rows", class_set=cls_ru)
                r.update(price("welch", P("p1_duplicates"), clean, members, "raw_unseen", "raw_unseen", cls=cls_ru))
                rows.append(r)
            for part in ("i", "iii", "combined_oracle"):
                A, used, miss = _family_series(p4_vals(members, "mf1", part), members, s10)
                if A:
                    r = dict(family=fam, test=f"P4 component ({part})", models_used=used, models_missing=miss)
                    r.update(_nb_test("p4", A))
                    rows.append(r)
        for r in rows:
            r["rope_verdict"] = verdict(*(r.get("ci") or (None, None)))
        return dict(note="descriptive / secondary (not in the Holm family)", tests=rows,
                    verdict_counts=verdict_counts(rows, "rope_verdict"))

    def per_model():
        rows = []
        for m in spec["per_model"]:
            for pit, (kind, pa, pb) in specs.items():
                r = dict(model=m, pitfall=pit)
                r.update(price(kind, pa, pb, [m]))
                rows.append(r)
        return dict(note="descriptive", tests=rows)

    def factorial():
        res = {}
        for m in FAST4:
            for view in ("real", "all"):
                games = defaultdict(dict)
                for S, prot in FACTORIAL_CELLS.items():
                    for s in s5:
                        v = dr4(prot, m, s, view) if m == "ttl_rule" else mf1(prot, m, s, view)
                        if v is not None:
                            games[s][S] = v
                complete = {s: g for s, g in games.items() if len(g) == len(FACTORIAL_CELLS)}
                key = f"{m}|{'real test rows' if view == 'real' else 'all test rows (as reported)'}"
                a = shapley_analysis(complete, PLAYERS, ctx.n_boot, RNG_ROOT + 11)
                a.update(metric="binary DR at the validation FPR-1e-4 rule (expected)" if m == "ttl_rule"
                         else "test macro-F1, fixed class set", seeds_incomplete=sorted(set(games) - set(complete)))
                res[key] = a
        dl = {}
        oat = {frozenset(): "clean_random", **{frozenset({p}): n for p, n in
                                               (("P1", "p1_duplicates"), ("P2", "p2_prefit"),
                                                ("P3", "p3_oversample_first"), ("P5", "p5_identifiers"))},
               frozenset(PLAYERS): "all_leaky"}
        per_model_seed = {}
        for m in DL_FAMILY:
            per = {}
            for s in s5:
                v = {S: mf1(p, m, s) for S, p in oat.items()}
                if all(x is not None for x in v.values()):
                    per[s] = float(additivity_contrast(v))
            per_model_seed[m] = per
            if per:
                r = nb_paired(list(per.values()))
                r.update(seeds=sorted(per), per_seed=[per[s] for s in sorted(per)])
                r["additivity_verdict"] = {"greater": "super-additive", "less": "sub-additive",
                                           "equivalent": "additive", "inconclusive": "inconclusive", None: None}[
                    verdict_two_sided(*(r.get("ci") or (None, None)))]
                dl[m] = r
        A, used, miss = _family_series(per_model_seed, DL_FAMILY, s5)
        if A:
            r = _nb_test("p4", A)
            r.update(models_used=used, models_missing=miss)
            r["additivity_verdict"] = {"greater": "super-additive", "less": "sub-additive", "equivalent": "additive",
                                       "inconclusive": "inconclusive", None: None}[
                verdict_two_sided(*(r.get("ci") or (None, None)))]
            dl["DL family mean"] = r
        return dict(shapley=res, dl_additivity=dl,
                    note="Shapley values of ALL_LEAKY - clean over the 16 cells; 'interaction' = Grabisch-Roubens "
                         "Shapley interaction index; 'pairwise_at_clean' = v(ij) - v(i) - v(j) + v(clean); additivity "
                         "= ALL_LEAKY - clean - sum of one-at-a-time effects, verdict from the Nadeau-Bengio 95% "
                         "interval vs the ROPE. Primary view: real test rows (P3 cells exclude SMOTE rows).")

    def as_practised():
        rows = []
        sp = [("P1", "welch", "p1_duplicates", "clean_random", "asp", None),
              ("P2", "paired", "p2_prefit", "clean_random", "asp", None),
              ("P3", "welch", "p3_oversample_first", "p3b_oversample_train_only", "asp", "asp"),
              ("P3b - clean", "paired", "p3b_oversample_train_only", "clean_random", "asp", None),
              ("P5", "paired", "p5_identifiers", "clean_random", "asp", None),
              ("ALL_LEAKY - clean", "welch", "all_leaky", "clean_random", "asp", None)]
        for m in ("xgboost", "lightgbm"):
            for name, kind, pa, pb, ta, tb in sp:
                r = dict(model=m, pitfall=name)
                r.update(price(kind, pa, pb, [m], tag_a=ta, tag_b=tb))
                fixed = price(kind, pa, pb, [m])
                r["fixed_config_estimate"] = fixed.get("estimate")
                rows.append(r)
        found = sum(1 for c, r_ in R._cache.items() if c[3] == "asp" and r_ is not None)
        return dict(note="pitfall arms re-tuned on their own validation split (tag 'asp', Stage B2, OPTIONAL); the "
                         "fixed-config prices of the confirmatory family are lower bounds", tests=rows,
                    n_asp_runs_found=found,
                    status="no as-practised run available (optional Stage B2 cells; not run or not finished)"
                    if found == 0 else "ok")

    def excluded_classes():
        rep = {}
        for p in main:
            for m in spec["per_model"]:
                cms = {s: cm for s in R.sched_seeds(p, m, s10 if p == clean else s5)
                       if (r := R.get(p, m, s)) is not None and (cm := _cm_view(r, "real")) is not None}
                if cms and excluded:
                    rep[f"{p}/{m}"] = recall_report(cms, excluded, names, flows_distinct=_flows_distinct(p))
        return rep

    _section(out, "confirmatory", confirmatory)
    _section(out, "secondary", secondary)
    _section(out, "per_model", per_model)
    if spec["factorial"]:
        _section(out, "factorial", factorial)
    if spec["as_practised"]:
        _section(out, "as_practised", as_practised)
    def novel_input():
        """Novel-input sensitivity (paper method section; supplement S-stats): the 10 confirmatory tests recomputed
        with every arm evaluated on its OWN novel-input real test rows (metrics.<part>.sub_novel_input, the
        'novel_input_only' metric of DECISIONS.md 2026-12-10; P3: real AND novel rows via src/novel_masks.py), with
        the same estimators, Holm family (10) and verdict rule. The fixed class set is re-derived by the same rule
        (>= 30 flows in every compared set) from the novel-input test sets of the runs entering the 10 tests."""
        prots = [clean] + [specs[k][1] for k in ("P1", "P2", "P3")] + [specs["P3"][2], specs["P5"][1]]
        sets = []
        for fam, members in FAMS.items():
            for p in prots:
                for m in members:
                    for s in R.sched_seeds(p, m, s10 if p == clean else s5):
                        r = R.get(p, m, s)
                        cm = None if r is None else _novel_input_cm(R, p, m, s, r)
                        if cm is not None:
                            sets.append(cm.sum(1))
        if not sets:
            return dict(error="no novel-input confusion matrix available")
        cls_n, exc_n = fixed_class_set(sets)
        res = confirmatory("novel_input", cls_n)
        conf = {(t["family"], t["pitfall"]): t for t in (out.get("confirmatory") or {}).get("tests", [])}
        comp = []
        for t in res["tests"]:
            c = conf.get((t["family"], t["pitfall"])) or {}
            row = dict(family=t["family"], pitfall=t["pitfall"], verdict_confirmatory=c.get("verdict"),
                       verdict_novel_input=t.get("verdict"), estimate_confirmatory=c.get("estimate"),
                       estimate_novel_input=t.get("estimate"), ci_novel_input=t.get("ci"),
                       holm_p_better_novel_input=t.get("holm_p_better"))
            if t.get("not_re_estimable"):
                row.update(compared=False, changed=None, reason="not re-estimable on the novel-input subset")
            else:
                row.update(compared=True, changed=t.get("verdict") != c.get("verdict"))
            comp.append(row)
        cmp_rows = [r for r in comp if r["compared"]]
        return dict(note="SENSITIVITY (not confirmatory): every arm on its own novel-input real test rows",
                    definition="novel-input row = test flow whose model input (the run's frozen transform and "
                               "selected features) does not occur among that run's training inputs",
                    class_set=dict(classes=cls_n, names=[names[c] for c in cls_n],
                                   excluded=[names[c] for c in exc_n], n_sets=len(sets),
                                   rule=f">= {MIN_SUPPORT} flows in every novel-input real-row test set of the runs "
                                        "entering the 10 tests (clean, P1, P2, P3, P3b, P5)"),
                    confirmatory=res, comparison=comp, n_compared=len(cmp_rows),
                    n_verdict_changes=sum(1 for r in cmp_rows if r["changed"]),
                    changed=[f"{r['family']} {r['pitfall']}: {r['verdict_confirmatory']} -> {r['verdict_novel_input']}"
                             for r in cmp_rows if r["changed"]],
                    not_re_estimable=[f"{r['family']} {r['pitfall']}" for r in comp if not r["compared"]],
                    audit=novel_audit_summary(R))

    _section(out, "excluded_classes", excluded_classes)
    if spec["family"] == "rq1":
        _section(out, "sensitivity_novel_input", novel_input)
    return out


# ----------------------------------------------------------------------------------------------- F-RQ2
def _rq2_arms(base, components=True):
    """{arm: (protocol, model)} for the s3 contrasts on `base`, the components per hybrid and the components that
    have no counterpart on `base` by design. components=False: no component arm at all (Amendment 3.3: the second
    temporal replicate has no components; the vs-component contrast is made on the primary split only)."""
    arms, comps, by_design = {}, {}, []
    if not components:
        by_design.append(f"Amendment 3.3: no components on {base} (the vs-component contrast is made on the primary "
                         "split only)")
    for h in HYBRIDS:
        arms[h] = (base, h)
        comps[h] = []
        for m, pmap in (RQ2_COMPONENTS[h] if components else []):
            if pmap and base not in pmap:
                by_design.append(f"{REF[h]} {h}: {m} has no {base} counterpart by design")
                continue
            p = pmap.get(base, base)
            key = m if p == base else f"{m}@{p}"
            arms[key] = (p, m)
            comps[h].append(key)
    for m in TREE_FAMILY + ["mlp_tuned"]:
        arms[m] = (base, m)
    return arms, comps, by_design


def _select_comparators(R, arms, comps, seeds):
    """s3: comparators chosen on VALIDATION before any test metric is used: each hybrid's best own component and the
    best of {XGBoost, LightGBM, RF}; criterion = mean over the candidates' common seeds of validation macro-F1
    (adjusted rule) on the validation fixed class set; ties -> first in the pre-registered order."""
    val = {}
    for a, (p, m) in arms.items():
        for s in R.sched_seeds(p, m, seeds):
            r = R.get(p, m, s)
            cm = None if r is None else _cm_view(r, "all", part="val")
            if cm is not None:
                val.setdefault(a, {})[s] = cm
    if not val:
        return None
    vcls, vexc = fixed_class_set([cm.sum(1) for d in val.values() for cm in d.values()])

    def best(cands):
        cands = [c for c in cands if val.get(c)]
        if not cands:
            return None, None
        common = sorted(set.intersection(*(set(val[c]) for c in cands)))
        if not common:
            return None, None
        sc = {c: float(np.mean([macro_f1(val[c][s], vcls) for s in common])) for c in cands}
        pick = max(cands, key=lambda c: (sc[c], -cands.index(c)))
        return pick, dict(val_macro_f1=sc, seeds=common)
    sel = dict(val_class_set=vcls, val_excluded=vexc, best_component={}, best_tree=None, detail={})
    for h in HYBRIDS:
        sel["best_component"][h], sel["detail"][h] = best(comps[h])
    sel["best_tree"], sel["detail"]["trees"] = best(TREE_FAMILY)
    return sel


def _scheduled_components(R, arms_spec, comps, seeds):
    """Drop component arms the plan does not schedule on their protocol (e.g. ablations on clean_random)."""
    out, dropped = {}, []
    for h, cs in comps.items():
        out[h] = [c for c in cs if R.sched_seeds(*arms_spec[c], seeds)]
        dropped += [f"{REF[h]} {h}: {c} not scheduled on {arms_spec[c][0]}" for c in cs if c not in out[h]]
    for c in [c for cs in comps.values() for c in cs if not R.sched_seeds(*arms_spec[c], seeds)]:
        arms_spec.pop(c, None)
    return out, dropped


def _rq2_fixed(ctx, base, seeds, minutes, components=True, view="all"):
    """view 'all' = every February-novel test flow (confirmatory); 'novel_input' = sensitivity on the novel-input
    rows of each seed's base split (_novel_block_item); everything else (comparators chosen on validation, class-set
    rule, bootstrap, Holm, verdict rule) is identical."""
    R, BC = ctx.runs, ctx.blocks
    arms_spec, comps, by_design = _rq2_arms(base, components)
    comps, dropped = _scheduled_components(R, arms_spec, comps, seeds)
    for p, m in arms_spec.values():
        for s in R.sched_seeds(p, m, seeds):             # Amendment 3: components seeds 0-4 only
            R.get(p, m, s)
    out = dict(base=base, seeds_requested=list(seeds), components_not_available_by_design=by_design + dropped,
               seeds_per_arm={a: R.sched_seeds(p, m, seeds) for a, (p, m) in arms_spec.items()},
               note="hybrid-vs-component contrasts use the seeds common to both arms (components: seeds 0-4, "
                    "Amendment 3.1); hybrid-vs-tree and vs-MLP contrasts use every scheduled seed")
    sel = _select_comparators(R, arms_spec, comps, seeds)
    out["comparators"] = sel
    items = {}
    for a, (p, m) in arms_spec.items():
        for s in R.sched_seeds(p, m, seeds):
            it = BC.get(p, m, s, "test") if view == "all" else _novel_block_item(ctx, base, p, m, s, "test")
            if it is not None and "cm" in it:
                items.setdefault(a, {})[s] = it
    items, ref_sha, bad = _same_rows(items)
    out["arms_with_different_test_rows"] = bad
    if not items or sel is None:
        out["error"] = "no February test outputs / validation results available"
        return out
    names = next(r for r in R._cache.values() if r is not None)["data"]["classes"]
    counts = [it["cm"].sum(axis=(0, 2)) for d in items.values() for it in d.values()]
    classes, excluded = fixed_class_set(counts)
    out["class_set"] = dict(classes=classes, names=[names[c] for c in classes], excluded=[names[c] for c in excluded])
    contrasts, confirm, mlp, percomp, not_run = {}, [], [], [], []
    for h in HYBRIDS:
        bc, bt = sel["best_component"].get(h), sel["best_tree"]
        for typ, comp, lst in (("best component", bc, confirm), ("best tree", bt, confirm),
                               ("tuned MLP", "mlp_tuned", mlp)):
            nm = f"{h} - {typ} [{comp}]"
            rec = dict(name=nm, hybrid=h, ref=REF[h], comparator_type=typ, comparator=comp)
            if typ == "best component" and not components:        # not a test on this split (not in Holm)
                not_run.append(dict(rec, error="not run by design (Amendment 3.3: no components on the second "
                                               "temporal replicate)"))
                continue
            lst.append(rec)
            if comp is not None:
                contrasts[nm] = {h: 1.0, comp: -1.0}
        for c in comps[h]:
            nm = f"{h} - component [{c}]"
            percomp.append(dict(name=nm, hybrid=h, ref=REF[h], comparator_type="component", comparator=c))
            contrasts[nm] = {h: 1.0, c: -1.0}
    out["contrasts_not_run_by_design"] = not_run
    out["holm_family_size"] = len(confirm)
    singles = {f"arm {a}": {a: 1.0} for a in items}
    contrasts.update(singles)
    out["blocks"] = {}
    for mins in minutes:
        f = mins // 15
        ids, stacked = _block_stack(items, "cm", f)
        arms = {a: block_arm(sd, arr, lambda cm: macro_f1(cm, classes)) for a, (sd, arr) in stacked.items()}
        res = crossed_bootstrap(arms, contrasts, len(ids), ctx.n_boot, ROPE, ALPHA, RNG_ROOT + 21)
        fill = lambda lst: [dict(rec, **res.get(rec["name"], dict(error="comparator or runs missing")))
                            for rec in lst]
        c_rows, m_rows, p_rows = fill(confirm), fill(mlp), fill(percomp)
        vh, hb, hn, he = holm_verdicts([r.get("p_one_sided_margin") for r in c_rows],
                                       [r.get("p_below_margin") for r in c_rows], [r.get("p_tost") for r in c_rows])
        for r, v, n, e in zip(c_rows, vh, hn, he):
            r.update(verdict_holm_tost_legacy=v, holm_p_not_better=n, holm_p_tost=e,
                     verdict_interval=verdict(*(r.get("ci") or (None, None))))
        apply_precedence(c_rows)                     # governing verdict (reviewer M5): writes holm_p_better/_worse
        for r in c_rows:
            r["verdict_holm"] = r["verdict"]        # alias kept for paper/scripts (same governing verdict)
        mde = attach_mde(c_rows, max(len(c_rows), 1), margin=ROPE, bootstrap=True)
        for r in m_rows + p_rows:
            r["verdict_interval"] = verdict(*(r.get("ci") or (None, None)))
        apply_precedence(m_rows + p_rows, adjust=False)   # descriptive: same rule on UNADJUSTED p-values
        pairs = lambda r: [arms_spec[a] for a in (r.get("hybrid"), r.get("comparator")) if a in arms_spec]
        fidx = _failure_index(R, BC)
        for rows_ in (c_rows, m_rows, p_rows):
            flag_not_reportable(rows_, pairs, fidx, ("verdict", "verdict_holm"))
        out["blocks"][str(mins)] = dict(
            n_blocks=int(len(ids)), confirmatory=c_rows, vs_tuned_mlp=m_rows, vs_each_component=p_rows,
            verdict_counts=dict(confirmatory=verdict_counts(c_rows), vs_tuned_mlp=verdict_counts(m_rows),
                                vs_each_component=verdict_counts(p_rows)),
            mde_summary=mde,
            verdict_rule="verdict_precedence(): better (Holm p of H0 diff <= +0.02 < alpha/2) > worse (Holm p of H0 "
                         "diff >= -0.02 < alpha/2) > equivalent (bootstrap 95% interval inside +-0.02) > not better "
                         "(upper bound < +0.02) > inconclusive; Holm governs significance, the interval + ROPE "
                         "governs equivalence. verdict_holm = verdict (alias); verdict_holm_tost_legacy = the "
                         "pre-2026-12-16 Holm-TOST labels; descriptive tables use unadjusted p-values",
            arm_estimates={k[4:]: v for k, v in res.items() if k.startswith("arm ")})
    prim = out["blocks"][str(minutes[0])]["confirmatory"]
    out["trigger_equal_budget_component_search"] = any(
        r.get("verdict_holm") == "better" for r in prim if r["comparator_type"] == "best component")
    out["any_descriptive_component_better"] = any(
        r.get("verdict_interval") == "better" for r in out["blocks"][str(minutes[0])]["vs_each_component"])
    return out


def _rq2_companion(ctx, base="clean_random"):
    """s3 in-distribution companion: same contrasts on clean_random with paired Nadeau-Bengio intervals
    (descriptive). Components not scheduled on clean_random are reported as missing."""
    R, seeds = ctx.runs, list(ctx.seeds10)
    arms_spec, comps, by_design = _rq2_arms(base)
    comps, dropped = _scheduled_components(R, arms_spec, comps, seeds)    # ablations: clean_temporal only
    for a, (p, m) in arms_spec.items():
        for s in R.sched_seeds(p, m, seeds):          # Amendment 3: deep models seeds 0-4, fast models 0-9
            R.get(p, m, s)
    out = dict(base=base, components_not_available_by_design=by_design + dropped,
               seeds_per_arm={a: R.sched_seeds(p, m, seeds) for a, (p, m) in arms_spec.items()})
    sel = _select_comparators(R, arms_spec, comps, seeds)
    out["comparators"] = sel
    cms = {a: {s: cm for s in R.sched_seeds(p, m, seeds) if (r := R.get(p, m, s)) is not None
               and (cm := _cm_view(r, "all")) is not None}
           for a, (p, m) in arms_spec.items()}
    cms = {a: d for a, d in cms.items() if d}
    if not cms or sel is None:
        out["error"] = "no clean_random results available"
        return out
    classes, excluded = fixed_class_set([cm.sum(1) for d in cms.values() for cm in d.values()])
    out["class_set"] = dict(classes=classes, excluded=excluded)
    v = {a: {s: float(macro_f1(cm, classes)) for s, cm in d.items()} for a, d in cms.items()}
    rows = []
    for h in HYBRIDS:
        for typ, comp in (("best component", sel["best_component"].get(h)), ("best tree", sel["best_tree"]),
                          ("tuned MLP", "mlp_tuned")):
            r = dict(hybrid=h, ref=REF[h], comparator_type=typ, comparator=comp)
            if typ == "best component" and not comps.get(h):
                r["error"] = "no component scheduled on clean_random (component contrasts are a clean_temporal question)"
            elif comp in v and h in v:
                r.update(_nb_test("paired", v[h], v[comp]))
                r["verdict_interval"] = verdict(*(r.get("ci") or (None, None)))
            else:
                r["error"] = "comparator or runs missing"
            rows.append(r)
    apply_precedence(rows, adjust=False)               # descriptive: same rule on unadjusted p-values
    flag_not_reportable(rows, lambda r: [arms_spec[a] for a in (r.get("hybrid"), r.get("comparator"))
                                         if a in arms_spec], _failure_index(R, ctx.blocks))
    out["contrasts"] = rows
    out["verdict_counts"] = dict(interval=verdict_counts(rows, "verdict_interval"),
                                 precedence_unadjusted=verdict_counts(rows))
    return out


def family_rq2(ctx):
    out = dict(family="rq2", title="F-RQ2: do published hybrids beat their components, tuned trees and a tuned MLP?")
    _section(out, "clean_temporal", _rq2_fixed, ctx, "clean_temporal", list(ctx.seeds10), list(BLOCK_MINUTES))
    _section(out, "feb_forward", _rq2_fixed, ctx, "feb_forward", list(ctx.seeds5), [15], False)
    _section(out, "companion_clean_random", _rq2_companion, ctx)
    out["audit_float16"] = _audit_summary(ctx.blocks)
    _section(out, "sensitivity_novel_input", _rq2_novel, ctx, out.get("clean_temporal") or {})
    return out


def _rq2_novel(ctx, primary):
    """Novel-input sensitivity of F-RQ2 (paper method section): the 12 Holm contrasts (15-minute blocks) recomputed on
    the February-novel flows whose model input does not occur in the seed's training inputs, with the same comparators,
    bootstrap (same generator root), Holm family and verdict rule; verdicts compared with the confirmatory ones."""
    res = _rq2_fixed(ctx, "clean_temporal", list(ctx.seeds10), [15], True, view="novel_input")
    conf = {(r["hybrid"], r["comparator_type"]): r
            for r in ((primary.get("blocks") or {}).get("15") or {}).get("confirmatory", [])}
    nov = ((res.get("blocks") or {}).get("15") or {}).get("confirmatory", [])
    comp = []
    for r in nov:
        c = conf.get((r["hybrid"], r["comparator_type"])) or {}
        comp.append(dict(hybrid=r["hybrid"], comparator_type=r["comparator_type"], comparator=r.get("comparator"),
                         same_comparator=r.get("comparator") == c.get("comparator"),
                         verdict_confirmatory=c.get("verdict_holm"), verdict_novel_input=r.get("verdict_holm"),
                         estimate_confirmatory=c.get("estimate"), estimate_novel_input=r.get("estimate"),
                         ci_novel_input=r.get("ci"), changed=r.get("verdict_holm") != c.get("verdict_holm")))
    return dict(note="SENSITIVITY (not confirmatory): F-RQ2 on the novel-input subset of February-novel",
                definition="per seed, the February-novel flows whose clean_temporal model input (that seed's frozen "
                           "transform and 20 selected features) does not occur among the seed's training inputs; "
                           "shared by every clean_temporal arm of the seed; [16]'s all-46 component is evaluated on "
                           "the same rows (audit: how many of them are not novel for its own 46-feature input)",
                analysis=res, comparison=comp, n_compared=len(comp),
                n_verdict_changes=sum(1 for x in comp if x["changed"]),
                changed=[f"{x['hybrid']} vs {x['comparator_type']}: {x['verdict_confirmatory']} -> "
                         f"{x['verdict_novel_input']}" for x in comp if x["changed"]],
                audit=novel_audit_summary(ctx.runs))


# ----------------------------------------------------------------------------------------------- P6
def family_p6(ctx):
    R, BC, seeds = ctx.runs, ctx.blocks, list(ctx.seeds10)
    models = TEMPORAL_MODELS + ["ttl_rule"]
    out = dict(family="p6", title="P6: optimism of the in-period estimate (in-period minus February-novel, same model)")
    jan, feb = {}, {}
    for m in models:
        for s in R.sched_seeds("clean_temporal", m, seeds):   # Amendment 3: components seeds 0-4, key cells 0-9
            a, b = BC.get("clean_temporal", m, s, "inperiod"), BC.get("clean_temporal", m, s, "test")
            if a is not None and b is not None:
                jan.setdefault(m, {})[s], feb.setdefault(m, {})[s] = a, b
    feb, ref_sha, bad = _same_rows(feb)
    jan = {m: d for m, d in jan.items() if m in feb}
    out["models_with_different_february_rows"] = bad
    mc = [m for m in feb if all("cm" in it for it in feb[m].values())]
    if not feb:
        out["error"] = "no clean_temporal outputs available"
        return out
    names = next(r for r in R._cache.values() if r is not None)["data"]["classes"]
    sets = [it["cm"].sum(axis=(0, 2)) for m in mc for d in (jan[m], feb[m]) for it in d.values()]
    if sets:
        classes, excluded = fixed_class_set(sets)
    else:
        classes, excluded = [], []
    out["class_set"] = dict(classes=classes, names=[names[c] for c in classes], excluded=[names[c] for c in excluded],
                            rule=f">= {MIN_SUPPORT} flows in every in-period set (every seed) and in February-novel")
    some = next(iter(jan.values()))
    out["january_attack_blocks_15min"] = {str(s): int((np.nan_to_num(it["bin"][:, 0, 1]) > 0).sum())
                                          for s, it in sorted(some.items())}
    jan_cm = {m: {s: it["cm"].sum(0) for s, it in jan[m].items()} for m in mc}
    contr = {}
    for m in feb:
        contr[f"P6 {m}"] = {f"jan:{m}": 1.0, f"feb:{m}": -1.0}
        contr[f"in-period {m}"] = {f"jan:{m}": 1.0}
        contr[f"february {m}"] = {f"feb:{m}": 1.0}
    out["family_members"] = {}
    for fam, members in FAMILIES.items():
        mem = [m for m in members if m in feb]
        out["family_members"][fam] = dict(used=mem, missing=[m for m in members if m not in mem])
        if mem:
            contr[f"P6 {fam} family mean"] = {**{f"jan:{m}": 1.0 / len(mem) for m in mem},
                                              **{f"feb:{m}": -1.0 / len(mem) for m in mem}}
    res = {}
    if mc and classes:
        ids, stacked = _block_stack({m: feb[m] for m in mc}, "cm")
        for metric_name, fn in (("macro_recall", macro_recall), ("macro_f1", macro_f1)):
            arms = {}
            for m in mc:
                sd, arr = stacked[m]
                arms[f"feb:{m}"] = block_arm(sd, arr, lambda cm, fn=fn: fn(cm, classes))
                arms[f"jan:{m}"] = fixed_arm(sorted(jan_cm[m]), [float(fn(jan_cm[m][s], classes))
                                                                 for s in sorted(jan_cm[m])])
            res[metric_name] = crossed_bootstrap(arms, {k: c for k, c in contr.items() if all(a in arms for a in c)},
                                                 len(ids), ctx.n_boot, ROPE, ALPHA, RNG_ROOT + 31)
        arms = {}
        for m in mc:
            sd, arr = stacked[m]
            arms[f"feb:{m}"] = block_arm(sd, arr, lambda cm: macro_f1(cm, classes))
            ycounts = arr[0].sum(2)                                   # (B, C) true-class counts per block
            jc = np.array([jan_cm[m][s] for s in sd], dtype=np.float64)
            arms[f"jan:{m}"] = _reweighted_arm(sd, jc, ycounts, classes)
        res["macro_f1_prevalence_reweighted"] = crossed_bootstrap(
            arms, {k: c for k, c in contr.items() if all(a in arms for a in c)}, len(ids), ctx.n_boot, ROPE, ALPHA,
            RNG_ROOT + 31)
    k3 = RULES.index("fpr_0.001")
    ids, stacked = _block_stack(feb, "bin")
    arms = {}
    for m in feb:
        sd, arr = stacked[m]
        arms[f"feb:{m}"] = block_arm(sd, arr[:, :, k3, :2], rate_counts)
        js = sorted(jan[m])
        arms[f"jan:{m}"] = fixed_arm(js, [float(rate_counts(np.nansum(jan[m][s]["bin"][:, k3, :2], 0))) for s in js])
    res["dr_at_validation_fpr_1e-3"] = crossed_bootstrap(arms, {k: c for k, c in contr.items()
                                                                if all(a in arms for a in c)},
                                                         len(ids), ctx.n_boot, ROPE, ALPHA, RNG_ROOT + 31)
    fidx = _failure_index(R, BC)

    def p6_models(k):                      # keys: 'P6 <m>', 'in-period <m>', 'february <m>', 'P6 <fam> family mean'
        if k.endswith(" family mean"):
            fm = out["family_members"].get(k.split()[1], {})
            return fm.get("used", []) + fm.get("missing", [])
        return [k.split(" ", 1)[1]]
    counts = {}
    for metric_name, metric_res in res.items():
        p6rows = []
        for k, r in metric_res.items():
            if k.startswith("P6") and "ci" in r:
                r["rope_verdict"] = verdict_two_sided(*r["ci"])
                p6rows.append(r)
            flag_not_reportable([r], lambda _r, k=k: [("clean_temporal", m) for m in p6_models(k)], fidx,
                                ("rope_verdict",))
        counts[metric_name] = verdict_counts(p6rows, "rope_verdict")
    out["results"] = res
    out["verdict_counts"] = counts
    out["n_blocks_15min"] = int(len(ids))
    exc = {}
    for m in mc:
        if excluded:
            exc[m] = dict(in_period=recall_report(jan_cm[m], excluded, names),
                          february_novel=recall_report({s: it["cm"].sum(0) for s, it in feb[m].items()}, excluded,
                                                       names))
    out["excluded_classes"] = exc
    out["audit_float16"] = _audit_summary(BC)
    return out


def _reweighted_arm(seeds, jan_cms, feb_class_blocks, classes):
    """January in-period macro-F1 re-weighted to the February class prevalence of each replicate (weights
    pi_Feb / pi_Jan on the January confusion rows; s4 secondary)."""
    J = np.asarray(jan_cms, dtype=np.float64)                 # (S, C, C)
    Y = np.asarray(feb_class_blocks, dtype=np.float64)        # (B, C)
    full = np.array([float(macro_f1(reweight_rows(J[i], Y.sum(0)), classes)) for i in range(len(seeds))])

    def fn(W):
        n = W @ Y
        return np.stack([macro_f1(reweight_rows(J[i], n), classes) for i in range(len(seeds))], axis=1)
    return Arm(list(seeds), full, fn)


# ----------------------------------------------------------------------------------------------- F-RQ3
EXT_VIEWS = ("flow", "distinct")       # Amendment 2.2: per-flow (primary) and distinct-vector (sensitivity) views
ASSOC_OUTCOMES = (("february_novel_macro_f1",) + tuple(f"{c}_auroc" for c in CORPORA)
                  + tuple(f"{c}_auroc_distinct" for c in CORPORA))


def external_auroc(run, corpus, view="flow"):
    """External AUROC of one run: view 'flow' = metrics.external[corpus].auroc (every flow, PRIMARY); 'distinct' =
    metrics.external[corpus].distinct.auroc (each (family, feature vector) pair once; train._distinct_view)."""
    if run is None:
        return None
    e = ((run.get("metrics") or {}).get("external") or {}).get(corpus) or {}
    if view == "distinct":
        e = e.get("distinct") or {}
    elif view != "flow":
        raise KeyError(view)
    v = e.get("auroc")
    return None if v is None or not np.isfinite(v) else float(v)


def seed_t_basis(r, margin=ROPE, alpha=ALPHA):
    """Audit B2: make the seed-level t-interval (df = n - 1) the verdict basis of a seeds-only (external) contrast
    produced by crossed_bootstrap: ci / p-values / se / df are replaced by seed_t_test(per_seed); the percentile
    bootstrap is kept under 'bootstrap_seeds' (secondary) and ci_bootstrap_seeds."""
    if "per_seed" not in r or "error" in r:
        return r
    t = seed_t_test(r["per_seed"], margin, alpha)
    keys = ("ci", "p_one_sided_margin", "p_below_margin", "p_worse_margin", "p_tost", "p_two_sided_zero")
    r["bootstrap_seeds"] = {k: r.get(k) for k in keys + ("boot_sd", "n_boot")}
    r["ci_bootstrap_seeds"] = r.get("ci")
    if "error" in t:
        r.update(ci=None, p_two_sided_zero=None, p_one_sided_margin=None, p_worse_margin=None, se=None, df=None,
                 verdict_basis_error=t["error"])
    else:
        r.update({k: t[k] for k in keys}, se=t["se"], df=t["df"], sd_over_seeds=t["sd"])
        if t.get("zero_variance"):
            r["zero_variance"] = True
    r["verdict_basis"] = "seed t-interval (df = n_seeds - 1); bootstrap over seeds = secondary"
    return r


def _family_mean_per_seed(vals, rung, models, seeds):
    return [float(np.mean([vals[f"{rung}:{m}"][s] for m in models])) for s in seeds]


def contrast_inversion(vals, a, b, models, seeds, alpha=ALPHA):
    """Audit M1 for a ladder contrast (rung a - rung b, family mean over `models` on `seeds`): AUROC, |AUROC - 0.5| and
    the inverted flag of each arm (family mean) and of each model, plus the 'separability' contrast
    mean_m(|AUROC_a - 0.5| - |AUROC_b - 0.5|) with its seed t-interval (descriptive)."""
    if not models or not seeds:
        return {}
    arm_a, arm_b = (inversion(_family_mean_per_seed(vals, g, models, seeds), alpha) for g in (a, b))
    mi = {g: [m for m in models if inversion([vals[f"{g}:{m}"][s] for s in seeds], alpha)["inverted"]]
          for g in (a, b)}
    sep = [float(np.mean([abs(vals[f"{a}:{m}"][s] - 0.5) - abs(vals[f"{b}:{m}"][s] - 0.5) for m in models]))
           for s in seeds]
    st = seed_t_test(sep)
    return dict(auroc_arm_a=dict(rung=a, **arm_a), auroc_arm_b=dict(rung=b, **arm_b),
                inverted_arms=[g for g, x in ((a, arm_a), (b, arm_b)) if x["inverted"]],
                models_inverted={g: v for g, v in mi.items()},
                separability_contrast=dict(estimate=st.get("estimate"), ci=st.get("ci"),
                                           p_two_sided_zero=st.get("p_two_sided_zero"),
                                           note="mean over models of |AUROC_a - 0.5| - |AUROC_b - 0.5|; seed t"))


def level_inversion(vals, rung, models, r, alpha=ALPHA):
    """Audit M1 for a per-rung family level: inversion() of the per-seed family mean, plus inverted models."""
    seeds = r.get("seeds") or []
    if not models or not seeds:
        return {}
    inv = inversion(r["per_seed"], alpha)
    return dict(abs_auroc_minus_half=inv["abs_auroc_minus_half"], inverted=inv["inverted"],
                models_inverted=[m for m in models if inversion([vals[f"{rung}:{m}"][s] for s in seeds],
                                                                alpha)["inverted"]])


def ladder_verdict(r, p, adjusted=True):
    """Governing verdict of a two-sided ladder row (verdict_precedence, two_sided=True) from the (Holm-adjusted)
    two-sided p-value `p`; the external-AUROC inversion override (audit M1) replaces it by INVERTED_LABEL when either
    arm's family mean is sub-chance (the plain verdict is kept under verdict_statistical)."""
    est = r.get("estimate")
    pb = p if (p is not None and est is not None and est > 0) else None
    pw = p if (p is not None and est is not None and est < 0) else None
    r["verdict"] = verdict_precedence(pb, pw, r.get("ci"), ROPE, ALPHA, two_sided=True)
    if not adjusted:
        r["verdict_p_basis"] = "unadjusted two-sided p (descriptive)"
    if r.get("inverted_arms"):
        r["verdict_statistical"], r["verdict"] = r["verdict"], INVERTED_LABEL
    return r


def _ladder(ctx, seeds, models):
    R, BC = ctx.runs, ctx.blocks
    out = {}
    # ---- February-novel macro-F1: crossed bootstrap
    items = {}
    for rung, p in RUNGS.items():
        for m in models:
            for s in R.sched_seeds(p, m, seeds):
                it = BC.get(p, m, s, "test")
                if it is not None and "cm" in it:
                    items.setdefault(f"{rung}:{m}", {})[s] = it
    items, _, bad = _same_rows(items)

    def contrasts_for(available):
        c, meta = {}, {}
        for fam, members in FAMILIES.items():
            for name, a, b in LADDER_CONTRASTS + LADDER_DESCRIPTIVE:
                mem = [m for m in members if f"{a}:{m}" in available and f"{b}:{m}" in available]
                key = f"{name} | {fam}"
                meta[key] = dict(contrast=name, family=fam, models_used=mem,
                                 models_missing=[m for m in members if m not in mem],
                                 confirmatory=(name, a, b) in LADDER_CONTRASTS)
                if mem:
                    c[key] = {**{f"{a}:{m}": 1.0 / len(mem) for m in mem}, **{f"{b}:{m}": -1.0 / len(mem) for m in mem}}
        return c, meta

    def levels_for(available):
        """Per-rung family means (ladder figure): the models present at EVERY rung, so rungs are comparable."""
        c, meta = {}, {}
        for fam, members in FAMILIES.items():
            mem = [m for m in members if all(f"{r}:{m}" in available for r in RUNGS)]
            for r in RUNGS:
                key = f"level {r} | {fam}"
                meta[key] = dict(rung=r, protocol=RUNGS[r], family=fam, models_used=mem,
                                 models_missing=[m for m in members if m not in mem])
                if mem:
                    c[key] = {f"{r}:{m}": 1.0 / len(mem) for m in mem}
        return c, meta
    levels, levels_distinct = [], []

    def add_levels(outcome, res, meta, target=None, view="flow"):
        for key, mt in meta.items():
            (levels if target is None else target).append(
                dict(outcome=outcome, view=view, **mt, **res.get(key, dict(error="runs missing"))))
    feb_res, feb_meta = {}, {}
    if items:
        names = next(r for r in R._cache.values() if r is not None)["data"]["classes"]
        classes, excluded = fixed_class_set([it["cm"].sum(axis=(0, 2)) for d in items.values() for it in d.values()])
        out["february_class_set"] = dict(classes=classes, names=[names[c] for c in classes])
        ids, stacked = _block_stack(items, "cm")
        arms = {a: block_arm(sd, arr, lambda cm: macro_f1(cm, classes)) for a, (sd, arr) in stacked.items()}
        c, feb_meta = contrasts_for(arms)
        cl, lmeta = levels_for(arms)
        feb_res = crossed_bootstrap(arms, {**c, **cl}, len(ids), ctx.n_boot, ROPE, ALPHA, RNG_ROOT + 41)
        add_levels("february_novel_macro_f1", feb_res, lmeta)
        out["february_n_blocks"] = int(len(ids))
    out["arms_with_different_test_rows"] = bad
    # ---- external AUROC (audit B1, B2, M1). Two views (Amendment 2.2): 'flow' = corpus-wide AUROC over all flows
    # (PRIMARY, pre-registered) and 'distinct' = every (family, feature vector) pair once (train._distinct_view;
    # pre-specified sensitivity). Verdict basis = seed-level t-interval (df = n_seeds - 1); the seeds-only percentile
    # bootstrap is kept as secondary information (docs/DEVIATIONS.md D1).
    ext = {}
    for view in EXT_VIEWS:
        for corpus in CORPORA:
            vals = {}
            for rung, p in RUNGS.items():
                for m in models:
                    v = {s: a for s in R.sched_seeds(p, m, seeds)
                         if (a := external_auroc(R.get(p, m, s), corpus, view)) is not None}
                    if v:
                        vals[f"{rung}:{m}"] = v
            arms = {a: fixed_arm(sorted(v), [v[s] for s in sorted(v)]) for a, v in vals.items()}
            c, meta = contrasts_for(arms)
            cl, lmeta = levels_for(arms)
            res = crossed_bootstrap(arms, {**c, **cl}, 1, ctx.n_boot, ROPE, ALPHA, RNG_ROOT + 42) if (c or cl) else {}
            for key, r in res.items():
                seed_t_basis(r)
            for key, mt in meta.items():
                if key in res and "error" not in res[key]:
                    _, a, b = next(x for x in LADDER_CONTRASTS + LADDER_DESCRIPTIVE if x[0] == mt["contrast"])
                    res[key].update(contrast_inversion(vals, a, b, mt["models_used"], res[key]["seeds"]))
            for key, mt in lmeta.items():
                if key in res and "error" not in res[key]:
                    res[key].update(level_inversion(vals, mt["rung"], mt["models_used"], res[key]))
            ext[(view, corpus)] = dict(res=res, meta=meta)
            add_levels(f"{corpus}_auroc", res, lmeta, levels if view == "flow" else levels_distinct, view)
    # ---- supplementary (flow view only): balanced accuracy at the frozen max-BA threshold, seeds x target blocks
    supp = {}
    for corpus in CORPORA:
        bl = {}
        for rung, p in RUNGS.items():
            for m in models:
                for s in R.sched_seeds(p, m, seeds):
                    f = R.path(p, m, s) / f"external_{corpus}.npz"
                    if R.get(p, m, s) is not None and f.exists():
                        try:
                            with np.load(f) as z:
                                tot, pos = z["tot"], z["pos_max_ba"]
                        except Exception as e:           # audit M7: printed, counted, family NOT REPORTABLE
                            R.record_failure(p, m, s, None, f"external_{corpus}.npz", e)
                            continue
                        bl.setdefault(f"{rung}:{m}", {})[s] = np.stack(
                            [pos[0], tot[0], pos[1:].sum(0), tot[1:].sum(0)], axis=1).astype(np.float64)
        if bl:
            lens = {v.shape[0] for d in bl.values() for v in d.values()}
            if len(lens) != 1:
                supp[corpus] = dict(error=f"external block grids differ between runs: {sorted(lens)}")
                continue
            nonempty = np.zeros(lens.pop(), dtype=bool)
            for d in bl.values():
                for v in d.values():
                    nonempty |= (v[:, 1] + v[:, 3]) > 0
            arms = {a: block_arm(sorted(d), np.stack([d[s][nonempty] for s in sorted(d)]), balanced_accuracy_counts)
                    for a, d in bl.items()}
            c, _ = contrasts_for(arms)
            supp[corpus] = dict(n_blocks=int(nonempty.sum()),
                                contrasts=crossed_bootstrap(arms, c, int(nonempty.sum()), ctx.n_boot, ROPE, ALPHA,
                                                            RNG_ROOT + 43))
    # ---- confirmatory family per view: 2 contrasts x 2 families x 3 outcomes, two-sided, Holm over 12
    fidx = _failure_index(R, ctx.blocks)
    fam_members = dict(FAMILIES)

    def pairs(r):                       # every (protocol, model) the row's family could use (incl. silently lost ones)
        rungs = next((x[1:] for x in LADDER_CONTRASTS + LADDER_DESCRIPTIVE if x[0] == r.get("contrast")), ())
        return [(RUNGS[g], m) for g in rungs for m in fam_members.get(r.get("family"), [])]
    per_view = {}
    for view in EXT_VIEWS:
        conf, desc = [], []
        for outcome, res, meta in [("february_novel_macro_f1", feb_res, feb_meta)] + [
                (f"{c}_auroc", ext[(view, c)]["res"], ext[(view, c)]["meta"]) for c in CORPORA]:
            for key, mt in meta.items():
                row = dict(outcome=outcome, view="flow" if outcome.startswith("february") else view, **mt,
                           **dict(res.get(key, dict(error="runs missing"))))
                row["rope_verdict"] = verdict_two_sided(*(row.get("ci") or (None, None)))
                (conf if mt["confirmatory"] else desc).append(row)
            if not meta:
                for fam in FAMILIES:
                    for name, _, _ in LADDER_CONTRASTS:
                        conf.append(dict(outcome=outcome, view=view, contrast=name, family=fam, error="runs missing",
                                         confirmatory=True))
        hp = holm([r.get("p_two_sided_zero") for r in conf])
        for r, h in zip(conf, hp):
            r["holm_p"] = h
            r["direction"] = None if h is None or h >= ALPHA else ("+" if r["estimate"] > 0 else "-")
            ladder_verdict(r, h)
        for r in desc:
            ladder_verdict(r, r.get("p_two_sided_zero"), adjusted=False)
        feb_rows = [r for r in conf if r["outcome"].startswith("february")]
        ext_rows = [r for r in conf if not r["outcome"].startswith("february")]
        mde = dict(february_novel_macro_f1=attach_mde(feb_rows, len(conf), bootstrap=True),
                   external_auroc=attach_mde(ext_rows, len(conf)))
        flag_not_reportable(conf + desc, pairs, fidx, ("verdict",))
        per_view[view] = dict(conf=conf, desc=desc, mde=mde)
    # ---- Amendment 2.2: flag every contrast whose verdict differs between the two views
    comp = []
    for kind in ("conf", "desc"):
        dist = {(r["outcome"], r.get("family"), r.get("contrast")): r for r in per_view["distinct"][kind]}
        for r in per_view["flow"][kind]:
            d = dist.get((r["outcome"], r.get("family"), r.get("contrast")), {})
            e1, e2 = r.get("estimate"), d.get("estimate")
            differs = r.get("verdict") != d.get("verdict")
            sign_differs = None if e1 is None or e2 is None else bool(np.sign(e1) != np.sign(e2))
            r["verdict_distinct_view"], r["view_verdict_differs"] = d.get("verdict"), differs
            d["verdict_flow_view"], d["view_verdict_differs"] = r.get("verdict"), differs
            comp.append(dict(outcome=r["outcome"], family=r.get("family"), contrast=r.get("contrast"),
                             confirmatory=kind == "conf", verdict_flow=r.get("verdict"),
                             verdict_distinct=d.get("verdict"), estimate_flow=e1, estimate_distinct=e2,
                             ci_flow=r.get("ci"), ci_distinct=d.get("ci"), holm_p_flow=r.get("holm_p"),
                             holm_p_distinct=d.get("holm_p"), inverted_arms_flow=r.get("inverted_arms"),
                             inverted_arms_distinct=d.get("inverted_arms"), verdict_differs=differs,
                             estimate_sign_differs=sign_differs,
                             flag="VIEW-DEPENDENT CONCLUSION" if differs else None))
    out.update(confirmatory=per_view["flow"]["conf"], descriptive=per_view["flow"]["desc"],
               confirmatory_distinct=per_view["distinct"]["conf"], descriptive_distinct=per_view["distinct"]["desc"],
               view_comparison=dict(
                   rows=comp, n_differ=sum(1 for x in comp if x["verdict_differs"]),
                   n_differ_confirmatory=sum(1 for x in comp if x["verdict_differs"] and x["confirmatory"]),
                   rule="Amendment 2.2: the per-flow view (corpus-wide AUROC over all flows) is PRIMARY; the "
                        "distinct-vector view (each (family, vector) pair once) is a pre-specified sensitivity; any "
                        "contrast whose governing verdict differs between the views is flagged "
                        "'VIEW-DEPENDENT CONCLUSION' (February rows are identical in both views and can differ only "
                        "through Holm)"),
               verdict_counts={k: verdict_counts(per_view[v][kk]) for k, v, kk in (
                   ("confirmatory", "flow", "conf"), ("confirmatory_distinct", "distinct", "conf"),
                   ("descriptive", "flow", "desc"), ("descriptive_distinct", "distinct", "desc"))},
               mde_summary={v: per_view[v]["mde"] for v in EXT_VIEWS},
               external_balanced_accuracy_supplementary=supp, levels=levels, levels_distinct=levels_distinct,
               levels_note="per-rung family mean over the models present at every rung (L0, L1, L2, ctrl2, ctrl5); "
                           "same bootstrap draws as the contrasts; for the ladder figure (descriptive). External AUROC "
                           "levels: ci = seed t-interval, with |AUROC - 0.5| and the 'inverted' flag (audit M1); "
                           "levels_distinct = the same on the distinct-vector view",
               verdict_rule="verdict_precedence(two_sided=True): better (rung a > rung b: Holm-adjusted two-sided "
                            "p < 0.05 and estimate > 0) > worse (same, estimate < 0) > equivalent (95% interval "
                            "inside +-0.02) > inconclusive; external AUROC rows: a contrast with a sub-chance arm "
                            f"(family-mean AUROC < 0.5 with t-interval upper bound < 0.5) is labelled "
                            f"'{INVERTED_LABEL}' and never 'better' (verdict_statistical keeps the plain verdict)",
               note="contrast = family mean over models of [rung a - rung b] (e.g. L0-L1 = with TTL minus without); "
                    "two-sided test of zero, Holm over the 12 confirmatory contrasts at alpha = 0.05; external AUROC "
                    "verdict basis = seed t-interval (df = n_seeds - 1), the seeds-only bootstrap is secondary "
                    "(ci_bootstrap_seeds); see LIMITATION")
    return out


def _mundlak_family_code(m):
    return 0 if (m in DL_FAMILY or m in PARENT) else (1 if m in TREE_FAMILY else 2)


def _association(ctx, seeds, models, covariate=True):
    """s5 Mundlak association, architecture as the unit, predictor = in-period group-Shapley share of TTL +
    single-feature separators (Amendment 1), covariate = in-period macro-F1 (P6 class set). covariate=False: the
    pre-specified sensitivity without the covariate (same permutations, same inference)."""
    R = ctx.runs
    runs = {(m, s): r for m in models for s in R.sched_seeds("clean_temporal", m, seeds)
            if (r := R.get("clean_temporal", m, s)) is not None}
    if not runs:
        return dict(error="no clean_temporal runs available")
    names = next(iter(runs.values()))["data"]["classes"]
    feb_sets = [cm.sum(1) for r in runs.values() if (cm := _cm_view(r, "all")) is not None]
    inp_sets = [cm.sum(1) for r in runs.values() if (cm := _cm_view(r, "all", "inperiod")) is not None]
    if not feb_sets or not inp_sets:
        return dict(error="no multi-class clean_temporal result available")
    feb_cls, _ = fixed_class_set(feb_sets)
    inp_cls, _ = fixed_class_set(inp_sets)

    def share(r):
        a = (r["metrics"].get("attribution") or {})
        if not a or "error" in a:
            return None
        sm, groups = a.get("share_attack_mean") or {}, a.get("groups") or {}
        if any(g in groups and sm.get(g) is None for g in SHORTCUT_GROUPS):
            return None
        return float(sum(sm.get(g, 0.0) for g in SHORTCUT_GROUPS if g in groups))

    def outcome(r, o):
        if o == "february_novel_macro_f1":
            cm = _cm_view(r, "all")
            return None if cm is None else float(macro_f1(cm, feb_cls))
        if o.endswith("_auroc_distinct"):             # Amendment 2.2 sensitivity
            return external_auroc(r, o[:-len("_auroc_distinct")], "distinct")
        return external_auroc(r, o[:-len("_auroc")], "flow")

    res = dict(predictor=f"group-Shapley share of {' + '.join(SHORTCUT_GROUPS)} on P(attack), in-period flows",
               covariate="in-period macro-F1 (fixed class set)", outcome_class_sets=dict(
                   february=[names[c] for c in feb_cls], in_period=[names[c] for c in inp_cls]))
    gs = {}                                                  # per-model mean group shares (attribution figure)
    for m in models:
        per = [(s, a) for s in seeds if (r := runs.get((m, s))) is not None
               and (a := (r["metrics"].get("attribution") or {})) and "error" not in a and a.get("share_attack_mean")]
        if per:
            groups = sorted(set().union(*(a["share_attack_mean"] for _, a in per)))
            gs[m] = dict(seeds=[s for s, _ in per], n_seeds=len(per),
                         groups={g: sorted(set().union(*((a.get("groups") or {}).get(g, []) for _, a in per)))
                                 for g in groups},
                         mean={g: float(np.mean([a["share_attack_mean"].get(g, 0.0) or 0.0 for _, a in per]))
                               for g in groups},
                         sd={g: float(np.std([a["share_attack_mean"].get(g, 0.0) or 0.0 for _, a in per], ddof=1))
                             if len(per) > 1 else None for g in groups})
    res["group_shares"] = gs
    res["group_shares_note"] = ("mean over seeds of share_attack_mean (group-Shapley share of |attribution| on "
                                "P(attack), in-period flows); descriptive")
    for o in ASSOC_OUTCOMES:
        rows, dropped = [], {}
        for m in models:
            vals = []
            for s in seeds:
                r = runs.get((m, s))
                cmi = None if r is None else _cm_view(r, "all", "inperiod")
                v = None if r is None or cmi is None else (share(r), outcome(r, o), float(macro_f1(cmi, inp_cls)))
                if v is None or None in v:
                    break
                vals.append(v)
            if len(vals) == len(seeds):
                rows.append((m, np.array(vals)))
            else:
                dropped[m] = "incomplete seeds or missing attribution/outcome"
        entry = dict(models_used=[m for m, _ in rows], models_dropped=dropped, seeds=list(seeds),
                     per_model_means={m: dict(share=float(v[:, 0].mean()), outcome=float(v[:, 1].mean()),
                                              covariate=float(v[:, 2].mean()), family_code=_mundlak_family_code(m),
                                              n_seeds=int(len(v))) for m, v in rows})
        fam = np.array([_mundlak_family_code(m) for m, _ in rows])
        if len(rows) >= 3 and len(seeds) >= 1:
            share_ = np.array([v[:, 0] for _, v in rows])
            y_ = np.array([v[:, 1] for _, v in rows])
            cov_ = np.array([v[:, 2] for _, v in rows])
            parents = np.array([PARENT.get(m, m) for m, _ in rows])
            entry.update(mundlak_test(share_, y_, cov_, fam, parents, ctx.n_perm, RNG_ROOT + 51, covariate))
            if covariate:
                entry["mixedlm"] = _mixedlm(share_, y_, cov_, fam, parents)
            entry["family_codes"] = {"0": "DL", "1": "trees", "2": "other (LR, shallow tree)"}
        else:
            entry["error"] = "fewer than 3 architectures with complete data"
        res[o] = entry
    return res


def sign_rule(ladder_estimate, ladder_holm_p, slope_ci, alpha=ALPHA):
    """Reviewer M3: the MECHANICAL RQ3 'agree in sign' rule. agree_in_sign is True iff
      (a) the Holm-adjusted ladder contrast excludes 0 (holm p < alpha, two-sided), with sign s_L = sign(estimate), and
      (b) the between-model Mundlak slope's 95% interval excludes 0 (lower > 0 or upper < 0), with sign s_B, and
      (c) s_L == s_B.
    Returns dict(agree_in_sign, ladder_excludes_0, ladder_sign, slope_excludes_0, slope_sign); missing inputs -> False
    (a conclusion is never drawn from missing evidence)."""
    lad_ok = (ladder_holm_p is not None and ladder_estimate is not None and ladder_holm_p < alpha
              and ladder_estimate != 0)
    s_l = None if not lad_ok else ("+" if ladder_estimate > 0 else "-")
    lo, hi = (slope_ci or (None, None))[:2] if slope_ci else (None, None)
    slope_ok = lo is not None and hi is not None and (lo > 0 or hi < 0)
    s_b = None if not slope_ok else ("+" if lo > 0 else "-")
    return dict(agree_in_sign=bool(lad_ok and slope_ok and s_l == s_b), ladder_excludes_0=bool(lad_ok),
                ladder_sign=s_l, slope_excludes_0=bool(slope_ok), slope_sign=s_b)


def _sign_rows(conf_rows, assoc, distinct=False):
    rows = []
    for r in conf_rows:
        o = r["outcome"]
        ao = o + "_distinct" if (distinct and not o.startswith("february")) else o
        a = (assoc or {}).get(ao) or {}
        sr = sign_rule(r.get("estimate"), r.get("holm_p"), a.get("between_ci"))
        d = r.get("direction")
        if r.get("verdict") == NOT_REPORTABLE:
            concl = "NOT REPORTABLE (a run failed to load)"
        elif r.get("verdict") == INVERTED_LABEL:
            concl = ("inverted ranking: an arm's external AUROC is below chance (|AUROC - 0.5| reported); no transfer "
                     "conclusion is drawn")
        elif sr["agree_in_sign"]:
            better_worse = "better" if sr["ladder_sign"] == "+" else "worse"
            concl = (f"reliance on the removed group is associated with {better_worse} {o} (ladder and association "
                     "agree in sign)")
        elif not sr["ladder_excludes_0"]:
            concl = ("no directional conclusion (ladder contrast equivalent within the ROPE)"
                     if r.get("verdict") == "equivalent" else "inconclusive (ladder contrast not Holm-significant)")
        elif a.get("between_ci") is None:
            concl = "inconclusive (between-slope interval not available)"
        elif not sr["slope_excludes_0"]:
            concl = "inconclusive (between-slope 95% interval includes 0)"
        else:
            concl = "inconclusive (ladder and association disagree in sign)"
        rows.append(dict(outcome=o, view=r.get("view"), family=r.get("family"), contrast=r.get("contrast"),
                         ladder_estimate=r.get("estimate"), ladder_ci=r.get("ci"), ladder_holm_p=r.get("holm_p"),
                         ladder_direction=d, ladder_verdict=r.get("verdict"), association_outcome=ao,
                         association_between_slope=a.get("between"), association_between_ci=a.get("between_ci"),
                         association_between_ci_df=a.get("between_ci_df"),
                         association_p_permutation=a.get("p_permutation_between"),
                         association_sign=sr["slope_sign"], **sr, conclusion=concl))
    return rows


def _sign_agreement(ladder, assoc):
    rows = _sign_rows(ladder.get("confirmatory", []), assoc)
    rows_d = _sign_rows(ladder.get("confirmatory_distinct", []), assoc, distinct=True)
    dmap = {(x["outcome"], x["family"], x["contrast"]): x for x in rows_d}
    for x in rows:
        y = dmap.get((x["outcome"], x["family"], x["contrast"]), {})
        x["agree_in_sign_distinct_view"] = y.get("agree_in_sign")
        x["view_conclusion_differs"] = y.get("conclusion") != x["conclusion"]
        y["view_conclusion_differs"] = x["view_conclusion_differs"]
    return dict(rule="s5 + reviewer M3 (mechanical): agree_in_sign = the Holm-adjusted ladder contrast excludes 0 "
                     "(two-sided, alpha 0.05) AND the between-model Mundlak slope's 95% interval (inversion of the "
                     "pre-registered within-family permutation test, so it excludes 0 exactly when the permutation "
                     "p < 0.05) excludes 0, with the same sign; an RQ3 conclusion in either direction "
                     "requires agree_in_sign, otherwise 'inconclusive'. rows = per-flow view (primary); rows_distinct "
                     "= distinct-vector view (Amendment 2.2); view_conclusion_differs flags a view-dependent "
                     "conclusion",
                rows=rows, rows_distinct=rows_d,
                n_agree=sum(1 for x in rows if x["agree_in_sign"]),
                n_agree_distinct=sum(1 for x in rows_d if x["agree_in_sign"]),
                n_view_conclusion_differs=sum(1 for x in rows if x["view_conclusion_differs"]))


def _ext_rule_value(run, corpus, view, rule, key):
    e = (((run or {}).get("metrics") or {}).get("external") or {}).get(corpus) or {}
    if view == "distinct":
        e = e.get("distinct") or {}
    v = ((e.get("rules") or {}).get(rule) or {}).get(key)
    return None if v is None else float(v)


def _external_transfer(ctx, seeds, models):
    """Per-model external transfer on both views (Amendment 2.2; audit B1, B2, M1; descriptive): per (corpus, view,
    rung, model) the mean AUROC with its seed t-interval, |AUROC - 0.5|, the inverted flag and the benign FPR at the
    frozen max-BA threshold; per-model ladder contrasts L0-L1 and L1-L2 with seed t-intervals (unadjusted, two-sided),
    the governing-rule verdict (inversion override), and a flag where the verdict differs between the views."""
    R = ctx.runs
    levels, contrasts = [], []
    for corpus in CORPORA:
        for view in EXT_VIEWS:
            per = {}
            for rung, p in RUNGS.items():
                for m in models:
                    v, fpr = {}, {}
                    for s in R.sched_seeds(p, m, seeds):
                        run = R.get(p, m, s)
                        a = external_auroc(run, corpus, view)
                        if a is None:
                            continue
                        v[s] = a
                        f = _ext_rule_value(run, corpus, view, "max_ba", "benign_fpr")
                        if f is not None:
                            fpr[s] = f
                    if not v:
                        continue
                    per[(rung, m)] = v
                    ss = sorted(v)
                    inv = inversion([v[s] for s in ss])
                    levels.append(dict(corpus=corpus, view=view, rung=rung, protocol=p, model=m, seeds=ss,
                                       n_seeds=len(ss), per_seed=[v[s] for s in ss], auroc=inv["auroc"],
                                       ci=inv["ci_t"], abs_auroc_minus_half=inv["abs_auroc_minus_half"],
                                       inverted=inv["inverted"],
                                       benign_fpr_max_ba=float(np.mean(list(fpr.values()))) if fpr else None,
                                       reportable=len(ss) >= MIN_REPORT_SEEDS))
            for m in models:
                for name, a, b in LADDER_CONTRASTS:
                    if (a, m) not in per or (b, m) not in per:
                        continue
                    common = sorted(set(per[(a, m)]) & set(per[(b, m)]))
                    t = seed_t_test([per[(a, m)][s] - per[(b, m)][s] for s in common])
                    row = dict(corpus=corpus, view=view, model=m, contrast=name, seeds=common, n_seeds=len(common),
                               estimate=t.get("estimate"), ci=t.get("ci"), p_two_sided_zero=t.get("p_two_sided_zero"),
                               se=t.get("se"), df=t.get("df"), reportable=len(common) >= MIN_REPORT_SEEDS,
                               inverted_arms=[g for g in (a, b)
                                              if inversion([per[(g, m)][s] for s in common])["inverted"]])
                    ladder_verdict(row, row["p_two_sided_zero"], adjusted=False)
                    contrasts.append(row)
    dmap = {(r["corpus"], r["model"], r["contrast"]): r for r in contrasts if r["view"] == "distinct"}
    for r in contrasts:
        if r["view"] != "flow":
            continue
        d = dmap.get((r["corpus"], r["model"], r["contrast"]), {})
        r["verdict_distinct_view"] = d.get("verdict")
        r["view_verdict_differs"] = d.get("verdict") != r.get("verdict")
        if d:
            d["verdict_flow_view"], d["view_verdict_differs"] = r.get("verdict"), r["view_verdict_differs"]
    fidx = _failure_index(R, ctx.blocks)
    flag_not_reportable(levels, lambda r: [(r["protocol"], r["model"])], fidx, ())
    flag_not_reportable(contrasts, lambda r: [(RUNGS[g], r["model"]) for g in
                                              next(x[1:] for x in LADDER_CONTRASTS if x[0] == r["contrast"])], fidx)
    flow = [r for r in contrasts if r["view"] == "flow"]
    return dict(levels=levels, contrasts=contrasts,
                verdict_counts=dict(flow=verdict_counts(flow),
                                    distinct=verdict_counts([r for r in contrasts if r["view"] == "distinct"])),
                n_inverted_levels=dict(flow=sum(1 for r in levels if r["view"] == "flow" and r["inverted"]),
                                       distinct=sum(1 for r in levels if r["view"] == "distinct" and r["inverted"])),
                n_view_verdict_differs=sum(1 for r in flow if r.get("view_verdict_differs")),
                note="descriptive per-model table; AUROC intervals and contrasts are seed t-intervals (df = n - 1, "
                     "unadjusted); 'inverted' = mean AUROC < 0.5 with t-interval upper bound < 0.5; a contrast with an "
                     f"inverted arm is labelled '{INVERTED_LABEL}'; benign FPR at the validation-frozen max-BA "
                     "threshold (flow view: share of benign flows; distinct view: share of distinct benign vectors)")


def _negctl(ctx, seeds):
    R, out = ctx.runs, {}
    for m in NEGCTL_MODELS:
        v = {}
        for s in R.sched_seeds(NEGCTL_PROTOCOL, m, seeds):
            r = R.get(NEGCTL_PROTOCOL, m, s)
            a = None if r is None else (r["metrics"].get("attribution") or {})
            if a and "error" not in a and (a.get("share_attack_mean") or {}).get("negctl") is not None:
                v[s] = float(a["share_attack_mean"]["negctl"])
        if v:
            out[m] = dict(per_seed=v, mean=float(np.mean(list(v.values()))), max=float(max(v.values())),
                          passes=bool(np.mean(list(v.values())) < 0.02), all_seeds_below=bool(max(v.values()) < 0.02))
    return dict(rule="s5: share of the permuted MIN_TTL copy must be < 0.02 (mean over seeds)", models=out)


def family_rq3(ctx):
    R, seeds = ctx.runs, list(ctx.seeds5)
    lad_models = DL_FAMILY + TREE_FAMILY
    for p in RUNGS.values():
        for m in lad_models:
            for s in R.sched_seeds(p, m, seeds):
                R.get(p, m, s)
    for m in MUNDLAK_PRIMARY + ABLATIONS + PAPER13:
        for s in R.sched_seeds("clean_temporal", m, seeds):
            R.get("clean_temporal", m, s)
    for m in NEGCTL_MODELS:
        for s in R.sched_seeds(NEGCTL_PROTOCOL, m, seeds):
            R.get(NEGCTL_PROTOCOL, m, s)
    out = dict(family="rq3", title="F-RQ3: artifact reliance and shift (pre-specified RE-TEST)")
    _section(out, "ladder", _ladder, ctx, seeds, lad_models)
    _section(out, "external_transfer", _external_transfer, ctx, seeds,
             lad_models + ["logistic_regression", "shallow_tree"])
    _section(out, "association_primary", _association, ctx, seeds, MUNDLAK_PRIMARY)
    _section(out, "association_with_components", _association, ctx, seeds, MUNDLAK_PRIMARY + ABLATIONS + PAPER13)
    _section(out, "sign_agreement", _sign_agreement, out.get("ladder") or {}, out.get("association_primary") or {})
    _section(out, "negative_control", _negctl, ctx, seeds)
    out["audit_float16"] = _audit_summary(ctx.blocks)
    _section(out, "sensitivity_no_covariate", _rq3_no_covariate, ctx, seeds, out.get("ladder") or {})
    return out


def _rq3_no_covariate(ctx, seeds, ladder):
    """Pre-specified sensitivity (method section; supplement S-stats): the primary association re-fitted WITHOUT the
    in-period macro-F1 covariate (same model set, permutations, interval inversion) and the same sign rule applied to
    the unchanged ladder contrasts. The per-outcome conclusion is derived by paper/scripts/make_results_macros.py
    with the same function for both fits."""
    assoc = _association(ctx, seeds, MUNDLAK_PRIMARY, covariate=False)
    assoc.pop("group_shares", None)                  # identical to association_primary (no covariate involved)
    assoc.pop("group_shares_note", None)
    assoc["covariate"] = None
    return dict(note="SENSITIVITY (not confirmatory): association without the in-period covariate",
                association=assoc, sign_agreement=_sign_agreement(ladder, assoc))


# ----------------------------------------------------------------------------------------------- coverage
ORDER_PROTOCOL = "temporal_order_r1"
ORDER_MODELS = ["cnn_lstm_du2023", "cnn_lstm_du2023__convonly", "cnn_lstm_blocks_halbouni2022",
                "cnn_lstm_blocks_halbouni2022__convonly"]
ALL46_MODELS = ["tree_cnn_arya2025", "xgboost", "cnn_lstm_du2023", "dlnid_fu2022"]


def family_sens(ctx):
    """s9 / Amendment 3.4 DESCRIPTIVE sensitivities on clean_temporal (seeds 0-4): one fixed random feature order
    (temporal_order_r1) and all 46 features without the tree-based selection (clean_temporal_all46). Per model and
    seed: February-novel macro-F1 (adjusted rule, fixed class set, metrics.json confusion) of the sensitivity run minus
    the same model and seed on clean_temporal; mean, SD, t-interval over seeds (descriptive, no test). Feature order:
    also each hybrid minus its conv-only component under both orders and whether its sign changes."""
    R, seeds = ctx.runs, list(ctx.seeds5)
    out = dict(family="sens", title="Descriptive sensitivities: feature order and all 46 features (clean_temporal)")
    spec = {"feature_order": (ORDER_PROTOCOL, ORDER_MODELS), "all46": (ALL46, ALL46_MODELS)}
    cells = []
    for key, (p, models) in spec.items():
        for m in models:
            for s in R.sched_seeds(p, m, seeds):
                cells.append((p, m, s))
                R.get(p, m, s)
                R.get("clean_temporal", m, s)
    runs = {}
    for (p, m, s) in cells:
        for q in (p, "clean_temporal"):
            r = R.get(q, m, s)
            if r is not None:
                runs[(q, m, s)] = r
    sets = [cm.sum(1) for r in runs.values() if (cm := _cm_view(r, "all")) is not None]
    if not sets:
        out["error"] = "no sensitivity run available"
        return out
    classes, excluded = fixed_class_set(sets)
    names = next(iter(runs.values()))["data"]["classes"]
    out["class_set"] = dict(classes=classes, names=[names[c] for c in classes], excluded=[names[c] for c in excluded],
                            rule=f">= {MIN_SUPPORT} flows in every February-novel set compared")
    out["metric"] = "February-novel macro-F1, adjusted rule, fixed class set (metrics.json test.adj confusion)"

    def mf(p, m, s):
        r = runs.get((p, m, s))
        cm = None if r is None else _cm_view(r, "all")
        return None if cm is None else float(macro_f1(cm, classes))

    def paired(p, m):
        ss = [s for s in seeds if mf(p, m, s) is not None and mf("clean_temporal", m, s) is not None]
        d = [mf(p, m, s) - mf("clean_temporal", m, s) for s in ss]
        if not d:
            return dict(error="runs missing", seeds=[])
        return dict(seeds=ss, n_seeds=len(ss), sensitivity=[mf(p, m, s) for s in ss],
                    clean_temporal=[mf("clean_temporal", m, s) for s in ss], diff_per_seed=d,
                    mean_diff=float(np.mean(d)), sd_diff=float(np.std(d, ddof=1)) if len(d) > 1 else None,
                    t_interval=t_interval(d), min_diff=float(min(d)), max_diff=float(max(d)),
                    reportable=len(ss) >= MIN_REPORT_SEEDS)
    fo = dict(protocol=ORDER_PROTOCOL, models={m: paired(ORDER_PROTOCOL, m) for m in ORDER_MODELS})
    hyb = {}
    sign = lambda x: None if x is None else ("+" if x > 0 else "-" if x < 0 else "0")
    for h in ("cnn_lstm_du2023", "cnn_lstm_blocks_halbouni2022"):
        c = f"{h}__convonly"
        e = {}
        for p in ("clean_temporal", ORDER_PROTOCOL):
            ss = [s for s in seeds if mf(p, h, s) is not None and mf(p, c, s) is not None]
            d = [mf(p, h, s) - mf(p, c, s) for s in ss]
            e[p] = dict(seeds=ss, mean=float(np.mean(d)) if d else None, per_seed=d)
        a, b = e["clean_temporal"]["mean"], e[ORDER_PROTOCOL]["mean"]
        hyb[h] = dict(component=c, hybrid_minus_component=e, sign_clean=sign(a), sign_order=sign(b),
                      sign_changes=None if None in (a, b) else sign(a) != sign(b))
    fo["hybrid_minus_convonly"] = hyb
    fo["n_hybrids_sign_changes"] = sum(1 for v in hyb.values() if v["sign_changes"])
    fo["n_hybrids"] = len(hyb)
    out["feature_order"] = fo
    role = {m: "sensitivity (tree-based selection removed)" for m in ALL46_MODELS}
    role["tree_cnn_arya2025"] = ("[16]'s matched component (the same CNN on all 46 features, prereg s3): its all-46 "
                                 "minus clean_temporal difference is component minus hybrid (the F-RQ2 contrast with "
                                 "the opposite sign, here from metrics.json on seeds 0-4)")
    out["all46"] = dict(protocol=ALL46, models={m: dict(role=role[m], **paired(ALL46, m)) for m in ALL46_MODELS
                                                if R.sched_seeds(ALL46, m, seeds)})
    return out


def family_coverage(ctx):
    """Every cell of the Amendment-3 run matrix (plan_cells): found / missing / stale, per stage x tier and per
    protocol. Tier-3 and Stage B2 cells are optional; Stage C hybrid cells appear once the best hybrid is recorded."""
    R = ctx.runs
    out = dict(family="coverage", title="Coverage of the Amendment-3 run matrix", plan_source=PLAN_SOURCE,
               best_hybrid=R.best_hybrid or "not chosen yet (experiments/plans/stageC_best_hybrid.json absent): the "
                                            "CIC best-hybrid cells (35) are not listed")
    if R.schedule is None:
        out["error"] = "no run matrix (schedule) given"
        return out
    if R.match_seeds:
        cells = list(R.schedule.items())
    else:                                   # audit runs with overridden seeds: every scheduled (protocol, model, tag)
        cells = [((p, m, s, t), min(es, key=lambda e: e["tier"])) for (p, m, t), es in R._pm.items()
                 for s in ctx.seeds10]
    cells.sort(key=lambda kv: (kv[1]["stage"], kv[1]["tier"], kv[0][0], kv[0][1], kv[0][2], kv[0][3] or ""))
    by_tier = defaultdict(lambda: dict(planned=0, found=0, missing=0, stale=0, without_outputs=0, optional=False))
    by_prot = defaultdict(lambda: dict(planned=0, found=0, missing=0, stale=0))
    for (p, m, s, t), e in cells:
        r = R.get(p, m, s, tag=t)
        cell = (p, m, int(s), t if t is not None else R.tag)
        st = "found" if r is not None else ("stale" if cell in R.stale else "missing")
        k = f"stage {e['stage']} tier {e['tier']}"
        by_tier[k]["optional"] = bool(e["optional"])
        for d in (by_tier[k], by_prot[(p + (f"@{t}" if t else ""), k)]):
            d["planned"] += 1
            d[st] += 1
        if r is not None and R.outputs_path(p, m, s, t) is None:
            by_tier[k]["without_outputs"] += 1
    out["by_stage_tier"] = dict(sorted(by_tier.items()))
    out["by_protocol"] = [dict(protocol=p, stage_tier=k, **v) for (p, k), v in sorted(by_prot.items(),
                                                                                       key=lambda kv: (kv[0][1], kv[0][0]))]
    tot = lambda key, opt: sum(v[key] for v in by_tier.values() if v["optional"] == opt)
    out["summary"] = dict(required_planned=tot("planned", False), required_found=tot("found", False),
                          required_missing=tot("missing", False), required_stale=tot("stale", False),
                          optional_planned=tot("planned", True), optional_found=tot("found", True),
                          optional_missing=tot("missing", True), optional_stale=tot("stale", True))
    out["note"] = ("required = Stage B tiers 1-2 and Stage C; optional = Stage B tier 3 (descriptive sensitivities) and "
                   "Stage B2 (as-practised). A missing optional cell is reported as not run; it never breaks an "
                   "analysis. The cell lists are under inputs.missing / inputs.missing_optional.")
    return out


# ======================================================================================== 9. reports
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _f(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        return f"{float(x):+.{nd}f}" if nd < 0 else f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def _ci(c, nd=4):
    return "-" if not c or c[0] is None else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def _p(p):
    return "-" if p is None else (f"{p:.1e}" if p < 1e-3 else f"{p:.4f}")


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join("-" if c is None else str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _md_inputs(res):
    inp = res.get("inputs", {})
    L = ["## Inputs", f"- runs requested {inp.get('n_requested')}, found {inp.get('n_found')}, **missing "
                      f"{inp.get('n_missing')}** (optional missing {inp.get('n_missing_optional')}), stale "
                      f"{inp.get('n_stale')}, without outputs.npz {inp.get('n_without_outputs')}, look-ups of cells "
                      f"the plan does not schedule {inp.get('n_not_scheduled')}."]
    pl = inp.get("plan") or {}
    if pl:
        L.append(f"- run matrix: {pl.get('source')}; CIC best hybrid: {pl.get('best_hybrid') or 'not chosen yet'}; "
                 f"{pl.get('note')}.")
    for key, title in (("missing_by_tier", "required missing by stage/tier"),
                       ("missing_optional_by_tier", "optional missing (not run) by stage/tier")):
        if inp.get(key):
            L.append(f"- {title}: " + ", ".join(f"{k}: {v}" for k, v in inp[key].items()))
    for title, key in (("Missing cells (protocol/model: seeds)", "missing"),
                       ("Missing optional cells (tier 3 / Stage B2: not run)", "missing_optional"),
                       ("Look-ups of cells the plan does not schedule (by design; never counted as missing)",
                        "not_scheduled"),
                       ("Runs without outputs.npz", "without_outputs")):
        d = inp.get(key) or {}
        if d:
            L.append(f"\n### {title}")
            items = list(d.items())
            L += [f"- {k}: {v}" for k, v in items[:80]]
            if len(items) > 80:
                L.append(f"- ... {len(items) - 80} more (see JSON)")
    st = inp.get("stale") or {}
    if st:
        L.append("\n### Stale runs (excluded)")
        items = list(st.items())
        L += [f"- {k}: {v}" for k, v in items[:40]]
        if len(items) > 40:
            L.append(f"- ... {len(items) - 40} more (see JSON)")
    return L


def _md_errors(obj, path=""):
    L = []
    if isinstance(obj, dict):
        if "section_error" in obj:
            L.append(f"- **SECTION ERROR in {path}**: {obj['section_error']}")
        for k, v in obj.items():
            if k != "traceback":
                L += _md_errors(v, f"{path}/{k}")
    return L


def _md_rq1(res):
    L = [f"Note: {res['note']}", ""] if res.get("note") else []
    c = res.get("class_set")
    if c:
        L.append(f"Fixed class set: {', '.join(c['names'])}; excluded: {', '.join(c['excluded']) or 'none'}.")
    cf = res.get("confirmatory") or {}
    conf = cf.get("tests") or []
    if conf:
        L += ["", "## Confirmatory: 5 pitfalls x 2 families (one-sided H0: price <= +0.02, Holm)", "",
              _table(["family", "pitfall", "design", "price", "95% CI (N-B)", "p (H0 <= +0.02)", "Holm p",
                      "P(price > +0.02) BCTT", "seeds", "models", "decision", "ROPE verdict", "VERDICT (governing)",
                      "MDE 80% (unadj. / Holm 1st step)"],
                     [[t["family"], t["pitfall"] + (" (lower bound)" if t["pitfall"] == "P4" else ""), t["design"],
                       _f(t.get("estimate")), _ci(t.get("ci")), _p(t.get("p_one_sided_margin")), _p(t.get("holm_p")),
                       _f(t.get("bctt_posterior_gt_margin"), 3), len(t.get("seeds", [])),
                       f"{len(t.get('models_used', []))}/{len(t.get('models_used', [])) + len(t.get('models_missing', []))}",
                       t.get("decision") or t.get("error"), t.get("rope_verdict"), t.get("verdict"), _mde(t)]
                      for t in conf])]
        L += _md_counts(cf.get("verdict_counts"), "confirmatory") + [f"- verdict rule: {cf.get('verdict_rule')}"]
        L += _md_mde_summary(cf.get("mde_summary"))
    sec = (res.get("secondary") or {}).get("tests") or []
    if sec:
        L += ["", "## Secondary / descriptive", "",
              _table(["family", "test", "estimate", "95% CI", "p two-sided", "seeds", "ROPE verdict"],
                     [[t["family"], t["test"], _f(t.get("estimate")), _ci(t.get("ci")), _p(t.get("p_two_sided_zero")),
                       len(t.get("seeds", [])), t.get("rope_verdict") or t.get("error")] for t in sec])]
    fx = (res.get("factorial") or {}).get("shapley") or {}
    rows = []
    for k, a in fx.items():
        q = a.get("quantities") or {}
        if not q:
            rows.append([k.replace("|", " / "), a.get("error"), "", "", "", "", "", ""])
            continue
        rows.append([k.replace("|", " / "), _f(q["total_all_minus_clean"]["estimate"])] +
                    [f"{_f(q[f'phi_{p}']['estimate'])} {_ci(q[f'phi_{p}']['ci_seed_bootstrap'])}" for p in PLAYERS] +
                    [f"{_f(q['additivity']['estimate'])} {_ci(q['additivity']['ci_nadeau_bengio'])}",
                     a.get("additivity_verdict")])
    if rows:
        L += ["", "## Factorial: exact Shapley decomposition of ALL_LEAKY - clean", "",
              "Shapley values with seed-bootstrap 95% intervals; additivity contrast with the Nadeau-Bengio interval.",
              "", _table(["model / view", "ALL_LEAKY - clean"] + [f"phi {p}" for p in PLAYERS] +
                         ["additivity", "verdict"], rows)]
    dl = (res.get("factorial") or {}).get("dl_additivity") or {}
    if dl:
        L += ["", "## Deep models: additivity contrast only", "",
              _table(["model", "additivity", "95% CI (N-B)", "seeds", "verdict"],
                     [[m, _f(r.get("estimate")), _ci(r.get("ci")), len(r.get("seeds", [])), r.get("additivity_verdict")]
                      for m, r in dl.items()])]
    if (res.get("as_practised") or {}).get("status", "ok") != "ok":
        L += ["", f"As-practised sensitivity: {res['as_practised']['status']}."]
    asp = (res.get("as_practised") or {}).get("tests") or []
    if asp:
        L += ["", "## As-practised sensitivity (pitfall arms re-tuned; fixed-config prices are lower bounds)", "",
              _table(["model", "pitfall", "price (re-tuned)", "95% CI", "fixed-config price", "seeds"],
                     [[t["model"], t["pitfall"], _f(t.get("estimate")), _ci(t.get("ci")),
                       _f(t.get("fixed_config_estimate")), len(t.get("seeds", []))] for t in asp])]
    exc = {k: v for k, v in (res.get("excluded_classes") or {}).items() if k.split("/")[0].endswith("clean_random")}
    rows = [[k.split("/", 1)[1], cls] + _cp_cells(x) for k, rep in exc.items()
            if isinstance(rep, dict) and "section_error" not in rep for cls, x in rep.items()]
    if rows:
        L += ["", "## Excluded classes on clean_random: recall with exact Clopper-Pearson 95% intervals PER SEED "
                  "(seeds not pooled; per-seed values and other protocols in the JSON)", "",
              _table(CP_HEADERS, [r for r in rows])]
    return L


CP_HEADERS = ["model", "class", "seeds", "flows per seed", "recall median [min, max]",
              "per-seed CP 95%: median bounds", "per-seed CP 95%: envelope"]


def _cp_cells(x):
    s = x.get("seed_summary") or {}
    n = (f"{s.get('n_per_seed_min')}" if s.get("n_per_seed_min") == s.get("n_per_seed_max")
         else f"{s.get('n_per_seed_min')}-{s.get('n_per_seed_max')}")
    return [s.get("n_seeds"), n + ("" if s.get("flows_distinct", True) else " (duplicates kept)"),
            f"{_f(s.get('recall_median'))} [{_f(s.get('recall_min'))}, {_f(s.get('recall_max'))}]",
            _ci(s.get("ci_median_bounds")), _ci(s.get("ci_envelope"))]


def _mde(r, key=None):
    m = r.get("mde") or {}
    if not m:
        return "-"
    k = key or ("one_sided_vs_margin" if (m.get("unadjusted") or {}).get("one_sided_vs_margin") is not None
                else "two_sided_vs_zero")
    return f"{_f((m.get('unadjusted') or {}).get(k))} / {_f((m.get('holm_first_step') or {}).get(k))}"


def _md_counts(vc, label):
    if not vc:
        return []
    return [f"- {label}: {vc.get('n_rows')} rows; **inconclusive verdicts: {vc.get('n_inconclusive')}**; counts "
            + ", ".join(f"{k} {v}" for k, v in (vc.get("counts") or {}).items())
            + (f"; NOT REPORTABLE rows {vc['n_not_reportable']}" if vc.get("n_not_reportable") else "")]


def _md_mde_summary(ms, label="MDE"):
    if not ms or "unadjusted" not in ms:
        return []
    return [f"- {label} (80% power, alpha 0.05; {ms.get('quantity')}): unadjusted median "
            f"{_f(ms['unadjusted']['median'])} (range {_f(ms['unadjusted']['min'])}-{_f(ms['unadjusted']['max'])}); "
            f"at alpha/{ms.get('m_tests')} (first Holm step) median {_f(ms['holm_first_step']['median'])} (range "
            f"{_f(ms['holm_first_step']['min'])}-{_f(ms['holm_first_step']['max'])}). Method: {ms.get('method')}."]


def _md_rq2(res):
    L = []
    for key in ("clean_temporal", "feb_forward"):
        r = res.get(key) or {}
        L += ["", f"## {key}: February-novel macro-F1, crossed seeds x block bootstrap"]
        if r.get("error") or r.get("section_error"):
            L.append(f"- {r.get('error') or r.get('section_error')}")
            continue
        sel = r.get("comparators") or {}
        L.append(f"- comparators (validation): best tree = {sel.get('best_tree')}; best component = "
                 + "; ".join(f"{REF[h]} {sel.get('best_component', {}).get(h)}" for h in HYBRIDS))
        if r.get("components_not_available_by_design"):
            L.append(f"- not available by design: {'; '.join(r['components_not_available_by_design'])}")
        L.append(f"- class set: {', '.join((r.get('class_set') or {}).get('names', []))}")
        L.append(f"- Holm family size: {r.get('holm_family_size')}")
        for x in r.get("contrasts_not_run_by_design") or []:
            L.append(f"- not run by design: {x['name']} ({x['error']})")
        for mins, b in (r.get("blocks") or {}).items():
            L += ["", f"### {mins}-minute blocks ({b['n_blocks']} blocks)", "",
                  _table(["contrast", "estimate", "95% CI", "p (H0 <= +0.02)", "Holm p better / worse",
                          "VERDICT (governing)", "interval verdict", "legacy Holm-TOST", "seeds",
                          "MDE 80% (unadj. / Holm 1st step)", "var seed / block / crossed"],
                         [[x["name"], _f(x.get("estimate")), _ci(x.get("ci")), _p(x.get("p_one_sided_margin")),
                           f"{_p(x.get('holm_p_better'))} / {_p(x.get('holm_p_worse'))}",
                           x.get("verdict"), x.get("verdict_interval") or x.get("error"),
                           x.get("verdict_holm_tost_legacy"), x.get("n_seeds"), _mde(x),
                           f"{_f(x.get('var_seed'), 6)} / {_f(x.get('var_block'), 6)} / {_f(x.get('var_crossed'), 6)}"]
                          for x in b["confirmatory"]])]
            vc = b.get("verdict_counts") or {}
            L += _md_counts(vc.get("confirmatory"), "confirmatory") + _md_mde_summary(b.get("mde_summary"))
            if b.get("verdict_rule"):
                L.append(f"- verdict rule: {b['verdict_rule']}")
            if mins == "15":
                L += ["", "Descriptive: vs the tuned MLP and vs every component (precedence rule on UNADJUSTED p)", "",
                      _table(["contrast", "estimate", "95% CI", "interval verdict", "precedence (unadjusted)",
                              "seeds"],
                             [[x["name"], _f(x.get("estimate")), _ci(x.get("ci")),
                               x.get("verdict_interval") or x.get("error"), x.get("verdict"), x.get("n_seeds")]
                              for x in b["vs_tuned_mlp"] + b["vs_each_component"]])]
                L += (_md_counts(vc.get("vs_tuned_mlp"), "vs tuned MLP")
                      + _md_counts(vc.get("vs_each_component"), "vs each component"))
                L += ["", "Per-arm February-novel macro-F1", "",
                      _table(["arm", "estimate", "95% CI", "seeds"],
                             [[a, _f(x.get("estimate")), _ci(x.get("ci")), x.get("n_seeds")]
                              for a, x in b["arm_estimates"].items()])]
        L.append(f"\n- pre-registered trigger (equal-budget component search): "
                 f"{r.get('trigger_equal_budget_component_search')}")
    c = res.get("companion_clean_random") or {}
    if c.get("contrasts"):
        L += ["", "## In-distribution companion (clean_random, Nadeau-Bengio, descriptive)", "",
              _table(["hybrid", "comparator", "estimate", "95% CI", "seeds", "verdict"],
                     [[x["hybrid"], f"{x['comparator_type']} [{x['comparator']}]", _f(x.get("estimate")),
                       _ci(x.get("ci")), len(x.get("seeds", [])), x.get("verdict_interval") or x.get("error")]
                      for x in c["contrasts"]])]
        L += _md_counts((c.get("verdict_counts") or {}).get("interval"), "companion (interval verdicts)")
    elif c:
        L += ["", f"## In-distribution companion: {c.get('error') or c.get('section_error')}"]
    a = res.get("audit_float16") or {}
    L += ["", f"Audit: max fraction of rows whose float16-recomputed prediction differs from metrics.json = "
              f"{a.get('max_fraction_rows_differing')} ({a.get('n_runs_checked')} runs checked)."]
    return L


def _md_p6(res):
    L = []
    c = res.get("class_set")
    if c:
        L.append(f"Fixed class set: {', '.join(c['names'])}; excluded: {', '.join(c['excluded']) or 'none'}.")
    if res.get("january_attack_blocks_15min"):
        L.append(f"January in-period attack flows fall in these numbers of 15-min blocks per seed: "
                 f"{res['january_attack_blocks_15min']} (the January side varies by seed only).")
    R_ = res.get("results") or {}
    metrics = ("macro_recall", "macro_f1", "macro_f1_prevalence_reweighted", "dr_at_validation_fpr_1e-3")
    keys = list(dict.fromkeys(k for mt in metrics for k in (R_.get(mt) or {}) if k.startswith("P6")))
    rows = []
    for k in keys:
        row = [k[3:]]
        for metric in metrics:
            x = (R_.get(metric) or {}).get(k) or {}
            row.append(f"{_f(x.get('estimate'))} {_ci(x.get('ci'))}" if "estimate" in x else "-")
        x = next(((R_.get(mt) or {}).get(k) for mt in metrics if (R_.get(mt) or {}).get(k)), {})
        row += [x.get("n_seeds"), x.get("rope_verdict")]
        rows.append(row)
    if rows:
        L += ["", "## P6 = in-period - February-novel (seeds x February blocks)", "",
              _table(["model", "macro-recall (primary)", "macro-F1", "macro-F1 reweighted to Feb prevalence",
                      "DR at val FPR 1e-3", "seeds", "ROPE verdict (primary; DR for binary-only models)"], rows)]
        for metric in metrics:
            L += _md_counts((res.get("verdict_counts") or {}).get(metric), f"{metric} ROPE verdicts")
    exc = res.get("excluded_classes") or {}
    rows = []
    for m, d in exc.items():
        for side, rep in d.items():
            for cls, x in rep.items():
                c = _cp_cells(x)
                rows.append([m, side, cls] + c)
    if rows:
        L += ["", "## Excluded classes: recall with exact Clopper-Pearson 95% intervals PER SEED (seeds not pooled; "
                  "descriptive)", "", _table(["model", "set", "class"] + CP_HEADERS[2:], rows)]
    return L


def _md_ladder_table(rows, title):
    return [f"## {title}", "",
            _table(["outcome", "view", "family", "contrast", "estimate", "95% CI (verdict basis)",
                    "bootstrap CI (secondary)", "Holm p", "direction", "VERDICT (governing)", "plain verdict",
                    "inverted arms", "view verdict differs", "seeds", "models", "MDE 80% (unadj. / Holm 1st step)"],
                   [[r["outcome"], r.get("view"), r.get("family"), r.get("contrast"), _f(r.get("estimate")),
                     _ci(r.get("ci")), _ci(r.get("ci_bootstrap_seeds")), _p(r.get("holm_p")), r.get("direction"),
                     r.get("verdict") or r.get("error"), r.get("verdict_statistical"),
                     ",".join(r.get("inverted_arms") or []) or None,
                     "FLAG" if r.get("view_verdict_differs") else None, r.get("n_seeds"),
                     len(r.get("models_used", [])), _mde(r, "two_sided_vs_zero")] for r in rows]), ""]


def _md_rq3(res):
    L = []
    lad = res.get("ladder") or {}
    vc = lad.get("verdict_counts") or {}
    if lad.get("confirmatory"):
        L += _md_ladder_table(lad["confirmatory"], "Ladder contrasts (confirmatory, two-sided, Holm over 12) - "
                                                   "PER-FLOW view (PRIMARY)")
        L += _md_counts(vc.get("confirmatory"), "confirmatory, per-flow view")
        for k, ms in ((lad.get("mde_summary") or {}).get("flow") or {}).items():
            L += _md_mde_summary(ms, f"MDE {k}")
        L += [f"- verdict rule: {lad.get('verdict_rule')}",
              "", "LIMITATION: external AUROC intervals are over seeds only (block-level AUROC is not recoverable from "
                  "the saved per-family histograms); verdict basis = seed t-interval (df = n_seeds - 1), the "
                  "seeds-only bootstrap is secondary (docs/DEVIATIONS.md D1).", ""]
    if lad.get("confirmatory_distinct"):
        L += _md_ladder_table(lad["confirmatory_distinct"], "Ladder contrasts - DISTINCT-VECTOR view (Amendment 2.2 "
                                                            "sensitivity; February rows identical)")
        L += _md_counts(vc.get("confirmatory_distinct"), "confirmatory, distinct view")
        for k, ms in ((lad.get("mde_summary") or {}).get("distinct") or {}).items():
            L += _md_mde_summary(ms, f"MDE {k}")
        L.append("")
    vcmp = lad.get("view_comparison") or {}
    if vcmp.get("rows"):
        L += ["## Per-flow vs distinct-vector view: verdict comparison (Amendment 2.2)", "",
              f"- {vcmp.get('n_differ')} contrast(s) change verdict between the views "
              f"({vcmp.get('n_differ_confirmatory')} confirmatory). {vcmp.get('rule')}", "",
              _table(["outcome", "family", "contrast", "confirmatory", "verdict per-flow", "verdict distinct",
                      "estimate per-flow", "estimate distinct", "sign differs", "flag"],
                     [[x["outcome"], x["family"], x["contrast"], x["confirmatory"], x["verdict_flow"],
                       x["verdict_distinct"], _f(x["estimate_flow"]), _f(x["estimate_distinct"]),
                       x["estimate_sign_differs"], x["flag"]] for x in vcmp["rows"]]), ""]
    for key, title in (("levels", "Ladder levels (per-rung family means; descriptive, for the ladder figure)"),
                       ("levels_distinct", "Ladder levels, distinct-vector view (external AUROC only)")):
        if lad.get(key):
            L += [f"## {title}", "",
                  _table(["outcome", "family", "rung", "estimate", "95% CI", "|AUROC - 0.5|", "inverted",
                          "inverted models", "seeds", "models"],
                         [[r["outcome"], r.get("family"), r.get("rung"), _f(r.get("estimate")), _ci(r.get("ci")),
                           _f(r.get("abs_auroc_minus_half")), r.get("inverted"),
                           ",".join(r.get("models_inverted") or []) or None, r.get("n_seeds"),
                           len(r.get("models_used", []))] for r in lad[key]]), ""]
    for key, title in (("descriptive", "per-flow"), ("descriptive_distinct", "distinct-vector")):
        if lad.get(key):
            L += [f"## Ladder controls (descriptive, unadjusted p), {title} view", "",
                  _table(["outcome", "family", "contrast", "estimate", "95% CI", "verdict (unadjusted)",
                          "inverted arms", "view verdict differs", "seeds"],
                         [[r["outcome"], r.get("family"), r.get("contrast"), _f(r.get("estimate")), _ci(r.get("ci")),
                           r.get("verdict"), ",".join(r.get("inverted_arms") or []) or None,
                           "FLAG" if r.get("view_verdict_differs") else None, r.get("n_seeds")]
                          for r in lad[key]]), ""]
            L += _md_counts(vc.get(key), f"descriptive, {title} view") + [""]
    et = res.get("external_transfer") or {}
    if et.get("levels"):
        L += ["## External transfer per model (both views; descriptive)", "", f"- {et.get('note')}",
              f"- inverted (sub-chance) model levels: per-flow {(et.get('n_inverted_levels') or {}).get('flow')}, "
              f"distinct {(et.get('n_inverted_levels') or {}).get('distinct')}; per-model contrasts whose verdict "
              f"differs between views: {et.get('n_view_verdict_differs')}", "",
              _table(["corpus", "view", "rung", "model", "AUROC", "t 95% CI", "|AUROC - 0.5|", "inverted",
                      "benign FPR @ max-BA", "seeds"],
                     [[r["corpus"], r["view"], r["rung"], r["model"], _f(r.get("auroc")), _ci(r.get("ci")),
                       _f(r.get("abs_auroc_minus_half")), r.get("inverted"), _f(r.get("benign_fpr_max_ba")),
                       r.get("n_seeds")] for r in et["levels"]]), ""]
        if et.get("contrasts"):
            L += ["### Per-model ladder contrasts on external AUROC (seed t, unadjusted)", "",
                  _table(["corpus", "view", "model", "contrast", "estimate", "t 95% CI", "verdict", "plain verdict",
                          "view verdict differs", "seeds"],
                         [[r["corpus"], r["view"], r["model"], r["contrast"], _f(r.get("estimate")), _ci(r.get("ci")),
                           r.get("verdict"), r.get("verdict_statistical"),
                           "FLAG" if r.get("view_verdict_differs") else None, r.get("n_seeds")]
                          for r in et["contrasts"]]), ""]
            for v in EXT_VIEWS:
                L += _md_counts((et.get("verdict_counts") or {}).get(v), f"per-model contrasts, {v} view")
            L.append("")
    for key in ("association_primary", "association_with_components"):
        a = res.get(key) or {}
        rows = []
        for o in ASSOC_OUTCOMES:
            e = a.get(o) or {}
            rows.append([o, _f(e.get("between")), _ci(e.get("between_ci")), _ci(e.get("between_ci_cr1")),
                         e.get("between_ci_df"), _f((e.get("se_cluster_robust") or {}).get("between")),
                         _p(e.get("p_permutation_between")), _f((e.get("between_mde") or {}).get("two_sided_vs_zero")),
                         _f(e.get("within")), e.get("n_models"), e.get("n_obs"),
                         e.get("error") or ("exact" if e.get("permutation_exact") else
                                            f"{e.get('n_permutations')} random perms")])
        if a:
            L += [f"## Mundlak association ({key})", "",
                  _table(["outcome", "between slope", "between 95% CI (permutation inversion; governs)",
                          "CR1-t 95% CI (descriptive)", "df between", "CR1 SE (parent)",
                          "perm p (2-sided)", "MDE slope 80%", "within slope", "models", "obs", "note"], rows), ""]
    sg = res.get("sign_agreement") or {}
    for key, title in (("rows", "per-flow view (primary)"), ("rows_distinct", "distinct-vector view")):
        sa = sg.get(key) or []
        if sa:
            L += [f"## Sign-agreement conclusion rule (mechanical), {title}", "", f"- rule: {sg.get('rule')}", "",
                  _table(["outcome", "family", "contrast", "ladder Holm p", "ladder sign", "slope 95% CI",
                          "slope sign", "AGREE IN SIGN", "view conclusion differs", "conclusion"],
                         [[r["outcome"], r["family"], r["contrast"], _p(r.get("ladder_holm_p")), r.get("ladder_sign"),
                           _ci(r.get("association_between_ci")), r.get("slope_sign"), r.get("agree_in_sign"),
                           "FLAG" if r.get("view_conclusion_differs") else None, r["conclusion"]] for r in sa]), ""]
    nc = (res.get("negative_control") or {}).get("models") or {}
    if nc:
        L += ["## Negative control (permuted MIN_TTL copy; share must be < 0.02)", "",
              _table(["model", "mean share", "max share", "passes"],
                     [[m, _f(x["mean"]), _f(x["max"]), x["passes"]] for m, x in nc.items()])]
    return L


def _md_coverage(res):
    L = [f"Run matrix: {res.get('plan_source')}.", f"CIC best hybrid: {res.get('best_hybrid')}.", ""]
    sm = res.get("summary") or {}
    if sm:
        L += [f"- REQUIRED cells (Stage B tiers 1-2, Stage C): {sm['required_found']}/{sm['required_planned']} found, "
              f"{sm['required_missing']} missing, {sm['required_stale']} stale.",
              f"- OPTIONAL cells (tier 3, Stage B2): {sm['optional_found']}/{sm['optional_planned']} found, "
              f"{sm['optional_missing']} not run, {sm['optional_stale']} stale.", ""]
    bt = res.get("by_stage_tier") or {}
    if bt:
        L += ["## By stage and tier", "",
              _table(["stage / tier", "optional", "planned", "found", "missing", "stale", "found without outputs.npz"],
                     [[k, v["optional"], v["planned"], v["found"], v["missing"], v["stale"], v["without_outputs"]]
                      for k, v in bt.items()]), ""]
    bp = res.get("by_protocol") or []
    if bp:
        L += ["## By protocol", "",
              _table(["protocol", "stage / tier", "planned", "found", "missing", "stale"],
                     [[r["protocol"], r["stage_tier"], r["planned"], r["found"], r["missing"], r["stale"]] for r in bp]),
              ""]
    if res.get("note"):
        L.append(res["note"])
    return L


def _md_sens(res):
    L = []
    for key in ("feature_order", "all46"):
        b = res.get(key) or {}
        L += ["", f"## {key} ({b.get('protocol')}) minus clean_temporal, February-novel macro-F1 (paired, seeds)", "",
              _table(["model", "seeds", "mean diff", "SD", "t 95% CI", "min", "max"],
                     [[m, _seed_ranges(v.get("seeds") or []), _f(v.get("mean_diff")), _f(v.get("sd_diff")),
                       _ci(v.get("t_interval")), _f(v.get("min_diff")), _f(v.get("max_diff"))]
                      for m, v in (b.get("models") or {}).items()])]
    h = (res.get("feature_order") or {}).get("hybrid_minus_convonly") or {}
    if h:
        L += ["", "Hybrid minus conv-only component (mean over seeds)", "",
              _table(["hybrid", "clean_temporal", "temporal_order_r1", "sign changes"],
                     [[k, _f(v["hybrid_minus_component"]["clean_temporal"]["mean"]),
                       _f(v["hybrid_minus_component"][ORDER_PROTOCOL]["mean"]), v["sign_changes"]]
                      for k, v in h.items()])]
    return L


def _md_added_sensitivities(res):
    """Short summaries of the sensitivity blocks added to existing families (full detail in the JSON)."""
    L = []
    n = res.get("sensitivity_novel_input")
    if isinstance(n, dict) and "comparison" in n:
        L += ["", "## Novel-input sensitivity (not confirmatory)", "",
              f"{n['n_verdict_changes']} of {n['n_compared']} compared verdicts change"
              + (f"; not re-estimable: {', '.join(n['not_re_estimable'])}" if n.get("not_re_estimable") else ""), "",
              _table(["row", "estimate (confirmatory)", "estimate (novel input)", "verdict (confirmatory)",
                      "verdict (novel input)"],
                     [[" ".join(str(r.get(k)) for k in ("family", "pitfall", "hybrid", "comparator_type")
                                if r.get(k) is not None), _f(r.get("estimate_confirmatory")),
                       _f(r.get("estimate_novel_input")), r.get("verdict_confirmatory"), r.get("verdict_novel_input")]
                      for r in n["comparison"]])]
    c = res.get("sensitivity_no_covariate")
    if isinstance(c, dict) and "association" in c:
        L += ["", "## Association without the in-period covariate (sensitivity)", "",
              _table(["outcome", "between slope", "permutation 95% CI", "permutation p"],
                     [[o, _f(e.get("between")), _ci(e.get("between_ci")), _p(e.get("p_permutation_between"))]
                      for o, e in c["association"].items() if isinstance(e, dict) and "between" in e])]
    v = res.get("convergence")
    if isinstance(v, dict) and "runs" in v:
        L += ["", "## CIC deep-model epoch budget (Amendment 3.5)", "",
              f"{v['n_stopped_early']} of {v['n_runs']} runs stopped early; {v['n_reached_cap']} reached the epoch cap",
              "", _table(["protocol", "runs", "stopped early", "reached cap", "cap"],
                         [[k, x["n"], x["stopped_early"], x["reached_cap"], x["epoch_cap"]]
                          for k, x in v["by_protocol"].items()])]
    return L


def write_report(res, out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fam = res["family"]
    clean = _clean(res)
    (out_dir / f"{fam}.json").write_text(json.dumps(clean, indent=1), encoding="utf-8")
    L = [f"# {res.get('title', fam)}", ""]
    if not res["settings"]["reportable"]:
        L += ["**NOT REPORTABLE - audit/dev run** (" + res["settings"]["mode"] + ")", ""]
    lf = res.get("load_failures") or {}
    if lf.get("n") or lf.get("n_section_errors"):
        L += [f"**{NOT_REPORTABLE}: {res['settings'].get('not_reportable_reason')}** (audit M7: nothing is dropped "
              "silently; rows using an affected run are marked NOT REPORTABLE)", ""]
        L += [f"- {k}: {v}" for k, v in list((lf.get("files") or {}).items())[:60]] + [""]
    s = res["settings"]
    L += [f"Generated {res['generated']} by src/stats.py (sha256 {res['code_sha256'][:12]}). ROPE +-{s['rope']}, "
          f"alpha {s['alpha']} two-sided (one-sided tests at {s['alpha'] / 2}), {s['n_boot']} bootstrap replicates, "
          f"{s['n_perm']} permutations, >= {s['min_support']} flows per class. Every number below is in "
          f"{fam}.json.", ""]
    L += _md_errors(res)
    if res.get("error"):
        L += [f"**{res['error']}**", ""]
    L += {"rq1": _md_rq1, "cic": _md_rq1, "rq2": _md_rq2, "p6": _md_p6, "rq3": _md_rq3,
          "coverage": _md_coverage, "sens": _md_sens}[fam](res)
    L += _md_added_sensitivities(res)
    L += [""] + _md_inputs(res)
    (out_dir / f"{fam}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out_dir / f"{fam}.json", out_dir / f"{fam}.md"


# ======================================================================================== 10. CLI
FAMILY_FUNCS = {"rq1": family_rq1, "rq2": family_rq2, "p6": family_p6, "rq3": family_rq3, "cic": family_cic,
                "coverage": family_coverage, "sens": family_sens}


def _env():
    v = {}
    for mod in ("numpy", "scipy", "pandas", "statsmodels"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = None
    return dict(python=platform.python_version(), platform=platform.platform(), **v)


def run_family(name, results=RESULTS, out_dir=None, tag=None, seeds=None, allow_stale=False, n_boot=N_BOOT,
               n_perm=N_PERM):
    dev = (tag is not None or seeds is not None or allow_stale or n_boot != N_BOOT or n_perm != N_PERM
           or pathlib.Path(results).resolve() != RESULTS.resolve())
    out_dir = pathlib.Path(out_dir) if out_dir else (STATS_DIR / f"dev_{tag or 'custom'}" if dev else STATS_DIR)
    best = read_best_hybrid()
    runs = Runs(results, tag=tag, allow_stale=allow_stale, schedule=plan_cells(best), match_seeds=seeds is None,
                best_hybrid=best)
    cache = STATS_DIR / "cache" if out_dir.resolve() == STATS_DIR.resolve() else out_dir / "cache"
    ctx = Ctx(runs=runs, blocks=BlockCache(runs, cache), seeds10=tuple(seeds) if seeds else SEEDS_10,
              seeds5=tuple(seeds) if seeds else SEEDS_5, n_boot=n_boot, n_perm=n_perm, reportable=not dev)
    res = FAMILY_FUNCS[name](ctx)
    mode = (f"tag={tag}, seeds={list(seeds) if seeds else 'default'}, allow_stale={allow_stale}, n_boot={n_boot}, "
            f"n_perm={n_perm}, results={results}")
    res["settings"] = dict(reportable=not dev, mode=mode, rope=ROPE, alpha=ALPHA, n_boot=n_boot, n_perm=n_perm,
                           min_support=MIN_SUPPORT, nb_rho=NB_RHO, min_report_seeds=MIN_REPORT_SEEDS,
                           block_minutes=list(BLOCK_MINUTES), seeds10=list(ctx.seeds10), seeds5=list(ctx.seeds5),
                           rng_root=RNG_ROOT)
    res["inputs"] = runs.report()
    # audit M7: no silent drops. Every run file that exists but failed to load (metrics.json, outputs.npz, block cache
    # build, external npz) is listed with its error; any such failure, or any analysis section that raised, makes the
    # WHOLE family NOT REPORTABLE (settings.reportable = False, which paper/scripts honour).
    fails = {**runs.load_errors, **{f"{k} (block cache)": v for k, v in ctx.blocks.errors.items()}}
    sec_err = _md_errors(res)
    res["load_failures"] = dict(n=len(fails), files=fails, n_section_errors=len(sec_err))
    if fails or sec_err:
        why = (f"{len(fails)} run file(s) failed to load" if fails else "") + \
              ("; " if fails and sec_err else "") + (f"{len(sec_err)} analysis section(s) raised" if sec_err else "")
        res["settings"]["reportable"] = False
        res["settings"]["not_reportable_reason"] = why
        print(f"[stats] {name}: {NOT_REPORTABLE} - {why}", flush=True)
        for k, v in fails.items():
            print(f"        {k}: {v}", flush=True)
    res["generated"] = datetime.datetime.now().isoformat(timespec="seconds")
    res["code_sha256"] = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    res["env"] = _env()
    res["command"] = " ".join(sys.argv)
    return res, write_report(res, out_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Confirmatory statistics (docs/PREREGISTRATION.md s0, s2-s5).")
    ap.add_argument("--family", required=True, choices=list(FAMILY_FUNCS) + ["all"])
    ap.add_argument("--out", default=None, help="output directory (default experiments/stats)")
    ap.add_argument("--results", default=str(RESULTS), help="AUDIT ONLY if changed")
    ap.add_argument("--tag", default=None, help="AUDIT ONLY: analyse seed<k>@<tag> runs instead of untagged runs")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="AUDIT ONLY: override the reported seeds")
    ap.add_argument("--allow-stale", action="store_true", help="AUDIT ONLY: accept runs failing the version check")
    ap.add_argument("--n-boot", type=int, default=N_BOOT, help="AUDIT ONLY if changed")
    ap.add_argument("--n-perm", type=int, default=N_PERM, help="AUDIT ONLY if changed")
    a = ap.parse_args(argv)
    for name in (list(FAMILY_FUNCS) if a.family == "all" else [a.family]):
        print(f"[stats] {name} ...", flush=True)
        res, (fj, fm) = run_family(name, a.results, a.out, a.tag, a.seeds, a.allow_stale, a.n_boot, a.n_perm)
        inp = res["inputs"]
        print(f"[stats] {name}: runs found {inp['n_found']}/{inp['n_requested']} requested, missing "
              f"{inp['n_missing']} (+{inp['n_missing_optional']} optional), stale {inp['n_stale']}, "
              f"unscheduled look-ups {inp['n_not_scheduled']}"
              f"{'' if res['settings']['reportable'] else '  [NOT REPORTABLE]'}\n        -> {fj}\n        -> {fm}",
              flush=True)


if __name__ == "__main__":
    main()
