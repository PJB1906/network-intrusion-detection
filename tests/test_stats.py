"""Unit tests for src/stats.py.  Run:  .venv\\Scripts\\python -m pytest -q tests/test_stats.py

These tests use small HAND-CONSTRUCTED numeric arrays purely to check the arithmetic of the statistical functions
against closed-form results (e.g. a Nadeau-Bengio t computed by hand, Holm by hand, Shapley values of games with a
known answer). src/stats.py itself never creates data: its shipped code paths only read experiment results.
"""
import itertools
import math

import numpy as np
import pytest
from scipy import stats as sps

from src import stats as S

RHO = 0.15 / 0.70


# =============================================================================== Nadeau-Bengio / BCTT
def test_nb_paired_matches_hand_computation():
    d = [0.03, 0.05, 0.04, 0.06, 0.02]
    # by hand: mean 0.04; deviations -.01 .01 0 .02 -.02 -> sum of squares 1e-3 -> s^2 = 2.5e-4
    # corrected variance (1/J + n_test/n_train) s^2 = (0.2 + 0.2142857) * 2.5e-4 = 1.0357143e-4
    se = math.sqrt((1 / 5 + RHO) * 2.5e-4)
    t_margin = (0.04 - 0.02) / se
    assert t_margin == pytest.approx(1.96521, abs=1e-4)
    r = S.nb_paired(d)
    assert r["estimate"] == pytest.approx(0.04)
    assert r["se"] == pytest.approx(se)
    assert r["df"] == 4
    assert r["var_factor"] == pytest.approx(0.2 + RHO)
    assert r["t_margin"] == pytest.approx(t_margin)
    assert r["p_one_sided_margin"] == pytest.approx(sps.t.sf(t_margin, 4))          # H0: price <= +0.02
    assert r["p_below_margin"] == pytest.approx(sps.t.cdf(t_margin, 4))             # H0: price >= +0.02
    assert r["p_two_sided_zero"] == pytest.approx(2 * sps.t.sf(0.04 / se, 4))
    q = sps.t.ppf(0.975, 4)
    assert r["ci"] == pytest.approx([0.04 - q * se, 0.04 + q * se])
    # Bayesian correlated t-test: posterior t(4, 0.04, se) -> P(mu > 0.02) = 1 - p (same statistic re-expressed)
    assert r["bctt_posterior_gt_margin"] == pytest.approx(sps.t.cdf(t_margin, 4))
    assert r["bctt_posterior_gt_margin"] == pytest.approx(1 - r["p_one_sided_margin"])


def test_nb_welch_matches_hand_computation():
    a = [0.10, 0.12, 0.14]            # mean 0.12,  s^2 = 4e-4
    b = [0.05, 0.06, 0.07, 0.08]      # mean 0.065, s^2 = 5e-4 / 3
    va, vb = (1 / 3 + RHO) * 4e-4, (1 / 4 + RHO) * (5e-4 / 3)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / 2 + vb ** 2 / 3)
    r = S.nb_welch(a, b)
    assert r["estimate"] == pytest.approx(0.055)
    assert r["var_a"] == pytest.approx(va) and r["var_b"] == pytest.approx(vb)
    assert r["se"] == pytest.approx(se)
    assert r["df"] == pytest.approx(df)
    assert r["p_one_sided_margin"] == pytest.approx(sps.t.sf((0.055 - 0.02) / se, df))
    assert r["p_two_sided_zero"] == pytest.approx(2 * sps.t.sf(0.055 / se, df))


def test_nb_degenerate_cases():
    r = S.nb_paired([0.0, 0.0, 0.0])                    # zero variance, inside the ROPE
    assert r["zero_variance"] and r["ci"] == [0.0, 0.0]
    assert r["p_one_sided_margin"] == 1.0 and r["p_tost"] == 0.0 and r["p_two_sided_zero"] == 1.0
    assert "error" in S.nb_paired([0.1])
    assert "error" in S.nb_welch([0.1], [0.1, 0.2])


def test_tost_p_is_max_of_the_two_one_sided_tests():
    r = S.nb_paired([0.001, -0.002, 0.003, 0.0, -0.001])
    se, df, m = r["se"], r["df"], S.ROPE
    assert r["p_tost"] == pytest.approx(max(sps.t.cdf((r["estimate"] - m) / se, df),
                                            sps.t.sf((r["estimate"] + m) / se, df)))


# =============================================================================== Holm and verdicts
def test_holm_by_hand():
    # sorted 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> monotone 0.06
    assert S.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_missing_tests_keep_the_family_size():
    # m = 3: 0.01*3 = 0.03, 0.04*2 = 0.08, missing enters as 1
    assert S.holm([0.01, None, 0.04]) == [pytest.approx(0.03), None, pytest.approx(0.08)]
    assert S.holm([0.6, 0.9]) == pytest.approx([1.0, 1.0])


def test_verdict_rules():
    assert S.verdict(0.03, 0.05) == "better"
    assert S.verdict(-0.01, 0.01) == "equivalent"
    assert S.verdict(-0.05, 0.01) == "not better"
    assert S.verdict(0.0, 0.03) == "inconclusive"
    assert S.verdict_two_sided(-0.06, -0.03) == "less"
    assert S.verdict_two_sided(0.025, 0.04) == "greater"
    assert S.verdict_two_sided(-0.015, 0.015) == "equivalent"
    assert S.verdict_two_sided(-0.03, 0.01) == "inconclusive"


def test_holm_verdicts_by_hand():
    # Holm(p_better) = [0.003, 1, 1]; Holm(p_not_better) = [0.999, 0.003, 0.02]; Holm(p_tost) = [0.999, 0.6, 0.012]
    v, hb, hn, he = S.holm_verdicts([0.001, 0.5, 0.9], [0.999, 0.001, 0.01], [0.999, 0.3, 0.004])
    assert hb == pytest.approx([0.003, 1.0, 1.0])
    assert hn == pytest.approx([0.999, 0.003, 0.02])
    assert he == pytest.approx([0.999, 0.6, 0.012])
    assert v == ["better", "not better", "equivalent"]


def test_boot_summary_counting_conventions():
    r = S.boot_summary(0.02, np.array([-0.01, 0.0, 0.01, 0.03, 0.05]))
    assert r["p_one_sided_margin"] == pytest.approx(4 / 6)      # (1 + #{<= 0.02}) / (R + 1)
    assert r["p_below_margin"] == pytest.approx(3 / 6)          # (1 + #{>= 0.02}) / (R + 1)
    assert r["p_two_sided_zero"] == pytest.approx(1.0)          # 2 (1 + min(2, 4)) / 6 capped at 1
    assert r["ci"] == pytest.approx(list(np.quantile([-0.01, 0.0, 0.01, 0.03, 0.05], [0.025, 0.975])))


# =============================================================================== class sets, metrics
def test_fixed_class_set_and_clopper_pearson():
    cls, exc = S.fixed_class_set([[100, 40, 29, 0], [80, 31, 50, 30]])
    assert cls == [0, 1] and exc == [2, 3]
    lo, hi = S.clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(1 - 0.025 ** (1 / 10))
    lo, hi = S.clopper_pearson(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.025 ** (1 / 10))
    lo, hi = S.clopper_pearson(3, 10)
    lo2, hi2 = S.clopper_pearson(7, 10)
    assert lo == pytest.approx(1 - hi2) and hi == pytest.approx(1 - lo2)
    assert S.clopper_pearson(0, 0) == (None, None)


def _cm(y, p, c):
    return np.bincount(np.asarray(y) * c + np.asarray(p), minlength=c * c).reshape(c, c)


def test_macro_metrics_equal_sklearn_on_a_fixed_class_set():
    from sklearn.metrics import f1_score, recall_score
    y = [0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 1]
    p = [0, 1, 0, 1, 2, 2, 2, 0, 2, 3, 0, 3]
    cm = _cm(y, p, 4)
    for classes in ([0, 1, 2], [0, 1, 2, 3], [1, 3]):
        assert S.macro_f1(cm, classes) == pytest.approx(f1_score(y, p, labels=classes, average="macro",
                                                                 zero_division=0))
        assert S.macro_recall(cm, classes) == pytest.approx(recall_score(y, p, labels=classes, average="macro",
                                                                         zero_division=0))
    # not additive over blocks: the metric of the summed matrix differs from the mean of the block metrics
    b1, b2 = _cm(y[:6], p[:6], 4), _cm(y[6:], p[6:], 4)
    assert S.macro_f1(b1 + b2, [0, 1, 2, 3]) == pytest.approx(S.macro_f1(cm, [0, 1, 2, 3]))


def test_reweight_rows_and_rates():
    cm = np.array([[8, 2], [1, 9]])
    assert S.reweight_rows(cm, [100, 50]) == pytest.approx(np.array([[80, 20], [5, 45]]))
    assert S.reweight_rows(cm, np.array([[100, 50], [10, 10]])).shape == (2, 2, 2)
    assert S.balanced_accuracy_counts([2, 10, 6, 8]) == pytest.approx(0.5 * (6 / 8 + 1 - 2 / 10))
    assert S.rate_counts([3, 4]) == pytest.approx(0.75)
    assert np.isnan(S.rate_counts([0, 0]))


def test_recall_report_pools_counts():
    cms = {0: np.array([[5, 0], [1, 3]]), 1: np.array([[4, 1], [2, 2]])}
    rep = S.recall_report(cms, [1], ["a", "b"])
    assert rep["b"]["pooled"]["k"] == 5 and rep["b"]["pooled"]["n"] == 8
    assert rep["b"]["per_label"]["0"]["recall"] == pytest.approx(0.75)


def test_aggregate_blocks():
    ids, arr = S.aggregate_blocks(np.array([0, 1, 2, 3, 5]), np.array([[1], [2], [3], [4], [5]]), 2)
    assert ids.tolist() == [0, 1, 2] and arr[:, 0].tolist() == [3, 7, 5]


def test_seed_ranges():
    assert S._seed_ranges([4, 0, 1, 2, 7, 9, 8]) == "0-2,4,7-9"


# =============================================================================== Shapley over the factorial
def _game(f):
    return {frozenset(c): f(frozenset(c)) for r in range(5) for c in itertools.combinations(S.PLAYERS, r)}


def test_shapley_additive_game():
    a = dict(P1=0.05, P2=0.0, P3=0.02, P5=0.10)
    v = _game(lambda s: 0.5 + sum(a[p] for p in s))
    phi = S.shapley_values(v)
    assert phi == pytest.approx(a)
    assert all(x == pytest.approx(0) for x in S.shapley_interaction(v).values())
    assert all(x == pytest.approx(0) for x in S.pairwise_at_base(v).values())
    assert S.additivity_contrast(v) == pytest.approx(0)


def test_shapley_symmetric_quadratic_game():
    v = _game(lambda s: len(s) ** 2)            # phi_i = 16 / 4 = 4; every 2x2 contrast = 2
    assert S.shapley_values(v) == pytest.approx(dict(P1=4, P2=4, P3=4, P5=4))
    assert all(x == pytest.approx(2) for x in S.shapley_interaction(v).values())
    assert all(x == pytest.approx(2) for x in S.pairwise_at_base(v).values())
    assert S.additivity_contrast(v) == pytest.approx(16 - 4)


def test_shapley_pure_interaction_game():
    v = _game(lambda s: 0.03 * ({"P1", "P3"} <= s))
    phi = S.shapley_values(v)
    assert phi == pytest.approx(dict(P1=0.015, P2=0, P3=0.015, P5=0))
    assert S.shapley_interaction(v)["P1xP3"] == pytest.approx(0.03)
    assert S.pairwise_at_base(v)["P1xP3"] == pytest.approx(0.03)
    assert S.shapley_interaction(v)["P1xP2"] == pytest.approx(0)


def test_shapley_efficiency_on_an_arbitrary_game():
    vals = [0.61, 0.66, 0.60, 0.70, 0.65, 0.64, 0.75, 0.71, 0.69, 0.66, 0.74, 0.79, 0.73, 0.70, 0.77, 0.81]
    coal = [frozenset(c) for r in range(5) for c in itertools.combinations(S.PLAYERS, r)]
    v = dict(zip(coal, vals))
    phi = S.shapley_values(v)
    assert sum(phi.values()) == pytest.approx(v[frozenset(S.PLAYERS)] - v[frozenset()])
    a = S.shapley_analysis({0: v, 1: {k: x + 0.01 for k, x in v.items()}}, n_boot=200)
    assert a["max_abs_efficiency_gap"] < 1e-12
    assert a["quantities"]["total_all_minus_clean"]["estimate"] == pytest.approx(0.81 - 0.61)


# =============================================================================== crossed bootstrap invariants
BLOCKS = np.array([                     # one seed, 4 blocks, 3 classes: hand-made confusion counts
    [[5, 1, 0], [0, 2, 1], [1, 0, 3]],
    [[7, 0, 1], [1, 1, 0], [0, 1, 1]],
    [[4, 2, 0], [0, 3, 0], [2, 0, 2]],
    [[6, 0, 0], [2, 2, 1], [0, 0, 4]],
])[None]
MF1 = lambda cm: S.macro_f1(cm, [0, 1, 2])


def test_block_arm_full_equals_all_blocks_once():
    arm = S.block_arm([0], BLOCKS, MF1)
    assert arm.full[0] == pytest.approx(MF1(BLOCKS[0].sum(0)))
    assert arm.fn(np.ones((1, 4)))[0, 0] == pytest.approx(arm.full[0])


@pytest.mark.parametrize("n_seeds", [1, 3])
def test_identical_models_give_a_zero_paired_difference_in_every_replicate(n_seeds):
    blocks = np.concatenate([BLOCKS + k for k in range(n_seeds)])          # seeds differ from each other
    arms = {"A": S.block_arm(list(range(n_seeds)), blocks, MF1), "B": S.block_arm(list(range(n_seeds)), blocks, MF1)}
    r = S.crossed_bootstrap(arms, {"A-B": {"A": 1, "B": -1}}, 4, n_boot=3000)["A-B"]
    assert r["estimate"] == 0 and r["ci"] == [0.0, 0.0] and r["boot_sd"] == 0.0 and r["var_crossed"] == 0.0
    assert r["p_two_sided_zero"] == 1.0


def test_one_seed_has_no_seed_component():
    arms = {"A": S.block_arm([0], BLOCKS, MF1), "B": S.block_arm([0], BLOCKS[:, ::-1], MF1)}
    r = S.crossed_bootstrap(arms, {"A": {"A": 1}, "A-B": {"A": 1, "B": -1}}, 4, n_boot=3000)
    for k in ("A", "A-B"):
        assert r[k]["var_seed"] == 0.0
        assert r[k]["var_crossed"] == r[k]["var_block"]


def test_mirrored_blocks_give_a_symmetric_difference_distribution():
    swap = [1, 0, 3, 2]                                    # B's block b = A's block swap[b]
    a, b = S.block_arm([0], BLOCKS, MF1), S.block_arm([0], BLOCKS[:, swap], MF1)
    W = np.random.default_rng(7).multinomial(4, [0.25] * 4, size=50).astype(float)
    assert a.fn(W[:, swap]) == pytest.approx(b.fn(W))     # exact mechanism behind the symmetry
    r = S.crossed_bootstrap({"A": a, "B": b}, {"A-B": {"A": 1, "B": -1}, "B-A": {"B": 1, "A": -1}}, 4,
                            n_boot=20000)
    ab, ba = r["A-B"], r["B-A"]
    assert ab["estimate"] == pytest.approx(0.0)
    lo, hi = ab["ci"]
    assert abs(lo + hi) < 0.1 * (hi - lo)                  # symmetric around the point estimate (MC tolerance)
    assert abs(ab["boot_mean"]) < 0.05 * ab["boot_sd"] + 1e-12
    assert ba["ci"] == pytest.approx([-hi, -lo])           # antisymmetry under the same draws


def test_identical_blocks_have_no_block_component():
    same = np.repeat(BLOCKS[:, :1], 4, axis=1)                                   # 4 copies of one block
    seeds3 = np.concatenate([same, same * 2 + np.eye(3, dtype=int), same + 1])   # seeds differ
    arm = S.block_arm([0, 1, 2], seeds3, MF1)
    r = S.crossed_bootstrap({"A": arm}, {"A": {"A": 1}}, 4, n_boot=2000)["A"]
    assert r["var_block"] == pytest.approx(0.0, abs=1e-24)
    assert r["var_seed"] > 0 and r["var_crossed"] == pytest.approx(r["var_seed"], rel=1e-9)


def test_fixed_arms_bootstrap_over_seeds_only():
    a, b = S.fixed_arm([0, 1, 2, 3, 4], [0.80, 0.82, 0.79, 0.81, 0.83]), S.fixed_arm([0, 1, 2, 3, 4],
                                                                                     [0.70, 0.71, 0.69, 0.72, 0.70])
    r = S.crossed_bootstrap({"a": a, "b": b}, {"a-b": {"a": 1, "b": -1}}, 1, n_boot=4000)["a-b"]
    assert r["estimate"] == pytest.approx(0.106)
    assert r["var_block"] == pytest.approx(0.0, abs=1e-24)   # constant replicates; var is 0 up to rounding
    assert r["per_seed"] == pytest.approx([0.10, 0.11, 0.10, 0.09, 0.13])
    assert r["t_interval_over_seeds"] == pytest.approx(S.t_interval([0.10, 0.11, 0.10, 0.09, 0.13]))


# =============================================================================== Mundlak association
def test_mundlak_recovers_exact_coefficients_and_exact_permutation_p():
    share = np.array([[0.10, 0.12, 0.11], [0.30, 0.28, 0.33], [0.50, 0.55, 0.52], [0.20, 0.18, 0.25]])
    cov = np.array([[0.6, 0.7, 0.65], [0.5, 0.52, 0.48], [0.8, 0.75, 0.77], [0.4, 0.45, 0.5]])
    fam = np.array([0, 0, 1, 1])
    sbar = share.mean(1, keepdims=True)
    y = 1 + 2 * sbar + 0.5 * (share - sbar) + 0.3 * cov + 0.2 * (fam[:, None] == 1)
    r = S.mundlak_test(share, y, cov, fam, clusters=np.array(["a", "b", "c", "d"]), n_perm=100)
    assert r["between"] == pytest.approx(2) and r["within"] == pytest.approx(0.5)
    assert r["covariate"] == pytest.approx(0.3) and r["coefficients"]["family_1"] == pytest.approx(0.2)
    assert r["permutation_exact"] and r["n_permutations"] == 4
    null = []                                                 # brute force over the 2! x 2! within-family perms
    for p in ([0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 3, 2], [1, 0, 3, 2]):
        X, _ = S.mundlak_design(share[p], cov, fam)
        null.append(np.linalg.lstsq(X, y.ravel(), rcond=None)[0][1])
    assert r["p_permutation_between"] == pytest.approx(np.mean(np.abs(null) >= abs(r["between"]) - 1e-12))


def test_within_family_permutations_respect_families():
    perms, exact, total = S.within_family_permutations(np.array([0, 0, 0, 1, 1]), 10_000, np.random.default_rng(0))
    assert exact and total == 12 and len(perms) == 12
    assert all(set(p[:3]) == {0, 1, 2} and set(p[3:]) == {3, 4} for p in perms)
    perms, exact, _ = S.within_family_permutations(np.array([0] * 8), 50, np.random.default_rng(0))
    assert not exact and perms.shape == (50, 8)


# =============================================================================== consistency with the pipeline
def test_constants_match_the_pipeline():
    from src.protocol import PROTOCOLS
    for coal, name in S.FACTORIAL_CELLS.items():
        assert set(PROTOCOLS[name].pitfalls) == set(coal), name
    assert len(S.FACTORIAL_CELLS) == 16
    for p in list(S.RUNGS.values()) + S.RQ1_MAIN + [S.ALL46, S.NEGCTL_PROTOCOL, "feb_forward"]:
        assert p in PROTOCOLS, p
    from src.train import TRAIN_VERSION
    from src.data import DATA_VERSION
    from src.models_dl import HYBRIDS, COMPONENTS, REGISTRY
    assert (S.TRAIN_VERSION, S.DATA_VERSION) == (TRAIN_VERSION, DATA_VERSION)
    assert S.HYBRIDS == HYBRIDS
    for h in HYBRIDS[:-1]:                                    # [16]'s prereg component is the all-46 CNN (s3)
        assert [m for m, _ in S.RQ2_COMPONENTS[h]] == COMPONENTS[h]
    assert all(REGISTRY[m]["parent"] == p for m, p in S.PARENT.items())
    for p, *_ in S.plan_cells("cnn_lstm_du2023"):             # every scheduled protocol exists
        assert p in PROTOCOLS, p


# =============================================================================== Amendment-3 run matrix
def _plan_py_cells(best):
    """The run matrix as scheduled by src/plan.py (stage_b, stage_c) and src/stages.py (stage_b2's job list)."""
    from src import plan as PL, stages as ST
    cells = {}
    for stage, jobs in (("B", PL.stage_b()), ("C", PL.stage_c(best))):
        for j in jobs:
            k = (j["protocol"], j["model"], j["seed"], "paper" if j.get("paper") else None)
            cells[k] = min(cells.get(k, 9), j.get("tier", 1)), stage
    # stage_b2 builds its job list inline (then runs it); this is the same expression over stages.PITFALLS
    for s in range(5):
        for p in ST.PITFALLS:
            for m in ("xgboost", "lightgbm"):
                cells[(p, m, s, "asp")] = 1, "B2"
    return cells


def test_plan_cells_equal_what_plan_py_schedules():
    best = "cnn_bilstm_bensaid2023"
    ours = S.plan_cells(best)
    theirs = _plan_py_cells(best)
    assert set(ours) == set(theirs)
    for k, (tier, stage) in theirs.items():
        assert (ours[k]["tier"], ours[k]["stage"]) == (tier, stage), k
        assert ours[k]["optional"] == (tier == 3 or stage == "B2"), k
    from src import plan as PL
    assert len([k for k, e in ours.items() if e["stage"] == "B"]) == len(PL.stage_b())   # no duplicate jobs lost
    # without a chosen best hybrid, the CIC hybrid cells are absent and nothing else changes
    assert set(S.plan_cells(None)) == {k for k in ours if not (k[0].startswith("cic_") and k[1] == best)}


def test_amendment3_seed_and_model_rules():
    P = S.plan_cells("dlnid_fu2022")
    seeds = lambda p, m, t=None: sorted(s for (pp, mm, s, tt) in P if (pp, mm, tt) == (p, m, t))
    models = lambda p, t=None: {mm for (pp, mm, s, tt) in P if pp == p and tt == t}
    ten, five = list(range(10)), list(range(5))
    for m in ["dummy", "ttl_rule", "shallow_tree", "logistic_regression", "xgboost", "lightgbm", "random_forest",
              "mlp_tuned", "knn1"] + S.HYBRIDS:                           # key clean_temporal cells: 10 seeds
        assert seeds("clean_temporal", m) == ten, m
    for m in S.PAPER13 + S.ABLATIONS:                                       # components: seeds 0-4
        assert seeds("clean_temporal", m) == five, m
    for m in ["mlp_tuned"] + S.HYBRIDS + S.PAPER13:                         # clean_random deep models: 0-4
        assert seeds("clean_random", m) == five, m
    for m in S.PLAN_FAST + ["knn1"]:                                        # clean_random fast models: 0-9
        assert seeds("clean_random", m) == ten, m
    assert models("p3b_oversample_train_only") == set(S.PLAN_BASE + S.HYBRIDS)  # P3b: all models (A3.2 corrected)
    assert models("feb_forward") == set(S.PLAN_BASE + S.HYBRIDS)            # replicate: no components
    assert models("clean_temporal_k10") == {"xgboost", "cnn_lstm_du2023", "dlnid_fu2022", "tree_cnn_arya2025"}
    assert models(S.ALL46) == {"xgboost", "cnn_lstm_du2023", "dlnid_fu2022", "tree_cnn_arya2025"}
    assert {p for (p, *_ ) in P if p.startswith("temporal_order")} == {"temporal_order_r1"}
    cic = {p for (p, *_ ) in P if p.startswith("cic_")}
    assert cic == {"cic_clean_random"} | {f"cic_{p}" for p in S.PITFALL_PROTOCOLS}
    for p in cic:                                                           # CIC: fast + RF + best hybrid only
        assert models(p) == set(S.PLAN_FAST) | {"dlnid_fu2022"}, p
    # tier-3 cells (descriptive sensitivities) and Stage B2 cells are optional; tiers 1-2 and Stage C are required
    assert all(e["optional"] for k, e in P.items() if e["tier"] == 3 or e["stage"] == "B2")
    assert not any(e["optional"] for k, e in P.items() if e["tier"] in (1, 2) and e["stage"] in ("B", "C"))
    assert P[(S.ALL46, "tree_cnn_arya2025", 0, None)]["tier"] == 1         # [16]'s component is confirmatory
    assert P[(S.ALL46, "xgboost", 0, None)]["tier"] == 3                   # M5 sensitivity is descriptive
    assert P[("clean_temporal", "cnn_lstm_du2023", 0, "paper")]["tier"] == 3


def test_runs_classify_required_optional_and_unscheduled_cells(tmp_path):
    R = S.Runs(tmp_path, schedule=S.plan_cells(None))
    assert R.get("clean_temporal", "xgboost", 7) is None                   # required (tier 2), missing
    assert R.get("temporal_order_r1", "cnn_lstm_du2023", 0) is None         # optional (tier 3), not run
    assert R.get("p1_duplicates", "xgboost", 0, tag="asp") is None          # optional (Stage B2)
    assert R.get("p3b_oversample_train_only", "mlp_tuned", 7) is None       # not scheduled (pitfalls: seeds 0-4)
    assert R.get("clean_random", "dlnid_fu2022", 7) is None                 # not scheduled (deep: seeds 0-4)
    rep = R.report()
    assert rep["n_requested"] == 3 and rep["n_missing"] == 1 and rep["n_missing_optional"] == 2
    assert rep["missing"] == {"clean_temporal/xgboost": "7"}
    assert rep["missing_optional"] == {"temporal_order_r1/cnn_lstm_du2023": "0", "p1_duplicates/xgboost@asp": "0"}
    assert rep["not_scheduled"] == {"p3b_oversample_train_only/mlp_tuned": "7", "clean_random/dlnid_fu2022": "7"}
    assert rep["missing_by_tier"] == {"stage B tier 2": 1}
    assert R.sched_seeds("clean_random", "mlp_tuned", range(10)) == [0, 1, 2, 3, 4]
    assert R.sched_seeds("p3b_oversample_train_only", "mlp_tuned", range(10)) == [0, 1, 2, 3, 4]
    # audit mode (overridden seeds, run namespace tag 'smoke'): (protocol, model) membership, lowest tier
    A = S.Runs(tmp_path, tag="smoke", schedule=S.plan_cells(None), match_seeds=False)
    assert A.plan_entry("clean_random", "xgboost", 100)["tier"] == 1
    assert A.plan_entry("p3b_oversample_train_only", "mlp_tuned", 100)["tier"] == 1
    assert A.plan_entry("feb_forward", "cnn_akgun2022", 100) is None       # replicate: no components
    assert A.plan_entry("p1_duplicates", "lightgbm", 100, tag="asp")["optional"]


@pytest.mark.parametrize("family", ["rq1", "rq2", "p6", "rq3", "cic", "coverage"])
def test_families_on_an_empty_result_tree_report_missing_cells_cleanly(tmp_path, family):
    """No result exists: every family must finish without a section error, look up only scheduled cells, list the
    required and optional missing cells separately, and coverage must request exactly the run matrix."""
    res, (fj, fm) = S.run_family(family, results=tmp_path / "results", out_dir=tmp_path / "out", n_boot=50,
                                 n_perm=50)
    assert fj.exists() and fm.exists()
    assert "SECTION ERROR" not in fm.read_text(encoding="utf-8")
    inp = res["inputs"]
    assert inp["n_not_scheduled"] == 0, inp["not_scheduled"]
    assert inp["n_found"] == 0 and inp["n_requested"] == inp["n_missing"] + inp["n_missing_optional"]
    plan = S.plan_cells(S.read_best_hybrid())
    if family == "coverage":
        assert inp["n_requested"] == len(plan)
        assert inp["n_missing_optional"] == sum(e["optional"] for e in plan.values())
        assert res["summary"]["required_missing"] == inp["n_missing"]
    if family == "rq1":                                    # P3b now required for deep models; clean_random 5-9 not
        assert inp["missing"]["p3b_oversample_train_only/mlp_tuned"] == "0-4"
        assert inp["missing"]["clean_random/mlp_tuned"] == "0-4"
        assert inp["missing"]["clean_random/xgboost"] == "0-9"
        assert set(inp["missing_optional"]) == {f"{p}/{m}@asp" for p in S.PITFALL_PROTOCOLS
                                                 for m in ("xgboost", "lightgbm")}
    if family == "rq2":
        assert inp["missing"]["clean_temporal/cnn_akgun2022"] == "0-4"
        assert inp["missing"]["clean_temporal/cnn_lstm_du2023"] == "0-9"
        assert not any(k.startswith("feb_forward/") and "__" in k for k in inp["missing"])
    assert res["load_failures"]["n"] == 0                  # nothing exists, so nothing failed to load


# =============================================================================== 2026-12-16 fixes (audit + review)
# ---- B2: seed-level t-interval as the verdict basis of external AUROC contrasts
def test_seed_t_test_matches_hand_computation():
    x = [0.10, 0.12, 0.09, 0.11, 0.13]                      # mean 0.11, s^2 = 2.5e-4
    se = math.sqrt(2.5e-4 / 5)
    r = S.seed_t_test(x)
    q = sps.t.ppf(0.975, 4)
    assert r["estimate"] == pytest.approx(0.11) and r["df"] == 4 and r["se"] == pytest.approx(se)
    assert r["ci"] == pytest.approx([0.11 - q * se, 0.11 + q * se])
    assert r["ci"] == pytest.approx(S.t_interval(x))
    assert r["p_two_sided_zero"] == pytest.approx(2 * sps.t.sf(0.11 / se, 4))
    assert r["p_worse_margin"] == pytest.approx(sps.t.cdf((0.11 + S.ROPE) / se, 4))    # H0: diff >= -margin
    assert "error" in S.seed_t_test([0.1])


def test_seed_t_basis_replaces_a_coarse_5_seed_bootstrap():
    """The audit-B2 situation: the 5-seed percentile bootstrap excludes 0, the seed t-interval does not; after
    seed_t_basis the governing interval / p is the t one and the bootstrap is kept as secondary information."""
    d = [0.17, 0.12, -0.02, 0.10, 0.02]
    a, b = S.fixed_arm(list(range(5)), [0.8 + x for x in d]), S.fixed_arm(list(range(5)), [0.8] * 5)
    r = S.crossed_bootstrap({"a": a, "b": b}, {"a-b": {"a": 1, "b": -1}}, 1, n_boot=10000)["a-b"]
    boot_ci = list(r["ci"])
    assert boot_ci[0] > 0                                                  # bootstrap: 'excludes 0'
    S.seed_t_basis(r)
    assert r["ci"] == pytest.approx(S.t_interval(d)) and r["ci"][0] < 0    # t-interval: includes 0
    assert r["ci_bootstrap_seeds"] == pytest.approx(boot_ci)
    assert r["bootstrap_seeds"]["ci"] == pytest.approx(boot_ci)
    assert r["p_two_sided_zero"] == pytest.approx(S.seed_t_test(d)["p_two_sided_zero"])
    assert r["p_two_sided_zero"] > 0.05 and r["df"] == 4
    assert "seed t-interval" in r["verdict_basis"]


def test_p_worse_margin_in_t_and_bootstrap_summaries():
    r = S.nb_paired([-0.05, -0.04, -0.06, -0.05, -0.03])
    assert r["p_worse_margin"] == pytest.approx(sps.t.cdf((r["estimate"] + S.ROPE) / r["se"], r["df"]))
    b = S.boot_summary(0.0, np.array([-0.05, -0.03, -0.01, 0.0, 0.01]))
    assert b["p_worse_margin"] == pytest.approx((1 + 3) / 6)                # (1 + #{>= -0.02}) / (R + 1)
    z = S.nb_paired([-0.05, -0.05, -0.05])                                  # (near-)zero variance, below -margin
    assert z["p_worse_margin"] == pytest.approx(0.0, abs=1e-12)


# ---- reviewer M5: one mechanical verdict function
def test_verdict_precedence_order_and_governance():
    VP, m, a1 = S.verdict_precedence, S.ROPE, S.ALPHA_ONE_SIDED
    assert VP(0.01, 0.01, (-0.1, 0.1)) == "better"                          # better beats worse
    assert VP(0.5, 0.01, (-0.1, 0.1)) == "worse"
    assert VP(0.01, 0.9, (0.001, 0.015)) == "better"                        # Holm significance beats equivalence
    assert VP(0.5, 0.5, (-0.01, 0.015)) == "equivalent"
    assert VP(0.5, 0.5, (-0.05, 0.015)) == "not better"
    assert VP(0.5, 0.5, (-0.05, 0.015), two_sided=True) == "inconclusive"   # no 'not better' for two-sided rows
    assert VP(0.5, 0.5, (-0.01, 0.05)) == "inconclusive"
    # interval clears +margin but the Holm p does not: NOT 'better' (Holm governs significance)
    assert VP(a1 + 1e-6, 0.9, (m + 0.001, m + 0.05)) == "inconclusive"
    assert VP(None, None, None) is None
    assert VP(None, None, (-0.01, 0.01)) == "equivalent"
    assert S.VERDICT_ORDER == ("better", "worse", "equivalent", "not better", "inconclusive")


def test_apply_precedence_holm_by_hand_and_counts():
    rows = [dict(p_one_sided_margin=0.001, p_worse_margin=0.999, ci=[0.03, 0.06]),
            dict(p_one_sided_margin=0.999, p_worse_margin=0.004, ci=[-0.08, -0.03]),
            dict(p_one_sided_margin=0.6, p_worse_margin=0.6, ci=[-0.01, 0.01]),
            dict(p_one_sided_margin=0.4, p_worse_margin=0.3, ci=[-0.03, 0.05])]
    vc = S.apply_precedence(rows)
    assert [r["holm_p_better"] for r in rows] == pytest.approx([0.004, 1.0, 1.0, 1.0])   # 0.001*4; rest capped
    # sorted 0.004*4 = 0.016, 0.3*3 = 0.9, 0.6*2 -> 1, then max(1, 0.999) = 1 (monotone step-down)
    assert [r["holm_p_worse"] for r in rows] == pytest.approx([1.0, 0.016, 1.0, 0.9])
    assert [r["verdict"] for r in rows] == ["better", "worse", "equivalent", "inconclusive"]
    assert vc["n_inconclusive"] == 1 and vc["n_rows"] == 4
    assert vc["counts"] == {"better": 1, "worse": 1, "equivalent": 1, "inconclusive": 1}
    d = [dict(p_one_sided_margin=0.02, p_worse_margin=0.9, ci=[0.021, 0.05]) for _ in range(3)]
    S.apply_precedence(d, adjust=False)                                    # descriptive: unadjusted p
    assert all(r["verdict"] == "better" and r["unadjusted_p_better"] == 0.02 for r in d)


# ---- audit M1: sub-chance external AUROC
def test_inversion_flag_and_distance_from_chance():
    inv = S.inversion([0.24, 0.26, 0.25, 0.27, 0.23])
    assert inv["inverted"] and inv["abs_auroc_minus_half"] == pytest.approx(0.25) and inv["ci_t"][1] < 0.5
    near = S.inversion([0.45, 0.55, 0.48, 0.52, 0.40])                      # mean < 0.5 but CI reaches 0.5
    assert near["auroc"] < 0.5 and not near["inverted"]
    assert not S.inversion([0.7, 0.72, 0.69])["inverted"]
    assert S.inversion([])["inverted"] is None


def test_contrast_with_an_inverted_arm_is_never_better():
    seeds = [0, 1, 2, 3, 4]
    vals = {"L0:xgboost": dict(zip(seeds, [0.90, 0.91, 0.89, 0.92, 0.90])),
            "L1:xgboost": dict(zip(seeds, [0.30, 0.31, 0.29, 0.32, 0.30]))}
    row = dict(estimate=0.6, ci=[0.58, 0.62])
    row.update(S.contrast_inversion(vals, "L0", "L1", ["xgboost"], seeds))
    assert row["inverted_arms"] == ["L1"] and row["models_inverted"] == {"L0": [], "L1": ["xgboost"]}
    assert row["auroc_arm_b"]["abs_auroc_minus_half"] == pytest.approx(0.196)
    assert row["separability_contrast"]["estimate"] == pytest.approx(0.904 - 0.5 - 0.196)
    S.ladder_verdict(row, 1e-6)
    assert row["verdict"] == S.INVERTED_LABEL and row["verdict_statistical"] == "better"
    plain = S.ladder_verdict(dict(estimate=-0.1, ci=[-0.15, -0.05]), 0.001)
    assert plain["verdict"] == "worse" and "verdict_statistical" not in plain


# ---- audit B1: distinct-vector view (Amendment 2.2)
def _run(flow, distinct, fpr=0.6):
    rules = dict(max_ba=dict(benign_fpr=fpr))
    return dict(metrics=dict(external=dict(ton_iot=dict(auroc=flow, rules=rules,
                                                        distinct=dict(auroc=distinct, rules=rules)))))


def test_external_auroc_reads_both_views():
    r = _run(0.307, 0.658)
    assert S.external_auroc(r, "ton_iot", "flow") == pytest.approx(0.307)
    assert S.external_auroc(r, "ton_iot", "distinct") == pytest.approx(0.658)
    assert S.external_auroc(r, "cicids2018", "flow") is None and S.external_auroc(None, "ton_iot") is None
    assert S.external_auroc(_run(float("nan"), 0.6), "ton_iot") is None
    with pytest.raises(KeyError):
        S.external_auroc(r, "ton_iot", "raw")


def _write_metrics(root, protocol, model, seed, external, metrics=None, classes=("Benign", "A")):
    """A minimal metrics.json that passes the version / protocol checks (synthetic; tests only)."""
    import json
    from src.protocol import PROTOCOLS
    d = root / protocol / model / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    m = dict(train_version=S.TRAIN_VERSION, data=dict(version=S.DATA_VERSION, protocol=PROTOCOLS[protocol].to_dict(),
                                                      classes=list(classes)),
             metrics=dict(external=external, **(metrics or {})))
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")


def _cm2(a, n=50):
    k = int(round(a * n))
    return np.array([[k, n - k], [n - k, k]])


def test_rq2_governing_verdict_can_say_worse_and_reports_counts_and_mde(tmp_path, monkeypatch):
    """Synthetic F-RQ2: a hybrid far below the tuned tree must get the governing verdict 'worse' (the legacy Holm-TOST
    labels had no 'worse' and said 'not better'); verdict_holm is the same governing verdict; counts and MDE exist."""
    acc = {"cnn_lstm_du2023": 0.55, "cnn_lstm_du2023__convonly": 0.56, "cnn_lstm_du2023__reconly": 0.50,
           "xgboost": 0.90, "mlp_tuned": 0.60}
    for m, a in acc.items():
        for s in range(5):
            _write_metrics(tmp_path / "results", "clean_temporal", m, s, {},
                           metrics=dict(val=dict(adj=dict(confusion=_cm2(a).tolist()))))

    def fake_get(self, protocol, model, seed, part="test", tag=None):
        if self.runs.get(protocol, model, seed, tag) is None:
            return None
        cm = np.stack([_cm2(acc[model] + 0.02 * ((b % 3) - 1) + 0.004 * seed) for b in range(6)])
        return dict(blocks=np.arange(6), cm=cm, rows_sha="same", bin=np.zeros((6, 3, 4)), audit={})
    monkeypatch.setattr(S.BlockCache, "get", fake_get)
    res, (fj, fm) = S.run_family("rq2", results=tmp_path / "results", out_dir=tmp_path / "out", n_boot=2000,
                                 n_perm=50)
    ct = res["clean_temporal"]
    assert "section_error" not in ct, ct.get("traceback")
    b15 = ct["blocks"]["15"]
    row = next(r for r in b15["confirmatory"] if r["hybrid"] == "cnn_lstm_du2023"
               and r["comparator_type"] == "best tree")
    assert row["comparator"] == "xgboost" and row["estimate"] < -0.3
    assert row["verdict"] == "worse" and row["verdict_holm"] == "worse"
    assert row["verdict_holm_tost_legacy"] == "not better"
    assert row["holm_p_worse"] < S.ALPHA_ONE_SIDED and row["mde"]["holm_first_step"]["m_tests"] == 12
    assert all(r.get("verdict") in S.VERDICT_ORDER + (None,) for r in b15["confirmatory"])
    vc = b15["verdict_counts"]["confirmatory"]
    assert vc["n_rows"] == 12 and vc["counts"].get("worse", 0) >= 1 and "n_inconclusive" in vc
    assert b15["mde_summary"]["m_tests"] == 12 and b15["mde_summary"]["n_with_se"] >= 1
    assert ct["trigger_equal_budget_component_search"] is False
    md = fm.read_text(encoding="utf-8")
    assert "VERDICT (governing)" in md and "inconclusive verdicts" in md


def test_rq3_flags_contrasts_whose_verdict_differs_between_views(tmp_path):
    """Synthetic ladder results: per flow, removing TTL drives the trees' ToN AUROC below chance (L1 ~ 0.30); on
    distinct vectors it stays above chance. The per-flow L0-L1 contrast must be 'inverted ranking', the distinct one a
    plain verdict, and the contrast must be flagged as view-dependent."""
    rng = np.random.default_rng(0)
    flow = dict(L0=0.85, L1=0.30, L2=0.31, ctrl2=0.84, ctrl5=0.83)
    dist = dict(L0=0.70, L1=0.66, L2=0.60, ctrl2=0.70, ctrl5=0.69)
    for rung, p in S.RUNGS.items():
        for m in S.TREE_FAMILY:
            for s in range(5):
                f, dd = flow[rung] + rng.normal(0, 0.01), dist[rung] + rng.normal(0, 0.01)
                _write_metrics(tmp_path / "results", p, m, s,
                               dict(ton_iot=_run(f, dd)["metrics"]["external"]["ton_iot"]))
    res, (fj, fm) = S.run_family("rq3", results=tmp_path / "results", out_dir=tmp_path / "out", n_boot=300, n_perm=50)
    lad = res["ladder"]
    assert "section_error" not in lad, lad.get("traceback")
    key = ("ton_iot_auroc", "trees", "L0-L1")
    fr = next(r for r in lad["confirmatory"] if (r["outcome"], r["family"], r["contrast"]) == key)
    dr = next(r for r in lad["confirmatory_distinct"] if (r["outcome"], r["family"], r["contrast"]) == key)
    assert fr["view"] == "flow" and dr["view"] == "distinct"
    assert fr["inverted_arms"] == ["L1"] and fr["verdict"] == S.INVERTED_LABEL and fr["verdict_statistical"] == "better"
    assert dr["inverted_arms"] == [] and dr["verdict"] != S.INVERTED_LABEL
    assert fr["view_verdict_differs"] and dr["view_verdict_differs"]
    assert "seed t-interval" in fr["verdict_basis"] and fr["ci_bootstrap_seeds"] is not None
    assert fr["df"] == 4 and fr["ci"] == pytest.approx(S.t_interval(fr["per_seed"]))
    vc = lad["view_comparison"]
    row = next(x for x in vc["rows"] if (x["outcome"], x["family"], x["contrast"]) == key)
    assert row["verdict_differs"] and row["flag"] == "VIEW-DEPENDENT CONCLUSION" and vc["n_differ"] >= 1
    lv = {(r["rung"], r["family"]): r for r in lad["levels"] if r["outcome"] == "ton_iot_auroc"}
    assert lv[("L1", "trees")]["inverted"] and not lv[("L0", "trees")]["inverted"]
    assert sorted(lv[("L1", "trees")]["models_inverted"]) == sorted(S.TREE_FAMILY)
    assert not any(r["inverted"] for r in lad["levels_distinct"] if r.get("inverted") is not None)
    for k in ("confirmatory", "confirmatory_distinct", "descriptive", "descriptive_distinct"):
        assert "n_inconclusive" in lad["verdict_counts"][k]
    et = res["external_transfer"]
    assert et["n_inverted_levels"]["flow"] == 3 * 2 and et["n_inverted_levels"]["distinct"] == 0   # L1, L2 x 3 trees
    pm = [r for r in et["contrasts"] if r["view"] == "flow" and r["contrast"] == "L0-L1"]
    assert len(pm) == 3 and all(r["verdict"] == S.INVERTED_LABEL and r["view_verdict_differs"] for r in pm)
    sg = res["sign_agreement"]
    assert len(sg["rows"]) == len(sg["rows_distinct"]) == 12
    assert all(r["agree_in_sign"] is False for r in sg["rows"])            # no association data: never agrees
    assert all(r["association_outcome"].endswith("_distinct") for r in sg["rows_distinct"]
               if not r["outcome"].startswith("february"))
    md = fm.read_text(encoding="utf-8")
    assert "VIEW-DEPENDENT CONCLUSION" in md and S.INVERTED_LABEL in md and "SECTION ERROR" not in md
    assert res["inputs"]["n_not_scheduled"] == 0


# ---- audit M6: Clopper-Pearson per seed, never pooled across seeds
def test_recall_report_is_per_seed_and_does_not_pool_intervals():
    cms = {0: np.array([[50, 0], [4, 16]]), 1: np.array([[50, 0], [6, 14]]), 2: np.array([[50, 0], [5, 15]])}
    rep = S.recall_report(cms, [1], ["Benign", "Worms"])["Worms"]
    for s, (k, n) in {"0": (16, 20), "1": (14, 20), "2": (15, 20)}.items():
        assert rep["per_label"][s]["ci"] == pytest.approx(list(S.clopper_pearson(k, n)))
    sm = rep["seed_summary"]
    assert sm["n_seeds"] == 3 and sm["recall_median"] == pytest.approx(0.75)
    assert sm["recall_min"] == pytest.approx(0.70) and sm["recall_max"] == pytest.approx(0.80)
    assert sm["ci_median_bounds"] == pytest.approx(list(S.clopper_pearson(15, 20)))       # median seed = 15/20
    assert sm["ci_envelope"] == pytest.approx([S.clopper_pearson(14, 20)[0], S.clopper_pearson(16, 20)[1]])
    assert sm["n_per_seed_min"] == sm["n_per_seed_max"] == 20 and sm["flows_distinct"]
    assert "ci" not in rep["pooled"] and rep["pooled"]["k"] == 45 and rep["pooled"]["n"] == 60
    lo, hi = S.clopper_pearson(45, 60)                       # what the old pooled interval would have said:
    assert hi - lo < np.diff(sm["ci_median_bounds"])[0]      # narrower than any honest per-seed interval
    assert not S.recall_report(cms, [1], flows_distinct=False)["1"]["seed_summary"]["flows_distinct"]


def test_flows_distinct_by_protocol():
    assert S._flows_distinct("clean_random") and S._flows_distinct("clean_temporal")
    assert S._flows_distinct("fx_p2_p3") and S._flows_distinct("cic_p2_prefit")
    for p in ("p1_duplicates", "all_leaky", "fx_p1_p2", "fx_p1_p3_p5", "cic_p1_duplicates", "cic_all_leaky"):
        assert not S._flows_distinct(p), p


# ---- audit M7: no silent drops
def test_failure_index_and_row_flags():
    class _R:
        load_errors = {"clean_random/xgboost/seed3/metrics.json": "ValueError()"}

    class _B:
        errors = {"clean_temporal/lightgbm/seed1/test": "MemoryError()"}
    idx = S._failure_index(_R(), _B())
    assert set(idx) == {("clean_random", "xgboost"), ("clean_temporal", "lightgbm")}
    rows = [dict(verdict="better", models=["xgboost"]), dict(verdict="worse", models=["random_forest"])]
    n = S.flag_not_reportable(rows, lambda r: [("clean_random", m) for m in r["models"]], idx)
    assert n == 1
    assert rows[0]["verdict"] == S.NOT_REPORTABLE and rows[0]["verdict_if_reportable"] == "better"
    assert rows[0]["reportable"] is False and rows[0]["load_failures"] == ["clean_random/xgboost/seed3/metrics.json"]
    assert rows[1]["verdict"] == "worse" and "not_reportable" not in rows[1]
    assert S.verdict_counts(rows)["n_not_reportable"] == 1


def test_unreadable_metrics_json_is_printed_and_makes_the_family_not_reportable(tmp_path, capsys):
    d = tmp_path / "results" / "clean_random" / "xgboost" / "seed0"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text("{ truncated", encoding="utf-8")
    res, (fj, fm) = S.run_family("rq1", results=tmp_path / "results", out_dir=tmp_path / "out", n_boot=50, n_perm=50)
    out = capsys.readouterr().out
    assert "LOAD FAILURE clean_random/xgboost/seed0/metrics.json" in out and "NOT REPORTABLE" in out
    lf = res["load_failures"]
    assert lf["n"] == 1 and "clean_random/xgboost/seed0/metrics.json" in lf["files"]
    assert res["settings"]["reportable"] is False and "failed to load" in res["settings"]["not_reportable_reason"]
    assert "NOT REPORTABLE: 1 run file(s) failed to load" in fm.read_text(encoding="utf-8")


def test_block_cache_failure_is_printed_counted_and_not_reportable(tmp_path, capsys, monkeypatch):
    """A run whose outputs.npz cannot be read (e.g. a MemoryError or a truncated file) used to vanish from the
    analysis; it must now be printed, counted, and the family marked NOT REPORTABLE."""
    _write_metrics(tmp_path / "results", "clean_temporal", "xgboost", 0, {})
    (tmp_path / "results" / "clean_temporal" / "xgboost" / "seed0" / "outputs.npz").write_bytes(b"not an npz")
    monkeypatch.setattr(S.BlockCache, "_store_arrays", lambda self: (np.zeros(1), np.zeros(1), {0: 0}))
    res, (fj, fm) = S.run_family("p6", results=tmp_path / "results", out_dir=tmp_path / "out", n_boot=50, n_perm=50)
    out = capsys.readouterr().out
    assert "BLOCK CACHE FAILURE clean_temporal/xgboost/seed0/" in out
    assert res["load_failures"]["n"] >= 1 and res["settings"]["reportable"] is False
    assert any(k.startswith("clean_temporal/xgboost/seed0/") for k in res["load_failures"]["files"])
    assert "NOT REPORTABLE" in fm.read_text(encoding="utf-8")


# ---- reviewer M6: minimum detectable effect
def test_mde_normal_closed_form_and_margin():
    r = S.min_detectable_effect(1.0)               # normal: ~ z_.975 + z_.80; exact also counts the 2nd (tiny) tail
    d = r["two_sided_vs_zero"]
    assert d == pytest.approx(sps.norm.ppf(0.975) + sps.norm.ppf(0.8), abs=1e-4)
    z = sps.norm.ppf(0.975)
    assert sps.norm.sf(z - d) + sps.norm.cdf(-z - d) == pytest.approx(0.80, abs=1e-9)
    r = S.min_detectable_effect(0.01, margin=0.02)  # one-sided: exactly margin + (z_.975 + z_.80) se
    assert r["one_sided_vs_margin"] == pytest.approx(0.02 + 0.01 * (sps.norm.ppf(0.975) + sps.norm.ppf(0.8)),
                                                     abs=1e-8)
    assert S.min_detectable_effect(None)["two_sided_vs_zero"] is None
    assert S.min_detectable_effect(0.0, 4)["two_sided_vs_zero"] is None


def test_mde_noncentral_t_has_the_requested_power_and_orders_sensibly():
    se, df, m = 0.01, 4, 12
    r = S.min_detectable_effect(se, df, m_tests=m)
    c = sps.t.ppf(1 - 0.05 / m / 2, df)
    nc = r["two_sided_vs_zero"] / se
    assert sps.nct.sf(c, df, nc) + sps.nct.cdf(-c, df, nc) == pytest.approx(0.80, abs=1e-8)
    assert r["two_sided_vs_zero"] > S.min_detectable_effect(se, df)["two_sided_vs_zero"]      # Holm step stricter
    assert S.min_detectable_effect(se, 30)["two_sided_vs_zero"] < S.min_detectable_effect(se, 4)["two_sided_vs_zero"]
    rows = [dict(se=0.01, df=4), dict(se=0.02, df=4), dict(se=None, df=4)]
    summ = S.attach_mde(rows, 3, margin=S.ROPE)
    assert summ["n_with_se"] == 2 and rows[2]["mde"]["unadjusted"]["one_sided_vs_margin"] is None
    assert summ["unadjusted"]["max"] == pytest.approx(rows[1]["mde"]["unadjusted"]["one_sided_vs_margin"])
    b = [dict(boot_sd=0.01)]
    S.attach_mde(b, 1, bootstrap=True)
    assert b[0]["mde"]["unadjusted"]["two_sided_vs_zero"] == pytest.approx(
        0.01 * S.min_detectable_effect(1.0)["two_sided_vs_zero"], rel=1e-9)        # bootstrap SD, normal reference
    assert b[0]["mde"]["se_basis"].startswith("crossed-bootstrap SD")


# ---- reviewer M3: mechanical RQ3 sign rule
def test_sign_rule_truth_table():
    SR = S.sign_rule
    assert SR(0.05, 0.001, [0.1, 0.9])["agree_in_sign"] is True
    assert SR(-0.05, 0.001, [-0.9, -0.1])["agree_in_sign"] is True
    assert SR(0.05, 0.2, [0.1, 0.9])["agree_in_sign"] is False                # ladder not Holm-significant
    assert SR(0.05, 0.001, [-0.1, 0.9])["agree_in_sign"] is False             # slope CI includes 0
    assert SR(0.05, 0.001, [-0.9, -0.1])["agree_in_sign"] is False            # opposite signs
    assert SR(None, None, None)["agree_in_sign"] is False
    r = SR(0.05, 0.001, [-0.9, -0.1])
    assert (r["ladder_sign"], r["slope_sign"], r["ladder_excludes_0"], r["slope_excludes_0"]) == ("+", "-", True, True)


def _mundlak_data(slope, seed=3, M=8):
    rng = np.random.default_rng(seed)
    share = rng.uniform(0.1, 0.9, size=(M, 3))
    cov = rng.uniform(0.4, 0.8, size=(M, 3))
    fam = np.array([0] * (M // 2) + [1] * (M - M // 2))
    y = 0.2 + slope * share.mean(1, keepdims=True) + 0.1 * cov + rng.normal(0, 0.05, size=(M, 3))
    return share, y, cov, fam


@pytest.mark.parametrize("slope", [0.0, 0.6])
def test_mundlak_between_ci_inverts_the_permutation_test(slope):
    """The governing between-slope interval is the set of b0 the pre-registered within-family permutation test does
    not reject: brute force = the same test run on y - b0 * sbar (whose observed slope is beta - b0)."""
    share, y, cov, fam = _mundlak_data(slope)
    cl = np.array(list("abcdefgh"))
    r = S.mundlak_test(share, y, cov, fam, clusters=cl, n_perm=1000)        # 4! x 4! = 576 perms: exact
    assert r["permutation_exact"]
    lo, hi = r["between_ci"]
    assert lo <= r["between"] <= hi
    sbar = share.mean(1, keepdims=True)
    p_at = lambda b0: S.mundlak_test(share, y - b0 * sbar, cov, fam, n_perm=1000)["p_permutation_between"]
    assert p_at(0.0) == pytest.approx(r["p_permutation_between"])
    eps = 1e-3 * (hi - lo) if np.isfinite(hi - lo) else 1e-3
    for b in (lo, hi):
        if np.isfinite(b):
            inside = b + eps if b == lo else b - eps
            outside = b - eps if b == lo else b + eps
            assert p_at(inside) >= 0.05 and p_at(outside) < 0.05
    assert (r["p_permutation_between"] < 0.05) == (not lo <= 0.0 <= hi)       # excludes 0 <=> permutation p < alpha
    # secondary CR1-t interval with df_between = min(G - 1, M - k_b); k_b = intercept, between, covariate, 1 FE
    assert r["between_ci_df"] == min(8 - 1, 8 - 4)
    q, se = sps.t.ppf(0.975, r["between_ci_df"]), r["se_cluster_robust"]["between"]
    assert r["between_se"] == pytest.approx(se)
    assert r["between_ci_cr1"] == pytest.approx([r["between"] - q * se, r["between"] + q * se])
    assert r["between_mde"]["two_sided_vs_zero"] > 0 and r["between_mde"]["se_basis"]


def test_sign_rows_use_the_distinct_association_for_the_distinct_view():
    ladder = [dict(outcome="ton_iot_auroc", view="distinct", family="trees", contrast="L0-L1", estimate=0.05,
                   holm_p=0.001, direction="+", verdict="better", ci=[0.02, 0.08]),
              dict(outcome="february_novel_macro_f1", view="flow", family="trees", contrast="L0-L1", estimate=0.05,
                   holm_p=0.001, direction="+", verdict="better", ci=[0.02, 0.08])]
    assoc = {"ton_iot_auroc": dict(between=-0.4, between_ci=[-0.7, -0.1]),
             "ton_iot_auroc_distinct": dict(between=0.4, between_ci=[0.1, 0.7]),
             "february_novel_macro_f1": dict(between=0.3, between_ci=[-0.1, 0.7])}
    rows = S._sign_rows(ladder, assoc, distinct=True)
    assert rows[0]["association_outcome"] == "ton_iot_auroc_distinct" and rows[0]["agree_in_sign"] is True
    assert rows[1]["association_outcome"] == "february_novel_macro_f1" and rows[1]["agree_in_sign"] is False
    assert "includes 0" in rows[1]["conclusion"]
    flow = S._sign_rows(ladder[:1], assoc)                                  # per-flow view: opposite sign
    assert flow[0]["agree_in_sign"] is False and "disagree" in flow[0]["conclusion"]
    inv = S._sign_rows([dict(ladder[0], verdict=S.INVERTED_LABEL)], assoc, distinct=True)
    assert inv[0]["agree_in_sign"] is True and "inverted ranking" in inv[0]["conclusion"]
