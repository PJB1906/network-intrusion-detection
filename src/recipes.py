"""Equal-budget hyper-parameter search spaces (design v5.1; review C3).

Every tunable model gets B = 12 candidate configurations. Candidate 0 is always the 'anchor' (the paper's own setting
where it exists, otherwise a standard default), candidates 1..11 are drawn from the model's space with a fixed RNG
seeded by the model name, so the candidate list is reproducible and identical across families and seeds.
Components ([3]/[4]/[5]/[8] ablations and [13]'s baselines) are evaluated on their PARENT's candidate list and select on
their OWN validation score (shared candidate set, separate selection; critique validity-[3]).
Selection criterion: validation macro-F1 over the supported classes (>= 30 validation flows) after the validation-fitted
Menon logit adjustment (one parameter). Test scores are logged for P4 emulation only and never used for decisions.
"""
import hashlib, json, math
import numpy as np

B = 12
SEARCH_SEED = 100                    # tuning/pilot seeds are disjoint from the reported seeds 0-9

DL_PAPER = {   # anchor = the paper's own training recipe where reported (batch capped at 1024 for speed is NOT applied)
    "cnn_lstm_du2023": dict(lr=1e-3, batch=1024),
    "cnn_bilstm_bensaid2023": dict(lr=1e-3, batch=128, l2mult=1.0),
    "dlnid_fu2022": dict(lr=5e-4, batch=1024),
    "inception_akgun2022": dict(lr=3e-4, batch=32),
    "cnn_lstm_blocks_halbouni2022": dict(lr=1e-3, batch=1024),
    "tree_cnn_arya2025": dict(lr=1e-3, batch=1024),
    "mlp_tuned": dict(lr=1e-3, batch=1024, layers=3, width=128, dropout=0.1),
}
PAPER_EPOCHS = {"cnn_lstm_du2023": 50, "cnn_bilstm_bensaid2023": 20, "inception_akgun2022": 500,
                "cnn_lstm_blocks_halbouni2022": 5}          # fidelity arm (critique validity-[16]); else early stopping


def _rng(name):
    return np.random.default_rng(int(hashlib.sha1(name.encode()).hexdigest()[:8], 16))


def _logu(r, lo, hi):
    return float(math.exp(r.uniform(math.log(lo), math.log(hi))))


def _dl_space(name, r):
    c = dict(lr=_logu(r, 1e-4, 3e-3), batch=int(r.choice([256, 512, 1024])), wd=float(r.choice([0.0, 1e-5, 1e-4])),
             beta=float(r.choice([0.0, 0.5, 1.0])))
    if name == "cnn_bilstm_bensaid2023":
        c["l2mult"] = float(r.choice([1.0, 0.01, 0.0]))
    if name == "mlp_tuned":
        c.update(layers=int(r.choice([2, 3, 4])), width=int(r.choice([64, 128, 256])),
                 dropout=float(r.choice([0.0, 0.1, 0.3])))
    return c


def _tab_space(name, r):
    if name == "xgboost":
        return dict(max_depth=int(r.integers(4, 13)), min_child_weight=float(r.choice([1, 2, 5, 10])),
                    subsample=float(r.uniform(0.6, 1.0)), colsample_bytree=float(r.uniform(0.6, 1.0)),
                    learning_rate=_logu(r, 0.03, 0.3), beta=float(r.choice([0.0, 0.5, 1.0])))
    if name == "lightgbm":
        return dict(num_leaves=int(r.choice([15, 31, 63, 127, 255])), min_child_samples=int(r.choice([10, 20, 50, 100])),
                    subsample=float(r.uniform(0.6, 1.0)), colsample_bytree=float(r.uniform(0.6, 1.0)),
                    learning_rate=_logu(r, 0.03, 0.3), beta=float(r.choice([0.0, 0.5, 1.0])))
    if name == "random_forest":
        return dict(max_features=["sqrt", 0.3, 0.5][int(r.integers(0, 3))],
                    min_samples_leaf=int(r.choice([1, 2, 5, 10])), max_depth=[None, 25][int(r.integers(0, 2))],
                    beta=float(r.choice([0.0, 0.5, 1.0])))
    if name == "logistic_regression":
        return dict(C=_logu(r, 1e-3, 10.0), beta=float(r.choice([0.0, 0.5, 1.0])))
    if name == "shallow_tree":
        return dict(max_depth=int(r.choice([1, 2, 3, 4])), min_samples_leaf=int(r.choice([1, 10, 100])),
                    beta=float(r.choice([0.0, 0.5, 1.0])))
    raise KeyError(name)


TAB_ANCHOR = {
    "xgboost": dict(max_depth=6, min_child_weight=1.0, subsample=1.0, colsample_bytree=1.0, learning_rate=0.1, beta=1.0),
    "lightgbm": dict(num_leaves=31, min_child_samples=20, subsample=1.0, colsample_bytree=1.0, learning_rate=0.1,
                     beta=1.0),
    "random_forest": dict(max_features="sqrt", min_samples_leaf=1, max_depth=None, beta=1.0),
    "logistic_regression": dict(C=1.0, beta=1.0),
    "shallow_tree": dict(max_depth=4, min_samples_leaf=1, beta=1.0),
}
UNTUNED = {"ttl_rule", "dummy", "knn1"}


def candidates(name, parent=None):
    """The B candidate configurations of a model (components use their parent's list)."""
    from .models_dl import REGISTRY
    base = parent or name
    if base in REGISTRY:
        anchor = dict(dict(wd=0.0, beta=1.0, l2mult=1.0) if base == "cnn_bilstm_bensaid2023" else dict(wd=0.0, beta=1.0),
                      **DL_PAPER.get(base, dict(lr=REGISTRY[base]["lr"], batch=1024)))
        r = _rng(base)
        return [anchor] + [_dl_space(base, r) for _ in range(B - 1)]
    if base in UNTUNED:
        return [{}]
    r = _rng(base)
    return [dict(TAB_ANCHOR[base])] + [_tab_space(base, r) for _ in range(B - 1)]


def config_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def class_weights(y, n_classes, beta):
    """w_c = (N / (C_present * n_c)) ** beta; beta = 1 balanced, beta = 0 unweighted; 0 for absent classes."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    present = counts > 0
    w = np.zeros(n_classes)
    w[present] = (counts.sum() / (present.sum() * counts[present])) ** beta
    return w
