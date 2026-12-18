"""Decision rules fitted on VALIDATION only (design v5.1; review C3 + methods critique [10], [11]).

Scores are carried in log space for every model:
  logp     (n, C) float64 log class probabilities (from logits/margins where the model has them; smoothed otherwise)
  logodds  (n,)   attack log-odds = logsumexp(logp[:, 1:]) - logp[:, 0]   (finite for every model)
Multi-class rule: Menon et al. (2021) post-hoc logit adjustment, ONE parameter tau:
  pred = argmax_c (logp_c - tau * log pi_c), pi = training class priors, tau chosen on a grid in [0, 2] to maximise
  validation macro-F1 over the classes with >= MIN_SUPPORT validation flows (pre-registered support rule).
Binary rules: thresholds on the attack log-odds for (a) maximum validation balanced accuracy and (b) validation FPR
targets 1e-3 and 1e-4 with a Neyman-Pearson RANDOMISED rule at the threshold (ties broken with probability gamma), so
every model operates at the target FPR in expectation; the achieved validation FPR and the number of validation false
positives behind each threshold are recorded.
"""
import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import f1_score

MIN_SUPPORT = 30
TAU_GRID = np.round(np.arange(0.0, 2.0001, 0.1), 3)
FPR_TARGETS = (1e-3, 1e-4)
PROB_SMOOTH = 1e-4             # for models without margins (RF, trees, 1-NN, dummy): p' = (p + e) / (1 + C e)


def smooth_logp(proba):
    c = proba.shape[1]
    return np.log((np.asarray(proba, np.float64) + PROB_SMOOTH) / (1.0 + c * PROB_SMOOTH))


def log_softmax(z):
    z = np.asarray(z, np.float64)
    return z - logsumexp(z, axis=1, keepdims=True)


def attack_logodds(logp):
    return logsumexp(logp[:, 1:], axis=1) - logp[:, 0]


def supported_classes(y, n_classes, min_support=MIN_SUPPORT):
    return [c for c, n in enumerate(np.bincount(y, minlength=n_classes)) if n >= min_support]


def fit_tau(logp_val, y_val, log_prior, min_support=MIN_SUPPORT):
    """Menon logit adjustment: pick tau on validation macro-F1 over supported classes (ties -> smallest tau)."""
    labels = supported_classes(y_val, logp_val.shape[1], min_support)
    best_tau, best = 0.0, -1.0
    for tau in TAU_GRID:
        pred = np.argmax(logp_val - tau * log_prior, axis=1)
        s = f1_score(y_val, pred, labels=labels, average="macro", zero_division=0)
        if s > best + 1e-12:
            best, best_tau = s, float(tau)
    return dict(tau=best_tau, val_macro_f1_supported=float(best), supported=labels)


def predict_adjusted(logp, log_prior, tau):
    return np.argmax(logp - tau * log_prior, axis=1)


def _ba(yb, pred):
    tpr = (pred[yb == 1] == 1).mean() if (yb == 1).any() else 0.0
    tnr = (pred[yb == 0] == 0).mean() if (yb == 0).any() else 0.0
    return 0.5 * (tpr + tnr)


def fit_thresholds(score_val, y_val):
    """score: attack log-odds (or a raw feature for rules); y_val: multi-class labels (0 = benign)."""
    yb = (np.asarray(y_val) != 0).astype(int)
    s = np.asarray(score_val, np.float64)
    out = {}
    # (a) maximum balanced accuracy over all distinct cut points (attack if score >= t)
    cand = np.unique(s)
    if len(cand) > 4000:
        cand = np.unique(np.quantile(s, np.linspace(0, 1, 4001)))
    best_t, best = cand[0], -1.0
    for t in cand:
        b = _ba(yb, (s >= t).astype(int))
        if b > best:
            best, best_t = b, t
    out["max_ba"] = dict(t=float(best_t), gamma=1.0, val_ba=float(best))
    # (b) Neyman-Pearson randomised thresholds at FPR targets on validation benign scores
    ben = np.sort(s[yb == 0])[::-1]                       # descending
    nb = len(ben)
    for a in FPR_TARGETS:
        k = a * nb                                        # allowed expected false positives
        kf = int(np.floor(k))
        t = ben[kf] if kf < nb else -np.inf               # threshold value at the (kf+1)-th largest benign score
        n_above = int((ben > t).sum())
        n_at = int((ben == t).sum())
        gamma = float(np.clip((k - n_above) / n_at, 0.0, 1.0)) if n_at else 0.0
        out[f"fpr_{a:g}"] = dict(t=float(t), gamma=gamma, val_fp_expected=float(n_above + gamma * n_at),
                                 val_fpr_expected=float((n_above + gamma * n_at) / max(nb, 1)),
                                 n_benign_val=nb, n_ties_at_threshold=n_at)
    return out


def apply_threshold(score, rule, rng):
    """Attack if score > t; at score == t, attack with probability gamma (randomised NP rule; deterministic if 0/1)."""
    s = np.asarray(score, np.float64)
    pred = (s > rule["t"]).astype(np.int8)
    at = s == rule["t"]
    if at.any():
        g = rule["gamma"]
        pred[at] = (rng.random(int(at.sum())) < g).astype(np.int8) if 0 < g < 1 else np.int8(g >= 1)
    return pred
