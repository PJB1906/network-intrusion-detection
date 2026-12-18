"""Metrics (design v5.1).

Multi-class: per-class precision/recall/F1/support for every class; macro-F1 over the classes PRESENT; macro-F1 over
the SUPPORTED classes (>= MIN_SUPPORT flows in the evaluated set; the pre-registered fixed class sets per comparison
are re-derived from the saved per-row outputs at analysis time); macro-recall (= balanced accuracy, prevalence-
invariant, review M4/C1); accuracy; MCC.
Binary: decisions come from validation-fitted rules (src/decision.py); ranking metrics (AUROC, PR-AUC) are
threshold-free and use the attack score (attack log-odds, or a raw feature for single-feature rules).
"""
import numpy as np
from sklearn.metrics import (f1_score, precision_recall_fscore_support, matthews_corrcoef, average_precision_score,
                             roc_auc_score, confusion_matrix)

MIN_SUPPORT = 30


def mc_metrics(y, pred, n_classes, min_support=MIN_SUPPORT):
    y, pred = np.asarray(y), np.asarray(pred)
    labels = list(range(n_classes))
    counts = np.bincount(y, minlength=n_classes)
    present = [c for c in labels if counts[c] > 0]
    supported = [c for c in labels if counts[c] >= min_support]
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return dict(
        macro_f1=float(np.mean(f[present])) if present else None,
        macro_f1_supported=float(np.mean(f[supported])) if supported else None,
        macro_recall=float(np.mean(r[present])) if present else None,
        accuracy=float((y == pred).mean()) if len(y) else None,
        mcc=float(matthews_corrcoef(y, pred)) if len(y) else None,
        n=int(len(y)), classes_present=present, classes_supported=supported,
        per_class=dict(precision=p.tolist(), recall=r.tolist(), f1=f.tolist(), support=s.tolist()),
        confusion=confusion_matrix(y, pred, labels=labels).tolist(),
    )


def bin_metrics(y_mc, score, pred):
    """y_mc: class labels (0 = benign); score: attack score (for AUROC/PR-AUC); pred: 0/1 decisions."""
    yb = (np.asarray(y_mc) != 0).astype(int)
    pred = np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(yb, pred, labels=[0, 1]).ravel()
    both = len(np.unique(yb)) == 2
    s = np.asarray(score, np.float64)
    finite = np.isfinite(s)
    return dict(
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
        precision=tp / max(tp + fp, 1), dr=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1),
        f1=float(f1_score(yb, pred, zero_division=0)), ba=0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)),
        mcc=float(matthews_corrcoef(yb, pred)),
        auroc=float(roc_auc_score(yb[finite], s[finite])) if both and finite.any() else None,
        pr_auc=float(average_precision_score(yb[finite], s[finite])) if both and finite.any() else None,
    )
