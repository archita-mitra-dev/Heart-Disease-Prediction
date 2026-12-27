"""Cut-off selection and test metrics."""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config as C


def pick_threshold(model, X, y):
    """Highest cut-off reaching the target sensitivity on out-of-fold training scores."""
    cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    p = cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]
    _, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    return float(thresholds[np.argmax(tpr >= C.TARGET_SENSITIVITY)])


def rates(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {
        "recall": recall_score(y, pred),   # same as sensitivity
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred),
        "specificity": tn / (tn + fp),
        "accuracy": (tp + tn) / len(y),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def auc_interval(y, p):
    """95% bootstrap interval for ROC AUC."""
    rng = np.random.default_rng(C.SEED)
    scores = []
    for _ in range(C.BOOTSTRAPS):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            scores.append(roc_auc_score(y[i], p[i]))
    return np.percentile(scores, [2.5, 97.5])


def summary(y, p):
    low, high = auc_interval(y, p)
    return {
        "patients": len(y), "disease": int(y.sum()), "healthy": int((y == 0).sum()),
        "auc": roc_auc_score(y, p), "auc_low": low, "auc_high": high,
        "brier": brier_score_loss(y, p),
        "mean_predicted_risk": p.mean(), "actual_disease_rate": y.mean(),
    }
