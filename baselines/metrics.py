import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, matthews_corrcoef, roc_auc_score


def scores(y, proba):
    pred = proba.argmax(1)
    try:
        auc = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    except ValueError:
        auc = float("nan")
    return {"bacc": balanced_accuracy_score(y, pred), "f1": f1_score(y, pred, average="macro"),
            "kappa": cohen_kappa_score(y, pred), "mcc": matthews_corrcoef(y, pred), "auc": auc}


def softmax(d):
    e = np.exp(d - d.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)
