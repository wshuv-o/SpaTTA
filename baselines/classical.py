"""Classical machine-learning decoders and xDAWN with Riemannian tangent-space features.

    python -m baselines.classical

Writes results/cogitate/classical.json (per participant: <model>_cross and, for the cheap models, <model>_cal).
"""
import argparse
import json
import time

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from baselines.metrics import scores, softmax
from spatta.config import CHECKPOINTS, RESULTS, Dataset
from spatta.data import load, split_runs

CAL = {"dummy", "gaussian_nb", "lda", "logistic_regression", "linear_svm"}


def binned(X):
    return np.asarray(X, np.float32)[:, :, 10:70].reshape(len(X), X.shape[1], 12, 5).mean(-1).reshape(len(X), -1)


def models():
    import catboost
    import lightgbm
    import xgboost
    return {
        "dummy": lambda: DummyClassifier(strategy="most_frequent"),
        "gaussian_nb": lambda: GaussianNB(),
        "decision_tree": lambda: DecisionTreeClassifier(random_state=0),
        "knn": lambda: KNeighborsClassifier(15, n_jobs=4),
        "lda": lambda: LinearDiscriminantAnalysis(),
        "logistic_regression": lambda: LogisticRegression(C=0.01, max_iter=2000),
        "linear_svm": lambda: LinearSVC(C=0.01, dual=False),
        "random_forest": lambda: RandomForestClassifier(300, n_jobs=4, random_state=0),
        "extra_trees": lambda: ExtraTreesClassifier(300, n_jobs=4, random_state=0),
        "adaboost": lambda: AdaBoostClassifier(random_state=0),
        "bagging": lambda: BaggingClassifier(n_jobs=4, random_state=0),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=0),
        "lightgbm": lambda: lightgbm.LGBMClassifier(n_estimators=300, verbose=-1, random_state=0),
        "xgboost": lambda: xgboost.XGBClassifier(n_estimators=300, tree_method="hist", random_state=0),
        "catboost": lambda: catboost.CatBoostClassifier(iterations=300, verbose=0, random_seed=0, thread_count=4),
        "mlp": lambda: MLPClassifier((256,), max_iter=200, early_stopping=True, random_state=0),
    }


def proba(m, X):
    return m.predict_proba(X) if hasattr(m, "predict_proba") else softmax(m.decision_function(X))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()

    ds = Dataset("cogitate")
    fold_of = ds.folds()
    Y = {s: np.asarray(load(ds, s, "y")).astype(int) for s in ds.subjects}
    out = RESULTS / ds.name / "classical.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = CHECKPOINTS / ds.name / "classical"
    cache.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    feats = {s: binned(load(ds, s, "eeg")) for s in ds.subjects}

    for k in map(int, a.folds.split(",")):
        test = [s for s in ds.subjects if fold_of[s] == k]
        if all(s in res and "xdawn_ts_cal" in res[s] for s in test):
            continue
        train = [s for s in ds.subjects if fold_of[s] != k]
        Xtr, ytr = np.concatenate([feats[s] for s in train]), np.concatenate([Y[s] for s in train])
        pre = make_pipeline(StandardScaler(), PCA(100, random_state=0)).fit(Xtr)
        Ztr = pre.transform(Xtr)
        split = {s: split_runs(np.asarray(load(ds, s, "run"))) for s in test}
        for name, make in models().items():
            if all(f"{name}_cross" in res.get(s, {}) and (name not in CAL or f"{name}_cal" in res[s]) for s in test):
                continue
            t0 = time.time()
            m = make().fit(Ztr, ytr)
            for s in test:
                tst = split[s][1]
                res.setdefault(s, {})[f"{name}_cross"] = scores(Y[s][tst], proba(m, pre.transform(feats[s][tst])))
            for s in (test if name in CAL else []):
                cal, tst, _ = split[s]
                mc = make().fit(np.concatenate([Ztr, pre.transform(feats[s][cal])]), np.concatenate([ytr, Y[s][cal]]))
                res[s][f"{name}_cal"] = scores(Y[s][tst], proba(mc, pre.transform(feats[s][tst])))
            print(f"fold {k} {name}: {time.time() - t0:.0f}s cross "
                  f"{np.mean([res[s][name + '_cross']['bacc'] for s in test]):.3f}", flush=True)
            out.write_text(json.dumps(res, indent=1))

        from pyriemann.estimation import XdawnCovariances
        from pyriemann.tangentspace import TangentSpace
        raw = lambda s: np.asarray(load(ds, s, "eeg"), np.float64)
        rs = np.random.default_rng(0)
        pick = {s: np.concatenate([rs.permutation(np.where(Y[s] == c)[0])[:100] for c in range(ds.n_classes)]) for s in train}
        Rtr = np.concatenate([raw(s)[pick[s]] for s in train])
        ysub = np.concatenate([Y[s][pick[s]] for s in train])
        f = cache / f"fold{k}_xdawn.joblib"
        if f.exists():
            feat, m, Ftr = joblib.load(f)
        else:
            feat = make_pipeline(XdawnCovariances(4, estimator="oas"), TangentSpace())
            Ftr = feat.fit_transform(Rtr, ysub)
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)).fit(Ftr, ysub)
            joblib.dump((feat, m, Ftr), f)
        sc, base = m[0], m[1]
        for s in test:
            cal, tst, _ = split[s]
            Fs = feat.transform(raw(s))
            res[s]["xdawn_ts_cross"] = scores(Y[s][tst], m.predict_proba(Fs[tst]))
            mc = LogisticRegression(C=1.0, max_iter=200, warm_start=True)
            mc.coef_, mc.intercept_ = base.coef_.copy(), base.intercept_.copy()
            mc.fit(sc.transform(np.concatenate([Ftr, Fs[cal]])), np.concatenate([ysub, Y[s][cal]]))
            res[s]["xdawn_ts_cal"] = scores(Y[s][tst], mc.predict_proba(sc.transform(Fs[tst])))
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
