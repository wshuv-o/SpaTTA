"""Decoders trained only on each participant's own labeled calibration runs, tested on the same test runs.

    python -m baselines.person_specific

Writes results/cogitate/person_specific.json (slda, mdm, xdawn_cv, xdawn, eegnet_ea, eegnet_ea_random_cv).
"""
import json
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed

from spatta.config import DEV, RESULTS, Dataset
from spatta.data import load, split_runs
from spatta.encoders import EEGNet
from spatta.geometry import whitening
from spatta.training import balanced_accuracy

warnings.filterwarnings("ignore")


def windows(X):
    return np.stack([X[:, :, a:a + 5].mean(2) for a in range(15, 70, 5)], 2).reshape(len(X), -1)


def riemannian(ds, s):
    from pyriemann.classification import MDM
    from pyriemann.estimation import XdawnCovariances
    from pyriemann.tangentspace import TangentSpace
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.asarray(load(ds, s, "eeg"), np.float64)
    y = np.asarray(load(ds, s, "y")).astype(np.int64)
    cal, tst, _ = split_runs(np.asarray(load(ds, s, "run")))
    r = {}
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(windows(X[cal]), y[cal])
    r["slda"] = balanced_accuracy(y[tst], lda.predict(windows(X[tst])))
    mdm = make_pipeline(XdawnCovariances(4, estimator="oas"), MDM()).fit(X[cal], y[cal])
    r["mdm"] = balanced_accuracy(y[tst], mdm.predict(X[tst]))
    pipe = make_pipeline(XdawnCovariances(4, estimator="oas"), TangentSpace(), StandardScaler(),
                         LogisticRegression(max_iter=1000))
    g = GridSearchCV(pipe, {"xdawncovariances__nfilter": [2, 4, 8], "logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
                     cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="balanced_accuracy",
                     n_jobs=1).fit(X[cal], y[cal])
    r["xdawn_cv"] = balanced_accuracy(y[tst], g.predict(X[tst]))
    r["xdawn_cv_params"] = g.best_params_
    fixed = make_pipeline(XdawnCovariances(4, estimator="oas"), TangentSpace(), StandardScaler(),
                          LogisticRegression(C=1.0, max_iter=1000))
    r["xdawn"] = balanced_accuracy(y[tst], fixed.fit(X[cal], y[cal]).predict(X[tst]))
    return s, r


def fit_eegnet(X, y, n, seed=0, epochs=60):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = EEGNet(X.shape[1], n=n).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(epochs):
        net.train()
        o = rng.permutation(len(X))
        for i in range(0, len(X), 64):
            b = o[i:i + 64]
            loss = F.cross_entropy(net(torch.from_numpy(X[b]).to(DEV)), torch.from_numpy(y[b]).to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def classify(net, X):
    net.eval()
    with torch.no_grad():
        return net(torch.from_numpy(X).to(DEV)).argmax(1).cpu().numpy()


def eegnet(ds, s):
    X = np.asarray(load(ds, s, "eeg"), np.float32)
    y = np.asarray(load(ds, s, "y")).astype(np.int64)
    cal, tst, _ = split_runs(np.asarray(load(ds, s, "run")))
    ci, ti = np.where(cal)[0], np.where(tst)[0]
    Xe = np.matmul(whitening(X[ci]).astype(np.float32), X)
    r = {"eegnet_ea": balanced_accuracy(y[ti], classify(fit_eegnet(Xe[ci], y[ci], ds.n_classes), Xe[ti]))}
    k = np.random.default_rng(0).permutation(len(y)) % 5
    acc = []
    for f in range(5):
        tr, te = np.where(k != f)[0], np.where(k == f)[0]
        acc.append(balanced_accuracy(y[te], classify(fit_eegnet(Xe[tr], y[tr], ds.n_classes, epochs=40), Xe[te])))
    r["eegnet_ea_random_cv"] = float(np.mean(acc))
    return r


def main():
    ds = Dataset("cogitate")
    out = RESULTS / ds.name / "person_specific.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    todo = [s for s in ds.subjects if s not in res]
    for s, r in Parallel(n_jobs=4, return_as="generator")(delayed(riemannian)(ds, s) for s in todo):
        res[s] = r
        out.write_text(json.dumps(res, indent=1))
    for s in ds.subjects:
        if "eegnet_ea" not in res[s]:
            res[s].update(eegnet(ds, s))
            print(s, {a: round(v, 3) for a, v in res[s].items() if isinstance(v, float)}, flush=True)
            out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
