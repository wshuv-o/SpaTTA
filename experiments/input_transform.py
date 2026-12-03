"""Calibration as an input transform, on the frozen aligned wide EEGNet of each fold.

    python -m baselines.published --models eegnet_wide --ea-only
    python -m experiments.input_transform labeled
    python -m experiments.input_transform split
    python -m experiments.input_transform unlabeled [--model conformer|shallow|eegnet]
    python -m experiments.input_transform compare
    python -m experiments.input_transform curve
    python -m experiments.input_transform adapters
    python -m experiments.input_transform predict
    python -m experiments.input_transform split --dataset leeerp

Writes results/<dataset>/input_transform_<mode>.json.
"""
import argparse
import copy
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from sklearn.linear_model import RidgeCV

from baselines.common import MODELS, calibration_rows, logits
from spatta.config import CHECKPOINTS, DEV, RESULTS, Dataset
from spatta.data import load
from spatta.geometry import whitening
from spatta.training import balanced_accuracy

EPOCHS, BATCH, LR = 30, 64, 1e-3
CURVE_SIZES, CURVE_STEPS = [10, 20, 40, 80, 0], 300
ADAPTERS = ("T", "T_orth", "mid", "late", "head", "spatial")


def frozen(ds, k, model="eegnet_wide"):
    net = MODELS[model](ds.n_chans, ds.n_classes).to(DEV)
    net.load_state_dict(torch.load(CHECKPOINTS / ds.name / "published" / f"fold{k}_{model}_ea.pt", map_location=DEV))
    net.eval()
    return net


def frozen_copy(net):
    m = copy.deepcopy(net)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def participants(ds):
    fold_of = ds.folds()
    for k in range(5):
        yield k, [s for s in ds.subjects if fold_of[s] == k]


def aligned_data(ds, s):
    y = np.asarray(load(ds, s, "y"))
    cal, tst = calibration_rows(ds, s)
    X0 = np.asarray(load(ds, s, "eeg"), np.float32)
    return np.matmul(whitening(X0[cal]).astype(np.float32), X0), y, cal, tst


def transformed(T, X):
    return np.einsum("dc,nct->ndt", T, X).astype(np.float32)


def info_max(p):
    m = p.mean(0)
    return -(p * torch.log(p + 1e-8)).sum(1).mean() + (m * torch.log(m + 1e-8)).sum()


def learn_T(net, Xc, yc=None, spread=1.0, epochs=EPOCHS):
    C = Xc.shape[1]
    T = nn.Parameter(torch.eye(C, device=DEV))
    opt = torch.optim.Adam([T], lr=LR)
    X = torch.from_numpy(Xc).to(DEV)
    y = None if yc is None else torch.from_numpy(yc.astype(np.int64)).to(DEV)
    g = torch.Generator().manual_seed(0)
    for _ in range(epochs):
        for b in torch.randperm(len(X), generator=g).split(BATCH):
            b = b.to(DEV)
            o = net(torch.einsum("dc,nct->ndt", T, X[b]))
            if y is not None:
                loss = F.cross_entropy(o, y[b])
            else:
                p = F.softmax(o, 1)
                m = p.mean(0)
                loss = -(p * torch.log(p + 1e-8)).sum(1).mean() + spread * (m * torch.log(m + 1e-8)).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return T.detach().cpu().numpy()


def info_max_fit(net, params, Xc, T=None, lr=LR):
    opt = torch.optim.Adam(params, lr=lr)
    X = torch.from_numpy(Xc).to(DEV)
    g = torch.Generator().manual_seed(0)
    for _ in range(EPOCHS):
        for b in torch.randperm(len(X), generator=g).split(BATCH):
            xb = X[b.to(DEV)]
            if T is not None:
                xb = torch.einsum("dc,nct->ndt", T, xb)
            loss = info_max(F.softmax(net(xb), 1))
            opt.zero_grad()
            loss.backward()
            opt.step()


def norm_layers(m):
    return [x for x in m.modules() if isinstance(x, nn.modules.batchnorm._BatchNorm)]


def labeled(ds, res, Ts):
    for k, test in participants(ds):
        net = frozen_copy(frozen(ds, k))
        for s in test:
            X, y, cal, tst = aligned_data(ds, s)
            T = learn_T(net, X[cal], y[cal])
            res[s] = {"aligned": balanced_accuracy(y[tst], logits(net, X[tst]).argmax(1)),
                      "ideal_T": balanced_accuracy(y[tst], logits(net, transformed(T, X[tst])).argmax(1))}
            Ts[s] = T.astype(np.float32)
            yield s


def split(ds, res, H):
    for k, test in participants(ds):
        net = frozen_copy(frozen(ds, k))
        for s in test:
            X, y, cal, _ = aligned_data(ds, s)
            ci = np.where(cal)[0]
            H[s] = [learn_T(net, X[ci[h::2]], y[ci[h::2]]) - np.eye(ds.n_chans) for h in (0, 1)]
            res[s] = float(np.corrcoef(H[s][0].ravel(), H[s][1].ravel())[0, 1])
            yield s


def unlabeled(ds, res, model):
    for k, test in participants(ds):
        net = frozen_copy(frozen(ds, k, model))
        for s in test:
            X, y, cal, tst = aligned_data(ds, s)
            r = {"aligned": balanced_accuracy(y[tst], logits(net, X[tst]).argmax(1))}
            for spread in (0.0, 1.0):
                T = learn_T(net, X[cal], spread=spread)
                r[f"spread{spread:g}"] = balanced_accuracy(y[tst], logits(net, transformed(T, X[tst])).argmax(1))
            res[s] = r
            yield s


def compare(ds, res):
    for k, test in participants(ds):
        base = frozen(ds, k)
        for s in test:
            X, y, cal, tst = aligned_data(ds, s)
            Xc = X[cal]
            score = lambda net, Xt=X[tst]: balanced_accuracy(y[tst], logits(net, Xt).argmax(1))
            r = {"aligned": score(base)}
            net = frozen_copy(base)
            r["input_transform"] = score(net, transformed(learn_T(net, Xc), X[tst]))
            for lr in (1e-3, 1e-4):
                net = copy.deepcopy(base)
                net.eval()
                info_max_fit(net, list(net.parameters()), Xc, lr=lr)
                r[f"all_weights_lr{lr:g}"] = score(net)
            net = frozen_copy(base)
            aff = [q for m in norm_layers(net) for q in (m.weight, m.bias) if q is not None]
            for q in aff:
                q.requires_grad_(True)
            info_max_fit(net, aff, Xc)
            r["norm_affine"] = score(net)
            net = copy.deepcopy(base)
            for m in norm_layers(net):
                m.reset_running_stats()
                m.momentum = None
            net.eval()
            for m in norm_layers(net):
                m.train()
            with torch.no_grad():
                for j in range(0, len(Xc), 256):
                    net(torch.from_numpy(Xc[j:j + 256]).to(DEV))
            net.eval()
            r["norm_statistics"] = score(net)
            net = frozen_copy(base)
            aff = [q for m in norm_layers(net) for q in (m.weight, m.bias) if q is not None]
            for q in aff:
                q.requires_grad_(True)
            Tj = nn.Parameter(torch.eye(ds.n_chans, device=DEV))
            info_max_fit(net, aff + [Tj], Xc, T=Tj)
            r["input_transform+norm_affine"] = score(net, transformed(Tj.detach().cpu().numpy(), X[tst]))
            res[s] = r
            yield s


def curve_fit(base, X, y, mode, seed=0):
    net = copy.deepcopy(base)
    g = torch.Generator().manual_seed(seed)
    Xt, yt = torch.from_numpy(X).to(DEV), torch.from_numpy(y.astype(np.int64)).to(DEV)
    bs = min(32, len(X))
    if mode == "T":
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        T = nn.Parameter(torch.eye(X.shape[1], device=DEV))
        opt = torch.optim.Adam([T], lr=1e-3)
        f = lambda x: net(torch.einsum("dc,nct->ndt", T, x))
    else:
        net.train()
        T = None
        opt = torch.optim.Adam(net.parameters(), lr=3e-4)
        f = net
    for _ in range(CURVE_STEPS):
        b = torch.randint(0, len(X), (bs,), generator=g).to(DEV)
        loss = F.cross_entropy(f(Xt[b]), yt[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    if mode == "T":
        Tn = T.detach().cpu().numpy()
        return lambda x: logits(net, transformed(Tn, x))
    return lambda x: logits(net, x)


def curve(ds, res):
    for k, test in participants(ds):
        base = frozen(ds, k)
        for s in test:
            X, y, cal, tst = aligned_data(ds, s)
            ci = np.where(cal)[0]
            rng = np.random.default_rng(0)
            r = {"none": balanced_accuracy(y[tst], logits(base, X[tst]).argmax(1))}
            for n in CURVE_SIZES:
                if n:
                    cls = np.unique(y)
                    idx = np.concatenate([rng.choice(ci[y[ci] == c], n // len(cls), replace=False) for c in cls])
                else:
                    idx = ci
                for mode in ("T", "all"):
                    r[f"{mode}_{n or 'all'}"] = balanced_accuracy(y[tst], curve_fit(base, X[idx], y[idx], mode)(X[tst]).argmax(1))
            res[s] = r
            yield s


class LowRank(nn.Module):
    def __init__(self, base, d_in, d_out, r, conv):
        super().__init__()
        self.base = base
        mk = (lambda i, o: nn.Conv2d(i, o, 1, bias=False)) if conv else (lambda i, o: nn.Linear(i, o, bias=False))
        self.down, self.up = mk(d_in, r), mk(r, d_out)
        nn.init.normal_(self.down.weight, std=0.01)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class LateLowRank(nn.Module):
    def __init__(self, out, r):
        super().__init__()
        self.out = out
        d = out.in_features
        self.down, self.up = nn.Linear(d, r, bias=False), nn.Linear(r, d, bias=False)
        nn.init.normal_(self.down.weight, std=0.01)
        nn.init.zeros_(self.up.weight)

    def forward(self, z):
        return self.out(z + self.up(self.down(z)))


class InputTransform(nn.Module):
    def __init__(self, net, C, orth):
        super().__init__()
        self.net, self.orth = net, orth
        self.p = nn.Parameter(torch.zeros(C, C) if orth else torch.eye(C))

    def forward(self, x):
        T = torch.matrix_exp(self.p - self.p.T) if self.orth else self.p
        return self.net(torch.einsum("dc,nct->ndt", T, x))


def adapter(base, arm, C):
    net = frozen_copy(base)
    if arm in ("T", "T_orth"):
        m = InputTransform(net, C, arm == "T_orth").to(DEV)
        return m, [m.p]
    if arm == "mid":
        net.f[8] = LowRank(net.f[8], 128, 128, 16, True).to(DEV)
        return net, [net.f[8].down.weight, net.f[8].up.weight]
    if arm == "late":
        net.out = LateLowRank(net.out, 8).to(DEV)
        return net, [net.out.down.weight, net.out.up.weight]
    ps = list(net.out.parameters()) if arm == "head" else list(net.f[2].parameters())
    for q in ps:
        q.requires_grad_(True)
    return net, ps


def adapter_fit(net, params, Xc, yc, labels):
    opt = torch.optim.Adam(params, lr=LR)
    X = torch.from_numpy(Xc).to(DEV)
    y = torch.from_numpy(yc.astype(np.int64)).to(DEV)
    g = torch.Generator().manual_seed(0)
    for _ in range(EPOCHS):
        for b in torch.randperm(len(X), generator=g).split(BATCH):
            b = b.to(DEV)
            o = net(X[b])
            loss = F.cross_entropy(o, y[b]) if labels else info_max(F.softmax(o, 1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def adapters(ds, res):
    for k, test in participants(ds):
        base = frozen(ds, k)
        for s in test:
            X, y, cal, tst = aligned_data(ds, s)
            Xc, Xt = np.ascontiguousarray(X[cal]), np.ascontiguousarray(X[tst])
            r = {"aligned": balanced_accuracy(y[tst], logits(base, Xt).argmax(1))}
            for lab in (True, False):
                for arm in ADAPTERS:
                    net, ps = adapter(base, arm, ds.n_chans)
                    adapter_fit(net, ps, Xc, y[cal], lab)
                    r[f"{'labeled' if lab else 'unlabeled'}_{arm}"] = balanced_accuracy(y[tst], logits(net, Xt).argmax(1))
            res[s] = r
            yield s


def features(ds, s, cal):
    X = np.asarray(load(ds, s, "eeg"), np.float32)[cal].astype(np.float64)
    w = np.sort(np.linalg.eigvalsh(np.einsum("nct,ndt->cd", X, X)))[::-1][:10]
    return np.r_[np.load(ds.fwd / f"{s}.npz")["scale"], np.log(w / w.sum())]


def predict(ds, out):
    C = ds.n_chans
    T = dict(np.load(RESULTS / ds.name / "input_transform_labeled.npz"))
    ideal = json.loads((RESULTS / ds.name / "input_transform_labeled.json").read_text())
    fold_of = ds.folds()
    subs = [s for s in ds.subjects if s in T]
    CAL = {s: calibration_rows(ds, s) for s in subs}
    Fe = {s: features(ds, s, CAL[s][0]) for s in subs}
    D = {s: (T[s] - np.eye(C)).ravel() for s in subs}
    allD = np.array([D[s] for s in subs])
    _, S, _ = np.linalg.svd(allD - allD.mean(0), full_matrices=False)
    out["pca_var_top"] = ((S ** 2) / (S ** 2).sum())[:10].round(4).tolist()
    res = {}
    for k in range(5):
        tr = [s for s in subs if fold_of[s] != k]
        Dtr = np.array([D[s] for s in tr])
        mu = Dtr.mean(0)
        V = np.linalg.svd(Dtr - mu, full_matrices=False)[2][:8]
        Ftr = np.array([Fe[s] for s in tr])
        fm, fs = Ftr.mean(0), Ftr.std(0) + 1e-9
        reg = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((Ftr - fm) / fs, (Dtr - mu) @ V.T)
        net = frozen(ds, k)
        for s in [s for s in subs if fold_of[s] == k]:
            cal, tst = CAL[s]
            y = np.asarray(load(ds, s, "y"))
            X0 = np.asarray(load(ds, s, "eeg"), np.float32)
            X = np.matmul(whitening(X0[cal]).astype(np.float32), X0)[tst]
            Tp = np.eye(C) + (mu + reg.predict(((Fe[s] - fm) / fs)[None])[0] @ V).reshape(C, C)
            Tm = np.eye(C) + mu.reshape(C, C)
            sc = lambda Tx: balanced_accuracy(y[tst], logits(net, transformed(Tx.astype(np.float32), X)).argmax(1))
            res[s] = {"aligned": ideal[s]["aligned"], "mean_T": sc(Tm), "predicted_T": sc(Tp), "ideal_T": ideal[s]["ideal_T"]}
            print(s, {a: round(b, 3) for a, b in res[s].items()}, flush=True)
    for a in ("mean_T", "predicted_T"):
        d = [res[p][a] - res[p]["aligned"] for p in res]
        out[f"{a}_minus_aligned"] = [float(np.mean(d)), int(sum(x > 0 for x in d)), float(wilcoxon(d).pvalue)]
    out["per_participant"] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["labeled", "split", "unlabeled", "compare", "curve", "adapters", "predict"])
    ap.add_argument("--dataset", default="cogitate")
    ap.add_argument("--model", default="eegnet_wide")
    a = ap.parse_args()
    ds = Dataset(a.dataset)
    suffix = "" if a.model == "eegnet_wide" else f"_{a.model}"
    out = RESULTS / ds.name / f"input_transform_{a.mode}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {}
    if a.mode == "predict":
        predict(ds, res)
        out.write_text(json.dumps(res, indent=1))
        return
    extra = {}
    runs = {"labeled": lambda: labeled(ds, res, extra), "split": lambda: split(ds, res, extra),
            "unlabeled": lambda: unlabeled(ds, res, a.model), "compare": lambda: compare(ds, res),
            "curve": lambda: curve(ds, res), "adapters": lambda: adapters(ds, res)}
    for s in runs[a.mode]():
        print(s, res[s] if not isinstance(res[s], dict) else {q: round(v, 3) for q, v in res[s].items()}, flush=True)
        out.write_text(json.dumps(res, indent=1))
    if a.mode == "labeled":
        np.savez(RESULTS / ds.name / "input_transform_labeled.npz", **extra)
    if a.mode == "split":
        ss = sorted(extra)
        between = [float(np.corrcoef(extra[p][0].ravel(), extra[q][1].ravel())[0, 1]) for p, q in zip(ss, ss[1:] + ss[:1])]
        out.write_text(json.dumps({"within": [res[s] for s in ss], "between": between,
                                   "within_mean": float(np.mean([res[s] for s in ss])),
                                   "between_mean": float(np.mean(between))}, indent=1))


if __name__ == "__main__":
    main()
