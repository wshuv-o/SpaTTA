import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spatta.config import DEV
from spatta.data import load, split_runs
from spatta.encoders import Conformer, EEGNet
from spatta.geometry import whitening
from spatta.training import FT_BATCH, FT_EPOCHS, FT_LR, balanced_accuracy

EPOCHS, PATIENCE, BATCH, LR = 30, 5, 256, 1e-3


class Shallow(nn.Module):
    def __init__(self, C, T=80, n=4, K=40, p=0.5):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, K, (1, 13)), nn.Conv2d(K, K, (C, 1), bias=False), nn.BatchNorm2d(K))
        self.pool = nn.AvgPool2d((1, 15), (1, 5))
        self.drop = nn.Dropout(p)
        with torch.no_grad():
            m = self.pool(self.f(torch.zeros(1, 1, C, T))).numel()
        self.out = nn.Linear(m, n)

    def forward(self, x):
        h = self.pool(self.f(x[:, None]) ** 2)
        return self.out(self.drop(torch.log(torch.clamp(h, 1e-6)).flatten(1)))


MODELS = {
    "eegnet": lambda C, n: EEGNet(C, n=n),
    "eegnet_wide": lambda C, n: EEGNet(C, n=n, F1=32, D=4, F2=128),
    "shallow": lambda C, n: Shallow(C, n=n),
    "conformer": lambda C, n: Conformer(C, n=n),
}


class Cat:
    def __init__(self, parts):
        self.parts = parts
        self.off = np.r_[0, np.cumsum([len(p) for p in parts])]
        self.shape = (int(self.off[-1]),) + parts[0].shape[1:]

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        idx = np.arange(len(self))[idx] if isinstance(idx, slice) else np.asarray(idx)
        out = np.empty((len(idx),) + self.shape[1:], self.parts[0].dtype)
        pid = np.searchsorted(self.off, idx, side="right") - 1
        for p in np.unique(pid):
            m = pid == p
            s = idx[m] - self.off[p]
            out[m] = self.parts[p][np.sort(s)][np.argsort(np.argsort(s, kind="stable"), kind="stable")]
        return out


class Aligned:
    def __init__(self, a, W):
        self.a, self.W = a, W.astype(np.float32)
        self.shape, self.dtype = a.shape, np.float32

    def __len__(self):
        return len(self.a)

    def __getitem__(self, idx):
        return np.matmul(self.W, np.asarray(self.a[idx], np.float32))


def view(ds, s, aligned):
    x = load(ds, s, "eeg")
    return Aligned(x, whitening(x)) if aligned else x


def batches(n, shuffle, rng, size=BATCH):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, size):
        yield idx[i:i + size]


def logits(net, X):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), BATCH):
            out.append(net(torch.from_numpy(np.asarray(X[i:i + BATCH], np.float32)).to(DEV)).float().cpu())
    return torch.cat(out).numpy()


def fit(make, X, y, Xv, yv, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    best, best_state, bad = -1, None, 0
    for ep in range(EPOCHS):
        net.train()
        t0 = time.time()
        for b in batches(len(X), True, rng):
            loss = F.cross_entropy(net(torch.from_numpy(X[b].astype(np.float32)).to(DEV)),
                                   torch.from_numpy(y[b].astype(np.int64)).to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = balanced_accuracy(yv, logits(net, Xv).argmax(1))
        print(f"  ep {ep} val {acc:.3f} {time.time() - t0:.0f}s", flush=True)
        if acc > best:
            best, bad = acc, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return best_state, best


def finetune(make, state, X, y, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make().to(DEV)
    net.load_state_dict(state)
    opt = torch.optim.Adam(net.parameters(), lr=FT_LR)
    for _ in range(FT_EPOCHS if len(X) else 0):
        net.train()
        idx = rng.permutation(len(X))
        for i in range(0, len(X), FT_BATCH):
            b = np.sort(idx[i:i + FT_BATCH])
            if len(b) < 2:
                continue
            loss = F.cross_entropy(net(torch.from_numpy(np.asarray(X[b], np.float32)).to(DEV)),
                                   torch.from_numpy(y[b].astype(np.int64)).to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def fold_split(ds, k, site_split=False):
    fold_of = ds.folds(site_split)
    test = [s for s in ds.subjects if fold_of[s] == k]
    rest = [s for s in ds.subjects if fold_of[s] != k]
    nv = max(1, len(rest) // 10)
    return rest[nv:], rest[:nv], test


def aligned_test_input(X0, cal, aligned):
    return np.matmul(whitening(X0[cal]).astype(np.float32), X0) if aligned else X0


def calibration_rows(ds, s):
    cal, test, _ = split_runs(np.asarray(load(ds, s, "run")))
    return cal, test
