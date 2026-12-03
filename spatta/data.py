import numpy as np
import torch

from .config import DEV
from .geometry import inverse_operator, whitening

CAL_FRAC = 0.25


def load(ds, subject, key):
    return np.load(ds.npy / subject / f"{key}.npy", mmap_mode="r")


def split_runs(run):
    runs = np.unique(run)
    counts = np.array([(run == r).sum() for r in runs])
    k = int(np.searchsorted(np.cumsum(counts) / counts.sum(), CAL_FRAC) + 1)
    k = min(k, len(runs) - 1)
    cal = np.isin(run, runs[:k])
    return cal, ~cal, runs[:k]


def calibration_split(ds, subject):
    cal, test, _ = split_runs(np.asarray(load(ds, subject, "run")))
    return np.where(cal)[0], np.where(test)[0]


class Views:
    def __init__(self, ds, subjects, rows=None, cov_rows=None):
        self.subjects = subjects
        self.X = [load(ds, s, "eeg") for s in subjects]
        self.Y = [np.asarray(load(ds, s, "y")).astype(np.int64) for s in subjects]
        self.rows = [np.arange(len(y)) if rows is None else rows[s] for s, y in zip(subjects, self.Y)]
        ref = (lambda s: None) if cov_rows is None else (lambda s: cov_rows[s])
        self.W = [torch.from_numpy(whitening(np.asarray(x if ref(s) is None else x[ref(s)], np.float32)).astype(np.float32)).to(DEV)
                  for x, s in zip(self.X, subjects)]
        self.K = [torch.from_numpy(inverse_operator(ds, s, ref(s))).to(DEV) for s in subjects]
        self.ix = np.concatenate([np.c_[np.full(len(r), i), r] for i, r in enumerate(self.rows)])

    def batch(self, rows):
        xs, xc, ys = [], [], []
        for i in np.unique(rows[:, 0]):
            t = np.sort(rows[rows[:, 0] == i, 1])
            x = torch.from_numpy(np.asarray(self.X[i][t], np.float32)).to(DEV)
            xc.append(torch.einsum("sc,nct->nst", self.K[i], x))
            xs.append(torch.einsum("dc,nct->ndt", self.W[i], x))
            ys.append(self.Y[i][t])
        return torch.cat(xs), torch.cat(xc), torch.from_numpy(np.concatenate(ys)).to(DEV)
