import numpy as np

from . import config
from .config import GRID

SNR = 3


def whitening(X, thr=None):
    thr = config.EIG_THR if thr is None else thr
    X = np.asarray(X, np.float32)
    R = np.einsum("nct,ndt->cd", X, X) / (len(X) * X.shape[2])
    w, V = np.linalg.eigh(R.astype(np.float64))
    k = w > thr * w.mean()
    return (V[:, k] / np.sqrt(w[k])) @ V[:, k].T


def channel_scales(ds, subject):
    f = ds.npy / subject / "eeg_sd.npy"
    if f.exists():
        return np.load(f)
    return np.ones(np.load(ds.npy / subject / "eeg.npy", mmap_mode="r").shape[1])


def lead_field(ds, subject):
    return np.load(ds.fwd / f"{subject}.npz")["Ge"].astype(np.float64) / channel_scales(ds, subject)[:, None]


def minimum_norm(G, X):
    R = np.einsum("nct,ndt->cd", X, X).astype(np.float64)
    w, U = np.linalg.eigh(R)
    V = U[:, w > 1e-2 * w.mean()]
    A = V.T @ G
    AA = A @ A.T
    K = (A.T @ np.linalg.inv(AA + np.trace(AA) / len(AA) / SNR ** 2 * np.eye(len(AA))) @ V.T)[GRID]
    return (K / np.linalg.norm(K, axis=1, keepdims=True)).astype(np.float32)


def inverse_operator(ds, subject, rows=None):
    X = np.load(ds.npy / subject / "eeg.npy", mmap_mode="r")
    return minimum_norm(lead_field(ds, subject), np.asarray(X[rows if rows is not None else slice(0, 400)], np.float32))
