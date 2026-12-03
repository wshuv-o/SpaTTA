"""Cleaned Cogitate runs to single trials: -100 to 700 ms around each stimulus onset at 100 Hz, baseline-corrected,
each channel z-scored within the participant. Category 0-3: face, object, letter, false font.

    python -m preprocessing.epochs --clean datasets/cogitate/clean --out datasets/cogitate/npy

Writes <out>/<participant>/{eeg,y,run,eeg_sd}.npy and info-raw.fif.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

PRE, POST = 20, 140


def onsets(events):
    v = events[:, 2]
    keep = (v >= 1) & (v <= 80)
    return events[keep, 0], (v[keep] - 1) // 20


def participant(src, dst):
    if (dst / "run.npy").exists():
        return src.name
    X, y, run = [], [], []
    for i, f in enumerate(sorted(src.glob("*task-dur*.npz"))):
        r = np.load(f)
        on, c = onsets(r["events"])
        ok = (on - PRE >= 0) & (on + POST <= r["eeg"].shape[1])
        on, c = on[ok], c[ok]
        ep = np.stack([r["eeg"][:, o - PRE:o + POST] for o in on]).astype(np.float32)
        ep = ep.reshape(*ep.shape[:2], -1, 2).mean(-1)
        X.append(ep - ep[:, :, :PRE // 2].mean(-1, keepdims=True))
        y.append(c)
        run.append(np.full(len(c), i))
    x = np.concatenate(X)
    mu, sd = x.mean((0, 2), keepdims=True), x.std((0, 2), keepdims=True) + 1e-12
    dst.mkdir(parents=True, exist_ok=True)
    np.save(dst / "eeg.npy", ((x - mu) / sd).astype(np.float16))
    np.save(dst / "eeg_sd.npy", sd.ravel().astype(np.float32))
    np.save(dst / "y.npy", np.concatenate(y).astype(np.int8))
    shutil.copy(src / "info-raw.fif", dst / "info-raw.fif")
    np.save(dst / "run.npy", np.concatenate(run).astype(np.int8))
    return src.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    subs = sorted(p for p in Path(a.clean).glob("sub-*") if any(p.glob("*.npz")))
    done = Parallel(n_jobs=8)(delayed(participant)(p, Path(a.out) / p.name) for p in subs)
    first = Path(a.out) / done[0] / "info-raw.fif"
    shutil.copy(first, Path(a.out) / "info-raw.fif")
    print("wrote", len(done), flush=True)


if __name__ == "__main__":
    main()
