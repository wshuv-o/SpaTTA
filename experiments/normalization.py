"""Channel scales of each test participant computed from their calibration runs only, fold models unchanged.

    python -m experiments.normalization --build
    python -m experiments.normalization

Writes datasets/cogitate_calz/ and results/cogitate/normalization.json (cross, spatta).
"""
import argparse
import json

import numpy as np

from spatta.adaptation import adapt
from spatta.config import RESULTS, Dataset
from spatta.data import Views, calibration_split, load, split_runs
from spatta.folds import by_fold
from spatta.training import balanced_accuracy, predict


def build():
    src = Dataset("cogitate")
    dst = src.npy.parent.parent / "cogitate_calz" / "npy"
    for s in src.subjects:
        o = dst / s
        if (o / "eeg_sd.npy").exists():
            continue
        o.mkdir(parents=True, exist_ok=True)
        X = np.load(src.npy / s / "eeg.npy")
        run = np.load(src.npy / s / "run.npy")
        cal = split_runs(run)[0]
        mu = X[cal].mean((0, 2), keepdims=True)
        sd = X[cal].std((0, 2), keepdims=True) + 1e-12
        np.save(o / "eeg.npy", ((X - mu) / sd).astype(np.float32))
        for k in ("y", "run"):
            np.save(o / f"{k}.npy", np.load(src.npy / s / f"{k}.npy"))
        np.save(o / "eeg_sd.npy", (np.load(src.npy / s / "eeg_sd.npy") * sd.ravel()).astype(np.float64))
        print(s, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    if ap.parse_args().build:
        build()
        return
    ds = Dataset("cogitate_calz")
    out = RESULTS / "cogitate" / "normalization.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for k, test, model in by_fold(ds, res):
        for s in test:
            ci, ti = calibration_split(ds, s)
            y = np.asarray(load(ds, s, "y"))[ti]
            px = predict(model, Views(ds, [s], rows={s: ti}, cov_rows={s: ci}))[0]
            ps = adapt(model, ds, s, ci, ti, cortical=True)
            res[s] = {"cross": balanced_accuracy(y, px.argmax(1)), "spatta": balanced_accuracy(y, ps.argmax(1))}
            print(s, res[s], flush=True)
            out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
