"""Confirmatory test: the five locked SpaTTA fold models and the two pre-specified baselines on the held-back participants.

    python -m baselines.tuned --model eegnet_wide_ea --published
    python -m baselines.tuned --model cbramod_ea --published
    python -m experiments.holdback

Writes results/cogitate_holdback/holdback.json (per participant: mean over the five fold models).
"""
import hashlib
import json

import numpy as np
import torch

from baselines.tuned import PUBLISHED, score
from spatta.adaptation import adapt
from spatta.config import CHECKPOINTS, DEV, RESULTS, ROOT, Dataset
from spatta.data import Views, calibration_split, load, split_runs
from spatta.model import SpaTTA
from spatta.training import balanced_accuracy, calibrate, predict

CFG = dict(sens="wide", cort="conformer")


def locked_models(ds):
    sums = dict(reversed(line.split()) for line in (ROOT / "models" / "SHA256SUMS").read_text().splitlines())
    models = []
    for k in range(5):
        f = ROOT / "models" / f"spatta_fold{k}.pt"
        assert hashlib.sha256(f.read_bytes()).hexdigest() == sums[f.name], f"{f.name} differs from the lock"
        m = SpaTTA(CFG, ds.n_chans, ds.n_classes, ds.sfreq).to(DEV)
        m.load_state_dict(torch.load(f, map_location=DEV))
        m.eval()
        models.append(m)
    return models


def main():
    ds = Dataset("cogitate_holdback")
    out = RESULTS / ds.name / "holdback.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    models = locked_models(ds)
    base = {m: [torch.load(CHECKPOINTS / "cogitate" / "tuned" / f"{m}_published_fold{k}.pt", map_location=DEV)
                for k in range(5)] for m in PUBLISHED if m != "conformer_ea"}

    for s in ds.subjects:
        if s in res:
            continue
        ci, ti = calibration_split(ds, s)
        y = np.asarray(load(ds, s, "y")).astype(np.int64)
        ev = Views(ds, [s], rows={s: ti}, cov_rows={s: ci})
        r = {"cross": [], "spatta": [], "cal": []}
        for m in models:
            r["cross"].append(balanced_accuracy(y[ti], predict(m, ev)[0].argmax(1)))
            r["spatta"].append(balanced_accuracy(y[ti], adapt(m, ds, s, ci, ti, cortical=True).argmax(1)))
            r["cal"].append(balanced_accuracy(y[ti], predict(calibrate(m, ds, s, ci), ev)[0].argmax(1)))
        cal, tst, _ = split_runs(np.asarray(load(ds, s, "run")))
        X0 = np.asarray(load(ds, s, "eeg"), np.float32)
        for name, states in base.items():
            r[name] = [score(name, ds, st, PUBLISHED[name]["p"], X0, y, cal, tst, calibrated=False)[0] for st in states]
        res[s] = {**{f"{k}_per_model": v for k, v in r.items()}, **{k: float(np.mean(v)) for k, v in r.items()}}
        print(s, {k: round(res[s][k], 3) for k in r}, flush=True)
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
