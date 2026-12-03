"""Published decoders trained on the training participants, without and with Euclidean alignment.

    python -m baselines.published
    python -m baselines.published --dataset leeerp --models eegnet_wide --ea-only

Writes results/<dataset>/published.json (per participant: <model>[_ea]_cross and <model>[_ea]_ft).
"""
import argparse
import json
import time

import numpy as np
import torch

from baselines.common import (MODELS, Cat, aligned_test_input, calibration_rows, finetune, fit, fold_split, logits,
                              view)
from spatta.config import CHECKPOINTS, RESULTS, Dataset
from spatta.data import load
from spatta.training import balanced_accuracy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cogitate")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ea-only", action="store_true")
    ap.add_argument("--out", default="published")
    a = ap.parse_args()

    ds = Dataset(a.dataset)
    modes = ("ea",) if a.ea_only else ("plain", "ea")
    models = {m: MODELS[m] for m in a.models.split(",")}
    out = RESULTS / a.dataset / f"{a.out}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = CHECKPOINTS / a.dataset / "published"
    cache.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}

    for k in map(int, a.folds.split(",")):
        train, val, test = fold_split(ds, k)
        if all(s in res for s in test):
            continue
        states = {}
        for mode in modes:
            Xtr = Cat([view(ds, s, mode == "ea") for s in train])
            Xva = Cat([view(ds, s, mode == "ea") for s in val])
            ytr = np.concatenate([np.asarray(load(ds, s, "y")) for s in train])
            yva = np.concatenate([np.asarray(load(ds, s, "y")) for s in val])
            for name, make in models.items():
                tag = name if mode == "plain" else f"{name}_ea"
                f = cache / f"fold{k}_{tag}.pt"
                if f.exists():
                    states[tag] = torch.load(f)
                    continue
                t0 = time.time()
                states[tag], best = fit(lambda: make(ds.n_chans, ds.n_classes), Xtr, ytr, Xva, yva)
                torch.save(states[tag], f)
                print(f"fold {k} {tag} val {best:.3f} {time.time() - t0:.0f}s", flush=True)
        for s in test:
            if s in res:
                continue
            cal, tst = calibration_rows(ds, s)
            y = np.asarray(load(ds, s, "y"))
            X0 = np.asarray(load(ds, s, "eeg"), np.float32)
            r = {}
            for mode in modes:
                X = aligned_test_input(X0, cal, mode == "ea")
                for name, make in models.items():
                    tag = name if mode == "plain" else f"{name}_ea"
                    build = lambda: make(ds.n_chans, ds.n_classes)
                    r[f"{tag}_cross"] = balanced_accuracy(y[tst], logits(finetune(build, states[tag], X[cal][:0], y[cal][:0]), X[tst]).argmax(1))
                    r[f"{tag}_ft"] = balanced_accuracy(y[tst], logits(finetune(build, states[tag], X[cal], y[cal]), X[tst]).argmax(1))
            res[s] = r
            print(s, {m: round(v, 3) for m, v in r.items()}, flush=True)
            out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
