"""Published deep EEG decoders from braindecode, trained on the training participants.

    python -m baselines.deep
    python -m baselines.deep --dataset cho2017 --models EEGSimpleConv,CTNet,EEGNeX,MSVTNet,Deep4Net,EEGInceptionERP,IFNet,EEGITNet

Writes results/<dataset>/deep.json (per participant: <model>_cross and <model>_cal with bacc, f1, kappa, mcc, auc).
"""
import argparse
import json
import time

import numpy as np
import torch

from baselines.common import Cat, calibration_rows, finetune, fit, fold_split, logits
from baselines.metrics import scores
from spatta.config import CHECKPOINTS, RESULTS, Dataset
from spatta.data import load

NAMES = ["Deep4Net", "ATCNet", "EEGInceptionERP", "EEGITNet", "TIDNet", "EEGNeX", "SincShallowNet", "FBCNet",
         "EEGSimpleConv", "ContraWR", "AttentionBaseNet", "CTNet", "MSVTNet", "EEGTCNet", "IFNet"]


class Braindecode(torch.nn.Module):
    def __init__(self, name, ds):
        super().__init__()
        import braindecode.models as M
        kw = {"bands": [(4.0, 16.0), (16.0, ds.sfreq / 2 - 1)]} if name == "IFNet" and ds.sfreq / 2 <= 40 else {}
        self.m = getattr(M, name)(n_chans=ds.n_chans, n_outputs=ds.n_classes, n_times=ds.n_times, sfreq=ds.sfreq, **kw)

    def forward(self, x):
        return self.m(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cogitate")
    ap.add_argument("--models", default=",".join(NAMES))
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()

    ds = Dataset(a.dataset)
    out = RESULTS / a.dataset / "deep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = CHECKPOINTS / a.dataset / "deep"
    cache.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}

    for k in map(int, a.folds.split(",")):
        train, val, test = fold_split(ds, k)
        Xtr, Xva = Cat([load(ds, s, "eeg") for s in train]), Cat([load(ds, s, "eeg") for s in val])
        ytr = np.concatenate([np.asarray(load(ds, s, "y")).astype(int) for s in train])
        yva = np.concatenate([np.asarray(load(ds, s, "y")).astype(int) for s in val])
        for name in a.models.split(","):
            if all(f"{name}_cal" in res.get(s, {}) for s in test):
                continue
            make = lambda: Braindecode(name, ds)
            try:
                make()
            except Exception as e:
                print(f"SKIP {name}: {repr(e)[:160]}", flush=True)
                continue
            f = cache / f"fold{k}_{name}.pt"
            if f.exists():
                st = torch.load(f)
            else:
                t0 = time.time()
                st, best = fit(make, Xtr, ytr, Xva, yva)
                torch.save(st, f)
                print(f"fold {k} {name} val {best:.3f} {time.time() - t0:.0f}s", flush=True)
            for s in test:
                cal, tst = calibration_rows(ds, s)
                X = np.asarray(load(ds, s, "eeg"), np.float32)
                y = np.asarray(load(ds, s, "y")).astype(int)
                prob = lambda net: torch.softmax(torch.from_numpy(logits(net, X[tst])), 1).numpy()
                r = res.setdefault(s, {})
                r[f"{name}_cross"] = scores(y[tst], prob(finetune(make, st, X[cal][:0], y[cal][:0])))
                r[f"{name}_cal"] = scores(y[tst], prob(finetune(make, st, X[cal], y[cal])))
            print(f"fold {k} {name}: cross {np.mean([res[s][name + '_cross']['bacc'] for s in test]):.3f} "
                  f"cal {np.mean([res[s][name + '_cal']['bacc'] for s in test]):.3f}", flush=True)
            out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
