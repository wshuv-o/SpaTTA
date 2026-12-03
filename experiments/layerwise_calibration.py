"""Which part of the published EEGNet must change for a new participant: calibration of one part at a time.

    python -m experiments.layerwise_calibration

cross: nothing. norm: normalization layers. spatial: spatial filters and normalization. other: every weight except the
spatial filters. all: every weight. Writes results/cogitate/layerwise_calibration.json.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from baselines.common import Cat, calibration_rows, fit, fold_split, logits
from spatta.config import DEV, RESULTS, Dataset
from spatta.data import load
from spatta.encoders import EEGNet
from spatta.training import FT_BATCH, FT_EPOCHS, FT_LR, balanced_accuracy

ARMS = ["cross", "norm", "spatial", "other", "all"]


def free(net, arm):
    norm = {n for n, m in net.named_modules() if isinstance(m, torch.nn.BatchNorm2d)}
    out = []
    for n, p in net.named_parameters():
        mod = n.rsplit(".", 1)[0]
        is_norm, is_spatial = mod in norm, mod == "f.2"
        if arm == "all" or is_norm or (arm == "spatial" and is_spatial) or (arm == "other" and not is_spatial):
            out.append(p)
    return out


def finetune_part(ds, state, X, y, arm, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = EEGNet(ds.n_chans, n=ds.n_classes).to(DEV)
    net.load_state_dict(state)
    if arm == "cross":
        return net
    opt = torch.optim.Adam(free(net, arm), lr=FT_LR)
    for _ in range(FT_EPOCHS):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    a = ap.parse_args()
    ds = Dataset("cogitate")
    out = RESULTS / ds.name / "layerwise_calibration.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    for k in map(int, a.folds.split(",")):
        train, val, test = fold_split(ds, k)
        if all(s in res for s in test):
            continue
        t0 = time.time()
        Xtr, Xva = Cat([load(ds, s, "eeg") for s in train]), Cat([load(ds, s, "eeg") for s in val])
        ytr = np.concatenate([np.asarray(load(ds, s, "y")) for s in train])
        yva = np.concatenate([np.asarray(load(ds, s, "y")) for s in val])
        state, best = fit(lambda: EEGNet(ds.n_chans, n=ds.n_classes), Xtr, ytr, Xva, yva)
        print(f"fold {k} pretrained val {best:.3f} {time.time() - t0:.0f}s", flush=True)
        for s in test:
            if s in res:
                continue
            cal, tst = calibration_rows(ds, s)
            y = np.asarray(load(ds, s, "y"))
            X = np.asarray(load(ds, s, "eeg"), np.float32)
            res[s] = {arm: balanced_accuracy(y[tst], logits(finetune_part(ds, state, X[cal], y[cal], arm), X[tst]).argmax(1))
                      for arm in ARMS}
            print(s, {m: round(v, 3) for m, v in res[s].items()}, flush=True)
            out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
