"""The three strongest aligned baselines tuned per fold on validation participants, or trained at their published settings.

    python -m baselines.tuned --model eegnet_wide_ea
    python -m baselines.tuned --model cbramod_ea --folds 0,1,2
    python -m baselines.tuned --model eegnet_wide_ea --published --site-split --folds 0,1
    python -m baselines.tuned --model eegnet_wide_ea --published --eig-thr 1e-3

Writes results/cogitate/tuned_<model>[_published][_site][_thr<x>].json and the fold models to results/checkpoints/.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from baselines import foundation as FM
from baselines.common import Aligned, Cat, batches, calibration_rows, finetune, fold_split, logits
from spatta import config
from spatta.config import CHECKPOINTS, DEV, RESULTS, Dataset
from spatta.data import load
from spatta.encoders import Conformer, EEGNet
from spatta.geometry import whitening
from spatta.training import FT_BATCH, FT_EPOCHS, balanced_accuracy

GRIDS = {
    "conformer_ea": dict(lr=[3e-4, 1e-3, 3e-3], ep=[15, 30, 60], p=[0.25, 0.5], patience=5, batch=256),
    "eegnet_wide_ea": dict(lr=[3e-4, 1e-3, 3e-3], ep=[15, 30, 60], p=[0.25, 0.5], patience=5, batch=256),
    "cbramod_ea": dict(lr=[3e-5, 1e-4, 3e-4], ep=[15], p=[0.1], patience=3, batch=64),
}
PUBLISHED = {
    "conformer_ea": dict(lr=1e-3, ep=30, p=0.5),
    "eegnet_wide_ea": dict(lr=1e-3, ep=30, p=0.25),
    "cbramod_ea": dict(lr=1e-4, ep=15, p=0.1),
}


def cbramod_length(ds):
    return int(np.ceil(ds.n_times * 200 / ds.sfreq / 200)) * 200


def make(model, ds, p):
    if model == "conformer_ea":
        return Conformer(ds.n_chans, n=ds.n_classes, p=p)
    if model == "eegnet_wide_ea":
        return EEGNet(ds.n_chans, n=ds.n_classes, F1=32, D=4, F2=128, p=p)
    import braindecode.models as M
    return M.CBraMod.from_pretrained("braindecode/cbramod-pretrained", n_outputs=ds.n_classes, n_chans=ds.n_chans,
                                     n_times=cbramod_length(ds), sfreq=200, drop_prob=p)


def train_caps(model, ds, grid, p, lr, X, y, Xv, yv, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make(model, ds, p).to(DEV)
    cb = model == "cbramod_ea"
    opt = (torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05) if cb
           else torch.optim.Adam(net.parameters(), lr=lr))
    caps = sorted(grid["ep"])
    res = {E: (-1.0, None) for E in caps}
    best, bad = -1.0, 0
    for ep in range(caps[-1]):
        net.train()
        t0 = time.time()
        if cb:
            order = rng.permutation(len(X))
            idx = [np.sort(order[i:i + grid["batch"]]) for i in range(0, len(X), grid["batch"])]
        else:
            idx = list(batches(len(X), True, rng))
        for b in idx:
            loss = F.cross_entropy(net(torch.from_numpy(np.asarray(X[b], np.float32)).to(DEV)),
                                   torch.from_numpy(y[b].astype(np.int64)).to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = balanced_accuracy(yv, logits(net, Xv).argmax(1))
        print(f"    lr {lr:g} p {p} ep {ep} val {v:.3f} {time.time() - t0:.0f}s", flush=True)
        if v > best:
            best, bad = v, 0
            st = {k: t.detach().clone() for k, t in net.state_dict().items()}
            for E in caps:
                if ep < E:
                    res[E] = (v, st)
        else:
            bad += 1
            if bad >= grid["patience"]:
                break
    return res


def aligned(ds, s):
    X = np.asarray(load(ds, s, "eeg"), np.float32)
    return np.matmul(whitening(X).astype(np.float32), X)


def training_sets(model, ds, train, val):
    if model == "cbramod_ea":
        nt = cbramod_length(ds)
        return (np.concatenate([FM.resample(aligned(ds, s), ds, nt).astype(np.float16) for s in train]),
                np.concatenate([FM.resample(aligned(ds, s), ds, nt) for s in val]))
    wrap = lambda s: Aligned(load(ds, s, "eeg"), whitening(load(ds, s, "eeg")))
    return Cat([wrap(s) for s in train]), Cat([wrap(s) for s in val])


def score(model, ds, state, p, X0, y, cal, tst, calibrated=True):
    X = np.matmul(whitening(X0[cal]).astype(np.float32), X0)
    build = lambda: make(model, ds, p)
    if model == "cbramod_ea":
        X = FM.resample(X, ds, cbramod_length(ds))
        net = build().to(DEV)
        net.load_state_dict(state)
        cross = balanced_accuracy(y[tst], logits(net, X[tst]).argmax(1))
        if not calibrated:
            return cross, None
        tuned, _ = FM.fit(net, X[cal], y[cal], None, None, FT_EPOCHS, lr=3e-5, batch=FT_BATCH)
        return cross, balanced_accuracy(y[tst], logits(tuned, X[tst]).argmax(1))
    cross = balanced_accuracy(y[tst], logits(finetune(build, state, X[cal][:0], y[cal][:0]), X[tst]).argmax(1))
    if not calibrated:
        return cross, None
    ft = balanced_accuracy(y[tst], logits(finetune(build, state, X[cal], y[cal]), X[tst]).argmax(1))
    return cross, ft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(GRIDS))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--published", action="store_true")
    ap.add_argument("--site-split", action="store_true")
    ap.add_argument("--eig-thr", type=float)
    a = ap.parse_args()

    if a.eig_thr is not None:
        config.EIG_THR = a.eig_thr
    grid = dict(GRIDS[a.model])
    if a.published:
        pub = PUBLISHED[a.model]
        grid.update(lr=[pub["lr"]], ep=[pub["ep"]], p=[pub["p"]])
    tag = (a.model + ("_published" if a.published else "") + ("_site" if a.site_split else "")
           + (f"_thr{a.eig_thr:g}" if a.eig_thr is not None else ""))
    ds = Dataset("cogitate")
    out_f = RESULTS / ds.name / f"tuned_{tag}.json"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    ckpt = CHECKPOINTS / ds.name / "tuned"
    ckpt.mkdir(parents=True, exist_ok=True)
    out = json.loads(out_f.read_text()) if out_f.exists() else {"per_person": {}, "chosen": {}, "grid": {}}
    res = out["per_person"]

    for k in map(int, a.folds.split(",")):
        train, val, test = fold_split(ds, k, a.site_split)
        if all(s in res for s in test):
            continue
        Xtr, Xva = training_sets(a.model, ds, train, val)
        ytr = np.concatenate([np.asarray(load(ds, s, "y")) for s in train])
        yva = np.concatenate([np.asarray(load(ds, s, "y")) for s in val])
        scores, states = {}, {}
        for lr in grid["lr"]:
            for p in grid["p"]:
                f = ckpt / f"{tag}_f{k}_lr{lr:g}_p{p}.pt"
                if f.exists():
                    r = torch.load(f, map_location=DEV)
                else:
                    r = train_caps(a.model, ds, grid, p, lr, Xtr, ytr, Xva, yva)
                    torch.save({E: (v, {n: t.cpu() for n, t in st.items()} if st else None) for E, (v, st) in r.items()}, f)
                for E, (v, st) in r.items():
                    scores[f"lr={lr:g},ep={E},p={p}"] = v
                    states[lr, E, p] = st
        (lr, E, p), v = max(((key, scores[f"lr={key[0]:g},ep={key[1]},p={key[2]}"]) for key in states), key=lambda t: t[1])
        out["chosen"][str(k)] = dict(lr=lr, epochs=E, dropout=p, val_bacc=v)
        out["grid"][str(k)] = scores
        torch.save({n: t.cpu() for n, t in states[lr, E, p].items()}, ckpt / f"{tag}_fold{k}.pt")
        print(f"fold {k} chosen lr {lr:g} epochs {E} dropout {p} (val {v:.3f})", flush=True)
        del Xtr
        for s in test:
            if s in res:
                continue
            cal, tst = calibration_rows(ds, s)
            cross, ft = score(a.model, ds, states[lr, E, p], p, np.asarray(load(ds, s, "eeg"), np.float32),
                              np.asarray(load(ds, s, "y")), cal, tst)
            res[s] = {"cross": float(cross), "ft": float(ft), "fold": k}
            print(s, round(cross, 3), round(ft, 3), flush=True)
            out_f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
