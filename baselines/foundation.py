"""Pretrained EEG foundation models (CBraMod, LaBraM) fine-tuned on the training participants.

    python -m baselines.foundation --models cbramod,labram
    python -m baselines.foundation --models cbramod --ea

Writes results/<dataset>/foundation.json (per participant: <model>[_ea]_cross and <model>[_ea]_ft).
"""
import argparse
import json
import time

import mne
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from baselines.common import calibration_rows, fold_split
from spatta.config import DEV, RESULTS, Dataset
from spatta.data import load
from spatta.geometry import whitening
from spatta.training import FT_BATCH, FT_EPOCHS, balanced_accuracy

EPOCHS, PATIENCE, BATCH, LR = 15, 3, 64, 1e-4


def channels(ds):
    info = mne.io.read_info(ds.npy / "info-raw.fif", verbose="error")
    info = mne.pick_info(info, mne.pick_types(info, eeg=True, meg=False))
    pos = np.array([c["loc"][:3] for c in info["chs"]])
    if not np.isfinite(pos).all() or np.abs(pos).sum() == 0 or len(np.unique(pos.round(5), axis=0)) < len(pos):
        m = mne.channels.make_standard_montage("standard_1005")
        low = {k.lower(): k for k in m.ch_names}
        low.update({"cb1": "I1", "cb2": "I2"})
        info = mne.create_info([low.get(c.lower().strip("."), c) for c in info["ch_names"]], 100.0, "eeg")
        info.set_montage(m, on_missing="ignore")
    return [{"ch_name": c["ch_name"], "kind": c["kind"], "loc": c["loc"].copy()} for c in info["chs"]]


def make(name, ds):
    import braindecode.models as M
    if name == "cbramod":
        nt = int(np.ceil(ds.n_times * 200 / ds.sfreq / 200)) * 200
        net = M.CBraMod.from_pretrained("braindecode/cbramod-pretrained", n_outputs=ds.n_classes, n_chans=ds.n_chans,
                                        n_times=nt, sfreq=200)
        return net, nt
    if name == "labram":
        chs = channels(ds)
        big = M.InterpolatedLaBraM.from_pretrained("braindecode/labram-pretrained", chs_info=chs, n_outputs=ds.n_classes,
                                                   n_times=3000, sfreq=200)
        net = M.InterpolatedLaBraM(chs_info=chs, n_outputs=ds.n_classes, n_times=200, sfreq=200)
        sb, sd = big.state_dict(), net.state_dict()
        for k, v in sd.items():
            sd[k] = sb[k] if sb[k].shape == v.shape else sb[k][tuple(slice(0, n) for n in v.shape)]
        net.load_state_dict(sd)
        return net, 200
    raise ValueError(name)


def resample(X, ds, nt):
    Z = resample_poly(np.asarray(X, np.float32), 200, ds.sfreq, axis=-1).astype(np.float32)
    out = np.zeros(Z.shape[:2] + (nt,), np.float32)
    out[..., :min(nt, Z.shape[-1])] = Z[..., :nt]
    return out


def predict(net, X):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 128):
            out.append(net(torch.from_numpy(np.asarray(X[i:i + 128], np.float32)).to(DEV)).float().cpu())
    return torch.cat(out).numpy()


def fit(net, X, y, Xv, yv, epochs, patience=None, lr=LR, batch=BATCH, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        net.train()
        t0 = time.time()
        order = rng.permutation(len(X))
        for i in range(0, len(X), batch):
            b = np.sort(order[i:i + batch])
            loss = F.cross_entropy(net(torch.from_numpy(np.asarray(X[b], np.float32)).to(DEV)),
                                   torch.from_numpy(y[b].astype(np.int64)).to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if Xv is None:
            continue
        v = balanced_accuracy(yv, predict(net, Xv).argmax(1))
        print(f"  ep {ep} val {v:.3f} {time.time() - t0:.0f}s", flush=True)
        if v > best:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cogitate")
    ap.add_argument("--models", default="cbramod,labram")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--ea", action="store_true")
    ap.add_argument("--out", default="foundation")
    a = ap.parse_args()

    ds = Dataset(a.dataset)
    sfx = "_ea" if a.ea else ""
    out = RESULTS / a.dataset / f"{a.out}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}

    def eeg(s, rows=None):
        X = np.asarray(load(ds, s, "eeg"), np.float32)
        return np.matmul(whitening(X if rows is None else X[rows]).astype(np.float32), X) if a.ea else X

    for k in map(int, a.folds.split(",")):
        train, val, test = fold_split(ds, k)
        for name in a.models.split(","):
            if all(f"{name}{sfx}_cross" in res.get(s, {}) for s in test):
                continue
            net, nt = make(name, ds)
            net = net.to(DEV)
            Xtr = np.concatenate([resample(eeg(s), ds, nt).astype(np.float16) for s in train])
            ytr = np.concatenate([np.asarray(load(ds, s, "y")) for s in train])
            Xva = np.concatenate([resample(eeg(s), ds, nt) for s in val])
            yva = np.concatenate([np.asarray(load(ds, s, "y")) for s in val])
            t0 = time.time()
            net, best = fit(net, Xtr, ytr, Xva, yva, EPOCHS, PATIENCE)
            print(f"fold {k} {name}{sfx} val {best:.3f} {time.time() - t0:.0f}s", flush=True)
            del Xtr
            state = {kk: v.detach().clone() for kk, v in net.state_dict().items()}
            for s in test:
                cal, tst = calibration_rows(ds, s)
                X = resample(eeg(s, np.where(cal)[0]), ds, nt)
                y = np.asarray(load(ds, s, "y"))
                net.load_state_dict(state)
                r = res.setdefault(s, {})
                r[f"{name}{sfx}_cross"] = balanced_accuracy(y[tst], predict(net, X[tst]).argmax(1))
                tuned, _ = fit(net, X[cal], y[cal], None, None, FT_EPOCHS, lr=3e-5, batch=FT_BATCH)
                r[f"{name}{sfx}_ft"] = balanced_accuracy(y[tst], predict(tuned, X[tst]).argmax(1))
                print(s, name + sfx, round(r[f"{name}{sfx}_cross"], 3), round(r[f"{name}{sfx}_ft"], 3), flush=True)
                out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
