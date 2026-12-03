"""The six further datasets in the per-participant layout: eeg.npy (n x C x 80), y.npy, run.npy, info-raw.fif.

Motor imagery: average reference, 0.5-24 Hz, 50 Hz, 0.4-2.0 s after the cue. ERP: 0.5-40 Hz, 100 Hz, -0.1 to 0.69 s,
baseline-corrected, every target and an equal random number of non-targets per run. Channels z-scored within each participant.

    python -m preprocessing.further_datasets physionetmi
    python -m preprocessing.further_datasets leeerp
    python -m preprocessing.further_datasets erpcore_n170

Set MNE_DATA to the download folder.
"""
import argparse
import json
import os
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from spatta.config import DATA_ROOT, DATASETS

mne.set_log_level("ERROR")


def save_info(out, info):
    if not (out / "info-raw.fif").exists():
        mne.io.RawArray(np.zeros((len(info["ch_names"]), 1)), info).save(out / "info-raw.fif", overwrite=True)


def zscore(X):
    return (X - X.mean((0, 2), keepdims=True)) / (X.std((0, 2), keepdims=True) + 1e-12)


def write(d, X, y, run, dtype=np.float32, sd=None):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "eeg.npy", X.astype(dtype))
    np.save(d / "y.npy", y)
    if sd is not None:
        np.save(d / "eeg_sd.npy", sd)
    np.save(d / "run.npy", run)


def moabb_dataset(name, out):
    import moabb.datasets as D
    from moabb.paradigms import LeftRightImagery
    ds = {"physionetmi": lambda: D.PhysionetMI(imagined=True, executed=False), "cho2017": D.Cho2017,
          "bnci2014001": D.BNCI2014_001}[name]()
    par = LeftRightImagery(fmin=0.5, fmax=24, resample=50, tmin=0.4, tmax=2.0)
    classes = None
    for sj in ds.subject_list:
        d = out / f"sub-{sj:03d}"
        if (d / "run.npy").exists():
            continue
        try:
            ep, y, meta = par.get_data(ds, [sj], return_epochs=True)
        except Exception as e:
            print("FAIL", sj, repr(e)[:200], flush=True)
            continue
        ep = ep.copy().set_eeg_reference("average", projection=False)
        X = ep.get_data(copy=False).astype(np.float32)[:, :, :80]
        if X.shape[2] < 80:
            continue
        if classes is None:
            classes = sorted(set(y))
            (out / "classes.json").write_text(json.dumps(classes))
            save_info(out, ep.info.copy())
        yi = np.array([classes.index(v) for v in y])
        key = (meta["session"].astype(str) + "|" + meta["run"].astype(str)).values
        order = list(dict.fromkeys(key))
        run = np.array([order.index(k) for k in key])
        if len(np.unique(run)) < 3:
            run = np.zeros(len(yi), int)
            for c in np.unique(yi):
                ix = np.where(yi == c)[0]
                run[ix] = np.minimum(np.arange(len(ix)) * 4 // len(ix), 3)
        write(d, zscore(X), yi, run)
        print(sj, X.shape, np.bincount(yi), "runs", len(np.unique(run)), flush=True)


def lee(name, out):
    from moabb.datasets import Lee2019_ERP, Lee2019_MI
    erp = name == "leeerp"
    ds = (Lee2019_ERP if erp else Lee2019_MI)(train_run=True, test_run=True)
    cls = {"NonTarget": 0, "Target": 1} if erp else {"left_hand": 0, "right_hand": 1}
    for i in range(1, 55):
        d = out / f"sub-{i:02d}"
        if (d / "run.npy").exists():
            continue
        data = ds.get_data(subjects=[i])[i]
        E, Y, R = [], [], []
        rng = np.random.default_rng(0)
        for r, (sess, run) in enumerate((s, q) for s in sorted(data) for q in sorted(data[s])):
            raw = data[sess][run].copy().pick("eeg").load_data(verbose="error")
            raw.set_eeg_reference("average", projection=False, verbose="error")
            if erp:
                raw.filter(0.5, 40.0, verbose="error").resample(100.0, npad="auto", verbose="error")
            else:
                raw.filter(0.5, 24.0, verbose="error").resample(50.0, npad="auto", verbose="error")
            ev, eid = mne.events_from_annotations(raw, event_id=cls, verbose="error")
            if erp:
                ep = mne.Epochs(raw, ev, event_id=eid, tmin=-0.1, tmax=0.69, baseline=(None, 0), preload=True,
                                event_repeated="drop", verbose="error")
            else:
                ep = mne.Epochs(raw, ev, event_id=eid, tmin=0.4, tmax=2.0, baseline=None, preload=True, verbose="error")
            inv = {v: k for k, v in eid.items()}
            y = np.array([cls[inv[c]] for c in ep.events[:, 2]])
            keep = np.arange(len(y))
            if erp:
                tg = np.where(y == 1)[0]
                keep = np.sort(np.r_[tg, rng.choice(np.where(y == 0)[0], len(tg), replace=False)])
            E.append(ep.get_data()[keep][:, :, :80])
            Y.append(y[keep])
            R.append(np.full(len(keep), r))
            save_info(out, ep.info.copy())
        E = np.concatenate(E)
        sd = E.std((0, 2))
        z = (E - E.mean((0, 2), keepdims=True)) / sd[None, :, None]
        write(d, z, np.concatenate(Y).astype(np.int64), np.concatenate(R).astype(np.int64), np.float16, sd if erp else None)
        print(d.name, E.shape, flush=True)


def erpcore(out):
    import moabb.datasets as D
    classes = ["face", "car", "scrambled face", "scrambled car"]
    (out / "classes.json").write_text(json.dumps(classes))
    cls = lambda v: 0 if 1 <= v <= 40 else 1 if 41 <= v <= 80 else 2 if 101 <= v <= 140 else 3 if 141 <= v <= 180 else -1
    ds = D.ErpCore2021_N170()
    for sj in ds.subject_list:
        d = out / f"sub-{sj:03d}"
        if (d / "run.npy").exists():
            continue
        ds.data_path(sj)
        root = Path(os.environ["MNE_DATA"]) / "MNE-erpcore2021-data" / f"sub-{sj:03d}" / "eeg"
        raw = mne.io.read_raw_eeglab(root / f"sub-{sj:03d}_task-N170_eeg.set", preload=True)
        ev = pd.read_csv(root / f"sub-{sj:03d}_task-N170_events.tsv", sep="\t")
        raw.pick([c for c in raw.ch_names if not c.upper().startswith(("HEOG", "VEOG"))])
        raw.set_eeg_reference("average", projection=False)
        raw.filter(0.5, 40.0)
        st = ev[ev["trial_type"] == "stimulus"]
        y = np.array([cls(int(v)) for v in st["value"]])
        keep = y >= 0
        events = np.c_[st["sample"].to_numpy()[keep].astype(int), np.zeros(keep.sum(), int), y[keep]]
        ep = mne.Epochs(raw, events, tmin=-0.1, tmax=0.70, baseline=(-0.1, 0.0), preload=True, reject=None,
                        event_repeated="drop")
        ep.resample(100.0)
        X = ep.get_data(copy=False).astype(np.float32)[:, :, :80]
        yi = ep.events[:, 2]
        run = np.zeros(len(yi), int)
        for c in range(4):
            ix = np.where(yi == c)[0]
            run[ix] = np.minimum(np.arange(len(ix)) * 4 // max(len(ix), 1), 3)
        save_info(out, ep.info)
        write(d, zscore(X), yi, run)
        print(sj, X.shape, np.bincount(yi, minlength=4), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["physionetmi", "cho2017", "bnci2014001", "leeerp", "leemi",
                                        "erpcore_n170"])
    a = ap.parse_args()
    out = DATA_ROOT / DATASETS[a.dataset]["npy"]
    out.mkdir(parents=True, exist_ok=True)
    if a.dataset.startswith("lee"):
        lee(a.dataset, out)
    elif a.dataset == "erpcore_n170":
        erpcore(out)
    else:
        moabb_dataset(a.dataset, out)
    for d in out.glob("sub-*"):
        if not (d / "run.npy").exists():
            d.rename(d.with_name(d.name.replace("sub-", "inc-")))


if __name__ == "__main__":
    main()
