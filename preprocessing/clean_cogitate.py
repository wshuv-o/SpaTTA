"""Cogitate BIDS runs to cleaned continuous EEG at 200 Hz, one .npz per run and one info-raw.fif per participant.

Robust bad-channel detection, spherical-spline interpolation, average reference, ICA removal of eye and heart
components, band-pass 0.5-40 Hz, resampling to 200 Hz.

    python -m preprocessing.clean_cogitate --bids datasets/cogitate/bids --out datasets/cogitate/clean
"""
import argparse
import json
from pathlib import Path

import mne
import numpy as np
from joblib import Parallel, delayed

SFREQ = 200.0
L_FREQ, H_FREQ = 0.5, 40.0


def eeg_bads(raw, z=5.0, min_corr=0.5):
    d = raw.get_data(picks="eeg")
    names = np.array(raw.copy().pick("eeg").ch_names)
    lv = np.log(d.var(axis=1) + 1e-30)
    med = np.median(lv)
    mad = np.median(np.abs(lv - med)) * 1.4826 + 1e-12
    r = np.abs(np.corrcoef(d[:, ::5]))
    np.fill_diagonal(r, 0)
    alone = np.nan_to_num(r).max(axis=1) < min_corr
    return list(names[((np.abs(lv - med) / mad > z) & alone) | (d.std(axis=1) < 1e-8)])


def ica_clean(raw, n_bad):
    fit = raw.copy().filter(1.0, 40.0, picks=["eeg", "eog", "ecg"], verbose="error")
    fit.resample(SFREQ, npad="auto", verbose="error")
    n_comp = min(40, len(fit.copy().pick("eeg").ch_names) - n_bad - 1)
    ica = mne.preprocessing.ICA(n_components=n_comp, method="fastica", max_iter="auto", random_state=0, verbose="error")
    ica.fit(fit, picks="eeg", verbose="error")
    eog = ica.find_bads_eog(fit, verbose="error")[0] if "eog" in fit else []
    ecg = []
    if "ecg" in fit:
        for method in ("correlation", "ctps"):
            ecg += ica.find_bads_ecg(fit, method=method, verbose="error")[0]
    ica.exclude = sorted(set(eog) | set(ecg))
    ica.apply(raw, verbose="error")
    return {"n_comp": int(ica.n_components_), "eog": list(map(int, eog)), "ecg": sorted(set(map(int, ecg)))}


def process_run(fif, out_dir):
    out = out_dir / fif.name.replace("_meg.fif", ".npz")
    if out.exists():
        return out.name, "skip"
    raw = mne.io.read_raw_fif(fif, preload=True, allow_maxshield=True, verbose="error")
    sidecar = fif.with_name(fif.name.replace(".fif", ".json"))
    if sidecar.exists():
        want = json.loads(sidecar.read_text()).get("RecordingDuration")
        if want and abs(raw.times[-1] - want) > 2.0:
            raise ValueError(f"truncated: {raw.times[-1]:.0f}s of {want:.0f}s")
    raw.pick(["eeg", "eog", "ecg", "stim"])
    raw.info["bads"] = eeg_bads(raw.copy().pick("eeg").filter(1.0, 40.0, verbose="error"))
    bads = list(raw.info["bads"])
    if bads:
        raw.interpolate_bads(reset_bads=True, verbose="error")
    raw.set_eeg_reference("average", projection=False, verbose="error")
    ica = ica_clean(raw, len(bads))
    events = (mne.find_events(raw, stim_channel="STI101", min_duration=0.002, shortest_event=1, verbose="error")
              if "STI101" in raw.ch_names else np.zeros((0, 3), int))
    raw.filter(L_FREQ, H_FREQ, picks=["eeg", "eog", "ecg"], n_jobs=1, verbose="error")
    sf0, fs0 = raw.info["sfreq"], raw.first_samp
    raw.resample(SFREQ, npad="auto", verbose="error")
    ev = events.copy()
    ev[:, 0] = np.round((ev[:, 0] - fs0) * SFREQ / sf0).astype(int)
    np.savez(out, eeg=raw.get_data(picks="eeg").astype(np.float32), events=ev,
             eeg_names=np.array(raw.copy().pick("eeg").ch_names))
    info_f = out_dir / "info-raw.fif"
    if not info_f.exists():
        mne.io.write_info(info_f, raw.copy().pick("eeg").info)
    return out.name, json.dumps({"eeg_bads": bads, "ica": ica})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    jobs = []
    for meg_dir in sorted(Path(a.bids).glob("sub-*/ses-*/meg")):
        out_dir = Path(a.out) / meg_dir.parts[-3]
        out_dir.mkdir(parents=True, exist_ok=True)
        for fif in sorted(meg_dir.glob("*_task-dur_*_meg.fif")):
            if "_split-" in fif.name and "_split-01_" not in fif.name:
                continue
            jobs.append((fif, out_dir))

    def safe(*j):
        try:
            return process_run(*j)
        except Exception as e:
            return j[0].name, f"ERROR {type(e).__name__}: {e}"

    with open(Path(a.out) / "clean_log.tsv", "a") as f:
        for name, msg in Parallel(n_jobs=a.jobs)(delayed(safe)(*j) for j in jobs):
            print(name, msg)
            f.write(f"{name}\t{msg}\n")


if __name__ == "__main__":
    main()
