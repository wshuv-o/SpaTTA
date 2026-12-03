"""EEG lead fields on the fsaverage ico-5 cortex.

individual: fsaverage scaled along three axes to each participant's digitized head (fiducials, then iterative closest
points), three-layer BEM (0.3, 0.006, 0.3 S/m), fixed orientation normal to the cortex, average-referenced.
template: one fsaverage model with the recorded or standard 10-05 electrode positions, shared by every participant.

    python -m preprocessing.head_models individual --dataset cogitate
    python -m preprocessing.head_models template --dataset leeerp
"""
import argparse
import os
import shutil

import mne
import numpy as np

from spatta.config import DATA_ROOT, DATASETS

mne.set_log_level("error")


def forward(info, trans, src, bem):
    f = mne.make_forward_solution(info, trans=trans, src=src, bem=bem, meg=False, eeg=True, mindist=0.0, n_jobs=2)
    f = mne.convert_forward_solution(f, surf_ori=True, force_fixed=True, use_cps=True)
    assert all(len(a["vertno"]) == len(b["vertno"]) for a, b in zip(src, f["src"])), "sources dropped"
    G = f["sol"]["data"]
    return (G - G.mean(0, keepdims=True)).astype(np.float32), np.array(f["sol"]["row_names"])


def individual(npy, out, fs):
    for d in sorted(p for p in npy.glob("sub-*") if p.is_dir()):
        o = out / f"{d.name}.npz"
        if o.exists():
            continue
        info = mne.io.read_info(d / "info-raw.fif")
        info = mne.pick_info(info, mne.pick_types(info, meg=False, eeg=True, exclude=[]))
        co = mne.coreg.Coregistration(info, "fsaverage", fs, fiducials="auto")
        co.set_scale_mode("3-axis").fit_fiducials().fit_icp(n_iterations=20)
        co.omit_head_shape_points(distance=5 / 1000).fit_icp(n_iterations=20)
        name = f"fsavg_{d.name}"
        mne.scale_mri("fsaverage", name, co.scale, overwrite=True, subjects_dir=fs, skip_fiducials=True, labels=False,
                      annot=False)
        bem = mne.make_bem_solution(mne.make_bem_model(name, ico=4, conductivity=(0.3, 0.006, 0.3), subjects_dir=fs))
        src = mne.read_source_spaces(fs / name / "bem" / f"{name}-ico-5-src.fif")
        G, names = forward(info, co.trans, src, bem)
        err = co.compute_dig_mri_distances()
        np.savez(o, Ge=G, names=names, scale=co.scale, coreg_err=err)
        shutil.rmtree(fs / name)
        print(d.name, "coregistration error median mm", round(float(np.median(err) * 1000), 2), flush=True)


def template(npy, out, fs):
    info = mne.io.read_info(npy / "info-raw.fif")
    info = mne.pick_info(info, mne.pick_types(info, meg=False, eeg=True, exclude=[]))
    pos = np.array([c["loc"][:3] for c in info["chs"]])
    if not np.isfinite(pos).all() or np.abs(pos).sum() == 0 or len(np.unique(pos.round(5), axis=0)) < len(pos):
        m = mne.channels.make_standard_montage("standard_1005")
        low = {k.lower(): k for k in m.ch_names}
        low.update({"cb1": "I1", "cb2": "I2"})
        missing = [c for c in info["ch_names"] if c.lower().strip(".") not in low]
        assert not missing, missing
        info = mne.create_info([low[c.lower().strip(".")] for c in info["ch_names"]], 100.0, "eeg")
        info.set_montage(m)
    src = mne.read_source_spaces(fs / "fsaverage/bem/fsaverage-ico-5-src.fif")
    bem = mne.read_bem_solution(fs / "fsaverage/bem/fsaverage-5120-5120-5120-bem-sol.fif")
    G, names = forward(info, "fsaverage", src, bem)
    t = out / "template.npz"
    np.savez(t, Ge=G, names=names, scale=np.ones(3))
    for d in npy.glob("sub-*"):
        f = out / f"{d.name}.npz"
        if not f.exists():
            os.link(t, f)
    print("template", G.shape, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["individual", "template"])
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    d = DATASETS[a.dataset]
    npy, out = DATA_ROOT / d["npy"], DATA_ROOT / d["fwd"]
    out.mkdir(parents=True, exist_ok=True)
    fs = mne.datasets.fetch_fsaverage().parent
    individual(npy, out, fs) if a.kind == "individual" else template(npy, out, fs)


if __name__ == "__main__":
    main()
