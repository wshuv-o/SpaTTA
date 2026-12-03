"""Decoding from 32, 19 or 8 electrodes with the five fold models, without retraining and without adaptation.

    python -m experiments.fewer_electrodes

sensor: sensor-space encoder on the 64 channels rebuilt by spherical-spline interpolation.
cortical: cortical-space encoder with the inverse computed from the retained electrodes.
cortical_interp: cortical-space encoder on the interpolated channels with the full inverse.
Also stores, on 64 channels, how often the two encoders err on the same trials.
Writes results/cogitate/fewer_electrodes.json.
"""
import json

import mne
import numpy as np
import torch
import torch.nn.functional as F
from mne.channels.interpolation import _make_interpolation_matrix
from scipy.optimize import linear_sum_assignment

from spatta.config import DEV, RESULTS, Dataset
from spatta.data import calibration_split, load
from spatta.folds import by_fold
from spatta.geometry import channel_scales, lead_field, minimum_norm, whitening
from spatta.training import balanced_accuracy

LAYOUTS = {
    "32": "Fp1 Fz F3 F7 FT9 FC5 FC1 C3 T7 TP9 CP5 CP1 Pz P3 P7 O1 Oz O2 P4 P8 TP10 CP6 CP2 Cz C4 T8 FT10 FC6 FC2 F4 F8 Fp2".split(),
    "19": "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split(),
    "8": "Fz Cz Pz Oz P3 P4 O1 O2".split(),
}


def unit(p):
    A = np.c_[2 * p, np.ones(len(p))]
    c = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0][:3]
    return (p - c) / np.linalg.norm(p - c, axis=1, keepdims=True)


STD = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
STD_UNIT = dict(zip(STD, unit(np.array(list(STD.values())))))


def positions(ds, s):
    info = mne.io.read_info(ds.npy / s / "info-raw.fif", verbose=False)
    pk = mne.pick_types(info, eeg=True)
    assert [info["ch_names"][k] for k in pk] == list(np.load(ds.fwd / f"{s}.npz")["names"])
    return np.array([info["chs"][k]["loc"][:3] for k in pk])


def subset(pos, names):
    ref = np.array([STD_UNIT[n] for n in names])
    _, col = linear_sum_assignment(1 - ref @ unit(pos).T)
    return np.sort(col)


def subset_operator(G, X, sub, n):
    K = minimum_norm(G[sub], X[:, sub])
    full = np.zeros((len(K), n), np.float32)
    full[:, sub] = K
    return full


def interpolation(pos, sub, sd):
    miss = np.setdiff1d(np.arange(len(pos)), sub)
    M = np.eye(len(pos))
    if len(miss):
        u = unit(pos)
        M[miss] = 0
        M[np.ix_(miss, sub)] = _make_interpolation_matrix(u[sub], u[miss]) * sd[sub][None] / sd[miss][:, None]
        M[np.ix_(sub, sub)] = np.eye(len(sub))
    return M.astype(np.float32)


def probs(f, M, X):
    P = []
    M = torch.from_numpy(np.asarray(M, np.float32)).to(DEV)
    with torch.no_grad():
        for j in range(0, len(X), 64):
            x = torch.from_numpy(X[j:j + 64]).to(DEV)
            P.append(F.softmax(f(torch.einsum("sc,nct->nst", M, x)), 1).cpu())
    return torch.cat(P).numpy()


def run_participant(model, ds, s):
    ci, ti = calibration_split(ds, s)
    y = np.asarray(load(ds, s, "y"))[ti]
    X = load(ds, s, "eeg")
    Xc, Xt = np.asarray(X[ci], np.float32), np.asarray(X[ti], np.float32)
    pos, sd, G = positions(ds, s), channel_scales(ds, s), lead_field(ds, s)
    sens = lambda x: model.heads[0](model.sens(x))
    cort = lambda x: model.heads[1](model.cort(x))
    out = {}
    for lay in ["64"] + list(LAYOUTS):
        sub = np.arange(ds.n_chans) if lay == "64" else subset(pos, LAYOUTS[lay])
        M = interpolation(pos, sub, sd)
        Xci = np.einsum("dc,nct->ndt", M, Xc).astype(np.float32)
        Xti = np.einsum("dc,nct->ndt", M, Xt).astype(np.float32)
        pa = probs(sens, whitening(Xci).astype(np.float32), Xti)
        pc = probs(cort, subset_operator(G, Xc, sub, ds.n_chans), Xt)
        r = {"sensor": balanced_accuracy(y, pa.argmax(1)), "cortical": balanced_accuracy(y, pc.argmax(1)),
             "fused": balanced_accuracy(y, ((pa + pc) / 2).argmax(1))}
        if lay != "64":
            pi = probs(cort, minimum_norm(G, Xci), Xti)
            r["cortical_interp"] = balanced_accuracy(y, pi.argmax(1))
            r["fused_interp"] = balanced_accuracy(y, ((pa + pi) / 2).argmax(1))
        else:
            ea, ec = pa.argmax(1) != y, pc.argmax(1) != y
            r.update(err_sensor=float(ea.mean()), err_cortical=float(ec.mean()), err_both=float((ea & ec).mean()),
                     cortical_right_when_sensor_wrong=float((~ec[ea]).mean()))
        out[lay] = {k: float(v) for k, v in r.items()}
    return out


def main():
    ds = Dataset("cogitate")
    out = RESULTS / ds.name / "fewer_electrodes.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for k, test, model in by_fold(ds, res):
        for s in test:
            res[s] = run_participant(model, ds, s)
            print(k, s, {l: {a: round(v, 3) for a, v in d.items()} for l, d in res[s].items()}, flush=True)
            out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
