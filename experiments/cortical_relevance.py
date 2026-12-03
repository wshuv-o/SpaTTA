"""What the cortical-space encoder of SpaTTA uses, on unseen participants of every fold.

    python -m experiments.cortical_relevance relevance
    python -m experiments.cortical_relevance masking
    python -m experiments.cortical_relevance spread

relevance: |gradient x input| of the true-class logit on the shared cortical grid (up to 120 test trials per participant).
masking: accuracy with one lobe kept or removed, or with one 100-ms window kept (up to 300 test trials per participant).
spread: peak localization error and spatial dispersion of each participant's inverse (folds 0-2), in mm.
Writes results/cogitate/cortical_relevance.npz, cortical_masking.json and point_spread.json.
"""
import argparse
import json

import mne
import numpy as np
import torch

from spatta.config import DEV, GRID, RESULTS, Dataset
from spatta.data import calibration_split, load
from spatta.folds import fold_model
from spatta.geometry import inverse_operator, lead_field
from spatta.training import balanced_accuracy

LOBES = {"occipital": ["lateraloccipital", "lingual", "cuneus", "pericalcarine"],
         "temporal": ["fusiform", "inferiortemporal", "middletemporal", "superiortemporal", "parahippocampal",
                      "entorhinal", "temporalpole", "transversetemporal", "bankssts"],
         "parietal": ["superiorparietal", "inferiorparietal", "supramarginal", "postcentral", "precuneus"],
         "frontal": ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "parsopercularis",
                     "parstriangularis", "parsorbitalis", "lateralorbitofrontal", "medialorbitofrontal", "precentral",
                     "paracentral", "frontalpole"]}
WINDOWS = list(range(0, 71, 5))


class Cortical(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.cort, self.head = model.cort, model.heads[1]

    def forward(self, x):
        return self.head(self.cort(x))


def lobe_of_points():
    fs = mne.datasets.fetch_fsaverage().parent
    src = mne.read_source_spaces(fs / "fsaverage/bem/fsaverage-ico-5-src.fif", verbose="error")
    n5 = len(src[0]["vertno"])
    labels = mne.read_labels_from_annot("fsaverage", "aparc", subjects_dir=fs, verbose="error")
    lobe = np.array(["other"] * len(GRID), dtype=object)
    for i, v in enumerate(GRID):
        h = int(v >= n5)
        vert = src[h]["vertno"][v - n5 * h]
        for lab in labels:
            if lab.hemi == ("lh", "rh")[h] and vert in lab.vertices:
                for name, members in LOBES.items():
                    if lab.name.split("-")[0] in members:
                        lobe[i] = name
    return lobe


def cortical_input(ds, s, n, seed=0):
    ci, ti = calibration_split(ds, s)
    ti = np.sort(np.random.default_rng(seed).permutation(ti)[:n])
    K = torch.from_numpy(inverse_operator(ds, s, ci))
    X = torch.from_numpy(np.asarray(load(ds, s, "eeg")[ti], np.float32))
    return torch.einsum("sc,nct->nst", K, X), np.asarray(load(ds, s, "y")).astype(int)[ti]


def relevance(ds):
    rel = np.zeros((ds.n_classes, len(GRID)))
    course = np.zeros((ds.n_classes, ds.n_times))
    n = np.zeros(ds.n_classes)
    fold_of = ds.folds()
    for k in range(5):
        net = Cortical(fold_model(ds, k)).cpu().eval()
        for s in [s for s in ds.subjects if fold_of[s] == k]:
            S, y = cortical_input(ds, s, 120)
            S.requires_grad_(True)
            net(S).gather(1, torch.from_numpy(y)[:, None]).sum().backward()
            g = (S.grad * S).abs().detach().numpy()
            for c in range(ds.n_classes):
                m = y == c
                rel[c] += g[m].sum(2).sum(0)
                course[c] += g[m].sum(1).sum(0)
                n[c] += m.sum()
            print(k, s, flush=True)
    np.savez(RESULTS / ds.name / "cortical_relevance.npz", rel=rel / n[:, None], tc=course / n[:, None], n=n)


def accuracy(net, S, y):
    with torch.no_grad():
        p = torch.cat([net(S[i:i + 256].to(DEV)).argmax(1).cpu() for i in range(0, len(S), 256)]).numpy()
    return balanced_accuracy(y, p)


def masking(ds):
    lobe = lobe_of_points()
    masks = {name: torch.from_numpy((lobe == name).astype(np.float32)) for name in list(LOBES) + ["other"]}
    rel = np.load(RESULTS / ds.name / "cortical_relevance.npz")["rel"].mean(0)
    roi = torch.from_numpy(rel >= np.percentile(rel, 95))
    fold_of = ds.folds()
    res = {}
    for k in range(5):
        net = Cortical(fold_model(ds, k)).to(DEV).eval()
        for s in [s for s in ds.subjects if fold_of[s] == k]:
            S, y = cortical_input(ds, s, 300)
            r = {"full": accuracy(net, S, y)}
            for name, m in masks.items():
                mm = m[None, :, None]
                r[f"only_{name}"] = accuracy(net, S * mm, y)
                r[f"out_{name}"] = accuracy(net, S * (1 - mm), y)
                g = np.random.default_rng(1)
                F = S[torch.from_numpy((np.arange(len(S)) + g.integers(1, len(S), len(S))) % len(S))]
                r[f"fill_only_{name}"] = accuracy(net, S * mm + F * (1 - mm), y)
                r[f"fill_out_{name}"] = accuracy(net, S * (1 - mm) + F * mm, y)
            for w in WINDOWS:
                tm = torch.zeros(ds.n_times)
                tm[w:w + 10] = 1
                r[f"win_{w}"] = accuracy(net, S * tm[None, None, :], y)
            A = S.abs()[:, roi].mean(1).numpy()
            A = A - A[:, :10].mean(1, keepdims=True)
            r["roi_course"] = [A[y == c].mean(0).round(5).tolist() for c in range(ds.n_classes)]
            res[s] = r
            print(k, s, {m: round(v, 3) for m, v in r.items() if m.startswith(("full", "out_"))}, flush=True)
    out = {"per_participant": res, "lobe_points": {n: int((lobe == n).sum()) for n in masks},
           "win_start_ms": [w * 10 - 100 for w in WINDOWS], "roi_points": int(roi.sum())}
    (RESULTS / ds.name / "cortical_masking.json").write_text(json.dumps(out))


def point_spread(ds, folds=(0, 1, 2)):
    fs = mne.datasets.fetch_fsaverage().parent
    src = mne.read_source_spaces(fs / "fsaverage/bem/fsaverage-ico-5-src.fif", verbose="error")
    pos = (np.concatenate([src[h]["rr"][src[h]["vertno"]] for h in range(2)]) * 1000)[GRID]
    lobe = lobe_of_points()
    names = list(LOBES) + ["other"]
    fold_of = ds.folds()
    res = {}
    for s in [s for s in ds.subjects if fold_of[s] in folds]:
        ci, _ = calibration_split(ds, s)
        R = np.abs(inverse_operator(ds, s, ci).astype(np.float64) @ lead_field(ds, s)[:, GRID])
        ple, sd = np.empty(len(GRID)), np.empty(len(GRID))
        for j in range(len(GRID)):
            c, d = R[:, j], np.linalg.norm(pos - pos[j], axis=1)
            ple[j] = d[np.argmax(c)]
            sd[j] = np.sqrt((c ** 2 * d ** 2).sum() / (c ** 2).sum())
        res[s] = {n: [float(np.median(ple[lobe == n])), float(np.median(sd[lobe == n]))] for n in names}
        res[s]["all"] = [float(np.median(ple)), float(np.median(sd))]
        print(s, [round(x) for x in res[s]["all"]], flush=True)
    summary = {n: [float(np.median([res[s][n][0] for s in res])), float(np.median([res[s][n][1] for s in res]))]
               for n in names + ["all"]}
    (RESULTS / ds.name / "point_spread.json").write_text(json.dumps({"per_participant": res, "summary": summary}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["relevance", "masking", "spread"])
    a = ap.parse_args()
    torch.set_num_threads(4)
    ds = Dataset("cogitate")
    (RESULTS / ds.name).mkdir(parents=True, exist_ok=True)
    {"relevance": relevance, "masking": masking, "spread": point_spread}[a.mode](ds)


if __name__ == "__main__":
    main()
