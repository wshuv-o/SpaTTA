import json
import os
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("SPATTA_DATA", ROOT / "datasets"))
RESULTS = Path(os.environ.get("SPATTA_RESULTS", ROOT / "results"))
CHECKPOINTS = RESULTS / "checkpoints"
PREDICTIONS = RESULTS / "predictions"
GRID = np.load(ROOT / "config" / "ico3_in_ico5.npy")
HOLDBACK = set((ROOT / "config" / "holdback.txt").read_text().split())
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EIG_THR = float(os.environ.get("SPATTA_EIG_THR", 1e-2))

DATASETS = {
    "cogitate": dict(npy="cogitate/npy", fwd="cogitate/fwd", sfreq=100),
    "leeerp": dict(npy="lee2019_erp/npy", fwd="lee2019/fwd", sfreq=100),
    "leemi": dict(npy="lee2019_mi/npy", fwd="lee2019/fwd", sfreq=50),
    "physionetmi": dict(npy="physionetmi/npy", fwd="physionetmi/fwd", sfreq=50),
    "cho2017": dict(npy="cho2017/npy", fwd="cho2017/fwd", sfreq=50),
    "bnci2014001": dict(npy="bnci2014001/npy", fwd="bnci2014001/fwd", sfreq=50),
    "erpcore_n170": dict(npy="erpcore_n170/npy", fwd="erpcore_n170/fwd", sfreq=100),
    "cogitate_holdback": dict(npy="cogitate/npy", fwd="cogitate/fwd", sfreq=100),
    "cogitate_calz": dict(npy="cogitate_calz/npy", fwd="cogitate/fwd", sfreq=100),
}


class Dataset:
    def __init__(self, name):
        d = DATASETS[name]
        self.name = name
        self.npy = DATA_ROOT / d["npy"]
        self.fwd = DATA_ROOT / d["fwd"]
        self.sfreq = d["sfreq"]
        held = name.endswith("_holdback")
        self.subjects = sorted(p.name for p in self.npy.iterdir()
                               if p.is_dir() and p.name.startswith("sub-") and (p.name in HOLDBACK) == held)
        first = np.load(self.npy / self.subjects[0] / "eeg.npy", mmap_mode="r")
        self.n_chans, self.n_times = first.shape[1], first.shape[2]
        classes = self.npy / "classes.json"
        self.n_classes = (len(json.loads(classes.read_text())) if classes.exists()
                          else len(np.unique(np.load(self.npy / self.subjects[0] / "y.npy"))))

    def folds(self, site_split=False):
        if site_split:
            return {s: 0 if "-CA" in s else 1 for s in self.subjects}
        order = np.random.default_rng(20261106).permutation(len(self.subjects))
        return {self.subjects[i]: k % 5 for k, i in enumerate(order)}
