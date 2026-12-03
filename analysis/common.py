import json

import numpy as np
import torch
from scipy.stats import wilcoxon

from spatta.config import RESULTS

FURTHER = [("leeerp", "Lee ERP"), ("leemi", "Lee MI"), ("physionetmi", "PhysioNet MI"), ("cho2017", "Cho 2017"),
           ("bnci2014001", "BNCI 2014-001"), ("erpcore_n170", "ERP CORE")]
FOUNDATION_PARAMS = {"labram": 5817940, "cbramod": 4975204}


def load(dataset, name):
    return json.loads((RESULTS / dataset / f"{name}.json").read_text())


class Scores(np.ndarray):
    def mean(self, *a, **k):
        return 100 * np.asarray(self).mean(*a, **k)

    def std(self, *a, **k):
        return 100 * np.asarray(self).std(*a, **k)


def column(d, key, people, sub=None):
    return np.array([(d[p][key][sub] if sub else d[p][key]) for p in people], float).view(Scores)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a - b
    return {"delta": float(100 * d.mean()), "higher": int((d > 0).sum()), "n": len(d), "p": float(wilcoxon(a, b).pvalue)}


def fmt_p(p, decimal_from=0.01):
    if p >= decimal_from:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def fmt_n(n):
    return f"{n:,}".replace(",", "\\,") if n >= 10000 else str(n)


def bootstrap_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def cohen_dz(d):
    return float(d.mean() / d.std(ddof=1))


def n_params(module):
    return sum(p.numel() for p in module.parameters())


def model_params(n_chans=64, n_classes=4):
    from baselines.common import MODELS
    from spatta.model import SpaTTA
    out = {name: n_params(make(n_chans, n_classes)) for name, make in MODELS.items()}
    with torch.no_grad():
        full = SpaTTA(dict(sens="wide", cort="conformer"), n_chans, n_classes, 100)
        twin = SpaTTA(dict(sens="wide", cort="sensor_conformer"), n_chans, n_classes, 100)
    out["spatta"] = n_params(full)
    out["sensor"] = n_params(full.sens) + n_params(full.heads[0])
    out["cortical"] = n_params(full.cort) + n_params(full.heads[1])
    out["sensor_twin"] = n_params(twin)
    return out
