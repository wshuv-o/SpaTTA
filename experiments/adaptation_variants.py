"""Variants of the label-free adaptation on the five fold models, no retraining.

    python -m experiments.adaptation_variants

free: T and S unconstrained, as SpaTTA. orth: T and S restricted to rotations. div05, div2: spread term weighted 0.5 or 2.
mix: the cortical mix B adapted instead of S. norm: T, S and every normalization scale and shift adapted.
imbal: alignment, inverse and adaptation from a class-imbalanced unlabeled set.
Writes results/cogitate/adaptation_variants.json.
"""
import copy
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spatta.adaptation import BATCH, EPOCHS, LR, VirtualTransform
from spatta.config import DEV, RESULTS, Dataset
from spatta.data import Views, calibration_split, load
from spatta.folds import by_fold
from spatta.training import balanced_accuracy, predict


class VirtualRotation(nn.Module):
    def __init__(self, mix, n):
        super().__init__()
        self.mix = mix
        self.B = nn.Parameter(torch.zeros(n, n, device=DEV))

    def forward(self, x):
        return torch.einsum("dc,nct->ndt", torch.matrix_exp(self.B - self.B.T), self.mix(x))


def transform_size(M):
    u, _, vt = np.linalg.svd(M)
    R = u @ vt
    angle = float(np.degrees(np.arccos(np.clip(np.trace(R) / len(R), -1, 1))))
    return [float(np.linalg.norm(M - np.eye(len(M))) / np.sqrt(len(M))), angle]


def fit(model, ds, s, ci, ti, kind="free", w=1.0):
    m = copy.deepcopy(model)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    vc = Views(ds, [s], rows={s: ci}, cov_rows={s: ci})
    vt = Views(ds, [s], rows={s: ti}, cov_rows={s: ci})
    n, nv = ds.n_chans, m.cort.mix.out_channels
    if kind == "orth":
        a = nn.Parameter(torch.zeros(n, n, device=DEV))
        m.cort.mix = VirtualRotation(m.cort.mix, nv)
        params = [a, m.cort.mix.B]
        T = lambda: torch.matrix_exp(a - a.T)
    else:
        t = nn.Parameter(torch.eye(n, device=DEV))
        params = [t]
        T = lambda: t
        if kind == "mix":
            for q in m.cort.mix.parameters():
                q.requires_grad_(True)
                params.append(q)
        else:
            m.cort.mix = VirtualTransform(m.cort.mix, nv)
            params.append(m.cort.mix.T)
        if kind == "norm":
            for mod in m.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                    for q in (mod.weight, mod.bias):
                        if q is not None:
                            q.requires_grad_(True)
                            params.append(q)
    opt = torch.optim.Adam(params, lr=LR)
    rng = np.random.default_rng(0)
    for _ in range(EPOCHS):
        order = rng.permutation(len(vc.ix))
        for i in range(0, len(order), BATCH):
            xs, xc, _ = vc.batch(vc.ix[order[i:i + BATCH]])
            p = torch.exp(m(torch.einsum("dc,nct->ndt", T(), xs), xc)[0])
            mean = p.mean(0)
            loss = -(p * torch.log(p + 1e-8)).sum(1).mean() + w * (mean * torch.log(mean + 1e-8)).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    P = []
    with torch.no_grad():
        for j in range(0, len(vt.ix), 256):
            xs, xc, _ = vt.batch(vt.ix[j:j + 256])
            P.append(F.softmax(m(torch.einsum("dc,nct->ndt", T(), xs), xc)[0], 1).cpu())
    size = None
    if kind == "free":
        size = {"T": transform_size(t.detach().cpu().numpy()), "S": transform_size(m.cort.mix.T.detach().cpu().numpy())}
    return torch.cat(P).numpy(), size


def main():
    ds = Dataset("cogitate")
    out = RESULTS / ds.name / "adaptation_variants.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for k, test, model in by_fold(ds, res):
        for s in test:
            ci, ti = calibration_split(ds, s)
            Y = np.asarray(load(ds, s, "y"))
            y = Y[ti]
            r = {}
            p, r["size"] = fit(model, ds, s, ci, ti, "free")
            r["free"] = balanced_accuracy(y, p.argmax(1))
            for name, kind, w in (("orth", "orth", 1.0), ("div05", "free", 0.5), ("div2", "free", 2.0),
                                  ("mix", "mix", 1.0), ("norm", "norm", 1.0)):
                r[name] = balanced_accuracy(y, fit(model, ds, s, ci, ti, kind, w)[0].argmax(1))
            yc = Y[ci]
            rng = np.random.default_rng(1)
            keep = np.sort(np.r_[ci[yc < 2], rng.choice(ci[yc == 2], (yc == 2).sum() // 3, replace=False),
                                 rng.choice(ci[yc == 3], (yc == 3).sum() // 3, replace=False)])
            r["imbal"] = balanced_accuracy(y, fit(model, ds, s, keep, ti, "free")[0].argmax(1))
            r["imbal_frozen"] = balanced_accuracy(y, predict(model, Views(ds, [s], rows={s: ti}, cov_rows={s: keep}))[0].argmax(1))
            res[s] = r
            print(s, {a: round(b, 3) for a, b in r.items() if a != "size"}, flush=True)
            out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
