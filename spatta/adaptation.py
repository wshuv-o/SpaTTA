import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DEV
from .data import Views

EPOCHS, BATCH, LR = 30, 64, 1e-3


class VirtualTransform(nn.Module):
    def __init__(self, mix, n):
        super().__init__()
        self.mix = mix
        self.T = nn.Parameter(torch.eye(n, device=DEV))

    def forward(self, x):
        return torch.einsum("dc,nct->ndt", self.T, self.mix(x))


def information_maximization(p):
    mean = p.mean(0)
    return -(p * torch.log(p + 1e-8)).sum(1).mean() + (mean * torch.log(mean + 1e-8)).sum()


def adapt(model, ds, subject, cal, test, cortical=True, epochs=EPOCHS):
    m = copy.deepcopy(model)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    vc = Views(ds, [subject], rows={subject: cal}, cov_rows={subject: cal})
    vt = Views(ds, [subject], rows={subject: test}, cov_rows={subject: cal})
    T = nn.Parameter(torch.eye(ds.n_chans, device=DEV))
    params = [T]
    if cortical:
        m.cort.mix = VirtualTransform(m.cort.mix, m.cort.mix.out_channels)
        params.append(m.cort.mix.T)
    opt = torch.optim.Adam(params, lr=LR)
    rng = np.random.default_rng(0)
    for _ in range(epochs):
        order = rng.permutation(len(vc.ix))
        for i in range(0, len(order), BATCH):
            xs, xc, _ = vc.batch(vc.ix[order[i:i + BATCH]])
            loss = information_maximization(torch.exp(m(torch.einsum("dc,nct->ndt", T, xs), xc)[0]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    P = []
    with torch.no_grad():
        for j in range(0, len(vt.ix), 256):
            xs, xc, _ = vt.batch(vt.ix[j:j + 256])
            P.append(F.softmax(m(torch.einsum("dc,nct->ndt", T, xs), xc)[0], 1).cpu())
    return torch.cat(P).numpy()
