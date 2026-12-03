import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import DEV
from .data import Views
from .model import SpaTTA

EPOCHS, BATCH, LR = 20, 128, 1e-3
FT_EPOCHS, FT_LR, FT_BATCH = 20, 3e-4, 64


def balanced_accuracy(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def loss_fn(model, xs, xc, y):
    _, logits = model(xs, xc)
    return sum(F.cross_entropy(l, y) for l in logits)


def predict(model, views):
    model.eval()
    P, T = [], []
    with torch.no_grad():
        for j in range(0, len(views.ix), 256):
            xs, xc, y = views.batch(views.ix[j:j + 256])
            P.append(F.softmax(model(xs, xc)[0], 1).cpu())
            T.append(y.cpu())
    return torch.cat(P).numpy(), torch.cat(T).numpy()


def train(cfg, ds, tr, va):
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SpaTTA(cfg, ds.n_chans, ds.n_classes, ds.sfreq).to(DEV)
    with torch.no_grad():
        xs, xc, _ = tr.batch(tr.ix[:8])
        model(xs, xc)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * int(np.ceil(len(tr.ix) / BATCH)))
    for ep in range(EPOCHS):
        model.train()
        order = rng.permutation(len(tr.ix))
        t0, losses = time.time(), []
        for i in range(0, len(order), BATCH):
            xs, xc, y = tr.batch(tr.ix[order[i:i + BATCH]])
            L = loss_fn(model, xs, xc, y)
            opt.zero_grad()
            L.backward()
            opt.step()
            sch.step()
            losses.append(L.item())
        P, T = predict(model, va)
        print(f"    ep {ep} loss {np.mean(losses):.3f} val {balanced_accuracy(T, P.argmax(1)):.3f} {time.time() - t0:.0f}s", flush=True)
    return model


def calibrate(model, ds, subject, cal):
    m = copy.deepcopy(model)
    opt = torch.optim.Adam(m.parameters(), lr=FT_LR)
    v = Views(ds, [subject], rows={subject: cal}, cov_rows={subject: cal})
    rng = np.random.default_rng(0)
    for _ in range(FT_EPOCHS):
        m.train()
        order = rng.permutation(len(v.ix))
        for i in range(0, len(order), FT_BATCH):
            xs, xc, y = v.batch(v.ix[order[i:i + FT_BATCH]])
            L = loss_fn(m, xs, xc, y)
            opt.zero_grad()
            L.backward()
            opt.step()
    return m
