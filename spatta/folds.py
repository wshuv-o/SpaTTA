import torch

from .config import CHECKPOINTS, DEV, ROOT
from .model import SpaTTA

CFG = dict(sens="wide", cort="conformer")


def fold_model(ds, k, cfg=CFG, tag=None):
    f = ROOT / "models" / f"spatta_fold{k}.pt" if tag is None else CHECKPOINTS / ds.name / f"{tag}_fold{k}.pt"
    m = SpaTTA(cfg, ds.n_chans, ds.n_classes, ds.sfreq).to(DEV)
    m.load_state_dict(torch.load(f, map_location=DEV))
    m.eval()
    return m


def by_fold(ds, done=(), cfg=CFG, tag=None, folds_of=None):
    fold_of = folds_of or ds.folds()
    for k in sorted(set(fold_of.values())):
        test = [s for s in ds.subjects if fold_of[s] == k and s not in done]
        if test:
            yield k, test, fold_model(ds, k, cfg, tag)
