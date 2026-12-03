import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GRID
from .encoders import BraindecodeEncoder, ConformerEncoder, EEGNetEncoder

N_VIRTUAL = 64


def encoder(kind, C, n, sfreq):
    if kind == "wide":
        return EEGNetEncoder(C, 32, 4, 128, n=n)
    if kind == "conformer":
        return ConformerEncoder(C, n=n)
    if kind == "deep4":
        return BraindecodeEncoder(C, "Deep4Net", sfreq)
    if kind.startswith("bd_"):
        return BraindecodeEncoder(C, kind[3:], sfreq)
    raise ValueError(kind)


class CorticalEncoder(nn.Module):
    def __init__(self, kind, n, sfreq, n_inputs=len(GRID)):
        super().__init__()
        self.mix = nn.Conv1d(n_inputs, N_VIRTUAL, 1, bias=False)
        self.enc = encoder(kind, N_VIRTUAL, n, sfreq)
        self.dim = self.enc.dim

    def forward(self, x):
        return self.enc(self.mix(x))


class SpaTTA(nn.Module):
    def __init__(self, cfg, n_chans, n_classes, sfreq):
        super().__init__()
        self.on_sensors = cfg["cort"] == "sensor_conformer"
        self.sens = encoder(cfg["sens"], n_chans, n_classes, sfreq)
        self.cort = (CorticalEncoder("conformer", n_classes, sfreq, n_inputs=n_chans) if self.on_sensors
                     else CorticalEncoder(cfg["cort"], n_classes, sfreq))
        self.heads = nn.ModuleList([nn.Linear(e.dim, n_classes) for e in (self.sens, self.cort)])

    def forward(self, xs, xc):
        feats = [self.sens(xs), self.cort(xs if self.on_sensors else xc)]
        logits = [h(f) for h, f in zip(self.heads, feats)]
        fused = torch.log(torch.stack([F.softmax(l, 1) for l in logits]).mean(0) + 1e-8)
        return fused, logits
