import torch
import torch.nn as nn


class SpatialDW(nn.Conv2d):
    def forward(self, x):
        g = self.groups
        w = self.weight[:, 0, :, 0].reshape(g, -1, self.weight.shape[2])
        return torch.einsum("bgct,gdc->bgdt", x, w).reshape(x.shape[0], -1, 1, x.shape[-1])


class EEGNet(nn.Module):
    def __init__(self, C, T=80, n=4, F1=8, D=2, F2=16, k=50, p=0.25):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False), nn.BatchNorm2d(F1),
            SpatialDW(F1, F1 * D, (C, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(p),
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(p), nn.Flatten())
        with torch.no_grad():
            m = self.f(torch.zeros(1, 1, C, T)).shape[1]
        self.out = nn.Linear(m, n)

    def forward(self, x):
        return self.out(self.f(x[:, None]))


class Conformer(nn.Module):
    def __init__(self, C, T=80, n=4, k=40, depth=6, heads=10, p=0.5):
        super().__init__()
        self.tok = nn.Sequential(nn.Conv2d(1, k, (1, 11)), nn.Conv2d(k, k, (C, 1)), nn.BatchNorm2d(k), nn.ELU(),
                                 nn.AvgPool2d((1, 15), (1, 5)), nn.Dropout(p), nn.Conv2d(k, k, 1))
        layer = nn.TransformerEncoderLayer(k, heads, dim_feedforward=4 * k, dropout=p, batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, depth)
        with torch.no_grad():
            m = self.tok(torch.zeros(1, 1, C, T)).shape[-1] * k
        self.out = nn.Sequential(nn.Flatten(), nn.Linear(m, 256), nn.ELU(), nn.Dropout(p), nn.Linear(256, n))

    def forward(self, x):
        return self.out(self.enc(self.tok(x[:, None]).squeeze(2).transpose(1, 2)))


class EEGNetEncoder(nn.Module):
    def __init__(self, C, F1=8, D=2, F2=16, k=50, n=4):
        super().__init__()
        net = EEGNet(C, n=n, F1=F1, D=D, F2=F2, k=k)
        self.f = net.f
        self.dim = net.out.in_features

    def forward(self, x):
        return self.f(x[:, None])


class ConformerEncoder(nn.Module):
    def __init__(self, C, n=4):
        super().__init__()
        c = Conformer(C, n=n)
        self.tok, self.enc = c.tok, c.enc
        self.head = c.out[:4]
        self.dim = 256

    def forward(self, x):
        return self.head(self.enc(self.tok(x[:, None]).squeeze(2).transpose(1, 2)))


class BraindecodeEncoder(nn.Module):
    def __init__(self, C, name, sfreq):
        super().__init__()
        import braindecode.models as M
        self.net = getattr(M, name)(n_chans=C, n_outputs=64, n_times=80, sfreq=sfreq)
        self.dim = 64

    def forward(self, x):
        return self.net(x)
