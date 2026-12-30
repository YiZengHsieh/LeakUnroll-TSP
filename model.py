"""LeakUnroll: unrolled group-sparse recovery on a prolate per-path leakage basis."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import leakage as L
from otfs import N, MW, R0, KP


class Leakage(nn.Module):
    """A: coefficient tensor X (B,Q,LD,N) -> slow-time window (B,MW,N), and its adjoint."""
    def __init__(self, pairs):
        super().__init__()
        self.pairs = list(pairs); R = 1 + max(max(p) for p in self.pairs)
        A, U, *_ = L.basis(R)
        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))
        self.register_buffer("U", torch.tensor(U, dtype=torch.float32))
        self.I = sorted({i for i, _ in self.pairs})
        with torch.no_grad():
            x = torch.randn(1, len(self.pairs), L.LD, N, dtype=torch.cfloat)
            for _ in range(60):
                x = self.adj(self.fwd(x)); lip = x.norm(); x = x / lip
        self.lip = float(lip)

    def fwd(self, X):
        W = torch.fft.ifft(X, dim=-1) * N
        out = 0
        for i in self.I:
            w = sum(W[:, q] * self.U[j] for q, (a, j) in enumerate(self.pairs) if a == i)
            out = out + torch.complex(self.A[i] @ w.real, self.A[i] @ w.imag)
        return out

    def adj(self, Y):
        T = {i: torch.complex(self.A[i].T @ Y.real, self.A[i].T @ Y.imag) for i in self.I}
        return torch.fft.fft(torch.stack([T[i] * self.U[j] for i, j in self.pairs], 1), dim=-1)


def to_dd(y):
    return torch.fft.fft(y, dim=-1) / np.sqrt(N)          # circular Doppler axis, pilot at k=0


def cconv(x, w, pd, pk):
    """complex 2-D convolution without bias; circular in Doppler, zero-extended by pd in delay."""
    wr, wi = w
    W = torch.cat([torch.cat([wr, -wi], 1), torch.cat([wi, wr], 1)], 0)
    v = torch.cat([x.real, x.imag], 1)
    v = F.pad(F.pad(v, (pk, pk, 0, 0), mode="circular"), (0, 0, pd, pd))
    o = F.conv2d(v, W); q = o.shape[1] // 2
    return torch.complex(o[:, :q], o[:, q:])


def noise_level(y):               # robust estimate of the noise std per complex bin (DD domain)
    return torch.sqrt(torch.median((to_dd(y).abs() ** 2).flatten(1), 1).values / np.log(2) + 1e-20)


class LeakUnroll(nn.Module):
    """switches: corr (cross-cell branch C), dk (learned residual kernels), aware (noise-aware
    thresholds; False = one absolute threshold per layer), gmap (static per-bin gain map)."""
    def __init__(self, layers=10, pairs=L.PAIRS, corr=True, dk=True, aware=True, gmap=False):
        super().__init__()
        self.op = Leakage(pairs); Q = len(self.op.pairs); self.L = layers
        self.sw = dict(corr=corr, dk=dk, aware=aware)
        self.alpha = nn.Parameter(torch.full((layers, Q), 1.0))      # step * lip, per basis function
        self.beta = nn.Parameter(torch.linspace(0.0, 0.6, layers))
        self.ta = nn.Parameter(torch.full((layers,), 1.0 if aware else -3.0))
        self.tb = nn.Parameter(torch.full((layers,), 1.0))
        self.rho = nn.Parameter(torch.full((layers,), 0.5))
        self.k = nn.Parameter(torch.zeros(2, layers, Q, 1, 5, 5)) if dk else None
        self.c = nn.Parameter(torch.zeros(2, Q, Q, 3, 3)) if corr else None
        self.gam = nn.Parameter(torch.full((layers,), 0.3)) if corr else None
        self.g = nn.Parameter(torch.ones(MW, N)) if gmap else None

    def shrink(self, z, l, s, sr):
        m = torch.sqrt((z.abs() ** 2).sum(1, keepdim=True) + 1e-24)
        if self.sw["aware"]:
            t = F.softplus(self.ta[l]) * s + F.softplus(self.tb[l]) * sr
        else:
            t = 10 ** self.ta[l] * torch.ones_like(s)
        t = t[:, None, None, None]
        t = t / (1 + F.softplus(self.rho[l]) * m / t)
        return z * torch.clamp(1 - t / m, min=0)

    def forward(self, y, every=False):
        op = self.op
        if self.g is not None:                                       # static gain map, DD domain
            y = torch.fft.ifft(to_dd(y) * self.g, dim=-1) * np.sqrt(N)
        s = noise_level(y)
        x = xp = torch.zeros(y.shape[0], len(op.pairs), L.LD, N, dtype=y.dtype, device=y.device)
        r = y; outs = []
        for l in range(self.L):
            v = x + self.beta[l] * (x - xp) if l else x
            r = y - op.fwd(v) if l else y
            z = v + self.alpha[l][:, None, None] / op.lip * op.adj(r)
            if self.k is not None:
                rd = to_dd(r)[:, None, R0 - 2:R0 + L.LD + 2]
                z = z + cconv(rd, (self.k[0, l], self.k[1, l]), 0, 2)
            if self.c is not None:
                z = z + self.gam[l] * cconv(z, self.c, 1, 1)
            sr = torch.sqrt((r.abs() ** 2).mean((1, 2)) + 1e-20)
            xp, x = x, self.shrink(z, l, s, sr)
            if every:
                outs.append(x)
        return outs if every else x


class ConvLISTA(LeakUnroll):
    """Convolutional LISTA with a single averaged kernel (Q=1): the structure of earlier work."""
    def __init__(self, layers=10):
        super().__init__(layers, pairs=[(0, 0)])


class ResCNN(nn.Module):
    """Black-box residual CNN denoiser of the window (DD domain), scale-normalised input."""
    def __init__(self, ch=32, depth=8):
        super().__init__()
        self.net = nn.ModuleList([nn.Conv2d(2 if i == 0 else ch, 2 if i == depth - 1 else ch, 3)
                                  for i in range(depth)])

    def forward(self, y, every=False):
        d = to_dd(y); s = torch.sqrt((d.abs() ** 2).mean((1, 2), keepdim=True))
        v = torch.stack([d.real / s[..., :], d.imag / s[..., :]], 1); h = v
        for i, c in enumerate(self.net):
            h = c(F.pad(F.pad(h, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1)))
            if i < len(self.net) - 1:
                h = F.relu(h)
        o = torch.complex((v - h)[:, 0], (v - h)[:, 1]) * s
        o = torch.fft.ifft(o, dim=-1) * np.sqrt(N)
        return [o] if every else o


def response(model, out):
    return out if isinstance(model, ResCNN) else model.op.fwd(out)


def build(name):
    A = L.PAIRS
    P9 = [(i, j) for i in range(3) for j in range(3)]
    return {"full": lambda: LeakUnroll(), "nocorr": lambda: LeakUnroll(corr=False),
            "nodk": lambda: LeakUnroll(dk=False), "plain": lambda: LeakUnroll(corr=False, dk=False),
            "noaware": lambda: LeakUnroll(aware=False), "gmap": lambda: LeakUnroll(gmap=True),
            "nods": lambda: LeakUnroll(), "narrow": lambda: LeakUnroll(),
            "rank3": lambda: LeakUnroll(pairs=A[:3]), "rank9": lambda: LeakUnroll(pairs=P9),
            "lista": lambda: ConvLISTA(), "cnn": lambda: ResCNN()}[name]()
