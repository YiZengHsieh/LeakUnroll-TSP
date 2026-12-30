"""One interface for all estimators: est(name)(y_slow) -> response (slow time); .paths if any."""
import numpy as np, torch, os
from baselines import *; from model import build, response
from leakage import to_slow; from data import load
torch.set_num_threads(1)
CF = float(open("results/fista_c.txt").read()) if os.path.exists("results/fista_c.txt") else 2.0
_c = {}
def net(name):
    if name not in _c:
        m = build(name.split("_s")[0]); m.load_state_dict(torch.load(f"results/{name}.pt")); m.eval(); _c[name] = m
    return _c[name]
def tt(y): return torch.tensor(np.asarray(y, np.complex64))[None]

@torch.no_grad()
def fista(y, c=None, its=150):
    c = CF if c is None else c
    op = net("full").op; Y = tt(y); s = c * np.sqrt(noise_var(y)); st = 1 / op.lip
    x = v = torch.zeros(1, len(op.pairs), LD, N, dtype=torch.cfloat); t = 1.0
    for _ in range(its):
        z = v + st * op.adj(Y - op.fwd(v)); m = torch.sqrt((z.abs() ** 2).sum(1, keepdim=True) + 1e-24)
        xn = z * torch.clamp(1 - st * s / m, min=0); tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        v = xn + (t - 1) / tn * (xn - x); x, t = xn, tn
    return op.fwd(x)[0].numpy()

@torch.no_grad()
def run_net(name, y):
    m = net(name); X = m(tt(y)); return response(m, X)[0].numpy(), X[0].numpy()

_rng = np.random.default_rng(5)
def sure_net(name, y, f, s2):
    """Monte-Carlo SURE of the network output: one extra forward pass."""
    b = (_rng.normal(size=y.shape) + 1j * _rng.normal(size=y.shape)) / np.sqrt(2); e = 0.1 * np.sqrt(s2)
    df = np.real(np.vdot(b, run_net(name, y + e * b)[0] - f)) / e
    return np.sum(np.abs(y - f) ** 2) + 2 * s2 * df

def leakunroll_p(y, info=False):
    s2 = noise_var(y); f, X = run_net("full", y)
    p = path_branch(y, X, net("full").op.pairs)
    if len(p[0]) == 0: return (f, 0, p) if info else f
    fp = resp(*p); a = np.sum(np.abs(y - fp) ** 2) + 2 * s2 * 2 * len(p[0]); b = sure_net("full", y, f, s2)
    use = a < b
    return ((fp if use else f), int(use), p) if info else (fp if use else f)

_W = None
def wiener(y):
    global _W
    if _W is None: _W = Wiener(to_slow(load("train")[1][:4000]))
    return _W(y)

EST = {"LS": lambda y: y, "Threshold": threshold, "LMMSE": wiener, "OMP": lambda y: resp(*omp(y)), "FISTA": fista,
       "OG-SBL": lambda y: resp(*ogsbl(y)), "NOMP": lambda y: resp(*nomp(y)),
       "ConvLISTA": lambda y: run_net("lista", y)[0], "ResCNN": lambda y: run_net("cnn", y)[0],
       "LeakUnroll-S": lambda y: run_net("plain", y)[0], "LeakUnroll": lambda y: run_net("full", y)[0], "LeakUnroll-P": leakunroll_p}
def nmse(p, t): return float(np.sum(np.abs(p - t) ** 2) / np.sum(np.abs(t) ** 2))
