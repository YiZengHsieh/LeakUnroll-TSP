"""python train.py VARIANT [steps] [seed] -- trains one variant from scratch, saves results/VARIANT.pt"""
import sys, time, json, os, numpy as np, torch
from data import load
from leakage import to_slow
from otfs import EP
from model import build, response
torch.set_num_threads(1)

def slow(Y): return torch.tensor(to_slow(Y).astype(np.complex64))

def noisy(y, snr, gen):
    s = torch.sqrt(10 ** (-snr / 10) / EP / 2)[:, None, None]
    return y + s * torch.complex(torch.randn(y.shape, generator=gen), torch.randn(y.shape, generator=gen))

def nm(p, t): return (p - t).abs().pow(2).sum((1, 2)) / t.abs().pow(2).sum((1, 2))

if __name__ == "__main__":
    name = sys.argv[1]; steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000; B = 12
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42; tag = name if seed == 42 else f"{name}_s{seed}"
    torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed); os.makedirs("results", exist_ok=True)
    Y, C, _ = load("train"); Y, C = slow(Y), slow(C)
    Yv, Cv, _ = load("val"); Yv, Cv = slow(Yv), slow(Cv)
    gv = torch.Generator().manual_seed(7)
    V = {s: noisy(Yv, torch.full((len(Yv),), float(s)), gv) for s in (0, 10, 20)}
    m = build(name); npar = sum(p.numel() for p in m.parameters() if p.requires_grad)
    lr = 1e-3 if name == "cnn" else 3e-3
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    lo, hi = (0., 20.) if name == "narrow" else (-10., 30.)
    t0 = time.time(); hist = []
    for st in range(steps):
        i = torch.randint(len(Y), (B,), generator=gen)
        y = noisy(Y[i], lo + (hi - lo) * torch.rand(B, generator=gen), gen)
        outs = m(y, every=True)
        if name == "nods": outs = outs[-1:]
        w = [0.5 ** (len(outs) - 1 - k) for k in range(len(outs))]
        loss = sum(a * torch.log10(nm(response(m, o), C[i]) + 1e-6).mean() for a, o in zip(w, outs) if a > 1e-2) / sum(w)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        if (st + 1) % 250 == 0:
            with torch.no_grad():
                v = [float(10 * torch.log10(torch.cat([nm(response(m, m(a)), c) for a, c in zip(V[s].split(50), Cv.split(50))])).mean()) for s in V]
            hist.append([st + 1, *v]); print(name, npar, st + 1, "%.2f %.2f %.2f" % tuple(v), "%.0fs" % (time.time() - t0), flush=True)
            torch.save(m.state_dict(), f"results/{tag}.pt")
            json.dump(dict(params=npar, steps=steps, seconds=time.time() - t0, hist=hist), open(f"results/{tag}.json", "w"))
