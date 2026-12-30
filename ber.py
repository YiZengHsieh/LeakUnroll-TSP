"""End-to-end BER: embedded pilot, estimated window -> LTV operator -> LMMSE-CG detection (QPSK)."""
import numpy as np, json, time
from multiprocessing import Pool
from otfs import *; from leakage import to_slow, from_slow
_kk = (np.arange(N) - KP); _ll = np.arange(MW) - R0

class LTV:
    def __init__(self, Yw):                       # Yw: pilot response window / sqrt(EP), DD domain
        h = Yw * np.exp(-2j * np.pi * _kk[None] * (LP + _ll)[:, None] / MN)
        keep = np.sum(np.abs(h) ** 2, 1); self.l = np.flatnonzero(keep > 1e-7 * keep.sum()); h = h[self.l]
        E = np.exp(2j * np.pi * np.outer(np.arange(M), _kk) / MN)
        F = np.exp(2j * np.pi * np.outer(np.arange(N), _kk) / N)
        self.C = np.stack([((F * hh) @ E.T).reshape(-1) for hh in h]).astype(np.complex64)
        self.l = _ll[self.l]
    def fwd(self, s): return sum(c * np.roll(s, l) for c, l in zip(self.C, self.l))
    def adj(self, r): return sum(np.roll(c.conj() * r, -l) for c, l in zip(self.C, self.l))

def tx(d):
    x = np.zeros((M, N), complex); x[DATA_ROWS] = d; return modulate(x)

def detect(H, r, n0, its=25):
    xp = np.zeros((M, N), complex); xp[LP, KP] = np.sqrt(EP)
    r = r - H.fwd(modulate(xp)); A = lambda d: demodulate(H.adj(H.fwd(tx(d))))[DATA_ROWS] + n0 * d
    b = demodulate(H.adj(r))[DATA_ROWS]; x = np.zeros_like(b); q = b.copy(); p = q.copy(); g = np.vdot(q, q).real; g0 = g
    for _ in range(its):
        Ap = A(p); a = g / np.vdot(p, Ap).real; x += a * p; q -= a * Ap; gn = np.vdot(q, q).real
        if gn < 1e-6 * g0: break
        p = q + gn / g * p; g = gn
    return x

METH = ["Threshold", "LMMSE", "NOMP", "ResCNN", "LeakUnroll-S", "LeakUnroll", "LeakUnroll-P"]
def job(a):
    import estim as E
    sc, snr, i = a; rng = np.random.default_rng([2027, i, ["EPA", "EVA", "ETU", "EVA-S"].index(sc)])
    ch = draw_3gpp(rng, sc); y, yp, x, r, (ba, bb) = make_frame(rng, ch)
    n0 = 10 ** (-snr / 10); w = np.sqrt(n0 / 2) * (rng.normal(size=MN) + 1j * rng.normal(size=MN)); r = r + w
    yw = demodulate(r)[ROWS] / np.sqrt(EP); ys = to_slow(yw); out = {}
    for m in ["Perfect"] + METH:
        W = yp if m == "Perfect" else from_slow(E.EST[m](ys))
        d = detect(LTV(W), r, n0); out[m] = int(np.sum((d.real > 0) != (ba > 0)) + np.sum((d.imag > 0) != (bb > 0)))
    return sc, snr, out, 2 * ba.size

if __name__ == "__main__":
    J = [(s, x, i) for s in ("EVA", "ETU") for x in (0, 4, 8, 12, 16, 20) for i in range(24)]; R = {}; t = time.time()
    with Pool(2) as p:
        for s, x, o, nb in p.imap_unordered(job, J):
            q = R.setdefault(f"{s}|{x}", {"bits": 0, "per": []}); q["bits"] += nb; q["per"].append(o)
    json.dump(R, open("results/ber.json", "w")); print("ber", time.time() - t)
    for k, v in sorted(R.items()): print(k, {m: sum(o[m] for o in v["per"]) / v["bits"] for m in ["Perfect"] + METH})
