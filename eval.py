"""All estimation experiments. python eval.py -> results/eval.json (raw per-channel NMSE)."""
import numpy as np, json, time, sys
from multiprocessing import Pool
from data import load; from otfs import *; from leakage import to_slow
SC = ["EPA-S", "EVA-S", "ETU-S", "EPA", "EVA", "ETU"]
VAR = ["nocorr", "nodk", "plain", "noaware", "nods", "narrow", "gmap", "rank3", "rank9", "full_s43", "full_s44"]

def job(a):
    import estim as E, torch
    kind, name, snr, idx, seed = a
    Y, C, ch = load(name); out = []
    for i in idx:
        sn = 15. if kind == "hw" else snr; s2 = 10 ** (-sn / 10) / EP
        rng = np.random.default_rng([seed, i, int(sn * 10) + 500])
        Y0, C0 = Y[i].astype(complex), C[i].astype(complex)
        y = to_slow(add_noise(rng, Y0, sn)); c = to_slow(C0); r = {}; t = {}
        if kind == "main":
            for k, f in E.EST.items():
                if k == "OG-SBL" and snr not in (0, 10, 20): continue
                t0 = time.perf_counter(); e = f(y); t[k] = time.perf_counter() - t0; r[k] = E.nmse(e, c)
            r["sel"] = E.leakunroll_p(y, True)[1]
            b = name.replace("test_", "")
            if b.endswith("-S"): r["CRB"] = 2 * len(ch[i][0]) * s2 / np.sum(np.abs(c) ** 2)
            else: r["Genie"] = E.nmse(E.genie_lmmse(y, b, s2), c)
        elif kind == "abl":
            r["full"] = E.nmse(E.run_net("full", y)[0], c)
            for v in VAR + ["lista"]: r[v] = E.nmse(E.run_net(v, y)[0], c)
            m = E.net("full")
            with torch.no_grad(): r["layers"] = [E.nmse(m.op.fwd(o)[0].numpy(), c) for o in m(E.tt(y), every=True)]
            m = E.net("nods")
            with torch.no_grad(): r["layers_nods"] = [E.nmse(m.op.fwd(o)[0].numpy(), c) for o in m(E.tt(y), every=True)]
        elif kind == "sweep":
            for k in ("LMMSE", "OMP", "NOMP", "ConvLISTA", "ResCNN", "LeakUnroll-S", "LeakUnroll", "LeakUnroll-P"): r[k] = E.nmse(E.EST[k](y), c)
            r["CRB"] = 2 * len(ch[i][0]) * s2 / np.sum(np.abs(c) ** 2)
        elif kind == "param":
            g, l, k0 = ch[i]; g = np.asarray(g, complex); l = np.asarray(l, float); k0 = np.asarray(k0, float)
            vl, vk = E.crb(g, l, k0, s2)
            P = {"NOMP": E.nomp(y), "OG-SBL": E.ogsbl(y), "OMP": E.omp(y), "LeakUnroll-P": E.leakunroll_p(y, True)[2]}
            r = {"crb_l": vl.tolist(), "crb_k": vk.tolist(), "g": np.abs(g).tolist()}
            from scipy.optimize import linear_sum_assignment as lsa
            for k, (_, lh, kh) in P.items():
                D = np.hypot(np.subtract.outer(l, lh), np.subtract.outer(k0, kh)) if len(lh) else np.zeros((len(l), 0))
                a1, b1 = lsa(np.minimum(D, 1)); ok = D[a1, b1] < .5
                el = [None] * len(l); ek = [None] * len(l)
                for p, q in zip(a1[ok], b1[ok]): el[p] = float(lh[q] - l[p]); ek[p] = float(kh[q] - k0[p])
                r[k] = dict(el=el, ek=ek, nhat=len(lh))
        elif kind == "hw":
            # receiver ripple (+-8 % smooth over frequency) and Wiener phase noise, both unknown
            lev = snr; x = np.zeros((M, N), complex); x[LP, KP] = np.sqrt(EP)
            d, *_ = qam(rng, (len(DATA_ROWS), N)); xd = x.copy(); xd[DATA_ROWS] = d
            f = np.fft.fftfreq(MN); G = 1 + sum(lev[0] / 3 * np.cos(2 * np.pi * (q * f + rng.random())) for q in rng.uniform(1, 6, 3))
            pn = np.exp(1j * np.cumsum(rng.normal(size=MN) * np.sqrt(2 * np.pi * lev[1] * TS)))
            hw = lambda s: np.fft.ifft(np.fft.fft(channel(s, *ch[i]) * pn) * G)
            c = to_slow(demodulate(hw(modulate(x)))[ROWS] / np.sqrt(EP))
            y = to_slow(add_noise(rng, demodulate(hw(modulate(xd)))[ROWS] / np.sqrt(EP), 15.))
            for k in ("LMMSE", "OG-SBL", "NOMP", "ConvLISTA", "ResCNN", "LeakUnroll-S", "LeakUnroll", "LeakUnroll-P"): r[k] = E.nmse(E.EST[k](y), c)
        r["_t"] = t; out.append(r)
    return (kind, name, snr, out)

def go(jobs, n, tag, seed=2027):
    J = [(k, nme, s, list(range(b, min(b + 20, n))), seed) for k, nme, s in jobs for b in range(0, n, 20)]
    R = {}
    with Pool(2) as p:
        for k, nme, s, o in p.imap_unordered(job, J): R.setdefault(f"{nme}|{s}", []).extend(o)
    json.dump(R, open(f"results/{tag}.json", "w")); print(tag, "done", flush=True)

if __name__ == "__main__":
    w = sys.argv[1:] or ["main", "abl", "sweepP", "sweepO", "param", "hw"]; t0 = time.time()
    if "abl" in w: go([("abl", "test_" + s, x) for s in SC for x in (0, 10, 20)], 100, "abl")
    if "main" in w: go([("main", "test_" + s, x) for s in SC for x in (-5, 0, 5, 10, 15, 20, 25)], 100, "main")
    if "sweepP" in w: go([("sweep", f"test_P{P}", 15) for P in (2, 4, 8, 12, 16, 20)], 100, "sweepP")
    if "sweepO" in w: go([("sweep", f"test_off{i}", 15) for i in range(6)], 100, "sweepO")
    if "param" in w: go([("param", "test_P4", x) for x in (-5, 0, 5, 10, 15, 20, 25)], 100, "param")
    if "hw" in w: go([("hw", "test_" + s, (a, b)) for s in ("EVA-S", "EVA") for a, b in ((0., 0.), (.08, 0.), (.08, 5.), (.08, 20.))], 100, "hw")
    print("time", time.time() - t0)
