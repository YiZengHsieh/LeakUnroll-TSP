"""Generate and cache frames with the exact chain. usage: python data.py"""
import numpy as np, sys, os
from multiprocessing import Pool
from otfs import *
from leakage import to_slow

def _gen(a):
    kind, n, seed, kw = a
    rng = np.random.default_rng(seed); Y = []; C = []; chs = []
    for _ in range(n):
        ch = draw_generic(rng, **kw) if kind == "generic" else draw_3gpp(rng, kind)
        y, yp, *_ = make_frame(rng, ch)
        Y.append(y.astype(np.complex64)); C.append(yp.astype(np.complex64)); chs.append(ch)
    return np.stack(Y), np.stack(C), chs

def generate(kind, n, seed, procs=2, **kw):
    k = max(n // 50, 1); ss = np.random.SeedSequence(seed).spawn(k)
    sizes = [n // k + (i < n % k) for i in range(k)]
    with Pool(procs) as p:
        o = p.map(_gen, [(kind, m, s, kw) for m, s in zip(sizes, ss)], chunksize=1)
    return np.concatenate([a[0] for a in o]), np.concatenate([a[1] for a in o]), sum([a[2] for a in o], [])

def save(name, *a, **kw):
    Y, C, ch = generate(*a, **kw)
    np.savez(f"cache/{name}.npz", Y=Y, C=C, ch=np.array([tuple(c) for c in ch] + [None], dtype=object)[:-1])
    print(name, Y.shape, flush=True)

def load(name):
    """test_* names give the final draws; prefix dev_ gives the development draws."""
    name = name[4:] if name.startswith("dev_") else ("final_" + name if name.startswith("test_") else name)
    d = np.load(f"cache/{name}.npz", allow_pickle=True); return d["Y"], d["C"], list(d["ch"])

FINAL = 70000

def test_sets(o0):
    tag = "" if o0 == 0 else "final_"
    for i, s in enumerate(["EPA", "EVA", "ETU", "EPA-S", "EVA-S", "ETU-S"]):
        save(tag + "test_" + s, s, 200, 100 + i + o0)
    save(tag + "test_generic", "generic", 200, 110 + o0)
    for P in (2, 4, 8, 12, 16, 20):
        save(tag + f"test_P{P}", "generic", 100, 200 + P + o0, P=P)
    for i, o in enumerate((0.0, .1, .2, .3, .4, .5)):
        save(tag + f"test_off{i}", "generic", 100, 300 + i + o0, P=6, off=o)

if __name__ == "__main__":
    os.makedirs("cache", exist_ok=True)
    if sys.argv[1:] == ["final"]:
        test_sets(FINAL); raise SystemExit
    save("train", "generic", 8000, 42, diffuse=True)
    save("val", "generic", 300, 43, diffuse=True)
    test_sets(0)                    # development draws
    test_sets(FINAL)                # final test draws, generated after the design was frozen
