"""FISTA weight selected on the validation set (never on test data)."""
import numpy as np; from data import load; from leakage import to_slow; from otfs import add_noise; import estim as E
Y, C, _ = load("val"); best = None
for c in (1., 1.5, 2., 2.5, 3., 4.):
    v = [10 * np.log10(E.nmse(E.fista(to_slow(add_noise(np.random.default_rng(i), Y[i].astype(complex), s)), c), to_slow(C[i]))) for s in (0, 10, 20) for i in range(20)]
    print(c, np.mean(v)); best = min(best or (9, 0), (np.mean(v), c))
open("results/fista_c.txt", "w").write(str(best[1]))
