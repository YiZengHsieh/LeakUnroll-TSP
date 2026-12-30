"""Stand-alone numerical checks of Propositions 1-4 (about 1 min). python3 check_props.py
Needs results/full.pt only. Each line prints what the paper states and what is measured."""
import numpy as np, torch
import leakage as L; from leakage import *; from otfs import *; from model import build
rng = np.random.default_rng(0); torch.manual_seed(0); torch.set_default_dtype(torch.float32)

print("== Proposition 1: optimal leakage basis")
n = np.arange(N); f = (np.arange(400) + .5) / 400 - .5
lam = np.sort(np.linalg.eigvalsh(np.sinc(f[:, None] - f) / 400))[::-1]
mu = np.sort(np.linalg.eigvalsh(np.sinc((n[:, None] - n) / N) / N))[::-1]
pr = np.sort(np.outer(lam[:8], mu[:8]).ravel())[::-1]
print("lambda (0.783 0.205 0.0114 2.2e-4):", lam[:4]); print("max|lambda-mu| (<1e-4):", np.abs(lam[:6] - mu[:6]).max())
print("Q=1 (61.4%%): %.2f%%   Q=6 (99.5%%): %.2f%%" % (100 * pr[0], 100 * pr[:6].sum()))
# direct test in a finite space: any other subspace captures less energy than the bound
T1 = np.sinc(f[::8, None] - f[::8]) / 50; T2 = np.sinc((n[:, None] - n) / N) / N
Tk = np.kron(T1, T2); ev = np.sort(np.linalg.eigvalsh(Tk))[::-1]; best = 0
for _ in range(50):
    V = np.linalg.qr(rng.normal(size=(len(Tk), 6)))[0]; best = max(best, np.trace(V.T @ Tk @ V))
w, V = np.linalg.eigh(Tk); V = V[:, -6:] + 1e-3 * rng.normal(size=(len(Tk), 6)); V = np.linalg.qr(V)[0]
print("Ky Fan bound %.5f; perturbed optimum %.5f; best of 50 random subspaces %.5f" % (ev[:6].sum(), np.trace(V.T @ Tk @ V), best))

print("== Proposition 2: classical setting equals FISTA, objective bound")
m = build("full"); op = m.op; inv = lambda y: float(np.log(np.expm1(y)))
g, l, k = draw_generic(rng, P=5); y = to_slow(add_noise(rng, make_frame(rng, (g, l, k))[1], 10))
Y = torch.tensor(y.astype(np.complex64))[None]
from model import noise_level
s = float(noise_level(Y)); lm = 2 * s; lip = op.lip; Ls = 10
t = [1., 1.]
while len(t) < Ls + 1: t.append((1 + np.sqrt(1 + 4 * t[-1] ** 2)) / 2)
with torch.no_grad():
    m.k.zero_(); m.c.zero_(); m.alpha.fill_(1.); m.tb.fill_(-60.); m.rho.fill_(-60.); m.ta.fill_(inv(lm / lip / s))
    for i in range(1, Ls): m.beta[i] = (t[i] - 1) / t[i + 1]
    def F_(X): return float(.5 * ((Y - op.fwd(X)).abs() ** 2).sum() + lm * torch.sqrt((X.abs() ** 2).sum(1)).sum())
    def fista(it):
        x = v = torch.zeros(1, 6, LD, N, dtype=torch.cfloat); q = 1.
        for _ in range(it):
            z = v + op.adj(Y - op.fwd(v)) / lip; a = torch.sqrt((z.abs() ** 2).sum(1, keepdim=True)); xn = z * torch.clamp(1 - lm / lip / a, min=0)
            r = (1 + np.sqrt(1 + 4 * q * q)) / 2; v = xn + (q - 1) / r * (xn - x); x, q = xn, r
        return x
    a, b = m(Y), fista(Ls); star = fista(3000)
    print("relative difference network vs FISTA (~1e-6): %.1e" % float((a - b).norm() / b.norm()))
    print("F(X^L)-F* = %.3e <= bound %.3e" % (F_(a) - F_(star), 2 * lip * float(star.norm()) ** 2 / (Ls + 1) ** 2))

print("== Proposition 3: equivariance of the trained network")
m = build("full"); m.load_state_dict(torch.load("results/full.pt"))
with torch.no_grad():
    h = lambda z: op.fwd(m(z)); c = 2.3 * np.exp(1j * .7); sh = torch.exp(2j * np.pi * torch.arange(N) * 5 / N).to(torch.cfloat)
    print("scaling error (~1e-6): %.1e" % float((h(c * Y) - c * h(Y)).norm() / (abs(c) * h(Y).norm())))
    print("Doppler-shift error (~1e-6): %.1e" % float((h(Y * sh) - h(Y) * sh).norm() / h(Y).norm()))

print("== Proposition 4: CRB trace 2*P*sigma^2, Jacobian by finite differences")
def resp_(th):
    P = len(th) // 4; g = th[:P] + 1j * th[P:2 * P]; h = (delay_atom(th[2 * P:3 * P]) * g) @ doppler_atom_t(th[3 * P:]).T
    return np.r_[h.real.ravel(), h.imag.ravel()]
for P, sep in ((1, 0), (2, 1.), (2, .2), (6, 5.)):
    th = np.r_[rng.normal(size=2 * P), 5.3 + sep * np.arange(P), 1.2 + .1 * np.arange(P)]; e = 1e-5
    J = np.stack([(resp_(th + e * u) - resp_(th - e * u)) / (2 * e) for u in np.eye(4 * P)], 1); s2 = 1e-3
    print("P=%d sep=%.1f: trace/(2 P sigma^2) = %.6f" % (P, sep, np.trace(J @ np.linalg.solve(2 / s2 * J.T @ J, J.T)) / (2 * P * s2)))
