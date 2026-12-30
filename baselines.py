"""Classical estimators and the shared Gauss-Newton path refinement (numpy, one window each).
All act on the slow-time window y (MW,N) = D diag(g) B^T + noise and return paths or a response."""
import numpy as np
from scipy.linalg import solve, cho_factor, cho_solve
from leakage import delay_atom as da, doppler_atom_t as db, LD
import leakage as L
from otfs import MW, N, LP, MN

NCELL = LD * N

def noise_var(y):
    return np.median(np.abs(np.fft.fft(y, axis=-1)) ** 2 / N) / np.log(2)

def resp(g, l, k): return (da(l) * g) @ db(k).T

def ls_gain(y, l, k, ridge=1e-6):
    D, B = da(l), db(k)
    G = (D.T @ D) * (B.conj().T @ B)
    b = np.einsum("lp,ln,np->p", D, y, B.conj(), optimize=True)
    return np.linalg.solve(G + ridge * np.eye(len(l)), b)

def _normal(y, g, l, k):
    D, D1, B, B1 = da(l), da(l, 1), db(k), db(k, 1)
    r = y - (D * g) @ B.T
    typ = [(D, B, np.ones_like(g)), (D, B, 1j * np.ones_like(g)), (D1, B, g), (D, B1, g)]
    P = len(l); H = np.zeros((4 * P, 4 * P)); b = np.zeros(4 * P)
    for a, (Da, Ba, ga) in enumerate(typ):
        b[a * P:(a + 1) * P] = np.real(np.conj(ga) * np.einsum("lp,lp->p", Da, r @ Ba.conj()))
        for c, (Dc, Bc, gc) in enumerate(typ):
            if c >= a:
                H[a * P:(a + 1) * P, c * P:(c + 1) * P] = np.real(np.outer(np.conj(ga), gc) * (Da.T @ Dc) * (Ba.conj().T @ Bc))
                H[c * P:(c + 1) * P, a * P:(a + 1) * P] = H[a * P:(a + 1) * P, c * P:(c + 1) * P].T
    return H, b, r

def refine(y, g, l, k, its=3, lam=1e-2):
    """Damped joint Gauss-Newton on (g, ell, kappa) of all paths."""
    c0 = None
    for _ in range(its):
        P = len(l); H, b, r = _normal(y, g, l, k); c0 = np.sum(np.abs(r) ** 2)
        for _ in range(4):
            d = np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-12 * np.eye(4 * P), b)
            l2 = np.clip(l + np.clip(d[2 * P:3 * P], -.3, .3), -.5, LD - .5); k2 = k + np.clip(d[3 * P:], -.3, .3)
            g2 = ls_gain(y, l2, k2)
            if np.sum(np.abs(y - resp(g2, l2, k2)) ** 2) <= c0:
                g, l, k = g2, l2, k2; lam = max(lam / 5, 1e-6); break
            lam *= 8
    return g, l, k

def crb(g, l, k, s2):
    """CRB variances of (ell, kappa) per path; response bound is 2*P*s2 (Prop. 3)."""
    H, _, _ = _normal(np.zeros((MW, N), complex), g, l, k)
    C = np.linalg.pinv(H * 2 / s2, hermitian=True); P = len(l); v = np.diag(C)
    return v[2 * P:3 * P], v[3 * P:]

OS = 2
_lg = np.arange(0, LD - 1 + 1e-9, 1 / OS); _kg = np.arange(-N // 2, N // 2, 1 / OS)
_Dg = da(_lg); _Bg = db(_kg).conj(); _nl = np.sum(_Dg ** 2, 0)

def nomp(y, pmax=150, pfa=1e-2, joint=1, og=True, init=None):
    s2 = noise_var(y); thr = s2 * (np.log(NCELL) - np.log(-np.log(1 - pfa)))
    g = np.zeros(0, complex); l = np.zeros(0); k = np.zeros(0); r = y
    if init is not None and len(init[0]):
        g, l, k = init; r = y - resp(g, l, k)
    while len(l) < pmax:
        if og:
            Z = np.abs(_Dg.T @ r @ _Bg) ** 2 / _nl[:, None]; i, j = np.unravel_index(Z.argmax(), Z.shape)
        else:
            Z = np.abs(_Dg[:, ::OS].T @ r @ _Bg[:, ::OS]) ** 2; i, j = np.unravel_index(Z.argmax(), Z.shape); i *= OS; j *= OS
        if (Z.max() < thr): break
        l1, k1 = np.array([_lg[i]]), np.array([_kg[j]])
        if og:
            g1, l1, k1 = refine(r, ls_gain(r, l1, k1), l1, k1, 2)
        l = np.r_[l, l1]; k = np.r_[k, k1]; g = ls_gain(y, l, k)
        if og and joint: g, l, k = refine(y, g, l, k, joint)
        r = y - resp(g, l, k)
    if og and len(l): g, l, k = refine(y, g, l, k, 3)
    return g, l, k

def omp(y): return nomp(y, pmax=150, og=False)

def ogsbl(y, its=60, kmax=220):
    """Off-grid SBL: EM on a virtual grid of cells, first-order offset update, grid evolution."""
    s2 = noise_var(y); l0, k0 = np.arange(LD) * 1.0, np.arange(-N // 2, N // 2) * 1.0
    Z = np.abs(da(l0).T @ y @ db(k0).conj()) ** 2
    o = np.argsort(Z.ravel())[::-1][:kmax]; o = o[Z.ravel()[o] > 2 * s2]
    if len(o) == 0: return np.zeros(0, complex), np.zeros(0), np.zeros(0)
    i, j = np.unravel_index(o, Z.shape); l, k = l0[i].copy(), k0[j].copy(); cl, ck = l.copy(), k.copy()
    gam = Z.ravel()[o].copy()
    for it in range(its):
        D, B = da(l), db(k); G = (D.T @ D) * (B.conj().T @ B); b = np.einsum("lp,lp->p", D, y @ B.conj())
        q = np.sqrt(gam); S = np.linalg.inv(np.eye(len(l)) + (q[:, None] * G * q) / s2) * q[:, None] * q
        mu = S @ b / s2; gam = np.abs(mu) ** 2 / np.clip(1 - np.real(np.diag(S)) / gam, 1e-6, 1)
        r = y - (D * mu) @ B.T
        s2 = (np.sum(np.abs(r) ** 2) + s2 * np.sum(1 - np.real(np.diag(S)) / np.maximum(q ** 2, 1e-30))) / y.size
        W = np.outer(mu.conj(), mu) + S.conj()
        for which in (0, 1):
            D1, B1 = (da(l, 1), B) if which == 0 else (D, db(k, 1))
            Pm = np.real((D1.T @ D1) * (B1.conj().T @ B1) * W)
            v = np.real(mu.conj() * np.einsum("lp,lp->p", D1, r @ B1.conj())) - np.real(np.sum(((D1.T @ D) * (B1.conj().T @ B)) * S.T, 1))
            d = v / np.maximum(np.diag(Pm), 1e-30)
            if which == 0: l = np.clip(np.clip(l + .5 * np.clip(d, -.2, .2), cl - .5, cl + .5), -.5, LD - .5)
            else: k = np.clip(k + .5 * np.clip(d, -.2, .2), ck - .5, ck + .5)
        thr = s2 * (np.log(NCELL) - np.log(-np.log(.99))) if it >= 8 else s2   # CFAR pruning
        keep = gam > thr
        if not keep.any(): return np.zeros(0, complex), np.zeros(0), np.zeros(0)
        l, k, gam, cl, ck, mu = l[keep], k[keep], gam[keep], cl[keep], ck[keep], mu[keep]
    D, B = da(l), db(k); G = (D.T @ D) * (B.conj().T @ B); b = np.einsum("lp,lp->p", D, y @ B.conj())
    mu = np.linalg.solve(G / s2 + np.diag(1 / gam), b / s2)
    return mu, l, k

class Wiener:
    """LMMSE window smoother with separable delay/Doppler covariances learned from training data."""
    def __init__(self, C):       # C: noise-free training responses (n,MW,N), slow time
        self.Rd = np.einsum("bln,bmn->lm", C, C.conj()) / len(C)
        self.Rk = np.einsum("bln,blm->nm", C, C.conj()) / len(C)
        self.Rk = self.Rk / np.real(np.trace(self.Rk))
        self.wd, self.Vd = np.linalg.eigh(self.Rd); self.wk, self.Vk = np.linalg.eigh(self.Rk)
    def __call__(self, y):
        s2 = noise_var(y); W = np.outer(self.wd.clip(0), self.wk.clip(0)); W = W / (W + s2)
        T = self.Vd.conj().T @ y @ self.Vk.conj()
        return self.Vd @ (W * T) @ self.Vk.T

def threshold(y, c=3.0):
    Y = np.fft.fft(y, axis=-1); s = np.sqrt(noise_var(y) * N)
    return np.fft.ifft(np.where(np.abs(Y) > c * s, Y, 0), axis=-1)

# ---- coefficients -> paths ------------------------------------------------------------------
_A, _U, _, _, _cd, _ck = L.basis(4)
_dg = np.linspace(-.5, .5, 21)

def coeffs_to_paths(y, X, pairs, c=2.0, pmax=30, its=3, merge=.35, nms=True):
    """Closed-form read-out of (ell,kappa) from the basis coefficients, then joint refinement."""
    s2 = noise_var(y); Cd, Ck = _cd(_dg), _ck(_dg)
    T = np.stack([np.einsum("a,b->ab", Cd[:, i], Ck[:, j]) for i, j in pairs], -1)    # (21,21,Q)
    m = np.sum(np.abs(X) ** 2, 0)
    if nms:                                  # keep local maxima over 3x3 cells (circular in Doppler)
        pad = np.pad(np.pad(m, ((1, 1), (0, 0))), ((0, 0), (1, 1)), mode="wrap")
        nb = np.max([pad[1 + a:1 + a + m.shape[0], 1 + b:1 + b + m.shape[1]] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
        m = np.where(m >= nb, m, 0)
    o = np.argsort(m.ravel())[::-1][:pmax]
    o = o[m.ravel()[o] > c * s2]
    if len(o) == 0: return np.zeros(0, complex), np.zeros(0), np.zeros(0)
    a, b = np.unravel_index(o, m.shape); x = X[:, a, b].T                              # (P,Q)
    # undo per-cell phase convention: basis atoms use n=0..N-1, path atoms the centred index
    S = np.abs(np.einsum("pq,uvq->puv", x, T.conj())) ** 2 / np.sum(np.abs(T) ** 2, -1)
    q = S.reshape(len(o), -1).argmax(1); u, v = np.unravel_index(q, S.shape[1:])
    l = a + _dg[u]; k = (b + N // 2) % N - N // 2 + _dg[v]
    keep = []
    for p in range(len(l)):
        if all(np.hypot(l[p] - l[r], k[p] - k[r]) > merge for r in keep): keep.append(p)
    l, k = l[keep] * 1.0, k[keep] * 1.0
    g = ls_gain(y, l, k); g, l, k = refine(y, g, l, k, its)
    for _ in range(4):                                                                 # model order
        if len(l) == 0: break
        D, B = da(l), db(k); G = (D.T @ D) * (B.conj().T @ B)
        v = np.real(np.diag(np.linalg.inv(G + 1e-9 * np.eye(len(l)))))
        thr = s2 * (np.log(NCELL) - np.log(-np.log(1 - 1e-2)))
        ok = np.abs(g) ** 2 / v > thr
        if ok.all(): break
        w = np.argsort(np.abs(g) ** 2 / v)[:max(1, (~ok).sum() // 2)]
        l, k = np.delete(l, w), np.delete(k, w)
        if len(l): g = ls_gain(y, l, k); g, l, k = refine(y, g, l, k, 1)
        else: g = np.zeros(0, complex)
    return g, l, k


def path_branch(y, X, pairs, pmax=30, nms=True):
    """Paths initialised from the network coefficients, completed by at most a few Newton-OMP steps."""
    return nomp(y, pmax=pmax, init=coeffs_to_paths(y, X, pairs, pmax=pmax, its=2, nms=nms))

def genie_lmmse(y, name, s2):
    """LMMSE with the true per-tap powers, delays and Jakes spectrum (needs channel statistics)."""
    from otfs import SCEN, TS, FC, DNU
    from scipy.special import j0
    (tau, pdb), v = SCEN[name]; p = 10 ** (pdb / 10); p = p / p.sum()
    nm = v / 3.6 * FC / 299792458.0 / DNU; n = np.arange(N)
    R = j0(2 * np.pi * nm * (n[:, None] - n[None]) / N) / N
    w, V = np.linalg.eigh(R); q = w > 1e-9 * w.max(); w, V = w[q], V[:, q]
    D = da(tau / TS); G = np.kron(D.T @ D, np.eye(len(w))); s = np.sqrt(np.outer(p, w)).ravel()
    b = (D.T @ y @ V.conj()).ravel()
    c = s * np.linalg.solve(np.eye(len(s)) + s[:, None] * G * s / s2, s * b / s2)
    return D @ c.reshape(len(p), -1) @ V.T
