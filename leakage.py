"""Per-path leakage atoms and their prolate (Slepian) basis."""
import numpy as np
from otfs import N, MW, R0, LMAX, KP

LD = LMAX + 1                   # delay cells 0..LMAX
_n = np.arange(N) - (N - 1) / 2


def delay_atom(ell, d=0):       # (P,) -> (MW,P): sinc(l-ell) or derivative wrt ell
    x = (np.arange(MW) - R0)[:, None] - np.atleast_1d(ell)[None]
    if d == 0:
        return np.sinc(x)
    with np.errstate(all="ignore"):
        dx = np.where(np.abs(x) < 1e-7, 0.0, (np.cos(np.pi * x) - np.sinc(x)) / np.where(x == 0, 1, x))
    return -dx


def doppler_atom_t(kap, d=0):   # (P,) -> (N,P), slow-time domain, centred phase, unit norm
    a = np.exp(2j * np.pi * np.outer(_n, np.atleast_1d(kap)) / N) / np.sqrt(N)
    return a * (2j * np.pi * _n[:, None] / N) if d else a


_C = np.exp(2j * np.pi * np.outer(np.arange(N), KP - (np.arange(N))) / N)  # helper


def to_slow(Y):                 # DD window (..,MW,N) -> slow time, pilot Doppler removed, centred
    # Y[l,k] = N^-1/2 sum_n y_n e^{-j2pi n k/N};  y_n ~ e^{j2pi n (KP+kap)/N}
    y = np.fft.ifft(Y, axis=-1) * np.sqrt(N)
    return y * np.exp(-2j * np.pi * np.arange(N) * KP / N)


def from_slow(y):
    return np.fft.fft(y * np.exp(2j * np.pi * np.arange(N) * KP / N), axis=-1) / np.sqrt(N)


def basis(R=3, nd=2001):
    """Return A (R,MW,LD): delay basis; U (R,N): Doppler basis (slow-time, real orthonormal);
    eigenvalue energies (delay, doppler), coefficient maps cd(delta), ck(delta)."""
    dl = np.linspace(-.5, .5, nd)
    # Doppler: discrete prolate sequences = eigenvectors of int e_delta e_delta^H d delta
    T = np.sinc((_n[:, None] - _n[None]) / N) / N
    w, V = np.linalg.eigh(T); w, V = w[::-1], V[:, ::-1]
    U = V[:, :R].T
    U = U * np.sign(U.sum(1) + 1e-3 * (U * _n).sum(1))[:, None]
    # Delay: continuous prolate functions of f in [-1/2,1/2] (fine quadrature grid)
    nf = 512; f = (np.arange(nf) + .5) / nf - .5
    Tf = np.sinc(f[:, None] - f[None]) / nf
    wf, Vf = np.linalg.eigh(Tf); wf, Vf = wf[::-1], Vf[:, ::-1]
    u = Vf[:, :R].T * np.sqrt(nf)               # unit-norm functions of f
    u = u * np.sign(u.sum(1) + 1e-3 * (u * f).sum(1))[:, None]
    off = (np.arange(MW) - R0)[:, None] - np.arange(LD)[None]     # l - m
    E = np.exp(2j * np.pi * off[..., None] * f)
    A = np.einsum("lmf,rf->rlm", E, u) / nf
    # even orders are real, odd orders purely imaginary: rotate to real kernels
    ph = np.array([1 if r % 2 == 0 else -1j for r in range(R)])
    A = np.real(A * ph[:, None, None])

    def cd(d):   # coefficients so that delay_atom(m+d) ~ sum_r cd_r A[r][:,m]
        c = np.einsum("rf,df->dr", u, np.exp(-2j * np.pi * np.outer(np.atleast_1d(d), f))) / nf
        return np.real(c * np.conj(ph))

    def ck(d):   # doppler_atom_t(k+d) ~ sum_r ck_r U_r e^{j2pi n k/N}
        return np.exp(2j * np.pi * np.outer(np.atleast_1d(d), _n) / N) @ U.T / np.sqrt(N)
    return A, U, wf, w, cd, ck


PAIRS = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]
