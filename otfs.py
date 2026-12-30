"""Exact discrete OTFS link: ISFFT/Heisenberg -> doubly fractional LTV channel -> Wigner/SFFT.

Frame: M delay bins x N Doppler bins, rectangular pulses, one cyclic prefix per frame.
Every path has its own delay tau_p and Doppler nu_p; nothing is averaged and no leakage
kernel is assumed here. Delays are applied with band-limited (sinc) interpolation over the
whole frame, Doppler sample by sample in time.
"""
import numpy as np

M, N = 512, 64                  # delay / Doppler bins
DF, FC = 15e3, 5.9e9            # subcarrier spacing, carrier (Hz)
MN = M * N
TS = 1.0 / (M * DF)             # delay resolution (s)
DNU = DF / N                    # Doppler resolution (Hz)
LP, KP = 256, 32                # pilot position
LMAX = 40                       # largest supported delay (bins)
R0, MW = 12, 64                 # observation window: rows LP-R0 ... LP-R0+MW-1
ROWS = np.arange(LP - R0, LP - R0 + MW)
GM = 8                          # extra guard rows on either side of the window
G_LO, G_HI = LP - R0 - LMAX - GM, LP - R0 + MW + GM   # guard rows [G_LO, G_HI)
DATA_ROWS = np.r_[0:G_LO, G_HI:M]
EP = 10 ** 3.0                  # pilot energy / data-symbol energy (30 dB)
_FREQ = np.fft.fftfreq(MN)
_T = np.arange(MN)


def modulate(x):                # x (M,N) DD symbols -> s (MN,)
    return (np.fft.ifft(x, axis=1) * np.sqrt(N)).T.reshape(-1)


def demodulate(r):
    return np.fft.fft(r.reshape(N, M).T, axis=1) / np.sqrt(N)


def channel(s, g, ell, kap):
    """r[t] = sum_p g_p exp(j2pi kap_p t/MN) s(t - ell_p), ell/kap in (fractional) bins."""
    S = np.fft.fft(s); g, ell, kap = map(np.asarray, (g, ell, kap))
    r = np.zeros(MN, complex)
    for l in np.unique(ell):                         # rays sharing one delay form one fading tap
        i = np.flatnonzero(ell == l)
        q = _T.reshape(N, M)                         # exp(j2pi k t/MN) = coarse x fine factors
        a = np.exp(2j * np.pi * np.outer(q[:, 0], kap[i]) / MN) * g[i]
        b = np.exp(2j * np.pi * np.outer(np.arange(M), kap[i]) / MN)
        r += (a @ b.T).reshape(-1) * np.fft.ifft(S * np.exp(-2j * np.pi * _FREQ * l))
    return r


def qam(rng, shape, order=4):
    m = int(np.sqrt(order))
    lev = (2 * np.arange(m) - m + 1) / np.sqrt(2 * (order - 1) / 3)
    a = rng.integers(0, m, shape); b = rng.integers(0, m, shape)
    return lev[a] + 1j * lev[b], a, b


# ------------------------------------------------------------------ channel generators
EPA = (np.array([0, 30, 70, 90, 110, 190, 410]) * 1e-9,
       np.array([0, -1, -2, -3, -8, -17.2, -20.8]))
EVA = (np.array([0, 30, 150, 310, 370, 710, 1090, 1730, 2510]) * 1e-9,
       np.array([0, -1.5, -1.4, -3.6, -.6, -9.1, -7, -12, -16.9]))
ETU = (np.array([0, 50, 120, 200, 230, 500, 1600, 2300, 5000]) * 1e-9,
       np.array([-1, -1, -1, 0, 0, 0, -3, -5, -7.]))
SCEN = {"EPA": (EPA, 3.0), "EVA": (EVA, 120.0), "ETU": (ETU, 500.0)}   # profile, km/h


def draw_3gpp(rng, name, rays=32):
    """name = EPA/EVA/ETU: classical (Jakes) Doppler spectrum per tap, as the profiles specify,
    realised with `rays` rays per tap; name + "-S": one specular ray per tap (OTFS convention)."""
    if name.endswith("-S"):
        name, rays = name[:-2], 1
    (tau, pdb), v = SCEN[name]; n = len(tau)
    p = 10 ** (pdb / 10); p /= p.sum()
    g = np.sqrt(p / 2 / rays)[:, None] * (rng.normal(size=(n, rays)) + 1j * rng.normal(size=(n, rays)))
    kap = v / 3.6 * FC / 299792458.0 / DNU * np.cos(rng.uniform(-np.pi, np.pi, (n, rays)))
    return g.ravel(), np.repeat(tau / TS, rays), kap.ravel()


def draw_generic(rng, P=None, kmax=12.0, off=None, lmax=LMAX - 0.5, diffuse=False):
    """Training prior, not tied to any 3GPP profile: P~U{1..12} taps, uniform fractional delay,
    max Doppler ~U[0,12] bins, random exponential power slope. diffuse=True: each tap is, with
    probability 1/2, a cluster of 2..20 rays with random mean angle and angular half-width.
    off: force every fractional offset to +-off."""
    P = int(rng.integers(1, 13)) if P is None else P
    ell = rng.uniform(0, lmax, P); km = kmax if off is not None else rng.uniform(0, kmax)
    th = rng.uniform(-np.pi, np.pi, P)
    if off is not None:
        ell = np.clip(np.round(ell), 1, lmax - 1) + off * rng.choice([-1, 1], P)
    slope = rng.uniform(0, 20) / LMAX
    p = 10 ** (-(slope * ell) / 10); p /= p.sum()
    G, E, K = [], [], []
    for i in range(P):
        R = int(rng.integers(2, 21)) if diffuse and rng.random() < .5 else 1
        w = rng.uniform(0, np.pi) if R > 1 else 0.0
        k = km * np.cos(th[i] + rng.uniform(-w, w, R))
        if off is not None:
            k = np.round(k) + off * rng.choice([-1, 1], R)
        G.append(np.sqrt(p[i] / 2 / R) * (rng.normal(size=R) + 1j * rng.normal(size=R)))
        E.append(np.full(R, ell[i])); K.append(k)
    return np.concatenate(G), np.concatenate(E), np.concatenate(K)


def make_frame(rng, ch, data=True, order=4):
    """Return (window without thermal noise, noise-free pilot response, x, r), all / sqrt(EP)."""
    x = np.zeros((M, N), complex); x[LP, KP] = np.sqrt(EP)
    a = b = None
    yp = demodulate(channel(modulate(x), *ch))[ROWS] / np.sqrt(EP)
    if not data:
        return yp, yp, x, None, None
    d, a, b = qam(rng, (len(DATA_ROWS), N), order)
    x[DATA_ROWS] = d
    r = channel(modulate(x), *ch)
    y = demodulate(r)[ROWS] / np.sqrt(EP)
    return y, yp, x, r, (a, b)


def add_noise(rng, y, snr_db):
    """snr_db: data-symbol SNR Es/N0; pilot-to-noise ratio is snr_db+30 dB."""
    s2 = 10 ** (-snr_db / 10) / EP
    return y + np.sqrt(s2 / 2) * (rng.normal(size=y.shape) + 1j * rng.normal(size=y.shape))
