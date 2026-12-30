"""Every figure of the paper from results/*.json. python figures.py OUTDIR"""
import glob as _glob, os, pathlib, sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from otfs import *; import leakage as L; from leakage import *
OUT = sys.argv[1] if len(sys.argv) > 1 else "figs"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "axes.linewidth": .6, "lines.linewidth": 1.1, "lines.markersize": 3.6, "axes.grid": True,
    "grid.color": "#e4e4e4", "grid.linewidth": .5, "axes.axisbelow": True})
ST = {"LS": ("#999999", "x", ":"), "Threshold": ("#8c6d31", "v", ":"), "LMMSE": ("#7f7f7f", "s", "--"), "OMP": ("#17807e", "<", ":"), "FISTA": ("#9467bd", "^", "--"),
      "OG-SBL": ("#e377c2", "D", "--"), "NOMP": ("#1f5fa8", "o", "-"), "ConvLISTA": ("#b5651d", "P", "--"), "ResCNN": ("#2f8f3a", "*", "--"),
      "LeakUnroll": ("#d9480f", "s", "-"), "LeakUnroll-S": ("#e8a33d", ">", "--"), "LeakUnroll-P": ("#7a1f0a", "d", "-"), "CRB": ("k", None, (0, (1, 1))), "Genie": ("k", None, (0, (1, 1))), "Perfect": ("k", None, (0, (1, 1)))}
LAB = {"Genie": "Genie LMMSE", "CRB": "CRB", "Perfect": "Perfect CSI"}
J = lambda n: json.load(open(f"results/{n}.json"))
def db(rs, k): return 10 * np.mean([np.log10(r[k]) for r in rs])
def ln(ax, x, y, k, **kw):
    c, m, s = ST[k]; ax.plot(x, y, color=c, marker=m, ls=s, label=LAB.get(k, k), mfc=c if m != "x" else None, lw=1.6 if k.startswith("Leak") else 1.1, **kw)
def let(ax, s, t="", x=-.02): ax.set_title(f"({s}) {t}", loc="left", x=x)
def save(f, n): f.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight", pad_inches=.02); f.savefig(f"{OUT}/_{n}.png", dpi=130, bbox_inches="tight"); plt.close(f)

def concept():
    f, a = plt.subplots(1, 4, figsize=(7.16, 1.85), gridspec_kw=dict(width_ratios=[.85, 1.15, 1.15, 1.15], wspace=.5))
    x = a[0]; x.add_patch(plt.Rectangle((0, 0), 64, 512, fc="#cfe0f3", ec="none")); x.add_patch(plt.Rectangle((0, G_LO), 64, G_HI - G_LO, fc="white", ec="none"))
    x.add_patch(plt.Rectangle((0, LP - R0), 64, MW, fc="#fbd9c8", ec="#d9480f", lw=.8)); x.plot(KP, LP, "ko", ms=3)
    x.set(xlim=(0, 64), ylim=(512, 0), xlabel="Doppler bin", ylabel="Delay bin", xticks=[0, 32, 64], yticks=[0, 128, 256, 384, 512]); x.grid(False)
    for y, t in ((90, "data"), (430, "data"), (216, "guard"), (292, "window")): x.text(32, y, t, ha="center", va="center", fontsize=7.5)
    let(x, "a", "Frame")
    x = a[1]; l = np.arange(-4, 6)
    for i, (d, c, m) in enumerate(((0, "#999999", "o"), (.25, "#1f5fa8", "s"), (.5, "#d9480f", "^"))):
        x.vlines(l + (i - 1) * .2, 0, np.abs(np.sinc(l - d)), color=c, lw=1.2); x.plot(l + (i - 1) * .2, np.abs(np.sinc(l - d)), m, color=c, ms=3.2, label=rf"$\delta={d}$")
    x.set(xlabel="Bin relative to cell", ylabel="Magnitude", ylim=(0, 1.08)); x.set_xlim(-4.6, 9.5); x.set_xticks([-4, 0, 4]); x.legend(loc="upper right", handletextpad=.1, borderpad=0); let(x, "b", "Leakage pattern")
    x = a[2]; A, *_ = L.basis(4)
    for i, (c, m) in enumerate((("#1f5fa8", "o"), ("#d9480f", "s"), ("#2f8f3a", "^"))): x.plot(l, [A[i][R0 + 20 + q, 20] for q in l], marker=m, color=c, ls="-", label=rf"$\phi_{i}$")
    x.set(xlabel="Bin relative to cell", ylabel="Amplitude", ylim=(-.75, 1.35)); x.legend(ncols=3, loc="upper center", columnspacing=.8, handletextpad=.3); let(x, "c", "Prolate kernels")
    x = a[3]; T = J("theory"); pr = np.sort(np.outer(T["lam_delay"], T["lam_dopp"]).ravel())[::-1]; q = np.arange(1, 10)
    x.plot(q, 10 * np.log10(1 - np.cumsum(pr)[:9]), "-", color="#555555", label="Proposition 1"); n = [1, 3, 6]
    x.plot(n, [T[f"Q={i}"]["num_mean"] for i in n], "s", color="#d9480f", label="numerical"); x.set(xlabel="Number of kernels $Q$", ylabel="Mean residual (dB)", xticks=[1, 3, 6, 9], ylim=(-46, 0)); x.legend(loc="lower left"); let(x, "d", "Representation error")
    save(f, "fig_concept")

def snr():
    R = J("main"); f, a = plt.subplots(2, 3, figsize=(7.16, 4.3), sharex=True, gridspec_kw=dict(hspace=.22, wspace=.2)); S = [-5, 0, 5, 10, 15, 20, 25]
    T = {"EPA": "EPA, 3 km/h", "EVA": "EVA, 120 km/h", "ETU": "ETU, 500 km/h"}
    for i, x in enumerate(a.ravel()):
        s = ["EPA", "EVA", "ETU"][i % 3] + ("-S" if i < 3 else "")
        for k in ("Threshold", "LMMSE", "FISTA", "OG-SBL", "ConvLISTA", "ResCNN", "NOMP", "LeakUnroll", "LeakUnroll-P", "CRB" if i < 3 else "Genie"):
            g = [q for q in S if k in R[f"test_{s}|{q}"][0]]; ln(x, g, [db(R[f"test_{s}|{q}"], k) for q in g], k)
        let(x, "abcdef"[i], ("Specular " if i < 3 else "Diffuse ") + T[s[:3]]); x.set_xticks(S)
        if i > 2: x.set_xlabel("SNR (dB)")
        if i % 3 == 0: x.set_ylabel("NMSE (dB)")
    h, l = a[0, 0].get_legend_handles_labels(); h2, l2 = a[1, 0].get_legend_handles_labels()
    f.legend(h[:-1] + h[-1:], l[:-1] + ["CRB (a)–(c) / genie LMMSE (d)–(f)"], loc="lower center", ncols=5, bbox_to_anchor=(.5, -.075)); save(f, "fig_snr")

def maps():
    import estim as E; from data import load
    f, a = plt.subplots(2, 5, figsize=(7.16, 2.75), gridspec_kw=dict(wspace=.12, hspace=.3))
    for r, (s, i) in enumerate((("EVA-S", 3), ("EVA", 3))):
        Y, C, ch = load("test_" + s); y = to_slow(add_noise(np.random.default_rng(3), Y[i].astype(complex), 10)); c = to_slow(C[i])
        P = [("True response", c), ("Observation", y), ("ConvLISTA", E.EST["ConvLISTA"](y)), ("NOMP", E.EST["NOMP"](y)), ("LeakUnroll", E.EST["LeakUnroll"](y))]
        ref = np.abs(from_slow(c)).max()
        for j, (t, v) in enumerate(P):
            x = a[r, j]; im = x.imshow(20 * np.log10(np.abs(from_slow(v))[8:40, 16:49] / ref + 1e-9), vmin=-40, vmax=0, cmap="magma", aspect="auto", extent=(-16.5, 16.5, 27.5, -4.5)); x.grid(False)
            for sp in x.spines.values(): sp.set_visible(True)
            e = "" if j < 2 else f"\n{10*np.log10(E.nmse(v, c)):.1f} dB".replace("-", "\u2212"); x.set_title((t if r == 0 else "") + e if j > 1 else (t if r == 0 else ""), fontsize=7.5)
            if j: x.set_yticklabels([])
            else: x.set_ylabel(("Specular" if r == 0 else "Diffuse") + "\nDelay bin")
            if r == 0: x.set_xticklabels([])
            else: x.set_xlabel("Doppler bin")
    cb = f.colorbar(im, ax=a, fraction=.018, pad=.012, ticks=[-40, -20, 0]); cb.set_label("Magnitude (dB)"); save(f, "fig_maps")

def layers():
    R = J("abl"); f, a = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True, gridspec_kw=dict(wspace=.12))
    for x, s, t in ((a[0], "EVA-S", "Specular EVA"), (a[1], "EVA", "Diffuse EVA")):
        r = R[f"test_{s}|10"]
        for k, c, m, l in (("layers", "#d9480f", "s", "layer-wise loss"), ("layers_nods", "#1f5fa8", "o", "last-layer loss")):
            x.plot(range(1, 11), 10 * np.mean(np.log10([q[k] for q in r]), 0), color=c, marker=m, label=l)
        x.set(xlabel="Layer", xticks=[1, 4, 7, 10]); let(x, "ab"[s == "EVA"], t)
    a[0].set_ylabel("NMSE (dB)"); a[0].legend(loc="upper right", handletextpad=.3); save(f, "fig_layers")

def sweeps():
    f, a = plt.subplots(1, 2, figsize=(3.5, 2.0), gridspec_kw=dict(wspace=.32)); K = ("LMMSE", "OMP", "ConvLISTA", "ResCNN", "NOMP", "LeakUnroll", "LeakUnroll-P", "CRB")
    R = J("sweepO"); o = [0, .1, .2, .3, .4, .5]; [ln(a[0], o, [db(R[f"test_off{i}|15"], k) for i in range(6)], k) for k in K]; a[0].set(xlabel="Fractional offset (bins)", ylabel="NMSE (dB)", xticks=o[::1]); a[0].set_xticklabels(["0", ".1", ".2", ".3", ".4", ".5"]); let(a[0], "a")
    R = J("sweepP"); p = [2, 4, 8, 12, 16, 20]; [ln(a[1], p, [db(R[f"test_P{i}|15"], k) for i in p], k) for k in K]; a[1].set(xlabel="Number of paths $P$", xticks=[2, 8, 14, 20]); let(a[1], "b")
    h, l = a[0].get_legend_handles_labels(); f.legend(h, l, ncols=3, loc="lower center", bbox_to_anchor=(.5, -.42), columnspacing=1); save(f, "fig_sweeps")

def params():
    R = J("param"); S = [-5, 0, 5, 10, 15, 20, 25]; f, a = plt.subplots(1, 2, figsize=(3.5, 1.9), gridspec_kw=dict(wspace=.32), sharey=True)
    for x, e, cb, t in ((a[0], "el", "crb_l", "Delay"), (a[1], "ek", "crb_k", "Doppler")):
        for k in ("OMP", "OG-SBL", "NOMP", "LeakUnroll-P"):
            v = [np.sqrt(np.median([q ** 2 for r in R[f"test_P4|{s}"] for q in r[k][e] if q is not None]) / .4549) for s in S]; ln(x, S, v, k)
        x.semilogy(S, [np.sqrt(np.median([q for r in R[f"test_P4|{s}"] for q in r[cb]])) for s in S], color="k", ls=(0, (1, 1)), label="CRB (median path)")
        x.set(xlabel="SNR (dB)", xticks=[-5, 5, 15, 25]); let(x, "ab"[e == "ek"], t)
    a[0].set_ylabel("Robust RMSE (bins)"); h, l = a[0].get_legend_handles_labels(); f.legend(h, l, ncols=3, loc="lower center", bbox_to_anchor=(.5, -.36), columnspacing=1); save(f, "fig_params")

def ber():
    R = J("ber"); f, a = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=True, gridspec_kw=dict(wspace=.12)); S = [0, 4, 8, 12, 16, 20]
    for x, s, t in ((a[0], "EVA", "Diffuse EVA"), (a[1], "ETU", "Diffuse ETU")):
        for k in ("Threshold", "LMMSE", "ResCNN", "NOMP", "LeakUnroll-S", "LeakUnroll", "Perfect"):
            v = [sum(o[k] for o in R[f"{s}|{q}"]["per"]) / R[f"{s}|{q}"]["bits"] for q in S]; ln(x, S, [q if q > 0 else np.nan for q in v], k)
        x.set_yscale("log"); x.set(xlabel="SNR (dB)", xticks=S[::1]); let(x, "ab"[s == "ETU"], t)
    a[0].set_ylabel("BER"); h, l = a[0].get_legend_handles_labels(); f.legend(h, l, ncols=3, loc="lower center", bbox_to_anchor=(.5, -.36), columnspacing=1); save(f, "fig_ber")

if __name__ == "__main__":
    for fn in (sys.argv[2:] or ["concept", "snr", "maps", "layers", "sweeps", "params", "ber"]): globals()[fn](); print(fn)
