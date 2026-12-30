"""Tables and in-text numbers from results/*.json -> OUTDIR/{numbers,tab_*}.tex"""
import json, sys, numpy as np; from model import build, ConvLISTA, ResCNN
from otfs import *; from leakage import LD
O = sys.argv[1]; J = lambda n: json.load(open(f"results/{n}.json"))
db = lambda rs, k: 10 * np.mean([np.log10(r[k]) for r in rs])
f1 = lambda v: f"${v:.1f}$"; W = lambda n, s: open(f"{O}/{n}.tex", "w").write(s)
npar = {k: sum(p.numel() for p in build(k).parameters()) for k in ("full", "lista", "cnn", "nocorr", "nodk", "plain", "noaware", "nods", "narrow", "gmap", "rank3", "rank9")}
def macs(Q, L_=10, dk=True, corr=True):
    dl = {1: 1, 3: 2, 6: 3, 9: 3}[Q]
    m = 2 * dl * MW * LD * N * 2 + 2 * Q * LD * 2 * 64 * 6 + 2 * Q * LD * N * 2
    return L_ * (m + dk * Q * 25 * 4 * LD * N + corr * Q * Q * 9 * 4 * LD * N) / 1e6
cnnm = (6 * 32 * 32 + 2 * 64) * 9 * MW * N / 1e6
R = J("main"); A = J("abl"); T = J("theory"); num = {}
ME = ["LS", "Threshold", "LMMSE", "OMP", "FISTA", "OG-SBL", "NOMP", "ConvLISTA", "ResCNN", "LeakUnroll-S", "LeakUnroll", "LeakUnroll-P"]
SC = ["EPA-S", "EVA-S", "ETU-S", "EPA", "EVA", "ETU"]
rows = ""
for k in ME:
    c = []
    for s in SC:
        for q in (0, 10, 20):
            v = {m: db(R[f"test_{s}|{q}"], m) for m in ME}; b = sorted(v.values())[0]
            t = f"{v[k]:.1f}"; c.append(f"$\\mathbf{{{t}}}$" if round(v[k], 1) <= round(b, 1) else f"${t}$")
    nm = {"LeakUnroll-S": "\\methods", "LeakUnroll": "\\method", "LeakUnroll-P": "\\methodp"}.get(k, k)
    rows += ("\\midrule\n" if k == "ConvLISTA" else "") + nm + " & " + " & ".join(c) + " \\\\\n"
c = [f"${db(R[f'test_{s}|{q}'], 'CRB' if s.endswith('-S') else 'Genie'):.1f}$" for s in SC for q in (0, 10, 20)]
rows += "\\midrule\nReference & " + " & ".join(c) + " \\\\\n"
W("tab_main", "\\begin{tabular}{l" + "@{\\hspace{4.5pt}}rrr" * 6 + "}\n\\toprule\n & \\multicolumn{9}{c}{Specular (one ray per tap)} & \\multicolumn{9}{c}{Diffuse (Jakes spectrum per tap)}\\\\\n\\cmidrule(lr){2-10}\\cmidrule(lr){11-19}\n & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{s[:3]}}}" for s in SC) + "\\\\\nSNR (dB) & " + " & ".join(["0", "10", "20"] * 6) + " \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n")
# paired differences with 95% CI
def pd_(a, b, s, q):
    d = np.array([10 * np.log10(r[a] / r[b]) for r in R[f"test_{s}|{q}"]]); return d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))
for s in SC:
    for a, b in (("LeakUnroll", "NOMP"), ("LeakUnroll-S", "LeakUnroll"), ("LeakUnroll-S", "NOMP"), ("LeakUnroll-P", "LeakUnroll"), ("LeakUnroll-P", "NOMP"), ("LeakUnroll", "OG-SBL"), ("LeakUnroll-P", "CRB" if s.endswith("-S") else "Genie"), ("LeakUnroll", "ConvLISTA"), ("LeakUnroll", "ResCNN")):
        for q in ((0, 10, 20) if b == "OG-SBL" else (-5, 0, 5, 10, 15, 20, 25)): num[f"{a}~{b}~{s}~{q}"] = pd_(a, b, s, q)
# ablation
N_ = {"full": "Full network", "nods": "Last-layer loss only", "nocorr": "No cross-cell filter $\\mathcal C$", "nodk": "No residual kernels $\\mathcal K_l$", "plain": "Neither $\\mathcal C$ nor $\\mathcal K_l$", "gmap": "Static gain map added",
      "rank9": "Nine kernels ($i,j\\le2$)", "rank3": "Three kernels ($i+j\\le1$)", "lista": "One kernel (ConvLISTA)", "noaware": "Fixed thresholds", "narrow": "Training SNR 0--20 dB"}
rows = ""
for k, n in N_.items():
    c = [np.mean([db(A[f"test_{s}|{q}"], k) for s in ss]) for ss in (SC[:3], SC[3:]) for q in (0, 10, 20)]
    num["abl~" + k] = c; rows += f"{n} & {npar[k]} & " + " & ".join(f1(v) for v in c) + " \\\\\n" + ("\\midrule\n" if k in ("full", "gmap", "lista") else "")
W("tab_abl", "\\begin{tabular}{lrrrrrrr}\n\\toprule\n & & \\multicolumn{3}{c}{Specular} & \\multicolumn{3}{c}{Diffuse}\\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nVariant & Param. & 0 & 10 & 20 & 0 & 10 & 20 \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n")
sd = [np.std([np.mean([db(A[f"test_{s}|{q}"], k) for s in ss]) for k in ("full", "full_s43", "full_s44")], ddof=1) for ss in (SC[:3], SC[3:]) for q in (0, 10, 20)]
num["seed_sd"] = sd
# cost
med = lambda k, s: 1e3 * np.median([r["_t"][k] for r in R[f"test_{s}|20"]])
rows = ""
for k in ("Threshold", "LMMSE", "OMP", "FISTA", "OG-SBL", "NOMP", "ConvLISTA", "ResCNN", "LeakUnroll-S", "LeakUnroll", "LeakUnroll-P"):
    p = {"ConvLISTA": npar["lista"], "ResCNN": npar["cnn"], "LeakUnroll-S": npar["plain"], "LeakUnroll": npar["full"], "LeakUnroll-P": npar["full"]}.get(k, "--")
    m = {"ConvLISTA": f"{macs(1):.0f}", "ResCNN": f"{cnnm:.0f}", "LeakUnroll-S": f"{macs(6, dk=False, corr=False):.0f}", "LeakUnroll": f"{macs(6):.0f}", "LeakUnroll-P": "--"}.get(k, "--")
    nm = {"LeakUnroll-S": "\\methods", "LeakUnroll": "\\method", "LeakUnroll-P": "\\methodp"}.get(k, k); g = lambda v: f"{v:.1f}" if v < 10 else f"{v:.0f}"
    rows += f"{nm} & {p} & {m} & " + " & ".join(g(med(k, s)) for s in ("EVA-S", "EVA", "ETU")) + " \\\\\n"; num["ms~" + k] = [med(k, s) for s in ("EVA-S", "EVA", "ETU")]
W("tab_cost", "\\begin{tabular}{lrrrrr}\n\\toprule\n & & Real mult. & \\multicolumn{3}{c}{Time per window (ms)}\\\\\n\\cmidrule(lr){4-6}\nMethod & Param. & ($10^6$) & Spec.\\ EVA & Diff.\\ EVA & Diff.\\ ETU \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n")
H = J("hw"); rows = ""; HL = {"[0.0, 0.0]": "None", "(0.0, 0.0)": "None", "(0.08, 0.0)": "Ripple", "(0.08, 5.0)": "Ripple + PN, 5 Hz", "(0.08, 20.0)": "Ripple + PN, 20 Hz"}
HM = ("LMMSE", "OG-SBL", "NOMP", "ConvLISTA", "ResCNN", "LeakUnroll-S", "LeakUnroll", "LeakUnroll-P")
for s, sn in (("EVA-S", "Specular EVA"), ("EVA", "Diffuse EVA")):
    for i, l in enumerate(("(0.0, 0.0)", "(0.08, 0.0)", "(0.08, 5.0)", "(0.08, 20.0)")):
        v = [db(H[f"test_{s}|{l}"], k) for k in HM]; num[f"hw~{s}~{l}"] = v
        rows += (sn if i == 0 else "") + f" & {HL[l]} & " + " & ".join(f"$\\mathbf{{{x:.1f}}}$" if round(x, 1) == round(min(v), 1) else f1(x) for x in v) + " \\\\\n"
    if s == "EVA-S": rows += "\\midrule\n"
W("tab_hw", "\\begin{tabular}{llrrrrrrrr}\n\\toprule\nChannel & Impairment & LMMSE & OG-SBL & NOMP & ConvLISTA & ResCNN & \\methods & \\method & \\methodp \\\\\n\\midrule\n" + rows + "\\bottomrule\n\\end{tabular}\n")
sel = {s: [np.mean([r["sel"] for r in R[f"test_{s}|{q}"]]) for q in (-5, 0, 5, 10, 15, 20, 25)] for s in SC}; num["sel"] = sel
P = J("param"); num["det"] = {k: {s: np.mean([sum(x is not None for x in r[k]["el"]) / 4 for r in P[f"test_P4|{s}"]]).round(3) for s in (-5, 5, 15, 25)} for k in ("OMP", "OG-SBL", "NOMP", "LeakUnroll-P")}
num["nhat"] = {k: {s: np.mean([r[k]["nhat"] for r in P[f"test_P4|{s}"]]).round(2) for s in (-5, 5, 15, 25)} for k in ("OMP", "OG-SBL", "NOMP", "LeakUnroll-P")}
num["std_rmse15"] = {k: {e: float(np.sqrt(np.mean([x ** 2 for r in P["test_P4|15"] for x in r[k][e] if x is not None]))) for e in ("el", "ek")} for k in ("NOMP", "LeakUnroll-P", "OG-SBL")}
num["rob_rmse15"] = {k: {e: float(np.sqrt(np.median([x ** 2 for r in P["test_P4|15"] for x in r[k][e] if x is not None]) / .4549)) for e in ("el", "ek")} for k in ("NOMP", "LeakUnroll-P", "OG-SBL")}
num["out15"] = {k: float(np.mean([abs(x) > .05 for r in P["test_P4|15"] for x in r[k]["el"] if x is not None])) for k in ("NOMP", "LeakUnroll-P")}
for s in ("EVA-S", "EVA"):
    for l in ("(0.0, 0.0)", "(0.08, 0.0)", "(0.08, 5.0)", "(0.08, 20.0)"):
        for a, b in (("LeakUnroll-S", "LeakUnroll"), ("LeakUnroll", "NOMP"), ("LeakUnroll", "OG-SBL")):
            d = np.array([10 * np.log10(r[a] / r[b]) for r in H[f"test_{s}|{l}"]]); num[f"hwd~{a}~{b}~{s}~{l}"] = (d.mean(), 1.96 * d.std(ddof=1) / len(d) ** .5)
lam = np.sort(np.outer(T["lam_delay"], T["lam_dopp"]).ravel())[::-1]
mac = {"CapOne": f"{100*lam[0]:.1f}", "CapSix": f"{100*lam[:6].sum():.1f}", "ResOne": f"{100*(1-lam[0]):.1f}", "ResOneDB": f"{10*np.log10(1-lam[0]):.1f}", "ResSixDB": f"{10*np.log10(1-lam[:6].sum()):.1f}",
       "ChainErr": f"{T['chain_db']:.0f}", "NparFull": npar["full"], "NparCnn": npar["cnn"], "Lip": f"{build('full').op.lip:.1f}", "MacsFull": f"{macs(6):.0f}", "MacsCnn": f"{cnnm:.0f}", "GuardPct": f"{100*(G_HI-G_LO)/M:.0f}"}
W("numbers", "".join(f"\\newcommand{{\\{k}}}{{\\ensuremath{{{v}}}}}\n" for k, v in mac.items()))
json.dump(num, open("results/num.json", "w"), indent=0, default=float)
for k, v in num.items(): print(k, np.round(v, 2).tolist() if not isinstance(v, dict) else v)
print(mac)
