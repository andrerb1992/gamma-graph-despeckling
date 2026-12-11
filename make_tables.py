# -*- coding: utf-8 -*-
"""Gera as tabelas LaTeX (paper/tables/*.tex) a partir dos CSVs de resultados."""
import glob, json, os
import numpy as np
import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "tables")
os.makedirs(T, exist_ok=True)

d = pd.concat([pd.read_csv(f) for f in [os.path.join(R, "synth_p1.csv"), os.path.join(R, "synth_p2.csv")]])

ORDER = ["Lee", "NLM-log (skimage)", "BM3D-log", "PPB",
         "A: NLM, Eucl.-int", "B: NLM, Eucl.-log", "C: NLM, Renyi-Gamma",
         "D: Graph, Eucl.-int", "E: Graph, Eucl.-log", "F: Graph, Renyi-Gamma",
         "G: Graph-L2log, Renyi-Gamma", "F1: Graph, KL (alpha=1)"]
LAB = {"Lee": r"Lee $7\times7$", "NLM-log (skimage)": "NLM-log", "BM3D-log": "BM3D-log", "PPB": "PPB",
       "A: NLM, Eucl.-int": "A (NLM, eucl.-int.)", "B: NLM, Eucl.-log": "B (NLM, eucl.-log)",
       "C: NLM, Renyi-Gamma": r"C (NLM, R\'enyi)", "D: Graph, Eucl.-int": "D (grafo, eucl.-int.)",
       "E: Graph, Eucl.-log": "E (grafo, eucl.-log)", "F: Graph, Renyi-Gamma": r"F (grafo, R\'enyi)",
       "G: Graph-L2log, Renyi-Gamma": r"G (grafo-log, R\'enyi)", "F1: Graph, KL (alpha=1)": r"F$_1$ (grafo, KL)"}
IMGS = ["phantom", "cameraman", "astronaut", "moon", "grass"]
IMLAB = {"phantom": "Phantom", "cameraman": "Cameraman", "astronaut": "Astronaut", "moon": "Moon", "grass": "Grass"}
LS = [1, 4, 16]


def num(v, k=2):
    t = f"{v:.{k}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    return t.replace(".", "{,}")


def bold_best(vals, fmt, higher=True):
    ok = [v for v in vals if v is not None and np.isfinite(v)]
    if not ok:
        return ["--"] * len(vals)
    best = max(ok) if higher else min(ok)
    out = []
    for v in vals:
        if v is None or not np.isfinite(v):
            out.append("--")
        else:
            s = fmt(v)
            out.append(r"\textbf{" + s + "}" if abs(v - best) < 1e-9 else s)
    return out


def rule_after(m):
    return m in ("PPB", "C: NLM, Renyi-Gamma")


g = d.groupby(["image", "L", "method"]).mean(numeric_only=True)
nseeds = d.groupby(["image", "L", "method"]).size()

# ---------------- Tabela PSNR / SSIM por imagem e L ----------------
for metric, k, cap in [("psnr", 2, "PSNR (dB)"), ("ssim", 3, "SSIM")]:
    lines = []
    cols = [(im, L) for L in LS for im in IMGS]
    table = {m: [g.loc[(im, L, m), metric] if (im, L, m) in g.index else None for im, L in cols] for m in ORDER}
    colvals = list(zip(*[table[m] for m in ORDER]))
    best = [bold_best(list(c), lambda v: num(v, k)) for c in colvals]
    for i, m in enumerate(ORDER):
        cells = [best[j][i] for j in range(len(cols))]
        lines.append(LAB[m] + " & " + " & ".join(cells) + r"\\" + (r"\midrule" if rule_after(m) else ""))
    head = " & " + " & ".join([r"\multicolumn{5}{c}{$L=%d$}" % L for L in LS]) + r"\\" + "\n" + \
           r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(lr){12-16}" + "\n" + \
           "M\\'etodo & " + " & ".join([IMLAB[im][:3] + "." for _ in LS for im in IMGS]) + r"\\"
    open(os.path.join(T, f"tab_{metric}.tex"), "w").write(
        "\\begin{tabular}{@{}l" + "c" * 15 + "@{}}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(lines) +
        "\n\\bottomrule\n\\end{tabular}\n")

# ---------------- Tabela resumo (media sobre imagens) ----------------
s = d.groupby(["L", "method"]).mean(numeric_only=True)
lines = []
cols = []
for L in LS:
    cols += [(L, "psnr"), (L, "ssim"), (L, "rm"), (L, "rv")]
vals = {}
for m in ORDER:
    row = []
    for L, c in cols:
        if (L, m) not in s.index:
            row.append(None); continue
        r = s.loc[(L, m)]
        row.append({"psnr": r.psnr, "ssim": r.ssim, "rm": r.ratio_mean, "rv": r.ratio_var * L}[c])
    vals[m] = row
colv = list(zip(*[vals[m] for m in ORDER]))
fmts = {"psnr": lambda v: num(v, 2), "ssim": lambda v: num(v, 3), "rm": lambda v: num(v, 3), "rv": lambda v: num(v, 2)}
cells = []
for j, (L, c) in enumerate(cols):
    col = list(colv[j])
    if c in ("psnr", "ssim"):
        cells.append(bold_best(col, fmts[c]))
    else:  # mais perto de 1
        dist = [None if v is None else -abs(v - 1) for v in col]
        bb = bold_best(dist, lambda v: "x")
        cells.append([("--" if v is None else (r"\textbf{" + fmts[c](v) + "}" if b.startswith(r"\textbf") else fmts[c](v)))
                      for v, b in zip(col, bb)])
for i, m in enumerate(ORDER):
    lines.append(LAB[m] + " & " + " & ".join(cells[j][i] for j in range(len(cols))) + r"\\" +
                 (r"\midrule" if rule_after(m) else ""))
head = " & " + " & ".join([r"\multicolumn{4}{c}{$L=%d$}" % L for L in LS]) + r"\\" + "\n" + \
       r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}" + "\n" + \
       "M\\'etodo" + r" & PSNR & SSIM & $\bar\rho$ & $L s^2_\rho$" * 3 + r"\\"
open(os.path.join(T, "tab_resumo.tex"), "w").write(
    "\\begin{tabular}{@{}l" + "c" * 12 + "@{}}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(lines) +
    "\n\\bottomrule\n\\end{tabular}\n")

# ---------------- Tabela phantom: ENL e vies (realizacao 0, a partir dos exemplos salvos) ----------------
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_synthetic import PH_REG
phx = {}
for L in [1, 4, 16]:
    F = np.load(os.path.join(R, "examples", f"phantom_L{L}.npz"))
    nm = [str(s_) for s_ in F["names"]]; x = F["clean"].astype(float)
    for m in ORDER:
        xh = F[f"m{nm.index(m)}"].astype(float)
        sw, sb = PH_REG["water"], PH_REG["background"]
        phx[(L, m)] = dict(enl_w=xh[sw].mean() ** 2 / xh[sw].var(), enl_b=xh[sb].mean() ** 2 / xh[sb].var(),
                           b_w=100 * (xh[sw].mean() / x[sw].mean() - 1), b_b=100 * (xh[sb].mean() / x[sb].mean() - 1))
def fenl(v):
    return r"$>\!10^4$" if v >= 1e4 else f"{v:.0f}"
lines = []
for m in ORDER:
    row = [LAB[m]]
    for L in [1, 4, 16]:
        r = phx[(L, m)]
        row += [fenl(r["enl_w"]), fenl(r["enl_b"]), num(r["b_w"], 1), num(r["b_b"], 1)]
    lines.append(" & ".join(row) + r"\\" + (r"\midrule" if rule_after(m) else ""))
head = " & " + " & ".join([r"\multicolumn{4}{c}{$L=%d$}" % L for L in [1, 4, 16]]) + r"\\" + "\n" + \
       r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}" + "\n" + \
       "M\\'etodo" + r" & ENL$_a$ & ENL$_f$ & $b_a$ & $b_f$" * 3 + r"\\"
open(os.path.join(T, "tab_phantom.tex"), "w").write(
    "\\begin{tabular}{@{}l" + "r" * 12 + "@{}}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(lines) +
    "\n\\bottomrule\n\\end{tabular}\n")
json.dump({f"{k[0]}|{k[1]}": v for k, v in phx.items()}, open(os.path.join(R, "phantom_regions.json"), "w"), indent=1)

# ---------------- efeitos fatoriais (para o texto) ----------------
eff = {}
for L in LS:
    def P(m, c="psnr"):
        return float(s.loc[(L, m), c]) if (L, m) in s.index else float("nan")
    eff[L] = dict(
        graph_int=P("D: Graph, Eucl.-int") - P("A: NLM, Eucl.-int"),
        graph_log=P("E: Graph, Eucl.-log") - P("B: NLM, Eucl.-log"),
        graph_renyi=P("F: Graph, Renyi-Gamma") - P("C: NLM, Renyi-Gamma"),
        renyi_vs_log_nlm=P("C: NLM, Renyi-Gamma") - P("B: NLM, Eucl.-log"),
        renyi_vs_log_graph=P("F: Graph, Renyi-Gamma") - P("E: Graph, Eucl.-log"),
        log_vs_int_nlm=P("B: NLM, Eucl.-log") - P("A: NLM, Eucl.-int"),
        gamma_vs_l2=P("F: Graph, Renyi-Gamma") - P("G: Graph-L2log, Renyi-Gamma"),
        kl_vs_half=P("F1: Graph, KL (alpha=1)") - P("F: Graph, Renyi-Gamma"),
        ssim_graph_renyi=P("F: Graph, Renyi-Gamma", "ssim") - P("C: NLM, Renyi-Gamma", "ssim"),
        ssim_renyi_vs_log_nlm=P("C: NLM, Renyi-Gamma", "ssim") - P("B: NLM, Eucl.-log", "ssim"),
    )
# por imagem: efeito do grafo (F - C)
per_img = {f"{im}_L{L}": float(g.loc[(im, L, "F: Graph, Renyi-Gamma"), "psnr"] - g.loc[(im, L, "C: NLM, Renyi-Gamma"), "psnr"])
           for im in IMGS for L in LS if (im, L, "F: Graph, Renyi-Gamma") in g.index and (im, L, "C: NLM, Renyi-Gamma") in g.index}
times = d.groupby("method").time_s.mean().to_dict()
json.dump(dict(effects=eff, graph_effect_per_image=per_img, mean_time=times,
               n_rows=int(len(d)), seeds_min=int(nseeds.min())),
          open(os.path.join(R, "summary.json"), "w"), indent=1)
print(json.dumps(eff, indent=1)); print(per_img); print(times)
print("linhas:", len(d), "seeds min:", nseeds.min())
