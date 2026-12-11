# -*- coding: utf-8 -*-
"""Tabela e figura das cenas reais a partir das saidas de run_real_ablation.py
(arquivos em ../real: ago_ablation.csv/.npz e abr_ablation.csv/.npz)."""
import os
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.filters import threshold_otsu

B = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(B, "..", "real"); T = os.path.join(B, "..", "paper", "tables"); FG = os.path.join(B, "..", "paper", "figures")
from make_tables import LAB, num

ORDER = ["No filter", "Lee", "NLM-log (skimage)", "BM3D-log", "PPB",
         "A: NLM, Eucl.-int", "B: NLM, Eucl.-log", "C: NLM, Renyi-Gamma",
         "D: Graph, Eucl.-int", "E: Graph, Eucl.-log", "F: Graph, Renyi-Gamma",
         "G: Graph-L2log, Renyi-Gamma", "F1: Graph, KL (alpha=1)"]
LAB = dict(LAB); LAB["No filter"] = "Sem filtro"
ago = pd.read_csv(os.path.join(RD, "ago_ablation.csv")).set_index("method")
abr = pd.read_csv(os.path.join(RD, "abr_ablation.csv")).set_index("method")


def best(col, df, target=None, exclude=("No filter", "D: Graph, Eucl.-int")):
    s = df.loc[[m for m in ORDER if m not in exclude], col]
    return (s - target).abs().idxmin() if target is not None else s.idxmax()


cells = {}
spec = [("enl", ago, None, 1), ("enl", abr, None, 1),
        ("ratio_mean", ago, 1.0, 3), ("ratio_var", ago, 1 / ago.L.iloc[0], 3),
        ("ratio_mean", abr, 1.0, 3), ("ratio_var", abr, 1 / abr.L.iloc[0], 3),
        ("f1", ago, None, 3), ("kappa", ago, None, 3), ("acc_margin", ago, None, 3), ("f1", abr, None, 3)]
lines = []
bests = [best(c, df, tg) if c in ("f1", "kappa", "acc_margin") else None for c, df, tg, _ in spec]
for m in ORDER:
    row = [LAB[m]]
    for (c, df, tg, k), b in zip(spec, bests):
        v = df.loc[m, c]
        if pd.isna(v):
            row.append("--"); continue
        s = (f"{v:,.0f}".replace(",", "\\,") if (c == "enl" and v >= 1000) else num(v, k))
        row.append(r"\textbf{" + s + "}" if m == b else s)
    lines.append(" & ".join(row) + r"\\" + (r"\midrule" if m in ("No filter", "PPB", "C: NLM, Renyi-Gamma") else ""))
head = (r" & \multicolumn{2}{c}{ENL} & \multicolumn{2}{c}{17/08: razão} & \multicolumn{2}{c}{19/04: razão} & "
        r"\multicolumn{3}{c}{17/08: água} & 19/04: água\\" "\n"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}\cmidrule(lr){11-11}" "\n"
        r"Método & 17/08 & 19/04 & $\bar\rho$ & $s^2_\rho$ & $\bar\rho$ & $s^2_\rho$ & F1 & $\kappa$ & Ac.$_m$ & F1\\")
open(os.path.join(T, "tab_reais.tex"), "w").write(
    "\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n" + head + "\n\\midrule\n" + "\n".join(lines) +
    "\n\\bottomrule\n\\end{tabular}\n")
print("L:", ago.L.iloc[0], abr.L.iloc[0])

# ---------------- figura ----------------
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
sel = [("No filter", "Sem filtro"), ("BM3D-log", "BM3D-log"), ("NLM-log (skimage)", "NLM-log"),
       ("C: NLM, Renyi-Gamma", "C (NLM, Rényi)"), ("D: Graph, Eucl.-int", "D (grafo, int.)"),
       ("E: Graph, Eucl.-log", "E (grafo, log)"), ("F: Graph, Renyi-Gamma", "F (proposto)"),
       ("G: Graph-L2log, Renyi-Gamma", "G (grafo-log)")]
F = np.load(os.path.join(RD, "ago_ablation.npz")); nm = [str(s) for s in F["names"]]
A = np.load(os.path.join(RD, "abr_ablation.npz")); na = [str(s) for s in A["names"]]
db = lambda v: 10 * np.log10(np.maximum(v, 1e-10))
y = F[f"m{nm.index('No filter')}"]; ya = A[f"m{na.index('No filter')}"]
v0, v1 = np.percentile(db(y), [2, 98])
fig, ax = plt.subplots(3, len(sel), figsize=(7.16, 2.95))
for k, (m, lab) in enumerate(sel):
    im = F[f"m{nm.index(m)}"]
    ax[0, k].imshow(db(im), cmap="gray", vmin=v0, vmax=v1); ax[0, k].set_title(lab, fontsize=7)
    d = db(im); mp = d < threshold_otsu(d)
    ax[1, k].imshow(np.where(mp, 0.0, 1.0), cmap="Blues_r", vmin=-0.4, vmax=1.15)
    if m == "No filter":
        ax[2, k].axis("off")
    else:
        ax[2, k].imshow(ya / np.maximum(A[f"m{na.index(m)}"], 1e-10), cmap="gray", vmin=0, vmax=2.5)
ax[0, 0].set_ylabel("17/08: dB", fontsize=7); ax[1, 0].set_ylabel("17/08: água (Otsu)", fontsize=7)
ax[2, 1].set_ylabel("19/04: razão", fontsize=7)
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(w_pad=0.15, h_pad=0.25)
plt.savefig(os.path.join(FG, "real_ablation.pdf"), dpi=300); plt.close()
print("ok")
