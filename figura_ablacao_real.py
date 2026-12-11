# -*- coding: utf-8 -*-
"""Figura da ablacao nas cenas reais (depois de rodar run_real_ablation.py).

Uso:
  python figura_ablacao_real.py --base recorte_<ID>_vv_sub2_ablation
Saida: <base>_figura.png (300 dpi) e .pdf
Linha de cima: intensidade em dB; linha de baixo: imagem-razao y/x_hat.
"""
import argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--metodos", nargs="+", default=[
    "No filter", "BM3D-log", "PPB", "B: NLM, Eucl.-log", "C: NLM, Renyi-Gamma",
    "E: Graph, Eucl.-log", "F: Graph, Renyi-Gamma", "G: Graph-L2log, Renyi-Gamma"])
a = p.parse_args()
F = np.load(a.base + ".npz")
nomes = [str(s) for s in F["names"]]
img = {n: F[f"m{k}"] for k, n in enumerate(nomes)}
y = img["No filter"]
db = lambda v: 10 * np.log10(np.maximum(v, 1e-10))
v0, v1 = np.percentile(db(y), [2, 98])
n = len(a.metodos)
plt.rcParams.update({"font.size": 7, "font.family": "serif"})
fig, ax = plt.subplots(2, n, figsize=(1.0 * n, 2.3))
for k, m in enumerate(a.metodos):
    ax[0, k].imshow(db(img[m]), cmap="gray", vmin=v0, vmax=v1)
    ax[0, k].set_title(m.split(":")[0] if ":" in m else m, fontsize=7)
    if m == "No filter":
        ax[1, k].axis("off")
    else:
        ax[1, k].imshow(y / np.maximum(img[m], 1e-10), cmap="gray", vmin=0, vmax=2.5)
for aa in ax.ravel():
    aa.set_xticks([]); aa.set_yticks([])
plt.tight_layout(w_pad=0.2, h_pad=0.4)
plt.savefig(a.base + "_figura.png", dpi=300); plt.savefig(a.base + "_figura.pdf")
print("Salvo:", a.base + "_figura.png")
