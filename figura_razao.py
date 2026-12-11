# -*- coding: utf-8 -*-
"""Figura 2 do artigo: imagens filtradas (dB) e imagens-razao y/x_hat.

Uso (depois de rodar filtrar --subamostrar 2 na cena de abril):
  python figura_razao.py --base recorte_<ID abril>_vv_sub2
Saida: figura_razao.png (300 dpi) e figura_razao.pdf
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--base", required=True, help="prefixo, ex.: recorte_<ID>_vv_sub2")
p.add_argument("--metodos", nargs="+",
               default=["Lee 7x7", "NLM-log", "BM3D-log", "Grafo Renyi-Gamma"])
p.add_argument("--saida", default="figura_razao")
a = p.parse_args()

F = np.load(a.base + "_filtrados.npz")
nomes = [str(s) for s in F["nomes"]]
orig = F[f"m{nomes.index('Original')}"]
db = lambda im: 10 * np.log10(np.maximum(im, 1e-10))
v0, v1 = np.percentile(db(orig), [2, 98])
rotulo = {"Lee 7x7": "Lee", "Grafo Renyi-Gamma": "Proposto (grafo)"}

n = len(a.metodos)
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(2, n, figsize=(1.75 * n, 3.9))
letras = "abcdefghijklmnop"
for k, met in enumerate(a.metodos):
    est = F[f"m{nomes.index(met)}"]
    nome = rotulo.get(met, met)
    ax[0, k].imshow(db(est), cmap="gray", vmin=v0, vmax=v1)
    ax[0, k].set_title(f"({letras[k]}) {nome}", fontsize=8)
    razao = orig / np.maximum(est, 1e-10)
    ax[1, k].imshow(razao, cmap="gray", vmin=0, vmax=2.5)  # mesma escala para todos
    ax[1, k].set_title(f"({letras[n + k]}) razão, {nome.split(' ')[0]}", fontsize=8)
for aa in ax.ravel():
    aa.set_xticks([]); aa.set_yticks([])
plt.tight_layout(w_pad=0.3, h_pad=1.2)
plt.savefig(a.saida + ".png", dpi=300)
plt.savefig(a.saida + ".pdf")
print("Salvo:", a.saida + ".png", "e", a.saida + ".pdf")
