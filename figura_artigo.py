# -*- coding: utf-8 -*-
"""Figura do artigo: linha de cima = imagem original e filtradas (dB);
linha de baixo = mapas de agua comparados com a referencia Sentinel-2.

Uso (depois de rodar filtrar --subamostrar 2):
  python figura_artigo.py --base recorte_<ID>_vv_sub2
Saida: figura_artigo.png (300 dpi) e figura_artigo.pdf
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--base", required=True, help="prefixo, ex.: recorte_<ID>_vv_sub2")
p.add_argument("--metodos", nargs="+",
               default=["Original", "BM3D-log", "NLM-log", "Grafo Renyi-Gamma"])
p.add_argument("--saida", default="figura_artigo")
p.add_argument("--s2-arquivos", nargs=3, help="(teste) B03 B08 SCL locais")
a = p.parse_args()

F = np.load(a.base + "_filtrados.npz")
nomesF = [str(s) for s in F["nomes"]]


def calcular_mapas():
    """Refaz a referencia Sentinel-2 e os mapas de agua (mesmo procedimento do
    mapa_agua.py), para quando o arquivo *_agua_mapas.npz nao existe."""
    import re
    from scipy.ndimage import median_filter
    from skimage.filters import threshold_otsu
    from mapa_agua import (buscar_s2, referencia_mosaico, subamostrar_grade, agua_otsu,
                           deslocar, estimar_deslocamento, metricas)
    rec = re.sub(r"_sub\d+$", "", a.base) + ".npz"
    d = np.load(rec)
    f = int(F["subamostrar"])
    lon = subamostrar_grade(d["lon"].astype(float), f)
    lat = subamostrar_grade(d["lat"].astype(float), f)
    if a.s2_arquivos:
        lista = [("arquivos", dict(zip(("B03", "B08", "SCL"), a.s2_arquivos)))]
    else:
        bbox = [float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())]
        itens = buscar_s2(bbox, str(d["data"]), 5, 60)
        lista = [(i.id, {k: i.assets[k].href for k in ("B03", "B08", "SCL")}) for i in itens[:8]]
    print("Calculando os mapas de agua (Sentinel-2 do INPE)...")
    ref, val, _, _ = referencia_mosaico(lista, lon, lat)
    orig = F[f"m{nomesF.index('Original')}"]
    db0 = median_filter(10 * np.log10(np.maximum(orig, 1e-10)), 5)
    dy, dx, _ = estimar_deslocamento(ref, val, db0 < threshold_otsu(db0), raio=max(10, 40 // f))
    ref, val = deslocar(ref, dy, dx), deslocar(val, dy, dx)
    b = max(abs(dy), abs(dx)) + 2
    val[:b] = val[-b:] = False; val[:, :b] = val[:, -b:] = False
    mapas = {nm: agua_otsu(F[f"m{k}"])[0] for k, nm in enumerate(nomesF)}
    f1 = np.array([metricas(m, ref, val)["f1_agua"] for m in mapas.values()])
    return dict(ref=ref, valido=val, nomes=np.array(list(mapas)), f1=f1,
                **{f"m{k}": m for k, m in enumerate(mapas.values())})


arq = a.base + "_agua_mapas.npz"
M = dict(np.load(arq)) if os.path.exists(arq) else calcular_mapas()
nomesM = [str(s) for s in M["nomes"]]
ref, val = M["ref"], M["valido"]
rotulo = {"Original": "Sem filtro", "Grafo Renyi-Gamma": "Proposto (grafo)",
          "NLM Renyi a=0.5": "NLM Rényi", "BM3D-log": "BM3D-log",
          "NLM-log": "NLM-log", "Lee 7x7": "Lee"}

db = lambda im: 10 * np.log10(np.maximum(im, 1e-10))
orig = F[f"m{nomesF.index('Original')}"]
v0, v1 = np.percentile(db(orig), [2, 98])

n = len(a.metodos)
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(2, n, figsize=(1.75 * n, 4.0))
letras = "abcdefghijklmnop"
for k, met in enumerate(a.metodos):
    im = F[f"m{nomesF.index(met)}"]
    ax[0, k].imshow(db(im), cmap="gray", vmin=v0, vmax=v1)
    ax[0, k].set_title(f"({letras[k]}) {rotulo.get(met, met)}", fontsize=8)
    j = nomesM.index(met)
    mp = M[f"m{j}"]
    cor = np.zeros(mp.shape + (3,)) + 0.93
    cor[mp & ref] = (0.15, 0.35, 0.75)
    cor[mp & ~ref] = (0.85, 0.25, 0.2)
    cor[~mp & ref] = (0.95, 0.7, 0.1)
    cor[~val] = (1, 1, 1)
    ax[1, k].imshow(cor)
    ax[1, k].set_title(f"({letras[n + k]}) F1 = {M['f1'][j]:.3f}".replace(".", ","), fontsize=8)
for aa in ax.ravel():
    aa.set_xticks([]); aa.set_yticks([])
fig.text(0.5, 0.01, "Azul: água correta; vermelho: água falsa; laranja: água omitida",
         ha="center", fontsize=7)
plt.tight_layout(rect=(0, 0.03, 1, 1), w_pad=0.3, h_pad=1.4)
plt.savefig(a.saida + ".png", dpi=300)
plt.savefig(a.saida + ".pdf")
print("Salvo:", a.saida + ".png", "e", a.saida + ".pdf")