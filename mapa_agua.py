# -*- coding: utf-8 -*-
"""
Mapeamento de agua: avalia os filtros de speckle pela qualidade do mapa de
agua que eles permitem, usando o Sentinel-2 como referencia.

Passos
  1. le o recorte Sentinel-1 (lon/lat de cada pixel) e as imagens filtradas;
  2. busca no INPE (colecao S2_L2A-1) a cena Sentinel-2 com menos nuvem
     ate N dias da data do radar e le SO a janela do recorte (arquivos COG);
  3. referencia: NDWI = (B03 - B08) / (B03 + B08) > 0, sem nuvem/sombra (SCL);
  4. corrige o deslocamento do radar (a GRD usa o elipsoide; o lago esta a
     ~770 m, entao a agua aparece deslocada de forma CONSTANTE) com a
     translacao inteira que melhor alinha a referencia a um mapa neutro;
  5. para cada filtro: limiar de Otsu em dB -> mapa de agua; metricas contra a
     referencia (acuracia, F1 da agua, IoU, kappa) na area toda e numa faixa
     estreita ao redor da margem (onde os filtros mais diferem).

Uso
  python mapa_agua.py --recorte recorte_<ID>_vv.npz
  python mapa_agua.py --recorte recorte_<ID>_vv.npz --filtrados recorte_<ID>_vv_sub2_filtrados.npz
Saidas: <recorte>_agua_metricas.csv e <recorte>_agua.png
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os

import numpy as np

STAC_URL = "https://data.inpe.br/bdc/stac/v1/"
COLECAO_S2 = "S2_L2A-1"
SCL_INVALIDO = {0, 1, 3, 8, 9, 10}   # sem dado, saturado, sombra de nuvem, nuvens, cirrus


# ----------------------------------------------------------------------
# Sentinel-2: busca e leitura da janela
# ----------------------------------------------------------------------

def buscar_s2(bbox, data_s1, dias=5, max_nuvem=60):
    from pystac_client import Client
    d0 = dt.datetime.strptime(data_s1, "%Y%m%d")
    periodo = f"{(d0 - dt.timedelta(days=dias)):%Y-%m-%d}/{(d0 + dt.timedelta(days=dias)):%Y-%m-%d}"
    cat = Client.open(STAC_URL)
    itens = list(cat.search(collections=[COLECAO_S2], bbox=bbox, datetime=periodo,
                            max_items=100).items())
    itens = [i for i in itens if i.properties.get("eo:cloud_cover", 100) <= max_nuvem]
    # menos nuvem primeiro; em empate, mais perto da data do radar
    itens.sort(key=lambda i: (i.properties.get("eo:cloud_cover", 100),
                              abs((i.datetime.replace(tzinfo=None) - d0).days)))
    return itens


def ler_na_grade(href, lon, lat, reamostragem="nearest"):
    """Le o raster `href` (URL ou arquivo) so na regiao do recorte e devolve
    os valores na grade (lon, lat) do Sentinel-1 (vizinho mais proximo).
    Pixels fora do raster voltam como NaN."""
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import from_bounds
    caminho = href if not href.startswith("http") else "/vsicurl/" + href
    with rasterio.Env(GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=2,
                      GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(caminho) as src:
            xs, ys = transform("EPSG:4326", src.crs, lon.ravel().tolist(), lat.ravel().tolist())
            xs, ys = np.asarray(xs), np.asarray(ys)
            res = abs(src.transform.a)
            win = from_bounds(xs.min() - 3 * res, ys.min() - 3 * res,
                              xs.max() + 3 * res, ys.max() + 3 * res, src.transform)
            win = win.round_offsets().round_lengths()
            arr = src.read(1, window=win, boundless=True, fill_value=0).astype(np.float64)
            wt = src.window_transform(win)
    inv = ~wt
    col, row = inv * (xs, ys)
    row, col = np.floor(row).astype(int), np.floor(col).astype(int)
    ok = (row >= 0) & (row < arr.shape[0]) & (col >= 0) & (col < arr.shape[1])
    out = np.full(xs.shape, np.nan)
    out[ok] = arr[row[ok], col[ok]]
    return out.reshape(lon.shape)


def referencia_mosaico(lista_assets, lon, lat, alvo=0.98):
    """Junta varias cenas Sentinel-2: comeca pela primeira da lista e preenche
    os pixels ainda sem dado (borda da faixa imageada, nuvem) com as seguintes.
    Retorna (agua, valido, ndwi, cenas_usadas)."""
    agua = np.zeros(lon.shape, bool)
    valido = np.zeros(lon.shape, bool)
    ndwi = np.full(lon.shape, np.nan)
    usadas = []
    for nome, assets in lista_assets:
        if valido.mean() >= alvo:
            break
        a, v, nd = referencia_s2(assets, lon, lat)
        novo = v & ~valido
        if novo.mean() < 0.005:          # nao acrescenta nada
            continue
        agua[novo], ndwi[novo] = a[novo], nd[novo]
        valido |= novo
        usadas.append((nome, float(novo.mean())))
        print(f"   + {nome}: cobriu mais {100 * novo.mean():.1f}% (total {100 * valido.mean():.1f}%)")
    return agua, valido, ndwi, usadas


def referencia_s2(assets, lon, lat):
    """Mascara de agua de referencia (NDWI > 0) e mascara de validade."""
    g = ler_na_grade(assets["B03"], lon, lat)
    nir = ler_na_grade(assets["B08"], lon, lat)
    scl = ler_na_grade(assets["SCL"], lon, lat) if "SCL" in assets else None
    ndwi = (g - nir) / np.maximum(g + nir, 1e-6)
    valido = np.isfinite(ndwi) & (g + nir > 0)
    if scl is not None:
        valido &= ~np.isin(np.nan_to_num(scl, nan=0).astype(int), list(SCL_INVALIDO))
    return ndwi > 0, valido, ndwi


# ----------------------------------------------------------------------
# Mapas de agua e metricas
# ----------------------------------------------------------------------

def agua_otsu(img):
    from skimage.filters import threshold_otsu
    db = 10 * np.log10(np.maximum(img, 1e-10))
    lim = threshold_otsu(db[np.isfinite(db)])
    return db < lim, lim


def deslocar(mask, dy, dx, fill=False):
    out = np.full_like(mask, fill)
    m, n = mask.shape
    ys, yd = (slice(0, m - dy), slice(dy, m)) if dy >= 0 else (slice(-dy, m), slice(0, m + dy))
    xs, xd = (slice(0, n - dx), slice(dx, n)) if dx >= 0 else (slice(-dx, n), slice(0, n + dx))
    out[yd, xd] = mask[ys, xs]
    return out


def estimar_deslocamento(ref, valido, neutro, raio=40):
    """Translacao inteira (dy, dx) aplicada a referencia que maximiza a
    concordancia (IoU da agua) com um mapa neutro do radar."""
    melhor = (-1.0, 0, 0)
    for dy in range(-raio, raio + 1, 2):
        for dx in range(-raio, raio + 1, 2):
            melhor = max(melhor, (_iou(deslocar(ref, dy, dx), neutro, deslocar(valido, dy, dx)), dy, dx))
    _, dy0, dx0 = melhor
    for dy in range(dy0 - 2, dy0 + 3):                 # refinamento de 1 pixel
        for dx in range(dx0 - 2, dx0 + 3):
            melhor = max(melhor, (_iou(deslocar(ref, dy, dx), neutro, deslocar(valido, dy, dx)), dy, dx))
    return melhor[1], melhor[2], melhor[0]


def _iou(a, b, v):
    a, b = a & v, b & v
    u = np.sum(a | b)
    return float(np.sum(a & b) / u) if u else 0.0


def metricas(pred, ref, v):
    p, r = pred[v], ref[v]
    tp = np.sum(p & r); tn = np.sum(~p & ~r); fp = np.sum(p & ~r); fn = np.sum(~p & r)
    n = tp + tn + fp + fn
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
    return dict(acuracia=oa, f1_agua=2 * tp / max(2 * tp + fp + fn, 1),
                iou_agua=tp / max(tp + fp + fn, 1), kappa=(oa - pe) / max(1 - pe, 1e-12),
                n_pixels=int(n))


def faixa_margem(ref, largura):
    from scipy.ndimage import binary_dilation, binary_erosion
    e = np.ones((3, 3), bool)
    return binary_dilation(ref, e, iterations=largura) & ~binary_erosion(ref, e, iterations=largura)


def subamostrar_grade(a, f):
    if f <= 1:
        return a
    m, n = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:m, :n].reshape(m // f, f, n // f, f).mean(axis=(1, 3))


# ----------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recorte", required=True, help="recorte_<ID>_vv.npz (saida do preparar)")
    p.add_argument("--filtrados", help="padrao: recorte_<ID>_vv_filtrados.npz")
    p.add_argument("--dias", type=int, default=5, help="janela de busca do Sentinel-2 (+- dias)")
    p.add_argument("--max-nuvem", type=float, default=60)
    p.add_argument("--s2-item", help="forca um id de cena Sentinel-2")
    p.add_argument("--s2-arquivos", nargs=3, metavar=("B03", "B08", "SCL"),
                   help="usa arquivos/URLs Sentinel-2 ja escolhidos (pula a busca)")
    p.add_argument("--margem", type=int, default=3, help="meia-largura (px) da faixa de margem")
    p.add_argument("--sem-registro", action="store_true", help="nao corrige o deslocamento")
    a = p.parse_args()

    d = np.load(a.recorte)
    if "lon" not in d:
        raise SystemExit("Este recorte e de uma versao antiga do script. Rode o 'preparar' de novo "
                         "(e rapido: a cena ja esta baixada) e depois o 'filtrar'.")
    filtr = a.filtrados or a.recorte.replace(".npz", "_filtrados.npz")
    F = np.load(filtr)
    f = int(F["subamostrar"])
    nomes = [str(s) for s in F["nomes"]]
    imgs = {nm: F[f"m{k}"] for k, nm in enumerate(nomes)}
    lon = subamostrar_grade(d["lon"].astype(np.float64), f)
    lat = subamostrar_grade(d["lat"].astype(np.float64), f)

    # --- referencia Sentinel-2 ---
    if a.s2_arquivos:
        assets = dict(zip(("B03", "B08", "SCL"), a.s2_arquivos)); s2_id = "arquivos informados"
    else:
        bbox = [float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())]
        data = str(d["data"])
        itens = buscar_s2(bbox, data, a.dias, a.max_nuvem)
        if a.s2_item:
            itens = [i for i in itens if i.id == a.s2_item]
        if not itens:
            raise SystemExit(f"Nenhuma cena Sentinel-2 com ate {a.max_nuvem}% de nuvem a {a.dias} dias "
                             f"de {data}. Tente --dias 10 ou --max-nuvem 80.")
        print("Cenas Sentinel-2 candidatas (menos nuvem primeiro):")
        for i in itens[:8]:
            print(f"   {str(i.datetime)[:10]}  nuvem {i.properties.get('eo:cloud_cover', 0):5.1f}%  {i.id}")
        lista = [(i.id, {k: i.assets[k].href for k in ("B03", "B08", "SCL") if k in i.assets})
                 for i in itens[:8]]
    if a.s2_arquivos:
        lista = [(s2_id, assets)]
    print("Lendo so a janela do recorte (B03, B08, SCL) e juntando cenas ate cobrir a area:")
    ref, valido, ndwi, usadas = referencia_mosaico(lista, lon, lat)
    print(f"Cobertura da referencia: {100 * valido.mean():.1f}% da area com "
          f"{len(usadas)} cena(s) Sentinel-2")
    if valido.mean() < 0.5:
        print("Aviso: menos da metade da area tem referencia valida; resultados pouco confiaveis.")

    # --- registro: mapa neutro = original suavizado (mediana 5x5 EM dB) + Otsu.
    #     Suavizar em dB (e nao em intensidade) evita que a terra, mais clara,
    #     "coma" a borda da agua, o que viraria um deslocamento falso. ---
    from scipy.ndimage import median_filter
    from skimage.filters import threshold_otsu
    db0 = median_filter(10 * np.log10(np.maximum(imgs["Original"], 1e-10)), 5)
    neutro = db0 < threshold_otsu(db0)
    if a.sem_registro:
        dy = dx = 0; iou0 = _iou(ref, neutro, valido)
    else:
        dy, dx, iou0 = estimar_deslocamento(ref, valido, neutro, raio=max(10, 40 // f))
    ref_r, val_r = deslocar(ref, dy, dx), deslocar(valido, dy, dx)
    borda = max(abs(dy), abs(dx)) + 2
    val_r[:borda] = val_r[-borda:] = False; val_r[:, :borda] = val_r[:, -borda:] = False
    print(f"Deslocamento radar -> optico: {dy:+d} linhas, {dx:+d} colunas "
          f"({abs(dy) * 10 * f} m, {abs(dx) * 10 * f} m); IoU do mapa neutro = {iou0:.3f}")
    faixa = faixa_margem(ref_r, a.margem) & val_r
    print(f"Agua na referencia: {100 * ref_r[val_r].mean():.1f}% dos pixels validos")

    # --- metricas por filtro ---
    linhas, mapas = [], {}
    for nm, img in imgs.items():
        mapa, lim = agua_otsu(img)
        mapas[nm] = mapa
        mt = metricas(mapa, ref_r, val_r); mm = metricas(mapa, ref_r, faixa)
        linhas.append(dict(metodo=nm, limiar_db=lim, **mt,
                           acuracia_margem=mm["acuracia"], f1_margem=mm["f1_agua"]))
    base = a.recorte.replace(".npz", f"_sub{f}" if f > 1 else "")
    with open(base + "_agua_metricas.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)

    print(f"\n{'metodo':20s} {'acur.':>7s} {'F1':>7s} {'IoU':>7s} {'kappa':>7s} {'acur.margem':>12s} {'F1 margem':>10s}")
    for r in linhas:
        print(f"{r['metodo']:20s} {r['acuracia']:7.3f} {r['f1_agua']:7.3f} {r['iou_agua']:7.3f} "
              f"{r['kappa']:7.3f} {r['acuracia_margem']:12.3f} {r['f1_margem']:10.3f}")

    # --- figura ---
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(mapas) + 1
    fig, ax = plt.subplots(1, n, figsize=(2.9 * n, 3.9))
    ax[0].imshow(np.where(val_r, ref_r, np.nan), cmap="Blues", vmin=0, vmax=1.3)
    ax[0].set_title("Referencia S2 (NDWI)")
    for k, (nm, mapa) in enumerate(mapas.items(), start=1):
        cor = np.zeros(mapa.shape + (3,)) + 0.92
        cor[mapa & ref_r] = (0.15, 0.35, 0.75)        # acerto agua
        cor[mapa & ~ref_r] = (0.85, 0.25, 0.2)        # falso positivo
        cor[~mapa & ref_r] = (0.95, 0.7, 0.1)         # falso negativo
        cor[~val_r] = (1, 1, 1)
        ax[k].imshow(cor); ax[k].set_title(f"{nm}\nF1 {linhas[k - 1]['f1_agua']:.3f}", fontsize=9, pad=4)
    for aa in ax:
        aa.set_xticks([]); aa.set_yticks([])
    fig.text(0.5, 0.01, "azul: agua correta   vermelho: agua falsa   laranja: agua perdida",
             ha="center", fontsize=9)
    plt.tight_layout(rect=(0, 0.06, 1, 0.97))
    plt.savefig(base + "_agua.png", dpi=120); plt.close()
    print(f"\nTabela: {os.path.abspath(base + '_agua_metricas.csv')}")
    print(f"Figura: {os.path.abspath(base + '_agua.png')}")


if __name__ == "__main__":
    main()
