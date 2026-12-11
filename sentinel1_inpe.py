# -*- coding: utf-8 -*-
"""
Sentinel-1 GRD do INPE (Brazil Data Cube / BIG) -> recorte calibrado -> filtros.

O catalogo STAC do INPE entrega cada cena como o pacote .SAFE original da
ESA compactado em zip (~1 GB, IW GRDH com VV e VH). Este script:

  buscar    lista as cenas IW de uma area e periodo
  preparar  baixa o zip (com retomada), le a banda VV direto do zip,
            localiza o ponto pedido pelos GCPs, recorta e calibra para sigma0
  filtrar   roda os filtros no recorte e calcula as metricas sem referencia
            (ENL em areas homogeneas e estatisticas da imagem-razao)

Exemplos
--------
  # 1) procurar cenas sobre a Lagoa da Pampulha (BH) no inverno de 2025
  python sentinel1_inpe.py buscar --bbox -44.03 -19.87 -43.95 -19.82 --datas 2025-06-01/2025-08-31

  # 2) baixar a cena escolhida e recortar 512 x 512 centrado no ponto
  python sentinel1_inpe.py preparar --item S1A_IW_GRDH_1SDV_2025..._XXXX --ponto -43.99 -19.85

  # 3) filtrar e gerar tabela + figura
  python sentinel1_inpe.py filtrar --recorte recorte_S1A_..._vv.npz

Requisitos: pip install pystac-client requests rasterio numpy scipy scikit-image matplotlib bm3d
e o arquivo sar_gd_nlm.py na mesma pasta.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

STAC_URL = "https://data.inpe.br/bdc/stac/v1/"
COLECAO = "sentinel-1-grd-bundle-1"
ENL_NOMINAL_IW_GRDH = 4.4   # valor de referencia da ESA para IW GRD alta resolucao


# ======================================================================
# 1. Busca
# ======================================================================

def buscar(bbox, datas, maximo=50):
    from pystac_client import Client
    cat = Client.open(STAC_URL)
    busca = cat.search(collections=[COLECAO], bbox=bbox, datetime=datas,
                       max_items=maximo)
    itens = []
    for it in busca.items():
        p = it.properties
        modo = p.get("operationalMode") or p.get("sar:instrument_mode")
        pols = p.get("polarisationChannels") or p.get("sar:polarizations")
        if modo is not None and "IW" not in str(modo):
            continue
        if pols is not None and "VV" not in str(pols):
            continue
        itens.append(it)
    return itens


def cmd_buscar(a):
    itens = buscar(a.bbox, a.datas, a.maximo)
    if not itens:
        print("Nenhuma cena IW com VV encontrada. Aumente o periodo ou a area.")
        return
    print(f"{len(itens)} cenas IW com VV:\n")
    print(f"{'data/hora (UTC)':20s} {'orbita':11s} id")
    for it in sorted(itens, key=lambda i: i.datetime):
        p = it.properties
        print(f"{str(it.datetime)[:19]:20s} {str(p.get('orbitDirection', '?')):11s} {it.id}")
    print("\nDica: prefira cenas da mesma orbita (ASCENDING ou DESCENDING) se for"
          " comparar datas; para o artigo, uma cena basta.")


# ======================================================================
# 2. Download
# ======================================================================

def url_do_item(item_id):
    from pystac_client import Client
    cat = Client.open(STAC_URL)
    it = cat.get_collection(COLECAO).get_item(item_id)
    if it is None:
        raise SystemExit(f"Item {item_id} nao encontrado na colecao {COLECAO}.")
    ativo = it.assets.get("asset") or next(
        a for a in it.assets.values() if (a.media_type or "").endswith("zip"))
    return ativo.href


def _zip_ok(caminho):
    try:
        with zipfile.ZipFile(caminho) as z:
            return any("/measurement/" in n for n in z.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def baixar(url, destino, bloco=8 * 1024 * 1024, tentativas=20):
    """Download com retomada automatica (HTTP Range).
    Se a conexao cair, tenta de novo sozinho a partir do ponto em que parou;
    se o programa for interrompido, basta rodar o mesmo comando outra vez."""
    import time
    import requests
    for tent in range(1, tentativas + 1):
        ja = os.path.getsize(destino) if os.path.exists(destino) else 0
        cab = {"Range": f"bytes={ja}-"} if ja else {}
        try:
            with requests.get(url, headers=cab, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416:                 # nada falta
                    break
                r.raise_for_status()
                retomou = r.status_code == 206
                if ja and not retomou:
                    print("  (servidor nao aceitou retomar; recomecando do zero)")
                total = int(r.headers.get("Content-Length", 0)) + (ja if retomou else 0)
                feito = ja if retomou else 0
                with open(destino, "ab" if retomou else "wb") as f:
                    for parte in r.iter_content(bloco):
                        f.write(parte)
                        feito += len(parte)
                        if total:
                            print(f"\r  {feito / 2**20:8.0f} / {total / 2**20:.0f} MB", end="", flush=True)
            print()
            if not total or feito >= total:
                break
        except (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError,
                requests.exceptions.Timeout) as e:
            print(f"\n  conexao caiu ({type(e).__name__}); tentativa {tent}/{tentativas}, retomando em 5 s...")
            time.sleep(5)
    else:
        raise SystemExit("Download nao terminou apos varias tentativas. Rode o mesmo comando mais tarde.")
    if not _zip_ok(destino):
        raise SystemExit(f"O arquivo {destino} esta incompleto ou corrompido. "
                         "Apague-o e rode o comando de novo.")
    return destino


# ======================================================================
# 3. Leitura, localizacao por GCP, recorte e calibracao
# ======================================================================

def _membros(zip_path, pol="vv"):
    with zipfile.ZipFile(zip_path) as z:
        nomes = z.namelist()
    tif = [n for n in nomes if "/measurement/" in n and f"-{pol}-" in n and n.endswith(".tiff")]
    cal = [n for n in nomes if "/annotation/calibration/calibration-" in n and f"-{pol}-" in n]
    if not tif:
        raise SystemExit(f"Banda {pol.upper()} nao encontrada no zip.")
    return tif[0], (cal[0] if cal else None)


def _gcp_inverso(gcps):
    """Interpoladores (lon, lat) -> (linha, coluna) e o inverso, a partir dos GCPs."""
    from scipy.interpolate import LinearNDInterpolator
    lon = np.array([g.x for g in gcps]); lat = np.array([g.y for g in gcps])
    lin = np.array([g.row for g in gcps]); col = np.array([g.col for g in gcps])
    geo2px = LinearNDInterpolator(np.c_[lon, lat], np.c_[lin, col])
    px2geo = LinearNDInterpolator(np.c_[lin, col], np.c_[lon, lat])
    return geo2px, px2geo


def _lut_sigma0(xml_bytes, linhas, colunas):
    """sigma0 = DN^2 / A^2, com A interpolado da LUT 'sigmaNought'."""
    from scipy.interpolate import RegularGridInterpolator
    raiz = ET.fromstring(xml_bytes)
    vets = raiz.findall(".//calibrationVector")
    L = np.array([int(v.find("line").text) for v in vets], dtype=float)
    P = np.array([float(x) for x in vets[0].find("pixel").text.split()])
    A = np.array([[float(x) for x in v.find("sigmaNought").text.split()] for v in vets])
    f = RegularGridInterpolator((L, P), A, bounds_error=False, fill_value=None)
    ll, cc = np.meshgrid(linhas, colunas, indexing="ij")
    return f(np.c_[ll.ravel(), cc.ravel()]).reshape(ll.shape)


def recortar(zip_path, lon, lat, tamanho=512, pol="vv", calibrar=True):
    import rasterio
    from rasterio.windows import Window
    tif, cal = _membros(zip_path, pol)
    with rasterio.open(f"/vsizip/{os.path.abspath(zip_path)}/{tif}") as src:
        gcps, _ = src.gcps
        if not gcps:
            raise SystemExit("A banda nao tem GCPs; nao consigo localizar o ponto.")
        geo2px, px2geo = _gcp_inverso(gcps)
        lin, col = np.asarray(geo2px([[lon, lat]]))[0]
        if not np.isfinite(lin):
            raise SystemExit("O ponto esta fora da cena. Confira lon/lat (lon vem primeiro).")
        r0 = int(round(lin)) - tamanho // 2
        c0 = int(round(col)) - tamanho // 2
        r0 = max(0, min(r0, src.height - tamanho))
        c0 = max(0, min(c0, src.width - tamanho))
        dn = src.read(1, window=Window(c0, r0, tamanho, tamanho)).astype(np.float64)

    intens = dn ** 2
    unidade = "DN^2"
    if calibrar and cal is not None:
        with zipfile.ZipFile(zip_path) as z:
            xmlb = z.read(cal)
        A = _lut_sigma0(xmlb, np.arange(r0, r0 + tamanho), np.arange(c0, c0 + tamanho))
        intens = intens / np.maximum(A, 1e-12) ** 2
        unidade = "sigma0 (linear)"

    cantos = px2geo(np.c_[[r0, r0, r0 + tamanho, r0 + tamanho],
                          [c0, c0 + tamanho, c0, c0 + tamanho]])
    # lon/lat de cada pixel do recorte (usado no mapa de agua com Sentinel-2)
    ll, cc = np.meshgrid(np.arange(r0, r0 + tamanho), np.arange(c0, c0 + tamanho), indexing="ij")
    geo = np.asarray(px2geo(np.c_[ll.ravel(), cc.ravel()])).reshape(tamanho, tamanho, 2)
    return intens, dict(linha0=r0, coluna0=c0, tamanho=tamanho, unidade=unidade,
                        pol=pol.upper(), cantos_lonlat=np.asarray(cantos).tolist(),
                        zeros=float(np.mean(dn == 0)),
                        lon=geo[..., 0].astype(np.float32), lat=geo[..., 1].astype(np.float32))


# ======================================================================
# 4. ENL
# ======================================================================

def enl_blocos(img, bloco=32, n_top=25):
    """ENL em blocos nao sobrepostos; os blocos mais homogeneos estimam o L.
    Retorna (estimativa, lista de (linha, coluna) dos blocos usados)."""
    m, n = img.shape
    reg = []
    for i in range(0, m - bloco + 1, bloco):
        for j in range(0, n - bloco + 1, bloco):
            b = img[i:i + bloco, j:j + bloco]
            if np.any(b <= 0):
                continue
            reg.append((b.mean() ** 2 / max(b.var(), 1e-30), i, j))
    reg.sort(reverse=True)
    top = reg[:n_top]
    return float(np.median([r[0] for r in top])), [(r[1], r[2]) for r in top]


def cmd_preparar(a):
    if a.zip:
        zip_path = a.zip
        nome = os.path.basename(zip_path).replace(".zip", "")
    else:
        if not a.item:
            raise SystemExit("Informe --item (id da busca) ou --zip (arquivo ja baixado).")
        nome = a.item
        zip_path = os.path.join(a.pasta, nome + ".zip")
        os.makedirs(a.pasta, exist_ok=True)
        if os.path.exists(zip_path) and _zip_ok(zip_path):
            print(f"Cena ja baixada: {zip_path}")
        else:
            print(f"Baixando {nome} (~1-2 GB; retoma sozinho se a conexao cair)...")
            baixar(url_do_item(a.item), zip_path)

    intens, meta = recortar(zip_path, a.ponto[0], a.ponto[1], a.tamanho,
                            a.pol, calibrar=not a.sem_calibracao)
    if meta["zeros"] > 0.01:
        print(f"Aviso: {100 * meta['zeros']:.1f}% de pixels zerados (borda da cena)."
              " Mova o ponto para dentro da faixa imageada.")
    L_est, _ = enl_blocos(intens)
    saida = f"recorte_{nome}_{a.pol}.npz"
    data = re.search(r"_(\d{8})T\d{6}_", nome)
    np.savez_compressed(saida, intensidade=intens, enl_estimado=L_est, nome=nome,
                        data=(data.group(1) if data else ""),
                        **{k: np.asarray(v) for k, v in meta.items()})
    salvar_previa(intens, saida.replace(".npz", ".png"), f"{meta['pol']} ({meta['unidade']})")
    print(f"Recorte salvo em {saida} ({meta['tamanho']} x {meta['tamanho']}, {meta['unidade']}).")
    print(f"Cantos (lon, lat): {np.round(meta['cantos_lonlat'], 4).tolist()}")
    print(f"ENL estimado nos blocos mais homogeneos: {L_est:.2f}"
          f" (referencia ESA para IW GRDH: {ENL_NOMINAL_IW_GRDH})")


def salvar_previa(img, caminho, titulo):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    db = 10 * np.log10(np.maximum(img, 1e-10))
    v0, v1 = np.percentile(db, [2, 98])
    plt.figure(figsize=(6, 6)); plt.imshow(db, cmap="gray", vmin=v0, vmax=v1)
    plt.title(titulo + " em dB"); plt.axis("off"); plt.tight_layout()
    plt.savefig(caminho, dpi=110); plt.close()


# ======================================================================
# 5. Filtragem e metricas sem referencia
# ======================================================================

def cmd_filtrar(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.restoration import denoise_nl_means
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sar_gd_nlm import sar_gd_nlm, lee_filter, log_transform, from_log, ratio_stats
    from sar_graph import gr_sar

    d = np.load(a.recorte)
    y = d["intensidade"].astype(np.float64)
    y = np.where(y > 0, y, np.min(y[y > 0]))       # evita log(0) na borda
    f = max(1, int(a.subamostrar))
    if f > 1:
        # media de blocos f x f: reduz a correlacao espacial do speckle da GRD
        m, n = (y.shape[0] // f) * f, (y.shape[1] // f) * f
        y = y[:m, :n].reshape(m // f, f, n // f, f).mean(axis=(1, 3))
        L_est = enl_blocos(y, 16)[0]
        print(f"Subamostrado {f}x{f}: {y.shape[0]} x {y.shape[1]} pixels, ENL reestimado {L_est:.2f}"
              f" (antes {float(d['enl_estimado']):.2f}; sem correlacao seria ~{f * f * float(d['enl_estimado']):.1f})")
    else:
        L_est = float(d["enl_estimado"])
    L = float(a.enl) if a.enl else L_est
    print(f"Usando L = {L:.2f}")
    sufixo = f"_sub{f}" if f > 1 else ""

    # escala para ~0-255 (os filtros log e o NLM do skimage gostam de faixa fixa;
    # o metodo proposto e invariante a escala)
    esc = 100.0 / np.median(y)
    ys = y * esc
    z, sig = log_transform(ys, L)

    metodos = {}
    metodos["Lee 7x7"] = lee_filter(ys, L, 7)
    zn = z / 20.0
    metodos["NLM-log"] = from_log(20.0 * denoise_nl_means(
        zn, h=0.8 * sig / 20.0, sigma=sig / 20.0, patch_size=5,
        patch_distance=6, fast_mode=True))
    try:
        import bm3d
        metodos["BM3D-log"] = from_log(bm3d.bm3d(z, sig))
    except ImportError:
        print("bm3d nao instalado; pulando BM3D-log (pip install bm3d).")
    for alpha in (0.5, 1.0):
        metodos[f"NLM Renyi a={alpha}"] = sar_gd_nlm(
            ys, L, alpha=alpha, h=alpha * a.h0, patch_radius=2,
            search_radius=6, n_iter=2)[-1]
    if not a.sem_grafo:
        print("Rodando a versao em grafo (alguns minutos em 512 x 512)...")
        metodos["Grafo Renyi-Gamma"] = gr_sar(
            ys, L, alpha=0.5, h0=a.h0_grafo, lam=a.lam, pilot=metodos["NLM Renyi a=0.5"])

    # areas homogeneas: as passadas pelo usuario ou os blocos mais homogeneos
    if a.janela:
        areas = [(slice(r0, r1), slice(c0, c1)) for r0, c0, r1, c1 in a.janela]
    else:
        _, blocos = enl_blocos(ys, 32, 5)
        areas = [(slice(i, i + 32), slice(j, j + 32)) for i, j in blocos]

    linhas = []
    for nome, x in metodos.items():
        x = np.maximum(x, 1e-10)
        enls = [x[s].mean() ** 2 / max(x[s].var(), 1e-30) for s in areas]
        rm, rv = ratio_stats(ys, x)
        media_rel = float(np.mean([x[s].mean() / ys[s].mean() for s in areas]))
        linhas.append(dict(metodo=nome, enl=float(np.mean(enls)), razao_media=rm,
                           razao_var=rv, media_area_rel=media_rel))
    with open(a.recorte.replace(".npz", f"{sufixo}_metricas.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)

    print(f"\n{'metodo':18s} {'ENL':>8s} {'razao media':>12s} {'razao var':>10s} {'media/orig':>11s}")
    print(f"{'(ideal)':18s} {'alto':>8s} {1.0:12.3f} {1 / L:10.3f} {1.0:11.3f}")
    for r in linhas:
        print(f"{r['metodo']:18s} {r['enl']:8.1f} {r['razao_media']:12.3f} "
              f"{r['razao_var']:10.3f} {r['media_area_rel']:11.3f}")

    # figura: original + filtrados (dB) e imagens-razao
    db = lambda im: 10 * np.log10(np.maximum(im, 1e-10))
    v0, v1 = np.percentile(db(ys), [2, 98])
    n = len(metodos) + 1
    fig, ax = plt.subplots(2, n, figsize=(3.1 * n, 6.4))
    ax[0, 0].imshow(db(ys), cmap="gray", vmin=v0, vmax=v1); ax[0, 0].set_title("Original")
    ax[1, 0].axis("off")
    for k, (nome, x) in enumerate(metodos.items(), start=1):
        ax[0, k].imshow(db(x), cmap="gray", vmin=v0, vmax=v1); ax[0, k].set_title(nome)
        ax[1, k].imshow(ys / np.maximum(x, 1e-10), cmap="gray", vmin=0, vmax=2.5)
        ax[1, k].set_title("razão")
    for aa in ax.ravel():
        aa.set_xticks([]); aa.set_yticks([])
    for s in areas[:5]:
        ax[0, 0].add_patch(plt.Rectangle((s[1].start, s[0].start), s[1].stop - s[1].start,
                                         s[0].stop - s[0].start, fill=False, ec="yellow", lw=1))
    plt.tight_layout()
    fig_path = a.recorte.replace(".npz", f"{sufixo}_filtros.png")
    plt.savefig(fig_path, dpi=120); plt.close()
    np.savez_compressed(a.recorte.replace(".npz", f"{sufixo}_filtrados.npz"),
                        subamostrar=f, L=L, nomes=np.array(["Original"] + list(metodos)),
                        **{f"m{k}": v for k, v in enumerate([y] + [x / esc for x in metodos.values()])})
    print(f"\nFigura: {os.path.abspath(fig_path)}")
    print("        (retangulos amarelos = areas usadas no ENL)")


# ======================================================================

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)

    b = sp.add_parser("buscar", help="lista cenas IW de uma area/periodo")
    b.add_argument("--bbox", nargs=4, type=float, required=True,
                   metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    b.add_argument("--datas", required=True, help="ex.: 2025-06-01/2025-08-31")
    b.add_argument("--maximo", type=int, default=50)
    b.set_defaults(f=cmd_buscar)

    r = sp.add_parser("preparar", help="baixa a cena e gera o recorte calibrado")
    r.add_argument("--item", help="id da cena (saida do buscar)")
    r.add_argument("--zip", help="zip SAFE ja baixado (pula o download)")
    r.add_argument("--ponto", nargs=2, type=float, required=True, metavar=("LON", "LAT"))
    r.add_argument("--tamanho", type=int, default=512)
    r.add_argument("--pol", default="vv", choices=["vv", "vh"])
    r.add_argument("--pasta", default="cenas")
    r.add_argument("--sem-calibracao", action="store_true", help="usa DN^2 em vez de sigma0")
    r.set_defaults(f=cmd_preparar)

    f = sp.add_parser("filtrar", help="roda os filtros e as metricas no recorte")
    f.add_argument("--recorte", required=True)
    f.add_argument("--enl", type=float, help="forca o L (senao usa o estimado)")
    f.add_argument("--h0", type=float, default=2.0, help="h = alpha * h0")
    f.add_argument("--h0-grafo", type=float, default=0.25, help="h0 dos pesos do grafo")
    f.add_argument("--lam", type=float, default=100.0, help="peso da regularizacao no grafo")
    f.add_argument("--sem-grafo", action="store_true", help="pula a versao em grafo")
    f.add_argument("--subamostrar", type=int, default=1,
                   help="media de blocos N x N antes de filtrar (2 reduz a correlacao do speckle)")
    f.add_argument("--janela", nargs=4, type=int, action="append", metavar=("L0", "C0", "L1", "C1"),
                   help="area homogenea para o ENL (linhas/colunas do recorte ja subamostrado);"
                        " pode repetir, ex.: uma na agua e outra na terra")
    f.set_defaults(f=cmd_filtrar)

    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
