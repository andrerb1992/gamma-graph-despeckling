# -*- coding: utf-8 -*-
"""
Ablation on the real Sentinel-1 crops (Furnas reservoir) -- run locally, where the
INPE catalogue is reachable.

  python run_real_ablation.py --recorte recorte_<ID>_vv.npz [--s2-arquivos B03 B08 SCL]

Same preprocessing as the SBSR paper (2x2 block mean, L = ENL re-estimated, scale to
median 100).  Writes <recorte>_sub<N>_ablation.csv with ENL, ratio-image statistics and
water-map metrics (F1, kappa, margin accuracy) for every method, and
<recorte>_sub2_ablation.npz with all filtered images (for the figures).
"""
import argparse, csv, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import despeckle as D
from run_synthetic import METHODS, run
from sentinel1_inpe import enl_blocos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recorte", required=True)
    p.add_argument("--s2-arquivos", nargs=3, metavar=("B03", "B08", "SCL"))
    p.add_argument("--dias", type=int, default=5)
    p.add_argument("--margem", type=int, default=3)
    p.add_argument("--sem-agua", action="store_true", help="only ENL/ratio, no Sentinel-2")
    p.add_argument("--subamostrar", type=int, default=2,
                   help="media de blocos N x N antes de filtrar (2 = como no SBSR; 1 = resolucao original)")
    a = p.parse_args()

    d = np.load(a.recorte)
    y = d["intensidade"].astype(float)
    y = np.where(y > 0, y, np.min(y[y > 0]))
    f = max(1, a.subamostrar)
    if f > 1:
        m, n = (y.shape[0] // f) * f, (y.shape[1] // f) * f
        y = y[:m, :n].reshape(m // f, f, n // f, f).mean(axis=(1, 3))
    L = enl_blocos(y, 16 if f > 1 else 32)[0]
    esc = 100.0 / np.median(y)
    ys = y * esc
    print(f"L (ENL after 2x2) = {L:.2f}")
    _, blocos = enl_blocos(ys, 32, 5)
    areas = [(slice(i, i + 32), slice(j, j + 32)) for i, j in blocos]

    imgs, rows = {"No filter": ys}, []
    for label, kind, kw in METHODS:
        t0 = time.time()
        xh = np.maximum(run(kind, ys, L, kw), 1e-10)
        dt = time.time() - t0
        imgs[label] = xh
        rm, rv = D.ratio_stats(ys, xh)
        rows.append(dict(method=label, L=L, enl=float(np.mean([D.enl(xh[s]) for s in areas])),
                         ratio_mean=rm, ratio_var=rv, time_s=dt))
        print(f"{label:30s} ENL {rows[-1]['enl']:8.1f} ratio {rm:.3f}/{rv:.3f}  {dt:.1f}s", flush=True)

    if not a.sem_agua:
        from scipy.ndimage import median_filter
        from skimage.filters import threshold_otsu
        from mapa_agua import (buscar_s2, referencia_mosaico, subamostrar_grade, agua_otsu,
                               deslocar, estimar_deslocamento, metricas, faixa_margem)
        lon = subamostrar_grade(d["lon"].astype(float), f)
        lat = subamostrar_grade(d["lat"].astype(float), f)
        if a.s2_arquivos:
            lista = [("arquivos", dict(zip(("B03", "B08", "SCL"), a.s2_arquivos)))]
        else:
            bbox = [float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())]
            itens = buscar_s2(bbox, str(d["data"]), a.dias, 60)
            lista = [(i.id, {k: i.assets[k].href for k in ("B03", "B08", "SCL")}) for i in itens[:8]]
        ref, val, _, _ = referencia_mosaico(lista, lon, lat)
        db0 = median_filter(10 * np.log10(ys), 5)
        dy, dx, _ = estimar_deslocamento(ref, val, db0 < threshold_otsu(db0), raio=max(10, 40 // f))
        print(f"Deslocamento radar -> optico: {dy:+d} linhas, {dx:+d} colunas ({abs(dy) * 10 * f} m, {abs(dx) * 10 * f} m)")
        ref, val = deslocar(ref, dy, dx), deslocar(val, dy, dx)
        b = max(abs(dy), abs(dx)) + 2
        val[:b] = val[-b:] = False; val[:, :b] = val[:, -b:] = False
        faixa = faixa_margem(ref, a.margem * (2 // f if f < 2 else 1)) & val
        np.savez_compressed(a.recorte.replace(".npz", f"_sub{f}_referencia_s2.npz"), ref=ref, valido=val,
                            faixa=faixa, dy=dy, dx=dx)
        rows.insert(0, dict(method="No filter", L=L))
        for r in rows:
            mapa, _ = agua_otsu(imgs[r["method"]])
            mt, mm = metricas(mapa, ref, val), metricas(mapa, ref, faixa)
            r.update(f1=mt["f1_agua"], kappa=mt["kappa"], acc_margin=mm["acuracia"])
        orig = metricas(agua_otsu(ys)[0], ref, val)
        print(f"No filter: F1 {orig['f1_agua']:.3f} kappa {orig['kappa']:.3f}")
        for r in rows:
            print(f"{r['method']:30s} F1 {r['f1']:.3f} kappa {r['kappa']:.3f} acc_m {r['acc_margin']:.3f}")

    base = a.recorte.replace(".npz", f"_sub{f}_ablation")
    with open(base + ".csv", "w", newline="") as fh:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    np.savez_compressed(base + ".npz", L=L, names=np.array(list(imgs)),
                        **{f"m{k}": v.astype(np.float32) for k, v in enumerate(imgs.values())})
    print("Saved", base + ".csv", base + ".npz")


if __name__ == "__main__":
    main()
