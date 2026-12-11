# -*- coding: utf-8 -*-
"""Speckle espacialmente correlacionado (tipo GRD): imagens 512x512, L=4 looks, cada look
|k * c|^2 com nucleo de Hanning 3x3 (correlacao moderada) ou 5x5 (forte). Cada metodo e
aplicado na resolucao original e apos media de blocos 2x2, com L = ENL medido num campo
homogeneo com o mesmo speckle (equivalente a conhecer o ENL nominal do produto).

uso: python run_corr.py --images phantom cameraman --out ../results/corr_ext_p1.csv
"""
import argparse, csv, os, sys, time
import numpy as np
from scipy.ndimage import convolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import despeckle as D
from skimage import data, color
from testimages import phantom

METHODS = [("Lee", "lee", {}), ("NLM-log (skimage)", "nlmlog", {}), ("BM3D-log", "bm3d", {}),
           ("PPB", "ppb", {}),
           ("B: NLM, Eucl.-log", "pipe", dict(sim="euclid_log", agg="mean")),
           ("C: NLM, Renyi-Gamma", "pipe", dict(sim="renyi", agg="mean")),
           ("E: Graph, Eucl.-log", "pipe", dict(sim="euclid_log", agg="graph")),
           ("F: Graph, Renyi-Gamma", "pipe", dict(sim="renyi", agg="graph")),
           ("G: Graph-L2log, Renyi-Gamma", "pipe", dict(sim="renyi", agg="graph_l2log"))]


def run(kind, y, L, kw):
    if kind == "lee":
        return D.lee(y, L, 7)
    if kind == "nlmlog":
        return D.nlm_log_skimage(y, L)
    if kind == "bm3d":
        return D.bm3d_log(y, L)
    if kind == "ppb":
        return D.ppb(y, L, n_iter=4, T=10.0)
    return D.pipeline(y, L, **kw)


def load512(name):
    if name == "phantom":
        a = np.kron(phantom(256), np.ones((2, 2)))
    elif name == "cameraman":
        a = data.camera().astype(float)
    elif name == "astronaut":
        a = 255 * color.rgb2gray(data.astronaut())
    elif name == "moon":
        a = data.moon().astype(float)
    elif name == "grass":
        a = data.grass().astype(float)
    return np.maximum(a, 1.0)


def kernel(size):
    h = np.hanning(size + 2)[1:-1]
    k = np.outer(h, h)
    return k / np.sqrt(np.sum(k ** 2))


def corr_speckle(shape, L, k, rng):
    acc = np.zeros(shape)
    for _ in range(L):
        c = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
        acc += np.abs(convolve(c.real, k, mode="wrap") + 1j * convolve(c.imag, k, mode="wrap")) ** 2
    return acc / L


def down2(a):
    return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean(axis=(1, 3))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", nargs="+", default=["phantom", "cameraman", "astronaut", "moon", "grass"])
    p.add_argument("--kernels", nargs="+", type=int, default=[3, 5])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    # ENL efetivo por campo homogeneo (grande), para cada nucleo e resolucao
    enl = {}
    for ks in a.kernels:
        n = corr_speckle((1024, 1024), 4, kernel(ks), np.random.default_rng(99))
        enl[(ks, "full")] = float(n.mean() ** 2 / n.var())
        n2 = down2(n)
        enl[(ks, "down2")] = float(n2.mean() ** 2 / n2.var())
    print("ENL efetivo:", enl, flush=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fh:
            for r in csv.DictReader(fh):
                done.add((r["image"], int(r["kernel"]), int(r["seed"]), r["setting"], r["method"]))
    fields = ["image", "kernel", "seed", "setting", "L_used", "method", "psnr", "ssim", "ratio_mean", "ratio_var", "time_s"]
    new = not os.path.exists(a.out)
    fh = open(a.out, "a", newline=""); w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    for im in a.images:
        x = load512(im) ** 2
        for ks in a.kernels:
            for seed in a.seeds:
                y = x * corr_speckle(x.shape, 4, kernel(ks), np.random.default_rng(100 * seed + ks))
                for st, (yy, xx) in {"full": (y, x), "down2": (down2(y), down2(x))}.items():
                    Lu = enl[(ks, st)]
                    for lab, kind, kw in METHODS:
                        if (im, ks, seed, st, lab) in done:
                            continue
                        t0 = time.time(); xh = np.maximum(run(kind, yy, Lu, kw), 1e-10); dt = time.time() - t0
                        rm, rv = D.ratio_stats(yy, xh)
                        r = dict(image=im, kernel=ks, seed=seed, setting=st, L_used=Lu, method=lab,
                                 psnr=D.psnr_amp(xx, xh), ssim=D.ssim_amp(xx, xh), ratio_mean=rm, ratio_var=rv, time_s=dt)
                        w.writerow(r); fh.flush()
                        print(f"{im:9s} k={ks} s={seed} {st:5s} {lab:28s} PSNR {r['psnr']:6.2f} SSIM {r['ssim']:.3f} "
                              f"ratio {rm:.3f}/{rv:.3f} {dt:5.1f}s", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
