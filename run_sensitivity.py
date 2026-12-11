# -*- coding: utf-8 -*-
"""Parameter sensitivity, per-variant h sweeps, L misestimation, convergence, runtime and
correlated speckle.  usage: python run_sensitivity.py --part sens|fair|conv|corr"""
import argparse, csv, json, os, sys, time
import numpy as np
from scipy.ndimage import uniform_filter, convolve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import despeckle as D
from testimages import load, speckle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)
IMGS = ["phantom", "cameraman"]
L0 = 4


def writer(path, fields):
    new = not os.path.exists(path)
    fh = open(path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    return fh, w


def metrics(x, y, xh):
    rm, rv = D.ratio_stats(y, xh)
    return dict(psnr=D.psnr_amp(x, xh), ssim=D.ssim_amp(x, xh), ratio_mean=rm, ratio_var=rv)


def part_sens():
    fh, w = writer(os.path.join(OUT, "sens.csv"),
                   ["image", "param", "value", "psnr", "ssim", "ratio_mean", "ratio_var", "time_s"])
    for img in IMGS:
        x = load(img) ** 2
        y = speckle(x, L0, np.random.default_rng(7))
        base = dict(sim="renyi", agg="graph", alpha=0.5, h0_pilot=2.0, h0_graph=0.25, lam0=100.0,
                    patch_radius=2, search_radius=6)
        grid = [("lam0", v) for v in [1, 3, 10, 30, 100, 300, 1000]] + \
               [("h0_graph", v) for v in [0.05, 0.1, 0.25, 0.5, 1.0]] + \
               [("alpha", v) for v in [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]] + \
               [("h0_pilot", v) for v in [0.5, 1.0, 2.0, 4.0, 8.0]] + \
               [("patch_radius", v) for v in [1, 2, 3]] + \
               [("search_radius", v) for v in [3, 6, 9]] + \
               [("normalize", v) for v in [0, 1]]
        for name, v in grid:
            kw = dict(base); kw[name] = (bool(v) if name == "normalize" else v)
            t0 = time.time(); xh = D.pipeline(y, L0, **kw); dt = time.time() - t0
            r = dict(image=img, param=name, value=v, time_s=dt, **metrics(x, y, xh))
            w.writerow(r); fh.flush(); print(r, flush=True)
        # L misestimation: proposed vs homomorphic baselines
        for f in [0.5, 0.75, 1.0, 1.5, 2.0]:
            La = L0 * f
            for lab, fn in [("F", lambda: D.pipeline(y, La, **base)),
                            ("C", lambda: D.pipeline(y, La, **{**base, "agg": "mean"})),
                            ("BM3D-log", lambda: D.bm3d_log(y, La)),
                            ("NLM-log", lambda: D.nlm_log_skimage(y, La))]:
                t0 = time.time(); xh = fn(); dt = time.time() - t0
                r = dict(image=img, param=f"Lmis_{lab}", value=f, time_s=dt, **metrics(x, y, xh))
                w.writerow(r); fh.flush(); print(r, flush=True)
    fh.close()


def part_fair():
    """Best achievable result of each ablation variant over its own smoothing parameter."""
    fh, w = writer(os.path.join(OUT, "fair.csv"),
                   ["image", "variant", "h", "psnr", "ssim", "ratio_mean", "ratio_var"])
    for img in IMGS:
        x = load(img) ** 2
        y = speckle(x, L0, np.random.default_rng(7))
        for sim, lab in [("euclid_int", "A"), ("euclid_log", "B"), ("renyi", "C")]:
            for h in [0.5, 1.0, 2.0, 4.0, 8.0]:
                xh = D.pipeline(y, L0, sim=sim, agg="mean", h0_pilot=h)
                r = dict(image=img, variant=lab, h=h, **metrics(x, y, xh)); w.writerow(r); fh.flush(); print(r)
        for sim, lab in [("euclid_int", "D"), ("euclid_log", "E"), ("renyi", "F")]:
            pil = D.nlm(y, L0, sim, 0.5, 2.0)
            for h in [0.05, 0.1, 0.25, 0.5, 1.0]:
                xh = D.pipeline(y, L0, sim=sim, agg="graph", h0_graph=h, pilot=pil)
                r = dict(image=img, variant=lab, h=h, **metrics(x, y, xh)); w.writerow(r); fh.flush(); print(r)
    fh.close()


def part_conv():
    res = {}
    for img in IMGS:
        x = load(img) ** 2
        for L in [1, 4, 16]:
            y = speckle(x, L, np.random.default_rng(7))
            hist = []
            D.pipeline(y, L, history=hist)
            res[f"{img}_L{L}"] = hist
            print(img, L, [(h["it"], round(h["E"], 2), h.get("cg")) for h in hist])
    # runtime vs size (cameraman crops), L = 4
    big = load("cameraman")
    from skimage import data
    full = np.maximum(data.camera().astype(float), 1.0)
    times = []
    for n in [128, 256, 512]:
        x = (full if n == 512 else (big if n == 256 else big[64:192, 64:192])) ** 2
        y = speckle(x, 4, np.random.default_rng(1))
        t0 = time.time(); pil = D.nlm(y, 4, "renyi", 0.5, 2.0); tp = time.time() - t0
        t0 = time.time(); D.pipeline(y, 4, pilot=pil); tg = time.time() - t0
        t0 = time.time(); D.bm3d_log(y, 4); tb = time.time() - t0
        t0 = time.time(); D.ppb(y, 4, n_iter=4, T=10.0); tq = time.time() - t0
        times.append(dict(n=n, pilot=tp, graph=tg, bm3d=tb, ppb=tq))
        print(times[-1], flush=True)
    res["runtime"] = times
    json.dump(res, open(os.path.join(OUT, "conv.json"), "w"), indent=1)


def correlated_speckle(x, L, rng, kernel):
    """L looks, each |h * c|^2 with c white circular complex Gaussian: spatially
    correlated speckle with unit mean (GRD-like)."""
    acc = np.zeros_like(x)
    k = kernel / np.sqrt(np.sum(kernel ** 2))
    for _ in range(L):
        c = (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)) / np.sqrt(2)
        cr = convolve(c.real, k, mode="wrap") + 1j * convolve(c.imag, k, mode="wrap")
        acc += np.abs(cr) ** 2
    return x * acc / L


def enl_blocks(img, b=16, top=25):
    m, n = img.shape; v = []
    for i in range(0, m - b + 1, b):
        for j in range(0, n - b + 1, b):
            q = img[i:i + b, j:j + b]; v.append(q.mean() ** 2 / q.var())
    v.sort(reverse=True); return float(np.median(v[:top]))


def down2(a):
    return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean(axis=(1, 3))


def part_corr():
    fh, w = writer(os.path.join(OUT, "corr.csv"),
                   ["image", "setting", "method", "L_used", "psnr", "ssim", "ratio_mean", "ratio_var"])
    hk = np.outer(np.hanning(5)[1:-1], np.hanning(5)[1:-1])   # 3x3 smooth kernel
    flat = np.full((512, 512), 100.0)
    rng = np.random.default_rng(3)
    yflat = correlated_speckle(flat, 4, rng, hk)
    info = dict(enl_full=enl_blocks(yflat), enl_down2=enl_blocks(down2(yflat)))
    print("ENL on flat field:", info)
    json.dump(info, open(os.path.join(OUT, "corr_enl.json"), "w"))
    for img in IMGS:
        x = load(img) ** 2                                   # 256 x 256
        from skimage.transform import resize
        x512 = resize(x, (512, 512), order=1)
        y512 = correlated_speckle(x512, 4, np.random.default_rng(11), hk)
        settings = {"full": (y512, x512), "down2": (down2(y512), down2(x512))}
        for st, (y, xr) in settings.items():
            Le = enl_blocks(y)
            for lab, fn in [("F", lambda: D.pipeline(y, Le)),
                            ("C", lambda: D.pipeline(y, Le, agg="mean")),
                            ("B", lambda: D.pipeline(y, Le, sim="euclid_log", agg="mean")),
                            ("BM3D-log", lambda: D.bm3d_log(y, Le)),
                            ("NLM-log", lambda: D.nlm_log_skimage(y, Le))]:
                xh = fn()
                r = dict(image=img, setting=st, method=lab, L_used=Le, **metrics(xr, y, xh))
                w.writerow(r); fh.flush(); print(r, flush=True)
    fh.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--part", required=True)
    a = p.parse_args()
    dict(sens=part_sens, fair=part_fair, conv=part_conv, corr=part_corr)[a.part]()
