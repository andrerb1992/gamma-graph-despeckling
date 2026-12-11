# -*- coding: utf-8 -*-
"""Synthetic / standard-image experiment: baselines + ablation (similarity x aggregation).

usage: python run_synthetic.py --images phantom cameraman --out ../results/synth_part1.csv
Resumable: rows already in the CSV are skipped.
"""
import argparse, csv, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import despeckle as D
from testimages import load, speckle, IMAGES

# (label, kind, kwargs)
METHODS = [
    ("Lee",            "lee",   {}),
    ("NLM-log (skimage)", "nlmlog", {}),
    ("BM3D-log",       "bm3d",  {}),
    ("PPB",            "ppb",   {}),
    ("A: NLM, Eucl.-int",   "pipe", dict(sim="euclid_int", agg="mean")),
    ("B: NLM, Eucl.-log",   "pipe", dict(sim="euclid_log", agg="mean")),
    ("C: NLM, Renyi-Gamma", "pipe", dict(sim="renyi", agg="mean")),
    ("D: Graph, Eucl.-int",   "pipe", dict(sim="euclid_int", agg="graph")),
    ("E: Graph, Eucl.-log",   "pipe", dict(sim="euclid_log", agg="graph")),
    ("F: Graph, Renyi-Gamma", "pipe", dict(sim="renyi", agg="graph")),
    ("G: Graph-L2log, Renyi-Gamma", "pipe", dict(sim="renyi", agg="graph_l2log")),
    ("F1: Graph, KL (alpha=1)", "pipe", dict(sim="renyi", agg="graph", alpha=1.0)),
]
LOOKS = [1, 4, 16]
SEEDS = [0, 1, 2]

# homogeneous regions of the phantom (for ENL and mean bias)
PH_REG = {"water": (slice(80, 195), slice(5, 58)), "background": (slice(126, 146), slice(150, 250))}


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", nargs="+", default=IMAGES)
    p.add_argument("--out", required=True)
    p.add_argument("--save-examples", default="../results/examples")
    a = p.parse_args()
    os.makedirs(a.save_examples, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fh:
            for r in csv.DictReader(fh):
                done.add((r["image"], int(r["L"]), int(r["seed"]), r["method"]))
    fields = ["image", "L", "seed", "method", "psnr", "ssim", "ratio_mean", "ratio_var",
              "bias_pct", "enl_water", "enl_bg", "bias_water_pct", "bias_bg_pct", "time_s"]
    new = not os.path.exists(a.out)
    fh = open(a.out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    for img in a.images:
        x = load(img) ** 2
        for L in LOOKS:
            for seed in SEEDS:
                rng = np.random.default_rng(1000 * seed + L)
                y = speckle(x, L, rng)
                ex = {}
                for label, kind, kw in METHODS:
                    if (img, L, seed, label) in done:
                        continue
                    t0 = time.time()
                    xh = np.maximum(run(kind, y, L, kw), 1e-10)
                    dt = time.time() - t0
                    rm, rv = D.ratio_stats(y, xh)
                    row = dict(image=img, L=L, seed=seed, method=label,
                               psnr=D.psnr_amp(x, xh), ssim=D.ssim_amp(x, xh),
                               ratio_mean=rm, ratio_var=rv, bias_pct=D.mean_bias(x, xh), time_s=dt)
                    if img == "phantom":
                        for k, s in PH_REG.items():
                            key = "bg" if k == "background" else k
                            row[f"enl_{key}"] = D.enl(xh[s])
                            row[f"bias_{key}_pct"] = float(100 * (xh[s].mean() / x[s].mean() - 1))
                    w.writerow(row); fh.flush()
                    print(f"{img:10s} L={L:2d} s={seed} {label:30s} PSNR {row['psnr']:6.2f} "
                          f"SSIM {row['ssim']:.3f} ratio {rm:.3f}/{rv:.3f} {dt:5.1f}s", flush=True)
                    if seed == 0:
                        ex[label] = xh.astype(np.float32)
                if seed == 0 and ex:
                    np.savez_compressed(os.path.join(a.save_examples, f"{img}_L{L}.npz"),
                                        clean=x.astype(np.float32), noisy=y.astype(np.float32),
                                        names=np.array(list(ex)), **{f"m{k}": v for k, v in enumerate(ex.values())})
    fh.close()


if __name__ == "__main__":
    main()
