# -*- coding: utf-8 -*-
"""Escolha automatica de lambda pelo principio da discrepancia: ajusta lambda0 ate a
variancia da imagem-razao ficar igual a 1/L (a media ja e 1 pela Proposicao 2).
Tambem testa o peso adaptativo a textura (kappa).

uso: python run_auto_lambda.py --out ../results/auto.csv
"""
import argparse, csv, os, sys, time
import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import despeckle as D
from testimages import load, speckle, IMAGES


def solve(y, L, G, lam0, u0, beta=1.0):
    """graph_gamma com peso de dados beta_i (beta=1: modelo padrao)."""
    if np.isscalar(beta) and beta == 1.0:
        return D.graph_gamma(y, L, G, lam0, u0=u0)
    # termo de dados L*beta_i: equivalente a usar L_i = L*beta_i no termo de dados
    from scipy.sparse.linalg import LinearOperator, cg
    y = np.maximum(y, D.EPS); lam = lam0 * L / np.mean(G.deg); Lb = L * beta
    shp, N = y.shape, y.size; u = np.log(np.maximum(u0, D.EPS))
    E = lambda u: np.sum(Lb * (u + y * np.exp(-u))) + 0.5 * lam * np.sum(u * G.lap(u))
    Ec = E(u)
    for _ in range(15):
        eu = y * np.exp(-u); g = Lb * (1 - eu) + lam * G.lap(u); hd = Lb * eu
        A = LinearOperator((N, N), dtype=float, matvec=lambda v: (hd * v.reshape(shp) + lam * G.lap(v.reshape(shp))).ravel())
        M = LinearOperator((N, N), dtype=float, matvec=lambda v: v / (hd.ravel() + lam * G.deg.ravel()))
        d, _ = cg(A, -g.ravel(), M=M, rtol=1e-6, maxiter=300); d = d.reshape(shp)
        t, dec = 1.0, np.sum(g * d)
        while True:
            un = u + t * d; En = E(un)
            if En <= Ec + 1e-4 * t * dec or t < 1e-4:
                break
            t *= 0.5
        rel = abs(Ec - En) / abs(Ec); u, Ec = un, En
        if rel < 1e-5:
            break
    return np.exp(u)


def auto_lambda(y, L, G, pilot, lo=1.0, hi=3000.0, iters=9, beta=1.0):
    """Bissecao em log(lambda0) para var(y/x) = 1/L. Retorna (x, lambda0, n_avaliacoes)."""
    target = 1.0 / L
    a, b = np.log(lo), np.log(hi)
    u0 = pilot; best = None
    for k in range(iters):
        m = 0.5 * (a + b)
        x = solve(y, L, G, float(np.exp(m)), u0, beta)
        v = np.var(y / x)
        if best is None or abs(v - target) < abs(best[2] - target):
            best = (x, float(np.exp(m)), v)
        if v < target:
            a = m          # pouca suavizacao: aumentar lambda
        else:
            b = m
        u0 = x
    return best[0], best[1], iters


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True)
    p.add_argument("--images", nargs="+", default=IMAGES)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    a = p.parse_args()
    fields = ["image", "L", "seed", "method", "lam0", "psnr", "ssim", "ratio_mean", "ratio_var", "time_s"]
    new = not os.path.exists(a.out)
    fh = open(a.out, "a", newline=""); w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    for im in a.images:
        x = load(im) ** 2
        for L in [1, 4, 16]:
            for seed in a.seeds:
                y = speckle(x, L, np.random.default_rng(1000 * seed + L))   # mesmas realizacoes do run_synthetic
                t0 = time.time()
                pil = D.nlm(y, L, "renyi", 0.5, 2.0)
                d = D.make_dissim("renyi", L, 0.5, symmetric=True)
                G = D.ShiftGraph(pil, d, 0.25)
                tb = time.time() - t0
                res = {}
                t1 = time.time(); res["F (lambda0=100)"] = (D.graph_gamma(y, L, G, 100.0, u0=pil), 100.0, time.time() - t1 + tb)
                t1 = time.time(); xa, la, _ = auto_lambda(y, L, G, pil); res["F-auto"] = (xa, la, time.time() - t1 + tb)
                c2 = uniform_filter(pil ** 2, 7) - uniform_filter(pil, 7) ** 2
                c2 = np.maximum(c2, 0) / np.maximum(uniform_filter(pil, 7) ** 2, 1e-12)
                for kap in [1.0, 4.0]:
                    beta = 1.0 + kap * c2
                    t1 = time.time(); res[f"F-tex (kappa={kap:g})"] = (solve(y, L, G, 100.0, pil, beta), 100.0, time.time() - t1 + tb)
                    t1 = time.time(); xa, la, _ = auto_lambda(y, L, G, pil, beta=beta)
                    res[f"F-auto-tex (kappa={kap:g})"] = (xa, la, time.time() - t1 + tb)
                for nm, (xh, lam0, dt) in res.items():
                    rm, rv = D.ratio_stats(y, xh)
                    r = dict(image=im, L=L, seed=seed, method=nm, lam0=lam0, psnr=D.psnr_amp(x, xh),
                             ssim=D.ssim_amp(x, xh), ratio_mean=rm, ratio_var=rv, time_s=dt)
                    w.writerow(r); fh.flush()
                    print(f"{im:10s} L={L:2d} {nm:24s} lam0={lam0:8.1f} PSNR {r['psnr']:6.2f} SSIM {r['ssim']:.3f} "
                          f"ratio {rm:.3f}/{rv * L:.2f}/L", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
