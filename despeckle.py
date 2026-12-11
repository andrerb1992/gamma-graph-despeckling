# -*- coding: utf-8 -*-
"""
Modular non-local despeckling: similarity measure x aggregation.

Notation (as in the paper)
--------------------------
  y   observed intensity, y = x * n,  n ~ Gamma(L, 1/L)   (L = number of looks)
  p   pilot estimate of x
  W   graph weight matrix, G = diag(W 1) degree matrix,
  𝓛   = G - W  combinatorial graph Laplacian (never written "L" in code comments)

Similarity measures (per-pixel dissimilarity d between two pilot values,
summed over the patch; weight w = exp(-sum_patch d / h)).  All three are put
on the same scale so that they coincide to second order around r = a/b = 1:

  'renyi'      D_alpha(a||b) / alpha,   D_alpha = L/(1-alpha) log(alpha r^(alpha-1) + (1-alpha) r^alpha)
               (symmetrised for the graph);  D_alpha / alpha = (L/2) (log r)^2 + O(|log r|^3)
  'euclid_log' (L/2) (log a - log b)^2                       (homomorphic NLM similarity)
  'euclid_int' (L/2) (a - b)^2 / m^2,  m = global mean of p  (NLM on intensity; not scale invariant)

Because every measure is divided by its own second-order coefficient, the same
h0 means the same selectivity for small contrasts, and differences between the
measures come only from how they treat large contrasts.

Aggregations
  'mean'        iterative NLM: x_i = sum_j w_ij y_j / sum_j w_ij (2 stages)
  'graph'       argmin_u  L sum_i (u_i + y_i e^{-u_i}) + (lambda/2) u^T 𝓛 u   (Gamma likelihood, log domain)
  'graph_l2log' argmin_u  (1/(2 psi1(L))) sum_i (u_i - z_i)^2 + (lambda/2) u^T 𝓛 u,
                z = log y - (psi(L) - log L)      (Gaussian data term in the log domain)
"""
from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import digamma, polygamma

EPS = 1e-10


# ----------------------------------------------------------------------
# dissimilarities
# ----------------------------------------------------------------------

def renyi_gamma(a, b, L, alpha):
    r = np.maximum(a, EPS) / np.maximum(b, EPS)
    if abs(alpha - 1.0) < 1e-6:
        return L * (r - 1.0 - np.log(r))
    arg = alpha * r ** (alpha - 1.0) + (1.0 - alpha) * r ** alpha
    return np.maximum(L / (1.0 - alpha) * np.log(np.maximum(arg, EPS)), 0.0)


def make_dissim(kind, L, alpha=0.5, mean_level=1.0, symmetric=False):
    """Return f(a, b) -> per-pixel dissimilarity, scaled to (L/2)(log r)^2 at 2nd order."""
    if kind == "renyi":
        def f(a, b):
            d = renyi_gamma(a, b, L, alpha)
            if symmetric:
                d = 0.5 * (d + renyi_gamma(b, a, L, alpha))
            return d / alpha
        return f
    if kind == "euclid_log":
        def f(a, b):
            t = np.log(np.maximum(a, EPS)) - np.log(np.maximum(b, EPS))
            return 0.5 * L * t * t
        return f
    if kind == "euclid_int":
        m2 = float(mean_level) ** 2
        def f(a, b):
            t = a - b
            return 0.5 * L * t * t / m2
        return f
    raise ValueError(kind)


# ----------------------------------------------------------------------
# iterative NLM (weighted mean aggregation)
# ----------------------------------------------------------------------

def nlm_stage(y, pilot, dissim, h, patch_radius=2, search_radius=6):
    m, n = y.shape
    t = search_radius
    ypad = np.pad(y, t, mode="reflect")
    ppad = np.pad(pilot, t, mode="reflect")
    ps = 2 * patch_radius + 1
    num = np.zeros_like(y); den = np.zeros_like(y); wmax = np.zeros_like(y)
    for di in range(-t, t + 1):
        for dj in range(-t, t + 1):
            if di == 0 and dj == 0:
                continue
            pS = ppad[t + di:t + di + m, t + dj:t + dj + n]
            yS = ypad[t + di:t + di + m, t + dj:t + dj + n]
            dp = uniform_filter(dissim(pilot, pS), size=ps, mode="reflect") * ps * ps
            w = np.exp(-dp / h)
            num += w * yS; den += w
            np.maximum(wmax, w, out=wmax)
    wmax = np.where(wmax > 0, wmax, 1.0)
    return (num + wmax * y) / (den + wmax)


def nlm(y, L, sim="renyi", alpha=0.5, h0=2.0, patch_radius=2, search_radius=6, n_iter=2,
        pilot0=None):
    y = np.asarray(y, float)
    pilot = uniform_filter(y, 2 * patch_radius + 1, mode="reflect") if pilot0 is None else pilot0
    d = make_dissim(sim, L, alpha, mean_level=np.mean(y))
    for _ in range(n_iter):
        pilot = nlm_stage(y, pilot, d, h0, patch_radius, search_radius)
    return pilot


# ----------------------------------------------------------------------
# graph built by image shifts (half of the offsets -> undirected graph)
# ----------------------------------------------------------------------

class ShiftGraph:
    def __init__(self, pilot, dissim, h, patch_radius=2, search_radius=6, normalize=True):
        m, n = pilot.shape
        self.shape = (m, n)
        t = search_radius
        ps = 2 * patch_radius + 1
        self.offs, self.W, self.sl = [], [], []
        for di in range(0, t + 1):
            for dj in range(-t, t + 1):
                if di == 0 and dj <= 0:
                    continue
                i1, i2 = 0, m - di
                j1, j2 = max(0, -dj), min(n, n - dj)
                a = pilot[i1:i2, j1:j2]
                b = pilot[i1 + di:i2 + di, j1 + dj:j2 + dj]
                dp = uniform_filter(dissim(a, b), size=ps, mode="nearest") * ps * ps
                self.offs.append((di, dj))
                self.sl.append(((slice(i1, i2), slice(j1, j2)),
                                (slice(i1 + di, i2 + di), slice(j1 + dj, j2 + dj))))
                self.W.append(np.exp(-dp / h))
        if normalize:
            self._normalize()
        self.deg = self._degree()

    def _normalize(self):
        mx = np.full(self.shape, 1e-300)
        for (s0, s1), w in zip(self.sl, self.W):
            np.maximum(mx[s0], w, out=mx[s0])
            np.maximum(mx[s1], w, out=mx[s1])
        for k, ((s0, s1), w) in enumerate(zip(self.sl, self.W)):
            self.W[k] = np.minimum(1.0, w / np.minimum(mx[s0], mx[s1]))

    def _degree(self):
        g = np.zeros(self.shape)
        for (s0, s1), w in zip(self.sl, self.W):
            g[s0] += w; g[s1] += w
        return g

    def lap(self, u):
        """(𝓛 u)_i = sum_j w_ij (u_i - u_j),  𝓛 = G - W."""
        out = self.deg * u
        for (s0, s1), w in zip(self.sl, self.W):
            out[s0] -= w * u[s1]
            out[s1] -= w * u[s0]
        return out

    def n_edges_eff(self):
        return float(sum(w.sum() for w in self.W))


# ----------------------------------------------------------------------
# graph-regularised estimators
# ----------------------------------------------------------------------

def graph_gamma(y, L, G, lam0=100.0, u0=None, n_newton=15, tol=1e-5, cg_tol=1e-6,
                cg_maxiter=300, history=None):
    """Newton-CG on E(u) = L sum(u + y e^-u) + (lam/2) u^T 𝓛 u, lam = lam0 L / mean degree."""
    y = np.maximum(np.asarray(y, float), EPS)
    lam = lam0 * L / np.mean(G.deg)
    shp, N = y.shape, y.size
    u = np.log(np.maximum(u0, EPS)) if u0 is not None else np.log(y)

    def energy(u):
        return L * np.sum(u + y * np.exp(-u)) + 0.5 * lam * np.sum(u * G.lap(u))
    E = energy(u)
    if history is not None:
        history.append(dict(it=0, E=E, cg=0, t=0.0))
    t0 = time.time(); ncg = 0
    for it in range(n_newton):
        eu = y * np.exp(-u)
        grad = L * (1.0 - eu) + lam * G.lap(u)
        hd = L * eu
        A = LinearOperator((N, N), dtype=float,
                           matvec=lambda v: (hd * v.reshape(shp) + lam * G.lap(v.reshape(shp))).ravel())
        M = LinearOperator((N, N), dtype=float,
                           matvec=lambda v: v / (hd.ravel() + lam * G.deg.ravel()))
        cnt = [0]
        def cb(_):
            cnt[0] += 1
        delta, _ = cg(A, -grad.ravel(), M=M, rtol=cg_tol, maxiter=cg_maxiter, callback=cb)
        ncg += cnt[0]
        delta = delta.reshape(shp)
        step, dec = 1.0, np.sum(grad * delta)
        while True:
            un = np.clip(u + step * delta, -50, 50)
            En = energy(un)
            if En <= E + 1e-4 * step * dec or step < 1e-4:
                break
            step *= 0.5
        rel = abs(E - En) / abs(E)
        u, E = un, En
        if history is not None:
            history.append(dict(it=it + 1, E=E, cg=cnt[0], t=time.time() - t0,
                                gnorm=float(np.linalg.norm(grad))))
        if rel < tol:
            break
    return np.exp(u)


def graph_l2log(y, L, G, lam0=100.0, u0=None):
    """Gaussian data term in the log domain (homomorphic graph regulariser)."""
    y = np.maximum(np.asarray(y, float), EPS)
    z = np.log(y) - (digamma(L) - np.log(L))
    c = 1.0 / polygamma(1, L)                       # inverse variance of log-speckle
    lam = lam0 * L / np.mean(G.deg)
    shp, N = y.shape, y.size
    A = LinearOperator((N, N), dtype=float,
                       matvec=lambda v: (c * v.reshape(shp) + lam * G.lap(v.reshape(shp))).ravel())
    M = LinearOperator((N, N), dtype=float, matvec=lambda v: v / (c + lam * G.deg.ravel()))
    x0 = np.log(np.maximum(u0, EPS)).ravel() if u0 is not None else z.ravel()
    u, _ = cg(A, (c * z).ravel(), x0=x0, M=M, rtol=1e-8, maxiter=2000)
    return np.exp(u.reshape(shp))


# ----------------------------------------------------------------------
# full pipelines
# ----------------------------------------------------------------------

def pipeline(y, L, sim="renyi", agg="graph", alpha=0.5, h0_pilot=2.0, h0_graph=0.25,
             lam0=100.0, patch_radius=2, search_radius=6, n_iter=2, normalize=True,
             pilot=None, return_pilot=False, history=None):
    """sim in {'renyi','euclid_log','euclid_int'}; agg in {'mean','graph','graph_l2log'}.

    The pilot is always the 2-stage NLM with the SAME similarity, so swapping the
    similarity swaps it everywhere in the pipeline."""
    y = np.asarray(y, float)
    if pilot is None:
        pilot = nlm(y, L, sim, alpha, h0_pilot, patch_radius, search_radius, n_iter)
    if agg == "mean":
        return (pilot, pilot) if return_pilot else pilot
    d = make_dissim(sim, L, alpha, mean_level=np.mean(pilot), symmetric=True)
    G = ShiftGraph(pilot, d, h0_graph, patch_radius, search_radius, normalize)
    if agg == "graph":
        x = graph_gamma(y, L, G, lam0, u0=pilot, history=history)
    elif agg == "graph_l2log":
        x = graph_l2log(y, L, G, lam0, u0=pilot)
    else:
        raise ValueError(agg)
    return (x, pilot) if return_pilot else x


# ----------------------------------------------------------------------
# baselines
# ----------------------------------------------------------------------

def lee(y, L, size=7):
    mean = uniform_filter(y, size); mean2 = uniform_filter(y * y, size)
    var = np.maximum(mean2 - mean ** 2, 0)
    cu2 = 1.0 / L; ci2 = var / np.maximum(mean ** 2, EPS)
    k = np.clip((ci2 - cu2) / np.maximum(ci2 * (1 + cu2), EPS), 0, 1)
    return mean + k * (y - mean)


def log_transform(y, L):
    z = np.log(np.maximum(y, EPS))
    return z - (digamma(L) - np.log(L)), float(np.sqrt(polygamma(1, L)))


def nlm_log_skimage(y, L, patch_radius=2, search_radius=6, hfac=0.8):
    from skimage.restoration import denoise_nl_means
    z, s = log_transform(y, L)
    sc = 20.0
    return np.exp(sc * denoise_nl_means(z / sc, h=hfac * s / sc, sigma=s / sc,
                                        patch_size=2 * patch_radius + 1,
                                        patch_distance=search_radius, fast_mode=True))


def bm3d_log(y, L):
    import bm3d
    z, s = log_transform(y, L)
    return np.exp(bm3d.bm3d(z, s))


def ppb(y, L, n_iter=4, h=None, T=0.2, patch_radius=3, search_radius=10, alpha_q=0.92):
    """PPB filter (Deledalle, Denis & Tupin, 2009), intensity version, our implementation.

    weights: exp( - sum_patch [ (2L-1)/h * log( (y1+y2)/(2 sqrt(y1 y2)) )
                                + (L/T) * (p1-p2)^2/(p1 p2) ] )
    h: alpha_q quantile of the patch similarity under pure speckle (computed by simulation).
    The first iteration uses only the data term (non-iterative PPB)."""
    y = np.asarray(y, float)
    m, n = y.shape
    t = search_radius; ps = 2 * patch_radius + 1
    if h is None:
        rng = np.random.default_rng(0)
        a = rng.gamma(L, 1.0 / L, (64, 64)); b = rng.gamma(L, 1.0 / L, (64, 64))
        s = (2 * L - 1) * np.log((a + b) / (2 * np.sqrt(a * b)))
        sp = uniform_filter(s, ps)[ps:-ps, ps:-ps] * ps * ps
        h = float(np.quantile(sp, alpha_q))
    ypad = np.pad(y, t, mode="reflect")
    est = y.copy()
    for it in range(n_iter):
        epad = np.pad(est, t, mode="reflect")
        num = np.zeros_like(y); den = np.zeros_like(y)
        for di in range(-t, t + 1):
            for dj in range(-t, t + 1):
                yS = ypad[t + di:t + di + m, t + dj:t + dj + n]
                s = (2 * L - 1) / h * np.log((y + yS) / (2 * np.sqrt(np.maximum(y * yS, EPS))))
                if it > 0:
                    eS = epad[t + di:t + di + m, t + dj:t + dj + n]
                    s = s + (L / T) * (est - eS) ** 2 / np.maximum(est * eS, EPS)
                w = np.exp(-uniform_filter(s, ps, mode="reflect") * ps * ps)
                num += w * yS; den += w
        est = num / den
    return est


# ----------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------

def psnr_amp(x_true, x_hat, peak=255.0):
    a = np.sqrt(np.maximum(x_true, 0)); b = np.sqrt(np.maximum(x_hat, 0))
    return 10 * np.log10(peak ** 2 / np.mean((a - b) ** 2))


def ssim_amp(x_true, x_hat, peak=255.0):
    from skimage.metrics import structural_similarity
    return structural_similarity(np.sqrt(np.maximum(x_true, 0)), np.sqrt(np.maximum(x_hat, 0)),
                                 data_range=peak)


def ratio_stats(y, x_hat):
    r = y / np.maximum(x_hat, EPS)
    return float(r.mean()), float(r.var())


def enl(region):
    return float(region.mean() ** 2 / max(region.var(), 1e-30))


def mean_bias(x_true, x_hat, mask=None):
    """relative bias of the mean intensity, in %."""
    if mask is None:
        return float(100 * (x_hat.mean() / x_true.mean() - 1))
    return float(100 * (x_hat[mask].mean() / x_true[mask].mean() - 1))
