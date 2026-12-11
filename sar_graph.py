# -*- coding: utf-8 -*-
"""
GR-SAR: regularizacao em grafo com pesos de Renyi-Gamma e verossimilhanca Gamma.

Extensao do GR2-NLM (A. R. de Brito) ao speckle multiplicativo.

Energia (dominio log, u = log x):

    E(u) = L * sum_i ( u_i + y_i * exp(-u_i) )  +  (lambda/2) * sum_{i,j} w_ij (u_i - u_j)^2

  * 1o termo: menos log-verossimilhanca Gamma(L, media x) por pixel
    (o mesmo termo de dados do modelo de Aubert-Aujol, escrito em log, onde
    ele e convexo);
  * 2o termo: suavidade no grafo cujos pesos w_ij vem da divergencia de
    Renyi entre Gammas dos pilotos (os mesmos pesos do SAR-GD-NLM).

E(u) e estritamente convexa -> minimo unico, obtido por Newton com
gradiente conjugado sem montar matriz (o grafo e aplicado por
deslocamentos na janela de busca).

Propriedade: numa regiao de grafo conexo e lambda grande, o minimo tende a
u = log(media aritmetica de y) -> preserva a media da intensidade (sem o
vies dos filtros homomorficos, que tendem a media geometrica).

Variante L2 (comparacao, analogo direto do GR2-NLM gaussiano):
    (I + lambda * L_sym) x = y  no dominio da intensidade.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.sparse.linalg import LinearOperator, cg

from sar_gd_nlm import renyi_gamma, sar_gd_nlm


# ----------------------------------------------------------------------
# Grafo por deslocamentos (so metade dos deslocamentos: grafo simetrico)
# ----------------------------------------------------------------------

class GrafoDeslocamentos:
    def __init__(self, pilot, L, alpha, h, patch_radius=2, search_radius=6, normalizar=True):
        m, n = pilot.shape
        self.shape = (m, n)
        t = search_radius
        psize = 2 * patch_radius + 1
        self.offs, self.W = [], []
        for di in range(0, t + 1):
            for dj in range(-t, t + 1):
                if di == 0 and dj <= 0:
                    continue                      # metade: (di,dj) e (-di,-dj) sao a mesma aresta
                # validos: i+di < m, 0 <= j+dj < n
                i1, i2 = 0, m - di
                j1, j2 = max(0, -dj), min(n, n - dj)
                a = pilot[i1:i2, j1:j2]
                b = pilot[i1 + di:i2 + di, j1 + dj:j2 + dj]
                d = renyi_gamma(a, b, L, alpha)
                # simetriza a divergencia (Renyi nao e simetrica)
                d = 0.5 * (d + renyi_gamma(b, a, L, alpha))
                dp = uniform_filter(d, size=psize, mode="nearest") * psize ** 2
                w = np.zeros((m, n))
                w[i1:i2, j1:j2] = np.exp(-dp / h)
                self.offs.append((di, dj)); self.W.append(w)
        if normalizar:
            self._normalizar()
        self.grau = self._grau()

    def _normalizar(self):
        """Garante que nenhum pixel fique isolado: divide cada peso pelo menor
        dos 'melhores pesos' dos dois pixels da aresta e limita a 1. Assim o
        vizinho mais parecido de cada pixel recebe peso 1 (a mesma ideia do
        peso do pixel central no NLM), e a seletividade relativa do h e mantida."""
        m, n = self.shape
        mx = np.full((m, n), 1e-300)
        for (di, dj), w in zip(self.offs, self.W):
            i1, i2 = 0, m - di
            j1, j2 = max(0, -dj), min(n, n - dj)
            mx = np.maximum(mx, w)
            mx[i1 + di:i2 + di, j1 + dj:j2 + dj] = np.maximum(
                mx[i1 + di:i2 + di, j1 + dj:j2 + dj], w[i1:i2, j1:j2])
        for k, ((di, dj), w) in enumerate(zip(self.offs, self.W)):
            i1, i2 = 0, m - di
            j1, j2 = max(0, -dj), min(n, n - dj)
            den = np.minimum(mx[i1:i2, j1:j2], mx[i1 + di:i2 + di, j1 + dj:j2 + dj])
            wn = np.zeros_like(w)
            wn[i1:i2, j1:j2] = np.minimum(1.0, w[i1:i2, j1:j2] / den)
            self.W[k] = wn

    def _grau(self):
        m, n = self.shape
        g = np.zeros((m, n))
        for (di, dj), w in zip(self.offs, self.W):
            g += w
            # contribuicao para o vizinho (i+di, j+dj)
            i1, i2 = 0, m - di
            j1, j2 = max(0, -dj), min(n, n - dj)
            g[i1 + di:i2 + di, j1 + dj:j2 + dj] += w[i1:i2, j1:j2]
        return g

    def laplaciano(self, u):
        """(L u)_i = sum_j w_ij (u_i - u_j), L = D - W (combinatorio)."""
        m, n = self.shape
        out = self.grau * u
        for (di, dj), w in zip(self.offs, self.W):
            i1, i2 = 0, m - di
            j1, j2 = max(0, -dj), min(n, n - dj)
            ws = w[i1:i2, j1:j2]
            out[i1:i2, j1:j2] -= ws * u[i1 + di:i2 + di, j1 + dj:j2 + dj]
            out[i1 + di:i2 + di, j1 + dj:j2 + dj] -= ws * u[i1:i2, j1:j2]
        return out

    def media_ponderada(self, y):
        """D^-1 W y (um passo de difusao) -- para checagem."""
        return y - self.laplaciano(y) / np.maximum(self.grau, 1e-12)


# ----------------------------------------------------------------------
# Solucao da energia Gamma + grafo (Newton + CG)
# ----------------------------------------------------------------------

def peso_textura(pilot, kappa, janela=7):
    """beta_i >= 1: confianca extra no dado onde o piloto e heterogeneo.
    c2 = coef. de variacao ao quadrado do piloto numa janela (textura da
    refletividade, ja sem a maior parte do speckle)."""
    if kappa <= 0:
        return 1.0
    m = uniform_filter(pilot, janela)
    v = uniform_filter(pilot ** 2, janela) - m ** 2
    c2 = np.maximum(v, 0) / np.maximum(m ** 2, 1e-12)
    return 1.0 + kappa * c2


def gr_sar(y, L, alpha=0.5, h0=2.0, lam=1.0, patch_radius=2, search_radius=6,
           n_newton=15, tol=1e-5, pilot=None, verbose=False, kappa=0.0,
           h0_piloto=2.0, normalizar=True):
    """Retorna a estimativa da refletividade x (intensidade).

    h0 define os pesos do GRAFO (valores baixos, ~0.25, funcionaram melhor);
    h0_piloto define o NLM que gera o piloto (~2.0), como no experimento.

    lam e expresso relativo ao grau medio do grafo: lambda_efetivo = lam * L / grau_medio,
    para ficar comparavel entre imagens, L e alpha.
    """
    y = np.asarray(y, dtype=np.float64)
    y = np.maximum(y, 1e-10 * np.mean(y))
    if pilot is None:
        pilot = sar_gd_nlm(y, L, alpha, alpha * h0_piloto, patch_radius, search_radius, 2)[-1]
    G = GrafoDeslocamentos(pilot, L, alpha, alpha * h0, patch_radius, search_radius, normalizar)
    lam_ef = lam * L / np.mean(G.grau)

    beta = peso_textura(pilot, kappa)         # 1 = sem adaptacao
    Lb = L * beta
    u = np.log(pilot)                          # inicializacao no piloto
    shp = y.shape
    N = y.size
    def energia(u):
        return np.sum(Lb * (u + y * np.exp(-u))) + 0.5 * lam_ef * np.sum(u * G.laplaciano(u))
    E = energia(u)
    for it in range(n_newton):
        eu = y * np.exp(-u)
        grad = Lb * (1.0 - eu) + lam_ef * G.laplaciano(u)
        hdiag = Lb * eu
        A = LinearOperator((N, N), dtype=np.float64,
                           matvec=lambda v: (hdiag * v.reshape(shp) +
                                             lam_ef * G.laplaciano(v.reshape(shp))).ravel())
        M = LinearOperator((N, N), dtype=np.float64,
                           matvec=lambda v: v / (hdiag.ravel() + lam_ef * G.grau.ravel()))
        delta, _ = cg(A, -grad.ravel(), M=M, rtol=1e-6, maxiter=300)
        delta = delta.reshape(shp)
        # busca linear (Armijo) para garantir descida
        passo, dec = 1.0, np.sum(grad * delta)
        while True:
            un = np.clip(u + passo * delta, -50, 50)
            En = energia(un)
            if En <= E + 1e-4 * passo * dec or passo < 1e-4:
                break
            passo *= 0.5
        rel = abs(E - En) / abs(E)
        u, E = un, En
        if verbose:
            print(f"  newton {it}: E={E:.6e} passo={passo:.3g} rel={rel:.2e}")
        if rel < tol:
            break
    return np.exp(u)


def gr_sar_l2(y, L, alpha=0.5, h0=2.0, lam=1.0, patch_radius=2, search_radius=6,
              pilot=None, h0_piloto=2.0):
    """Variante L2 em intensidade (analogo direto do GR2-NLM): (I + lam L_sym) x = y."""
    y = np.asarray(y, dtype=np.float64)
    if pilot is None:
        pilot = sar_gd_nlm(y, L, alpha, alpha * h0_piloto, patch_radius, search_radius, 2)[-1]
    G = GrafoDeslocamentos(pilot, L, alpha, alpha * h0, patch_radius, search_radius)
    dm12 = 1.0 / np.sqrt(np.maximum(G.grau, 1e-12))
    shp, N = y.shape, y.size
    def Lsym(v):   # D^-1/2 (D - W) D^-1/2 v
        return dm12 * G.laplaciano(dm12 * v)
    A = LinearOperator((N, N), dtype=np.float64,
                       matvec=lambda v: (v.reshape(shp) + lam * Lsym(v.reshape(shp))).ravel())
    x, _ = cg(A, y.ravel(), x0=pilot.ravel(), rtol=1e-6, maxiter=500)
    return x.reshape(shp)
