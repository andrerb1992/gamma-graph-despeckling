# -*- coding: utf-8 -*-
"""
SAR-GD-NLM: Non-Local Means com divergencia de Renyi entre distribuicoes
Gamma, para reducao de speckle em imagens SAR de intensidade.

Adaptacao do GD-NLM / GR2-NLM (A. R. de Brito) ao modelo multiplicativo
do speckle.

Modelo
------
Intensidade SAR com L looks:  y = x * n,  n ~ Gamma(L, 1/L)  (media 1).
Logo, dado o valor verdadeiro x, y ~ Gamma(forma L, media x).

Divergencia de Renyi de ordem alpha entre Gamma(L, media mu1) e
Gamma(L, media mu2), com r = mu1 / mu2 (formula fechada, conferida por
integracao numerica em check_div.py):

    D_alpha = L / (1 - alpha) * log( alpha * r^(alpha-1) + (1 - alpha) * r^alpha )

    alpha -> 1 : D_KL = L * (r - 1 - log r)
    alpha = 1/2: D = 2L * log( (sqrt(r) + 1/sqrt(r)) / 2 )   (Bhattacharyya)

Propriedades uteis para SAR:
  * depende apenas da RAZAO r = mu1/mu2 -> invariante a escala, coerente
    com o ruido multiplicativo (o mesmo contraste relativo pesa igual em
    regioes escuras e brilhantes);
  * a dependencia em L e linear, entao o h pode ser escolhido uma vez
    em "unidades de look".

Metodo (iterativo, 2 ou mais estagios, no espirito do GD-NLM de dois
estagios e do PPB):
  1. piloto inicial mu^0: media local (boxcar) em janela do tamanho do patch;
  2. para cada deslocamento dentro da janela de busca, calcula D_alpha
     pixel a pixel entre os pilotos e soma dentro do patch (Renyi e
     aditiva para pixels independentes);
  3. w_ij = exp(-D_patch / h);  x_i = sum_j w_ij y_j / sum_j w_ij
     (media ponderada das intensidades = estimador de MV da media Gamma);
  4. o resultado vira o novo piloto; repete-se o passo 2-3.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.special import digamma, polygamma


# ----------------------------------------------------------------------
# Divergencia de Renyi entre Gammas com a mesma forma L
# ----------------------------------------------------------------------

def renyi_gamma(mu1, mu2, L: float, alpha: float, eps: float = 1e-10):
    """D_alpha(Gamma(L, mu1) || Gamma(L, mu2)), vetorizado."""
    r = np.maximum(mu1, eps) / np.maximum(mu2, eps)
    if abs(alpha - 1.0) < 1e-6:
        return L * (r - 1.0 - np.log(r))
    if alpha > 1.0:
        # para alpha > 1 a integral so converge se alpha/mu1+(1-alpha)/mu2 > 0
        arg = alpha * r ** (alpha - 1.0) + (1.0 - alpha) * r ** alpha
        arg = np.maximum(arg, eps)
        return np.maximum(L / (1.0 - alpha) * np.log(arg), 0.0)
    arg = alpha * r ** (alpha - 1.0) + (1.0 - alpha) * r ** alpha
    return np.maximum(L / (1.0 - alpha) * np.log(arg), 0.0)


# ----------------------------------------------------------------------
# Um estagio de NLM com pesos de Renyi-Gamma
# ----------------------------------------------------------------------

def _nlm_stage(y, pilot, L, alpha, h, patch_radius, search_radius):
    m, n = y.shape
    t = search_radius
    ypad = np.pad(y, t, mode="reflect")
    ppad = np.pad(pilot, t, mode="reflect")
    psize = (2 * patch_radius + 1)

    num = np.zeros_like(y)
    den = np.zeros_like(y)
    wmax = np.zeros_like(y)

    for di in range(-t, t + 1):
        for dj in range(-t, t + 1):
            if di == 0 and dj == 0:
                continue
            p_shift = ppad[t + di:t + di + m, t + dj:t + dj + n]
            y_shift = ypad[t + di:t + di + m, t + dj:t + dj + n]
            d = renyi_gamma(pilot, p_shift, L, alpha)
            # soma no patch = media no patch * numero de pixels
            dpatch = uniform_filter(d, size=psize, mode="reflect") * psize ** 2
            w = np.exp(-dpatch / h)
            num += w * y_shift
            den += w
            wmax = np.maximum(wmax, w)

    # peso do pixel central = maior peso encontrado (convencao do NLM)
    wmax = np.where(wmax > 0, wmax, 1.0)
    num += wmax * y
    den += wmax
    return num / den


def sar_gd_nlm(y, L, alpha=0.5, h=None, patch_radius=2, search_radius=6,
               n_iter=2):
    """Filtro proposto. `y` e a imagem de intensidade (nao em dB).

    h: se None, usa h = 0.6 * (2f+1)^2 * L * E[D] aproximado; na pratica
    o h e calibrado em imagem simulada e mantido fixo para todas as outras.
    Retorna a lista de estimativas por iteracao (a ultima e a final).
    """
    y = np.asarray(y, dtype=np.float64)
    if h is None:
        h = 0.35 * (2 * patch_radius + 1) ** 2
    pilot = uniform_filter(y, size=2 * patch_radius + 1, mode="reflect")
    outs = []
    for _ in range(n_iter):
        est = _nlm_stage(y, pilot, L, alpha, h, patch_radius, search_radius)
        outs.append(est)
        pilot = est
    return outs


# ----------------------------------------------------------------------
# Baselines classicos
# ----------------------------------------------------------------------

def lee_filter(y, L, size=7):
    """Filtro de Lee (1980) para intensidade com L looks."""
    mean = uniform_filter(y, size)
    mean2 = uniform_filter(y * y, size)
    var = np.maximum(mean2 - mean ** 2, 0)
    cu2 = 1.0 / L
    ci2 = var / np.maximum(mean ** 2, 1e-10)
    k = np.clip((ci2 - cu2) / np.maximum(ci2 * (1 + cu2), 1e-10), 0, 1)
    return mean + k * (y - mean)


def boxcar(y, size=7):
    return uniform_filter(y, size)


def log_transform(y, L):
    """Transformacao homomorfica: log com correcao de vies e desvio do ruido."""
    z = np.log(np.maximum(y, 1e-10))
    bias = digamma(L) - np.log(L)          # E[log n]
    sigma = np.sqrt(polygamma(1, L))       # std[log n]
    return z - bias, sigma


def from_log(zhat):
    return np.exp(zhat)


# ----------------------------------------------------------------------
# Metricas
# ----------------------------------------------------------------------

def enl(region):
    return region.mean() ** 2 / max(region.var(), 1e-12)


def ratio_stats(y, xhat):
    """Imagem-razao y/xhat: idealmente media 1 e variancia 1/L."""
    r = y / np.maximum(xhat, 1e-10)
    return r.mean(), r.var()
