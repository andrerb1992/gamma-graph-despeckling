# -*- coding: utf-8 -*-
"""Clean test images (amplitude, 256x256, values >= 1). Lena is deliberately not used."""
import numpy as np
from skimage import data, color


def _down2(a):
    m, n = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    return a[:m, :n].reshape(m // 2, 2, n // 2, 2).mean(axis=(1, 3))


def phantom(n=256):
    """Piecewise-constant SAR-like phantom (amplitude): dark 'water' region, targets
    of contrast 2, 4, 8 (intensity), thin bright lines of width 1-3 px, a smooth
    ramp and a point target."""
    a = np.full((n, n), 60.0)
    yy, xx = np.mgrid[0:n, 0:n]
    a[:, :64] = 15.0                                        # dark 'water' strip
    for k, c in enumerate([np.sqrt(2), 2.0, np.sqrt(8)]):  # intensity contrasts 2,4,8
        cy, cx, r = 50 + 75 * k, 120, 22
        a[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 60.0 * c
    for k, wdt in enumerate([1, 2, 3]):                     # thin bright lines
        x0 = 175 + 22 * k
        a[20:120, x0:x0 + wdt] = 170.0
    ramp = np.linspace(30, 200, n - 160)
    a[150:230, 160:] = ramp[None, :]                        # smooth ramp
    a[70:73, 30:33] = 240.0                                 # point target in water
    a[200:240, 20:60] = 110.0                               # square in water
    return np.maximum(a, 1.0)


def load(name):
    if name == "phantom":
        a = phantom()
    elif name == "cameraman":
        a = _down2(data.camera().astype(float))
    elif name == "astronaut":
        a = _down2(255 * color.rgb2gray(data.astronaut()))
    elif name == "moon":
        a = _down2(data.moon().astype(float))
    elif name == "grass":
        a = _down2(data.grass().astype(float))
    elif name == "brick":
        a = _down2(data.brick().astype(float))
    else:
        raise ValueError(name)
    return np.maximum(a, 1.0)


IMAGES = ["phantom", "cameraman", "astronaut", "moon", "grass"]


def speckle(x_int, L, rng):
    return x_int * rng.gamma(L, 1.0 / L, x_int.shape)
