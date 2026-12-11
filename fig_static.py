# -*- coding: utf-8 -*-
"""Figures that do not depend on experiment results: clean images and Proposition 1."""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testimages import load, IMAGES
from run_synthetic import PH_REG

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "figures")
C = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6})

fig, ax = plt.subplots(1, 5, figsize=(7.0, 1.75))
names = {"phantom": "Phantom", "cameraman": "Cameraman", "astronaut": "Astronaut",
         "moon": "Moon", "grass": "Grass"}
for a, n in zip(ax, IMAGES):
    a.imshow(load(n), cmap="gray", vmin=0, vmax=255); a.set_title(names[n], fontsize=8)
    a.set_xticks([]); a.set_yticks([])
for s in PH_REG.values():
    ax[0].add_patch(plt.Rectangle((s[1].start, s[0].start), s[1].stop - s[1].start,
                                  s[0].stop - s[0].start, fill=False, ec="#eda100", lw=0.9))
plt.tight_layout(w_pad=0.3)
plt.savefig(os.path.join(OUT, "clean_images.pdf")); plt.close()

# Proposition 1: normalized divergence vs scaled squared log-difference (L = 1)
t = np.linspace(-3, 3, 601); r = np.exp(t)
fig, ax = plt.subplots(figsize=(3.4, 2.1))
ax.plot(t, 0.5 * t ** 2, color="#52514e", lw=1.4, ls="--", label=r"$\frac{L}{2}t^2$ (Eucl.-log)")
for k, a in enumerate([0.25, 0.5, 1.0]):
    d = (r - 1 - np.log(r)) if a == 1 else np.log(a * r ** (a - 1) + (1 - a) * r ** a) / (1 - a)
    ax.plot(t, d / a, color=C[k], lw=1.6, label=rf"$\delta_\alpha$, $\alpha={a:g}$" + (" (KL)" if a == 1 else ""))
ax.set_ylim(0, 4.5); ax.set_xlim(-3, 3)
ax.set_xlabel(r"$t=\log(\mu_1/\mu_2)$"); ax.set_ylabel(r"dissimilarity ($L=1$)")
ax.grid(alpha=0.25, lw=0.5); ax.legend(frameon=False, fontsize=7, loc="upper center")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "renyi_taylor.pdf")); plt.close()
print("ok")
