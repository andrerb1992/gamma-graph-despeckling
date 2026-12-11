# -*- coding: utf-8 -*-
"""Figuras de resultados: comparacao visual, imagens-razao, sensibilidade e convergencia."""
import json, os
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(B, "..", "results"); OUT = os.path.join(B, "..", "paper", "figures")
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6})
C = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#e34948"]
SHOW = [("BM3D-log", "BM3D-log"), ("PPB", "PPB"), ("B: NLM, Eucl.-log", "B (NLM, log)"),
        ("C: NLM, Renyi-Gamma", "C (NLM, Rényi)"), ("E: Graph, Eucl.-log", "E (grafo, log)"),
        ("F: Graph, Renyi-Gamma", "F (proposto)"), ("G: Graph-L2log, Renyi-Gamma", "G (grafo-log)")]


def visual():
    rows = [("phantom", 4), ("cameraman", 4), ("grass", 4)]
    ncol = len(SHOW) + 1
    fig, ax = plt.subplots(len(rows) + 1, ncol, figsize=(7.16, 1.0 * (len(rows) + 1) + 0.25))
    for r, (im, L) in enumerate(rows):
        F = np.load(os.path.join(R, "examples", f"{im}_L{L}.npz"))
        names = [str(s) for s in F["names"]]
        amp = lambda v: np.sqrt(np.maximum(v, 0))
        ax[r, 0].imshow(amp(F["noisy"]), cmap="gray", vmin=0, vmax=255)
        ax[r, 0].set_ylabel(f"{im.capitalize()}, $L={L}$", fontsize=7)
        if r == 0:
            ax[r, 0].set_title("Com speckle", fontsize=7)
        for k, (m, lab) in enumerate(SHOW, start=1):
            ax[r, k].imshow(amp(F[f"m{names.index(m)}"]), cmap="gray", vmin=0, vmax=255)
            if r == 0:
                ax[r, k].set_title(lab, fontsize=7)
    # linha de razoes do phantom
    F = np.load(os.path.join(R, "examples", "phantom_L4.npz")); names = [str(s) for s in F["names"]]
    ax[-1, 0].imshow(F["noisy"] / F["clean"], cmap="gray", vmin=0, vmax=2.5)
    ax[-1, 0].set_ylabel("Razão (phantom)", fontsize=7)
    for k, (m, lab) in enumerate(SHOW, start=1):
        ax[-1, k].imshow(F["noisy"] / np.maximum(F[f"m{names.index(m)}"], 1e-10), cmap="gray", vmin=0, vmax=2.5)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(w_pad=0.15, h_pad=0.15)
    plt.savefig(os.path.join(OUT, "visual.pdf"), dpi=300); plt.close()


def sens():
    f = os.path.join(R, "sens.csv")
    if not os.path.exists(f):
        return
    s = pd.read_csv(f)
    panels = [("lam0", r"$\lambda_0$", True), ("h0_graph", r"$h_g$", True), ("alpha", r"$\alpha$", False),
              ("h0_pilot", r"$h_0$ (piloto)", True), ("search_radius", r"raio de busca $s$", False)]
    fig, ax = plt.subplots(2, 3, figsize=(7.16, 3.6))
    ax = ax.ravel()
    for k, (p, lab, logx) in enumerate(panels):
        for j, im in enumerate(["phantom", "cameraman"]):
            q = s[(s.param == p) & (s.image == im)].copy()
            if q.empty:
                continue
            q["value"] = q["value"].astype(float); q = q.sort_values("value")
            ax[k].plot(q.value, q.psnr, "-o", color=C[j], ms=3.5, lw=1.4, label=im.capitalize())
        ax[k].set_xlabel(lab); ax[k].set_ylabel("PSNR (dB)")
        if logx:
            ax[k].set_xscale("log")
            from matplotlib.ticker import ScalarFormatter, NullFormatter
            ax[k].xaxis.set_major_formatter(ScalarFormatter()); ax[k].xaxis.set_minor_formatter(NullFormatter())
        ax[k].grid(alpha=0.25, lw=0.5)
    ax[0].legend(frameon=False, fontsize=7)
    # erro em L: media da razao
    a = ax[5]
    for j, (lab, nome) in enumerate([("F", "F (proposto)"), ("C", "C (NLM Rényi)"),
                                     ("BM3D-log", "BM3D-log"), ("NLM-log", "NLM-log")]):
        q = s[(s.param == f"Lmis_{lab}") & (s.image == "phantom")].copy()
        if q.empty:
            continue
        q["value"] = q["value"].astype(float); q = q.sort_values("value")
        a.plot(q.value, q.ratio_mean, "-o", color=C[j], ms=3.5, lw=1.4, label=nome)
    a.axhline(1, color="#52514e", lw=0.8, ls="--")
    a.set_xlabel(r"$L$ usado / $L$ verdadeiro"); a.set_ylabel(r"média da razão $\bar\rho$")
    a.set_xscale("log", base=2); a.set_xticks([0.5, 0.75, 1, 1.5, 2]); a.set_xticklabels(["0,5", "0,75", "1", "1,5", "2"]); a.grid(alpha=0.25, lw=0.5); a.legend(frameon=False, fontsize=6.5)
    plt.tight_layout(w_pad=0.6, h_pad=0.8)
    plt.savefig(os.path.join(OUT, "sens.pdf")); plt.close()


def conv():
    f = os.path.join(R, "conv.json")
    if not os.path.exists(f):
        return
    c = json.load(open(f))
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for j, L in enumerate([1, 4, 16]):
        h = c.get(f"cameraman_L{L}")
        if not h:
            continue
        E = np.array([x["E"] for x in h]); Emin = E.min()
        gap = (E - Emin) / abs(Emin)
        it = np.array([x["it"] for x in h])
        m = gap > 0
        ax.semilogy(it[m], gap[m], "-o", color=C[j], ms=3.5, lw=1.4, label=f"$L={L}$")
    ax.set_xlabel("iteração de Newton"); ax.set_ylabel(r"$(E_k-E^\star)/|E^\star|$")
    ax.grid(alpha=0.25, lw=0.5); ax.legend(frameon=False, fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "conv.pdf")); plt.close()


if __name__ == "__main__":
    visual(); sens(); conv(); print("ok")
