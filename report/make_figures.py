"""Generate all equation images and result figures for the project report.

Equations are rendered with matplotlib's built-in mathtext (no LaTeX install
needed). Result figures are computed from the actual casrf code so the numbers in
the paper are reproducible.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casrf import (  # noqa: E402
    AdaptiveTVFilter,
    ContentModel,
    TGVFilter,
    TVFilter,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
os.makedirs(ASSETS, exist_ok=True)

plt.rcParams.update({
    "font.family": "STIXGeneral",       # matches Times body in the PDF
    "mathtext.fontset": "stix",         # professional, LaTeX-like equations
    "font.size": 11,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#444444",
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "figure.dpi": 200,
    "savefig.dpi": 300,
})


# --------------------------------------------------------------------------
# equation images (mathtext)
# --------------------------------------------------------------------------

EQUATIONS = {
    "objective": r"$F(y)=\mathrm{argmin}_{u}\ \|u-y\|^2\ +\ \lambda\,(\,|\nabla u|+|\nabla^2 u|\,)$",
    "residual": r"$r(x)\ =\ y(x)\ -\ F(y)(x)$",
    "l1l2": "$R_{\\mathrm{TV}}=k\\cdot\\frac{h}{k}=h$\n$R_{\\mathrm{Tik}}=k\\,(h/k)^{2}=h^{2}/k$",
    "eigen": r"$\mu_{1,2}=\frac{1}{2}\left[(J_{xx}+J_{yy})\pm\sqrt{(J_{xx}-J_{yy})^2+4J_{xy}^2}\,\right]$",
    "coherence": "$c=\\left(\\frac{\\mu_1-\\mu_2}{\\mu_1+\\mu_2}\\right)^{2}$\n$\\theta=\\frac{1}{2}\\,\\mathrm{atan2}(2J_{xy},\\,J_{xx}-J_{yy})$",
    "noise": r"$\sigma=\frac{1.4826\cdot\mathrm{median}(|K*y|)}{6}$",
    "ridge": r"$\mathrm{ridge}=c^{2}\cdot\mathrm{clip}\left(1-\frac{p}{a},\,0,\,1\right)$",
    "snorm": "$s=\\frac{a}{a+k\\sigma}\\,(1-\\mathrm{ridge})$\n$g_{\\mathrm{struct}}=c\\,(1-\\mathrm{ridge})$",
    "field": r"$\mathrm{field}(x)=\mathrm{base}\,(\mathrm{floor}+(1-\mathrm{floor})\,(1-s(x)))$",
    "wls": r"$(I+\lambda\,(D_x^{T}WD_x+D_y^{T}WD_y))\,u=y$",
    "tensor": r"$\mathrm{along}=\mathrm{strength},\qquad \mathrm{across}=\mathrm{strength}\,(1-g_{\mathrm{struct}})$",
    "pooling": r"$q\ >\ 1-f$",
}


def render_equations():
    for name, tex in EQUATIONS.items():
        fig = plt.figure(figsize=(6, 0.9))
        fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=19,
                 color="#111111", linespacing=1.5)
        fig.savefig(
            os.path.join(ASSETS, f"eq_{name}.png"),
            bbox_inches="tight", pad_inches=0.08, transparent=True, dpi=320,
        )
        plt.close(fig)
    print("equations rendered:", len(EQUATIONS))


# --------------------------------------------------------------------------
# Fig 1: pipeline schematic
# --------------------------------------------------------------------------


def fig_pipeline():
    # vertical flow, fits a single IEEE column
    labels = [
        "frame $\\rightarrow$ patches",
        "ensemble of content-\nadaptive filters $F_i$",
        "residuals  $r_i = y - F_i(y)$",
        "residual statistics\n$+$ pooling",
        "NR quality index",
    ]
    n = len(labels)
    w, h, gap = 8.0, 2.0, 1.1
    fig, ax = plt.subplots(figsize=(2.9, 5.2))
    ax.axis("off")
    ax.set_xlim(0, 10)
    total = n * h + (n - 1) * gap
    ax.set_ylim(-0.3, total + 0.3)
    x0 = 1.0
    for i, label in enumerate(labels):
        y = total - (i + 1) * h - i * gap
        b = FancyBboxPatch((x0, y), w, h,
                           boxstyle="round,pad=0.1,rounding_size=0.4",
                           fc="#eef3fb", ec="#2c5178", lw=1.6)
        ax.add_patch(b)
        ax.text(x0 + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=11, color="#1f2d3d", linespacing=1.35)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x0 + w / 2, y - 0.06),
                                         (x0 + w / 2, y - gap + 0.06),
                                         arrowstyle="-|>", mutation_scale=16,
                                         color="#2c5178", lw=1.8))
    fig.savefig(os.path.join(ASSETS, "fig_pipeline.png"), bbox_inches="tight",
                pad_inches=0.06)
    plt.close(fig)
    print("fig_pipeline done")


# --------------------------------------------------------------------------
# Fig 2: L1 vs L2 -- TGV avoids staircasing on a ramp
# --------------------------------------------------------------------------


def ramp_patch(n=96, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n
    img = 0.25 + 0.5 * x
    img += 0.02 * rng.standard_normal((n, n))
    return np.clip(img, 0, 1)


def fig_staircasing():
    ramp = ramp_patch()
    tv = TVFilter(weight=0.12).restore(ramp)
    tgv = TGVFilter(weight=0.12, ratio=2.0).restore(ramp)
    row = 48
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.plot(ramp[row], color="0.6", lw=1.2, label="input (noisy ramp)")
    ax.plot(tv[row], color="#c0392b", lw=2.0, label="TV (L1) — staircases")
    ax.plot(tgv[row], color="#2c7fb8", lw=2.0, label="TGV — stays linear")
    ax.set_xlabel("column"); ax.set_ylabel("intensity")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "fig_staircasing.png"), bbox_inches="tight")
    plt.close(fig)
    print("fig_staircasing done")


# --------------------------------------------------------------------------
# Fig 3: content-adaptive fields + residuals (the key figure)
# --------------------------------------------------------------------------


def three_zone_patch(n=96, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((n, n), 0.5)
    t = n // 3
    img[:, :t] = 0.45
    tex = gaussian_filter(rng.standard_normal((n, t)), 1.2)
    tex = 0.15 * tex / (tex.std() + 1e-9)
    img[:, t:2 * t] = 0.5 + tex
    img[:, 2 * t:] = 0.55
    seam = 2 * t + t // 2
    img[:, seam] += 0.2
    return np.clip(img, 0, 1)


def fig_adaptive():
    img = three_zone_patch()
    cm = ContentModel(img)
    field = cm.smooth_field(base=0.14)
    r_fx = img - TVFilter(weight=0.14).restore(img)
    r_ad = img - AdaptiveTVFilter(weight=0.14).restore(img)
    vmax = max(abs(r_fx).max(), abs(r_ad).max())

    # 2x2 grid, fits a single IEEE column
    fig, axs = plt.subplots(2, 2, figsize=(4.8, 4.8), constrained_layout=True)
    panels = [
        ("(a)", img, "input: flat | texture | seam", "gray", None),
        ("(b)", field, "smoothing field (adaptive)", "viridis", None),
        ("(c)", np.abs(r_fx), "|residual| fixed TV", "inferno", vmax),
        ("(d)", np.abs(r_ad), "|residual| adaptive TV", "inferno", vmax),
    ]
    for ax, (tag, im, title, cmap, vm) in zip(axs.flat, panels):
        ax.imshow(im, cmap=cmap, vmax=vm)
        ax.set_title(title, fontsize=9.5, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#bbbbbb")
        ax.text(0.04, 0.96, tag, transform=ax.transAxes, fontsize=9.5,
                va="top", ha="left", color="white",
                bbox=dict(boxstyle="round,pad=0.15", fc="#00000077", ec="none"))
    fig.savefig(os.path.join(ASSETS, "fig_adaptive.png"), bbox_inches="tight")
    plt.close(fig)
    print("fig_adaptive done")


# --------------------------------------------------------------------------
# Fig 4: pooling percentile sweep (measured, demo_frame.py)
# --------------------------------------------------------------------------


def fig_pooling():
    labels = ["mean", "p90", "p95", "p99", "max"]
    vals = [11.2, 3.2, 27.5, 51.3, 62.1]  # % response, from demo_frame.py
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    colors = ["#7f8c8d", "#c0392b", "#e0902b", "#27ae60", "#2c5178"]
    ax.bar(labels, vals, color=colors, width=0.62)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_ylabel("relative response to localized damage (%)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, axis="y", alpha=0.25, lw=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.6, f"+{v:.0f}%", ha="center", fontsize=9.5)
    ax.set_ylim(0, 72)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "fig_pooling.png"), bbox_inches="tight")
    plt.close(fig)
    print("fig_pooling done")


if __name__ == "__main__":
    render_equations()
    fig_pipeline()
    fig_staircasing()
    fig_adaptive()
    fig_pooling()
    print("all assets written to", ASSETS)
