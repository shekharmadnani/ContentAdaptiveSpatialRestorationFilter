"""Residual characteristics -- the features the NR-VQA stage reads.

For a patch ``p`` and a restoration ``F(p)`` the residual is ``r = p - F(p)``.
The residual is deliberately NOT thresholded or rectified against the input;
its *shape* (GGD tail), spatial coherence, and grid-alignment are what separate
natural texture (stochastic, GGD-like) from coding/transfer artifacts
(structured, grid-aligned, streaky). This is the fuller stat set that the
AdaptiveFilters features/stats.py machinery can be swapped in for later.
"""

from __future__ import annotations

import numpy as np


def _ggd_rho(r):
    """Scale-invariant GGD shape proxy rho = E[|r|]^2 / E[r^2] in (0, 1).

    Smaller rho => heavier tails (more super-Gaussian). Gaussian ~0.637,
    Laplacian ~0.5. Monotone in the GGD shape parameter, no fit needed.
    """
    m1 = np.mean(np.abs(r))
    m2 = np.mean(r * r)
    return float(m1 * m1 / (m2 + 1e-12))


def _lag1(r):
    r = r - r.mean()
    denom = np.sum(r * r) + 1e-12
    h = np.sum(r[:, :-1] * r[:, 1:]) / denom
    v = np.sum(r[:-1, :] * r[1:, :]) / denom
    return float(h), float(v)


def _grid_alignment(r, block=8):
    """Ratio of mean |r| on the block grid lines vs off it -- blockiness cue."""
    a = np.abs(r)
    rows = np.zeros(a.shape[0], dtype=bool)
    cols = np.zeros(a.shape[1], dtype=bool)
    rows[::block] = True
    cols[::block] = True
    on = np.concatenate([a[rows, :].ravel(), a[:, cols].ravel()])
    off_mask = np.ones_like(a, dtype=bool)
    off_mask[rows, :] = False
    off_mask[:, cols] = False
    off = a[off_mask]
    return float((on.mean() + 1e-12) / (off.mean() + 1e-12))


def residual_features(patch, restored, prefix=""):
    """Characteristics of a single residual map r = patch - restored."""
    r = np.asarray(patch, np.float64) - np.asarray(restored, np.float64)
    a = np.abs(r)
    mad = float(np.median(a))
    std = float(r.std())
    energy = float(np.mean(r * r))
    rho = _ggd_rho(r)
    kurt = float(((r - r.mean()) ** 4).mean() / (r.var() ** 2 + 1e-12))
    lh, lv = _lag1(r)
    grid = _grid_alignment(r)
    # fraction of residual energy that survives a smoothing => structured-ness
    from scipy.ndimage import uniform_filter

    smooth = uniform_filter(r, 3, mode="reflect")
    struct = float(np.mean(smooth * smooth) / (energy + 1e-12))
    feats = {
        "mad": mad,
        "std": std,
        "energy": energy,
        "ggd_rho": rho,
        "kurt": kurt,
        "lag1_h": lh,
        "lag1_v": lv,
        "grid_ratio": grid,
        "struct_frac": struct,
    }
    if prefix:
        feats = {f"{prefix}_{k}": v for k, v in feats.items()}
    return feats


def ensemble_features(patch, ensemble):
    """Run the whole bank on a patch; return a flat {name: value} feature dict.

    Includes per-filter residual characteristics plus cross-filter summaries
    (per-pixel min residual energy = the best explanation any filter offers).
    """
    feats = {}
    residual_energy_maps = []
    for filt in ensemble:
        restored = filt.restore(patch)
        feats.update(residual_features(patch, restored, prefix=filt.name))
        residual_energy_maps.append((np.asarray(patch, np.float64) - restored) ** 2)

    stack = np.stack(residual_energy_maps, axis=0)  # (N, H, W)
    best = stack.min(axis=0)          # best explanation across the ensemble
    spread = stack.std(axis=0)        # disagreement among filters
    feats["xfilt_best_mean"] = float(best.mean())
    feats["xfilt_best_p95"] = float(np.percentile(best, 95))
    feats["xfilt_spread_mean"] = float(spread.mean())
    return feats
