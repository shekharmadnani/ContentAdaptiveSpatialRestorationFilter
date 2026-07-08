"""Blind content descriptors that drive the filters' parameter fields.

Content-adaptivity means each filter's scalar knob becomes a spatially-varying
field theta(x) estimated from the content itself. The estimation must key on
*content structure*, NOT on the distortion -- otherwise the filter would protect
artifact edges and they would vanish from the residual.

Key trick: the activity measure is the *median* of local gradient magnitude
(robust, coarse). An extended natural edge / texture survives the median and is
preserved; a thin isolated discontinuity (block seam, scratch, concealment edge)
is removed by the median, treated like a flat region, and smoothed hard -- so it
stays loud in the residual r = y - F(y).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, gaussian_filter, uniform_filter

from .filters import _dx, _dy


def noise_sigma(u):
    """Robust global noise estimate (Immerkaer Laplacian + MAD)."""
    k = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])
    lap = convolve(u, k, mode="reflect")
    return float(1.4826 * np.median(np.abs(lap)) / 6.0)  # ||k|| = 6


def structure_tensor(u, pre_sigma=1.0, rho=2.0):
    """Returns (orientation theta, coherence in [0,1]) per pixel."""
    us = gaussian_filter(u, pre_sigma)
    ux, uy = _dx(us), _dy(us)
    Jxx = gaussian_filter(ux * ux, rho)
    Jyy = gaussian_filter(uy * uy, rho)
    Jxy = gaussian_filter(ux * uy, rho)
    tmp = np.sqrt((Jxx - Jyy) ** 2 + 4.0 * Jxy * Jxy)
    mu1 = 0.5 * (Jxx + Jyy + tmp)
    mu2 = 0.5 * (Jxx + Jyy - tmp)
    coherence = ((mu1 - mu2) / (mu1 + mu2 + 1e-9)) ** 2
    theta = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy)
    return theta, coherence


class ContentModel:
    """Bundles the blind descriptors and turns them into parameter fields.

    ``structure_norm`` in [0,1): ~0 in flat regions AND on coherent-but-non-
    persistent ridges (block seams, scratches, concealment edges), ~1 on
    extended natural structure -- persistent step edges and stochastic texture.

    The seam-vs-edge separation uses gradient *persistence*: a natural step has a
    one-sided gradient that survives averaging; a thin ridge/seam has a gradient
    that flips sign and cancels. Protection is stripped from coherent ridges so
    they are smoothed hard and stay loud in the residual.
    """

    def __init__(self, patch, k_noise=3.0, win=5):
        u = np.asarray(patch, np.float64)
        self.sigma = noise_sigma(u)
        us = gaussian_filter(u, 1.0)
        gx, gy = _dx(us), _dy(us)
        gmag = np.hypot(gx, gy)
        # extended activity vs *persistent* (step-like, one-sided) activity
        self.activity = uniform_filter(gmag, win, mode="reflect")
        persist = np.hypot(
            uniform_filter(gx, win, mode="reflect"),
            uniform_filter(gy, win, mode="reflect"),
        )
        self.theta, self.coherence = structure_tensor(u)
        # ridge: strongly-oriented (near-perfectly coherent) but non-persistent
        # => seam / scratch. coherence**2 keeps moderately-coherent natural
        # texture protected while still catching the near-ideal seam.
        self.ridge = self.coherence ** 2 * np.clip(1.0 - persist / (self.activity + 1e-9), 0.0, 1.0)
        base_norm = self.activity / (self.activity + k_noise * self.sigma + 1e-9)
        self.structure_norm = base_norm * (1.0 - self.ridge)  # ridges lose protection
        # genuine oriented structure: coherent AND not a ridge/seam. Drives the
        # anisotropy -- smoothing is steered ALONG this structure, never across
        # it, while seams (ridge~1) and flats (coherence~0) stay isotropic.
        # theta is the across-edge (max-gradient) direction from the tensor.
        self.g_struct = np.clip(self.coherence * (1.0 - self.ridge), 0.0, 1.0)

    def smooth_field(self, base, floor=0.15):
        """Field ~= base in flats/on isolated defects, base*floor on structure.

        Used as the local smoothing strength: attack flats and isolated
        discontinuities, preserve extended natural structure.
        """
        return base * (floor + (1.0 - floor) * (1.0 - self.structure_norm))

    def preserve_weight(self, floor=0.15):
        """Field in [floor,1]: 1 in flats (penalise gradients), floor on structure."""
        return floor + (1.0 - floor) * (1.0 - self.structure_norm)
