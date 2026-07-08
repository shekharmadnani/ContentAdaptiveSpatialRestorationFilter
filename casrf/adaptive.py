"""Content-adaptive filters: each scalar knob is replaced by a per-pixel field
derived (blindly, robustly) from the local content via ContentModel.

Every field is built so that flat regions and *thin isolated discontinuities*
are smoothed hard, while extended natural structure is preserved -- adapting to
content, never to the distortion.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from .content import ContentModel
from .filters import RestorationFilter, _divergence, _dx, _dxT, _dy, _dyT


def _div(p1, p2):
    """Divergence as the negative adjoint of grad=(_dx,_dy)."""
    return -(_dxT(p1) + _dyT(p2))


def _tensor_from_gate(theta, along, across):
    """SPD tensor field (Txx,Tyy,Txy) with eigenvalue ``across`` along the
    across-edge direction (cos t, sin t) and ``along`` perpendicular to it."""
    c, s = np.cos(theta), np.sin(theta)
    txx = across * c * c + along * s * s
    tyy = across * s * s + along * c * c
    txy = (across - along) * c * s
    return txx, tyy, txy


# --------------------------------------------------------------------------
# Weighted TV: per-pixel regularisation strength g(x) (Chambolle projected dual)
# --------------------------------------------------------------------------


class AdaptiveTVFilter(RestorationFilter):
    """min ||F-y||^2/2 + sum_x g(x)*|grad F(x)|,  g(x) a content field."""

    family = "atv"

    def _restore(self, patch):
        base = float(self.params["weight"])
        floor = float(self.params.get("floor", 0.15))
        n_iter = int(self.params.get("iters", 150))
        g = ContentModel(patch).smooth_field(base, floor)

        f = patch
        p1 = np.zeros_like(f)
        p2 = np.zeros_like(f)
        tau = 0.125
        for _ in range(n_iter):
            u = f - _div(p1, p2)
            gx, gy = _dx(u), _dy(u)
            p1n = p1 + tau * gx
            p2n = p2 + tau * gy
            mag = np.hypot(p1n, p2n)
            factor = np.maximum(1.0, mag / np.maximum(g, 1e-9))
            p1 = p1n / factor
            p2 = p2n / factor
        return f - _div(p1, p2)


# --------------------------------------------------------------------------
# Weighted least squares: edge-aware L2 with per-pixel gradient penalty (CG)
#   the content-adaptive replacement for the constant-lambda Tikhonov smoother
# --------------------------------------------------------------------------


class WLSFilter(RestorationFilter):
    """min ||F-y||^2 + lam * sum_x w(x)*|grad F(x)|^2, w large in flats."""

    family = "wls"

    def _restore(self, patch):
        lam = float(self.params["lam"])
        floor = float(self.params.get("floor", 0.1))
        w = ContentModel(patch).preserve_weight(floor)  # 1 flat, floor structure
        shape = patch.shape
        n = patch.size

        def matvec(x):
            u = x.reshape(shape)
            au = u + lam * (_dxT(w * _dx(u)) + _dyT(w * _dy(u)))
            return au.ravel()

        A = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
        sol, _info = cg(A, patch.ravel(), rtol=1e-4, maxiter=400)
        return sol.reshape(shape)


# --------------------------------------------------------------------------
# Adaptive Perona-Malik: per-pixel contrast threshold kappa(x)
# --------------------------------------------------------------------------


class AdaptivePeronaMalikFilter(RestorationFilter):
    family = "apm"

    def _restore(self, patch):
        base = float(self.params["kappa"])
        floor = float(self.params.get("floor", 0.2))
        n_iter = int(self.params["iters"])
        # large kappa in flats/on isolated defects (diffuse), small on structure
        kappa = ContentModel(patch).smooth_field(base, floor)
        kappa = np.maximum(kappa, 1e-4)
        u = patch.copy()
        dt = 0.2
        for _ in range(n_iter):
            dN = np.zeros_like(u)
            dS = np.zeros_like(u)
            dE = np.zeros_like(u)
            dW = np.zeros_like(u)
            dN[1:, :] = u[:-1, :] - u[1:, :]
            dS[:-1, :] = u[1:, :] - u[:-1, :]
            dE[:, :-1] = u[:, 1:] - u[:, :-1]
            dW[:, 1:] = u[:, :-1] - u[:, 1:]
            g = lambda d: np.exp(-((d / kappa) ** 2))
            u = u + dt * (g(dN) * dN + g(dS) * dS + g(dE) * dE + g(dW) * dW)
        return u


# --------------------------------------------------------------------------
# Adaptive guided filter: per-pixel regularisation eps(x) ~ local noise
#   (the guided filter is already locally-linear; this makes its knob adaptive)
# --------------------------------------------------------------------------


class AdaptiveGuidedFilter(RestorationFilter):
    family = "aguided"

    def _restore(self, patch):
        from scipy.ndimage import uniform_filter

        r = int(self.params["radius"])
        scale = float(self.params.get("scale", 1.0))
        cm = ContentModel(patch)
        eps = (scale * max(cm.sigma, 1e-4)) ** 2  # noise-calibrated
        size = 2 * r + 1
        box = lambda x: uniform_filter(x, size, mode="reflect")
        mI = box(patch)
        var = box(patch * patch) - mI * mI
        a = var / (var + eps)
        b = (1.0 - a) * mI
        return box(a) * patch + box(b)


# --------------------------------------------------------------------------
# Anisotropic (directional) WLS: tensor-weighted L2, smooth ALONG structure
#   min ||F-y||^2 + lam * integral grad(F)^T W(x) grad(F)
#   W penalises along-edge gradients (smooth ripples along the edge) but not
#   across genuine edges (preserve the jump); isotropic on seams/flats.
# --------------------------------------------------------------------------


class AnisotropicWLSFilter(RestorationFilter):
    family = "awls"

    def _restore(self, patch):
        lam = float(self.params["lam"])
        floor = float(self.params.get("floor", 0.08))
        cm = ContentModel(patch)
        w_along = np.ones_like(cm.g_struct)
        w_across = floor + (1.0 - floor) * (1.0 - cm.g_struct)  # small on genuine edges
        Wxx, Wyy, Wxy = _tensor_from_gate(cm.theta, w_along, w_across)
        shape = patch.shape
        n = patch.size

        def matvec(x):
            u = x.reshape(shape)
            gx, gy = _dx(u), _dy(u)
            fx = Wxx * gx + Wxy * gy
            fy = Wxy * gx + Wyy * gy
            return (u + lam * (_dxT(fx) + _dyT(fy))).ravel()

        A = LinearOperator((n, n), matvec=matvec, dtype=np.float64)
        sol, _info = cg(A, patch.ravel(), rtol=1e-4, maxiter=400)
        return sol.reshape(shape)


# --------------------------------------------------------------------------
# Anisotropic diffusion: explicit tensor flow u_t = div(D grad u).
#   D diffuses along genuine structure (d_across -> 0 on real edges) and
#   isotropically on seams/flats (so seams are attacked across as well).
# --------------------------------------------------------------------------


class AnisotropicDiffusionFilter(RestorationFilter):
    family = "anis"

    def _restore(self, patch):
        iters = int(self.params["iters"])
        strength = float(self.params.get("strength", 1.0))
        cm = ContentModel(patch)
        d_along = strength * np.ones_like(cm.g_struct)
        d_across = strength * (1.0 - cm.g_struct)  # 0 on genuine edges -> preserve
        Dxx, Dyy, Dxy = _tensor_from_gate(cm.theta, d_along, d_across)
        u = patch.copy()
        dt = 0.15
        for _ in range(iters):
            gx, gy = _dx(u), _dy(u)
            jx = Dxx * gx + Dxy * gy
            jy = Dxy * gx + Dyy * gy
            u = u + dt * _divergence(jx, jy)
        return u


def build_adaptive_ensemble():
    """Content-adaptive bank: every knob is a content-driven field."""
    members = []
    for w in (0.06, 0.14):
        members.append(AdaptiveTVFilter(weight=w))
    for lam in (5.0, 25.0):
        members.append(WLSFilter(lam=lam))
    for kappa in (0.05, 0.1):
        for it in (15,):
            members.append(AdaptivePeronaMalikFilter(kappa=kappa, iters=it))
    for r in (2, 4):
        members.append(AdaptiveGuidedFilter(radius=r, scale=1.0))
    # directional (anisotropic) members: steer smoothing along genuine structure
    for lam in (8.0, 30.0):
        members.append(AnisotropicWLSFilter(lam=lam))
    for it in (15, 30):
        members.append(AnisotropicDiffusionFilter(iters=it))
    return members
