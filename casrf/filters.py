"""Content-adaptive spatial restoration filters.

Every filter is a *pure smoothness / naturalness prior*: it minimises
``data_fidelity(F(y), y) + lambda * smoothness(F(y))`` where the regulariser is
ONLY the magnitude of first- and second-order derivatives of the RESTORED
output. No term references the degraded input's gradients -- doing so would
force the filter to reproduce the input's erroneous edges, which must instead
survive in the residual r = y - F(y) so the no-reference VQA stage can read them.

Content-adaptivity lives in (a) the per-filter regularisation strength and
anisotropy and (b) the diversity of the ensemble, never in an
input-gradient-referencing penalty.

All filters take a 2-D luma patch in [0, 1] and return a same-shape restoration
in [0, 1].
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter, uniform_filter
from skimage.restoration import (
    denoise_bilateral,
    denoise_nl_means,
    denoise_tv_chambolle,
)

# --------------------------------------------------------------------------
# finite-difference operators (forward differences, Neumann boundary) + adjoints
# --------------------------------------------------------------------------


def _dx(u):
    out = np.zeros_like(u)
    out[:, :-1] = u[:, 1:] - u[:, :-1]
    return out


def _dy(u):
    out = np.zeros_like(u)
    out[:-1, :] = u[1:, :] - u[:-1, :]
    return out


def _dxT(p):
    """Adjoint (transpose) of the forward-difference operator _dx."""
    out = np.zeros_like(p)
    out[:, 0] = -p[:, 0]
    out[:, 1:-1] = p[:, :-2] - p[:, 1:-1]
    out[:, -1] = p[:, -2]
    return out


def _dyT(p):
    out = np.zeros_like(p)
    out[0, :] = -p[0, :]
    out[1:-1, :] = p[:-2, :] - p[1:-1, :]
    out[-1, :] = p[-2, :]
    return out


def _divergence(jx, jy):
    """Conservative divergence (backward differences) for explicit diffusion."""
    d = np.zeros_like(jx)
    d[:, 1:] += jx[:, 1:] - jx[:, :-1]
    d[:, 0] += jx[:, 0]
    d[1:, :] += jy[1:, :] - jy[:-1, :]
    d[0, :] += jy[0, :]
    return d


def _as_luma(patch):
    p = np.asarray(patch, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("filters operate on 2-D luma patches")
    return p


# --------------------------------------------------------------------------
# base class
# --------------------------------------------------------------------------


class RestorationFilter:
    family = "base"

    def __init__(self, **params):
        self.params = params

    @property
    def name(self):
        if not self.params:
            return self.family
        tag = "_".join(f"{k}{self._fmt(v)}" for k, v in self.params.items())
        return f"{self.family}_{tag}"

    @staticmethod
    def _fmt(v):
        if isinstance(v, float):
            return f"{v:g}".replace(".", "p")
        return str(v)

    def _restore(self, patch):  # pragma: no cover - abstract
        raise NotImplementedError

    def restore(self, patch):
        p = _as_luma(patch)
        out = self._restore(p)
        return np.clip(out, 0.0, 1.0)

    def __repr__(self):
        return f"<{self.name}>"


# --------------------------------------------------------------------------
# 1. Total variation (first-order L1)
# --------------------------------------------------------------------------


class TVFilter(RestorationFilter):
    family = "tv"

    def _restore(self, patch):
        return denoise_tv_chambolle(
            patch, weight=self.params["weight"], max_num_iter=200
        )


# --------------------------------------------------------------------------
# 2. Total generalized variation TGV^2 (first + second order L1) -- the direct
#    match to "magnitude of first and second order derivatives". Chambolle-Pock.
# --------------------------------------------------------------------------


class TGVFilter(RestorationFilter):
    family = "tgv"

    def _restore(self, patch):
        f = patch
        a1 = float(self.params["weight"])       # first-order weight
        a0 = float(self.params.get("ratio", 2.0)) * a1  # second-order weight
        n_iter = int(self.params.get("iters", 150))

        u = f.copy()
        w1 = np.zeros_like(f)
        w2 = np.zeros_like(f)
        p1 = np.zeros_like(f)
        p2 = np.zeros_like(f)
        qxx = np.zeros_like(f)
        qyy = np.zeros_like(f)
        qxy = np.zeros_like(f)

        u_bar, w1_bar, w2_bar = u.copy(), w1.copy(), w2.copy()
        tau = sigma = 0.25  # tau*sigma*||K||^2 < 1

        for _ in range(n_iter):
            # dual p: proj to alpha1-ball of (grad u_bar - w_bar)
            p1 += sigma * (_dx(u_bar) - w1_bar)
            p2 += sigma * (_dy(u_bar) - w2_bar)
            np_ = np.sqrt(p1 * p1 + p2 * p2)
            r = np.maximum(1.0, np_ / a1)
            p1 /= r
            p2 /= r

            # dual q: proj to alpha0-ball of symmetric gradient of w_bar
            exx = _dx(w1_bar)
            eyy = _dy(w2_bar)
            exy = 0.5 * (_dy(w1_bar) + _dx(w2_bar))
            qxx += sigma * exx
            qyy += sigma * eyy
            qxy += sigma * exy
            nq = np.sqrt(qxx * qxx + qyy * qyy + 2.0 * qxy * qxy)
            r = np.maximum(1.0, nq / a0)
            qxx /= r
            qyy /= r
            qxy /= r

            # primal u: gradient step (grad^T p) then prox of 1/2||u-f||^2
            u_old = u
            div_p = _dxT(p1) + _dyT(p2)
            u = u - tau * div_p
            u = (u + tau * f) / (1.0 + tau)

            # primal w: (-p) + E^T q
            w1_old, w2_old = w1, w2
            eTq1 = _dxT(qxx) + _dyT(qxy)
            eTq2 = _dxT(qxy) + _dyT(qyy)
            w1 = w1 - tau * (-p1 + eTq1)
            w2 = w2 - tau * (-p2 + eTq2)

            # over-relaxation
            u_bar = 2.0 * u - u_old
            w1_bar = 2.0 * w1 - w1_old
            w2_bar = 2.0 * w2 - w2_old

        return u


# --------------------------------------------------------------------------
# 3./4. Tikhonov smoothers, closed-form in the DCT (Neumann) domain
# --------------------------------------------------------------------------


def _laplacian_eig(shape):
    h, w = shape
    ii = 2.0 * (np.cos(np.pi * np.arange(h) / h) - 1.0)  # <= 0
    jj = 2.0 * (np.cos(np.pi * np.arange(w) / w) - 1.0)
    return ii[:, None] + jj[None, :]


class Tikhonov2Filter(RestorationFilter):
    """min ||F - y||^2 + lam*||Laplacian F||^2  (second-order L2 smoothness)."""

    family = "tik2"

    def _restore(self, patch):
        lam = float(self.params["lam"])
        L = _laplacian_eig(patch.shape)
        fhat = dctn(patch, type=2, norm="ortho")
        uhat = fhat / (1.0 + lam * L * L)
        return idctn(uhat, type=2, norm="ortho")


class Tikhonov1Filter(RestorationFilter):
    """min ||F - y||^2 + lam*||grad F||^2  (first-order L2, Gaussian-like)."""

    family = "tik1"

    def _restore(self, patch):
        lam = float(self.params["lam"])
        L = _laplacian_eig(patch.shape)
        fhat = dctn(patch, type=2, norm="ortho")
        uhat = fhat / (1.0 - lam * L)  # L <= 0 so denom >= 1
        return idctn(uhat, type=2, norm="ortho")


# --------------------------------------------------------------------------
# 5. Perona-Malik anisotropic diffusion (adaptive first order)
# --------------------------------------------------------------------------


class PeronaMalikFilter(RestorationFilter):
    family = "pm"

    def _restore(self, patch):
        u = patch.copy()
        kappa = float(self.params["kappa"])
        n_iter = int(self.params["iters"])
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
# 6. Coherence-enhancing (structure-tensor) diffusion -- smooth along structure
# --------------------------------------------------------------------------


class CoherenceDiffusionFilter(RestorationFilter):
    family = "coh"

    def _restore(self, patch):
        u = patch.copy()
        n_iter = int(self.params["iters"])
        dt = 0.15
        sigma, rho, alpha, C = 0.5, 2.0, 0.001, 1e-4
        for _ in range(n_iter):
            us = gaussian_filter(u, sigma)
            ux, uy = _dx(us), _dy(us)
            Jxx = gaussian_filter(ux * ux, rho)
            Jyy = gaussian_filter(uy * uy, rho)
            Jxy = gaussian_filter(ux * uy, rho)
            tmp = np.sqrt((Jxx - Jyy) ** 2 + 4.0 * Jxy * Jxy)
            mu1 = 0.5 * (Jxx + Jyy + tmp)
            mu2 = 0.5 * (Jxx + Jyy - tmp)
            coh = (mu1 - mu2) ** 2
            lam1 = alpha  # across structure: little diffusion
            lam2 = alpha + (1.0 - alpha) * np.exp(-C / (coh + 1e-12))  # along
            theta = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy)
            c, s = np.cos(theta), np.sin(theta)
            Dxx = lam1 * c * c + lam2 * s * s
            Dyy = lam1 * s * s + lam2 * c * c
            Dxy = (lam1 - lam2) * c * s
            gx, gy = _dx(u), _dy(u)
            jx = Dxx * gx + Dxy * gy
            jy = Dxy * gx + Dyy * gy
            u = u + dt * _divergence(jx, jy)
        return u


# --------------------------------------------------------------------------
# 7. Bilateral filter
# --------------------------------------------------------------------------


class BilateralFilter(RestorationFilter):
    family = "bil"

    def _restore(self, patch):
        return denoise_bilateral(
            patch,
            sigma_color=self.params["sigma_color"],
            sigma_spatial=self.params.get("sigma_spatial", 2.0),
            channel_axis=None,
        )


# --------------------------------------------------------------------------
# 8. Guided filter (self-guided, locally-linear model)
# --------------------------------------------------------------------------


class GuidedFilter(RestorationFilter):
    family = "guided"

    def _restore(self, patch):
        r = int(self.params["radius"])
        eps = float(self.params["eps"])
        size = 2 * r + 1
        box = lambda x: uniform_filter(x, size, mode="reflect")
        mI = box(patch)
        mII = box(patch * patch)
        var = mII - mI * mI
        a = var / (var + eps)
        b = (1.0 - a) * mI
        return box(a) * patch + box(b)


# --------------------------------------------------------------------------
# 9. Non-local means (patch self-similarity)
# --------------------------------------------------------------------------


class NLMeansFilter(RestorationFilter):
    family = "nlm"

    def _restore(self, patch):
        pd = min(11, max(2, min(patch.shape) // 4))
        ps = min(7, max(3, min(patch.shape) // 8) | 1)
        return denoise_nl_means(
            patch,
            h=self.params["h"],
            patch_size=ps,
            patch_distance=pd,
            fast_mode=True,
            channel_axis=None,
        )


# --------------------------------------------------------------------------
# ensemble builder -- structural diversity x strength ladder
# --------------------------------------------------------------------------


def build_fixed_ensemble():
    """The fixed-parameter baselines: 9 families swept over strength ladders.

    Note: the diffusion/guided/bilateral/NLM members already adapt their
    *behaviour* per pixel, but their control knobs are global constants. For the
    content-adaptive bank (per-pixel parameter fields) see
    ``casrf.adaptive.build_adaptive_ensemble`` and the combined
    ``casrf.build_ensemble``.
    """
    members = []
    for w in (0.03, 0.08, 0.15):
        members.append(TVFilter(weight=w))
    for w in (0.05, 0.12):
        members.append(TGVFilter(weight=w, ratio=2.0))
    for lam in (2.0, 10.0, 40.0):
        members.append(Tikhonov2Filter(lam=lam))
    for lam in (0.5, 2.0):
        members.append(Tikhonov1Filter(lam=lam))
    for kappa in (0.03, 0.08):
        for it in (10, 30):
            members.append(PeronaMalikFilter(kappa=kappa, iters=it))
    for it in (10, 30):
        members.append(CoherenceDiffusionFilter(iters=it))
    for sc in (0.05, 0.1):
        members.append(BilateralFilter(sigma_color=sc, sigma_spatial=2.0))
    for r, eps in ((2, 0.01), (4, 0.04)):
        members.append(GuidedFilter(radius=r, eps=eps))
    for h in (0.05, 0.1):
        members.append(NLMeansFilter(h=h))
    return members
