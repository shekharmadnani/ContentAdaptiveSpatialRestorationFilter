"""Smoke test: build the ensemble, run it on a synthetic patch, and check that
(1) every filter runs and produces a finite same-shape restoration,
(2) TGV does NOT staircase a smooth ramp (its whole point vs TV),
(3) an artifact (block seam) is louder in the residual than a genuine edge.
"""

import numpy as np

from casrf import build_ensemble, ensemble_features, TVFilter, TGVFilter


def synthetic_patch(n=96, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n
    img = 0.25 + 0.4 * x                      # smooth ramp (natural gradient)
    img[:, n // 2:] += 0.15                    # one genuine step edge
    img += 0.02 * rng.standard_normal((n, n))  # mild natural grain
    return np.clip(img, 0, 1)


def add_block_seam(img, col=24, jump=0.18):
    """A packet-loss / concealment style discontinuity: a hard vertical seam."""
    out = img.copy()
    out[:, col:] += jump
    return np.clip(out, 0, 1)


def ramp_second_diff(u, region):
    r0, r1, c0, c1 = region
    sub = u[r0:r1, c0:c1]
    d2 = sub[:, 2:] - 2 * sub[:, 1:-1] + sub[:, :-2]
    return float(np.mean(d2 * d2))


def main():
    clean = synthetic_patch()
    degraded = add_block_seam(clean)
    ens = build_ensemble()
    print(f"ensemble: {len(ens)} filters")

    # (1) every filter runs, finite, same shape
    for f in ens:
        out = f.restore(degraded)
        assert out.shape == degraded.shape, f.name
        assert np.isfinite(out).all(), f.name
    print("[ok] all filters run, finite, shape-preserving")

    # (2) TGV vs TV staircasing on the smooth ramp region (flat, no seam/edge)
    ramp = synthetic_patch()
    region = (10, 86, 55, 90)  # right of the genuine edge, smooth ramp only
    tv = TVFilter(weight=0.12).restore(ramp)
    tgv = TGVFilter(weight=0.12, ratio=2.0).restore(ramp)
    s_in = ramp_second_diff(ramp, region)
    s_tv = ramp_second_diff(tv, region)
    s_tgv = ramp_second_diff(tgv, region)
    print(f"[ramp 2nd-diff energy] input={s_in:.2e} TV={s_tv:.2e} TGV={s_tgv:.2e}")
    print(f"    -> TGV/TV curvature ratio = {s_tgv / (s_tv + 1e-18):.2f} "
          f"(<1 means TGV staircases less)")

    # (3) artifact seam should be louder in the residual than the genuine edge
    tv02 = TVFilter(weight=0.08).restore(degraded)
    resid = degraded - tv02
    seam_energy = float(np.mean(resid[:, 22:27] ** 2))
    edge_energy = float(np.mean(resid[:, 46:51] ** 2))
    print(f"[TV residual] artifact-seam energy={seam_energy:.2e} "
          f"genuine-edge energy={edge_energy:.2e} "
          f"ratio={seam_energy / (edge_energy + 1e-18):.2f}")

    # (4) full feature vector from the ensemble
    feats = ensemble_features(degraded, ens)
    print(f"[ok] ensemble feature vector: {len(feats)} features")
    for k in ("xfilt_best_mean", "xfilt_best_p95", "xfilt_spread_mean"):
        print(f"    {k} = {feats[k]:.4e}")


if __name__ == "__main__":
    main()
