"""Frame-level harness: tile -> per-patch ensemble residuals -> pooled vector.

Validates:
  (1) a frame collapses to one fixed-length feature vector,
  (2) a pooled artifact feature is monotone in degradation severity (SRCC),
  (3) percentile pooling (p90) catches LOCALIZED damage that mean pooling hides.
"""

import numpy as np
from scipy.stats import spearmanr

from casrf import (
    AdaptiveGuidedFilter,
    AdaptiveTVFilter,
    AnisotropicWLSFilter,
    FrameFeatureExtractor,
    Tikhonov2Filter,
    WLSFilter,
)


def clean_frame(n=128, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n
    img = 0.3 + 0.4 * x                      # smooth gradient
    img[:, n // 2:] += 0.12                   # a genuine edge
    tex = rng.standard_normal((n, n))
    from scipy.ndimage import gaussian_filter

    img[: n // 2, : n // 2] += 0.06 * gaussian_filter(tex, 1.0)[: n // 2, : n // 2]
    return np.clip(img, 0, 1)


def add_grid_seams(img, region=None, period=16, amp=0.06):
    """Blockiness: thin ridges on a period grid (the artifact our filters attack)."""
    out = img.copy()
    h, w = img.shape
    r0, r1, c0, c1 = region if region else (0, h, 0, w)
    for c in range(c0 + period, c1, period):
        out[r0:r1, c] += amp
    for r in range(r0 + period, r1, period):
        out[r, c0:c1] += amp
    return np.clip(out, 0, 1)


def main():
    # a small, fast ensemble is enough to exercise the harness
    ens = [
        AdaptiveTVFilter(weight=0.1),
        WLSFilter(lam=15.0),
        AnisotropicWLSFilter(lam=15.0),
        AdaptiveGuidedFilter(radius=3, scale=1.0),
        Tikhonov2Filter(lam=10.0),
    ]
    fx = FrameFeatureExtractor(ens, patch_size=48, stride=40, stats=("mean", "std", "p10", "p90"))

    base = clean_frame()

    # (1) + (2) monotonicity across global severity
    sevs = [0.0, 1.0, 2.0, 3.0]
    vectors = []
    for s in sevs:
        frame = add_grid_seams(base, amp=0.02 * s) if s > 0 else base
        vectors.append(fx.extract(frame))
    keys = sorted(vectors[0].keys())
    print(f"(1) frame -> feature vector of {len(keys)} dims "
          f"({len(fx.tiler.positions((128, 128)))} patches x {len(ens)} filters pooled)")

    X = np.array([[v[k] for k in keys] for v in vectors])
    srcc = np.array([spearmanr(sevs, X[:, j]).correlation for j in range(len(keys))])
    srcc = np.nan_to_num(srcc)
    best = np.argsort(-np.abs(srcc))[:5]
    print("(2) top pooled features by |SRCC| vs severity:")
    for j in best:
        print(f"    {srcc[j]:+.3f}  {keys[j]}")
    n_mono = int((np.abs(srcc) > 0.99).sum())
    print(f"    perfectly-monotone pooled features: {n_mono}/{len(keys)}")

    # (3) localized damage: fine patch grid (many patches), SMALL corrupt spot.
    #     Only ~a few of 49 patches are hit, so the worst-region pooler must use
    #     a percentile ABOVE the clean fraction. Show the response as a sweep.
    sweep = ("mean", "p90", "p95", "p99", "max")
    fx_fine = FrameFeatureExtractor(ens, patch_size=32, stride=16, stats=sweep)
    n_fine = len(fx_fine.tiler.positions((128, 128)))
    local = add_grid_seams(base, region=(0, 32, 0, 32), amp=0.06)  # ~one 32x32 spot
    vc, vl = fx_fine.extract(base), fx_fine.extract(local)
    bases = sorted({k.split("_", 1)[1] for k in vc})

    def rel(stat, b):
        return abs(vl[f"{stat}_{b}"] - vc[f"{stat}_{b}"]) / (abs(vc[f"{stat}_{b}"]) + 1e-9)

    # the feature that responds most under max-pooling
    best_b = max(bases, key=lambda b: rel("max", b))
    print(f"(3) localized damage (one 32x32 spot, {n_fine} patches). Most-responsive "
          f"feature:\n    {best_b}")
    print("    pooling sweep (relative response; grows as percentile passes the "
          "corrupt fraction):")
    for stat in sweep:
        print(f"      {stat:>4} = {rel(stat, best_b):+.1%}")
    n_better = sum(1 for b in bases if rel("p99", b) > rel("mean", b) + 1e-6)
    print(f"    p99 beats mean sensitivity on {n_better}/{len(bases)} features")


if __name__ == "__main__":
    main()
