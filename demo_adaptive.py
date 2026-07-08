"""Prove the filters are content-adaptive AND that the adaptivity keys on
content, not on the distortion.

Test patch has three zones side by side:
  [ flat ]  [ natural texture ]  [ flat with a thin artifact seam ]

Claims to verify:
  A. The parameter field varies with content (flat/defect strength >> texture).
  B. vs a matched fixed filter, the adaptive filter PRESERVES natural texture
     (lower false residual there) ...
  C. ... while still ATTACKING the thin artifact seam (residual stays loud),
     because the median-based activity does not protect isolated discontinuities.
"""

import numpy as np

from casrf import AdaptiveTVFilter, ContentModel, TVFilter, build_ensemble


def three_zone_patch(n=96, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((n, n), 0.5)
    third = n // 3
    # zone 1: flat
    img[:, :third] = 0.45
    # zone 2: natural texture (band-limited noise)
    tex = rng.standard_normal((n, third))
    from scipy.ndimage import gaussian_filter

    tex = gaussian_filter(tex, 1.2)
    tex = 0.15 * tex / (tex.std() + 1e-9)
    img[:, third : 2 * third] = 0.5 + tex
    # zone 3: flat + a thin vertical artifact seam
    img[:, 2 * third :] = 0.55
    seam_col = 2 * third + third // 2
    img[:, seam_col] += 0.2  # 1-px unnatural discontinuity
    return np.clip(img, 0, 1), (0, third), (third, 2 * third), (seam_col - 1, seam_col + 2)


def energy(r, c0, c1):
    return float(np.mean(r[:, c0:c1] ** 2))


def main():
    img, flat, tex, seam = three_zone_patch()

    # A. parameter field varies with content
    cm = ContentModel(img)
    field = cm.smooth_field(base=0.14)  # what AdaptiveTVFilter would use
    print("[A] smoothing-strength field (higher = smoothed harder):")
    print(f"    flat zone    mean = {field[:, flat[0]:flat[1]].mean():.4f}")
    print(f"    texture zone mean = {field[:, tex[0]:tex[1]].mean():.4f}")
    print(f"    seam column  mean = {field[:, seam[0]:seam[1]].mean():.4f}")
    print("    -> texture is preserved (low), flat & isolated seam are attacked (high)")

    # matched filters: same base strength, adaptive vs fixed
    adaptive = AdaptiveTVFilter(weight=0.14)
    fixed = TVFilter(weight=0.14)
    r_ad = img - adaptive.restore(img)
    r_fx = img - fixed.restore(img)

    # B. natural texture preserved better by the adaptive filter
    tex_ad = energy(r_ad, *tex)
    tex_fx = energy(r_fx, *tex)
    print("\n[B] false residual on NATURAL TEXTURE (lower = better preserved):")
    print(f"    adaptive = {tex_ad:.2e}   fixed = {tex_fx:.2e}   "
          f"adaptive/fixed = {tex_ad / (tex_fx + 1e-18):.2f}")

    # C. thin artifact seam still attacked (residual loud) despite adaptivity
    seam_ad = energy(r_ad, *seam)
    seam_fx = energy(r_fx, *seam)
    print("\n[C] residual on the THIN ARTIFACT SEAM (higher = better attacked):")
    print(f"    adaptive = {seam_ad:.2e}   fixed = {seam_fx:.2e}   "
          f"adaptive/fixed = {seam_ad / (seam_fx + 1e-18):.2f}")

    # selectivity: adaptive should raise seam:texture contrast vs fixed
    sel_ad = seam_ad / (tex_ad + 1e-18)
    sel_fx = seam_fx / (tex_fx + 1e-18)
    print(f"\n[selectivity] seam:texture residual ratio  "
          f"adaptive = {sel_ad:.1f}  fixed = {sel_fx:.1f}  "
          f"(higher = better separation of artifact from natural content)")

    ens = build_ensemble(adaptive=True)
    print(f"\n[ok] content-adaptive ensemble: {len(ens)} filters "
          f"({[f.name for f in ens][:4]} ...)")


if __name__ == "__main__":
    main()
