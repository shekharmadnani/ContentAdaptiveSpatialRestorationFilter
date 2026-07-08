"""Isolate the benefit of DIRECTIONAL (anisotropic) adaptivity.

Patch: smooth background + a GENUINE diagonal step edge (oriented ~45 deg) with
mild along-edge noise, plus a thin vertical ARTIFACT seam.

Directional adaptivity should smooth ALONG the genuine edge (preserving the jump
across it -> lower residual on the edge) while still smoothing the seam
isotropically (residual stays loud). We compare, at matched strength:
  isotropic content-adaptive WLS   vs   anisotropic (directional) WLS.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from casrf import AnisotropicWLSFilter, WLSFilter


def diagonal_patch(n=96, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    img = np.where(x + y > n, 0.62, 0.40).astype(float)  # genuine diagonal step
    img += gaussian_filter(0.02 * rng.standard_normal((n, n)), 0.8)  # along-edge grain
    seam_col = n // 4
    img[:, seam_col] += 0.2  # thin vertical artifact seam (ridge)
    edge_band = np.abs(x + y - n) <= 2  # across the genuine diagonal edge
    seam_band = np.zeros((n, n), bool)
    seam_band[:, seam_col - 1 : seam_col + 2] = True
    seam_band[edge_band] = False  # keep the two regions disjoint
    return np.clip(img, 0, 1), edge_band, seam_band


def band_energy(r, mask):
    return float(np.mean(r[mask] ** 2))


def main():
    img, edge_band, seam_band = diagonal_patch()

    iso = WLSFilter(lam=20.0)
    ani = AnisotropicWLSFilter(lam=20.0)
    r_iso = img - iso.restore(img)
    r_ani = img - ani.restore(img)

    e_iso, e_ani = band_energy(r_iso, edge_band), band_energy(r_ani, edge_band)
    s_iso, s_ani = band_energy(r_iso, seam_band), band_energy(r_ani, seam_band)

    print("residual energy (matched strength, lam=20):")
    print(f"  GENUINE diagonal edge  isotropic={e_iso:.2e}  "
          f"anisotropic={e_ani:.2e}  ani/iso={e_ani / (e_iso + 1e-18):.2f}")
    print("    (<1 => directional adaptivity preserves the genuine edge better)")
    print(f"  ARTIFACT seam          isotropic={s_iso:.2e}  "
          f"anisotropic={s_ani:.2e}  ani/iso={s_ani / (s_iso + 1e-18):.2f}")
    print("    (~1 => seam still attacked; anisotropy did NOT shield it)")

    sel_iso = s_iso / (e_iso + 1e-18)
    sel_ani = s_ani / (e_ani + 1e-18)
    print(f"\nseam:edge selectivity  isotropic={sel_iso:.1f}  "
          f"anisotropic={sel_ani:.1f}  (higher = artifact better separated from "
          f"genuine oriented structure)")


if __name__ == "__main__":
    main()
