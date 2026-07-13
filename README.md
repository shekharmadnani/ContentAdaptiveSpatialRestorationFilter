# ContentAdaptiveSpatialRestorationFilter (CASRF)

An ensemble of **content-adaptive spatial restoration filters** applied to
**patches** of video frames. Each filter is a *pure smoothness / naturalness
prior*; the residual `r = patch - F(patch)` isolates unnatural spatial
discontinuities (from any cause: packet loss, tape transfer, transcode, severe
compression, concealment errors). The **characteristics of these residuals**
across the ensemble feed a **no-reference video quality index**.

Restoration is an *instrument*, never the deliverable.

New to the project? Start with [WALKTHROUGH.md](WALKTHROUGH.md) — a
from-first-principles mathematical explanation of every idea. See
[DESIGN.md](DESIGN.md) for the terse design rationale and
[REFERENCES.md](REFERENCES.md) for supporting papers, tutorials, and code.

## Core principle: pure-smoothness regularization

Each filter solves

```
minimize   || F(y) - y ||^2  +  lambda * ( |grad F(y)| + |grad^2 F(y)| )
           \___ fidelity ___/    \____ smoothness, OUTPUT only ____/
```

The regularizer references **only the restored output's derivatives** -- never
the degraded input's gradients. A term like `|grad F| - |grad y|` would compel
the filter to reproduce the input's *erroneous* edges (block seams, concealment
edges), which would then vanish from the residual and destroy the VQA signal.
Content-adaptivity lives in the per-filter strength/anisotropy and in the
diversity of the ensemble.

## The bank (`casrf/filters.py`)

9 families x strength ladders = 22 members. Each occupies a distinct axis so its
residual exposes a different failure of naturalness:

| Family | Prior | Order | Locality |
|---|---|---|---|
| `tv` | ROF total variation | 1st (L1) | local |
| `tgv` | total generalized variation TGV^2 | 1st+2nd (L1) | local |
| `tik2` | Tikhonov `||Laplacian F||^2` (DCT closed-form) | 2nd (L2) | global |
| `tik1` | Tikhonov `||grad F||^2` (DCT closed-form) | 1st (L2) | global |
| `pm` | Perona-Malik anisotropic diffusion | 1st | local |
| `coh` | coherence-enhancing (structure-tensor) diffusion | anisotropic | local |
| `bil` | bilateral | 0th-1st | local |
| `guided` | self-guided locally-linear | 1st | local |
| `nlm` | non-local means (self-similarity) | non-local | non-local |

## Content-adaptive filters (`casrf/content.py`, `casrf/adaptive.py`)

Each filter's scalar knob (TV weight, WLS lambda, PM kappa, guided eps) is
replaced by a **per-pixel field** derived blindly from local content by
`ContentModel`. Members: `AdaptiveTVFilter` (weighted Chambolle), `WLSFilter`
(edge-aware weighted L2 via CG -- the adaptive replacement for constant-lambda
Tikhonov), `AdaptivePeronaMalikFilter`, `AdaptiveGuidedFilter`.

The hard part is being adaptive to *content* without adapting to the
*distortion*: naively protecting coherent/high-gradient regions would shield
artifact edges (block seams, scratches) so they vanish from the residual. The
descriptor separates a natural step edge from an artifact ridge/seam by
**gradient persistence** (a real step's gradient survives averaging; a thin
seam's flips sign and cancels):

```
ridge          = coherence**2 * clip(1 - persist/activity)   # oriented, non-persistent = seam
structure_norm = (activity/(activity + k*sigma)) * (1 - ridge)
smoothing(x)   = base * (floor + (1-floor)*(1 - structure_norm))
```

Verified (`demo_adaptive.py`) vs a matched fixed filter: natural texture false
residual **0.53x** (better preserved), artifact-seam residual **7.7x** (better
attacked), artifact-vs-natural **selectivity 2.0 -> 29.4**. Known limit: a
genuinely thin natural line looks ridge-like; final genuine-vs-artifact-edge
separation is delegated to the ensemble spread + the planned learned reliability
map, not any single blind filter.

### Directional (anisotropic) adaptivity

Beyond scaling the smoothing *magnitude*, `AnisotropicWLSFilter` (tensor-weighted
L2 via CG) and `AnisotropicDiffusionFilter` (explicit tensor flow) steer the
smoothing *along* the local orientation. Anisotropy is gated by the genuine-
structure indicator `g_struct = coherence*(1-ridge)`: strong along-edge / weak
across-edge diffusion on genuine oriented structure (preserve the edge),
isotropic on seams (ridge~1) and flats so seams are still attacked across.
Verified (`demo_directional.py`): genuine oriented edge preserved better than
isotropic-adaptive (residual 0.89x) while the seam stays attacked (0.99x, i.e.
anisotropy did NOT shield it). The gain over magnitude-adaptivity is incremental
on straight edges and larger on oriented texture / curved structure; its main
role is ensemble diversity.

## Usage

```python
import numpy as np
from casrf import build_ensemble, ensemble_features

ensemble = build_ensemble(adaptive=True)    # content-adaptive members (default)
feats = ensemble_features(patch, ensemble)  # residual characteristics -> feature vector
# build_ensemble(adaptive=False) -> the 22 fixed-parameter baselines
```

`ensemble_features` returns per-filter residual characteristics (GGD tail shape,
spatial lag-1 correlation, 8x8 grid-alignment, structured-energy fraction) plus
cross-filter summaries (best per-pixel explanation, inter-filter disagreement).

## Frame -> feature vector (harness, `casrf/frame.py`)

`FrameFeatureExtractor` tiles a frame into (overlapping) patches, runs the
ensemble on each, and pools the per-patch characteristics into one frame vector.

```python
from casrf import FrameFeatureExtractor, build_ensemble

fx = FrameFeatureExtractor(build_ensemble(), patch_size=64, stride=32,
                           stats=("mean", "std", "p10", "p90", "p99"))
vec = fx.extract(frame)                 # frame -> {pooled_name: value}
# video_features(frames, fx) -> segment vector (spatial pool, then temporal pool)
```

**Pooling design rule (verified, `demo_frame.py`):** quality is dominated by the
worst regions, so pool with mean + std + high percentiles. The right percentile
must sit *above* the expected corrupt-area fraction: for a small localized
defect (~8% of patches) the response of one artifact feature was
`mean +11%, p90 +3%, p95 +28%, p99 +51%, max +62%` -- p90 misses it (its
boundary is still in the clean 92%), p95-p99/max catch it. On global severity,
124/192 pooled features were perfectly monotone (SRCC +/-1).

```
E:/Python_Workspace/envs/PythonGPU/Scripts/python.exe demo_filters.py     # fixed bank
E:/Python_Workspace/envs/PythonGPU/Scripts/python.exe demo_adaptive.py    # content-adaptive
E:/Python_Workspace/envs/PythonGPU/Scripts/python.exe demo_directional.py # anisotropic
E:/Python_Workspace/envs/PythonGPU/Scripts/python.exe demo_frame.py       # frame harness
```

## Design decisions (locked)

- **Spatial-only** (intra-frame; no temporal support).
- **Hybrid**: parametric filter structure, with learned per-pixel parameter /
  reliability prediction planned on top of these fixed-parameter baselines.
- **Blind** pixel-level defect handling (no upstream metadata).
- Discrimination of genuine vs erroneous edges comes from the **ensemble spread**
  and residual **characteristics**, not any single filter's residual magnitude.

## Roadmap

- [done] Content-adaptive filters (per-pixel parameter fields, incl. directional).
- [done] Patch tiling (overlapping) + pooling to frame/segment feature vectors.
- Swap in the fuller `features/stats.py` residual statistics from the
  AdaptiveFilters study.
- Learned control head (small CNN) predicting per-patch `lambda` / anisotropy.
- Fusion stage (ridge / monotone GBT) -> the no-reference quality index, trained
  against VMAF proxy labels on an encode/defect ladder.
