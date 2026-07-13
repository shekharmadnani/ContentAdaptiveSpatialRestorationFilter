# Content-Adaptive Spatial Restoration Filters (CASRF) — Design Document

This document captures the full design discussion and the reasoning behind every
decision, so the project can be reviewed and continued without re-deriving
context. It is deliberately explanatory rather than terse.

For a gentler, from-first-principles mathematical explanation of every idea, see
[WALKTHROUGH.md](WALKTHROUGH.md). Supporting literature, tutorials, and research
papers for every technique are collected in [REFERENCES.md](REFERENCES.md),
grouped to mirror the sections below.

---

## Table of contents

1. [Goal and framing](#1-goal-and-framing)
2. [Locked architecture decisions](#2-locked-architecture-decisions)
3. [The core principle: pure-smoothness regularization](#3-the-core-principle-pure-smoothness-regularization)
4. [What "seams" are, and why they are the crux](#4-what-seams-are-and-why-they-are-the-crux)
5. [The filter bank (fixed-parameter baselines)](#5-the-filter-bank-fixed-parameter-baselines)
6. [Residual characteristics — the VQA features](#6-residual-characteristics--the-vqa-features)
7. [Content-adaptivity: per-pixel parameter fields](#7-content-adaptivity-per-pixel-parameter-fields)
8. [Directional (anisotropic) adaptivity](#8-directional-anisotropic-adaptivity)
9. [Frame-level harness: tiling and pooling](#9-frame-level-harness-tiling-and-pooling)
10. [Assessment of additional classic filters](#10-assessment-of-additional-classic-filters)
11. [Verified results (all demos)](#11-verified-results-all-demos)
12. [File map](#12-file-map)
13. [Roadmap and open items](#13-roadmap-and-open-items)

---

## 1. Goal and framing

**The deliverable is a no-reference (NR) video quality index — not restored
video.** Restoration filters are *instruments*.

The pipeline:

```
video frame
   -> tile into overlapping (or non-overlapping) PATCHES
   -> apply an ENSEMBLE of many content-adaptive spatial restoration filters
        each filter F_i is a model of NATURAL content
   -> residual  r_i = patch - F_i(patch)      (one per filter)
   -> CHARACTERISTICS of these residuals across the ensemble
   -> pool across patches -> frame / segment feature vector
   -> fusion (ridge / monotone GBT) -> NR quality index
```

The filters restore **spatial discontinuities** caused by *any* mechanism —
packet loss, analog-tape→digital transfer, digital-tape→file transcode, severe
compression, concealment errors. The method must be **cause-agnostic**: we refuse
to build cause-specific detectors and instead collapse every cause to one
abstraction — *some pixels are untrustworthy, and a local model of what is
natural, plus the trustworthy surround, tells us what should be there.*

**Why restoration and measurement share the same models.** A filter that models
natural content produces a residual `r = y - F(y)` that is *small on natural
content* and *large on anything unnatural*. That residual is simultaneously (a)
what a restorer would use to correct the pixel and (b) the signal an NR-VQA reads
to score quality. The sibling project `AdaptiveFilters` built the measurement
half; this project reuses that machinery with restoration filters as the probes.

---

## 2. Locked architecture decisions

| Decision | Choice | Why |
|---|---|---|
| Support domain | **Spatial-only** (intra-frame) | Cleanest scope; matches "spatial discontinuities in a frame". Temporal support (motion-compensated neighbours) is a later extension. |
| Filter regime | **Hybrid** | Parametric filter structure with small CNNs planned to predict the per-pixel parameter / reliability fields. Bounded, interpretable, non-hallucinating. |
| Defect localization | **Blind from pixels** | Fully general (works on tape transfers, unknown pipelines). No upstream metadata assumed. Detection and restoration are coupled. |

Consequence honestly recorded: **spatial-only restoration of large fully-lost
regions is partially ill-posed** — unique lost content cannot be recovered
faithfully from intra-frame context. The scope is therefore: restore small-to-
medium discontinuities well; for large holes produce a bounded, confidence-
flagged fill, never a confident fabrication. For the VQA goal this is fine — the
residual still reports "this region is unexplainable / low quality".

---

## 3. The core principle: pure-smoothness regularization

Each restoration filter solves

```
minimize   || F(y) - y ||^2   +   lambda * ( |grad F(y)|  +  |grad^2 F(y)| )
           \____ data ____/        \______ smoothness, OUTPUT ONLY ______/
```

The regularizer references **only the restored output's derivatives**.

**Why it must NOT reference the input's gradients.** An earlier idea (carried over
from the AdaptiveFilters kmap/Wiener training loss) was an asymmetric "no new
edges" hinge `ReLU(|grad F| - |grad y|)`, penalising only edges the filter
*creates*. That term references the **degraded input's** gradients. In the
restoration-as-deliverable setting it protects genuine content; but here it is
**actively harmful**: the degraded input contains *erroneous* edges (block seams,
concealment edges, tape streaks), and telling the filter "don't deviate in
gradient from the input" **forces it to reproduce those erroneous edges**. They
then vanish from the residual `r = y - F(y)` and the NR-VQA loses exactly the
signal it needs.

So the filter is a **pure smoothness / naturalness prior**. Content-adaptivity
lives in (a) the per-pixel regularisation strength / anisotropy and (b) the
diversity of the ensemble — never in an input-gradient-referencing penalty.

**The tension this raises, and its resolution.** A pure smoothness prior smooths
genuine edges too, so a *single* filter's residual cannot separate quality from
content. Discrimination is recovered three ways, none of which peek at the input
gradients:

1. **Content-adaptive weighting** — smooth flats hard, preserve extended natural
   structure (Section 7).
2. **Ensemble spread** — natural content is explained by at least one filter;
   artifacts by none. The cross-filter pattern is where isolation lives.
3. **Residual characteristics, not energy** — natural texture residual is
   stochastic/GGD-like; artifact residual is structured (grid-aligned, streaky).
   Features read shape and coherence, not magnitude.

---

## 4. What "seams" are, and why they are the crux

A **seam** is a thin, abrupt, *artificial* spatial discontinuity — a line/edge
where two regions that should join smoothly instead meet with a visible step or
ridge. It is **not** a real scene edge.

Sources mapped to the cause list:

- **Severe compression** -> block-boundary seams (8x8 / 16x16 transform block
  edges become visible, grid-aligned).
- **Packet loss / concealment** -> concealment seams at the border between a
  concealed (copied/interpolated) region and the correct surround.
- **Analog tape / transfer** -> head-switching lines, dropout streaks.
- **Splice / stitch** boundaries from editing or format conversion.

**Seam vs genuine edge — the gradient profile:**

```
natural step edge:          artifact seam (ridge/spike):
   ____                          _
  /                          ___/ \___
_/
one-sided, PERSISTENT        up-then-down, CANCELS under averaging, thin
```

**Why seams are the hard case.** Locally a seam looks like a strong, coherent,
oriented edge — so any naive "preserve strong edges" rule *shields* it, the
filter reproduces it, and it disappears from the residual (killing the quality
signal). Defeating this shielding is the central problem the content descriptors
had to solve (Section 7).

---

## 5. The filter bank (fixed-parameter baselines)

9 families x strength ladders = 22 fixed-parameter members. Each occupies a
distinct axis so its residual exposes a different failure of naturalness. These
are the *baselines*; the default ensemble is the content-adaptive one (Section 7).

| Family | Prior encoded | Order | Locality | Residual loud on |
|---|---|---|---|---|
| `tv` (TV/ROF, Chambolle) | `min\|\|F-y\|\|^2 + lam\|grad F\|_1` | 1st (L1) | local | ringing, texture, block seams |
| `tgv` (TGV^2, Chambolle-Pock) | `\|grad F\|_1 + \|grad^2 F\|_1` jointly | 1st+2nd | local | **direct match** to the regularizer; no staircasing |
| `tik2` (DCT closed-form) | `min\|\|F-y\|\|^2 + lam\|Laplacian F\|^2` | 2nd (L2) | global | curvature/banding |
| `tik1` (DCT closed-form) | `\|grad F\|^2` (Gaussian-like) | 1st (L2) | global | broadband detail |
| `pm` (Perona-Malik) | adaptive diffusivity `g(\|grad F\|)` | 1st | local | edges vs flats |
| `coh` (structure-tensor diffusion) | smooth ALONG orientation | anisotropic | local | lines, streaks, jaggies |
| `bil` (bilateral) | range+space kernel | 0-1st | local | noise / grain |
| `guided` (self-guided) | locally-linear `F approx aI+b` | 1st | local | flats, gentle discontinuities |
| `nlm` (non-local means) | patch self-similarity | non-local | non-local | non-repeating structure |

TGV is the most on-point (it *is* the first+second-order smoothness magnitude).
Tikhonov-1/2 are solved exactly in the DCT (Neumann) domain — no iteration, no
boundary error — because a constant-coefficient Laplacian is diagonalised by the
DCT.

---

## 6. Residual characteristics — the VQA features

For each patch and filter, `r = patch - F(patch)`. We never threshold or rectify
`r`; its *shape* is the signal. Per-residual features (`casrf/residual.py`):

- `mad`, `std`, `energy` — magnitude summaries.
- `ggd_rho = E[|r|]^2 / E[r^2]` — scale-invariant GGD tail-shape proxy
  (Gaussian ~0.637, Laplacian ~0.5; smaller = heavier tails). No fit needed.
- `kurt` — kurtosis.
- `lag1_h`, `lag1_v` — spatial lag-1 correlation (structured vs white).
- `grid_ratio` — mean `|r|` on the 8x8 grid lines vs off it (blockiness cue).
- `struct_frac` — fraction of residual energy surviving a 3x3 smoothing
  (structured-ness).

Plus **cross-filter** summaries per patch:

- `xfilt_best_mean`, `xfilt_best_p95` — per-pixel *best* explanation any filter
  offers (min residual energy across the ensemble).
- `xfilt_spread_mean` — inter-filter disagreement.

The AdaptiveFilters `features/stats.py` (GGD fit, Immerkaer noise, orthogonality)
is a drop-in richer replacement planned for later.

---

## 7. Content-adaptivity: per-pixel parameter fields

**Motivation.** The fixed baselines use *global constant* knobs — they are not
truly content-adaptive. Making them adaptive means replacing each scalar knob
with a **spatially-varying field** estimated blindly from local content.

**The hard part: adapt to CONTENT, not to the DISTORTION.** Naively protecting
high-gradient / coherent regions shields artifact seams (Section 4). The
descriptors must therefore key on *content structure* while treating an isolated
unnatural discontinuity like flat region (so it is smoothed hard and stays loud
in the residual).

### Descriptors (`casrf/content.py::ContentModel`)

Given a patch `u`:

- **Noise** (robust, Immerkaer Laplacian + MAD):
  `sigma = 1.4826 * median(|K * u|) / 6`, `K` the 3x3 Laplacian.
- **Activity** (extended structure): box-average of gradient magnitude
  `activity = box( |grad(gauss(u))| )`.
- **Persistence** (step-like, one-sided): magnitude of box-averaged *signed*
  gradient `persist = |box(grad_x), box(grad_y)|`. A genuine step keeps its sign
  under averaging (persist ~ activity); a thin seam's gradient flips sign and
  cancels (persist << activity).
- **Structure tensor** -> orientation `theta` (the across-edge / max-gradient
  direction) and `coherence` in [0,1] (1 = strongly oriented).

### The seam/edge separator (the key idea)

```
ridge          = coherence^2 * clip(1 - persist/activity, 0, 1)
structure_norm = (activity / (activity + k*sigma)) * (1 - ridge)
g_struct       = coherence * (1 - ridge)
```

- `ridge` fires on **strongly-oriented but non-persistent** structure = seams /
  scratches. The `coherence^2` gate keeps *moderately*-coherent natural texture
  protected while still catching a near-ideal seam.
- `structure_norm` in [0,1): ~0 on flats AND on seams (attack them), ~1 on
  extended natural structure (preserve).
- `g_struct`: the genuine-oriented-structure indicator that drives anisotropy
  (Section 8).

### Parameter fields

```
smooth_field(base, floor)   = base * (floor + (1-floor)*(1 - structure_norm))
preserve_weight(floor)      = floor + (1-floor)*(1 - structure_norm)
```

`smooth_field` ~= `base` in flats / on seams (attack), `base*floor` on genuine
structure (preserve).

### Content-adaptive filters (`casrf/adaptive.py`)

| Filter | Adaptive knob -> field |
|---|---|
| `AdaptiveTVFilter` | per-pixel TV weight `g(x)` (weighted Chambolle) |
| `WLSFilter` | edge-aware weighted-L2 gradient penalty (CG); adaptive replacement for constant-lambda Tikhonov |
| `AdaptivePeronaMalikFilter` | per-pixel contrast threshold `kappa(x)` |
| `AdaptiveGuidedFilter` | noise-calibrated `eps(x)` |

**Known limit (recorded honestly):** a genuinely *thin natural line* (cable,
branch) looks ridge-like and will be over-smoothed. A single blind filter cannot
perfectly separate a thin natural line from a scratch; final separation is
delegated to the ensemble spread + the planned learned reliability map.

---

## 8. Directional (anisotropic) adaptivity

Beyond scaling the smoothing *magnitude*, steer it *along* the local orientation:
smooth along a genuine edge (preserve the jump across it), stay isotropic on
seams and flats (so seams are still attacked across).

Anisotropy is **gated by `g_struct`** so it appears only on genuine oriented
structure. The diffusion/penalty tensor in the (across, along) eigenframe:

```
along  eigenvalue = strength
across eigenvalue = strength * (1 - g_struct)     # -> 0 on genuine edges (preserve)
```

Filters:

- `AnisotropicWLSFilter` — tensor-weighted L2, `min\|\|F-y\|\|^2 + lam * grad(F)^T W(x) grad(F)`,
  solved exactly by CG. `W` penalises along-edge gradients but not across genuine
  edges.
- `AnisotropicDiffusionFilter` — explicit tensor flow `u_t = div(D grad u)`.

**Honest note on magnitude of the win.** On a straight step the gain over
magnitude-adaptivity is small (magnitude-adaptivity already backs off at strong
edges). Directionality pays off more on oriented texture and curved structure;
its durable value is **ensemble diversity**. Crucially it did **not** reintroduce
seam-shielding (verified, Section 11).

---

## 9. Frame-level harness: tiling and pooling

`casrf/frame.py`:

- `to_luma01` — any frame (uint8/float, gray/RGB) -> luma in [0,1].
- `PatchTiler(patch_size, stride)` — overlapping (stride < size) or not, with
  trailing-edge coverage.
- `FrameFeatureExtractor` — tiles, runs the ensemble per patch, pools per-patch
  characteristics into one frame vector. Supports `max_patches` subsampling.
- `video_features` — spatial-pool per frame, then temporal-pool across frames ->
  segment vector.

**Pooling design rule (the important part).** Video quality is dominated by the
**worst regions**, so pool each feature with mean + std + high percentiles. The
right percentile must sit **above the expected corrupt-area fraction**:

- For a small localized defect (~8% of patches), one artifact feature responded
  `mean +11%, p90 +3%, p95 +28%, p99 +51%, max +62%`.
- p90 *misses* it because its boundary is still inside the clean 92%. p95-p99/max
  catch it.

So `_POOLERS` provides `mean, std, p10, p50, p90, p95, p99, max`; choose the high
percentile to match how sparse the expected damage is.

---

## 10. Assessment of additional classic filters

Question asked: which classic filters can be made content-adaptive and are worth
adding? The criterion is **new, well-aligned residual signature** + **role fit**
(a smoother/predictor, not a sharpener). Drivers already exist in `ContentModel`.

| Filter | How to make it adaptive | Verdict |
|---|---|---|
| **Median** | window `w(x)` from `structure_norm`; directional median; switching median | **Add — strong.** New axis (order statistic); removes thin seams by construction so it **cannot shield** them. Best for impulsive tape/packet-loss damage. |
| **Morphological** | adaptive structuring element (amoeba); opening/closing size from `structure_norm` | **Add — good.** New axis (shape/rank), **asymmetric** (bright vs dark) -> catches one-sided concealment fills. |
| **Blindspot** | predict each pixel from its neighbourhood *excluding the centre* (classical leave-one-out, or learned Noise2Void) | **Add — highest alignment.** Residual = "how surprising is this pixel given its natural surround" = the reliability signal. This IS the learned-control tier. |
| **Wavelet** | subband threshold `tau(x,band)` from local noise; bivariate shrinkage | **Add with care.** New axis (transform sparsity), but a strong seam coefficient survives -> **shielding risk**; must ridge-gate. |
| **DCT** | per-block keep-K / per-coefficient Wiener gains from local SNR | **Maybe.** Adaptive, but an on-grid 8x8 block-DCT filter can **reproduce blockiness** -> must offset/overlap blocks. |
| **Bilateral** | `sigma_color(x)` from noise, `sigma_spatial(x)` from scale | Already in bank; **incremental**. |
| **Gaussian** | spatially-varying `sigma(x)`; oriented Gaussian | **Redundant** (~ Tikhonov-1 / WLS / anisotropic diffusion). |
| **Laplacian** | `lam(x)` second-order smoothness | **Redundant** (= Tikhonov-2) or a sharpener (wrong role). |
| **Unsharp** | adaptive gain `lam(x)` | **Wrong role** — a sharpener; amplifies discontinuities. Only a diagnostic probe, not a naturalness member. |

**Recommendation:** add **Median** and **Morphological** (clean wins, no
shielding) and the classical **leave-one-out Blindspot** (doorway to the learned
tier). Admit Wavelet only ridge-gated and DCT only with offset blocks. Best done
via a **redundancy/ablation diagnostic** (inter-filter residual correlation +
marginal quality signal on held-out content) so filters are admitted on evidence,
not intuition — and existing near-duplicates can be pruned. Parsimony matters:
compute is already the bottleneck (ensemble x patches).

---

## 11. Verified results (all demos)

All numbers from synthetic patches/frames; they validate mechanism and plumbing,
not real-content accuracy (that needs the fusion stage + VMAF-proxy labels).

**`demo_filters.py` (fixed bank):**
- All members run, finite, shape-preserving; 201-dim per-patch feature vector.
- TGV avoids staircasing: ramp 2nd-difference energy TGV/TV = 0.35.
- Single-filter seam-vs-edge ratio ~1.09 — the honest floor showing one filter
  can't separate them (motivates ensemble + characteristics).

**`demo_adaptive.py` (content-adaptive) vs a matched fixed filter:**
- Natural texture false residual **0.53x** (better preserved).
- Artifact seam residual **7.7x** (better attacked).
- Artifact-vs-natural **selectivity 2.0 -> 29.4**.
- Debugging history: a first attempt (median-of-gradient) shielded line seams
  (selectivity fell to 1.3); the persistence/ridge test fixed it; `coherence^2`
  recovered texture preservation.

**`demo_directional.py` (anisotropic) vs isotropic-adaptive:**
- Genuine oriented edge residual **0.89x** (better preserved).
- Artifact seam residual **0.99x** (still attacked — anisotropy did NOT shield).

**`demo_frame.py` (harness):**
- Frame -> single vector; **124/192 pooled features perfectly monotone (SRCC +/-1)**
  with severity.
- Localized-damage percentile sweep: `mean +11%, p90 +3%, p95 +28%, p99 +51%,
  max +62%`.

---

## 12. File map

```
casrf/
  filters.py     fixed-parameter bank (9 families) + finite-difference operators
  content.py     ContentModel: blind descriptors + parameter fields
  adaptive.py    content-adaptive filters (magnitude + directional)
  residual.py    residual characteristics + cross-filter summaries
  frame.py       tiling, pooling, frame/segment feature extraction
  __init__.py    build_ensemble(adaptive=True|False) + exports
demo_filters.py       fixed-bank smoke test
demo_adaptive.py      content-adaptivity + seam/texture selectivity
demo_directional.py   anisotropic edge-preservation
demo_frame.py         frame harness: monotonicity + pooling rule
README.md             concise overview
DESIGN.md             this document
```

Run with the project interpreter:
`E:/Python_Workspace/envs/PythonGPU/Scripts/python.exe demo_*.py`
(numpy, scipy, scikit-image required.)

---

## 13. Roadmap and open items

Done:
- [x] Fixed-parameter filter bank (9 families).
- [x] Content-adaptive filters (per-pixel fields, magnitude + directional).
- [x] Frame-level tiling + pooling harness.

Next:
- [ ] Redundancy/ablation diagnostic (admit/prune filters on evidence).
- [ ] Add Median + Morphological + leave-one-out Blindspot filters.
- [ ] Swap in the richer AdaptiveFilters `features/stats.py` residual statistics.
- [ ] Learned control head (small CNN predicting the parameter fields) — the
      hybrid tier; Blindspot predictor is the natural first learned member.
- [ ] Fusion stage (ridge / monotone GBT) -> the NR quality index, trained
      against VMAF-proxy labels on an encode/defect ladder.
- [ ] Temporal extension (motion-compensated neighbours as extra reliable
      support) — currently out of scope (spatial-only).

Open questions to revisit:
- Wavelet/DCT members need ridge-gating / block-offset before they are safe.
- Large fully-lost regions remain partially ill-posed under spatial-only; the
  output-confidence map is the honest deliverable there.
