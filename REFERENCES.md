# CASRF — References, Tutorials, and Supporting Literature

Every technique used in this project traced to its primary source, with a note
on *how it supports the design* and *where it appears in the code*. Grouped to
mirror [DESIGN.md](DESIGN.md).

> Bibliographic details are given to locate each work; please verify exact
> volume/page/DOI against the publisher before formal citation.

---

## A. Variational regularization (TV, TGV, Tikhonov) — DESIGN §3, §5, §7

- **Rudin, Osher, Fatemi**, "Nonlinear total variation based noise removal
  algorithms," *Physica D: Nonlinear Phenomena*, 60(1–4):259–268, 1992.
  — The ROF model; the first-order `|grad F|` prior behind `TVFilter` /
  `AdaptiveTVFilter`.
- **A. Chambolle**, "An Algorithm for Total Variation Minimization and
  Applications," *J. Mathematical Imaging and Vision*, 20:89–97, 2004.
  — The projected-dual algorithm implemented in `AdaptiveTVFilter` (per-pixel
  weight = weighted-TV variant).
- **A. Chambolle, T. Pock**, "A first-order primal-dual algorithm for convex
  problems with applications to imaging," *J. Math. Imaging Vis.*, 40:120–145,
  2011. — The primal-dual scheme implemented in `TGVFilter`.
- **K. Bredies, K. Kunisch, T. Pock**, "Total Generalized Variation," *SIAM J.
  Imaging Sciences*, 3(3):492–526, 2010. — TGV²; the joint first+second-order
  `|grad F| + |grad² F|` prior — the direct match to the locked regularizer.
- **A. N. Tikhonov, V. Y. Arsenin**, *Solutions of Ill-Posed Problems*, Winston &
  Sons, 1977. — L2 smoothness regularization behind `Tikhonov1Filter` /
  `Tikhonov2Filter` (solved in the DCT/Neumann domain).
- **S. Bayram, M. E. Kamasak**, "Directional Total Variation," *IEEE Signal
  Processing Letters*, 19(12):781–784, 2012. — Anisotropic/directional TV; the
  variational counterpart to `AnisotropicWLSFilter` (DESIGN §8).
- **D. Strong, T. Chan**, "Edge-preserving and scale-dependent properties of
  total variation regularization," *Inverse Problems*, 19:S165–S187, 2003. —
  Rigorous analysis of *why* TV preserves edge location while reducing contrast
  by a scale-dependent amount; the reference behind WALKTHROUGH §2 (L1 vs L2).
- **M. Nikolova**, "Local strong homogeneity of a regularized estimator," *SIAM
  J. Applied Mathematics*, 61(2):633–658, 2000. — Nonsmooth (L1-type) priors
  yield piecewise-constant solutions: edge preservation *and* staircasing.
- **J. J. Koenderink**, "The structure of images," *Biological Cybernetics*,
  50:363–370, 1984; **A. Witkin**, "Scale-space filtering," *IJCAI*, 1983. —
  Dirichlet-energy (L2) gradient flow = heat equation = Gaussian scale space;
  the mathematical reason L2 smoothing blurs edges.

Unified textbooks:
- **T. Chan, J. Shen**, *Image Processing and Analysis: Variational, PDE,
  Wavelet, and Stochastic Methods*, SIAM, 2005.
- **G. Aubert, P. Kornprobst**, *Mathematical Problems in Image Processing: PDEs
  and the Calculus of Variations*, Springer, 2006.

---

## B. PDE / diffusion filtering & the structure tensor — DESIGN §5, §7, §8

- **P. Perona, J. Malik**, "Scale-Space and Edge Detection Using Anisotropic
  Diffusion," *IEEE TPAMI*, 12(7):629–639, 1990. — Adaptive-diffusivity flow
  behind `PeronaMalikFilter` / `AdaptivePeronaMalikFilter`.
- **J. Weickert**, *Anisotropic Diffusion in Image Processing*, Teubner, 1998
  (book). — The tensor-driven diffusion framework behind
  `AnisotropicDiffusionFilter`.
- **J. Weickert**, "Coherence-Enhancing Diffusion Filtering," *Int. J. Computer
  Vision*, 31(2–3):111–127, 1999. — Smoothing *along* structure; the basis for
  `CoherenceDiffusionFilter` and the `g_struct`-gated anisotropy.
- **W. Förstner, E. Gülch** (1987) and **J. Bigün, G. Granlund**, "Optimal
  orientation detection of linear symmetry," *ICCV*, 1987. — The structure
  tensor used for orientation `theta` and `coherence` in `ContentModel`.

---

## C. Edge-preserving smoothing (bilateral, guided, WLS, non-local) — DESIGN §5, §7

- **C. Tomasi, R. Manduchi**, "Bilateral Filtering for Gray and Color Images,"
  *ICCV*, 1998, pp. 839–846. — `BilateralFilter`.
- **K. He, J. Sun, X. Tang**, "Guided Image Filtering," *ECCV* 2010; extended
  *IEEE TPAMI*, 35(6):1397–1409, 2013. — `GuidedFilter` / `AdaptiveGuidedFilter`.
- **Z. Li, J. Zheng, Z. Zhu, W. Yao, S. Wu**, "Weighted Guided Image Filtering,"
  *IEEE TIP*, 24(1):120–129, 2015. — Noise-calibrated `eps(x)` idea in
  `AdaptiveGuidedFilter`.
- **Z. Farbman, R. Fattal, D. Lischinski, R. Szeliski**, "Edge-Preserving
  Decompositions for Multi-Scale Tone and Detail Manipulation," *ACM TOG
  (SIGGRAPH)*, 27(3), 2008. — Weighted-least-squares smoothing behind `WLSFilter`
  / `AnisotropicWLSFilter`.
- **A. Buades, B. Coll, J.-M. Morel**, "A non-local algorithm for image
  denoising," *CVPR*, 2005; and "A review of image denoising algorithms, with a
  new one," *Multiscale Model. Simul.*, 4(2):490–530, 2005. — `NLMeansFilter`.

---

## D. Order-statistic & morphological filters (candidates) — DESIGN §10

- **T. S. Huang, G. J. Yang, G. Y. Tang**, "A fast two-dimensional median
  filtering algorithm," *IEEE TASSP*, 27(1):13–18, 1979. — Median filtering.
- **H. Hwang, R. A. Haddad**, "Adaptive Median Filters: New Algorithms and
  Results," *IEEE TIP*, 4(4):499–502, 1995. — Content-adaptive window median
  (the "add Median, made adaptive" candidate).
- **J. Serra**, *Image Analysis and Mathematical Morphology*, Academic Press,
  1982. — Foundation of morphological filtering.
- **R. Lerallut, É. Decencière, F. Meyer**, "Image filtering using morphological
  amoebas," *Image and Vision Computing*, 25(4):395–404, 2007. — Adaptive
  (content-following) structuring elements — the adaptive Morphological candidate.

---

## E. Transform-domain shrinkage (wavelet, DCT) — DESIGN §10

- **D. L. Donoho, I. M. Johnstone**, "Ideal spatial adaptation by wavelet
  shrinkage," *Biometrika*, 81(3):425–455, 1994; and **D. Donoho**, "De-noising
  by soft-thresholding," *IEEE Trans. Information Theory*, 41(3):613–627, 1995.
  — Wavelet shrinkage; the sparsity prior of the Wavelet candidate.
- **S. G. Chang, B. Yu, M. Vetterli**, "Adaptive Wavelet Thresholding for Image
  Denoising and Compression" (BayesShrink), *IEEE TIP*, 9(9):1532–1546, 2000.
  — Content-adaptive (data-driven) subband thresholds.
- **L. Şendur, I. W. Selesnick**, "Bivariate Shrinkage Functions for
  Wavelet-Based Denoising Exploiting Interscale Dependency," *IEEE TSP*,
  50(11):2744–2756, 2002. — Locally-adaptive shrinkage.
- **K. Dabov, A. Foi, V. Katkovnik, K. Egiazarian**, "Image Denoising by Sparse
  3-D Transform-Domain Collaborative Filtering" (BM3D), *IEEE TIP*,
  16(8):2080–2095, 2007. — Transform-domain collaborative filtering (low-rank /
  DCT candidate and the non-local-group axis).
- **L. P. Yaroslavsky**, sliding-window DFT/DCT local adaptive restoration
  (1980s–1996). — Classic DCT-domain denoising; note the on-grid block caveat in
  DESIGN §10 (a block-DCT filter can reproduce blockiness).

---

## F. Self-supervised / learned denoising (blind-spot, learned control) — DESIGN §10, §13

- **J. Lehtinen et al.**, "Noise2Noise: Learning Image Restoration without Clean
  Data," *ICML*, 2018.
- **A. Krull, T.-O. Buchholz, F. Jug**, "Noise2Void – Learning Denoising from
  Single Noisy Images," *CVPR*, 2019. — The blind-spot predictor; residual =
  "surprise given the natural surround" = the reliability signal (the flagship
  learned member).
- **S. Laine, T. Karras, J. Lehtinen, T. Aila**, "High-Quality Self-Supervised
  Deep Image Denoising," *NeurIPS*, 2019.
- **K. Zhang, W. Zuo, Y. Chen, D. Meng, L. Zhang**, "Beyond a Gaussian Denoiser:
  Residual Learning of Deep CNN for Image Denoising" (DnCNN), *IEEE TIP*,
  26(7):3142–3155, 2017. — Reference for the learned control head / residual
  learning.

---

## G. Noise estimation — DESIGN §7 (ContentModel)

- **J. Immerkær**, "Fast Noise Variance Estimation," *Computer Vision and Image
  Understanding*, 64(2):300–302, 1996. — The Laplacian-kernel + robust-statistic
  noise estimate `sigma` used to calibrate the parameter fields.

---

## H. No-reference IQA/VQA, natural-scene statistics, residual modeling — DESIGN §1, §6

- **M. K. Sharifi, A. Leon-Garcia**, "Estimation of shape parameter for
  generalized Gaussian distributions in subband decompositions of video," *IEEE
  TCSVT*, 5(1):52–56, 1995. — GGD modeling of natural sub-band/residual
  statistics; behind the `ggd_rho` residual feature.
- **S. Mallat**, "A theory for multiresolution signal decomposition: the wavelet
  representation," *IEEE TPAMI*, 11(7):674–693, 1989. — GGD behavior of natural
  image coefficients.
- **A. Mittal, A. K. Moorthy, A. C. Bovik**, "No-Reference Image Quality
  Assessment in the Spatial Domain" (BRISQUE), *IEEE TIP*, 21(12):4695–4708,
  2012. — NSS-based NR-IQA; the paradigm this project follows (statistics of a
  naturalness residual → quality).
- **A. Mittal, R. Soundararajan, A. C. Bovik**, "Making a 'Completely Blind'
  Image Quality Analyzer" (NIQE), *IEEE Signal Processing Letters*,
  20(3):209–212, 2013. — Unsupervised (no-MOS) naturalness distance; the model
  for the naturalness anchor.
- **Z. Li, A. Aaron, I. Katsavounidis, A. Moorthy, M. Manohara** (Netflix),
  "Toward A Practical Perceptual Video Quality Metric" (VMAF), Netflix Technology
  Blog, 2016; open source: github.com/Netflix/vmaf. — The proxy-label source for
  the planned fusion stage.

---

## I. Spatial/temporal quality pooling — DESIGN §9

- **J. Park, K. Seshadrinathan, S. Lee, A. C. Bovik**, "Video Quality Pooling
  Adaptive to Perceptual Distortion Severity," *IEEE TIP*, 22(2):610–620, 2013.
  — Worst-region / severity-adaptive pooling; the basis for the high-percentile
  pooling rule verified in `demo_frame.py`.
- **A. K. Moorthy, A. C. Bovik**, "Visual Importance Pooling for Image Quality
  Assessment," *IEEE J. Sel. Topics in Signal Processing*, 3(2):193–201, 2009.
  — Non-uniform spatial pooling motivation.

---

## J. Coding artifacts & error concealment (the defects being restored) — DESIGN §4

- **Y. Wang, Q.-F. Zhu**, "Error Control and Concealment for Video Communication:
  A Review," *Proceedings of the IEEE*, 86(5):974–997, 1998. — Packet loss /
  concealment seams.
- **P. List, A. Joch, J. Lainema, G. Bjøntegaard, M. Karczewicz**, "Adaptive
  Deblocking Filter," *IEEE TCSVT*, 13(7):614–619, 2003. — H.264 blocking seams
  and the in-loop deblocker.
- **C.-M. Fu et al.**, "Sample Adaptive Offset in the HEVC Standard," *IEEE
  TCSVT*, 22(12):1755–1764, 2012. — SAO / ringing (companion to the SAO probe).
- **S. Midtskogen, J.-M. Valin**, "The AV1 Constrained Directional Enhancement
  Filter (CDEF)," *ICASSP*, 2018. — Directional coding-artifact restoration
  (companion to the directional/coherence filters).

---

## K. Tutorials & software (with runnable code)

- **IPOL — Image Processing On Line** (ipol.im): peer-reviewed articles *with
  reference C/Python code and online demos* for TV/Chambolle, TGV, Non-Local
  Means, Bilateral, BM3D, and more. The best single source to cross-check the
  implementations here.
- **scikit-image** `skimage.restoration` documentation — `denoise_tv_chambolle`,
  `denoise_bilateral`, `denoise_nl_means`, `denoise_wavelet` (used directly in
  `filters.py`).
- **OpenCV** documentation — bilateral filtering, morphology, guided filter
  (ximgproc).
- **SciPy** `scipy.ndimage` (uniform/gaussian/median filters, convolution) and
  `scipy.fft` (DCT, used for the closed-form Tikhonov solvers) and
  `scipy.sparse.linalg.cg` (used for WLS).
- **R. Szeliski**, *Computer Vision: Algorithms and Applications*, 2nd ed., 2022
  (free online) — chapters on linear/non-linear filtering and regularization.
- **A. Bovik (ed.)**, *The Essential Guide to Image Processing*, Academic Press,
  2009; and the **UT Austin LIVE Lab** IQA/VQA databases and code.

---

## How the citations map to the locked design principles

- **Pure-smoothness regularizer (no input-gradient difference)** — grounded in
  the ROF/TGV variational tradition (§A): the prior is a function of the *output*
  only. Referencing the input's gradients is a *fidelity/guidance* choice, which
  we deliberately reject for the reasons in DESIGN §3.
- **Naturalness residual → quality** — the NSS/NR-IQA lineage (§H): natural
  content has predictable (GGD) statistics; deviations localize distortion.
- **Content-adaptivity that does not shield seams** — combines the structure
  tensor (§B) with a persistence test; the "protect only genuine structure"
  intuition is shared with coherence-enhancing diffusion (§B) and directional TV
  (§A), while the *non-persistence* seam test is the project's own addition.
