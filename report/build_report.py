"""Assemble the CASRF project report (research-paper style) into a PDF.

Equations and figures are pre-rendered PNGs (see make_figures.py). Text is laid
out with reportlab Platypus. Run make_figures.py first.
"""

import os

from PIL import Image as PILImage
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
OUT = os.path.join(HERE, "CASRF_Project_Report.pdf")

MARGIN = 0.9 * inch
USABLE = letter[0] - 2 * MARGIN

ss = getSampleStyleSheet()
SERIF = "Times-Roman"
SERIF_B = "Times-Bold"
SERIF_I = "Times-Italic"
DARK = colors.HexColor("#1f3d5c")
title_style = ParagraphStyle("t", parent=ss["Title"], fontName=SERIF_B,
                             fontSize=18, leading=22, spaceAfter=4,
                             textColor=colors.HexColor("#16233a"))
author_style = ParagraphStyle("a", parent=ss["Normal"], fontName=SERIF,
                              alignment=TA_CENTER, fontSize=11.5, leading=15,
                              spaceAfter=1)
sub_style = ParagraphStyle("s", parent=ss["Normal"], fontName=SERIF,
                           alignment=TA_CENTER, fontSize=9.5, leading=13,
                           textColor=colors.HexColor("#555555"), spaceAfter=12)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName=SERIF_B, fontSize=13,
                    leading=16, spaceBefore=13, spaceAfter=5, textColor=DARK)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName=SERIF_B, fontSize=11,
                    leading=13, spaceBefore=8, spaceAfter=3,
                    textColor=colors.HexColor("#2c5178"))
body = ParagraphStyle("b", parent=ss["Normal"], fontName=SERIF, fontSize=10.3,
                      leading=14.3, alignment=TA_JUSTIFY, spaceAfter=6)
abstract_style = ParagraphStyle("ab", parent=body, leftIndent=20, rightIndent=20,
                                fontSize=9.8, leading=13.4, textColor=colors.black)
caption = ParagraphStyle("c", parent=ss["Normal"], fontName=SERIF_I, fontSize=8.7,
                         leading=11.2, alignment=TA_CENTER,
                         textColor=colors.HexColor("#444444"),
                         spaceBefore=3, spaceAfter=10)
ref_style = ParagraphStyle("r", parent=ss["Normal"], fontName=SERIF, fontSize=8.7,
                           leading=11.6, leftIndent=16, firstLineIndent=-16,
                           spaceAfter=3)

story = []


def P(text, style=body):
    story.append(Paragraph(text, style))


def eq(name, frac=0.66):
    _img("eq_" + name, frac, center=True, space=(4, 8))


def figure(name, frac, cap):
    _img(name, frac, center=True, space=(6, 0))
    story.append(Paragraph(cap, caption))


def _img(name, frac, center=False, space=(0, 0)):
    path = os.path.join(ASSETS, name + ".png")
    pw, ph = PILImage.open(path).size
    w = USABLE * frac
    h = w * ph / pw
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER" if center else "LEFT"
    story.append(Spacer(1, space[0]))
    story.append(img)
    story.append(Spacer(1, space[1]))


def table(data, col_fracs, header=True):
    widths = [USABLE * f for f in col_fracs]
    t = Table(data, colWidths=widths, hAlign="CENTER")
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#1f3d5c")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.HexColor("#999999")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#f4f7fb")]),
    ]
    if header:
        style += [("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                  ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1f3d5c"))]
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 10))


# =====================================================================
# Front matter
# =====================================================================

story.append(Paragraph(
    "Content-Adaptive Spatial Restoration Filters for "
    "No-Reference Video Quality Assessment", title_style))
story.append(Paragraph("A Generational Study of the Filter Bank", author_style))
story.append(Spacer(1, 4))
story.append(Paragraph("Shekhar Madnani", author_style))
story.append(Paragraph(
    "Project Report &mdash; July 2026<br/>"
    '<link href="https://github.com/shekharmadnani/ContentAdaptiveSpatialRestorationFilter" '
    'color="#1f5fbf">github.com/shekharmadnani/ContentAdaptiveSpatialRestorationFilter</link>',
    sub_style))

P("<b>Abstract.</b> We present a no-reference (NR) video quality assessment "
  "method built on an ensemble of content-adaptive spatial restoration filters. "
  "Rather than output restored video, each filter serves as an instrument: it is "
  "a model of natural image content, and the residual between a patch and its "
  "restoration isolates unnatural spatial discontinuities arising from any cause "
  "&mdash; severe compression, packet loss, concealment errors, or analog-tape "
  "transfer. We develop the filter bank across three generations: (1) a "
  "fixed-parameter bank spanning nine complementary smoothness priors; (2) "
  "content-adaptive filters whose per-pixel parameter fields are estimated "
  "blindly, including a novel <i>persistence-based ridge test</i> that lets the "
  "filters distinguish genuine edges from artifact seams so seams are removed "
  "(and thus made visible in the residual) rather than preserved; and (3) "
  "directional (anisotropic) filters that steer smoothing along genuine "
  "structure. A patch-tiling and percentile-pooling stage maps a frame to a "
  "single feature vector. On synthetic benchmarks the content-adaptive bank "
  "improves artifact-vs-natural selectivity from 2.0 to 29.4 over a matched "
  "fixed filter, and 124/192 pooled features are perfectly rank-correlated with "
  "degradation severity. We discuss the mathematical basis of every design "
  "choice and outline the path to a learned control head and a trained fusion "
  "index.", abstract_style)

# =====================================================================
# 1. Introduction
# =====================================================================

P("1. Introduction", h1)
P("Assessing the quality of a decoded video without access to a pristine "
  "reference is a central problem in streaming, archival, and broadcast "
  "pipelines. Full-reference metrics such as VMAF [3] require the master; "
  "no-reference (NR) metrics must instead judge quality from the distorted "
  "signal alone. The dominant NR paradigm exploits <i>natural scene statistics</i> "
  "(NSS): natural images obey regular statistical laws, and distortions perturb "
  "them in measurable ways [1, 2, 24].")
P("This project applies that paradigm through <i>restoration</i>. We take small "
  "patches of a frame, pass each through an ensemble of content-adaptive "
  "smoothing filters, and read the <i>residuals</i> they leave behind. Because "
  "each filter models natural content, its residual is small where the patch is "
  "natural and large where it is not &mdash; so the residual localizes and "
  "quantifies damage. The restored images are never an output; they are "
  "instruments for measurement. The final deliverable is a single NR quality "
  "index per frame or segment.")
P("The defects we target are <i>spatial discontinuities</i> from any cause: "
  "block-boundary seams from severe compression [25, 26], concealment seams from "
  "packet loss [28], directional coding artifacts [27], and streaks from analog "
  "transfer. The method is deliberately cause-agnostic. Figure 1 shows the "
  "pipeline.")
figure("fig_pipeline", 0.98,
       "Fig. 1  The CASRF pipeline. A frame is tiled into patches; an ensemble "
       "of content-adaptive filters produces residuals; the residual "
       "characteristics are pooled into a no-reference quality index. Restoration "
       "is an instrument, never the deliverable.")

P("We contribute: (i) a principled filter bank spanning complementary priors; "
  "(ii) a blind content-adaptivity mechanism that avoids the failure of shielding "
  "artifact edges; (iii) directional adaptivity gated by a genuine-structure "
  "indicator; and (iv) a percentile-pooling rule matched to damage sparsity. We "
  "present the bank as three <i>generations</i> of increasing sophistication.")

# =====================================================================
# 2. Related work
# =====================================================================

P("2. Related Work", h1)
P("<b>NR quality assessment.</b> BRISQUE [1] and NIQE [2] model NSS in the "
  "spatial domain; VMAF [3] is a widely used full-reference proxy we adopt for "
  "training labels. Generalized-Gaussian modeling of sub-band coefficients [24] "
  "underpins our residual shape features.")
P("<b>Edge-preserving smoothing and regularization.</b> Total variation (TV) "
  "[4] and its solvers [5] preserve edges while removing oscillations; total "
  "generalized variation (TGV) [7] avoids TV staircasing; Tikhonov regularization "
  "[8] is the classical L2 smoother. Perona&ndash;Malik [9] and coherence-"
  "enhancing diffusion [10] are the PDE counterparts. The bilateral [11], guided "
  "[12], weighted-least-squares [14], and non-local-means [13] filters complete "
  "the edge-preserving family. Strong and Chan [16] and Nikolova [17] analyze "
  "precisely why L1 priors preserve edges.")
P("<b>Coding artifacts.</b> In-loop deblocking [25], sample-adaptive offset [26], "
  "and the constrained directional enhancement filter [27] target exactly the "
  "discontinuities our residuals must expose; error-concealment [28] produces "
  "the seams we model. <b>Learned denoising.</b> Self-supervised blind-spot "
  "networks [23] predict a pixel from its surround &mdash; a natural future "
  "learned member and reliability estimator.")

# =====================================================================
# 3. Core principle
# =====================================================================

P("3. Core Principle: Restore to Reveal", h1)
P("Let a patch be y and a filter output F(y). The residual is:")
eq("residual", 0.42)
P("If F models natural content, r is small on natural regions and large on "
  "damage. Every filter minimizes the same energy &mdash; a data (fidelity) term "
  "plus a pure-smoothness regularizer on the <i>output only</i>:")
eq("objective", 0.82)
P("<b>Why the regularizer must not reference the input's gradients.</b> A term "
  "penalizing the difference between the output and input gradients (e.g. "
  "(|&nabla;F|&minus;|&nabla;y|)<super>2</super>) would drive the filter to "
  "reproduce the input's <i>erroneous</i> edges (block seams, concealment edges). "
  "Those edges would then vanish from r, destroying the quality signal. The prior "
  "must therefore be a function of the output's derivatives alone.")
P("<b>Why the bank mixes L1 and L2.</b> Consider an intensity jump of height h "
  "spread over k pixels; each of the k gradients has magnitude h/k. The two "
  "regularizers cost:")
eq("l1l2", 0.86)
P("The L2 (Tikhonov) cost shrinks as the jump is spread (k increases), so L2 "
  "<i>blurs</i> edges; the L1 (TV) cost is independent of k, so TV keeps sharp "
  "edges for free while still removing small oscillations [4, 16]. In the "
  "continuous limit a true jump has finite total variation but infinite Dirichlet "
  "energy, so an L2-regularized solution cannot contain an edge whereas a TV one "
  "can. Because the two priors leave <i>structurally different</i> residuals on "
  "the same content, combining them yields the ensemble diversity the quality "
  "index needs. TGV [7] adds a second-order term that avoids the staircasing to "
  "which pure TV is prone (Figure 2).")
figure("fig_staircasing", 0.68,
       "Fig. 2  On a smooth ramp, TV (L1) introduces false steps (staircasing) "
       "while TGV keeps the ramp linear. Measured second-difference energy ratio "
       "TGV/TV = 0.35.")

# =====================================================================
# 4. Generation 1
# =====================================================================

P("4. Generation 1: The Fixed-Parameter Filter Bank", h1)
P("The first generation is a bank of nine filter families, each encoding a "
  "distinct smoothness prior so that its residual exposes a different failure of "
  "naturalness (Table 1). Each family is swept over a small strength ladder, "
  "giving 22 members. The Tikhonov solvers are exact and non-iterative in the "
  "DCT (Neumann) domain; TV uses the Chambolle dual [5] and TGV the "
  "Chambolle&ndash;Pock primal&ndash;dual scheme [6].")
table([
    ["Family", "Prior encoded", "Order", "Locality"],
    ["TV / ROF [4]", "|grad F| (L1)", "1st", "local"],
    ["TGV² [7]", "|grad F| + |grad² F|", "1st+2nd", "local"],
    ["Tikhonov-2 [8]", "|Laplacian F|² (L2)", "2nd", "global"],
    ["Tikhonov-1 [8]", "|grad F|² (L2)", "1st", "global"],
    ["Perona-Malik [9]", "adaptive diffusivity", "1st", "local"],
    ["Coherence diff. [10]", "smooth along orientation", "aniso.", "local"],
    ["Bilateral [11]", "range + space kernel", "0-1st", "local"],
    ["Guided [12]", "locally-linear a I + b", "1st", "local"],
    ["Non-local means [13]", "patch self-similarity", "non-local", "non-local"],
], [0.22, 0.40, 0.20, 0.18])
P("<i>Result.</i> All members run and compose into a 201-dimensional per-patch "
  "feature vector. A single filter cannot separate a genuine edge from an "
  "artifact edge (measured seam:edge residual ratio &asymp; 1.09) &mdash; the "
  "honest floor that motivates both the ensemble and the content-adaptivity of "
  "Generation 2.")

# =====================================================================
# 5. Generation 2
# =====================================================================

P("5. Generation 2: Content-Adaptive Filters", h1)
P("The fixed bank uses global constant knobs; it is not truly content-adaptive. "
  "Generation 2 replaces each scalar knob with a per-pixel field estimated "
  "blindly from local content. The central difficulty is to adapt to "
  "<i>content</i> without adapting to the <i>distortion</i>: naively protecting "
  "high-gradient regions would shield artifact seams and erase them from the "
  "residual.")
P("<b>Content descriptors.</b> The structure tensor J (a Gaussian-averaged "
  "gradient outer product) has eigenvalues")
eq("eigen", 0.68)
P("from which we obtain coherence c (orientedness) and orientation &theta;:")
eq("coherence", 0.82)
P("A robust noise level is estimated with an Immerk&aelig;r Laplacian and the "
  "median absolute deviation [15]:")
eq("noise", 0.44)
P("<b>The seam-vs-edge test (key contribution).</b> A genuine step edge and a "
  "thin artifact seam both look locally like a coherent oriented edge. They "
  "differ in gradient <i>persistence</i>: a real step's gradient survives "
  "averaging, whereas a thin seam's gradient flips sign and cancels. With "
  "activity a (box-averaged gradient magnitude) and persistence p (magnitude of "
  "the box-averaged signed gradient), we define a ridge indicator that fires only "
  "on strongly-oriented, non-persistent structure:")
eq("ridge", 0.52)
P("The c<super>2</super> factor keeps moderately-coherent natural texture "
  "protected while catching the near-ideal seam. This yields a structure score "
  "that treats seams like flat regions (so they are smoothed hard) and a "
  "genuine-structure gate used for anisotropy:")
eq("snorm", 0.80)
P("Each filter knob then becomes a field: strong smoothing on flats and seams, "
  "gentle on genuine structure.")
eq("field", 0.78)
P("The adaptive filters are weighted TV (per-pixel Chambolle bound), weighted "
  "least squares (WLS) [14] &mdash; the adaptive L2 smoother solved as a "
  "symmetric positive-definite system by matrix-free conjugate gradients &mdash; "
  "adaptive Perona&ndash;Malik, and an adaptive guided filter:")
eq("wls", 0.56)
figure("fig_adaptive", 0.98,
       "Fig. 3  A three-zone patch (flat | natural texture | flat with a thin "
       "artifact seam). The smoothing field is low on texture (preserved) and "
       "high on the seam (attacked). Versus a matched fixed filter, the adaptive "
       "residual is quiet on texture yet loud on the seam.")
P("<i>Result.</i> Versus a matched fixed filter, the content-adaptive filter "
  "leaves 0.53&times; the false residual on natural texture (better preserved) "
  "and 7.7&times; the residual on the artifact seam (better attacked), raising "
  "artifact-vs-natural selectivity from 2.0 to 29.4.")

# =====================================================================
# 6. Generation 3
# =====================================================================

P("6. Generation 3: Directional (Anisotropic) Adaptivity", h1)
P("Generation 2 scales <i>how much</i> to smooth; Generation 3 controls "
  "<i>which direction</i>. We build a diffusion/penalty tensor with eigenvectors "
  "along and across the local orientation &theta;, with eigenvalues gated by the "
  "genuine-structure indicator so that anisotropy appears only on real edges:")
eq("tensor", 0.72)
P("On a genuine edge (g<sub>struct</sub>&asymp;1) the across-edge diffusion "
  "vanishes &mdash; smoothing runs along the edge, preserving it. On seams and "
  "flats (g<sub>struct</sub>&asymp;0) the tensor is isotropic, so seams are still "
  "attacked from all sides. This is realized as an anisotropic WLS (same CG "
  "machinery) and an explicit anisotropic diffusion. <i>Result.</i> A genuine "
  "oriented edge is preserved better than by isotropic-adaptive filtering "
  "(residual 0.89&times;) while the seam remains attacked (0.99&times;) &mdash; "
  "the anisotropy did not reintroduce seam shielding.")

# =====================================================================
# 7. Aggregation
# =====================================================================

P("7. Aggregation: Patch Tiling and Pooling", h1)
P("A frame is tiled into overlapping patches; the ensemble runs on each; the "
  "per-patch residual characteristics (magnitude summaries, generalized-Gaussian "
  "tail shape [24], spatial correlation, grid-alignment, cross-filter agreement) "
  "are pooled into one frame vector. Because video quality is dominated by the "
  "<i>worst</i> regions, pooling uses mean, standard deviation, and high "
  "percentiles. The percentile must exceed the corrupt-area fraction f: the "
  "q-quantile detects damage only when")
eq("pooling", 0.30)
P("For a small localized defect (~8% of patches) the 90th percentile therefore "
  "<i>misses</i> the damage (its boundary lies inside the clean 92%), while the "
  "95th&ndash;99th percentile and max capture it (Figure 4). This severity-"
  "adaptive pooling follows [18].")
figure("fig_pooling", 0.58,
       "Fig. 4  Response of different pooling operators to a small localized "
       "defect. The signal appears only once the percentile passes the ~8% "
       "corrupt fraction; p90 dips because its boundary sits in the clean bulk.")

# =====================================================================
# 8. Results
# =====================================================================

P("8. Experiments and Results", h1)
P("All experiments use synthetic patches and frames that validate the mechanisms "
  "and plumbing; real-content accuracy awaits the fusion stage trained on VMAF "
  "labels. Table 2 summarizes the quantitative findings.")
table([
    ["Experiment", "Metric", "Result"],
    ["TGV vs TV (ramp)", "2nd-difference energy ratio", "0.35"],
    ["Adaptive vs fixed", "texture false residual", "0.53×"],
    ["Adaptive vs fixed", "artifact-seam residual", "7.7×"],
    ["Adaptive vs fixed", "seam:texture selectivity", "2.0 → 29.4"],
    ["Directional vs isotropic", "genuine-edge residual", "0.89×"],
    ["Directional vs isotropic", "seam residual (not shielded)", "0.99×"],
    ["Frame harness", "pooled features monotone (SRCC ±1)", "124 / 192"],
    ["Pooling (localized ~8%)", "mean / p90 / p95 / p99 / max", "+11 / +3 / +28 / +51 / +62 %"],
], [0.30, 0.42, 0.28])

# =====================================================================
# 9. Discussion
# =====================================================================

P("9. Discussion and Limitations", h1)
P("The persistence/ridge test resolves the central tension of blind adaptivity, "
  "but it has a known limit: a genuinely thin natural line (a cable, a branch) "
  "looks ridge-like and will be over-smoothed. No single blind filter can "
  "perfectly separate a thin natural line from a scratch; the final separation is "
  "delegated to the ensemble spread and a planned learned reliability map. "
  "Spatial-only restoration of large fully-lost regions is also partially "
  "ill-posed &mdash; there the residual honestly reports low confidence rather "
  "than fabricating detail. Finally, compute scales with (filters &times; "
  "patches); parsimony matters, and new filters should be admitted only when a "
  "redundancy analysis shows they add independent, quality-monotone signal.")

# =====================================================================
# 10. Future work
# =====================================================================

P("10. Future Work", h1)
P("Candidate Generation-4 members occupying genuinely new axes are an "
  "adaptive median and adaptive morphological (amoeba) filter [19, 20] &mdash; "
  "order-statistic and shape-based priors that remove seams by construction &mdash; "
  "ridge-gated wavelet shrinkage [21, 22], and a leave-one-out or learned "
  "blind-spot predictor [23]. Beyond the filters, the roadmap is: a small CNN "
  "control head predicting the parameter fields (the hybrid tier); a ridge / "
  "monotone gradient-boosted fusion stage producing the quality index, trained "
  "against VMAF on an encode/defect ladder with content-grouped validation; and a "
  "motion-compensated temporal extension.")

# =====================================================================
# 11. Conclusion
# =====================================================================

P("11. Conclusion", h1)
P("We built a no-reference video quality method around an ensemble of "
  "content-adaptive spatial restoration filters, developed across three "
  "generations. Each filter is a pure smoothness prior whose residual exposes "
  "unnatural discontinuities; content-adaptivity via per-pixel fields and a "
  "persistence-based ridge test preserves genuine structure while attacking "
  "seams; directional filters refine this along orientation; and severity-aware "
  "pooling maps a frame to a quality-predictive feature vector. The mechanisms "
  "are validated on synthetic benchmarks, and the path to a trained index is "
  "clear.")

# =====================================================================
# References
# =====================================================================

P("12. Code Availability", h1)
P("The complete implementation is open-source at "
  '<link href="https://github.com/shekharmadnani/ContentAdaptiveSpatialRestorationFilter" '
  'color="#1f5fbf">github.com/shekharmadnani/ContentAdaptiveSpatialRestorationFilter</link>. '
  "The repository contains the filter package (<font name=\"Courier\">casrf/</font>: "
  "the fixed and content-adaptive banks, the directional filters, the content "
  "descriptors, and the tiling/pooling harness), reproducible demonstration "
  "scripts for every result reported here, the scripts that generate this "
  "report, and supporting documents &mdash; a from-first-principles mathematical "
  "walkthrough, a design record, and an annotated reference list. The "
  "naturalness-residual measurement machinery this project builds upon (the "
  "no-reference feature/probe framework and artifact simulation suite) is "
  "available in the sibling repository "
  '<link href="https://github.com/shekharmadnani/AdaptiveFilters" '
  'color="#1f5fbf">github.com/shekharmadnani/AdaptiveFilters</link>.')

P("References", h1)
REFS = [
    "A. Mittal, A. K. Moorthy, A. C. Bovik. No-Reference Image Quality Assessment in the Spatial Domain (BRISQUE). IEEE TIP, 21(12):4695-4708, 2012.",
    "A. Mittal, R. Soundararajan, A. C. Bovik. Making a Completely Blind Image Quality Analyzer (NIQE). IEEE Signal Processing Letters, 20(3):209-212, 2013.",
    "Z. Li, A. Aaron, I. Katsavounidis, A. Moorthy, M. Manohara. Toward a Practical Perceptual Video Quality Metric (VMAF). Netflix Tech Blog, 2016.",
    "L. Rudin, S. Osher, E. Fatemi. Nonlinear total variation based noise removal algorithms. Physica D, 60:259-268, 1992.",
    "A. Chambolle. An algorithm for total variation minimization and applications. J. Math. Imaging Vis., 20:89-97, 2004.",
    "A. Chambolle, T. Pock. A first-order primal-dual algorithm for convex problems with applications to imaging. J. Math. Imaging Vis., 40:120-145, 2011.",
    "K. Bredies, K. Kunisch, T. Pock. Total Generalized Variation. SIAM J. Imaging Sci., 3(3):492-526, 2010.",
    "A. N. Tikhonov, V. Y. Arsenin. Solutions of Ill-Posed Problems. Winston & Sons, 1977.",
    "P. Perona, J. Malik. Scale-space and edge detection using anisotropic diffusion. IEEE TPAMI, 12(7):629-639, 1990.",
    "J. Weickert. Coherence-enhancing diffusion filtering. Int. J. Computer Vision, 31(2-3):111-127, 1999.",
    "C. Tomasi, R. Manduchi. Bilateral filtering for gray and color images. ICCV, 1998.",
    "K. He, J. Sun, X. Tang. Guided Image Filtering. IEEE TPAMI, 35(6):1397-1409, 2013.",
    "A. Buades, B. Coll, J.-M. Morel. A non-local algorithm for image denoising. CVPR, 2005.",
    "Z. Farbman, R. Fattal, D. Lischinski, R. Szeliski. Edge-preserving decompositions for multi-scale tone and detail manipulation. ACM TOG (SIGGRAPH), 27(3), 2008.",
    "J. Immerkaer. Fast noise variance estimation. Computer Vision and Image Understanding, 64(2):300-302, 1996.",
    "D. Strong, T. Chan. Edge-preserving and scale-dependent properties of total variation regularization. Inverse Problems, 19:S165-S187, 2003.",
    "M. Nikolova. Local strong homogeneity of a regularized estimator. SIAM J. Applied Math., 61(2):633-658, 2000.",
    "J. Park, K. Seshadrinathan, S. Lee, A. C. Bovik. Video quality pooling adaptive to perceptual distortion severity. IEEE TIP, 22(2):610-620, 2013.",
    "H. Hwang, R. A. Haddad. Adaptive median filters: new algorithms and results. IEEE TIP, 4(4):499-502, 1995.",
    "R. Lerallut, E. Decenciere, F. Meyer. Image filtering using morphological amoebas. Image and Vision Computing, 25(4):395-404, 2007.",
    "D. L. Donoho, I. M. Johnstone. Ideal spatial adaptation by wavelet shrinkage. Biometrika, 81(3):425-455, 1994.",
    "K. Dabov, A. Foi, V. Katkovnik, K. Egiazarian. Image denoising by sparse 3-D transform-domain collaborative filtering (BM3D). IEEE TIP, 16(8):2080-2095, 2007.",
    "A. Krull, T.-O. Buchholz, F. Jug. Noise2Void - learning denoising from single noisy images. CVPR, 2019.",
    "M. K. Sharifi, A. Leon-Garcia. Estimation of shape parameter for generalized Gaussian distributions in subband decompositions of video. IEEE TCSVT, 5(1):52-56, 1995.",
    "P. List, A. Joch, J. Lainema, G. Bjontegaard, M. Karczewicz. Adaptive deblocking filter. IEEE TCSVT, 13(7):614-619, 2003.",
    "C.-M. Fu et al. Sample adaptive offset in the HEVC standard. IEEE TCSVT, 22(12):1755-1764, 2012.",
    "S. Midtskogen, J.-M. Valin. The AV1 constrained directional enhancement filter (CDEF). ICASSP, 2018.",
    "Y. Wang, Q.-F. Zhu. Error control and concealment for video communication: a review. Proc. IEEE, 86(5):974-997, 1998.",
]
for i, r in enumerate(REFS, 1):
    P(f"[{i}] {r}", ref_style)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawCentredString(letter[0] / 2, 0.5 * inch,
                             f"CASRF Project Report  |  page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=MARGIN,
                        rightMargin=MARGIN, topMargin=0.85 * inch,
                        bottomMargin=0.8 * inch,
                        title="CASRF Project Report",
                        author="Shekhar Madnani")
doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
print("wrote", OUT)
