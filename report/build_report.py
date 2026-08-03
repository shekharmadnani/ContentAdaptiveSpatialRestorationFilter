"""Assemble the CASRF project report in IEEE two-column conference style.

Equations and figures are pre-rendered PNGs (see make_figures.py); run that
first. Layout: a full-width title banner on page 1, then two columns throughout.
"""

import os

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
OUT = os.path.join(HERE, "CASRF_Project_Report.pdf")

PAGE_W, PAGE_H = letter          # 612 x 792 pt
LM = RM = 46
TM = BM = 52
GUT = 16
COL_W = (PAGE_W - LM - RM - GUT) / 2     # 252 pt
BANNER_H = 122
USABLE = COL_W                    # images are scaled to a column

# ---- frames ----
banner = Frame(LM, PAGE_H - TM - BANNER_H, PAGE_W - LM - RM, BANNER_H,
               id="banner", leftPadding=0, rightPadding=0,
               topPadding=0, bottomPadding=0)
_col_top = PAGE_H - TM - BANNER_H - 8
f1L = Frame(LM, BM, COL_W, _col_top - BM, id="c1L", leftPadding=3, rightPadding=3,
            topPadding=0, bottomPadding=0)
f1R = Frame(LM + COL_W + GUT, BM, COL_W, _col_top - BM, id="c1R", leftPadding=3,
            rightPadding=3, topPadding=0, bottomPadding=0)
fL = Frame(LM, BM, COL_W, PAGE_H - TM - BM, id="cL", leftPadding=3, rightPadding=3,
           topPadding=0, bottomPadding=0)
fR = Frame(LM + COL_W + GUT, BM, COL_W, PAGE_H - TM - BM, id="cR", leftPadding=3,
           rightPadding=3, topPadding=0, bottomPadding=0)

# ---- styles ----
ss = getSampleStyleSheet()
SERIF, SERIF_B, SERIF_I = "Times-Roman", "Times-Bold", "Times-Italic"
DARK = colors.HexColor("#16233a")

title_style = ParagraphStyle("t", parent=ss["Title"], fontName=SERIF_B,
                             fontSize=17, leading=20, alignment=TA_CENTER,
                             spaceAfter=3, textColor=DARK)
subtitle_style = ParagraphStyle("st", parent=ss["Normal"], fontName=SERIF_I,
                                fontSize=11, leading=13, alignment=TA_CENTER,
                                spaceAfter=6)
author_style = ParagraphStyle("a", parent=ss["Normal"], fontName=SERIF,
                              alignment=TA_CENTER, fontSize=11, leading=14)
sub_style = ParagraphStyle("s", parent=ss["Normal"], fontName=SERIF,
                           alignment=TA_CENTER, fontSize=9, leading=12,
                           textColor=colors.HexColor("#555555"))
abstract_style = ParagraphStyle("ab", parent=ss["Normal"], fontName=SERIF_B,
                                fontSize=8.8, leading=10.8, alignment=TA_JUSTIFY,
                                spaceAfter=4)
idx_style = ParagraphStyle("ix", parent=ss["Normal"], fontName=SERIF,
                           fontSize=8.8, leading=10.8, alignment=TA_JUSTIFY,
                           spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName=SERIF_B, fontSize=9.6,
                    leading=12, alignment=TA_CENTER, spaceBefore=9, spaceAfter=4,
                    textColor=DARK)
body = ParagraphStyle("b", parent=ss["Normal"], fontName=SERIF, fontSize=9.6,
                      leading=11.5, alignment=TA_JUSTIFY, spaceAfter=5,
                      firstLineIndent=10)
body0 = ParagraphStyle("b0", parent=body, firstLineIndent=0)
caption = ParagraphStyle("c", parent=ss["Normal"], fontName=SERIF_I, fontSize=8,
                         leading=10, alignment=TA_LEFT, spaceBefore=3,
                         spaceAfter=8, textColor=colors.HexColor("#333333"))
ref_style = ParagraphStyle("r", parent=ss["Normal"], fontName=SERIF, fontSize=8,
                           leading=10, leftIndent=11, firstLineIndent=-11,
                           spaceAfter=2, alignment=TA_JUSTIFY)

story = []
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI",
         "XII", "XIII"]
_sec = [0]


def P(text, style=body):
    story.append(Paragraph(text, style))


def section(title):
    P(f"{ROMAN[_sec[0]]}.&nbsp;&nbsp;{title.upper()}", h1)
    _sec[0] += 1


def _img(name, frac, space=(4, 6)):
    path = os.path.join(ASSETS, name + ".png")
    pw, ph = PILImage.open(path).size
    w = min(USABLE, USABLE * frac)
    h = w * ph / pw
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    story.append(Spacer(1, space[0]))
    story.append(img)
    story.append(Spacer(1, space[1]))


def eq(name, frac=0.92):
    _img("eq_" + name, frac, space=(3, 7))


def figure(name, frac, cap):
    _img(name, frac, space=(6, 1))
    story.append(Paragraph(cap, caption))


def table(data, col_fracs, cap):
    widths = [USABLE * f for f in col_fracs]
    t = Table(data, colWidths=widths, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), SERIF),
        ("FONTNAME", (0, 0), (-1, 0), SERIF_B),
        ("FONTSIZE", (0, 0), (-1, -1), 7.3),
        ("LEADING", (0, 0), (-1, -1), 8.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("TEXTCOLOR", (0, 0), (-1, 0), DARK),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, DARK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#888888")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, DARK),
    ]))
    story.append(Spacer(1, 4))
    story.append(t)
    story.append(Paragraph(cap, caption))


# =====================================================================
# Banner (full width)
# =====================================================================
story.append(Spacer(1, 2))
P("Content-Adaptive Spatial Restoration Filters for "
  "No-Reference Video Quality Assessment", title_style)
P("A Generational Study of the Filter Bank", subtitle_style)
P("Shekhar Madnani", author_style)
P("Project Report &mdash; July 2026 &nbsp;|&nbsp; "
  '<link href="https://github.com/shekharmadnani/ContentAdaptiveSpatialRestorationFilter" '
  'color="#1f5fbf">github.com/shekharmadnani/ContentAdaptiveSpatialRestorationFilter</link>',
  sub_style)

story.append(NextPageTemplate("later"))
story.append(FrameBreak())

# =====================================================================
# Abstract + index terms (left column start)
# =====================================================================
P("<i>Abstract</i>&mdash;We present a no-reference (NR) video quality "
  "assessment method built on an ensemble of content-adaptive spatial "
  "restoration filters. Rather than output restored video, each filter serves as "
  "an instrument: it is a model of natural image content, and the residual "
  "between a patch and its restoration isolates unnatural spatial discontinuities "
  "arising from any cause &mdash; severe compression, packet loss, concealment "
  "errors, or analog-tape transfer. We develop the filter bank across three "
  "generations: (1) a fixed-parameter bank spanning nine complementary "
  "smoothness priors; (2) content-adaptive filters whose per-pixel parameter "
  "fields are estimated blindly, including a novel persistence-based ridge test "
  "that lets the filters distinguish genuine edges from artifact seams so seams "
  "are removed rather than preserved; and (3) directional (anisotropic) filters "
  "that steer smoothing along genuine structure. A patch-tiling and percentile-"
  "pooling stage maps a frame to a single feature vector. On synthetic benchmarks "
  "the content-adaptive bank improves artifact-vs-natural selectivity from 2.0 to "
  "29.4 over a matched fixed filter, and 124/192 pooled features are perfectly "
  "rank-correlated with degradation severity.", abstract_style)
P("<i>Index Terms</i>&mdash;No-reference video quality, content-adaptive "
  "filtering, total variation, structure tensor, image restoration, natural "
  "scene statistics.", idx_style)

# =====================================================================
section("Introduction")
P("Assessing the quality of a decoded video without access to a pristine "
  "reference is a central problem in streaming, archival, and broadcast "
  "pipelines. Full-reference metrics such as VMAF [3] require the master; "
  "no-reference (NR) metrics must instead judge quality from the distorted "
  "signal alone. The dominant NR paradigm exploits natural scene statistics "
  "(NSS): natural images obey regular statistical laws, and distortions perturb "
  "them in measurable ways [1], [2], [24].", body0)
P("This project applies that paradigm through restoration. We take small patches "
  "of a frame, pass each through an ensemble of content-adaptive smoothing "
  "filters, and read the residuals they leave behind. Because each filter models "
  "natural content, its residual is small where the patch is natural and large "
  "where it is not &mdash; so the residual localizes and quantifies damage. The "
  "restored images are never an output; they are instruments for measurement. The "
  "final deliverable is a single NR quality index per frame or segment.")
P("The defects we target are spatial discontinuities from any cause: "
  "block-boundary seams from severe compression [25], [26], concealment seams "
  "from packet loss [28], directional coding artifacts [27], and streaks from "
  "analog transfer. The method is deliberately cause-agnostic. Fig. 1 shows the "
  "pipeline. We contribute: (i) a principled filter bank spanning complementary "
  "priors; (ii) a blind content-adaptivity mechanism that avoids shielding "
  "artifact edges; (iii) directional adaptivity gated by a genuine-structure "
  "indicator; and (iv) a percentile-pooling rule matched to damage sparsity. We "
  "present the bank as three generations of increasing sophistication.")
figure("fig_pipeline", 0.80,
       "Fig. 1. The CASRF pipeline. A frame is tiled into patches; an ensemble of "
       "content-adaptive filters produces residuals; the residual characteristics "
       "are pooled into a no-reference quality index.")

# =====================================================================
section("Related Work")
P("<i>NR quality assessment.</i> BRISQUE [1] and NIQE [2] model NSS in the "
  "spatial domain; VMAF [3] is a widely used full-reference proxy we adopt for "
  "training labels. Generalized-Gaussian modeling of sub-band coefficients [24] "
  "underpins our residual shape features.", body0)
P("<i>Edge-preserving smoothing and regularization.</i> Total variation (TV) [4] "
  "and its solvers [5] preserve edges while removing oscillations; total "
  "generalized variation (TGV) [7] avoids TV staircasing; Tikhonov regularization "
  "[8] is the classical L2 smoother. Perona&ndash;Malik [9] and coherence-"
  "enhancing diffusion [10] are the PDE counterparts. The bilateral [11], guided "
  "[12], weighted-least-squares [14], and non-local-means [13] filters complete "
  "the family. Strong and Chan [16] and Nikolova [17] analyze precisely why L1 "
  "priors preserve edges.")
P("<i>Coding artifacts.</i> In-loop deblocking [25], sample-adaptive offset [26], "
  "and the constrained directional enhancement filter [27] target exactly the "
  "discontinuities our residuals must expose; error concealment [28] produces the "
  "seams we model. <i>Learned denoising.</i> Self-supervised blind-spot networks "
  "[23] predict a pixel from its surround &mdash; a natural future learned member "
  "and reliability estimator.")

# =====================================================================
section("Core Principle: Restore to Reveal")
P("Let a patch be y and a filter output F(y). The residual is:", body0)
eq("residual", 0.62)
P("If F models natural content, r is small on natural regions and large on "
  "damage. Every filter minimizes the same energy &mdash; a data (fidelity) term "
  "plus a pure-smoothness regularizer on the output only:", body0)
eq("objective", 1.0)
P("<i>Why the regularizer must not reference the input's gradients.</i> A term "
  "penalizing the difference between the output and input gradients would drive "
  "the filter to reproduce the input's erroneous edges (block seams, concealment "
  "edges). Those edges would then vanish from r, destroying the quality signal. "
  "The prior must therefore be a function of the output's derivatives alone.", body0)
P("<i>Why the bank mixes L1 and L2.</i> Consider an intensity jump of height h "
  "spread over k pixels; each of the k gradients has magnitude h/k. The two "
  "regularizers cost:", body0)
eq("l1l2", 0.72)
P("The L2 (Tikhonov) cost shrinks as the jump is spread, so L2 blurs edges; the "
  "L1 (TV) cost is independent of k, so TV keeps sharp edges for free while "
  "removing small oscillations [4], [16]. In the continuous limit a true jump has "
  "finite total variation but infinite Dirichlet energy, so an L2 solution cannot "
  "contain an edge whereas a TV one can. Because the two priors leave structurally "
  "different residuals on the same content, combining them yields the ensemble "
  "diversity the quality index needs. TGV [7] adds a second-order term that avoids "
  "the staircasing to which pure TV is prone (Fig. 2).", body0)
figure("fig_staircasing", 1.0,
       "Fig. 2. On a smooth ramp, TV (L1) introduces false steps (staircasing) "
       "while TGV stays linear; measured second-difference energy ratio TGV/TV = "
       "0.35.")

# =====================================================================
section("Generation 1: The Fixed-Parameter Filter Bank")
P("The first generation is a bank of nine filter families, each encoding a "
  "distinct smoothness prior so that its residual exposes a different failure of "
  "naturalness (Table I). Each family is swept over a small strength ladder, "
  "giving 22 members. The Tikhonov solvers are exact and non-iterative in the DCT "
  "(Neumann) domain; TV uses the Chambolle dual [5] and TGV the "
  "Chambolle&ndash;Pock primal&ndash;dual scheme [6].", body0)
table([
    ["Family", "Prior encoded", "Order / locality"],
    ["TV / ROF [4]", "|grad F| (L1)", "1st, local"],
    ["TGV² [7]", "|grad F| + |grad² F|", "1st+2nd, local"],
    ["Tikhonov-2 [8]", "|Laplacian F|² (L2)", "2nd, global"],
    ["Tikhonov-1 [8]", "|grad F|² (L2)", "1st, global"],
    ["Perona–Malik [9]", "adaptive diffusivity", "1st, local"],
    ["Coherence diff. [10]", "smooth along orient.", "aniso., local"],
    ["Bilateral [11]", "range + space kernel", "local"],
    ["Guided [12]", "locally-linear aI+b", "1st, local"],
    ["Non-local means [13]", "patch self-similarity", "non-local"],
], [0.30, 0.42, 0.28],
   "Table I. The nine fixed-parameter filter families.")
P("<i>Result.</i> All members run and compose into a 201-dimensional per-patch "
  "feature vector. A single filter cannot separate a genuine edge from an artifact "
  "edge (measured seam:edge residual ratio ~1.09) &mdash; the honest floor that "
  "motivates both the ensemble and the content-adaptivity of Generation 2.", body0)

# =====================================================================
section("Generation 2: Content-Adaptive Filters")
P("The fixed bank uses global constant knobs; it is not truly content-adaptive. "
  "Generation 2 replaces each scalar knob with a per-pixel field estimated blindly "
  "from local content. The central difficulty is to adapt to content without "
  "adapting to the distortion: naively protecting high-gradient regions would "
  "shield artifact seams and erase them from the residual.", body0)
P("<i>Content descriptors.</i> The structure tensor J (a Gaussian-averaged "
  "gradient outer product) has eigenvalues", body0)
eq("eigen", 1.0)
P("from which we obtain coherence c (orientedness) and orientation:", body0)
eq("coherence", 0.86)
P("A robust noise level is estimated with an Immerkaer Laplacian and the median "
  "absolute deviation [15]:", body0)
eq("noise", 0.66)
P("<i>The seam-vs-edge test (key contribution).</i> A genuine step edge and a "
  "thin artifact seam both look locally like a coherent oriented edge. They differ "
  "in gradient persistence: a real step's gradient survives averaging, whereas a "
  "thin seam's gradient flips sign and cancels. With activity a (box-averaged "
  "gradient magnitude) and persistence p (magnitude of the box-averaged signed "
  "gradient), we define a ridge indicator that fires only on strongly-oriented, "
  "non-persistent structure:", body0)
eq("ridge", 0.8)
P("The c² factor keeps moderately-coherent natural texture protected while "
  "catching the near-ideal seam. This yields a structure score that treats seams "
  "like flat regions and a genuine-structure gate for anisotropy:", body0)
eq("snorm", 0.82)
P("Each knob then becomes a field: strong smoothing on flats and seams, gentle on "
  "genuine structure.", body0)
eq("field", 0.98)
P("The adaptive filters are weighted TV (per-pixel Chambolle bound), weighted "
  "least squares (WLS) [14] &mdash; the adaptive L2 smoother solved as a symmetric "
  "positive-definite system by matrix-free conjugate gradients &mdash; adaptive "
  "Perona&ndash;Malik, and an adaptive guided filter:", body0)
eq("wls", 0.98)
figure("fig_adaptive", 1.0,
       "Fig. 3. A three-zone patch (flat | natural texture | flat with a thin "
       "artifact seam). The smoothing field (b) is low on texture (preserved) and "
       "high on the seam (attacked). Versus a fixed filter (c), the adaptive "
       "residual (d) is quiet on texture yet loud on the seam.")
P("<i>Result.</i> Versus a matched fixed filter, the content-adaptive filter "
  "leaves 0.53&times; the false residual on natural texture (better preserved) and "
  "7.7&times; the residual on the artifact seam (better attacked), raising "
  "artifact-vs-natural selectivity from 2.0 to 29.4.", body0)

# =====================================================================
section("Generation 3: Directional (Anisotropic) Adaptivity")
P("Generation 2 scales how much to smooth; Generation 3 controls which "
  "direction. We build a diffusion/penalty tensor with eigenvectors along and "
  "across the local orientation, with eigenvalues gated by the genuine-structure "
  "indicator so that anisotropy appears only on real edges:", body0)
eq("tensor", 0.86)
P("On a genuine edge (g_struct ~ 1) the across-edge diffusion vanishes &mdash; "
  "smoothing runs along the edge, preserving it. On seams and flats (g_struct ~ 0) "
  "the tensor is isotropic, so seams are still attacked from all sides. This is "
  "realized as an anisotropic WLS and an explicit anisotropic diffusion. "
  "<i>Result.</i> A genuine oriented edge is preserved better than by "
  "isotropic-adaptive filtering (residual 0.89&times;) while the seam remains "
  "attacked (0.99&times;) &mdash; the anisotropy did not reintroduce seam "
  "shielding.", body0)

# =====================================================================
section("Aggregation: Patch Tiling and Pooling")
P("A frame is tiled into overlapping patches; the ensemble runs on each; the "
  "per-patch residual characteristics (magnitude summaries, generalized-Gaussian "
  "tail shape [24], spatial correlation, grid-alignment, cross-filter agreement) "
  "are pooled into one frame vector. Because video quality is dominated by the "
  "worst regions, pooling uses mean, standard deviation, and high percentiles. The "
  "percentile must exceed the corrupt-area fraction f: the q-quantile detects "
  "damage only when", body0)
eq("pooling", 0.4)
P("For a small localized defect (~8% of patches) the 90th percentile therefore "
  "misses the damage (its boundary lies inside the clean 92%), while the "
  "95th&ndash;99th percentile and max capture it (Fig. 4). This severity-adaptive "
  "pooling follows [18].", body0)
figure("fig_pooling", 1.0,
       "Fig. 4. Response of pooling operators to a small localized defect. The "
       "signal appears only once the percentile passes the ~8% corrupt fraction; "
       "p90 dips because its boundary sits in the clean bulk.")

# =====================================================================
section("Experiments and Results")
P("All experiments use synthetic patches and frames that validate the mechanisms "
  "and plumbing; real-content accuracy awaits the fusion stage trained on VMAF "
  "labels. Table II summarizes the quantitative findings.", body0)
table([
    ["Experiment", "Metric", "Result"],
    ["TGV vs TV (ramp)", "2nd-diff. energy ratio", "0.35"],
    ["Adaptive vs fixed", "texture false residual", "0.53×"],
    ["Adaptive vs fixed", "artifact-seam residual", "7.7×"],
    ["Adaptive vs fixed", "seam:texture selectivity", "2.0 -> 29.4"],
    ["Directional vs iso.", "genuine-edge residual", "0.89×"],
    ["Directional vs iso.", "seam residual", "0.99×"],
    ["Frame harness", "features monotone (SRCC 1)", "124 / 192"],
    ["Pooling (~8% local)", "mean/p90/p95/p99/max", "11/3/28/51/62 %"],
], [0.30, 0.40, 0.30],
   "Table II. Summary of quantitative results.")

# =====================================================================
section("Discussion and Limitations")
P("The persistence/ridge test resolves the central tension of blind adaptivity, "
  "but it has a known limit: a genuinely thin natural line (a cable, a branch) "
  "looks ridge-like and will be over-smoothed. No single blind filter can "
  "perfectly separate a thin natural line from a scratch; the final separation is "
  "delegated to the ensemble spread and a planned learned reliability map. "
  "Spatial-only restoration of large fully-lost regions is also partially "
  "ill-posed &mdash; there the residual honestly reports low confidence rather "
  "than fabricating detail. Finally, compute scales with (filters &times; "
  "patches); parsimony matters, and new filters should be admitted only when a "
  "redundancy analysis shows they add independent, quality-monotone signal.", body0)

# =====================================================================
section("Future Work")
P("Candidate Generation-4 members occupying genuinely new axes are an adaptive "
  "median and adaptive morphological (amoeba) filter [19], [20] &mdash; "
  "order-statistic and shape-based priors that remove seams by construction "
  "&mdash; ridge-gated wavelet shrinkage [21], [22], and a leave-one-out or "
  "learned blind-spot predictor [23]. Beyond the filters, the roadmap is: a small "
  "CNN control head predicting the parameter fields (the hybrid tier); a ridge / "
  "monotone gradient-boosted fusion stage producing the quality index, trained "
  "against VMAF on an encode/defect ladder with content-grouped validation; and a "
  "motion-compensated temporal extension.", body0)

# =====================================================================
section("Conclusion")
P("We built a no-reference video quality method around an ensemble of "
  "content-adaptive spatial restoration filters, developed across three "
  "generations. Each filter is a pure smoothness prior whose residual exposes "
  "unnatural discontinuities; content-adaptivity via per-pixel fields and a "
  "persistence-based ridge test preserves genuine structure while attacking seams; "
  "directional filters refine this along orientation; and severity-aware pooling "
  "maps a frame to a quality-predictive feature vector. The mechanisms are "
  "validated on synthetic benchmarks, and the path to a trained index is clear.", body0)

# =====================================================================
section("Code Availability")
P("The complete implementation is open-source at "
  '<link href="https://github.com/shekharmadnani/ContentAdaptiveSpatialRestorationFilter" '
  'color="#1f5fbf">github.com/shekharmadnani/ContentAdaptiveSpatialRestorationFilter</link>, '
  "including the filter package (casrf/), reproducible demonstration scripts for "
  "every result reported here, the scripts that generate this report, and "
  "supporting documents (a mathematical walkthrough, a design record, and an "
  "annotated reference list). The naturalness-residual measurement machinery this "
  "project builds upon is available in the sibling repository "
  '<link href="https://github.com/shekharmadnani/AdaptiveFilters" '
  'color="#1f5fbf">github.com/shekharmadnani/AdaptiveFilters</link>.', body0)

# =====================================================================
P("REFERENCES", h1)
REFS = [
    "A. Mittal, A. K. Moorthy, and A. C. Bovik, “No-reference image quality assessment in the spatial domain (BRISQUE),” IEEE Trans. Image Process., vol. 21, no. 12, pp. 4695–4708, 2012.",
    "A. Mittal, R. Soundararajan, and A. C. Bovik, “Making a completely blind image quality analyzer (NIQE),” IEEE Signal Process. Lett., vol. 20, no. 3, pp. 209–212, 2013.",
    "Z. Li, A. Aaron, I. Katsavounidis, A. Moorthy, and M. Manohara, “Toward a practical perceptual video quality metric (VMAF),” Netflix Tech Blog, 2016.",
    "L. Rudin, S. Osher, and E. Fatemi, “Nonlinear total variation based noise removal algorithms,” Physica D, vol. 60, pp. 259–268, 1992.",
    "A. Chambolle, “An algorithm for total variation minimization and applications,” J. Math. Imaging Vis., vol. 20, pp. 89–97, 2004.",
    "A. Chambolle and T. Pock, “A first-order primal-dual algorithm for convex problems with applications to imaging,” J. Math. Imaging Vis., vol. 40, pp. 120–145, 2011.",
    "K. Bredies, K. Kunisch, and T. Pock, “Total generalized variation,” SIAM J. Imaging Sci., vol. 3, no. 3, pp. 492–526, 2010.",
    "A. N. Tikhonov and V. Y. Arsenin, Solutions of Ill-Posed Problems. Winston & Sons, 1977.",
    "P. Perona and J. Malik, “Scale-space and edge detection using anisotropic diffusion,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 12, no. 7, pp. 629–639, 1990.",
    "J. Weickert, “Coherence-enhancing diffusion filtering,” Int. J. Comput. Vis., vol. 31, no. 2–3, pp. 111–127, 1999.",
    "C. Tomasi and R. Manduchi, “Bilateral filtering for gray and color images,” in Proc. ICCV, 1998.",
    "K. He, J. Sun, and X. Tang, “Guided image filtering,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 35, no. 6, pp. 1397–1409, 2013.",
    "A. Buades, B. Coll, and J.-M. Morel, “A non-local algorithm for image denoising,” in Proc. CVPR, 2005.",
    "Z. Farbman, R. Fattal, D. Lischinski, and R. Szeliski, “Edge-preserving decompositions for multi-scale tone and detail manipulation,” ACM Trans. Graph., vol. 27, no. 3, 2008.",
    "J. Immerkaer, “Fast noise variance estimation,” Comput. Vis. Image Underst., vol. 64, no. 2, pp. 300–302, 1996.",
    "D. Strong and T. Chan, “Edge-preserving and scale-dependent properties of total variation regularization,” Inverse Problems, vol. 19, pp. S165–S187, 2003.",
    "M. Nikolova, “Local strong homogeneity of a regularized estimator,” SIAM J. Appl. Math., vol. 61, no. 2, pp. 633–658, 2000.",
    "J. Park, K. Seshadrinathan, S. Lee, and A. C. Bovik, “Video quality pooling adaptive to perceptual distortion severity,” IEEE Trans. Image Process., vol. 22, no. 2, pp. 610–620, 2013.",
    "H. Hwang and R. A. Haddad, “Adaptive median filters: new algorithms and results,” IEEE Trans. Image Process., vol. 4, no. 4, pp. 499–502, 1995.",
    "R. Lerallut, E. Decenciere, and F. Meyer, “Image filtering using morphological amoebas,” Image Vis. Comput., vol. 25, no. 4, pp. 395–404, 2007.",
    "D. L. Donoho and I. M. Johnstone, “Ideal spatial adaptation by wavelet shrinkage,” Biometrika, vol. 81, no. 3, pp. 425–455, 1994.",
    "K. Dabov, A. Foi, V. Katkovnik, and K. Egiazarian, “Image denoising by sparse 3-D transform-domain collaborative filtering (BM3D),” IEEE Trans. Image Process., vol. 16, no. 8, pp. 2080–2095, 2007.",
    "A. Krull, T.-O. Buchholz, and F. Jug, “Noise2Void—learning denoising from single noisy images,” in Proc. CVPR, 2019.",
    "M. K. Sharifi and A. Leon-Garcia, “Estimation of shape parameter for generalized Gaussian distributions in subband decompositions of video,” IEEE Trans. Circuits Syst. Video Technol., vol. 5, no. 1, pp. 52–56, 1995.",
    "P. List, A. Joch, J. Lainema, G. Bjontegaard, and M. Karczewicz, “Adaptive deblocking filter,” IEEE Trans. Circuits Syst. Video Technol., vol. 13, no. 7, pp. 614–619, 2003.",
    "C.-M. Fu et al., “Sample adaptive offset in the HEVC standard,” IEEE Trans. Circuits Syst. Video Technol., vol. 22, no. 12, pp. 1755–1764, 2012.",
    "S. Midtskogen and J.-M. Valin, “The AV1 constrained directional enhancement filter (CDEF),” in Proc. ICASSP, 2018.",
    "Y. Wang and Q.-F. Zhu, “Error control and concealment for video communication: a review,” Proc. IEEE, vol. 86, no. 5, pp. 974–997, 1998.",
]
for i, r in enumerate(REFS, 1):
    P(f"[{i}] {r}", ref_style)


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawCentredString(PAGE_W / 2, 30,
                             f"CASRF Project Report  —  page {doc.page}")
    canvas.restoreState()


doc = BaseDocTemplate(
    OUT, pagesize=letter,
    pageTemplates=[
        PageTemplate(id="first", frames=[banner, f1L, f1R], onPage=_footer),
        PageTemplate(id="later", frames=[fL, fR], onPage=_footer),
    ],
    title="CASRF Project Report", author="Shekhar Madnani",
)
doc.build(story)
print("wrote", OUT)
