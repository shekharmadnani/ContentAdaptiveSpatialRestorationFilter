# CASRF — A Mathematical Walkthrough from First Principles

This document explains the whole project step by step, building up the
mathematics and *motivating every formula* rather than just stating it. It
assumes comfort with basic calculus and linear algebra; everything else is
developed here. For the terse design record see [DESIGN.md](DESIGN.md); for
sources see [REFERENCES.md](REFERENCES.md).

---

## 0. Notation and setup

We work on a grayscale image patch, treated as a function of pixel position
$x=(i,j)$:

$$ y(x) \in [0,1], \qquad x \in \Omega \subset \mathbb{Z}^2 . $$

- $y$ is the **degraded** patch (what we observe).
- $F(y)$ is the **restored** patch produced by a filter $F$.
- The **residual** is

$$ r(x) = y(x) - F(y)(x) . $$

Discrete derivatives use forward differences:

$$ (\partial_x u)(i,j) = u(i,j{+}1) - u(i,j), \qquad
   (\partial_y u)(i,j) = u(i{+}1,j) - u(i,j), $$

and the **gradient** is the vector $\nabla u = (\partial_x u,\ \partial_y u)$
with magnitude $|\nabla u| = \sqrt{(\partial_x u)^2 + (\partial_y u)^2}$.
The **Laplacian** is $\Delta u = \partial_{xx} u + \partial_{yy} u$, a measure of
curvature (how much a pixel differs from the average of its neighbours).

---

## 1. The core idea: quality from a "naturalness residual"

We cannot compare to a pristine original (that is what *no-reference* means). So
we need an internal notion of "does this look natural?"

Key assumption (Natural Scene Statistics): **natural image content is locally
predictable / smooth**, whereas damage (block edges, streaks, concealment
patches) is not. If $F$ is a good model of natural content, then

$$ r = y - F(y) \ \text{is small where } y \text{ is natural, large where it is not.} $$

So the residual $r$ *localizes and quantifies unnaturalness*. We never output
$F(y)$; we read statistics of $r$. That is the entire strategy: **restore to
reveal, then measure the leftovers.**

Because one filter cannot model every kind of natural content, we use an
**ensemble** $\{F_1,\dots,F_N\}$ and read the collection $\{r_1,\dots,r_N\}$.

---

## 2. What makes a filter: the variational recipe

Every filter here minimizes an energy of the same form:

$$ F(y) = \arg\min_{u}\ \underbrace{\lVert u - y \rVert_2^2}_{\text{fidelity}}
        \ +\ \lambda\, \underbrace{R(u)}_{\text{smoothness}} . $$

Read this as a tug-of-war:

- **Fidelity** $\lVert u-y\rVert_2^2 = \sum_x (u(x)-y(x))^2$ pulls the output
  toward the input (don't invent things).
- **Regularizer** $R(u)$ pulls the output toward *smooth/natural*.
- $\lambda \ge 0$ sets who wins. $\lambda\to 0$: $u=y$ (no change). $\lambda$
  large: very smooth $u$.

### L2 vs L1 smoothness — why the choice matters

Two natural regularizers:

$$ R_{\text{Tik}}(u) = \sum_x |\nabla u|^2 \quad(\text{L2}),\qquad
   R_{\text{TV}}(u) = \sum_x |\nabla u| \quad(\text{L1, "total variation"}). $$

Consider a single intensity jump of height $h$ spread over $k$ pixels.

- **L2 cost** $\approx k\,(h/k)^2 = h^2/k$: made *smaller* by spreading the jump
  over more pixels ($k\uparrow$). L2 therefore **blurs edges**.
- **L1 cost** $\approx k\,(h/k) = h$: independent of $k$. L1 is **indifferent to
  sharpness**, so it can keep a sharp edge for free. This is why TV
  **preserves edges** while removing small oscillations.

That single fact is why the bank contains *both*: they leave *different*
residuals, which is exactly the diversity the ensemble needs.

### The deeper reason (continuous view)

The discrete counts hide how extreme the gap is. Let $u$ climb from $0$ to $h$
over a length $L$ (slope $s=h/L$):

$$ R_{\text{TV}} = \int|u'|\,dx = sL = h \ \ (\text{independent of } L), \qquad
   R_{\text{Tik}} = \int|u'|^2\,dx = s^2 L = \frac{h^2}{L} \xrightarrow[L\to0]{} \infty. $$

A true jump has **finite total variation $h$ but infinite Dirichlet energy**.
This is a statement about function spaces: finite-TV functions live in **BV**
(jumps allowed); finite-Dirichlet functions live in $H^1$, and in 1-D
$H^1\hookrightarrow C^0$ (Sobolev embedding) forbids jumps. So an L2-regularized
solution *cannot* keep an edge; a TV one can.

Why is TV blind to sharpness? The **co-area formula**
$\mathrm{TV}(u)=\int \operatorname{Per}(\{u>t\})\,dt$ says TV measures the *length
of level-set boundaries*, integrated over thresholds — geometry, not slope.
Blurring a straight edge barely changes that length, so TV hardly changes; L2
squares the slope and is dominated by the steepest part.

Consequences: (i) minimizing $\|u-y\|^2+\lambda\!\int|u'|^2$ is gradient descent
toward the **heat equation** $u_t=\Delta u$ = Gaussian blur (Witkin/Koenderink
scale space) — the very fact that motivated Perona-Malik's nonlinear diffusion;
(ii) TV instead favours **piecewise-constant** solutions (Nikolova), which
preserves edges but causes **staircasing** on smooth ramps — the reason the bank
also carries TGV. See [REFERENCES.md](REFERENCES.md) §A (Strong & Chan analyze
TV's edge preservation and contrast loss precisely).

### Solving them

Setting the derivative of the energy to zero (Euler–Lagrange):

- **Tikhonov (L2):** $ (u-y) - \lambda\,\Delta u = 0 \Rightarrow (I-\lambda\Delta)u=y.$
  The Laplacian is diagonalized by the Discrete Cosine Transform (with Neumann
  boundaries), so with $\hat{\cdot}$ the DCT,

$$ \hat u(k) = \frac{\hat y(k)}{1 - \lambda\, L(k)}, \qquad
   L(k) = 2(\cos\tfrac{\pi k_1}{H}-1) + 2(\cos\tfrac{\pi k_2}{W}-1) \le 0, $$

  an **exact, non-iterative** solution (`Tikhonov1Filter`). Using $\|\Delta u\|^2$
  instead gives the second-order version with denominator $1+\lambda L(k)^2$
  (`Tikhonov2Filter`).

- **Total variation (L1):** the derivative of $|\nabla u|$ gives the nonlinear
  term $\operatorname{div}\!\big(\nabla u / |\nabla u|\big)$, which blows up where
  $|\nabla u|=0$. Chambolle's trick is to solve the **dual** problem instead: find
  a vector field $p$ with $|p(x)|\le \lambda$ such that $u = y - \operatorname{div} p$,
  iterating

$$ p \leftarrow \frac{p + \tau\,\nabla(\operatorname{div} p - y)}
                     {1 + \tau\,|\nabla(\operatorname{div} p - y)|}, \quad \tau\le\tfrac18 . $$

  Making the bound **per-pixel**, $|p(x)|\le g(x)$, is exactly how we turn TV into
  a *content-adaptive* filter (Section 7).

---

## 3. Why the regularizer must not look at the input's gradients

A tempting idea is to penalize edges the filter *creates*, e.g.

$$ R_{\text{bad}}(u) = \sum_x \big(|\nabla u| - |\nabla y|\big)^2 . $$

Minimizing this drives $|\nabla u(x)| \to |\nabla y(x)|$. But $y$ contains a
**seam** — an erroneous edge with large $|\nabla y|$. So the filter is *rewarded*
for putting a large gradient at the seam too: it **reproduces the seam**, giving
$F(y)\approx y$ there, hence $r = y-F(y)\approx 0$ at the seam. **The damage
becomes invisible.**

With the pure-smoothness regularizer $R(u)=\sum_x|\nabla u|$ the opposite
happens: the term pushes $|\nabla u|\to 0$ (balanced by fidelity), so $F$ is
smooth across the seam and $r$ is **large** there — the damage is exposed.

**Conclusion (a locked rule):** the regularizer is a function of the *output's*
derivatives only, $|\nabla F| + |\nabla^2 F|$. Never a difference against the
input's gradients.

---

## 4. Reading the content: gradients, structure tensor, coherence, orientation

To make a filter *content-adaptive* we must first measure the local content. The
workhorse is the **structure tensor**. Smooth $u$ slightly (scale $\sigma$),
take gradients, form the outer product, and average over a neighbourhood (scale
$\rho$, via a Gaussian $G_\rho$):

$$ J = G_\rho * (\nabla u\,\nabla u^{\top})
     = \begin{pmatrix} J_{xx} & J_{xy}\\ J_{xy} & J_{yy}\end{pmatrix},\quad
   J_{xx}=G_\rho*u_x^2,\ J_{yy}=G_\rho*u_y^2,\ J_{xy}=G_\rho*(u_x u_y). $$

Why the outer product and *then* average? A raw gradient tells you the edge at
one pixel; averaging the **outer product** tells you the *dominant orientation of
a whole neighbourhood*, and (unlike averaging the gradient itself) opposite-sign
gradients do not cancel — so it captures oriented texture, not just isolated
steps.

Its eigenvalues (always real, $\mu_1\ge\mu_2\ge 0$) are

$$ \mu_{1,2} = \tfrac12\Big[(J_{xx}+J_{yy}) \pm
   \sqrt{(J_{xx}-J_{yy})^2 + 4J_{xy}^2}\Big]. $$

Interpretation:

- $\mu_1\approx\mu_2\approx 0$: **flat** region (no structure).
- $\mu_1\gg\mu_2$: a **strong oriented edge/line**.
- $\mu_1\approx\mu_2\gg 0$: **isotropic texture / corner** (structure in all
  directions).

From these we define two content descriptors:

$$ \textbf{coherence}\quad c = \Big(\frac{\mu_1-\mu_2}{\mu_1+\mu_2+\varepsilon}\Big)^2
   \in[0,1], \qquad
   \textbf{orientation}\quad \theta = \tfrac12\operatorname{atan2}(2J_{xy},\,J_{xx}-J_{yy}). $$

$c$ is near $1$ only for strongly *oriented* structure; $\theta$ points across
the edge (direction of steepest change). These drive the anisotropy in Section 8.

---

## 5. Estimating noise robustly (Immerkær + MAD)

Several settings need the local **noise level** $\sigma$. Convolve with the
Laplacian-like kernel

$$ K = \begin{pmatrix}1&-2&1\\-2&4&-2\\1&-2&1\end{pmatrix}. $$

$K$ annihilates any locally-linear (smooth) signal, so $K*y$ is dominated by
noise. If the noise has standard deviation $\sigma$, then $\operatorname{std}(K*y)
= \sigma\,\lVert K\rVert = 6\sigma$ (because $\lVert K\rVert=\sqrt{\sum K_{ij}^2}
=\sqrt{36}=6$). We estimate that std **robustly** with the median absolute value
(so a few real edges don't inflate it):

$$ \sigma \;=\; \frac{1.4826\,\operatorname{median}\big(|K*y|\big)}{6}. $$

The constant $1.4826 = 1/\Phi^{-1}(3/4)$ converts a median-absolute-deviation
into a Gaussian standard deviation. Robustness matters here: we want the *noise*
floor, not a number spiked by edges or seams.

---

## 6. The seam-vs-edge problem, solved

This is the crux. A **genuine edge** and an **artifact seam** both look locally
like "a line" with high gradient and high coherence $c$. If we naively protect
high-$c$ regions, we protect seams too — and (Section 3) that erases them from
the residual. We need a way to tell them apart from the content alone.

The distinguishing fact is the **gradient profile across the feature**:

```
genuine step edge:            thin seam (ridge/spike):
   ____                            _
  /                            ___/ \___
_/
one-sided: gradient PERSISTS   up-then-down: gradient CANCELS on averaging
```

Formalize it with two quantities computed over a small window (box average
$B_w$):

$$ \textbf{activity}\quad a = B_w\big(|\nabla u|\big), \qquad
   \textbf{persistence}\quad p = \big\lVert\,(B_w(\partial_x u),\ B_w(\partial_y u))\,\big\rVert . $$

- $a$ averages the gradient **magnitude** — large for *any* structure (edge,
  texture, or seam).
- $p$ averages the **signed** gradient vector first, then takes magnitude. For a
  one-sided step the signs agree and survive averaging ($p\approx a$). For a thin
  ridge the $+$ and $-$ sides cancel ($p\ll a$).

So the ratio $p/a\in[0,1]$ is $\approx 1$ for a real step and $\approx 0$ for a
seam. Combine with coherence to fire only on *oriented, non-persistent*
structure:

$$ \boxed{\ \text{ridge} = c^{\,2}\,\cdot\,\operatorname{clip}\!\Big(1 - \frac{p}{a},\,0,\,1\Big)\ } $$

- The factor $c^2$ requires strong orientation (a seam is a near-ideal line,
  $c\approx1$; ordinary texture has moderate $c$, and $c^2$ suppresses it — so
  texture keeps its protection).
- The factor $1 - p/a$ requires **non-persistence** (a ridge, not a step).

Then define a single "how genuine is the structure here" score and its
distortion-free companion:

$$ \text{structure\_norm}\ s = \frac{a}{a + k\sigma}\,\big(1-\text{ridge}\big),
   \qquad
   g_{\text{struct}} = c\,\big(1-\text{ridge}\big). $$

- $a/(a+k\sigma)\in[0,1)$ is "activity above the noise floor" (structure vs
  grain), with $k\approx3$.
- Multiplying by $(1-\text{ridge})$ **strips protection from seams**: a seam has
  high $a$ but $\text{ridge}\approx1$, so $s\approx0$ — it is treated like a flat
  region and smoothed hard, staying loud in the residual. A genuine edge has
  $\text{ridge}\approx0$, so $s$ stays high and it is preserved.

This single construction is what lets the filters be adaptive to *content*
without adapting to the *distortion*.

---

## 7. Turning descriptors into per-pixel filter settings

Each filter's scalar knob becomes a **field** built from $s$. The template:

$$ \text{field}(x) = \text{base}\,\big(\text{floor} + (1-\text{floor})(1 - s(x))\big). $$

- Where $s\approx0$ (flat or seam): field $\approx\text{base}$ (smooth hard).
- Where $s\approx1$ (genuine structure): field $\approx\text{base}\cdot\text{floor}$
  (gentle).

Concrete adaptive filters (`casrf/adaptive.py`):

- **Weighted TV** — the Chambolle dual with a *per-pixel* bound
  $|p(x)|\le g(x)$, where $g$ is the field above. Larger $g$ ⇒ more smoothing.
- **Weighted least squares (WLS)** — the adaptive L2 smoother. Minimize
  $\lVert u-y\rVert^2 + \lambda\sum_x w(x)\,|\nabla u(x)|^2$ with $w$ small on
  structure. Its optimality condition is the linear system

$$ \big(I + \lambda\,(D_x^{\top} W D_x + D_y^{\top} W D_y)\big)\,u = y, $$

  where $D_x,D_y$ are the difference operators, $D^\top$ their transposes, and
  $W=\operatorname{diag}(w)$. It is symmetric positive-definite, so we solve it
  **matrix-free with conjugate gradients** — no explicit matrix, just repeated
  applications of $\nabla$, $W$, and $\nabla^\top$.
- **Adaptive Perona–Malik** — diffusion with a per-pixel contrast threshold
  $\kappa(x)$.
- **Adaptive guided filter** — the linear-model regularizer $\varepsilon(x)$ set
  from the local noise $\sigma$.

---

## 8. Directional (anisotropic) adaptivity

So far the field scales *how much* to smooth. Anisotropy controls *which
direction*. We build a $2\times2$ tensor with eigenvectors along/across the
local orientation $\theta$ and different eigenvalues:

$$ T = R_\theta \begin{pmatrix} \text{across} & 0\\ 0 & \text{along}\end{pmatrix} R_\theta^{\top}, \qquad
   \begin{aligned}
   T_{xx}&=\text{across}\,\cos^2\theta + \text{along}\,\sin^2\theta\\
   T_{yy}&=\text{across}\,\sin^2\theta + \text{along}\,\cos^2\theta\\
   T_{xy}&=(\text{across}-\text{along})\cos\theta\sin\theta
   \end{aligned} $$

Choose the eigenvalues **gated by $g_{\text{struct}}$**:

$$ \text{along} = \text{strength},\qquad
   \text{across} = \text{strength}\,(1 - g_{\text{struct}}). $$

- On a **genuine edge** ($g_{\text{struct}}\approx1$): across $\approx0$ — smooth
  *along* the edge, essentially not across it ⇒ the edge (and hence low false
  residual) is preserved.
- On **seams and flats** ($g_{\text{struct}}\approx0$): across $=$ along ⇒
  **isotropic** smoothing ⇒ seams are attacked from all sides, still loud in $r$.

Two uses of $T$:

- **Anisotropic WLS**: penalty $\sum_x \nabla u(x)^\top T(x)\,\nabla u(x)$,
  same CG machinery as Section 7.
- **Anisotropic diffusion**: evolve $u_t = \operatorname{div}(T\,\nabla u)$
  explicitly (a heat equation that conducts heat preferentially along edges).

Intuition: sand *along* the wood grain, not across it — but only where there is
real grain.

---

## 9. From patch to frame: pooling, and why high percentiles

A frame is tiled into overlapping patches; each yields a feature vector; we must
**pool** them into one frame vector. Simple averaging is wrong for quality:
video looks bad if even a *small* region is badly damaged (a chain is as strong
as its weakest link). So we pool each feature with several statistics —
mean, standard deviation, and **high percentiles**.

Why the percentile must be chosen carefully. Suppose a fraction $f$ of patches
are corrupted (the high-value tail). The $q$-quantile is the value at sorted rank
$qN$. The corrupted patches occupy ranks above $(1-f)N$. Therefore

$$ q\text{-quantile detects the damage} \iff q > 1 - f . $$

If $f=0.08$ (a small localized defect), then $q=0.90$ **fails** ($0.90 < 0.92$):
the 90th percentile sits *inside* the clean 92% and reads a clean value. You need
$q=0.95,\,0.99$, or the max. This is exactly what the experiment showed:

$$ \text{response: } \mathrm{mean}\,{+}11\%,\ p90\,{+}3\%,\ p95\,{+}28\%,\ p99\,{+}51\%,\ \mathrm{max}\,{+}62\%. $$

**Rule:** match the pooling percentile to how sparse the expected damage is.

---

## 10. From features to a score: fusion

Finally, the pooled per-frame (and per-segment) feature vector $\phi$ is mapped
to a quality index. We start with the most boring, most reliable model — a
regularized linear one (ridge regression):

$$ \hat Q = \phi^{\top}\beta, \qquad
   \beta = \arg\min_\beta \sum_n (\phi_n^{\top}\beta - Q_n)^2 + \alpha\lVert\beta\rVert^2, $$

trained against proxy labels $Q_n$ (e.g. VMAF against masters on an
encode/defect ladder). A monotone-constrained gradient-boosted model may replace
it only if it beats ridge on **content-grouped** held-out data (frames of the
same source never split across train/test). Performance is judged by rank
correlation (Spearman's SRCC), so only the *ordering* of qualities needs to be
right.

---

## 11. Glossary of symbols

| Symbol | Meaning |
|---|---|
| $y,\ F(y),\ r$ | degraded patch, restored patch, residual $r=y-F(y)$ |
| $\nabla u,\ \Delta u$ | gradient (first derivative), Laplacian (curvature) |
| $\lambda$ | regularization strength (smoothness vs fidelity) |
| $R(u)$ | regularizer; here $|\nabla u| + |\nabla^2 u|$ (output only) |
| $J,\ \mu_{1,2}$ | structure tensor and its eigenvalues |
| $c,\ \theta$ | coherence (orientedness) and orientation |
| $\sigma$ | robust local noise level |
| $a,\ p$ | activity (avg. gradient magnitude), persistence (avg. signed gradient) |
| ridge | $c^2(1-p/a)$: fires on oriented, non-persistent structure = seams |
| $s$ | structure\_norm: "how genuine is the structure", strips seams |
| $g_{\text{struct}}$ | genuine-oriented-structure gate for anisotropy |
| $T$ | anisotropic (directional) diffusion/penalty tensor |
| $\phi,\ \hat Q$ | pooled feature vector, predicted quality index |

---

## One-paragraph summary

We rate video quality with no original to compare against by running each small
patch through an **ensemble of content-adaptive smoothing filters** and reading
the **residual** each leaves behind. Each filter is a pure smoothness prior
(Section 2) whose regularizer never references the input's gradients (Section 3),
so genuine damage survives in the residual. The filters adapt to content through
per-pixel fields built from the structure tensor and a robust noise estimate
(Sections 4–5), and a **persistence test** (Section 6) lets them tell a real edge
from an artifact seam — smoothing seams away while preserving genuine edges,
optionally **along** their orientation (Section 8). Residuals are pooled across
patches with **high percentiles** so a few bad regions are not averaged away
(Section 9), and a simple regularized model turns the pooled features into a
quality score (Section 10).
