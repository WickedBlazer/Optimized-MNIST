# How much can normalization explain by itself?

Normalizing features constrains which coordinates can move together. For a unit
vector $x=\mu+\delta$ from one class with covariance $\Sigma$, centering
$1=\|x\|^2$ gives

$$
2\mu^T\delta=\mathbb E\|\delta\|^2-\|\delta\|^2,\qquad
\Sigma\mu=-\tfrac12\mathbb E[\delta\|\delta\|^2].
$$

This is exact. The class covariance need not vanish along the mean. For small
changes at an individual prototype, however, differentiating $x^T x=1$ gives
$x^T dx=0$. Can that constraint account for the useful cross-frequency terms?

## Two ways to restrict variation to a plane

Give each class its real mean and block diagonal covariance $D$ on the first
20,000 training rows. Start with independent frequency blocks. For a unit
normal $n$ take either of the following covariances.

* **Condition** a Gaussian with covariance $D$ on $n^T dx=0$. This gives
  $C=D-uu^T/q$ where $u=Dn$ and $q=n^TDn$. Use $D$ if $q=0$.
* **Project** every change perpendicular to $n$. This gives $PDP$ with
  $P=I-nn^T$.

For $q>0$, conditioning is equivalent to subtracting $u(n^T dx)/q$ from the original
Gaussian change. The residual is uncorrelated with $n^T dx$, so it is independent
of this scalar. Projection subtracts $n(n^T dx)$ instead. Both remove every
component along $n$. They agree for isotropic $D$.

For a single normal, before matching, conditioning gives cross-block terms
$-u_g u_h^T/q$. Projection gives $-n_g u_h^T-u_g n_h^T+qn_g n_h^T$.
Consequently an off-diagonal block has rank at most one or two respectively.
Blockwise recoloring preserves the bounds, though it can change the tangent
plane itself. For $k$ normals, averaging before recoloring multiplies these
bounds by at most $k$.

We tried the direction of the supplied class mean alone and the same three
unit feature vectors per class as in the [motion study](README.md). We matched
the real blocks by the same [recoloring](../strokes/NORMALIZATION.md). We used
the same eight seeds, 22 strings, 1,191 single omissions and the same
rows 20,000–39,999 for cross-covariance and donor comparisons. The mean-only
conditions are deterministic. The last two columns use the exact empirical
donor targets in [bridge.json](bridge.json).

| Plane constraint | Mean hits | Gap variance error reduction | Cut Spearman, Solstice | Cranmer |
|---|---:|---:|---:|---:|
| Independent blocks | 685 | 0% | undefined | undefined |
| Condition on class mean | 694 | −5.4% | −.063 | −.172 |
| Project using class mean | 685 | −8.9% | −.258 | −.307 |
| Condition on three prototypes | 682.5 | −8.6% | −.206 | −.282 |
| Project using three prototypes | 682.4 | −10.9% | −.395 | −.422 |
| Signed smooth motion | 924.6 | 70.1% | .934 | .944 |

Conditioning on the class mean reduced squared error for the entire 54-slot
off-block matrix by 10.4%, despite increasing error in the directions selected
by the actual strings. A constraint can explain some dependencies while missing
the ones the keys exploit. These exploratory controls address two specific
models of normalization.

## What if only the denominator stops moving?

Let $F$ be the raw feature map, $x=F/\|F\|$, and $H=F'/\|F\|$.
When the input changes, $H$ divides by the original length. Differentiating
the length as well gives the usual $J=(I-xx^T)H$. The difference removes the
part of the change that points along $x$. For any pixel covariance $A$,
write $B=HAH^T$. The effect on a single prototype is exactly

$$
JAJ^T-B=-x(Bx)^T-(Bx)x^T+(x^TBx)xx^T.
$$

This correction has rank at most two before matching. Recoloring depends on
the supplied covariance, so the bound need not hold afterwards.

We kept the means, normalized target blocks, prototypes and motion model fixed
and replaced $J$ with $H$. We also repeated the four [sign controls](polarity.py)
with $H$. The labels below give the axis used to fold gradients into a common
half-plane. Every fold keeps the magnitude of every pixel covariance. The
pattern of signs changes all across the image, including along single edges.

| Gradient and derivative | Mean hits | Gap variance error reduction | Cut Spearman, Solstice | Cranmer |
|---|---:|---:|---:|---:|
| Signed, ordinary $J$ | 924.625 | 70.1% | .934 | .944 |
| Signed, frozen $H$ | 908.250 | 68.5% | .926 | .938 |
| Vertical fold, frozen $H$ | 747.625 | −2.8% | .713 | .784 |
| Horizontal fold, frozen $H$ | 729.500 | 13.0% | .716 | .692 |
| Down-right fold, frozen $H$ | 746.000 | 9.8% | .774 | .783 |
| Up-right fold, frozen $H$ | 760.250 | 11.3% | .738 | .740 |

Differentiating the norm added 4–31 hits per draw. The pooled result hides
exceptions. On Cranmer alone the mean fell from 43.75 to 43.375, and mean
absolute cut error rose from .0160 to .0164.

With the denominator frozen, retaining signs beat every fold on each draw by
at least 75 letters and 22 percentage points of error reduction. It also gave
higher rank correlation and lower absolute cut error for **each published key**
in every paired comparison. The comparison supports the importance of relative
signs in this calibrated motion model. It leaves open how the original
writers moved their pens and how well a model without calibrated blocks could
perform. Repeated draws reuse the same strings and comparison rows.

## Why a sign flip resembles a frequency swap

For two pixels on [opposite sides of a stroke](signs.md), the variance of
their sum is $A_{pp}+A_{qq}+2A_{pq}$. Reversing one sign turns the last
plus into a minus. The variances at both pixels stay fixed.

More generally, let $S$ be the flipped pixels and $R$ the diagonal sign matrix.
The changed pixel covariance $RAR$ even has the same eigenvalues as $A$,
since $R^{-1}=R$. For a single class gap with coefficient vector $d$ put
$h=J^Td$ or $H^Td$. Before block matching, the change in variance is

$$
h^T(RAR-A)h=-4\sum_{p\in S,\,q\notin S} h_p A_{pq} h_q .
$$

Only pairs across the partition change sign. Both orders of a pair appear
in the quadratic form. In a [frequency swap](../MOMENTS.md), an independent
donor erases the corresponding cross terms instead, giving a factor of
$-2$. The two partitions act on different variables. The sign identity
applies before matching. Recoloring uses the same rule for every model,
but the matrix it applies depends on each model's own within-block covariance.
Both the original signs and the resulting change of scale can affect the
final numbers. This test cannot assign the observed losses to the highlighted
pair of pixels.

## Reproduction

[The synthetic check](test_tangent.py) recovers all 784 columns of $F'$ using
the literal FFT at $I+e_p$ and $I-e_p$. Their half-difference is exact because
$F$ is quadratic. It also constructs the full spatial covariance by blurring
and centering each of 784 input impulses, and checks both forms of the
Jacobian and the signed motion covariance for both feature counts.

Run `python -m unittest collective.generative.test_tangent` and
`python -m collective.generative.tangent` from the repository root. The
latter uses published donor targets from [bridge.json](bridge.json) and the
[development refits](../refit/keys.json).
See [the full results](tangent.json).
