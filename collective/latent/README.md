# Two ampersands and a missing direction

Move a digit one pixel in each direction. Collect nine sets of scores, including the original image. Can you predict what the scores will do when the digit moves **two** pixels to the right?

For [Solstice’s 147-byte program](../../golf/entries/solstice147.py), yes, provided the ink stays away from the border. For [Cranmer’s 154-byte program](https://x.com/MilesCranmer/status/2137236204248764563), one degree of freedom remains. The reason is a pair of ampersands, one at position 19 and one at 37. A single replacement removes this ambiguity. A different arrangement of just eight observations also removes it, keeping the original key.

![Two real-valued digits round to the same 0. The repeated weights cancel completely after moving one pixel right. At two pixels the cancellation fails and the winners are 8 and 0.](ampersands.png)

Two types of repetition behave differently.

* The letters **ff** in Solstice and **xx** in Cranmer delete a direction from every translated score vector. A label probe can decode digit information from the feature they delete. See [issue 1](https://github.com/WickedBlazer/Optimized-MNIST/issues/1).
* The two **&** characters in Cranmer leave a direction active but hide it from a particular collection of interventions. All ten scores can be identical on all nine views and the winners can differ on the tenth.

The results here concern ordinary real-valued score differences, with the exact signed power columns used by the programs. Access to winning labels alone is insufficient for these reconstructions. Positive shifts move ink down and right. Positions in keys are one-based. Training indices start at zero.

## What is stored in a feature?

Write $X$ for the intensity field and $D_x,D_y$ for NumPy's horizontal and vertical differences. Consider four images of local products

$$
 L=X(D_x-D_y)X,\quad P=X(D_y+D_x)^2X,\quad
 Q=X(D_y^2-D_x^2)X,\quad M=X(D_y-D_x)^2X.
$$

Here $M$ names a spatial field, distinct from the scalar called $M$ in Part I. At frequency $(u,v)$, let $L_c,L_s$ be its cosine and sine sums against $2\pi(ux/54+vy/28)$. Use the same subscripts for the other fields. Multiply by $2/\sqrt3$ and give columns 0 and 27 half weight. With intensities in $[0,1]$ these conventions match [the spatial implementation](../../golf/features.py). The FFT uses frequencies $(0,0),(0,1),(0,2),(1,0),\ldots,(2,2)$ in that order. Cranmer appends the even half of $(3,0)$.

For $\alpha=0,2\pi/3,4\pi/3$ the two triples are exactly

$$
 e_\alpha=2L_c+P_c\cos\alpha-Q_s\sin\alpha,\qquad
 o_\alpha=Q_c\cos\alpha-M_s\sin\alpha.
$$

Expand the row and channel phases in the two-component FFT, as in [Mocz's derivation](https://github.com/pmocz/noether/blob/d6966dc1896ae3275ab79eaa540943e68287d632/examples/mnist/tiny_mnist.py#L145-L160). The two second-derivative combinations are the square of a sum and the square of a difference because the mixed derivatives commute. Adding the three even phases isolates $L_c$. The first even and odd phases and the two differences then recover the other four observed coordinates. Only the odd triple always adds to zero.

At nonzero frequency, an image supplies **five** visible coordinates $L_c,P_c,Q_s,Q_c,M_s$. The other three $L_s,P_s,M_c$ can enter after translation, because $Z_c+iZ_s$ rotates by $\exp(i\phi)$ with $\phi=2\pi(u\,dx/54+v\,dy/28)$. This statement holds when both images have at least two blank border layers and no ink is lost. The product fields then translate without changes to the stencils or FFT endpoint factors. At DC only $P_c,Q_c$ remain on that support. The global sum of $L$ vanishes by skew symmetry of central differences. DC $M_c$ is absent even after a shift.

| Interior representation | 54 slots | 57 slots |
|---|---:|---:|
| One full feature vector | 42 | 45 |
| Full feature vector plus its diagonal one-pixel shift | 66 | 72 |
| Translated score differences with published weights | 64 | 68 |
| Center plus all eight neighboring score differences | 64 | 67 |
| Additional active coordinates obtainable from shifts given the entire center feature vector | 23 | 25 |

These are exact dimensions on real images. A diagonal shift suffices for the full feature vector because every nonzero frequency used here has nonzero sine at that shift. The extra even half observes three coordinates and has three more available through translation. Its missing $M$ field never enters. Before this removal the full interior moment chart for ten frequencies has $3+9\cdot8=75$ coordinates. A checked Jacobian on the support of an actual digit has rank 75, so the inverse function theorem gives an open set of jointly attainable values. The [certificate below](#a-real-input-witness) establishes this stronger result than linear independence.

On arbitrary borders, the single-view ranks gain exactly one, giving 43 and 46. For example, place a separate nonzero pixel at row 0, column 4 next to a digit with four blank border layers. The one-sided vertical derivative makes $L_c$ at DC depend on the square of the new intensity. It vanishes in every tangent direction on the interior support. This gives an additional Jacobian direction. If a strictly interior point of the whole intensity box is desired, a small perturbation of all remaining pixels preserves the nonzero minor.

## How repeated characters affect a whole score trace

Write $a,b,c,d,e,f$ for the six successive ten-vectors of weights in a group. Subtract their digit-9 entries when using nine score differences. Substitution into the phase formulas gives

$$
 2(a+b+c)L_c + [a-(b+c)/2]P_c
 + [d-(e+f)/2]Q_c + \tfrac{\sqrt3}{2}(c-b)Q_s
 + \tfrac{\sqrt3}{2}(f-e)M_s .
$$

When $e=f$, $M_s$ disappears. The translated version of $M_s$ is the only way $M_c$ could enter. Both coordinates disappear permanently. The positions 23 and 24 in the published keys do exactly this. In the last even group of Cranmer, the first character is @. Its column is zero. The $L_c$ and $P_c$ vectors are then proportional, so one combination of these fields and its sine companion disappear. These give the upper bounds 64 and 68 in the table. Equal letters at **other** positions can have other effects. In the refit with seed 8147, WW at positions 8 and 9 deletes the $Q_s$ term directly but $Q_c$ still rotates into view.

For the ampersand, put $\theta=2\pi/54$. Change only the two hidden coordinates $(L_s,P_s)$ by $(1/6,2/3)\lambda$ in one pure-horizontal group. The resulting score change is exactly $-a\lambda\sin(\phi)$, since the contributions from $b$ and $c$ cancel. This uses one effective output vector, the first letter of that group.

Take $\lambda=\sin(2\theta)$ at $(1,0)$ and $\lambda=-\sin\theta$ at $(2,0)$. Denote that combined change by $h$. The first letter in both groups is &. The score change for any vertical shift and horizontal shift $x$ is its column times

$$
 \sin\theta\,\sin(2\theta x)-\sin(2\theta)\sin(\theta x).
$$

It vanishes identically for $x=-1,0,1$. At $x=2$ it equals $2\sin\theta\sin(2\theta)(\cos(2\theta)-\cos\theta)$, which is nonzero. This direction also leaves every unshifted feature unchanged. In this sense, an intervention can be blind to a signal even when the model uses it.

### Exact lower bounds

[model.py](model.py) constructs $D_A$ mapping all 66 or 72 packed coordinates to the nine score differences against digit 9 stacked across a list $A$ of shifts. [ranks.py](ranks.py) independently builds these matrices from phases modulo 999433. The unnormalized signed weights are reduced **after** wraparound. All angles are multiples of $2\pi/756$. Mapping the corresponding primitive root to 155565, of order 756 modulo that prime, respects the cyclotomic polynomial and all denominators here. Rank cannot increase under this reduction. Matching an upper bound therefore certifies equality over the reals.

Eight views suffice for both keys. Take the $3\times3$ grid, discard $(-1,-1)$ and $(1,1)$, and add $(0,2)$. The rank reaches 68 or 64. Seven sets of nine scalar differences give at most 63. On the open set of attainable moments even a nonlinear reconstruction from seven fixed views cannot recover all scores, since the linear observation leaves a direction along which some other score gap changes. The same lower bound applies to deterministic adaptive choices on that set by following a fixed observation transcript. This counts nine differences per view and assumes no observation of pixels.

If the original feature vector is also known, three shifted score vectors suffice, at $(0,1),(1,0),(1,2)$. Two sets of differences cannot cover the required 23 or 25 hidden dimensions. Even one diagonal shift has rank nine on hidden coordinates alone. Thus every shifted score difference against digit 9 can vary locally and independently while the full unshifted feature vector stays fixed.

### A 1,140-case check

We ran all 95 choices at position 19 in the two published keys and ten new power-table fits from [the refit study](../refit/). For the 11 shorter models, the only nonzero replacement making the nine nearby views insufficient was the letter at position 37. For Cranmer two additional characters give this failure, 9 and P, the nonzero letters of the final @9P group. At that pure-horizontal frequency, hidden changes $(L_s,P_s,Q_c)=(0,1,\mp1/\sqrt3)$ produce the individual 9 and P columns times the sine of the third harmonic. Pair either with the matching first harmonic exactly as before. In all twelve keys @ at position 19 removes two dimensions from the full translated family.

In the ten independently fitted power keys, seven have all 66 dimensions. Fitted keys 8147 and 8149 repeat an odd letter at 23–24, and 8148 does so at 41–42. They each lose two dimensions. None of these ten has the specific nearby-view ambiguity of Cranmer's original. The [rank report](ranks.json) records the results. These claims are for these keys and substitutions. We have not asserted a universal rank formula for arbitrary strings.

## A real-input witness

Two real-valued arrays round to **the same MNIST training 0**, row 20840. Both predict 0 at center. Their 57 unshifted features and all ten scores on every one-pixel view agree exactly in the ideal real model. Move the ink two columns right. One array predicts **8**, the other **0**. This is an intentionally constructed near-tie. It establishes an existence claim about continuous intensities. The two arrays are identical after ordinary 8-bit rounding.

[The numerical search and integer certificate](witness.py) use 202 grayscale pixels with raw values strictly between 0 and 255. Pixels equal to 0 or 255 stay fixed. The row was chosen from training positions below 40,000 after inspecting margins and conditioning. A small common change brings the 8-versus-0 gap near zero at the two-column shift. One endpoint is a fixed decimal array $x_-$. The other is specified by the target
$$
 H(x_+)=H(x_-)+40h,
$$
where $H$ uses raw intensities and four times the unweighted trigonometric sums. The [decimal approximation](endpoints.json) to $x_+$ is $y$.

Each integer stencil for $4D$ in the four fields has row and column absolute sums at most 16 on the interior. Thus $\|H(v)\|_\infty\le B\|v\|_\infty^2$ for $B=16\cdot202$. The Jacobian is computed with both product terms, transposing the stencil in the second. We use [the earlier rational cosine table](../../pairs/exact.py) with error at most $10^{-30}$ per entry. Put $J=H'(y)$. For a proposed rounded right inverse $R_0$, the code bounds $\|I-JR_0\|_\infty<10^{-8}$ using integers. Therefore $R=R_0(JR_0)^{-1}$ exists and $\|R\|_\infty<0.21$. The same check on the 75-coordinate chart with the three missing terms restored gives defect below $10^{-8}$, proving the rank claim above.

The target residual $b=H(x_-)+40h-H(y)$ has norm below $2\cdot10^{-8}$. For $r=10^{-7}$ the map $v\mapsto R(b-H(v))$ maps the closed radius-$r$ infinity ball into itself and has Lipschitz constant at most $2Br\|R\|_\infty<1$. Its fixed point gives $x_+=y+v$. Both stored approximations are within a third of a raw level of the training image, with ample rounding slack.

Finally evaluate $x_-$ from the original Fourier sum and add the **exact analytic** change from $40h$ for $x_+$. The independent cosine enclosure certifies strict margins at center and at the shifted pair. In the normalized units of [model.py](model.py) the shifted margins are about $8.36\cdot10^{-8}$. The numerical FFT checks in [collision.json](collision.json) use the two saved decimal arrays, giving at most $1.85\cdot10^{-13}$ discrepancy in nearby scores. The existence proof supplies equality.

## How large is the ambiguity on actual handwriting?

Use the known key and measure each translated margin vector $m_A$. Predict unseen shifts $B$ by $D_BD_A^\dagger m_A$. Without rounding, the only residual for Cranmer's nine nearby views is the projection onto the direction $h$ above. This predicts the entire signed error vector, including which digit comparisons change. The measured maximum error against that formula was $5.81\cdot10^{-11}$.

Within training indices 0–39,999, 9,651 images have four blank layers. We held out shifts $(0,-2),(2,0),(2,-2)$ for prediction. These give 28,953 target views. The full numerical results, per-target errors and border controls are in [forecast.json](forecast.json).

| Model and probes | Unrounded margin RMSE | Wrong predicted winners | Wrong with margins rounded to 0.1 |
|---|---:|---:|---:|
| Cranmer, nine nearby | 0.1122 | 46 | 143 |
| Cranmer, eight as in proof | $1.6\cdot10^{-11}$ | 0 | 381 |
| Cranmer, eight spread out | $1.3\cdot10^{-12}$ | 0 | 23 |
| Solstice, nine nearby | $2.3\cdot10^{-12}$ | 0 | 139 |
| Solstice, eight as in proof | $4.5\cdot10^{-12}$ | 0 | 315 |
| Solstice, eight spread out | $7.9\cdot10^{-13}$ | 0 | 27 |

A wrong prediction means disagreement with the classifier run on the actual shifted input. Reusing the center winner would disagree 5,126 times for Cranmer and 5,541 for Solstice. The 46 misses belong to this particular minimum-norm decoder. Other priors on handwriting could improve its fit. The witness establishes a worst-case impossibility for any decoder on real images.

Exact rank can hide severe instability. In packed moment units the ratio of largest to smallest nonzero singular value for the proof's eight views is about 218,000 for Cranmer and 91,000 for Solstice. [forecast.py](forecast.py) selects an alternative eight out of 512 proposals with seed 803. The choice minimizes the larger root-mean-square noise gain over the two known decoders on the 25 shifts within two pixels. It uses no image measurements. In the target directions the gain for Cranmer falls from 37.04 to 2.53. On 7,541 development images outside the border condition, selected by index divisible by four, even these spread-out views miss 407 of 22,623 Cranmer winners and 272 Solstice winners with unrounded observations. Actual pixel motion can change the derivative stencils and discard ink.

## Replay

Use the repository's locked Python dependencies, prepared MNIST archive and saved power-table refits. Run from the repository root with Python assertions enabled.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m collective.latent.ranks
python -m collective.latent.witness
python -m collective.latent.forecast
python -m collective.latent.plot
python -m unittest -v collective.latent.test_latent
~~~

The numerical witness search also runs each time. The saved endpoint decimals are used for the portable certificate. No MNIST test images are used. All fitting and example selection in this branch stay within the first 40,000 training rows. The original published programs may have seen all 60,000.

The adapted digit graphic uses MNIST by Yann LeCun, Corinna Cortes and Christopher J. C. Burges, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
