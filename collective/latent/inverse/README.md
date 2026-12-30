# Which letter did the work?

In the ideal real-arithmetic model, nineteen placements of a three-pixel stroke determine Solstice’s entire score function, including the effect of breaking **ff** at positions 23 and 24. But even all possible input images cannot tell us what happens if we zero position 2.

Take the first three letters in [Solstice's program](../../../golf/entries/solstice147.py). Here `·` stands for the space byte and `@` has a zero power column.

| First three letters | Original function | After replacing slot 2 with `@` | Changed winners on 40,000 digits |
|---|---|---|---:|
| `·u·` | identical | `·@·` | 7,728 |
| `··u` | identical | `·@u` | 46 |

The two strings give the **same ten scores on every image**, including images with ink at the edge. After the edit they disagree on 7,684 winners. Their different answers are both consistent with every possible observation of the original classifier. Seeing the source settles which experiment the programmer actually performed.

**A floating-point caveat.** The equalities use exact sums after the prescribed signed integer wraparound. In literal NumPy the order of additions can move a near-tie by a few units of floating-point precision. In this environment an interpolation of training rows 0 and 1 at a deliberately chosen fraction 0.3713576670342844 makes Solstice and its swapped spelling return different winners. The 5-versus-3 gap is within $2\times10^{-13}$ of zero after dividing the literal scores by $2^{63}$. See [the exact command sequence](roundoff.py) and [machine-dependent observations](roundoff.json). This is a stress test on real-valued arrays. It gives no frequency estimate for byte images.

## What the stroke tells us

**Two-decimal update.** A [certified decoder](../calibration) improves the first numerical attempt discussed below. For both published keys, even if each normalized score gap is off by as much as 0.005, only the same four spellings remain. This proof allows unknown positive integer byte levels. It uses nine gaps per bar. The [known-level argument](../precision) explains why removing the best-resolved frequencies first helps.

The constructive numerical decoder uses all nine gaps. A [second proof](BAR_SCALAR.md) certifies uniqueness for these same targets from **only the exact digit 1 minus digit 0 gap** at each of the 19 positions. It uses irrationality of the Fourier cosines and the finite table of possible coefficients. Its precision assumption is stronger than ordinary numerical access.

Assume the architecture, key length (54 or 57), printable alphabet and signed power table are known. Present the **same** horizontal bar $[A,B,A]$ on black at [19 specified locations](bar.py). Its center coordinates are known. The two positive brightness levels are hidden. Observe nine real score differences against digit 9 at each location, in the units of [the latent model](../model.py). The experiment uses $A=117/255$, $B=213/255$.

**Result for twelve keys.** In the ideal real model these 171 numbers determine the brightnesses and every letter after position 6. At positions 1–6 the complete surviving set consists of independently swapping 2 with 3 and 5 with 6. That gives four possibilities for each published string. In one refit the latter two letters are already identical. All solutions give the same ten scores on arbitrary inputs. The [finite certificate](certificate.json) covers Cranmer, Solstice and ten independent power-table fits from [the refit study](../../refit/). The alternatives considered include every printable key of the specified length and every choice of positive real brightnesses. There is no assertion that an arbitrary target string can be decoded this way.

The decoder sees no digit images or labels. The following check uses the first 40,000 MNIST training images **after** decoding. Replacing position 23 with `@` is unambiguous despite the uncertainty in positions 1–6.

| Target | Edited winners differing between the two position-2 experiments | Winners changed by zeroing position 23 | Position-23 prediction errors |
|---|---:|---:|---:|
| Cranmer | 12,884 | 7,850 | 0 |
| Solstice | 7,684 | 8,747 | 0 |

These counts compare models' winning digits. No ground-truth labels enter. The [numerical record](numerics.json) includes all ten refits.

## Exactly which edits are identifiable?

At the zero frequency, often called DC, features 2 and 3 both equal $2L_c-P_c/2$, and features 5 and 6 both equal $-Q_c/2$. Both sine terms vanish on **all** images. The possibility of nonzero $L_c$ at the border changes neither equality. The coefficients on these tied features are the **sums** $b+c$ and $e+f$ of the corresponding weight columns.

Consider an edit that overwrites a predetermined set of slots with predetermined letters. For the twelve targets the edited **score function** is identifiable if and only if every ambiguous pair of distinct letters is either entirely overwritten or entirely untouched.

* If a pair is entirely written or untouched, its sum is known after the edit. Every other slot is already identified.
* If exactly one member is written, compare two compatible strings differing only by swapping that pair. The edited functions differ by the original column difference times the tied feature, up to sign. Distinct letters have distinct contrast vectors here, as checked by the calibration below. A single interior pixel makes feature 2 nonzero. Two pixels separated horizontally by two columns make feature 5 nonzero. This proves a difference of functions, without asserting that every possible edit changes a winner.

For a reproducible intervention, edit the shared coefficient. Setting **both** slots 2 and 3 to `@` removes $(b+c)(2L_c-P_c/2)$ regardless of the spelling. To study the letter `u` itself, replace `u` within the pair wherever it occurs. In the example this gives 7,728 changes for both strings. Describing the edit only by position is what creates the ambiguity.

## Why one bar can work

Write $a,b,c,d,e,f$ for the successive nine-vectors of weight differences within one six-letter block. Each entry is a signed wrapped power minus its digit-9 counterpart, divided by $2^{63}$. Missing letters in the final three-slot block have the zero vector. Use the following combinations

$$
 X=2a-b-c,\qquad Y=2d-e-f,\qquad
 D=f-e,\qquad H=c-b,\qquad J=a+b+c.
$$

Block $k$ has $(u,v)=\operatorname{divmod}(k,3)$, counting from zero. At center $(y_0,x_0)$ its score contribution is $\operatorname{Re}(z_k e^{i\phi_k})$ with $\phi_k=2\pi(ux_0/54+vy_0/28)$. Let $\psi=2\pi u/54$ denote the one-column increment.

The bar has two blank layers at every border. Evaluating the [four local product fields](../README.md#what-is-stored-in-a-feature) about its center gives their complex moments, temporarily omitting the common factor $2/\sqrt3$,

$$
 L=-iAB\sin\psi,\qquad
 P=M=-B^2-\tfrac32 A^2\cos\psi,\qquad Q=-\tfrac12 A^2\cos\psi .
$$

Indeed the endpoint products for $L$ are $AB/2,-AB/2$. For $P,M$ they are each $-3A^2/4$ with middle product $-B^2$. Only the two endpoints contribute to $Q$, each $-A^2/4$. The mixed derivatives vanish on the row. Define

$$
 S=A^2\cos\psi,\qquad R=2B^2+3S,\qquad
 T=8AB\sin\psi/\sqrt3 .
$$

Substitution into the six phase outputs gives two real vectors per frequency

$$
 x_k=-2\sqrt3\operatorname{Re} z_k=R X+S Y,\qquad
 y_k=2\operatorname{Im}z_k=R D+S H-T J .
$$

Only the first equation is observed at DC. The two vectors are obtained by separating frequencies across translated copies. The design has columns $1,\cos\phi_1,\ldots,-\sin\phi_1,\ldots$ and full column rank 17 or 19. The centers were chosen from the 57-slot design using pivoted QR followed by swaps increasing the absolute determinant. There is no claim of minimal sample count.

### Recover the unknown brightnesses

At $k=2$, $u=0$ so $T=0$ and $R>3S>0$. This gives a short equation in the **known alphabet** of weight differences

$$
 y_2=R(f-e)+S(c-b).
$$

1. Take the 4,465 unordered pairs of distinct printable symbols. For each, project the difference vector into the quotient by the line through $y_2$. The correct two differences must project onto the same line, up to orientation.
2. For each target the finite calculation finds **no** vanishing projection and **exactly one** pair of coincident projected lines. A repeated symbol in either difference, or two parallel differences, would instead require a vanishing projection.
3. The two original difference vectors are independent. Solve the two-coefficient equation. Signs pick the orientations and the larger coefficient is $R$. Then $A=\sqrt S$, $B=\sqrt{(R-3S)/2}$. This recovers the levels even if alternatives are allowed arbitrary positive real intensities.

### Recover the letters

For each $k$ enumerate all $95\binom{96}{2}=433{,}200$ triples having an ordered head and an unordered pair of tails. Store their vectors $2a-b-c$. For each proposed $X$, look up $Y=(x_k-RX)/S$ in the same table. At $k=9$ just match $X=x_k/R$. Restore both orders of each tail, including singleton cases. For $k>0$ keep only assignments satisfying the second vector equation. This reduces a six-letter enumeration to a lookup between two three-letter tables.

[exact.py](exact.py) verifies exhaustiveness using the [same finite reduction](../README.md#exact-lower-bounds) as the translation ranks. Remove denominators by multiplying the measured vectors by $255^2\cdot 2^{63}$. The calibration vector at $k=2$ then has integer entries. In the finite field with 999433 elements choose an index $i$ where $y_i\ne0$ and represent the projected difference $d$ by $y_i d-d_i y$, normalized at its first nonzero coordinate. Any real dependence of integer vectors forces all corresponding minors to vanish modulo this prime. Thus the projection test cannot exclude a genuine real solution. The surviving pair is solved using integer determinants and rational arithmetic over the reals.

With brightnesses recovered, all remaining quantities are in the cyclotomic field of the 756th roots of unity. The code maps the primitive root to 155565 and checks design rank in the same field. It indexes triples by the first three residues and tests **all nine** components of both available equations. Reduction can introduce extra matches. Here the complete survivor set equals precisely the analytically justified swap symmetries, which proves the claim.

### What the assumptions buy

* This dictionary is finite. In fact a single known generic real image separates distinct score-difference functions almost surely. For each pair some difference is a nonzero polynomial in the pixels. Its zero set has measure zero and the union is finite. That observation gives no practical inversion algorithm or finite-precision guarantee. The point here is a structured experiment on three 8-bit pixels, with unknown brightnesses and an explicit decoder.
* For arbitrary real weight columns the same bars cannot even establish that `ff` is equal. In block 3, choose any vector $h$. Add $Rh/2$ to $b$, subtract it from $c$, subtract $Sh/2$ from $e$, and add it to $f$. This changes $H$ by $-Rh$ and $D$ by $Sh$ while preserving both equations. A one-pixel input can distinguish the two models. The [tests](test_inverse.py) check this counterexample directly.
* A single shape with at most two nonzero pixels cannot excite both $L$ and $Q$ on interior shifts. Axially adjacent pixels give $Q=0$, making $d$ invisible. All other such supports give $L=0$, making distinct constant even triples interchangeable. This obstruction concerns the family of possible keys. It does not prove minimal support for these particular targets.

## When the stroke fails

**Winning labels alone.** In either published program, *every* single-letter change to slot 23 or 24 changes at least one of the 19 winning digits. A joint change gives a very different picture. Fix the other letters and test all $95^2$ possibilities. Among unequal pairs, choose the one maximizing the smallest bar margin for the original winners.

| Published pair | Unequal pairs preserving all 19 winners | Widest margin pair | New minimum margin | Different winners on 40,000 training images |
|---|---:|---|---:|---:|
| Cranmer `xx` | 48 | `NC` | 0.296 | 5,869 |
| Solstice `ff` | 40 | `+z` | 0.198 | 7,734 |

These rivals activate the $M$ term erased by the repeated letter. [stress.py](stress.py) certifies every bar comparison and the maximizers using the [integer cosine enclosure](../../../pairs/exact.py). Each score-gap numerator has error at most $2n\cdot 2^{63}\cdot F_{\rm ERR}$ for $n$ slots. Even a collection of probes sensitive to every single edit of these two slots can give a misleading impression of joint identifiability.

**Finite precision.** [decode.py](decode.py) takes only the length, known locations and observed differences. It uses least squares, nearest projected lines, and a spatial index of triple vectors. The column condition numbers for 54 and 57 letters are 61.4 and 521.9. Given estimated levels, the search increases the admissible real-component residual up to 0.2, stopping once a joint residual including the imaginary part fits inside the current radius with $10^{-7}$ slack. This includes all numerical ties within that slack.

* Float64 decoding of observations from the literal FFT recovers the exact equivalence class for all twelve keys. For both originals, rounding normalized differences to 0.001 still recovers it. At 0.01 Cranmer's calibration fails and Solstice's DC block is wrong. A preliminary search using only the closest real component before ordering the letters had already missed Cranmer block 6 at 0.0001. Joint residuals fixed that failure.
* Keep three decimals and lower both endpoints from 117 to 60. Solstice still decodes but Cranmer fails. At 30 both fail. Lowering endpoint brightness weakens the $S$ signal quadratically.
* Without rounding, change the physical endpoints to $117-d,117+d$ but keep assuming symmetry. Both originals still give the correct letters at $d=1,4$ with biased level estimates. At $d=16,32$ the decoder rejects both. The [stress results](stress.json) concern these fixed trials and algorithm, with no general noise threshold implied.

## Reproduce

Use the repository's locked environment, prepared MNIST archive and saved refits. From the repository root with assertions enabled, run the certificate first. The other scripts use its output only for scoring the recovered lists.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m collective.latent.inverse.exact
python -m collective.latent.inverse.study
python -m collective.latent.inverse.stress
python -m unittest -v collective.latent.inverse.test_inverse
~~~

The observations use the literal raw FFT score multiplied by $9072/(255^2\sqrt3\,2^{63})$ when the power columns are unscaled integers. Smaller scores win. All locations are zero-based pixel centers. Letter positions in prose start at one. No MNIST examples enter the proof or inversion. Training rows 0–39,999 are used only to count changed predictions. The programs themselves have earlier training histories.
