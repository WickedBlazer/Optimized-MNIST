# What is one exact score worth?

There is an instructive trap in counting the number of measurements required to identify a classifier. We fix the original 54 or 57 slots, input units and signed power convention. The only unknown is the readout. All statements here use the mathematical Fourier transform, with no floating-point rounding.

* With an arbitrary **rational** scalar readout and rational pixels, three symbolic readings of that score suffice to identify its value on every image. Three are necessary. On images with zero DC first derivative, two suffice and are necessary on that domain.
* With the standard **printable** readout and either 93 or 95 letters, two symbolic readings of just the score for digit 0 determine **all ten score functions** for every key. These are MNIST training rows **0 and 71**, a 5 and a 7. Any gap involving digit 0 works too. We make no minimality claim for printable strings.
* For 57 letters over the 93-character alphabet, two equal-size outputs would each need at least **186 bits** for this universal identification. Two floating-point scores cannot carry that guarantee.

A symbolic reading here supplies all the coefficients of an algebraic number in a known number field. Asking for one has a very different cost from asking for a digit prediction. The [one-bar study](../latent/inverse/) includes a separate decoder that takes ordinary numerical margins on several images.

## How three images can have rank 46

Put $z=\exp(2\pi i/756)$. All the cosines in the stencil formula use integer phases in units of $2\pi/756$. For example, at column $x$, row $y$, horizontal frequency $u$, vertical frequency $v$ and phase index $r$, the angle is represented by $14ux+27vy+252r$. For integer pixel intensities the gradients have at worst two factors of $1/2$. Hence $8\cdot9072 f_j$ is an integer polynomial in $z$, using $2\cos(2\pi k/756)=z^k+z^{-k}$. The factor 9072 is the inverse-transform denominator.

Reduce each polynomial by the cyclotomic polynomial $\Phi_{756}$ of degree 216. The resulting 216 rational coefficients are unique. The numbers here lie in its real subfield of degree 108, so many coordinates are dependent. We keep the power basis for a simple integer calculation. [check.py](check.py) constructs it by exact division of $x^n-1$ by cyclotomic polynomials for proper divisors. It also evaluates these tables numerically at $z$ and compares to NumPy.

One image now gives 216 linear equations in the **rational** readout coefficients. This step fails for arbitrary real coefficients. A linear combination with real weights can vanish at $z$ without being the zero polynomial. The exact arithmetic assumption is also why a finite precision sample is insufficient for this argument.

Write $b$ for the independent feature columns. At DC use $(f_1,f_2,f_4/2)$, then the first five slots of each complete nonzero group, then any final three. With 54 or 57 original slots the reduced dimension is $43$ or $46$. Stack the power-basis coordinates of $b$ for training rows 0, 1 and 71. The [rank check](check.json) finds full column rank modulo the prime 999433. The rectangular integer matrix therefore has full rank over the rationals. As a cross-check, fraction-free elimination and rational back substitution recover all ten reduced readouts separately from each published program.

Rows 0 and 1 have a blank border, so $f_1+2f_2=0$. Removing the first column gives ranks 42 and 45 on just these two rows. Thus the two score readings determine the score on every input satisfying this identity. On the other hand all DC features are rational on rational pixels. Each query gives only **one** rational equation in the DC coefficients. Their spans have dimensions three for arbitrary borders and two in the restricted experiment. Any fewer queries leave a rational DC ambiguity, even with all other weights known. This argument also covers deterministic adaptive choices by following the same observation path.

## Why two digit-0 scores suffice for printable weights

Stack rows 0 and 71. The coefficient table has rank one below full, and its only rational ambiguity is supported on the three DC coordinates. The two DC rows after scaling are

$$
\begin{pmatrix}
-44913288&22456644&-5866364\\
-61846004&28555090&-1453438
\end{pmatrix}.
$$

Its primitive integer null vector is $(301060741631,664135026619,237389985747)$. Any integer solution of the homogeneous system is an integer multiple of this vector. This follows from coprimality of its entries and Bézout's identity.

Let $g(a)$ be the signed digit-0 power of character $a$, or any one difference of that power with a rival's power, taken **after** the wrap. The first reduced weight is $g(a_1)$. Among all $95\cdot94$ ordered differences for distinct letters, **none** is divisible by 301060741631. This finite test holds for all ten choices of $g$. So two compatible readouts have the same first weight, and the entire ambiguity vanishes. The code also solves for one rational solution with first weight zero, then intersects its affine line with the candidate first weights.

The [alphabet certificate](../layout_fit/PROBE.md) now applies. A scalar function of this kind fixes the full ten-score map. Only score-preserving permutations and zero-sum constant triples remain ambiguous. Even an ideal function observer need not know the exact source order. A position-specific intervention can still give different answers.

## How much precision would be enough?

For 57 letters and alphabet size 93, the [exact count](../layout_fit/PROBE.md) gives $2^{370.761\ldots}$ distinct score maps. A pair of $b$-bit messages can distinguish at most $2^{2b}$ possibilities, hence $b\ge186$. This counts possible messages and does not model the entropy of trained strings.

A deliberately loose sufficient bound shows why it matters how the score is transmitted. Use the literal digit-0 score divided by $2^{63}$. For one probe, multiply any nonzero difference by $D=8\cdot9072\cdot2^{63}$. The result is a nonzero real algebraic integer $\alpha$. Let $B$ be $(2^{64}-1)$ times the largest sum of absolute values of all entries in the integer feature table of either probe. All conjugates of $\alpha$ are bounded by $B$, since roots of unity have modulus one. Its norm in the degree-108 real field is a nonzero integer. Thus

$$
 1\le |N(\alpha)|\le |\alpha|B^{107},\qquad
 |\Delta s_0|\ge 1/(D B^{107}).
$$

With exact scoring followed by fixed-point rounding, 10,278 fractional bits per score and sufficient integer range separate all maps of length 57. The bound uses the literal stencil table. It applies to digit 0 and is very far from a necessary precision. We do not claim an efficient numerical inverse at that bound.

For comparison, the [practical least-squares decoder](../layout_fit/PROBE.md) uses 43 or 46 selected images and tests ordinary score rounding directly. The algebraic calculation explains what unlimited precision buys. It never reduces the byte cost of the classifier.

Run `python -m collective.symbolic.check` from the repository root after preparing the MNIST training archive.
