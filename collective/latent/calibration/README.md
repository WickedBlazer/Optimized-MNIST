# Reading the string through rounded observations

The [three-pixel experiment](../inverse) still works with **two decimal places and unknown byte brightnesses**. This is a worst-case guarantee for the two published strings, including alternatives that use different intensities. The first decoder's failure at two decimal places was algorithmic.

Fix the 54- or 57-slot architecture, 95 printable symbols, signed power table, [19 positions](../inverse/bar.py), and absolute units. Each image has the same symmetric bar on black. The target uses intensities 117, 213, 117. A rival may choose **any two positive byte levels** for the endpoints and center. Take each digit's score minus that of 9, then multiply by $9072/(255^2\sqrt 3\,2^{63})$ if using the literal FFT on raw pixels with unscaled integer weights. There are 171 numbers. Rounding applies to the normalized differences, not to the individual scores.

**Result.** For each published target, give each observation an arbitrary error of at most 0.005. Every compatible explanation with that same error budget has the original brightnesses and the same letters, up to the two swaps at zero frequency. All four spellings give exactly the same ten scores on every image in the ideal model. This is stronger than checking just the nearest-hundredth table. By the triangle inequality we have to rule out all rival noiseless tables within **0.010** of the target in maximum absolute error.

Two complementary checks make the proof concrete.

* [The known-level study](../precision) handles the original brightness pair. Its proof subtracts one resolved frequency at a time. We rule out all **other** brightness pairs below.
* [A constructive decoder](read.py) takes just the length and integer hundredths. It was run on the [separately certified tables](../precision/certificate.json). [Its complete output](read.json) lists the surviving brightnesses, spelling alternatives and branch counts. It receives no letter of the target, no training data, no brightness and no optimizer history. Knowing exactly which architecture and units to try is essential.

## A limit with a change of winning digit

An ambiguity appears quite close to our guaranteed tolerance. Replace a single space, ASCII 32, by a backtick, ASCII 96. The wrapped columns differ only on digit 0, by $3/128$ in the normalized weight units. For [each alternative](limits.json), take the midpoint between its response table and the actual one. Half their maximum distance bounds the error required to make that observation possible from either model.

| Target | Slot | Half-distance, enclosed | Training example | Actual → alternative |
|---|---:|---:|---:|---:|
| Solstice | 3 | 0.006857126 to 0.006857127 | 1121 | 5 → 0 |
| Cranmer | 42 | 0.011088435 to 0.011088436 | 3814 | 0 → 6 |

The [check](limits.py) uses integer stencils and cosine enclosures on the bars and these selected handwritten images. These are upper bounds on **worst-case additive error** for this observation design. The midpoint construction makes no claim that a particular decimal rounding rule yields the same two tables. In particular it does not contradict the two-decimal result.

## Step 1 · Bound the brightnesses with one frequency

Let $y$ be twice the imaginary part of the second nonconstant Fourier coefficient of the nine score gaps. The [certified left inverse](../precision/certify.py) gives a row-sum bound 5.5 for either design. Thus $y$ can change by at most 0.055 per coordinate if the full table changes by at most 0.010.

Write $d=f-e$ and $h=c-b$ in the [bar equations](../inverse). Both are differences of two printable nine-vectors. Independently they have at most $95\cdot94+1=8{,}931$ possible values, including zero. For unknown endpoint and center bytes $a,b$ and $N=255^2$, any compatible string must have

$$
\left\|Ny-(2b^2+3a^2)d-a^2 h\right\|_\infty\le 0.055N .
$$

The occurrence of $y$ here refers to the exact target, calculated directly from its letters by integer arithmetic. Multiply by $Q=100{,}000$ and round the entries of $y,d,h$ to the nearest integers $Y,D,H$. The three rounding errors add at most $(1+5+1)N/2$. It therefore suffices to check the weaker inequality with integers and right side $5504N$.

Fix a pair $D,H$ and take $p$ maximizing $|D_p|$. Eliminate $b^2$ between coordinate $p$ and each other coordinate $i$ to obtain

$$
\big|N(D_pY_i-D_iY_p)-a^2(D_pH_i-D_iH_p)\big|
  \le 5504N(|D_p|+|D_i|).
$$

Intersect the resulting intervals for $a^2$. For each surviving byte $a$ intersect the original inequalities for $b^2$ and test every allowed square. Zero coefficients give either no constraint or an immediate contradiction. When $D=0$ the first pass skips nothing. With $|Y_i|\le24Q$ and $|D_i|,|H_i|\le4Q$, all intermediate products and sums are smaller than $256NQ^2<2^{59}$. The compact [integer kernel](levels.cpp) agrees with direct enumeration on [toy tables](test_levels.py), including zero rows and ties.

This [first test](levels.py) alone certifies the brightnesses at the tighter error 0.0005, when $y$ can move by at most 0.0055. See [levels.json](levels.json). At error **0.005** it retains 70 pairs for Solstice and 65 for Cranmer. Those counts include the true pair, 117 and 213.

## Step 2 · Search the remaining levels with the whole table

Write the real array of ideal gaps as $DZ$, where the rows of $Z$ are the spectral vectors $x_k,y_k$ in the [bar equations](../inverse) and the corresponding columns of $D$ are $-\cos\phi_k/(2\sqrt3)$ and $-\sin\phi_k/2$. At DC the sine term is absent. In [alternate.py](alternate.py) we use integer matrices $D_*$ and $Z_*$ on scales $L=10^{12}$ and $q^2=10^{16}$ respectively.

**Arithmetic budget.** Rounding the weight differences against digit 9 at scale $q$ gives error at most $1/(2q)$ per entry. Rounding each bar multiplier gives error below $1/q$ by the cosine enclosure. In the notation of the bar equations, $R\le5$, $S\le1$, $|U|\le5$, $|2a-b-c|\le 8$, $|f-e|\le4$, $|a+b+c|\le6$. Here $a,\ldots,f$ are gap columns, distinct from the brightness variables above. Thus every fixed-point component has magnitude at most $54q^2$ and spectral error below $41/q$. For example, $R(2a-b-c)$ has error at most $(8+5\cdot 2)/q$. A design entry has error below $1/L$. Over at most 19 columns the gap error is bounded by $19(41/q+54/L)<10^{-5}$. We allow twice that in the separation test. The spectral table search uses signed 64-bit products, with intermediate magnitudes below $128q^2$. Design products, including projections and scales, use Python integers.

**Pruning.** Let $C$ denote the target response on scale $Lq^2$. For the exclusion test it is $D_*Z_{*,\rm target}$. A necessary condition for an alternative is

$$
\|D_* Z_*-C\|_{\max}\le \tau L q^2,
\qquad \tau=0.01002.
$$

Here $\|\cdot\|_{\max}$ is the largest absolute entry. Subtract the contribution of assigned columns to give a remainder $B$. Let $D_F$ denote the unassigned columns of $D_*$. We seek the next spectral row, indexed by $i$. Pick an integer row $p$ close to $L$ times the corresponding row of the pseudoinverse of $D_F/L$. The integer residual $r=pD_F-L^2 e_i^T$ gives the bound

$$
\|L^2Z_{*,i}-pB\|_\infty\le
\|p\|_1\tau Lq^2+54q^2\|r\|_1 .
$$

For rows approximating the left nullspace use $e_i=0$ and zero on the left in place of $Z_{*,i}$. These reject a choice of earlier blocks without examining new letters. The inequality holds for **any** proposed $p$. Floating-point pseudoinverses affect efficiency only.

For each remaining level pair, branch on frequencies in the order 7, 1, 4, 2, 5, 8, 9 (if present), 3, 6, 0. At each step the intervals restrict the two spectral vectors. For the real row, enumerate the two triples separately in fixed-point arithmetic. The first triple dictates a box of allowed values for the second. Restore the ordering of each pair of tails, then test the imaginary row. At the end directly check all 171 gap differences. Among the incorrect levels, 16 complete candidates for Solstice and 8 for Cranmer reached this final test. All failed. See [branch counts](alternate.json).

**Decoding an observation.** The first row used by [read.py](read.py) to estimate $y$ has rounding error bounded by its absolute row sum times 0.005 plus 54 times its certified inverse residual. As before allow for rounding the target estimate and two differences. Enumerate every remaining pair of byte levels. Use the observed signed integer hundredths scaled to $Lq^2$ as $C$, and $\tau=0.00501$ since only the candidate has numerical error. These rejection tests return a superset. The verified target and its three score-equivalent swaps exhaust that set on both actual tables.

## Replay

From the root with study dependencies and a C++17 compiler installed, run

~~~sh
python -m unittest collective.latent.calibration.test_levels collective.latent.precision.test_precision
python -m collective.latent.precision.certify
python -m collective.latent.calibration.levels
python -m collective.latent.calibration.alternate
python -m collective.latent.calibration.read
python -m collective.latent.calibration.limits
~~~

The bound concerns these two targets and this design. The [exact study](../inverse/BAR_SCALAR.md) allows arbitrary positive real brightnesses and one exact scalar gap, with an entirely different precision assumption. A small number of observations can still carry more bits than the original string.
