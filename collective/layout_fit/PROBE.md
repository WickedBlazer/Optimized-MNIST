# Which digit scores reveal the whole classifier?

Pick 46 particular MNIST training digits. On each, ask for **just one number**, Cranmer’s digit-1 score minus its digit-0 score. With exact responses and the known feature layout, those 46 numbers determine **all ten raw scores on every image**. For Solstice’s shorter model 43 such probes suffice.

Every pair involving 0 works. Even digit 0’s raw score alone works. In contrast, seeing every raw score from 1 through 9 on *every possible image* can leave the winning label ambiguous.

The assumptions matter. We know the layout, dictionary and score units. Scores are ideal real linear combinations of the FFT features after signed integer wraparound. A model that only returns winning labels supplies different information. The finite precision experiment below measures the gap between exact identifiability and practical reconstruction.

## The space and the backtick

Cranmer’s character at position 42 is a space, ASCII 32. Replace it with a backtick, ASCII 96. The two characters have identical signed powers for exponents 12 through 20. At power 12 this follows from $3^{12}=1\pmod{16}$ after removing $2^{60}$. At powers 13 and above, $2^{65}$ divides both results. Exponent 11 distinguishes them. This changes only **digit 0**.

On training image **3814** (zero-based), the winner changes from **0 to 6**. The smaller-is-better winning margins exceed 0.211 and 1.149 respectively, in literal FFT units with raw pixels and scores divided by $2^{63}$. [probe.py](probe.py) certifies this with integer stencils and [cosine enclosures](../../pairs/exact.py). At scale $4\cdot9072\cdot10^{30}$, the four kernel error bounds are 4, 2, 4 and 2 including endpoint multiplicities. Each fourfold difference operator has row $\ell_1$ norm at most 16. Thus the error in a normalized score difference in these scaled units is at most $2\cdot57\cdot192\cdot784\cdot255^2$.

The [earlier reversal at 40–42](../../redundancy/README.md) moved the space contribution from the third axis to the second, changing scores 0 and 1. Both edits flip image 3814. Their aggregate effects differ. Replaying on training rows 0 through 49,999 gives the following counts.

| Intervention | Winners changed | Errors fixed | New errors |
|---|---:|---:|---:|
| Replace space with backtick at 42 | 3 | 1 | 2 |
| Keep space, use feature 41 in place of 42 | 18 | 8 | 6 |

## The alphabet explains why 0 suffices

Let $w_j(a)$ be the signed 64-bit value of $a^{11+j}$. Choose $g(a)=w_0(a)$ or any $g(a)=w_j(a)-w_0(a)$ with $j>0$. Subtraction uses unbounded integers. For any of these ten choices, [alphabet.py](alphabet.py) checks each entry of this table by exact enumeration. The 93-letter alphabet excludes double quote and backslash from the full 95 printable ASCII characters.

| Distinct values | Formula | 93 | 95 |
|---|---:|---:|---:|
| $g(a)$ | $n$ | 93 | 95 |
| Nonzero ordered differences $g(a)-g(b)$ | $n(n-1)$ | 8,556 | 8,930 |
| Sums $g(a)+g(b)$ | $P=n(n+1)/2$ | 4,371 | 4,560 |
| $2g(a)-g(b)-g(c)$ | $T=nP-n+1$ | 406,411 | 433,106 |

These counts reach their upper bounds. Each sum identifies its unordered pair. Each nonzero value in the final row identifies the first letter and unordered remaining pair. All $n$ constant triples give zero.

* **Ordinary independent slots** reveal a letter apiece.
* **Zero frequency** has an even triple with two identical features, giving $nP$ possible coefficients. Its odd triple is proportional to $(2,-1,-1)$ and gives $T$ values.
* **Each of eight nonzero odd triples** sums to zero. With three phases the two coefficients are $g(a)-g(c)$ and $g(b)-g(c)$. Any nonzero difference recovers the ordered pair, including the reference letter $c$. Both vanish precisely on constant triples. This gives $E=n^3-n+1$ maps. With one axis repeated, we have a sum on that axis and a single letter on another, giving $R=nP$ maps.

Every unresolved choice preserves every raw digit score. Swapping letters on equal inputs or changing an all-equal triple on a zero-sum input leaves its contribution unchanged. For each published key exactly four strings produce the same scores, from independent swaps at positions 2–3 and 5–6. Equal letters at 23–24 still allow recovery because the first letter of that triple differs.

### Why multiply these counts?

For $d=54$ or $57$ the identities above give rank at most $d-11$ on images with arbitrary borders. We select $d-11$ rows by pivoted QR on a reduced feature matrix from the first 4,096 training images, using no scores or labels. Their [indices](probe.json) and [exact rank check](alphabet.py) show the bound is attained even on actual unsigned-byte inputs. Thus all blocks are linearly independent apart from the stated identities. Rotating a phase plane or retaining any two of its three axes leaves its rank unchanged.

For the rank certificate we apply NumPy's one-sided endpoint stencils with all factors of two cleared. Cosines have period 756 in integer phase units. As in [the translation proof](../latent/ranks.py), replace the primitive complex root by 155565 modulo the prime 999433. A nonzero minor in this reduction certifies a nonzero minor over the reals. The unreduced modular products fit signed 64-bit arithmetic.

For a fixed layout with $k$ repeated triples, the exact number of distinct score maps is

$$
n^{d-30}(nP)T E^{8-k}R^k.
$$

At 57 slots and 93 letters this gives **370.761 bits** of log-count with three phases and **362.886 bits** with all eight repeated. The 7.875-bit difference measures distinct score functions. Many can agree on winners. Rotation angles tie under this count, so the count alone cannot order them by accuracy.

The 43 and 46 probes give a direct linear system on actual digits. With arbitrary real images and unlimited precision even a single generic image suffices in principle. Two inequivalent keys give distinct quadratic polynomials for the observed gap, so their tie set has measure zero. There are finitely many pairs. This argument supplies neither a practical decoder nor a minimum probe count on the finite MNIST dataset.

## How much precision is needed?

[probe.py](probe.py) estimates the coefficients of the 1-minus-0 gap by least squares, then rounds each block to the closest valid combination in its reduced coordinates. It tries all possible reference letters on each odd plane. Ground truth enters only when generating observations and scoring the recovered map. This experiment uses the 93-letter alphabet. It counts exact reconstruction up to the equivalent swaps above.

The three rounding columns count wrong character positions after rounding **the observed gap only**, in the units used for image 3814. The final two columns count exact recoveries from 64 independent Gaussian draws per noise level. Noise standard deviation is a fraction of the RMS of the original gap.

| Key and probe set | Condition number | Float64 | Float32 | Float16 | $10^{-8}$ | $10^{-6}$ |
|---|---:|---:|---:|---:|---:|---:|
| Cranmer, 46 selected | 17,256 | 0 | 0 | 33 | 37/64 | 0/64 |
| Cranmer, first 4,096 | 16,157 | 0 | 0 | 13 | 64/64 | 8/64 |
| Solstice, 43 selected | 4,199 | 0 | 2 | 34 | 36/64 | 2/64 |
| Solstice, first 4,096 | 1,976 | 0 | 0 | 12 | 64/64 | 18/64 |

The design is poorly conditioned and some scalar combinations lie close together. More observations help average out independent noise. These are results for this simple decoder and two keys. Other estimators could improve them. See [probe.json](probe.json) for raw digit-0 recovery, all noise levels and exact counts.

Run from the repository root with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m collective.layout_fit.probe`.

### Can we make recovery more stable?

We tried a second decoder after seeing the sensitivity above. Estimate all still-unknown blocks, round only the coarsest ones to letters, subtract their predicted contribution, then solve for the rest. We fix ordinary slots first, followed by nonzero odd triples, the zero-frequency even pair, and finally the zero-frequency odd triple. Their approximate numbers of choices per axis rise from 93 to 897, 4,371 and 406,411. This ordering is a heuristic. Rounding a coarse estimate incorrectly can spoil later estimates.

We kept the two keys and probe sets and drew **128 fresh noise samples** at each level. Both methods saw the same perturbations. Each cell gives exact recoveries for **one solve → four stages**, again observing just digit 1 minus digit 0.

| Probe set | $10^{-6}$ | $10^{-5}$ | $10^{-4}$ |
|---|---:|---:|---:|
| Cranmer, 46 | 0 → 124 | 0 → 28 | 0 → 0 |
| Cranmer, 4,096 | 10 → 128 | 1 → 126 | 0 → 32 |
| Solstice, 43 | 0 → 58 | 0 → 5 | 0 → 0 |
| Solstice, 4,096 | 31 → 127 | 3 → 50 | 0 → 2 |

The staged decoder recovers both maps from Float32 gaps on the small selected sets. Float16 still loses both. Part of the apparent fragility of a single score gap comes from how we invert the measurements.
