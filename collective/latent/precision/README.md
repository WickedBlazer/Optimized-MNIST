# Two decimal places suffice for both published classifiers

Assume the [19 bar placements](../inverse/bar.py), known pixel levels
**[117, 213, 117]**, key length, 95 printable symbols and the published score
units. Observe the gaps between digits 0 through 8 and digit 9 at each placement.
Each of these 171 numbers may have an arbitrary error of up to **0.005**.

For either Solstice or Cranmer, every compatible string agrees with the target
except for the two independent swaps at positions 2 and 3, and 5 and 6.
All four spellings give identical scores on **every image** in ideal arithmetic
after signed integer wraparound. The [inverse study](../inverse) proves the
swap identities. Its result for unknown positive real brightnesses assumes
exact observations. See the [separate calibration study](../calibration)
for unknown integer brightnesses.

**Why use a radius of 0.01 in the proof?** If two strings can both explain
one set of noisy observations to within 0.005, their exact gap tables differ
by at most 0.01 entry by entry. The [certificate](certificate.json) excludes
every competing score function in that larger box. This also covers rounding
each gap to two decimal places. Rounding two scores separately before taking
their difference can produce a larger error. The units here are raw FFT score
differences multiplied by $9072/(255^2\sqrt{3}\,2^{63})$ for unscaled integer
power columns.

## Identify the easiest frequencies first

The [bar equations](../inverse) give $G=DZ$, with nine columns in $G$.
Each block $k$ contributes rows $x_k,y_k$ of $Z$ multiplying the design
columns $-\cos\phi_k/(2\sqrt3),-\sin\phi_k/2$. At zero frequency only
$x_0$ appears. Solstice has 17 design columns and Cranmer has 19.

Solving for all coefficients at once amplifies errors badly. For Cranmer,
the sum of absolute values in the inverse row for $x_0$ is about 557.
With the other frequencies resolved that sum falls to $2\sqrt3$.
We therefore test frequencies in order **7, 1, 4, 2, 5, 8, 9, 3, 6, 0**,
skipping 9 for Solstice. Whenever several choices survive we try them all.
For each choice we subtract its contribution to $G$ and recompute the
inverse on the remaining columns.

The interesting branch is in Cranmer's worst-case proof. Block 3 admits
both `&UyWxx` and `&yUWxx`. Subtracting the second leaves **zero possible
pairs of triples** at block 6. Subtracting the first leaves three pairs
before the imaginary constraint, then one ordered block. The 0.01 box
around Solstice needs no such branch. The broad error box and the rounded
observations give the following counts after checking all nine coordinates.

| Gap table supplied | Target | Block 3 choices | Block 6 real pairs on the surviving branch | Final strings |
|---|---|---:|---:|---:|
| Ideal with radius 0.01 | Solstice | 1 | 1 | 4 |
| Ideal with radius 0.01 | Cranmer | 2 | 3 | 4 |
| Rounded with radius 0.005 | Solstice | 1 | 1 | 4 |
| Rounded with radius 0.005 | Cranmer | 1 | 2 | 4 |

The rounded-table decoder uses just the length, fixed experimental design
and a 19 by 9 table of integer hundredths from the certificate. A check
against each rounding boundary establishes these integers directly from the
ideal model. The previous [numerical decoder](../inverse/decode.py) also had
to estimate real brightnesses and chose locally closest solutions. Its
failure at two decimals left the information content of the observations open.

## How each rejection is certified

For the currently active design $D$, choose an approximate left inverse $P$.
Let $p_i$ be its row $i$, $l_i=\|p_i\|_1$ and let $e_i$ bound the absolute
row sum of $(PD-I)_i$. For a residual observation column $g$ within $r$ of
$Dz$ in maximum norm, every possible coefficient must satisfy

$$
|z_i-p_i g|\le l_i r+32 e_i.
$$

This follows by adding and subtracting $p_iDz$. The bound $|z_j|\le32$
comes from the equations below. Floating point proposes $P$, then the code
rounds it to multiples of $10^{-12}$ and checks the actual row sums in
integer arithmetic. An inaccurate proposal can widen a search box.

The [calibration study](../calibration) uses a related bound that is independent
of brightness. For any coefficient difference $z$ we have
$\|z\|_\infty\le L\|Dz\|_\infty$ with
$L=\max_i l_i/(1-\max_i e_i)$ when $\max_i e_i<1$.
Substitution gives the row bound $l_i+e_iL$. For $y_2$ this is below 5.39
on both designs.

For six letters with weight vectors $a,b,c,d,e,f$ the equations are

$$
x_k=R(2a-b-c)+S(2d-e-f),\qquad
y_k=R(f-e)+S(c-b)-T(a+b+c).
$$

An absent last triple is zero. Each weight component has absolute value
at most 2. For this bar $0<R<3$, $0<S<1$ and $0\le T<2$.
Thus $|x_k|\le32$ and $|y_k|\le28$ componentwise. We list all 433,200
triples with ordered head and unordered tails. For each first triple we
use the sorted first coordinate of the second table to retain a closed
interval, then check its other eight coordinates. Restoring both possible
orders of each tail lets us test the imaginary equation. The search keeps
every feasible string, and the four remaining strings are known symmetries.

### Arithmetic details

* The [cosine enclosure](../../../pairs/exact.py) gives values within
  $1/C$ for $C=10^{30}$. Express $1/(2\sqrt3)$ as $\cos(\pi/6)/3$.
  Each entry of the resulting rational design is within $1/C$.
  For $m$ active columns we add $m l_i/C$ to its computed row residual.
* Round the weights and multipliers at scale $q=10^8$ for exhaustive search
  and $q=10^{20}$ for generating and subtracting observations. Each error
  is at most $1/q$, including the cosine error. The $x_k$ error is at most
  $(3\cdot4+8+4+8)/q$. The $y_k$ error is at most
  $(3\cdot2+4+2+4+2\cdot3+6)/q$. Both are below $40/q$.
* For high-precision observations allow $41/q$ per design column, covering
  both errors in a product. Reserve this allowance twice for the complete
  design to cover the initial table and all later subtractions. For the
  search allow $40/q$ and one additional unit of $1/q^2$ for flooring the
  center. All search products and differences are below $128(10^8)^2<2^{63}$.
  The rest of the certificate uses Python integers and fractions.

## Reproduce

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m collective.latent.precision.certify
python -m unittest -v collective.latent.precision.test_precision
~~~

[The tests](test_precision.py) replay both certificates, compare against the
literal FFT on both published strings and two random strings, and check
closed-interval searches against exhaustive enumeration on small tables.
No handwriting, labels or trained examples enter these calculations.
