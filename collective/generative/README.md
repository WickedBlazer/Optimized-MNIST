# How much handwriting geometry does the key need?

Consider a partly specified explanation. Someone gives us each digit's average features and the covariance *inside each frequency*. We know nothing yet about how one frequency varies with another. Can a few written examples of each digit, with slant, width, rotation and thickness edits, supply that missing relationship?

This is a test of a particular source of covariance. **The method already gets extensive information from real data.** It cannot learn a key from only a handful of pictures. All results here use the first 40,000 training images. See the [research plan](PLAN.md) for the pilot, predictions and follow-up.

**Three written examples per digit plus a model of how nearby pixels move together** supplied useful information. Smooth displacements of the right digit worked much better than smooth changes to pixel intensities, or displacements of the wrong digit. Choosing four readable edits such as slant and width helped, but smooth random displacements worked about as well for predicting hidden letters.

## Results

We masked 1,191 letters, one at a time. Each number averages over the eight confirmation seeds, except the two reference rows which are fixed. The last column measures how well the estimated correlations account for the cross-frequency contribution to class-gap variance. It gives the fractional reduction in squared error relative to guessing zero, averaged over keys. Negative numbers mean a worse estimate. These are development checks. The analytic controls were added **after** the finite-edit pilot.

| Source of cross-frequency information | Mean letter hits | Error reduction |
|---|---:|---:|
| No cross-frequency terms | 685 | 0% |
| Actual covariance, 20,000 examples | 1,088 | 98.1% |
| Three unmodified examples per digit | 747.5 | −24.2% |
| Four named changes per example | 810.3 | 46.2% |
| Four smooth random changes per example | 806.9 | 30.8% |
| Four spatially uncorrelated random changes per example | 727.1 | −30.5% |
| 24 real examples per digit | 977.3 | 78.3% |
| Analytic independent ink noise | 741.4 | 1.1% |
| Analytic independent displacement | 759.9 | 6.9% |
| Analytic smooth ink noise | 700.9 | −43.3% |
| Analytic smooth displacement of the wrong digit | 751.3 | 6.3% |
| **Analytic smooth displacement of the right digit** | **924.6** | **70.1%** |

For changes and analytic models the input is three real examples per digit. The finite comparisons use only the four symmetric changes around each prototype. The named changes beat the original three images and lost to 24 real images on both measures in all eight seeds. They recovered more letters than smooth random changes on four seeds and reduced gap variance error more on seven. The pilot's large advantage in letter recovery over smooth changes did not hold up. The published keys alone gave 74.0 versus 75.4 hits out of 111 on the eight new draws.

One image per digit was insufficient for the four named changes. They averaged 675.9 hits, below the 685 from ignoring cross-frequency terms. With ten images they reached 890.8, behind smooth random changes at 925.8. Including between-prototype variation as well raised these to 947.8 and 967.3. The analytic smooth displacement model achieved 839.6, 924.6 and 945.0 for one, three and ten images respectively.

### Why motion carries information

A tiny shift across a stroke adds ink on one side and removes it on the other. This signed relationship disappears if nearby pixels move independently. Let $G$ have the two components of the image gradient as columns, $J$ be the derivative of the unit feature vector with respect to the pixels and $K$ the spatial covariance of each of two independent displacement components. The induced covariance before matching the real blocks is

$$
J\left[K\odot (G G^T)\right]J^T .
$$

Here $\odot$ multiplies corresponding entries. At two sites the weight is their displacement covariance times the dot product of their gradients. The dot product is often negative on opposite sides of a stroke. A smooth change in ink intensity has the same $K$ without that dot product. Setting $K=I$ retains gradient energy at each site but loses all pairs of distinct sites. Both controls performed poorly. This test supports local spatial coherence in the motion of a digit. It does not establish the true probability distribution of handwriting.

**Hold every site's gradient energy fixed.** In a [final diagnostic](alignment.py), keep $J$ and $K$ unchanged, replace only the vectors in $G$, then apply the same block matching as before. For a gradient with length $r$ and angle $\theta$, compare the following representations.

| Representation | Mean letter hits | Error reduction |
|---|---:|---:|
| Magnitude $r$ | 722.5 | −19.7% |
| Absolute values of both gradient components | 737.6 | 2.9% |
| Unoriented normal $r(\cos 2\theta,\sin 2\theta)$ | 763.6 | 13.0% |
| Signed gradient $r(\cos\theta,\sin\theta)$ | 924.6 | 70.1% |

Every control lost at least 132 hits in each of the [eight draws](alignment.json). The doubled angle identifies a line but cannot distinguish a dark-to-light transition from a light-to-dark one. It worked well for the [quarter-turn energy calculation](../strokes/README.md), which squares the gradient **at one site**. Motion couples **two different sites**, where reversing just one gradient flips the sign of their dot product. This is a concrete limit on transferring a useful explanation from one intervention to another. The controls also change relationships between oblique gradients, so they do not isolate the contribution of perfectly opposite pairs alone.

**Change only the signs.** A [stricter follow-up](polarity.py) flips whole gradient vectors to place them all in the same half-plane. Choose a fixed vertical, horizontal or diagonal axis, align every gradient with its positive side, and break perpendicular ties consistently. Each gradient keeps its unoriented line and magnitude. Each pair's dot product is multiplied by $s_i s_j$ for signs $s_i,s_j\in\{-1,1\}$. This preserves the absolute value of **every entry** of the induced pixel covariance before projecting through $J$. A global flip leaves the whole calculation unchanged.

| Axis | Mean letter hits | Error reduction |
|---|---:|---:|
| Vertical | 764.0 | 5.4% |
| Horizontal | 722.8 | −9.6% |
| Down and right | 764.1 | 13.2% |
| Up and right | 755.3 | 3.1% |

Compared with the original signed model at 924.6 hits and 70.1% error reduction, **all 32 paired comparisons** lost at least 103 hits and at least 33 percentage points of error reduction. These [sign controls](polarity.json) act inside the proposed covariance model while all images stay fixed. They show why relative signs deserve attention even when every pairwise magnitude is available.

**How much does the shared denominator matter?** [Two normalization controls](TANGENT.md) restricted variation to the plane tangent to the unit feature sphere. The best of these versions recovered 694 letters. Keeping signed motion and freezing only the denominator during differentiation recovered 908.25, compared with 924.625 for the usual derivative. The advantage of retaining gradient signs persisted even with the denominator frozen. All comparisons still supply measured means and within-frequency covariances.

## Method

1. Compute the original features and divide every row by its norm. Use rows 0–19,999 to set the per-class means and the covariance of every six-feature block. Cranmer also has one three-feature block. Use rows 20,000–39,999 as a second estimate of the cross-frequency covariance, for checking predictions only. The keys themselves may have been fitted to those rows.
2. Sample 1, 3 or 10 originals per digit from the first 20,000 rows. Each set is nested in the next. At each image evaluate the [signed endpoints](../deform.py) of four changes. Slant uses ±0.23 horizontal shear, rotation ±0.17 radians, width inverse factors exp(±0.16). Thickness blends the input with 43% of a 3 × 3 maximum or minimum filter.
3. For each endpoint pair take the difference between normalized feature vectors and divide by two. Estimate covariance by averaging the outer products of these half-differences within each class. Equivalently, take the covariance of each vector and its negative with equal weight. This discards between-prototype variation. An additional model pools all eight endpoint activations, preserving between-prototype variation too.
4. Use [symmetric whitening and recoloring](../strokes/NORMALIZATION.md) on each block. This transfers the generated correlations into the real within-frequency scales and enforces the correct linear identities. If a covariance has deficient rank, restore any leftover variance independently in each block. The unmodified one-image estimate is the zero cross-frequency model. The four changes of one image have at most four independent directions.
5. Apply the same calculation to unmodified sets of k and 8k real examples. Compare to randomly assigned displacements and to giving each digit the previous digit's estimated correlations, while always preserving the correct means and within-frequency covariance. An additional comparator uses the full empirical covariance from the first 20,000 images.

For each image and type of edit, draw a random two-component displacement field with independent Gaussian values at each site. Smooth each component with a Gaussian of standard deviation four pixels, subtract its spatial mean and normalize its RMS. Both signs use the same field. Scale each endpoint separately by bisection to approximately match the L2 pixel distance of the corresponding named change. The follow-up omits the blur. This matches a scalar distance only. The unblurred fields need not preserve stroke continuity.

## How we scored the predictions

Let C be the cross-frequency part of the covariance in a class, obtained by zeroing the diagonal blocks. For class-gap weights d, the part it contributes to the variance of that gap is dᵀCd. This quantity can be negative. We concatenate all 90 ordered true-vs-rival contributions to make a target vector t for each key. Compare a prediction p using

$$
1-\frac{\lVert p-t\rVert^2}{\lVert t\rVert^2}.
$$

A value of zero matches the error of setting all these contributions to zero. Negative values are worse. The same score using the entire cross-frequency matrix checks the part that may be invisible in those particular directions. Both are comparisons against the second development slice. Separately, [the conditional decoder](../margins.py) guesses each omitted letter from a field of 95 printable candidates. The two published programs and the [20 development refits](../refit/README.md) give 1,191 omissions altogether. The decoder sees the other letters in each key.

The pilot used seed 3877 on only the two published programs. With three prototypes, the four named changes recovered 84 of 111 omissions versus 71 for smooth fields. The confirmation changes to eight independent sampling seeds (3881–3888) and also evaluates the 20 refits. The keys and the train split stay fixed. These are repeated observations of the same benchmark, with no independence assumed across keys or slots.

## An analytic comparison

The [exploratory follow-up](white.py) evaluates local sensitivity without selecting perturbation axes. For a normalized feature vector with Jacobian J with respect to the 784 pixels, independent small changes in ink intensity give covariance JJᵀ per unit noise variance. A displacement linearized by the centered gradients gives

$$
J\,\mathrm{diag}(g_x^2+g_y^2)\,J^T .
$$

For smooth displacements, multiply each row of J by each image-gradient component, remove the spatial mean, then Gaussian-blur that field and add its Gram matrix for both components. This is the covariance for a white field passed through the corresponding blur and mean removal. The analytic models integrate over infinitely many small changes and use neither the random-field RMS normalization nor the finite pixel-distance matching. The linearized displacement is an idealized tangent model. Piecewise bilinear interpolation of finite edits can have different one-sided derivatives. These are additional mechanism comparisons, outside the equal-count tests.

### Control details

The smooth tangent model uses a Gaussian standard deviation of four pixels. Halving the scale gave 882.9 letter hits and doubling it gave 881.3. Keeping an overall translation in the smooth field gave 927.4. The primary scale stays at four. These exploratory checks examine sensitivity to the smoothing choice.

Finite displacement matching is approximate. The worst relative L2 difference across all seeds, images, fields and endpoints was 4.29% for smoothed fields and 1.00% for unblurred fields. Interpolation uses zero exterior values, so the achievable distance need not vary continuously near the border. The smooth and white comparisons change both field direction and spatial spectrum. Their downstream score alone cannot identify a unique cause.

## Can these estimates predict which swaps will hurt?

This [development follow-up](bridge.py) uses the same 20,000 estimation rows, three images per digit and eight seeds. Keep all six letters of a spatial frequency together, including the smaller final group for Cranmer. Split the frequencies into two nonempty sets. Draw two images independently from the same class in rows 20,000–39,999. Use only the first image's features in the first set and the second image's features everywhere else. Each source is unit-normalized **before** the swap. These are synthetic activations. They need not describe a realizable drawing.

Forecast the expected number of rivals ahead of the true digit using the [Gaussian model](../cuts.py). Set just the cross-covariances across the chosen partition to zero. Compare to the **exact empirical average** over all ordered donor pairs. For each digit and rival, the post-swap gap is the sum of contributions $a_i+b_j$ from the two donors. Sort all $a_i$ and for each $b_j$ count how many precede $-b_j$, excluding ties. Divide by the number of ordered pairs in that class and average equally over ten classes. This [calculation](donors.py) includes both directions and self-pairs. It removes random permutations as a source of noise in the mean rank. The unit test also evaluates every pair explicitly on small examples.

The table gives Spearman correlation across the 255 Solstice and 511 Cranmer cuts, followed by mean absolute error in expected rival count. Results with random seeds average the eight separate comparisons. All models besides size and energy include the same real means and within-frequency covariance blocks.

| Source | Solstice correlation | Cranmer correlation | Solstice error | Cranmer error |
|---|---:|---:|---:|---:|
| Smaller side's size | .381 | .280 | — | — |
| Variance within individual blocks | .463 | .369 | — | — |
| Three originals per digit | .707 | .757 | .0424 | .0465 |
| Four named changes | .874 | .887 | .0194 | .0203 |
| Smooth random changes | .845 | .881 | .0222 | .0216 |
| Analytic independent displacement | .652 | .785 | .0830 | .0701 |
| Analytic smooth ink noise | .374 | .434 | .1116 | .0935 |
| Analytic smooth motion, wrong digit | .841 | .855 | .0456 | .0464 |
| **Analytic smooth motion** | **.934** | **.944** | **.0190** | **.0164** |
| 24 originals per digit | .968 | .975 | .0110 | .0110 |
| 12 random projections | .978 | .981 | .0076 | .0080 |
| Six principal components per digit | .987 | .990 | .0087 | .0077 |
| Full covariance | .989 | .991 | .0107 | .0118 |

The two projection controls use the full measured cross-covariance. Twelve random linear measurements match the maximum rank of the four named changes on three prototypes. For each control we regress the features onto those coordinates and restore the full block residuals. These controls show that measured correlations work very well, even with low rank. A Gaussian approximation with the full covariance had the highest ordering agreement here, but several lower-rank estimates had smaller absolute error.

At fixed smaller-side size, averaging the correlations over sizes gave .905 and .904 for analytic smooth motion. Still, that method found the single worst partition on just two of eight Solstice seeds and seven of eight Cranmer seeds. Wrong-digit motion achieved fairly high correlation while making much larger numerical errors. The strong ranking result alone would overstate what is known about the mechanism. [All cut results](bridge.json) include each seed and each target value. The cuts overlap, so treat the correlations as descriptive.

## Data and reproduction

The full results include the [pilot](pilot.json), [eight-seed confirmation](confirmation.json), [white and analytic comparisons](white.json) and [additional smooth controls](stress.json). The [stable callable](motion.py) returns two covariance models, one from the correct digit and one cyclically misassigned before matching the diagonal blocks. It samples from the supplied rows. The reproduction commands below use the first 20,000 rows for estimation and the next 20,000 for comparison. A separate fit using all 40,000 development images will draw different prototypes.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest collective.generative.test_generative collective.generative.test_donors collective.generative.test_tangent
python -m collective.generative.study
python -m collective.generative.confirm
python -m collective.generative.white
python -m collective.generative.stress
python -m collective.generative.alignment
python -m collective.generative.polarity
python -m collective.generative.report
python -m collective.generative.bridge
python -m collective.generative.tangent
~~~

The original runs through the bridge study took about 11 CPU minutes altogether here, using one BLAS thread. The confirmation and white-control runs took about three CPU minutes each. These are separate timings from the locked stroke audit and model fitting.
