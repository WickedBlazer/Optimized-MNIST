# Why a 9 can turn into a 7

Solstice gives each digit a score. The smallest wins. In this example **two changes let 7 win**. Remove one part of the ink, or switch off the contrast carried by the last two letters `v~`. But the cut actually makes that contrast argue *more strongly for 9*. Other parts of the key overturn it.

![A selected 9, the ink and difference maps, the edited image and a comparison of the predicted and measured gap](nine.png)

[PDF figure](nine.pdf) · [Source](figure.py) · [Locked predictions and evaluation plan](LOCK.md)

The purple square was chosen once, at zero-based row 14 and column 9, from the average 9-over-7 map of 743 correct 9s among the first 8,000 training images. Row 3770 was deliberately selected to illustrate disagreement. The model calls the two images 9 and 7. The drawing itself is ambiguous. No human validation of the edited digit is implied.

## What was predicted

For the [displayed example](nines.py), define the advantage of 9 as $s_7-s_9$. Erase rows 12–16 and columns 7–11 inclusive. The directional calculation below predicts a drop from +7.824 to **−3.749**. The complete classifier gives **−3.933**. Dropping the directional terms from the calculation gives +0.352 and misses the switch.

The last contrast is $T=(f_{54}-f_{53})/2$, using one-based indices. Its ten score contributions are $b(T)=(w_{54}-w_{53})T$. Removing $b(T)$ from the clean score is an intervention on the computation. Erasing ink changes many measurements together. To distinguish the two we can transplant just the change in $b(T)$ into the original scores or subtract it from the new scores. On this image the transplant adds +0.452 to the advantage of 9 while everything else adds −12.209.

This sign reversal is rare. On **development** training rows 20,000–29,999 the cut took 422 of 923 correct 9s to 7. Among these 422 switches, just 8 had a change in T favoring 9. In 309 cases 7 would still win with T frozen. Transplanting the T change alone produced 7 in 8 cases. These two counts of 8 concern different images. Training, development choices and example searches used this prefix. Keep these figures separate from the external check.

## From letters to maps

Write the exact quadratic score for class $k$ as

$$
s_k(X)=\sum_p V_k(p)X_p^2+\sum_{p<q}B_k(p,q)(X_p-X_q)^2 .
$$

Each cross product $a X_pX_q$ adds $a/2$ to both site coefficients and $-a/2$ to the bond coefficient. Only six undirected displacement families occur. These are one and two pixels along each axis, and the two diagonals of a unit square. [fields.py](fields.py) compiles the actual one-sided boundary rows. The plot places half of each bond's signed contribution at each endpoint. This allocation sums to the exact gap. A cut also changes bonds crossing the square, so summing map pixels inside it is insufficient. The square holds +20.66 in the combined map but removing its ink costs 11.76.

All comparisons use float64 pixels in [0,1]. Scores use the FFT features multiplied by $9072/\sqrt3$ and signed wrapped weights divided by $2^{63}$, a positive common scale. We verify **all ten uncentered scores** on clean and quarter-turned images against a batched inverse FFT. A separate check compares the batched and [literal FFT](../../seed.py) on all 108 boundary impulses, two flat fields and 24 images with arbitrary nonzero borders. The largest absolute discrepancy on those checks was below $3\times10^{-12}$ in development.

### What six neighboring letters write

For one digit and one spatial frequency, each letter supplies the digit's wrapped power of its byte. Split a group of six weights into two triples indexed by 0 and 1. For either triple $(u,v,w)$, set

$$
R=u+v+w,\quad P=u-(v+w)/2,\quad D=\sqrt3(v-w)/2 .
$$

At row $y$, column $x$, frequency $(a,b)$, use $\phi=2\pi(ax/54+by/28)$ and $c=\cos\phi,\ s=\sin\phi$. Expanding the three phases of the [existing FFT basis](../../golf/features.py) gives this exact contribution, multiplied by $2/\sqrt3$, halved at the first and last columns, then summed over sites.

$$
X\big[2R_0 c (D_x-D_y)+P_0 c(D_y+D_x)^2
      -D_1 s (D_y-D_x)^2+(P_1c-D_0s)(D_y^2-D_x^2)\big]X .
$$

Here $D_y,D_x$ are the discrete derivative operators. An absent trailing triple has zero weights. **$R_1$ drops out.** That is the triplet redundancy. Another cancellation is more specific. Equal final letters in the second triple give $D_1=0$, as for `ff`. The other coordinates can still matter.

For `v~`, $D_1$ multiplies a phase-weighted diagonal second derivative. Its effect varies in sign over the image. No class or single patch can fully name this term. Summing all groups gives coefficient maps $K_{yy},K_{yx},K_{xx}$ multiplying $X D_y^2 X,X D_yD_x X,X D_x^2 X$, along with the first derivative term.

### The directional approximation

For a constant coefficient on an interior patch, summation by parts changes a second derivative into a product of first derivatives with a minus sign. Spatially varying coefficients and boundaries produce corrections. Keep the exact site term $V$, including coefficient variation, and approximate only the bonds with the following local expression.

$$
\widehat Q(A)=\sum_p\left(V A^2+H E+N C+S F\right),
\quad (H,N,S)=\tfrac12(-K_{yy}-K_{xx}, K_{xx}-K_{yy},-K_{yx}).
$$

Each summand uses quantities at the same site. For local derivatives $g_y,g_x$, let

$$
E=g_y^2+g_x^2,\quad C=g_y^2-g_x^2,\quad F=2g_yg_x.
$$

The last two quantities retain orientation. They distinguish vertical from horizontal variation and the two diagonal directions. For every gradient, $(C,F)=E(\cos2\theta,\sin2\theta)$ when the gradient angle is measured from the positive row axis toward the positive column axis. A quarter-turn reverses both signs. A half-turn preserves both. Gradient directions are normal to strokes.

Write the image as exterior $Y$ and patch $A$, each extended by zero. Under any quarter-turn permutation $R$, the change in each quadratic score satisfies

$$
\Delta Q=\nabla Q(Y)\cdot(RA-A)+Q(RA)-Q(A).
$$

The first term, called the seam below, uses only original pixels immediately outside the square and their cross-bond coefficients. [predict.py](predict.py) evaluates it exactly. In the remaining terms, compute $A^2,E,C,F$ on the **original patch**, including the one-pixel derivative halo. Move the coefficient maps back through the known rotation, reversing the signs on $C,F$ for odd quarter-turns. An erasure simply removes the entire self contribution. No altered image is scored during prediction.

- **Edge** uses the transported $H E$ term alone.
- **Scalar** includes the site term and exact seam too.
- **Two** replaces the varying $N,S$ with their values at the center. On quarter-turns the resulting directional correction is just $-2[N(p)\sum C+S(p)\sum F]$. This uses two measurements of the isolated patch once its center is known. The full scalar and seam terms require additional data.
- **Transport** varies all four fields over the patch and halo. This is a spatial approximation, with considerably more input than the two numbers.
- **Linear** is the derivative at the full original image applied to the pixel change.

Every comparison uses the original ten scores to determine the new winner. Centered changes subtract the per-image mean across classes. This leaves every class gap intact.

## What the development experiments showed

A strong gradient does not specify its direction. To change the direction without changing the histogram of ink intensities, select a 5 × 5 square by gradient energy, then turn the square 90° counterclockwise. The cut at the edge of the square introduces new connections. Keeping the same seam term in the scalar and directional methods isolates what the interior contributes.

On training rows 20,000–29,999, Solstice changed its prediction 1,809 times. The table counts the **correct new digit**, including the case where several rivals crossed. The last column is mean absolute error in the change in the old leader's gap over the old runner-up. [Full development data](development.json) include the change in margin after re-sorting, comparisons by digit, near ties, and examples of false calls.

| Predictor | All winners / 10,000 | Winners on switches / 1,809 | False switches | Gap error |
|---|---:|---:|---:|---:|
| No change | 8,191 | 0 | 0 | 12.45 |
| Edge | 8,176 | 33 | 48 | 12.53 |
| Linear | 7,041 | 608 | 1,758 | 14.70 |
| Scalar with seam | 8,383 | 292 | 100 | 9.16 |
| Two directional moments alone | 8,880 | 839 | 150 | 5.85 |
| Scalar with seam and two moments | 9,521 | 1,544 | 214 | 2.22 |
| Transport | 9,774 | 1,686 | 103 | 0.92 |

Training row 20036, originally called 1, is a failure. Transport predicted a drop of 16.76 in the original gap. The drop measured 15.92. The model chose 8 while the forecast chose 3. Tracking one gap alone misses the competition among other digits.

For a fixed erasure across **all** ten true labels, transport identified 1,271 of the 1,303 switched winners. A fixed cut tests a different claim because it often removes no ink. Randomly placed turns generated 832 switches and 1,932 empty squares. The [evaluation plan](LOCK.md) specifies these controls in advance of the final checks.

### Why clockwise and counterclockwise look alike

Form the four centered score vectors for a square at 0°, 90°, 180° and 270°. The alternating component is $(s_0-s_1+s_2-s_3)/4$. Its squared length divided by the mean squared distance of the four scores from their mean, pooling numerators and denominators over images, gives the fraction of variation explained by an alternating sign. Solstice reaches 90.1%. The same calculation directly on the pixels gives 58.4%. Restricting to the 344 cases where half and quarter turns move the pixels by the same squared distance to within 5%, the half turn produces only 33.7% as much squared score change. The two global moments stay fixed on a half turn. The full orientation map still matters because it moves relative to the coefficients.

**The alternating response is already present in random keys.** On training rows 20,000–21,999, twelve random 54-character strings reached just 9.55% mean digit accuracy while scoring 90.96% on this measure. Scrambling the nine frequency groups of Solstice gave 90.56%. The Fourier features and local derivative products supply this sensitivity. Its strength alone is poor evidence of what a key learned about handwriting.

### Stronger alternatives and shortcuts

A full spatial map of scalar energy reveals orientation through its shape. I fit extra predictors of the directional residual after the same scalar and seam terms using 20,000 **scored edits** in training rows 0–19,999. Multiply candidate inputs by 17 position features (nine cosines and eight nonconstant sines at the classifier frequencies) and fit 10 ridge regressions. Scale columns by their RMS and use a penalty of 0.001 in mean squared loss. On the same subsequent 10,000 development examples, two fitted totals of ink squared and edge energy predicted 422 switched winners. Two fitted directional totals recovered 1,577. A fitted full 7 × 7 energy map recovered **1,478**, and an ink map recovered 1,284. A rich scalar explanation does work. The directional pair gets similar or better results with far fewer input measurements. See [challenge.py](challenge.py) and [results](challenge.json).

The entire classifier is quadratic. Anyone with its local Hessian can compute **any** patch response exactly. For a pure deletion, half the sum of the linear and seam estimates is exact, since the gradient changes linearly from input to exterior. For a rotation, one can add the exact quadratic energy of the pixel change to the first derivative. Transport uses substantial knowledge of the weights and the full seam. The informative result concerns the predictive value of a small orientation summary, the failures of that summary and the limits of transfer. There is no claim of faster inference or discovery of an explicitly computed orientation neuron.

### Can we tell when transport is safe?

[The certificate](bounds.py) checks the predicted digit without scoring the edited image. Turn the gradient-energy approximation itself into a bond graph. Its site term is the exact site term by construction. Denote the remaining bond coefficient error for class $k$ and edge $e$ by $r_{ke}$. The seam is exact. The score error of a turn is therefore

$$
\sum_{e=(i,j)} (r_{k,Re}-r_{k,e})(A_i-A_j)^2 .
$$

Within each of the six bond directions, fit a constant, linear or quadratic polynomial in the local bond midpoint to the coefficient difference. For each ordered pair of classes, subtract the fitted polynomials and take the **minimum residual over every active edge**. Multiplication by the nonnegative squared differences preserves this lower bound. Evaluate the polynomial using the patch's six directional energy sums, or their first and second position moments (6, 18 or 36 numbers altogether). Add this lower bound on the rival-minus-winner error to the predicted gap. Require strict positivity against every rival. The implementation uses a numerical buffer of $10^{-8}$ and keeps any successful lower-degree certificate. The inequality holds in real arithmetic. This code uses ordinary floating point, without outward interval rounding.

The three cumulative checks certified 6,750, 8,436 and 9,445 of 10,000 development predictions, including 422, 967 and 1,477 actual switches respectively. Every certified call agreed with a full rescore. These are additional measurements on top of transport. They do not certify the two-number approximation.

## How much transfers?

For each new model keep its original digit scores and add the frozen Solstice forecast after one scale conversion fixed by unedited images. No edit data are used to set this scale. Comparing all centered score changes as a single vector gives cosines of 0.880 on Cranmer, 0.736 and 0.753 on the two independent fits, 0.704 on the Gaussian-pooled model and 0.230 on the pixel network. A cosine alone is a weak test. On the pooled model this forecast got 8,471 winners right, below the 8,559 from always keeping the original digit. On the pixel model it got 9,066, below the 9,860 from staying put.

The [two non-Fourier classifiers](transfer.py) use rows 0–39,999 only. One fits logistic regression to 36 Gaussian cells containing squared ink and three local gradient measurements. Its own spatial predictor is an algebraic identity. Its frozen transfer result and its own two-moment approximation are more informative. The second model is a 96-hidden-unit ReLU classifier trained directly on pixels with Adam. Its own gradient is a good predictor on these small edits. The alternating fraction fell to 50.4% there. The fixed tensors transfer much less well to an independently learned nonlinear representation.

These are **development** diagnostics. The fitted classifiers have already seen these unedited images. The cut and rotation can produce implausible handwriting. The forecasts concern the classifier under an imposed transformation. No labels for edited digits enter the measurements.

## Reproduction

From the repository root with the canonical data and project dependencies installed, use the following commands.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest collective.strokes.test_strokes
python -m collective.strokes.study
python -m collective.strokes.challenge
python -m collective.strokes.figure
~~~

The saved NumPy checkpoint [models.npz](models.npz) is used by default. Regenerate it with `python -m collective.strokes.transfer`. Exact gradient-descent trajectories may depend on BLAS and optimizer versions. Run `python -m collective.strokes.audit` for the separate, locked MNIST and QMNIST checks. It writes `mnist.json` and `qmnist.json`. The latter uses writer identifiers for uncertainty. In each file, `models.solstice.quarter` contains the primary comparison and `nines` the ablation and transplant experiment. [A separate normalization check](NORMALIZATION.md) examines whether the common feature norm could explain correlations used by the letter recovery experiment.

Digit source for the illustration is MNIST, Yann LeCun, Corinna Cortes and Christopher J. C. Burges, training row 3770. The figure includes a modified copy with a single square erased.
