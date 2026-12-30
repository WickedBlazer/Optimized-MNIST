# Does a shared denominator create the dependencies?

The printable classifiers rank digits in exactly the same order if all features of an image are divided by any positive scalar. The Gaussian approximation used for [letter recovery](../margins.py) changes with the scale. Also, normalizing a vector of independent blocks can make its blocks dependent. In a frequency swap, dividing each source by a separate norm *before* mixing changes the relative influence of the two donors.

I checked this on the 40,000 development images, using all 95 candidates and every position, including Cranmer's last three. Each cell reports full covariance hits / hits with only the within-frequency covariance blocks retained. The refits use each key's own dictionary. Every one of the 22 keys had a positive difference under all six scalings.

| Divide each row by | Cranmer (57) | Solstice (54) | Power refits (540) | Digit-permuted refits (540) |
|---|---:|---:|---:|---:|
| 1 | 49 / 26 | 42 / 22 | 511 / 294 | 513 / 314 |
| Feature norm | 50 / 29 | 44 / 25 | 497 / 305 | 501 / 329 |
| Total ink | 53 / 28 | 45 / 23 | 497 / 288 | 512 / 315 |
| Sum of squared ink | 52 / 27 | 45 / 23 | 495 / 287 | 512 / 313 |
| Total squared gradient | 52 / 29 | 48 / 23 | 500 / 302 | 512 / 332 |
| Absolute first feature | 47 / 28 | 43 / 26 | 478 / 294 | 485 / 320 |

Recombining different examples of the same true digit at each frequency hurts prediction even with **raw** features. With the first set of permutations Cranmer goes from 94.58% to 78.64%, Solstice from 94.45% to 78.35%. Normalizing before the swap gives 81.55% and 80.40% respectively. The drop is robust, its magnitude changes.

## Isolating the denominator

Start with raw features. Independently permute each frequency block within each label, **then** normalize each resulting row. Cross-frequency covariance now reflects the shared denominator and finite permutation noise. This procedure also changes the means and within-block covariance compared with the real normalized sample. A stricter moment control addresses both differences.

Let $A_g$ and $B_g$ be the real and shuffled normalized covariances for block $g$ in a given class. Map the shuffled block using $L_g=A_g^{1/2}B_g^{+1/2}$, with the second factor the symmetric inverse square root on the support. The exact triplet identities make these covariances singular. We discard eigenvalues below $10^{-10}$ times the largest. Replace cross-block covariance $C_{gh}$ by $L_g C_{gh} L_h^T$. Restore any missing within-block variance independently. This correction is positive semidefinite because the whitened within-block covariance is an orthogonal projector. Use the original means and the original diagonal blocks exactly. The code checks positive semidefiniteness numerically.

| Cohort | Actual full minus block | Matched shuffled mean difference | Range over eight draws |
|---|---:|---:|---:|
| Cranmer | +21 | −0.375 | −1 to +1 |
| Solstice | +19 | 0 | −1 to +1 |
| Power refits | +192 | −1.875 | −6 to +1 |
| Digit-permuted refits | +172 | +7.25 | +5 to +10 |

The denominator can buy a few guesses. In this experiment its induced correlations fall far short of the effect on real examples. These are descriptive development controls. Recoloring keeps second moments inside each frequency but need not correspond to actual images or preserve the unit-row constraint. There are many possible transports between two covariance matrices. The one above keeps the symmetric whitening convention fixed. No causal statement about particular handwriting factors follows from this test.

Reproduce with `python -m collective.strokes.normalization` from the repository root. [Full results](normalization.json) contain all strings, raw and normalized shuffles, and seeds 1258–1265.
