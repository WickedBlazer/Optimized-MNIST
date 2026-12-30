# Before opening the evaluation rows

All choices here use MNIST training examples 0–39,999 and the pre-existing strings. The published strings could have seen later MNIST rows. The issue also discussed ablations on rows 40,000–59,999. The final MNIST slice checks reproducibility of the new predictions, and the extended QMNIST sample checks transfer. Do not use the standard test split.

## Primary intervention

Take the 5 × 5 square with greatest sum of squared centered pixel gradients within rows and columns 3–24 inclusive. Break ties in row-major order. Rotate it 90° counterclockwise. Compute all forecasts from the unedited image, the known transformation and the classifier's fixed weights, with no edited scores. Compare with all ten scores evaluated on the edited image. Use the same images and cuts in each model. Keep all images including mistakes. Digit labels are for stratification.

Our primary readouts for Solstice are the fraction of all images with the correct post-edit winner, the fraction of true winner switches assigned the correct new digit, and absolute error in the change in the original leader's gap over its original runner-up. A second gap measures the change in margin between the best two after re-sorting. Also measure centered score-change cosine and relative RMS error, false switches, and accuracy for small original gaps (at most one tenth of the within-image standard deviation of the ten scores).

We predict that two directional moments evaluated at the center, added to the scalar and seam terms, will beat the scalar and seam terms alone. Moving the complete orientation fields should improve this further. Expect lower error in the gap change and a higher fraction of exact switched winners than the following controls.

- Edge energy alone. Also report edge energy together with site weights and the full correction for interactions across the cut.
- A first-order score approximation using the original image gradient, and a prediction of no score change.
- A same-size square drawn uniformly at random for each absolute row index (NumPy default generator, seed 3768, two draws per row from integers 5 through 22). Report empties, invariant patches and moved patches separately. This control changes the intervention. It should reduce the number of switches and make overall agreement easier.

Check the two-moment mechanism with 180° turns, when the two global moments must stay fixed. The clockwise and counterclockwise shifts in centered scores should be much more alike than either is to a half-turn shift. Measure the fraction of variation over four rotations in the alternating mode. Compare to that of the pixels, including cases with squared half-turn pixel displacement within 5% of that of a nonzero quarter-turn. On primary turns, report the cumulative fraction of winners certified by degree 0, 1 and 2 local bounds using 6, 18 and 36 additional numbers. Any certified error is a failed check.

## Spatial milestone and ablation

In the first 8,000 development rows the largest mean support for 9 against 7 in a 5 × 5 square, among 743 correct 9s, is centered at row 14, column 9. Erase this square on every digit. Use the same comparisons and gaps. Among correct 9s also compare the 9 vs 7 gap and actual calls of 7. Test whether the edit-induced change in the last contrast T alone reproduces the switch and whether the switch survives if we keep T fixed. We predict many more switches survive freezing T than can be reproduced by transplanting its change alone. Report where the sign of the effect goes against the change of winner. Training row 3770 is a selected example chosen to illustrate this possibility. It is not a blind prediction.

## Transfer and uncertainty

Use Cranmer's key and the first powers and shuffled fits in the sibling refit folder. Also use a separate Gaussian-pooled model and a pixel ReLU network trained on rows 0–39,999 only. Predict their score changes with the frozen Solstice templates, multiplying by the ratio of unedited centered-score RMS from the first 4,000 development rows. No digit labels or edited responses are used in this conversion. Include the target's actual clean scores. Compare with a cyclic relabeling of the frozen response, target-specific gradients and target-specific fields where applicable. The full moved-field predictor is exact by construction for the pooled model, so the approximate two moments and frozen templates are the meaningful comparisons there. Expect transfer to the other Fourier models, some directional agreement on the pooled model despite poor winner prediction, and failure on the pixel model relative to its gradient.

Run the unchanged `study.run` on MNIST training rows 50,000–59,999, then QMNIST extended rows 10,000–59,999. Use row-weighted point estimates and normal 95% intervals from cluster sums of centered observations with the finite-cluster factor G/(G−1). Use independent rows for the MNIST check and writer clusters on QMNIST. For an energy ratio, linearize using the numerator minus the ratio times the denominator. For method comparisons use paired differences. These are descriptive intervals and are not adjusted for multiple comparisons. A switch means the classifier changes its winning digit. We make no ground-truth claims about the edited image.
