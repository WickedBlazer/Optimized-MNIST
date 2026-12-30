# Forecast versus outcome at 276 bytes

Every cell in the last two columns averages **ten complete 57-letter refits**. All 19 layouts admit the same unrestricted readout. Only the orientation or repetition of three measurement axes changes, at the same eight frequencies. The [forecasts](predictions.json) were [frozen before fitting](https://github.com/WickedBlazer/Optimized-MNIST/commit/926504d7339e7511bab603d8df76fb17b6708e59). Validation uses the same 10,000 labels available to the margin forecast. Additional QMNIST is the separate comparison.

![Forecast error and program costs](cost.png)

The suffix lists the chosen directions after the indicated rotation. For instance, 010 reads axis 0 twice. D is expected squared centered logit error. Smaller D and larger width predict lower error. The error columns are percentages with paired resampling ranges on observed results. Bytes show **direct / compact** alternatives to the uniform 276-byte implementation. Every key itself costs 57 bytes. [Executable strings](programs.json) include the imports and feature extractor.

| Angle · axes | Bytes | Width | D | Scalar % | Joint % | Validation % | Extra % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0° · `012` | 154 / 154 | 1.732 | 100.28 | 16.045 | 6.893 | 6.433 [6.033, 6.819] | 7.152 [6.641, 7.688] |
| 20° · `012` | 255 / 244 | 1.732 | 107.12 | 16.949 | 7.181 | 6.344 [5.961, 6.706] | 7.236 [6.700, 7.780] |
| 30° · `012` | 255 / 214 | 1.732 | 107.88 | 17.048 | 7.181 | 6.444 [6.071, 6.837] | 7.261 [6.730, 7.799] |
| 40° · `012` | 255 / 246 | 1.732 | 107.25 | 16.964 | 7.164 | 6.265 [5.883, 6.653] | 7.138 [6.609, 7.685] |
| 60° · `012` | 255 / 187 | 1.732 | 105.16 | 16.692 | 7.084 | 6.191 [5.804, 6.584] | 7.093 [6.545, 7.671] |
| 80° · `012` | 255 / 246 | 1.732 | 103.38 | 16.457 | 6.916 | 6.381 [5.967, 6.804] | 7.114 [6.583, 7.664] |
| 100° · `012` | 256 / 246 | 1.732 | 103.80 | 16.513 | 6.905 | 6.146 [5.739, 6.540] | 7.066 [6.544, 7.603] |
| 0° · `010` | 205 / 175 | 0.866 | 108.06 | 17.070 | 7.360 | 6.501 [6.093, 6.898] | 7.332 [6.768, 7.901] |
| 0° · `020` | 205 / 175 | 0.866 | 103.47 | 16.468 | 7.292 | 6.334 [5.903, 6.753] | 7.259 [6.703, 7.824] |
| 0° · `101` | 205 / 176 | 0.866 | 116.50 | 18.154 | 7.606 | 6.665 [6.265, 7.064] | 7.677 [7.102, 8.260] |
| 0° · `121` | 205 / 175 | 0.866 | 114.12 | 17.852 | 7.497 | 7.014 [6.594, 7.434] | 7.756 [7.205, 8.313] |
| 0° · `202` | 205 / 176 | 0.866 | 103.50 | 16.473 | 7.150 | 6.547 [6.138, 6.948] | 7.512 [6.941, 8.103] |
| 0° · `212` | 205 / 175 | 0.866 | 106.26 | 16.836 | 7.252 | 6.594 [6.182, 7.025] | 7.482 [6.917, 8.086] |
| 30° · `010` | 268 / 227 | 0.866 | 107.76 | 17.031 | 7.329 | 6.400 [5.985, 6.812] | 7.283 [6.722, 7.872] |
| 30° · `020` | 268 / 227 | 0.866 | 109.12 | 17.208 | 7.489 | 6.559 [6.149, 6.967] | 7.557 [6.987, 8.141] |
| 30° · `101` | 268 / 227 | 0.866 | 112.12 | 17.596 | 7.422 | 6.323 [5.939, 6.737] | 7.251 [6.706, 7.820] |
| 30° · `121` | 268 / 227 | 0.866 | 117.47 | 18.277 | 7.645 | 6.690 [6.281, 7.115] | 7.599 [7.047, 8.140] |
| 30° · `202` | 268 / 227 | 0.866 | 110.32 | 17.363 | 7.480 | 6.721 [6.325, 7.113] | 7.713 [7.148, 8.287] |
| 30° · `212` | 268 / 227 | 0.866 | 112.91 | 17.697 | 7.513 | 6.951 [6.568, 7.347] | 7.747 [7.210, 8.307] |

The brackets use 3,000 crossed bootstrap draws of seeds and writers (rows on validation). These are descriptive 2.5–97.5 percentiles for paired resampling, conditional on fixed training data and forecasts. The single-source ranges below use t intervals. No adjustment for 171 correlated comparisons. Rank sensitivity under resampling can be large near ties. Three pairs in the [locked ranking](NOTES.md) change order across numerical scrambles. See [model](MODEL.md), [design review](REVIEW.md), [fit procedure](../layout_fit/README.md) and [overlap proof](OVERLAP.md).

## Additional QMNIST · 50,000 images, 488 writers

The common unrestricted teacher has 3.136% error. Below are Spearman correlations with the mean error of each layout. The last line subtracts correlations in each paired draw.

| Forecast | All 19 | 7 triangles | 12 repeats | Reversals |
|---|---:|---:|---:|---:|
| Minimum width | 0.797 [0.538, 0.837] | tied | tied | 2 |
| Distortion D | 0.723 [0.546, 0.777] | 0.464 [-0.179, 0.893] | 0.615 [0.308, 0.734] | 40 |
| Scalar noise | 0.723 [0.546, 0.777] | 0.464 [-0.179, 0.893] | 0.615 [0.308, 0.734] | 40 |
| Per-image noise | 0.661 [0.505, 0.749] | 0.536 [-0.071, 0.893] | 0.629 [0.335, 0.762] | 45 |
| Relative curvature loss | 0.828 [0.630, 0.875] | 0.536 [-0.071, 0.893] | 0.483 [0.147, 0.671] | 34 |
| Joint margins | 0.835 [0.630, 0.870] | 0.571 [-0.071, 0.929] | 0.643 [0.287, 0.741] | 32 |
| Joint minus D | 0.112 [-0.002, 0.191] | 0.107 [-0.214, 0.321] | 0.028 [-0.084, 0.133] | – |

Width orders 82/84 cross-family pairs correctly (½ credit for a tie). It ties the other 87, so even perfect separation with distinct observed errors gives ρ = 0.837. Of the 20 pairs where joint margins and D make opposite predictions, joint margins win 14, lose 6 and tie 0. The all-design rank advantage of joint margins ranges from +0.083 (omit `r030_101`) to +0.134 (omit `r000_121`) when dropping one design.

[All 171 comparisons](qmnist_pairs.csv) give signed error differences A minus B, paired intervals and each inversion. [Raw results](qmnist.json) include all seed counts, bootstrap first-place frequencies, teacher discrepancies and scale checks.

### Where did the two predictions disagree?

The following breakdown is a secondary diagnostic. It counts exact pairwise orderings. Spearman instead penalizes large differences in rank more heavily.

| Pairs | D correct | Margins correct | Disagreements | Margins win | D wins |
|---|---:|---:|---:|---:|---:|
| Across families | 70/84 | 79/84 | 11 | 10 | 1 |
| Inside a family | 61/87 | 60/87 | 9 | 4 | 5 |

### Did the predicted error rates match?

The observed error averaged 7.380%. The same set of forecasts is applied on both splits. The margin calculation uses the validation labels. The error rates on the two samples differ.

| Predictor | Mean forecast | Mean absolute error, points | Overestimates |
|---|---:|---:|---:|
| Scalar noise | 17.089% | 9.709 | 19/19 |
| Per-image noise | 14.181% | 6.800 | 19/19 |
| Joint margins | 7.282% | 0.135 | 6/19 |

### What did the third direction buy?

Mean **repeat minus triangle error**, in percentage points. Positive favors the triangle. Only the last two comparisons hold angle fixed.

| Designs | Difference | Crossed | Seeds only | Writers only |
|---|---:|---:|---:|---:|
| 12 vs 7 | +0.363 | [0.296, 0.431] | [0.307, 0.418] | [0.323, 0.403] |
| 6 vs 1 at 0° | +0.351 | [0.207, 0.485] | [0.239, 0.464] | [0.271, 0.432] |
| 6 vs 1 at 30° | +0.264 | [0.108, 0.431] | [0.109, 0.419] | [0.199, 0.329] |

### Where does the forecast depart from search?

Each row below ranks the 19 layouts by a quantity available **after** fitting. Columns give its rank correlations with three different orderings.

| Quantity | Forecast D | Joint forecast | Final error |
|---|---:|---:|---:|
| Initial error | 0.742 | 0.835 | 0.925 |
| After smooth refinement | 0.774 | 0.865 | 0.981 |
| Final training error | 0.661 | 0.798 | 0.930 |
| Realized D | 0.819 | 0.733 | 0.696 |

### Do errors land on the wrong rivals?

Take the ten fitted-minus-teacher residuals for each image and shuffle their digit assignments. The first reference moves all ten, the second fixes the residual on the true digit. Errors are percentages averaged over layouts, seeds and images. The last column counts layouts where actual error is below the rivals-only reference.

| Scaling | Actual | All shuffled | Rivals shuffled | Helped by rival assignment |
|---|---:|---:|---:|---:|
| Predicted gain | 7.380 | 15.898 | 24.080 | 19/19 |
| Least squares | 7.380 | 15.943 | 26.484 | 19/19 |
| Unit norm | 7.380 | 14.965 | 15.509 | 19/19 |

The [exact permutation count](ALIGNMENT.md) holds residual size fixed within a scaling choice. The resulting scores generally cannot come from a shared key. Changing the multiplier preserves every actual decision but changes this reference.

## Validation · 10,000 images, 10,000 rows

The common unrestricted teacher has 2.630% error. Below are Spearman correlations with the mean error of each layout. The last line subtracts correlations in each paired draw.

| Forecast | All 19 | 7 triangles | 12 repeats | Reversals |
|---|---:|---:|---:|---:|
| Minimum width | 0.637 [0.398, 0.777] | tied | tied | 10 |
| Distortion D | 0.614 [0.319, 0.774] | 0.071 [-0.536, 0.607] | 0.608 [0.189, 0.783] | 46 |
| Scalar noise | 0.614 [0.319, 0.774] | 0.071 [-0.536, 0.607] | 0.608 [0.189, 0.783] | 46 |
| Per-image noise | 0.588 [0.303, 0.749] | 0.107 [-0.464, 0.607] | 0.636 [0.217, 0.797] | 49 |
| Relative curvature loss | 0.654 [0.365, 0.800] | 0.107 [-0.464, 0.607] | 0.385 [-0.084, 0.601] | 48 |
| Joint margins | 0.704 [0.426, 0.835] | 0.143 [-0.393, 0.643] | 0.615 [0.189, 0.781] | 42 |
| Joint minus D | 0.089 [-0.018, 0.195] | 0.071 [-0.179, 0.357] | 0.007 [-0.098, 0.112] | – |

Width orders 74/84 cross-family pairs correctly (½ credit for a tie). It ties the other 87, so even perfect separation with distinct observed errors gives ρ = 0.837. Of the 20 pairs where joint margins and D make opposite predictions, joint margins win 12, lose 8 and tie 0. The all-design rank advantage of joint margins ranges from +0.043 (omit `r030_101`) to +0.118 (omit `r000_020`) when dropping one design.

[All 171 comparisons](validation_pairs.csv) give signed error differences A minus B, paired intervals and each inversion. [Raw results](validation.json) include all seed counts, bootstrap first-place frequencies, teacher discrepancies and scale checks.

### Where did the two predictions disagree?

The following breakdown is a secondary diagnostic. It counts exact pairwise orderings. Spearman instead penalizes large differences in rank more heavily.

| Pairs | D correct | Margins correct | Disagreements | Margins win | D wins |
|---|---:|---:|---:|---:|---:|
| Across families | 66/84 | 71/84 | 11 | 8 | 3 |
| Inside a family | 59/87 | 58/87 | 9 | 4 | 5 |

### Did the predicted error rates match?

The observed error averaged 6.500%. The same set of forecasts is applied on both splits. The margin calculation uses the validation labels. The error rates on the two samples differ.

| Predictor | Mean forecast | Mean absolute error, points | Overestimates |
|---|---:|---:|---:|
| Scalar noise | 17.089% | 10.589 | 19/19 |
| Per-image noise | 14.181% | 7.681 | 19/19 |
| Joint margins | 7.282% | 0.782 | 19/19 |

### What did the third direction buy?

Mean **repeat minus triangle error**, in percentage points. Positive favors the triangle. Only the last two comparisons hold angle fixed.

| Designs | Difference | Crossed | Seeds only | Rows only |
|---|---:|---:|---:|---:|
| 12 vs 7 | +0.293 | [0.203, 0.384] | [0.219, 0.368] | [0.241, 0.346] |
| 6 vs 1 at 0° | +0.176 | [-0.014, 0.369] | [0.042, 0.310] | [0.056, 0.297] |
| 6 vs 1 at 30° | +0.163 | [-0.048, 0.387] | [-0.017, 0.344] | [0.054, 0.272] |

### Where does the forecast depart from search?

Each row below ranks the 19 layouts by a quantity available **after** fitting. Columns give its rank correlations with three different orderings.

| Quantity | Forecast D | Joint forecast | Final error |
|---|---:|---:|---:|
| Initial error | 0.818 | 0.872 | 0.862 |
| After smooth refinement | 0.651 | 0.734 | 0.938 |
| Final training error | 0.661 | 0.798 | 0.889 |
| Realized D | 0.823 | 0.744 | 0.705 |

### Do errors land on the wrong rivals?

Take the ten fitted-minus-teacher residuals for each image and shuffle their digit assignments. The first reference moves all ten, the second fixes the residual on the true digit. Errors are percentages averaged over layouts, seeds and images. The last column counts layouts where actual error is below the rivals-only reference.

| Scaling | Actual | All shuffled | Rivals shuffled | Helped by rival assignment |
|---|---:|---:|---:|---:|
| Predicted gain | 6.500 | 14.872 | 22.628 | 19/19 |
| Least squares | 6.500 | 14.909 | 24.864 | 19/19 |
| Unit norm | 6.500 | 13.963 | 14.268 | 19/19 |

The [exact permutation count](ALIGNMENT.md) holds residual size fixed within a scaling choice. The resulting scores generally cannot come from a shared key. Changing the multiplier preserves every actual decision but changes this reference.
