# Predicting how a stroke edit changes a classifier’s decision

On the additional QMNIST images, Solstice switched digits on **9,042** quarter-turns. Using ink, edge energy and interactions across the patch boundary predicted **1,368** replacement digits correctly. Adding two orientation measurements raised this to **7,833**. Tracking the full spatial pattern of orientations gave **8,462**. The target is the classifier’s decision after the edit. We have no human labels for the altered drawings.

[Protocol](LOCK.md) · [Derivation and limits](README.md) · [MNIST data](mnist.json) · [QMNIST data](qmnist.json)

MNIST uses training rows 50,000–59,999, previously available to the published programs. QMNIST uses the additional rows 10,000–59,999. Brackets give descriptive 95% intervals, using independent MNIST rows and 488 QMNIST writer clusters. Each image has equal weight. Comparisons are paired, without adjustment for multiple testing.

## Turning a stroke

Rotate each image’s 5 × 5 pixel patch with highest summed gradient energy 90° counterclockwise. The original gap is the runner-up’s score minus the winner’s score. A switch counts as a hit only if the forecast identifies the new winner among all ten digits.

| Sample | Images | Switches | Transport hits, % | On switches, % |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 10,000 | 1,783 | 97.8 [97.5, 98.1] | 92.8 [91.6, 94.0] |
| QMNIST | 50,000 | 9,042 | 97.8 [97.7, 98.0] | 93.6 [93.0, 94.1] |

The **seam** accounts for bonds crossing the square. **Scalar** combines it with ink and edge energy. **Two** uses two sums describing patch orientation, weighted at the center or with spatially averaged coefficients. **Transport** moves the full orientation maps relative to the coefficients and includes the scalar terms. Each method starts from the same ten clean scores.

**QMNIST forecasts.** False alarms are predicted switches that never happened. Gap and margin errors are mean absolute errors in the change of the original gap and the best-two gap after re-sorting, respectively. Cosine and relative RMS error compare all ten centered score changes. A dash means undefined.

| Forecast | All hits | On switches | False alarms | Gap error | Margin error | Cosine | Rel. RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No change | 81.9% | 0.0% | 0 | 12.41 | 10.91 | — | 1.000 |
| Edge energy | 81.8% | 2.3% | 240 | 12.49 | 10.86 | 0.001 | 1.007 |
| Original gradient | 70.5% | 35.5% | 8,901 | 14.74 | 9.94 | 0.606 | 1.151 |
| Seam alone | 83.6% | 14.0% | 418 | 9.13 | 8.07 | 0.680 | 0.780 |
| Scalar | 83.7% | 15.1% | 491 | 9.15 | 8.07 | 0.669 | 0.782 |
| Two moments | 88.9% | 47.0% | 744 | 5.80 | 5.03 | 0.900 | 0.443 |
| Two + seam | 94.0% | 82.6% | 1,403 | 2.72 | 2.64 | 0.978 | 0.217 |
| Two + scalar | 95.3% | 86.6% | 1,134 | 2.23 | 2.18 | 0.985 | 0.177 |
| Two averaged + scalar | 95.7% | 80.4% | 397 | 2.12 | 2.07 | 0.986 | 0.170 |
| Transport | 97.8% | 93.6% | 496 | 0.94 | 0.88 | 0.997 | 0.080 |

<details><summary>MNIST forecasts and paired comparisons on both samples</summary>

| Forecast | All hits | On switches | False alarms | Gap error | Margin error | Cosine | Rel. RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No change | 82.2% | 0.0% | 0 | 12.43 | 11.12 | — | 1.000 |
| Edge energy | 82.1% | 1.3% | 32 | 12.51 | 11.06 | -0.009 | 1.008 |
| Original gradient | 70.3% | 34.7% | 1,806 | 15.06 | 10.03 | 0.603 | 1.153 |
| Seam alone | 83.7% | 12.3% | 72 | 9.18 | 8.20 | 0.677 | 0.783 |
| Scalar | 83.8% | 13.6% | 84 | 9.24 | 8.23 | 0.664 | 0.787 |
| Two moments | 88.8% | 45.9% | 150 | 5.82 | 5.09 | 0.902 | 0.438 |
| Two + seam | 94.4% | 83.7% | 268 | 2.73 | 2.65 | 0.979 | 0.215 |
| Two + scalar | 95.3% | 86.6% | 234 | 2.24 | 2.20 | 0.986 | 0.176 |
| Two averaged + scalar | 95.7% | 79.5% | 64 | 2.12 | 2.08 | 0.986 | 0.169 |
| Transport | 97.8% | 92.8% | 89 | 0.91 | 0.86 | 0.997 | 0.078 |

Positive paired differences favor transport. Hit rates use percentage points and gap error reductions use score units.

| Sample | Control | All hits | On switches | Gap error reduction |
| --- | ---: | ---: | ---: | ---: |
| MNIST | Edge | 15.7 [15.0, 16.5] | 91.4 [90.1, 92.7] | 11.60 [11.37, 11.82] |
| MNIST | Scalar | 14.1 [13.3, 14.8] | 79.2 [77.2, 81.1] | 8.33 [8.16, 8.49] |
| MNIST | Gradient | 27.5 [26.6, 28.4] | 58.1 [55.7, 60.5] | 14.16 [13.92, 14.40] |
| QMNIST | Edge | 16.0 [15.4, 16.6] | 91.3 [90.7, 91.9] | 11.56 [11.41, 11.71] |
| QMNIST | Scalar | 14.2 [13.7, 14.7] | 78.5 [77.5, 79.4] | 8.21 [8.10, 8.33] |
| QMNIST | Gradient | 27.3 [26.6, 28.0] | 58.1 [56.7, 59.4] | 13.81 [13.63, 13.98] |

</details>

## Erasing the left side of a 9

Erase the same square on every digit, centered at row 14, column 9. Its location came from 743 correctly classified development 9s. For the correctly classified 9s below, the last contrast T is half the difference of features 54 and 53. [The illustration](nine.png) was selected to show a switch to 7 even as the change in T supported 9.

Each count from “T favors 9” through “T alone” conditions on the actual 9 → 7 switches. Remove T sets it to zero on the unedited image. T fixed applies every cut-induced change except T. T alone applies only the cut-induced change in T. The last column counts correct calls of 7 over all transport calls of 7 among the initial correct 9s.

| Sample | Correct 9s | Cut to 7 | T favors 9 | Remove T gives 7 | T fixed gives 7 | T alone gives 7 | 7 calls hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 891 | 428 | 8 | 88 | 310 | 20 | 425 / 449 |
| QMNIST | 4,504 | 2,233 | 98 | 385 | 1,633 | 49 | 2209 / 2408 |

<details><summary>Conditional percentages, 9-over-7 gaps and all-digit forecasts</summary>

Cut to 7 uses all initially correct 9s. Other rates use only the resulting switches to 7.

| Sample | Condition | Rate, % |
| --- | ---: | ---: |
| MNIST | Cut to 7 | 48.0 [44.8, 51.3] |
| MNIST | T favors 9 | 1.9 [0.6, 3.2] |
| MNIST | T fixed | 72.4 [68.2, 76.7] |
| MNIST | T alone | 4.7 [2.7, 6.7] |
| QMNIST | Cut to 7 | 49.6 [47.0, 52.1] |
| QMNIST | T favors 9 | 4.4 [3.3, 5.4] |
| QMNIST | T fixed | 73.1 [71.1, 75.2] |
| QMNIST | T alone | 2.2 [1.6, 2.8] |

The signed gap is score 7 minus score 9. These means and errors use all initially correct 9s.

| Sample | Operation | Mean gap change | Mean absolute error vs cut |
| --- | ---: | ---: | ---: |
| MNIST | Measure cut | -24.54 | 0.00 |
| MNIST | Remove T | -11.96 | 14.22 |
| MNIST | T fixed | -21.34 | 3.38 |
| MNIST | T alone | -3.20 | 21.35 |
| MNIST | Edge | -13.03 | 12.58 |
| MNIST | Scalar | -20.19 | 5.38 |
| MNIST | Two + scalar | -24.79 | 1.58 |
| MNIST | Transport | -25.81 | 1.49 |
| QMNIST | Measure cut | -25.53 | 0.00 |
| QMNIST | Remove T | -11.94 | 15.11 |
| QMNIST | T fixed | -22.34 | 3.46 |
| QMNIST | T alone | -3.19 | 22.37 |
| QMNIST | Edge | -13.73 | 13.11 |
| QMNIST | Scalar | -21.16 | 5.63 |
| QMNIST | Two + scalar | -25.84 | 1.63 |
| QMNIST | Transport | -26.82 | 1.51 |

All ten classes contribute to the following fixed-cut comparison.

| Method | All hits | On switches | False alarms | Gap error | Margin error | Cosine | Rel. RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST · No change | 87.9% | 0.0% | 0 | 8.04 | 8.85 | — | 1.000 |
| MNIST · Original gradient | 75.9% | 80.6% | 2,178 | 6.96 | 7.18 | 0.955 | 0.929 |
| MNIST · Edge energy | 88.9% | 18.6% | 125 | 7.32 | 7.36 | 0.577 | 0.817 |
| MNIST · Scalar | 93.5% | 58.5% | 154 | 3.12 | 2.89 | 0.928 | 0.374 |
| MNIST · Two + scalar | 97.2% | 93.0% | 198 | 1.36 | 1.45 | 0.982 | 0.200 |
| MNIST · Transport | 98.1% | 97.3% | 153 | 0.85 | 0.99 | 0.996 | 0.104 |
| QMNIST · No change | 86.6% | 0.0% | 0 | 8.08 | 8.81 | — | 1.000 |
| QMNIST · Original gradient | 74.8% | 78.1% | 11,138 | 7.01 | 6.99 | 0.955 | 0.926 |
| QMNIST · Edge energy | 87.7% | 17.4% | 627 | 7.35 | 7.32 | 0.577 | 0.817 |
| QMNIST · Scalar | 93.3% | 61.8% | 788 | 3.15 | 2.85 | 0.932 | 0.363 |
| QMNIST · Two + scalar | 96.7% | 92.7% | 1,146 | 1.42 | 1.46 | 0.983 | 0.198 |
| QMNIST · Transport | 97.8% | 97.0% | 876 | 0.86 | 0.99 | 0.996 | 0.101 |

</details>

## Where the forecast fails

Transport can miss a switch, predict a switch to the wrong digit, or call a switch on a stable image.

| Sample | Missed switch | Wrong replacement | False alarm | Total |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 68 | 61 | 89 | 218 |
| QMNIST | 239 | 341 | 496 | 1,076 |

<details><summary>All saved failure examples and results by digit</summary>

Each record shows up to three rows per error type. The three digits give the clean, predicted and observed winners. The last two columns show changes in the original gap. Row and center indices start at zero.

| Sample | Error | Row | Label | Center | Winners | Forecast | Observed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | Missed switch | 50,090 | 4 | 14, 10 | 4 → 4 → 1 | -3.30 | -3.53 |
| MNIST | Missed switch | 50,204 | 9 | 7, 16 | 9 → 9 → 8 | -12.59 | -16.92 |
| MNIST | Missed switch | 50,288 | 3 | 17, 21 | 3 → 3 → 2 | -18.28 | -21.21 |
| MNIST | Wrong replacement | 50,023 | 1 | 21, 15 | 1 → 0 → 8 | -43.72 | -43.41 |
| MNIST | Wrong replacement | 50,051 | 1 | 21, 15 | 1 → 0 → 4 | -59.93 | -59.93 |
| MNIST | Wrong replacement | 50,135 | 6 | 5, 18 | 6 → 2 → 8 | -37.64 | -39.45 |
| MNIST | False alarm | 50,021 | 7 | 11, 10 | 7 → 9 → 7 | -9.60 | -6.70 |
| MNIST | False alarm | 50,025 | 3 | 6, 14 | 3 → 8 → 3 | -16.63 | -15.27 |
| MNIST | False alarm | 50,184 | 3 | 7, 14 | 3 → 8 → 3 | -2.84 | -0.07 |
| QMNIST | Missed switch | 10,008 | 5 | 15, 16 | 8 → 8 → 5 | +10.11 | +10.73 |
| QMNIST | Missed switch | 10,308 | 0 | 5, 19 | 9 → 9 → 8 | +0.23 | -1.67 |
| QMNIST | Missed switch | 10,512 | 7 | 13, 16 | 7 → 7 → 5 | -16.56 | -16.63 |
| QMNIST | Wrong replacement | 10,197 | 4 | 9, 11 | 4 → 7 → 9 | -21.99 | -22.12 |
| QMNIST | Wrong replacement | 10,218 | 1 | 21, 15 | 1 → 8 → 4 | -38.51 | -37.60 |
| QMNIST | Wrong replacement | 10,226 | 1 | 6, 18 | 1 → 2 → 7 | +11.56 | +9.89 |
| QMNIST | False alarm | 10,140 | 1 | 8, 14 | 1 → 8 → 1 | +24.05 | +21.57 |
| QMNIST | False alarm | 10,179 | 5 | 13, 15 | 5 → 3 → 5 | -25.12 | -24.83 |
| QMNIST | False alarm | 10,292 | 1 | 21, 12 | 1 → 0 → 1 | -28.38 | -29.10 |

Quarter-turn and fixed-cut transport results by original digit label.

| Sample | Digit | Rows | Turn switches | Turn hits | On switches | Cut switches | Cut hits | On switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 0 | 991 | 57 | 99.3% | 91.2% | 227 | 95.9% | 96.9% |
| MNIST | 1 | 1,064 | 553 | 93.7% | 91.9% | 11 | 100.0% | 100.0% |
| MNIST | 2 | 990 | 115 | 98.8% | 98.3% | 46 | 98.8% | 95.7% |
| MNIST | 3 | 1,030 | 123 | 97.7% | 89.4% | 33 | 100.0% | 100.0% |
| MNIST | 4 | 983 | 160 | 98.7% | 95.6% | 107 | 97.2% | 98.1% |
| MNIST | 5 | 915 | 115 | 98.3% | 89.6% | 46 | 99.1% | 97.8% |
| MNIST | 6 | 967 | 178 | 98.2% | 91.6% | 118 | 98.3% | 96.6% |
| MNIST | 7 | 1,090 | 196 | 98.5% | 98.0% | 25 | 99.5% | 88.0% |
| MNIST | 8 | 1,009 | 82 | 98.4% | 91.5% | 104 | 96.0% | 92.3% |
| MNIST | 9 | 961 | 204 | 96.9% | 90.7% | 490 | 96.3% | 98.8% |
| QMNIST | 0 | 4,972 | 321 | 99.2% | 93.5% | 1,287 | 95.7% | 96.2% |
| QMNIST | 1 | 5,656 | 2,821 | 93.0% | 90.9% | 39 | 99.9% | 92.3% |
| QMNIST | 2 | 4,994 | 671 | 99.0% | 96.9% | 258 | 98.5% | 92.6% |
| QMNIST | 3 | 5,074 | 636 | 97.8% | 94.0% | 144 | 99.6% | 97.2% |
| QMNIST | 4 | 4,798 | 848 | 98.0% | 93.0% | 589 | 96.6% | 95.8% |
| QMNIST | 5 | 4,562 | 506 | 98.8% | 94.5% | 245 | 99.4% | 96.7% |
| QMNIST | 6 | 4,999 | 904 | 99.0% | 96.3% | 856 | 97.5% | 97.3% |
| QMNIST | 7 | 5,203 | 908 | 97.7% | 96.0% | 204 | 99.6% | 96.6% |
| QMNIST | 8 | 4,916 | 470 | 98.8% | 94.7% | 559 | 96.7% | 96.4% |
| QMNIST | 9 | 4,826 | 957 | 97.8% | 93.5% | 2,515 | 94.7% | 98.3% |

</details>

A local bound on the remaining bond terms can certify the transported winner. Coverage is cumulative as the number of additional measurements increases. Near ties have an original gap no larger than one tenth of the standard deviation of the ten scores.

| Sample | Measurements | All certified | On switches | Near ties | Certified errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | 6 | 68.5% | 25.0% | 34.2% | 0 |
| MNIST | 18 | 85.2% | 56.7% | 65.2% | 0 |
| MNIST | 36 | 94.9% | 83.0% | 85.0% | 0 |
| QMNIST | 6 | 67.3% | 24.2% | 33.5% | 0 |
| QMNIST | 18 | 84.7% | 55.2% | 65.2% | 0 |
| QMNIST | 36 | 94.6% | 82.8% | 86.4% | 0 |

## Rotation and location controls

Alternation measures the fraction of variation over four turns explained by reversing sign at each quarter-turn. Cosine compares clockwise and counterclockwise score changes. The last two ratios divide total squared half-turn change by total squared quarter-turn change on rows where squared pixel displacements match to within 5%.

| Sample | Scores, % | Pixels, % | Cosine | Matched rows | Score ratio | Pixel ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | 90.7 [90.4, 90.9] | 58.3 [57.8, 58.9] | 0.959 | 324 | 0.331 | 1.002 |
| QMNIST | 90.2 [89.9, 90.4] | 57.8 [57.4, 58.2] | 0.957 | 1,777 | 0.325 | 0.999 |

<details><summary>Near ties, other turns, random locations and fixed cuts</summary>

For a half turn the two directional moments are unchanged. Random squares are the same size as chosen squares. Empty and nonempty partition those rows. Invariant and moved are a second partition. Gap sign measures how often transport predicts the direction of a nonzero gap change. The last three columns show exact new winners among actual switches.

| Sample | Condition | Images | Switches | Gap sign | All transport hits | Transport | Scalar | Two + scalar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST | Chosen | 10,000 | 1,783 | 97.1% | 97.8% | 92.8% | 13.6% | 86.6% |
| MNIST | Near tie | 333 | 174 | 94.6% | 94.9% | 93.7% | 48.3% | 82.8% |
| MNIST | Clockwise | 10,000 | 1,787 | 97.4% | 98.0% | 94.0% | 13.4% | 85.5% |
| MNIST | Half turn | 10,000 | 292 | 95.2% | 99.3% | 90.1% | 46.6% | 46.6% |
| MNIST | Fixed cut | 10,000 | 1,207 | 97.1% | 98.1% | 97.3% | 58.5% | 93.0% |
| MNIST | Cut, nonempty | 8,614 | 1,207 | 97.1% | 97.8% | 97.3% | 58.5% | 93.0% |
| MNIST | Random all | 10,000 | 788 | 95.8% | 98.5% | 91.6% | 27.9% | 87.4% |
| MNIST | Random empty | 2,027 | 0 | — | 100.0% | — | — | — |
| MNIST | Random nonempty | 7,973 | 788 | 95.8% | 98.1% | 91.6% | 27.9% | 87.4% |
| MNIST | Random invariant | 2,029 | 0 | — | 100.0% | — | — | — |
| MNIST | Random moved | 7,971 | 788 | 95.8% | 98.1% | 91.6% | 27.9% | 87.4% |
| QMNIST | Chosen | 50,000 | 9,042 | 97.3% | 97.8% | 93.6% | 15.1% | 86.6% |
| QMNIST | Near tie | 1,927 | 993 | 96.2% | 95.4% | 95.0% | 46.5% | 84.5% |
| QMNIST | Clockwise | 50,000 | 8,918 | 97.3% | 98.0% | 93.9% | 14.4% | 85.2% |
| QMNIST | Half turn | 50,000 | 1,617 | 95.0% | 99.3% | 93.1% | 52.9% | 52.9% |
| QMNIST | Fixed cut | 50,000 | 6,696 | 97.0% | 97.8% | 97.0% | 61.8% | 92.7% |
| QMNIST | Cut, nonempty | 42,853 | 6,696 | 97.0% | 97.5% | 97.0% | 61.8% | 92.7% |
| QMNIST | Random all | 50,000 | 4,126 | 95.4% | 98.4% | 91.3% | 28.9% | 86.6% |
| QMNIST | Random empty | 10,131 | 0 | — | 100.0% | — | — | — |
| QMNIST | Random nonempty | 39,869 | 4,126 | 95.4% | 97.9% | 91.3% | 28.9% | 86.6% |
| QMNIST | Random invariant | 10,133 | 0 | — | 100.0% | — | — | — |
| QMNIST | Random moved | 39,867 | 4,126 | 95.4% | 97.9% | 91.3% | 28.9% | 86.6% |

</details>

## Can the same explanation predict other classifiers?

Keep each target’s clean scores. Add the change predicted by Solstice, scaled by the ratio of centered score RMS on 4,000 unedited development images. Frozen hits and cosine use these forecasts. Stay, gradient and the target’s own two moments plus scalar report all-image agreement. Compare to staying put when switches are rare.

| Target | Switches | Frozen hits | On switches | Stay | Gradient | Own two + scalar | Cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST · Cranmer | 2,102 | 84.8% | 49.0% | 79.0% | 70.9% | 94.5% | 0.877 |
| MNIST · Power refit | 1,942 | 82.5% | 40.5% | 80.6% | 63.2% | 95.0% | 0.739 |
| MNIST · Shuffled refit | 1,759 | 83.2% | 36.3% | 82.4% | 71.8% | 95.5% | 0.751 |
| MNIST · Pooled | 1,508 | 84.4% | 29.6% | 84.9% | 75.0% | 96.2% | 0.700 |
| MNIST · Pixel ReLU | 197 | 90.1% | 35.5% | 98.0% | 99.6% | n/a | 0.229 |
| QMNIST · Cranmer | 10,148 | 85.6% | 51.0% | 79.7% | 72.4% | 94.4% | 0.878 |
| QMNIST · Power refit | 9,772 | 82.8% | 43.5% | 80.5% | 64.0% | 95.2% | 0.739 |
| QMNIST · Shuffled refit | 8,977 | 83.0% | 36.9% | 82.0% | 71.9% | 95.4% | 0.750 |
| QMNIST · Pooled | 7,516 | 84.6% | 30.6% | 85.0% | 75.1% | 96.1% | 0.698 |
| QMNIST · Pixel ReLU | 1,010 | 89.9% | 35.1% | 98.0% | 99.4% | n/a | 0.226 |

Pooled uses Gaussian cells of ink and gradient measurements. Its own full map is exact by construction. Pixel ReLU operates on raw pixels and has no map predictor of its own. The power and shuffled refits use independently optimized letter strings.

<details><summary>Transfer controls and paired intervals</summary>

Positive gains favor frozen transport. Relabeled cyclically permutes the predicted change across digit classes. Gap errors are in each target’s score units, which differ across models.

| Target | Control | All hits, pp | On switches, pp | Gap error reduction |
| --- | ---: | ---: | ---: | ---: |
| MNIST · Cranmer | Gradient | 14.0 [13.0, 14.9] | 11.9 [9.1, 14.8] | 7.28 [7.02, 7.53] |
| MNIST · Cranmer | Frozen scalar | 5.5 [4.8, 6.2] | 41.0 [38.8, 43.1] | 4.11 [3.93, 4.29] |
| MNIST · Cranmer | Relabeled | 11.6 [10.8, 12.4] | 38.4 [36.1, 40.7] | 12.27 [11.95, 12.59] |
| MNIST · Power refit | Gradient | 19.4 [18.3, 20.5] | 5.8 [2.8, 8.7] | 9.92 [9.62, 10.21] |
| MNIST · Power refit | Frozen scalar | 1.0 [0.3, 1.7] | 28.3 [26.1, 30.5] | 2.14 [1.98, 2.31] |
| MNIST · Power refit | Relabeled | 6.9 [6.1, 7.7] | 26.9 [24.5, 29.4] | 7.97 [7.70, 8.24] |
| MNIST · Shuffled refit | Gradient | 11.5 [10.5, 12.4] | 3.0 [0.2, 5.8] | 6.22 [5.93, 6.51] |
| MNIST · Shuffled refit | Frozen scalar | 0.7 [0.0, 1.3] | 26.4 [24.2, 28.6] | 2.29 [2.12, 2.46] |
| MNIST · Shuffled refit | Relabeled | 4.2 [3.4, 4.9] | 24.2 [21.8, 26.6] | 7.86 [7.59, 8.14] |
| MNIST · Pooled | Gradient | 9.4 [8.5, 10.3] | 1.0 [-1.9, 3.9] | 0.93 [0.85, 1.01] |
| MNIST · Pooled | Frozen scalar | -0.4 [-1.0, 0.1] | 25.0 [22.7, 27.3] | 0.46 [0.40, 0.51] |
| MNIST · Pooled | Relabeled | 2.8 [2.1, 3.5] | 22.9 [20.4, 25.4] | 2.23 [2.13, 2.32] |
| MNIST · Pixel ReLU | Gradient | -9.4 [-10.0, -8.9] | -51.8 [-60.0, -43.6] | -2.32 [-2.36, -2.27] |
| MNIST · Pixel ReLU | Frozen scalar | -7.3 [-7.8, -6.7] | 14.7 [7.9, 21.5] | -1.07 [-1.11, -1.03] |
| MNIST · Pixel ReLU | Relabeled | -4.1 [-4.7, -3.4] | 7.1 [-2.3, 16.5] | 0.42 [0.36, 0.48] |
| QMNIST · Cranmer | Gradient | 13.2 [12.7, 13.8] | 11.1 [9.6, 12.6] | 7.02 [6.86, 7.18] |
| QMNIST · Cranmer | Frozen scalar | 5.3 [4.9, 5.7] | 40.7 [39.7, 41.7] | 4.03 [3.93, 4.13] |
| QMNIST · Cranmer | Relabeled | 12.2 [11.7, 12.8] | 40.5 [39.4, 41.6] | 12.02 [11.82, 12.22] |
| QMNIST · Power refit | Gradient | 18.8 [18.2, 19.4] | 8.8 [7.3, 10.4] | 9.43 [9.24, 9.61] |
| QMNIST · Power refit | Frozen scalar | 1.4 [1.0, 1.7] | 30.8 [29.7, 31.8] | 2.30 [2.18, 2.42] |
| QMNIST · Power refit | Relabeled | 7.5 [6.9, 8.0] | 29.3 [28.1, 30.6] | 8.17 [7.97, 8.38] |
| QMNIST · Shuffled refit | Gradient | 11.1 [10.5, 11.6] | 2.3 [0.8, 3.8] | 6.41 [6.25, 6.57] |
| QMNIST · Shuffled refit | Frozen scalar | 1.0 [0.6, 1.3] | 26.8 [25.7, 27.9] | 2.31 [2.21, 2.41] |
| QMNIST · Shuffled refit | Relabeled | 4.8 [4.4, 5.3] | 26.2 [25.0, 27.4] | 7.80 [7.64, 7.95] |
| QMNIST · Pooled | Gradient | 9.5 [9.0, 10.0] | 2.9 [1.4, 4.3] | 0.92 [0.88, 0.96] |
| QMNIST · Pooled | Frozen scalar | -0.3 [-0.6, 0.0] | 25.6 [24.5, 26.8] | 0.43 [0.40, 0.46] |
| QMNIST · Pooled | Relabeled | 3.3 [2.9, 3.7] | 22.8 [21.6, 24.0] | 2.07 [2.02, 2.12] |
| QMNIST · Pixel ReLU | Gradient | -9.5 [-10.0, -8.9] | -49.6 [-53.2, -46.0] | -2.33 [-2.36, -2.31] |
| QMNIST · Pixel ReLU | Frozen scalar | -7.5 [-8.0, -7.1] | 12.1 [9.1, 15.1] | -1.09 [-1.11, -1.06] |
| QMNIST · Pixel ReLU | Relabeled | -3.8 [-4.2, -3.4] | 9.9 [5.9, 13.9] | 0.33 [0.29, 0.37] |

| Forecast | All hits | On switches | False alarms | Gap error | Margin error | Cosine | Rel. RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MNIST · Cranmer · Frozen edge | 78.9% | 1.5% | 39 | 13.53 | 12.06 | 0.023 | 1.003 |
| MNIST · Cranmer · Frozen scalar | 79.4% | 8.1% | 129 | 11.13 | 9.84 | 0.560 | 0.846 |
| MNIST · Cranmer · Frozen two + scalar | 84.4% | 50.3% | 515 | 7.47 | 5.75 | 0.869 | 0.503 |
| MNIST · Cranmer · Frozen maps | 84.8% | 49.0% | 444 | 7.02 | 5.41 | 0.877 | 0.484 |
| MNIST · Cranmer · Relabeled | 73.2% | 10.7% | 798 | 19.29 | 14.23 | -0.186 | 1.490 |
| MNIST · Cranmer · Gradient | 70.9% | 37.1% | 1,589 | 14.30 | 10.39 | 0.608 | 1.095 |
| MNIST · Cranmer · Own two + scalar | 94.5% | 87.9% | 297 | 2.46 | 2.47 | 0.986 | 0.174 |
| MNIST · Cranmer · Own maps | 98.2% | 96.2% | 106 | 0.84 | 0.83 | 0.998 | 0.063 |
| MNIST · Power refit · Frozen edge | 80.5% | 1.9% | 39 | 11.90 | 10.27 | -0.027 | 1.007 |
| MNIST · Power refit · Frozen scalar | 81.6% | 12.2% | 137 | 10.08 | 8.67 | 0.479 | 0.887 |
| MNIST · Power refit · Frozen two + scalar | 82.1% | 40.3% | 628 | 8.23 | 6.48 | 0.730 | 0.697 |
| MNIST · Power refit · Frozen maps | 82.5% | 40.5% | 589 | 7.94 | 6.25 | 0.739 | 0.682 |
| MNIST · Power refit · Relabeled | 75.7% | 13.5% | 756 | 15.91 | 12.04 | -0.054 | 1.344 |
| MNIST · Power refit · Gradient | 63.2% | 34.7% | 2,416 | 17.86 | 11.01 | 0.555 | 1.274 |
| MNIST · Power refit · Own two + scalar | 95.0% | 88.5% | 274 | 2.21 | 2.23 | 0.985 | 0.187 |
| MNIST · Power refit · Own maps | 98.7% | 96.1% | 58 | 0.64 | 0.65 | 0.998 | 0.061 |
| MNIST · Shuffled refit · Frozen edge | 82.4% | 1.9% | 35 | 12.61 | 11.84 | -0.006 | 1.004 |
| MNIST · Shuffled refit · Frozen scalar | 82.6% | 9.8% | 158 | 11.49 | 10.59 | 0.475 | 0.893 |
| MNIST · Shuffled refit · Frozen two + scalar | 83.1% | 37.1% | 581 | 9.40 | 8.07 | 0.746 | 0.667 |
| MNIST · Shuffled refit · Frozen maps | 83.2% | 36.3% | 557 | 9.20 | 7.91 | 0.751 | 0.660 |
| MNIST · Shuffled refit · Relabeled | 79.0% | 12.1% | 550 | 17.06 | 13.84 | -0.215 | 1.388 |
| MNIST · Shuffled refit · Gradient | 71.8% | 33.3% | 1,649 | 15.42 | 10.64 | 0.566 | 1.121 |
| MNIST · Shuffled refit · Own two + scalar | 95.5% | 87.6% | 232 | 2.65 | 2.62 | 0.985 | 0.182 |
| MNIST · Shuffled refit · Own maps | 98.4% | 94.7% | 65 | 0.93 | 0.87 | 0.998 | 0.071 |
| MNIST · Pooled · Frozen edge | 84.9% | 1.0% | 13 | 3.65 | 3.58 | 0.016 | 1.003 |
| MNIST · Pooled · Frozen scalar | 84.8% | 4.6% | 77 | 3.42 | 3.27 | 0.464 | 0.894 |
| MNIST · Pooled · Frozen two + scalar | 84.2% | 31.2% | 545 | 3.06 | 2.41 | 0.689 | 0.744 |
| MNIST · Pooled · Frozen maps | 84.4% | 29.6% | 498 | 2.96 | 2.33 | 0.700 | 0.727 |
| MNIST · Pooled · Relabeled | 81.6% | 6.6% | 430 | 5.19 | 4.11 | -0.130 | 1.382 |
| MNIST · Pooled · Gradient | 75.0% | 28.6% | 1,422 | 3.89 | 3.26 | 0.610 | 1.001 |
| MNIST · Pooled · Own two + scalar | 96.2% | 88.7% | 208 | 0.72 | 0.75 | 0.984 | 0.182 |
| MNIST · Pooled · Own maps | 100.0% | 100.0% | 0 | 0.00 | 0.00 | 1.000 | 0.000 |
| MNIST · Pixel ReLU · Frozen edge | 98.0% | 11.2% | 25 | 1.26 | 1.28 | 0.020 | 1.026 |
| MNIST · Pixel ReLU · Frozen scalar | 97.4% | 20.8% | 104 | 1.55 | 1.44 | 0.162 | 1.240 |
| MNIST · Pixel ReLU · Frozen two + scalar | 89.3% | 38.1% | 949 | 2.69 | 2.46 | 0.222 | 2.258 |
| MNIST · Pixel ReLU · Frozen maps | 90.1% | 35.5% | 862 | 2.62 | 2.42 | 0.229 | 2.198 |
| MNIST · Pixel ReLU · Relabeled | 94.2% | 28.4% | 441 | 3.05 | 2.61 | -0.046 | 2.458 |
| MNIST · Pixel ReLU · Gradient | 99.6% | 87.3% | 19 | 0.31 | 0.30 | 0.961 | 0.280 |
| QMNIST · Cranmer · Frozen edge | 79.7% | 2.0% | 218 | 13.23 | 11.68 | 0.030 | 1.003 |
| QMNIST · Cranmer · Frozen scalar | 80.3% | 10.3% | 729 | 10.91 | 9.58 | 0.565 | 0.843 |
| QMNIST · Cranmer · Frozen two + scalar | 85.4% | 51.5% | 2,373 | 7.33 | 5.71 | 0.870 | 0.501 |
| QMNIST · Cranmer · Frozen maps | 85.6% | 51.0% | 2,213 | 6.88 | 5.33 | 0.878 | 0.482 |
| QMNIST · Cranmer · Relabeled | 73.4% | 10.5% | 4,229 | 18.90 | 13.81 | -0.187 | 1.491 |
| QMNIST · Cranmer · Gradient | 72.4% | 39.9% | 7,700 | 13.90 | 10.33 | 0.611 | 1.094 |
| QMNIST · Cranmer · Own two + scalar | 94.4% | 86.9% | 1,464 | 2.44 | 2.44 | 0.986 | 0.175 |
| QMNIST · Cranmer · Own maps | 97.9% | 95.1% | 551 | 0.87 | 0.86 | 0.998 | 0.064 |
| QMNIST · Power refit · Frozen edge | 80.4% | 2.2% | 249 | 11.94 | 10.10 | -0.016 | 1.006 |
| QMNIST · Power refit · Frozen scalar | 81.4% | 12.7% | 775 | 10.15 | 8.55 | 0.483 | 0.885 |
| QMNIST · Power refit · Frozen two + scalar | 82.5% | 43.3% | 3,227 | 8.11 | 6.37 | 0.730 | 0.697 |
| QMNIST · Power refit · Frozen maps | 82.8% | 43.5% | 3,097 | 7.85 | 6.16 | 0.739 | 0.682 |
| QMNIST · Power refit · Relabeled | 75.3% | 14.1% | 3,971 | 16.03 | 11.83 | -0.057 | 1.348 |
| QMNIST · Power refit · Gradient | 64.0% | 34.7% | 11,638 | 17.28 | 10.83 | 0.559 | 1.265 |
| QMNIST · Power refit · Own two + scalar | 95.2% | 88.6% | 1,285 | 2.19 | 2.18 | 0.984 | 0.190 |
| QMNIST · Power refit · Own maps | 98.6% | 96.4% | 359 | 0.66 | 0.66 | 0.998 | 0.063 |
| QMNIST · Shuffled refit · Frozen edge | 82.0% | 2.1% | 202 | 12.74 | 11.58 | -0.000 | 1.004 |
| QMNIST · Shuffled refit · Frozen scalar | 82.0% | 10.2% | 921 | 11.57 | 10.34 | 0.472 | 0.894 |
| QMNIST · Shuffled refit · Frozen two + scalar | 82.8% | 37.1% | 2,963 | 9.46 | 7.89 | 0.744 | 0.670 |
| QMNIST · Shuffled refit · Frozen maps | 83.0% | 36.9% | 2,841 | 9.27 | 7.74 | 0.750 | 0.662 |
| QMNIST · Shuffled refit · Relabeled | 78.2% | 10.7% | 2,909 | 17.07 | 13.49 | -0.217 | 1.394 |
| QMNIST · Shuffled refit · Gradient | 71.9% | 34.6% | 8,172 | 15.68 | 10.70 | 0.569 | 1.128 |
| QMNIST · Shuffled refit · Own two + scalar | 95.4% | 87.0% | 1,145 | 2.64 | 2.57 | 0.984 | 0.185 |
| QMNIST · Shuffled refit · Own maps | 98.4% | 95.5% | 405 | 0.96 | 0.89 | 0.997 | 0.074 |
| QMNIST · Pooled · Frozen edge | 85.0% | 1.1% | 89 | 3.61 | 3.55 | 0.023 | 1.002 |
| QMNIST · Pooled · Frozen scalar | 84.9% | 5.0% | 430 | 3.39 | 3.25 | 0.459 | 0.895 |
| QMNIST · Pooled · Frozen two + scalar | 84.5% | 32.3% | 2,657 | 3.05 | 2.41 | 0.687 | 0.746 |
| QMNIST · Pooled · Frozen maps | 84.6% | 30.6% | 2,489 | 2.96 | 2.34 | 0.698 | 0.728 |
| QMNIST · Pooled · Relabeled | 81.3% | 7.8% | 2,436 | 5.03 | 3.99 | -0.129 | 1.382 |
| QMNIST · Pooled · Gradient | 75.1% | 27.7% | 7,025 | 3.88 | 3.20 | 0.615 | 1.001 |
| QMNIST · Pooled · Own two + scalar | 96.1% | 88.3% | 1,053 | 0.71 | 0.74 | 0.984 | 0.183 |
| QMNIST · Pooled · Own maps | 100.0% | 100.0% | 0 | 0.00 | 0.00 | 1.000 | 0.000 |
| QMNIST · Pixel ReLU · Frozen edge | 97.9% | 9.2% | 111 | 1.26 | 1.28 | 0.028 | 1.025 |
| QMNIST · Pixel ReLU · Frozen scalar | 97.5% | 23.1% | 487 | 1.55 | 1.44 | 0.154 | 1.248 |
| QMNIST · Pixel ReLU · Frozen two + scalar | 89.3% | 34.6% | 4,687 | 2.70 | 2.43 | 0.218 | 2.246 |
| QMNIST · Pixel ReLU · Frozen maps | 89.9% | 35.1% | 4,375 | 2.63 | 2.40 | 0.226 | 2.188 |
| QMNIST · Pixel ReLU · Relabeled | 93.7% | 25.2% | 2,396 | 2.96 | 2.58 | -0.045 | 2.444 |
| QMNIST · Pixel ReLU · Gradient | 99.4% | 84.8% | 133 | 0.30 | 0.30 | 0.962 | 0.276 |

</details>

## Scope and checks

The forecasts use known weights and the unedited image. The spatial predictor includes exact interactions across the boundary. Any quadratic model also permits an exact response from its local Hessian. For a pure erasure, averaging the gradient and seam predictions gives the exact change. The directional comparisons test how much a small summary explains. [Development controls](challenge.json) also showed alternating responses in untrained keys.

Across the four Fourier keys and ten uncentered scores, maximum absolute differences from the inverse FFT were approximately 3.41e-13 on clean and quarter-turned images and 2.73e-12 on the separate border checks. Reproduce with `python -m collective.strokes.audit` followed by `python -m collective.strokes.report`.
