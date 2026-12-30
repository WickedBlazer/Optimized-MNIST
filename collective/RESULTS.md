# What the rest of the string predicts

The [protocol](PROTOCOL.md) separates exploration and predictions. [The mathematics](MOMENTS.md) defines the estimators. These tables include every fitted key. See also the [stroke experiment](strokes/RESULTS.md) and [layout comparison](layout/RESULTS.md).

The first sample uses QMNIST rows 10,000–59,999 and writer clusters. The second uses MNIST training rows 50,000–59,999 and individual rows. The latter overlap the original issue’s examples. The published strings may have seen them. Neither sample trained the new 54-character keys. Brackets show separate paired 95% t intervals over ten fit seeds or over image clusters with the other source fixed. All comparisons share data. The intervals omit estimation of training statistics and adjustment for multiple comparisons.

## Additional QMNIST

### Train using the statistics, then change the data

The first four fits use a Gaussian hinge objective with identical means and within-frequency covariances. The only difference in their input statistics is how the frequency groups vary together. The next two fits optimize directly on images. The last two use real-valued weights with the same moment loss. They are references without a 54-byte readout constraint.

| 54 slots | Real digits | Independent blocks | Shuffle directions | Shuffle sizes |
|---|---:|---:|---:|---:|
| Full | 91.74% | 86.21% | 84.46% | 85.27% |
| Independent | 85.45% | 96.37% | 93.77% | 84.49% |
| Motion | 88.71% | 88.35% | 85.85% | 84.95% |
| Wrong digit | 87.89% | 87.58% | 85.85% | 84.22% |
| Direct power fit | 92.24% | 83.27% | 81.68% | 84.95% |
| Shuffled table fit | 91.75% | 83.30% | 81.51% | 83.77% |
| Unrestricted, full | 95.95% | 87.54% | 85.66% | 86.71% |
| Unrestricted, independent | 91.35% | 99.77% | 98.96% | 90.76% |

| Accuracy difference (points) | By seed | By image cluster |
|---|---:|---:|
| Full − independent, intact | +6.30 [+5.59, +7.01] | +6.30 [+5.86, +6.74] |
| Full − independent, independent | -10.16 [-11.64, -8.69] | – |
| Full − independent, direction | -9.32 [-10.58, -8.05] | – |
| Full − independent, size | +0.78 [-0.54, +2.11] | – |
| motion − wrong, intact | +0.82 [+0.21, +1.43] | +0.82 [+0.66, +0.98] |
| motion − independent, intact | +3.27 [+2.47, +4.07] | +3.27 [+2.85, +3.68] |
| full − motion, intact | +3.03 [+2.37, +3.70] | +3.03 [+2.84, +3.23] |

In each of six trials, each frequency block takes a donor from the same digit. In the last two columns only the vector direction or its norm moves. Reusing the same donor for all blocks must preserve accuracy, checked on every draw. These artificial states need the labels and may have no image preimage. Donors induce dependence, so no image-cluster interval is assigned to those mixtures. See [synthesis](results/qmnist_synthesis.json) for every fit.

### Predicting which combinations are fragile

Each entry is a rank correlation with the class-balanced average number of rivals beating the truth across all nontrivial splits of frequencies. The first two columns use four within-class permutations. The final two average all ordered donor pairs, including self-pairs. The Gaussian prediction is `normal`. The `graph` approximation keeps just one signed number per pair of frequencies. The `all` row uses 13 explicit descriptors.

| Forecast | Solstice, 255 cuts | Cranmer, 511 cuts | Solstice, all donors | Cranmer, all donors |
|---|---:|---:|---:|---:|
| size | 0.378 | 0.275 | 0.376 | 0.274 |
| energy | 0.477 | 0.369 | 0.473 | 0.368 |
| noise | 0.447 | 0.398 | 0.445 | 0.398 |
| graph | 0.985 | 0.990 | 0.984 | 0.990 |
| normal | 0.986 | 0.991 | 0.986 | 0.991 |
| pc6 | 0.989 | 0.989 | 0.988 | 0.989 |
| pc6_blocks | 0.989 | 0.989 | 0.988 | 0.989 |
| position | 0.487 | 0.389 | 0.489 | 0.390 |
| shape | 0.918 | 0.929 | 0.917 | 0.929 |
| ink | 0.738 | 0.792 | 0.731 | 0.791 |
| orientation | 0.798 | 0.825 | 0.793 | 0.824 |
| all | 0.944 | 0.953 | 0.943 | 0.953 |

| Gaussian forecast | All four permutations separately | Within each smaller-side size from 1 up | Mean absolute error, all donors |
|---|---:|---:|---:|
| Solstice | 0.985, 0.987, 0.986, 0.986 | 0.950, 0.978, 0.979, 0.982 | 0.0089 |
| Cranmer | 0.990, 0.991, 0.990, 0.991 | 0.976, 0.979, 0.986, 0.990, 0.987 | 0.0115 |

| Accuracy under complete independent mixing | Canonical | Unit norm | Raw | DC norm |
|---|---:|---:|---:|---:|
| Solstice | 94.48% | 80.67% | 78.57% | 80.17% |
| Cranmer | 94.20% | 81.64% | 78.87% | 81.18% |

These are descriptive rankings of overlapping interventions. No independence across cuts is assumed. All cut outcomes and alternative checks are in [solstice](results/qmnist_solstice.json), [cranmer](results/qmnist_cranmer.json) and [scaling](results/qmnist_scaling.json).

### Replacing missing characters

Entries give retrieved letters and mean accuracy of the repaired strings. Each replacement uses only development rows and visible letters. Adjacent masks cover a single frequency. The frequency model removes correlations between frequencies. The pc6 model restores marginal variance after keeping six principal directions per class. See [repair](results/qmnist_repair.json).

| String | Moment model | Six adjacent | Six scattered | Half of 54 |
|---|---|---:|---:|---:|
| Solstice | frequency | 15/54 · 90.48% | 18/54 · 91.07% | 24/162 · 84.69% |
| Solstice | full | 22/54 · 92.47% | 32/54 · 93.09% | 24/162 · 87.52% |
| Solstice | pc6 | 26/54 · 92.62% | 33/54 · 93.51% | 21/162 · 86.53% |
| Cranmer | frequency | 8/54 · 90.50% | 20/54 · 91.70% | 20/162 · 84.51% |
| Cranmer | full | 22/54 · 92.85% | 39/54 · 93.48% | 32/162 · 88.00% |
| Cranmer | pc6 | 28/54 · 93.06% | 31/54 · 93.30% | 26/162 · 88.35% |

### Do real handwriting changes cancel across frequencies?

R is squared score movement divided by its expectation if each frequency independently chooses the direction of the move. R below one means cancellation. Separate normalization gives each endpoint unit length, common normalization uses their mean norm. The second table compares accuracy on the real endpoints with eight random sign mixtures. Positive gain favors the coordinated edit. R differences use matched fit seeds. All scales and ordinary trained fits appear in [edits](results/qmnist_edits.json).

| Transformation | Scale | Solstice | Cranmer | Full | Independent | Motion | Wrong digit |
|---|---|---:|---:|---:|---:|---:|---:|
| shear | separate | 0.419 | 0.463 | 0.555 | 1.671 | 0.697 | 0.704 |
| shear | common | 0.253 | 0.262 | 0.384 | 1.407 | 0.513 | 0.511 |
| shear | raw | 0.280 | 0.293 | 0.407 | 1.434 | 0.532 | 0.520 |
| rotate | separate | 0.447 | 0.476 | 0.692 | 2.033 | 0.843 | 0.759 |
| rotate | common | 0.414 | 0.446 | 0.654 | 1.943 | 0.809 | 0.727 |
| rotate | raw | 0.440 | 0.461 | 0.683 | 1.992 | 0.829 | 0.741 |
| width | separate | 0.921 | 1.031 | 1.173 | 2.971 | 1.197 | 0.918 |
| width | common | 1.244 | 1.275 | 1.354 | 2.996 | 1.415 | 1.119 |
| width | raw | 1.250 | 1.284 | 1.370 | 3.048 | 1.426 | 1.117 |
| thicken | separate | 0.629 | 0.472 | 0.682 | 1.180 | 0.871 | 0.787 |
| thicken | common | 0.719 | 0.708 | 0.735 | 1.481 | 0.806 | 0.719 |
| thicken | raw | 0.713 | 0.709 | 0.745 | 1.354 | 0.808 | 0.723 |

| Unit-normalized endpoints | Solstice gain, points | Cranmer gain, points | Full − independent R | Motion − wrong R |
|---|---:|---:|---:|---:|
| shear | +4.99 [+4.80, +5.18] | +4.82 [+4.64, +4.99] | -1.12 [-1.22, -1.01] | -0.01 [-0.09, +0.07] |
| rotate | +5.28 [+4.98, +5.57] | +5.30 [+5.01, +5.59] | -1.34 [-1.42, -1.26] | +0.08 [-0.00, +0.17] |
| width | +1.79 [+1.68, +1.91] | +2.01 [+1.89, +2.12] | -1.80 [-2.07, -1.52] | +0.28 [+0.11, +0.45] |
| thicken | +2.41 [+2.29, +2.53] | +2.72 [+2.58, +2.86] | -0.50 [-0.68, -0.32] | +0.08 [-0.07, +0.24] |

### Which digit changes when we remove a signal?

For each odd triple write the three readings as −2M, M−T, M+T. Contrast rows remove T. The shared row removes M, adjusting all three slots. AUC compares true labels in the better orientation. A slope compares two decoded weights. A switch compares two model winners. The last column counts correct destinations among switches using the largest favorable movement, the original runner-up, or the first rival to cross. Updating all ten scores exactly matches direct evaluation for all five replacements, including halving, reversing and swapping within or across digits. See [contrasts](results/qmnist_contrasts.json) and the [original 20k replication](replication.json).

### Solstice · 50,000 images

| Slots | Letters | Highest AUC | Largest slope | Most common switch | All changes | Slope / runner / first |
|---|---|---:|---:|---:|---:|---:|
| 11–12 | `!W` contrast | 6 vs 7 · 0.99861 | 6 vs 8 · 2.3977 | 6 → 8 (288) | 1,311 | 594 / 1,121 / 1,261 |
| 17–18 | `QZ` contrast | 6 vs 7 · 0.99415 | 1 vs 3 · 1.9457 | 5 → 3 (95) | 844 | 201 / 751 / 828 |
| 23–24 | `ff` contrast | 1 vs 3 · 0.95967 | – · 0.0000 | – | 0 | 0 / 0 / 0 |
| 23–24 | `ff` shared | 3 vs 6 · 0.99733 | 4 vs 5 · 5.8658 | 3 → 5 (185) | 739 | 262 / 680 / 731 |
| 29–30 | `*}` contrast | 0 vs 1 · 0.99940 | 2 vs 5 · 1.8442 | 8 → 2 (313) | 2,568 | 1,027 / 1,903 / 2,446 |
| 35–36 | `S+` contrast | 2 vs 4 · 0.98206 | 2 vs 6 · 1.7802 | 8 → 9 (209) | 1,288 | 245 / 1,032 / 1,252 |
| 41–42 | `0z` contrast | 2 vs 6 · 0.86107 | 3 vs 4 · 1.4912 | 7 → 9 (123) | 739 | 103 / 697 / 731 |
| 47–48 | `}]` contrast | 6 vs 9 · 0.99084 | 6 vs 9 · 1.3896 | 9 → 7 (76) | 697 | 87 / 649 / 691 |
| 53–54 | `v~` contrast | 6 vs 9 · 0.99966 | 3 vs 9 · 2.5253 | 9 → 7 (608) | 1,809 | 182 / 1,629 / 1,771 |

### Cranmer · 50,000 images

| Slots | Letters | Highest AUC | Largest slope | Most common switch | All changes | Slope / runner / first |
|---|---|---:|---:|---:|---:|---:|
| 11–12 | `Um` contrast | 6 vs 7 · 0.99861 | 4 vs 7 · 1.9929 | 7 → 9 (246) | 901 | 70 / 813 / 882 |
| 17–18 | `_J` contrast | 6 vs 7 · 0.99415 | 0 vs 6 · 2.1798 | 7 → 3 (179) | 1,714 | 258 / 1,373 / 1,667 |
| 23–24 | `xx` contrast | 1 vs 3 · 0.95967 | – · 0.0000 | – | 0 | 0 / 0 / 0 |
| 23–24 | `xx` shared | 3 vs 6 · 0.99733 | 3 vs 5 · 4.7866 | 3 → 5 (161) | 586 | 219 / 555 / 582 |
| 29–30 | `f+` contrast | 0 vs 1 · 0.99940 | 4 vs 8 · 2.2021 | 5 → 3 (1,158) | 4,891 | 516 / 3,144 / 4,704 |
| 35–36 | `#p` contrast | 2 vs 4 · 0.98206 | 2 vs 6 · 2.6045 | 2 → 3 (504) | 2,140 | 453 / 1,665 / 2,043 |
| 41–42 | `0 ` contrast | 2 vs 6 · 0.86107 | 3 vs 4 · 1.5703 | 3 → 5 (60) | 437 | 148 / 409 / 431 |
| 47–48 | `-R` contrast | 6 vs 9 · 0.99084 | 4 vs 6 · 2.1771 | 6 → 8 (78) | 598 | 78 / 549 / 586 |
| 53–54 | `Ho` contrast | 6 vs 9 · 0.99966 | 2 vs 3 · 2.1681 | 9 → 7 (324) | 1,632 | 472 / 1,385 / 1,580 |

## MNIST training tail

### Train using the statistics, then change the data

The first four fits use a Gaussian hinge objective with identical means and within-frequency covariances. The only difference in their input statistics is how the frequency groups vary together. The next two fits optimize directly on images. The last two use real-valued weights with the same moment loss. They are references without a 54-byte readout constraint.

| 54 slots | Real digits | Independent blocks | Shuffle directions | Shuffle sizes |
|---|---:|---:|---:|---:|
| Full | 92.64% | 87.59% | 85.85% | 86.24% |
| Independent | 86.76% | 96.98% | 94.76% | 85.79% |
| Motion | 90.06% | 89.96% | 87.55% | 86.57% |
| Wrong digit | 89.09% | 89.11% | 87.44% | 85.69% |
| Direct power fit | 93.22% | 85.06% | 83.48% | 86.19% |
| Shuffled table fit | 92.73% | 84.98% | 83.25% | 85.24% |
| Unrestricted, full | 96.45% | 89.00% | 87.22% | 87.78% |
| Unrestricted, independent | 92.29% | 99.79% | 99.14% | 91.78% |

| Accuracy difference (points) | By seed | By image cluster |
|---|---:|---:|
| Full − independent, intact | +5.88 [+5.14, +6.63] | +5.88 [+5.47, +6.29] |
| Full − independent, independent | -9.38 [-10.71, -8.05] | – |
| Full − independent, direction | -8.90 [-10.04, -7.77] | – |
| Full − independent, size | +0.46 [-0.75, +1.67] | – |
| motion − wrong, intact | +0.97 [+0.32, +1.63] | +0.97 [+0.74, +1.20] |
| motion − independent, intact | +3.30 [+2.48, +4.13] | +3.30 [+2.89, +3.71] |
| full − motion, intact | +2.58 [+1.96, +3.20] | +2.58 [+2.34, +2.82] |

In each of six trials, each frequency block takes a donor from the same digit. In the last two columns only the vector direction or its norm moves. Reusing the same donor for all blocks must preserve accuracy, checked on every draw. These artificial states need the labels and may have no image preimage. Donors induce dependence, so no image-cluster interval is assigned to those mixtures. See [synthesis](results/validation_synthesis.json) for every fit.

### Predicting which combinations are fragile

Each entry is a rank correlation with the class-balanced average number of rivals beating the truth across all nontrivial splits of frequencies. The first two columns use four within-class permutations. The final two average all ordered donor pairs, including self-pairs. The Gaussian prediction is `normal`. The `graph` approximation keeps just one signed number per pair of frequencies. The `all` row uses 13 explicit descriptors.

| Forecast | Solstice, 255 cuts | Cranmer, 511 cuts | Solstice, all donors | Cranmer, all donors |
|---|---:|---:|---:|---:|
| size | 0.368 | 0.268 | 0.369 | 0.270 |
| energy | 0.462 | 0.356 | 0.461 | 0.356 |
| noise | 0.433 | 0.386 | 0.434 | 0.387 |
| graph | 0.987 | 0.993 | 0.988 | 0.993 |
| normal | 0.991 | 0.993 | 0.991 | 0.993 |
| pc6 | 0.992 | 0.991 | 0.992 | 0.990 |
| pc6_blocks | 0.992 | 0.991 | 0.992 | 0.990 |
| position | 0.516 | 0.383 | 0.514 | 0.386 |
| shape | 0.922 | 0.939 | 0.920 | 0.937 |
| ink | 0.763 | 0.810 | 0.756 | 0.807 |
| orientation | 0.823 | 0.851 | 0.818 | 0.849 |
| all | 0.951 | 0.962 | 0.951 | 0.961 |

| Gaussian forecast | All four permutations separately | Within each smaller-side size from 1 up | Mean absolute error, all donors |
|---|---:|---:|---:|
| Solstice | 0.989, 0.989, 0.990, 0.989 | 0.917, 0.982, 0.986, 0.991 | 0.0133 |
| Cranmer | 0.992, 0.993, 0.993, 0.991 | 0.939, 0.983, 0.990, 0.994, 0.993 | 0.0087 |

| Accuracy under complete independent mixing | Canonical | Unit norm | Raw | DC norm |
|---|---:|---:|---:|---:|
| Solstice | 95.07% | 82.72% | 80.78% | 81.90% |
| Cranmer | 94.88% | 83.36% | 80.73% | 82.86% |

These are descriptive rankings of overlapping interventions. No independence across cuts is assumed. All cut outcomes and alternative checks are in [solstice](results/validation_solstice.json), [cranmer](results/validation_cranmer.json) and [scaling](results/validation_scaling.json).

### Replacing missing characters

Entries give retrieved letters and mean accuracy of the repaired strings. Each replacement uses only development rows and visible letters. Adjacent masks cover a single frequency. The frequency model removes correlations between frequencies. The pc6 model restores marginal variance after keeping six principal directions per class. See [repair](results/validation_repair.json).

| String | Moment model | Six adjacent | Six scattered | Half of 54 |
|---|---|---:|---:|---:|
| Solstice | frequency | 15/54 · 91.40% | 18/54 · 91.94% | 24/162 · 85.74% |
| Solstice | full | 22/54 · 93.24% | 32/54 · 93.80% | 24/162 · 88.60% |
| Solstice | pc6 | 26/54 · 93.37% | 33/54 · 94.30% | 21/162 · 87.74% |
| Cranmer | frequency | 8/54 · 91.21% | 20/54 · 92.47% | 20/162 · 85.65% |
| Cranmer | full | 22/54 · 93.48% | 39/54 · 94.18% | 32/162 · 89.18% |
| Cranmer | pc6 | 28/54 · 93.68% | 31/54 · 93.99% | 26/162 · 89.28% |

### Do real handwriting changes cancel across frequencies?

R is squared score movement divided by its expectation if each frequency independently chooses the direction of the move. R below one means cancellation. Separate normalization gives each endpoint unit length, common normalization uses their mean norm. The second table compares accuracy on the real endpoints with eight random sign mixtures. Positive gain favors the coordinated edit. R differences use matched fit seeds. All scales and ordinary trained fits appear in [edits](results/validation_edits.json).

| Transformation | Scale | Solstice | Cranmer | Full | Independent | Motion | Wrong digit |
|---|---|---:|---:|---:|---:|---:|---:|
| shear | separate | 0.428 | 0.466 | 0.561 | 1.702 | 0.706 | 0.711 |
| shear | common | 0.251 | 0.256 | 0.378 | 1.423 | 0.509 | 0.506 |
| shear | raw | 0.280 | 0.288 | 0.402 | 1.443 | 0.528 | 0.517 |
| rotate | separate | 0.453 | 0.474 | 0.706 | 2.068 | 0.860 | 0.771 |
| rotate | common | 0.417 | 0.441 | 0.662 | 1.968 | 0.822 | 0.736 |
| rotate | raw | 0.448 | 0.458 | 0.696 | 2.015 | 0.846 | 0.754 |
| width | separate | 0.922 | 1.030 | 1.178 | 2.997 | 1.205 | 0.924 |
| width | common | 1.260 | 1.285 | 1.363 | 3.021 | 1.428 | 1.132 |
| width | raw | 1.267 | 1.299 | 1.382 | 3.071 | 1.442 | 1.131 |
| thicken | separate | 0.628 | 0.467 | 0.680 | 1.209 | 0.879 | 0.804 |
| thicken | common | 0.713 | 0.702 | 0.733 | 1.506 | 0.802 | 0.718 |
| thicken | raw | 0.710 | 0.707 | 0.743 | 1.384 | 0.804 | 0.721 |

| Unit-normalized endpoints | Solstice gain, points | Cranmer gain, points | Full − independent R | Motion − wrong R |
|---|---:|---:|---:|---:|
| shear | +4.86 [+4.61, +5.12] | +4.75 [+4.49, +5.00] | -1.14 [-1.25, -1.03] | -0.00 [-0.08, +0.07] |
| rotate | +5.17 [+4.91, +5.43] | +5.12 [+4.86, +5.38] | -1.36 [-1.44, -1.28] | +0.09 [+0.00, +0.17] |
| width | +1.70 [+1.52, +1.89] | +1.71 [+1.51, +1.90] | -1.82 [-2.09, -1.55] | +0.28 [+0.11, +0.45] |
| thicken | +2.58 [+2.37, +2.79] | +2.86 [+2.65, +3.07] | -0.53 [-0.72, -0.34] | +0.07 [-0.08, +0.23] |

### Which digit changes when we remove a signal?

For each odd triple write the three readings as −2M, M−T, M+T. Contrast rows remove T. The shared row removes M, adjusting all three slots. AUC compares true labels in the better orientation. A slope compares two decoded weights. A switch compares two model winners. The last column counts correct destinations among switches using the largest favorable movement, the original runner-up, or the first rival to cross. Updating all ten scores exactly matches direct evaluation for all five replacements, including halving, reversing and swapping within or across digits. See [contrasts](results/validation_contrasts.json) and the [original 20k replication](replication.json).

### Solstice · 10,000 images

| Slots | Letters | Highest AUC | Largest slope | Most common switch | All changes | Slope / runner / first |
|---|---|---:|---:|---:|---:|---:|
| 11–12 | `!W` contrast | 6 vs 7 · 0.99944 | 6 vs 8 · 2.3977 | 6 → 8 (56) | 230 | 103 / 202 / 224 |
| 17–18 | `QZ` contrast | 6 vs 7 · 0.99630 | 1 vs 3 · 1.9457 | 5 → 3 (27) | 187 | 49 / 170 / 184 |
| 23–24 | `ff` contrast | 1 vs 3 · 0.96901 | – · 0.0000 | – | 0 | 0 / 0 / 0 |
| 23–24 | `ff` shared | 3 vs 6 · 0.99826 | 4 vs 5 · 5.8658 | 3 → 5 (38) | 126 | 49 / 113 / 124 |
| 29–30 | `*}` contrast | 0 vs 1 · 0.99918 | 2 vs 5 · 1.8442 | 8 → 2 (59) | 464 | 183 / 365 / 441 |
| 35–36 | `S+` contrast | 2 vs 4 · 0.98288 | 2 vs 6 · 1.7802 | 8 → 9 (37) | 212 | 33 / 171 / 204 |
| 41–42 | `0z` contrast | 2 vs 6 · 0.88131 | 3 vs 4 · 1.4912 | 3 → 8 (19) | 122 | 22 / 110 / 119 |
| 47–48 | `}]` contrast | 6 vs 9 · 0.99321 | 6 vs 9 · 1.3896 | 9 → 7 (17) | 119 | 14 / 109 / 118 |
| 53–54 | `v~` contrast | 6 vs 9 · 0.99986 | 3 vs 9 · 2.5253 | 9 → 7 (117) | 339 | 37 / 303 / 333 |

### Cranmer · 10,000 images

| Slots | Letters | Highest AUC | Largest slope | Most common switch | All changes | Slope / runner / first |
|---|---|---:|---:|---:|---:|---:|
| 11–12 | `Um` contrast | 6 vs 7 · 0.99944 | 4 vs 7 · 1.9929 | 7 → 9 (50) | 193 | 22 / 171 / 189 |
| 17–18 | `_J` contrast | 6 vs 7 · 0.99630 | 0 vs 6 · 2.1798 | 7 → 3 (60) | 334 | 40 / 271 / 327 |
| 23–24 | `xx` contrast | 1 vs 3 · 0.96901 | – · 0.0000 | – | 0 | 0 / 0 / 0 |
| 23–24 | `xx` shared | 3 vs 6 · 0.99826 | 3 vs 5 · 4.7866 | 3 → 5 (36) | 110 | 48 / 106 / 110 |
| 29–30 | `f+` contrast | 0 vs 1 · 0.99918 | 4 vs 8 · 2.2021 | 5 → 3 (237) | 909 | 92 / 610 / 865 |
| 35–36 | `#p` contrast | 2 vs 4 · 0.98288 | 2 vs 6 · 2.6045 | 2 → 3 (72) | 414 | 98 / 322 / 404 |
| 41–42 | `0 ` contrast | 2 vs 6 · 0.88131 | 3 vs 4 · 1.5703 | 3 → 5 (10) | 80 | 38 / 73 / 79 |
| 47–48 | `-R` contrast | 6 vs 9 · 0.99321 | 4 vs 6 · 2.1771 | 6 → 8 (17) | 109 | 13 / 101 / 107 |
| 53–54 | `Ho` contrast | 6 vs 9 · 0.99986 | 2 vs 3 · 2.1681 | 9 → 7 (56) | 310 | 92 / 257 / 302 |
