# Independent adversarial review

A second agent reimplemented the audit calculations from the pasted 147-byte program. This is a check for algebra, implementation and interpretation errors. Both implementations use the same MNIST data, NumPy and fixed classifier, so their agreement supplies no new generalization evidence.

## What I checked

I decoded the raw compressed IDX arrays and took rows 40,000 through 59,999. I computed each original feature vector with the literal NumPy FFT, multiplied by Python integer powers reduced modulo $2^{64}$ and reinterpreted as signed, and divided scores by the same scale used in the study. For an independent directional derivative I multiplied by explicit $28\times28$ difference matrices, with centered interior and one-sided end rows. Integer shifts copied slices onto a blank canvas. I evaluated AUC with SciPy's Mann–Whitney statistic. For the reflection I used an integer summed-area table and reversed columns of the maximum-energy patch. I checked the whole-score surrogate by feeding the modified six arrays through the FFT.

| Check | Independent result |
|---|---:|
| Original ten-way accuracy | 18,908 / 20,000 |
| AUC of $T$ and $G$ on all 3s and 9s | 0.996542 and 0.996489 |
| $\lVert G-T\rVert_2/\lVert T\rVert_2$ on the same images | 0.046457 |
| Forecast AUC at two down, four left / right | 0.996792 / 0.021293 |
| Measured AUC at those shifts | 0.996821 / 0.024178 |
| Incorrect forecasts of the shifted feature sign | 57 and 75 respectively, each out of 3,983 |
| AUC on the 2,966 images losing no ink in either shift | 0.995924 / 0.018927 |
| Relative error in feature changes under the $7\times7$ edit | 0.023151 |
| Predicted new winners among actual changes, given exact original scores | 1,009 / 1,027 |
| Exact $T$ at 1, 2 and 4 bits, unchanged winners | 19,656, 19,830, 19,952 |
| Approximation $G$ at 1, 2 and 4 bits, unchanged winners | 19,651, 19,830, 19,946 |

For quantization, I used the supplied development codebooks and checked each audit decision by recomputing all ten scores. I also intersected the nine pairwise inequalities directly per image. I sorted $T$ **downward** and greedily took the longest feasible suffix in the original order. This gave the same 22 cells. A feasible cell can always be shortened, so removing the longest feasible prefix from a competing partition leaves at least one fewer cell. This proves the greedy count by induction. The reconstruction points can increase strictly since the next block starts with a lower bound at least as large as the preceding block's upper bound.

I checked the double commutator for the skew, centered, zero-exterior difference matrix to absolute error below $10^{-12}$ on the audit 3s and 9s. One-sided derivatives break skew symmetry. The endpoint and derivative conventions must match the definitions when computing the residual. With half weight on the first and last columns in both sums, the commutator contribution and the remaining boundary correction have separate RMS magnitudes 0.31279 and 0.18536. These magnitudes need not add in quadrature.

## Objections that survive the numerical checks

1. **The reversal itself follows a familiar Fourier principle.** Mocz already expands the odd triplet and AfonsoZhang uses phase compensation in fitted relatives. The research brief proposes the gradient-square approximation. The useful evidence here is the forecast error for the fixed published channel, the controlled edits and the consequences for exact decisions. The inaccessible material listed in [SOURCES.md](SOURCES.md) limits any claim of priority.
2. **A reversal of ranks is easy to predict crudely.** In a post-audit check, using $G\cos\phi$ alone at two down, four right already gave a reversed AUC of 0.00351. Its predicted sign agreed with measured $T$ on 90.11%, versus 98.12% using both components. Relative RMS error fell from 82.49% to 14.14%. For the left shift the simpler forecast had slightly lower relative error, 12.11% versus 12.86%. The two-component forecast also misses AUC by 0.04250 at two down, zero across. The right-shift AUC forecast falls below the observed AUC by 0.00289, with a paired image-level 95% interval excluding zero. These results rule out a claim of exact transport for arbitrary digit positions.
3. **One channel reverses its ranking. Ten-class outputs behave differently.** For the right shift only 101 true 3s received label 9 and 174 true 9s received label 3. Much more often a 3 received label 8 (1,088) or a 9 received label 7 (1,322). The large gap in AUC cannot be interpreted as a count of switched predictions. Transplanting a scalar into otherwise unchanged scores isolates a computational effect, without guaranteeing any image realizes the hybrid state.
4. **The reflection recomputes edges.** It preserves the patch's ink histogram and changes several things at once, including possible seams. The excellent new-winner result uses exact original scores plus the change of the surrogate on the edited image. The surrogate on the edited image alone got 909 of these 1,027. The test supports a local energy approximation, with limited evidence about the physical process of handwriting.
5. **The finite precision result is conditional.** There are 22 cells for the strict, ordered, shared reconstruction task on this particular set. The reconstruction table and interval cuts depend on the set. The other scores still require exact information, including the common component derivable from feature 52. This count yields no general minimum for model size, representation entropy or information about labels. A conflicting pair in the order of $G$ precludes nondecreasing scalar repair, while a decoder with additional information may succeed.
6. **The audit has limited independence.** The displacement pair was selected during development. Reporting the grid, the common uncropped subset and the earlier lock helps check selection effects. It cannot remove possible original fitting overlap. Image-level confidence intervals ignore writer dependence and uncertainty from model selection. The standard test set served only as a replication benchmark.

**Assessment.** The evidence is sufficient for a focused technical article explaining a property of this classifier. It would require stronger evidence and an expanded prior-art check to justify a claim of a new compression principle.

## Follow-up on the note and illustrations

I rechecked the skew-matrix identity, the finite-sample argument, the simpler forecast control, the color maps and the example selection against the manuscript and code. Using a separate loop through all development 3s and 9s, requiring intact ink, a correct original label and the specified outcomes for both the transplanted channel and the full image, I found 24 eligible examples out of 8,097. The first was zero-based train index 195. This is an illustration of a possible change, with no claim of typicality.

For that 9 the literal program gives $s_9-s_3=-24.0601$ initially. Translating the whole image gives $-62.6696$ and $+49.8779$ for left and right. Substituting the measured $T$ alone gives $-23.0788$ and $+7.2746$. The winners coincide in this example even though the margins differ. On the audit, the full-image accuracy figures of 42.1% and 11.5% refer to all 3,983 images.

The conflicting score intervals have endpoints $-5.31504554$ (lower) and $-5.64057801$ (upper), approximately. The looser necessary conditions $q>-5.316$ for image 46724 and $q<-5.640$ for image 53612 suffice to show the contradiction while rounding outwards. I flagged the denominator, rounding direction and color saturation for the final edit.
