# The three-hit reversal on a second sample

Follow-up to [the original eight comparisons](../../redundancy/README.md) and [issue 2](https://github.com/WickedBlazer/Optimized-MNIST/issues/2). Each row replaces just one group of the original Cranmer string by the best repeated-axis fit from that earlier search. All other weights stay fixed. The local fits used all 60,000 training rows and allowed signs. The [joint search](RESULTS.md) uses a different budget and layout set.

Positive net means more correct predictions with the **original**. Fixes and new errors refer to switching to the repeated layout. Changes can also be wrong-to-wrong. The range is a paired writer-cluster t interval for net accuracy in percentage points on the additional 50,000 images.

| Slots | Training net | Extra changes | Fixes | New errors | Extra net | Extra net (points) |
|---|---:|---:|---:|---:|---:|---:|
| 10–12 | +171 | 574 | 179 | 307 | +128 | +0.256 [+0.155, +0.357] |
| 16–18 | +202 | 860 | 242 | 468 | +226 | +0.452 [+0.327, +0.577] |
| 22–24 | +0 | 0 | 0 | 0 | +0 | +0.000 [+0.000, +0.000] |
| 28–30 | +68 | 510 | 216 | 201 | -15 | -0.030 [-0.115, +0.055] |
| 34–36 | +70 | 632 | 225 | 298 | +73 | +0.146 [+0.046, +0.246] |
| 40–42 | -3 | 10 | 2 | 5 | +3 | +0.006 [-0.004, +0.016] |
| 46–48 | +79 | 431 | 166 | 206 | +40 | +0.080 [-0.004, +0.164] |
| 52–54 | +174 | 599 | 204 | 305 | +101 | +0.202 [+0.111, +0.293] |

At slots 22–24, Wxx is exactly equivalent to applying W minus x to the first phase alone. At 40–42 we move a space from phase 3 to 2. The entire change on a unit row is $(f_{41}-f_{42})w(32)$. Only digits 0 and 1 have nonzero entries in this vector. A switch between any two other digits is impossible. A near-zero effect on the original training set does not establish a reliable preference.

## Can a small distortion predict the sign?

Spearman correlations with external net counts and switch counts. The last two columns omit the algebraic tie and the known exceptional block.

| Statistic recorded on training data | Net, 8 | Changes, 8 | Net, 6 | Changes, 6 |
|---|---:|---:|---:|---:|
| Net hits | 0.857 | 0.786 | 0.886 | 0.543 |
| Winner changes | 0.786 | 0.976 | 0.771 | 0.943 |
| Change in expected rival count | 0.619 | 0.452 | 0.429 | -0.257 |
| Centered squared score change | 0.524 | 0.905 | 0.371 | 0.771 |

The existing train results were known when this check was designed. The [diagnostics](local_train.json) and [comparison rule](LOCAL_PLAN.md) were frozen before opening the external sample. The Gaussian statistic uses the first 40,000 training images and the other statistics use all 60,000. These eight overlapping alternatives were chosen by optimizing precisely those training examples. A correlation across them is descriptive. [Every transition](local_qmnist.json) is included.
