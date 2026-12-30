# Three winners identify two missing letters

Hide letters 23 and 24 of [Solstice’s 54-letter MNIST readout](../../golf/entries/solstice147.py). Keep the other 52 letters fixed. Among all **9,025** ordered pairs of printable characters, only **ff** predicts 4, 3 and 5 on training rows 34406, 23747 and 23546 respectively. These three answers are correct.

![Three handwritten digits and the surviving pairs after each answer. The grid shrinks from 9,025 to 2,012, then 743, then just ff.](winners.png)

We chose these examples **knowing the target**. This gives a short proof for someone checking the string. A different experiment below chooses images without seeing the missing letters.

**Hide one more letter and the conclusion fails.** Allow slot 22 to change too. Then 61 triples still predict 4, 3 and 5. They include 23 distinct *unequal* pairs at 23–24. Changing `-ff` to `O8D` even increases the smallest of these three winner margins from 0.01464 to 0.03049. For Cranmer, 686 triples fit the three observations below, including `R4<` in place of `Wxx`. Both alternatives are independently certified.

## What three answers prove

At this frequency the two slots carry different mixtures of two image measurements. The coefficient on one of them, $M_s$, is $\sqrt{3}(w_{24}-w_{23})/2$ in [the spatial expansion](../latent/README.md). The equality of the two letters makes that coefficient exactly zero. Three winning labels therefore establish that the model ignores this entire direction, provided the other letters are known.

| Model | Missing slots | Training rows and observed winners | Surviving pairs after each answer |
|---|---|---|---|
| Solstice | 23–24 | 34406 → 4, 23747 → 3, 23546 → 5 | 2,012 → 743 → 1 |
| Cranmer | 23–24 | 11482 → 8, 33365 → 5, 6670 → 6 | 2,655 → 456 → 1 |
| Solstice | 53–54 | 4803 → 8, 37887 → 9 | 3,220 → 1 |

Rows are zero-based. We used only training rows 0 through 39,999 and all ASCII values 32 through 126, counting quote and backslash too. The same witnesses work for the 93 letters usable without escapes.

No two correctly classified images in this pool isolated **ff** or **xx** in the numerical search. Among successful triples we maximized the smallest winner margin. It reaches 0.014638 for **ff** and 0.007712 for **xx**. Here a margin is the gap between the two lowest scores after dividing each image’s feature vector by its own length and each signed power column by $2^{63}$.

## What can a learner find without the target?

Start with a uniform distribution over pairs and calculate how each available image partitions the surviving candidates by predicted digit. If the ten groups have sizes $n_0,\ldots,n_9$, the expected number remaining after the answer is $\sum n_i^2 / \sum n_i$. Query the image minimizing it, then discard candidates that disagree. The learner sees only the winning digit of a queried image. It uses neither the true digit nor the target pair in its selection rule.

| Target | Adaptive queries | Random median | Random pairs left after 19 queries, median |
|---|---:|---:|---:|
| Solstice **ff** | 6 | 351 | 144 |
| Cranmer **xx** | 7 | 376.5 | 160 |
| Solstice **v~** | 6 | 220 | 1,785 |

All six adaptive queries for **ff** were model errors. So were all seven for **xx**. A wrong answer can be informative about the readout. The random control samples without replacement from all 40,000 rows in 2,000 trials per target and stops at 1,024 queries. All medians lie below the cap. No random trial identified its target within 19 queries.

## Can confident predictions settle this?

For each model, the 19 correctly classified examples with the **smallest** margins suffice to identify each displayed target. The 19 with the **largest** margins leave 7,184, 7,764 and 9,025 pairs respectively. The [19 three-pixel bars](../latent/inverse/README.md) leave 91 pairs for Solstice’s **ff**, including 40 unequal pairs. They leave 104 for Cranmer’s **xx**, including 48 unequal pairs.

We can locate the highest margin cutoff at which all the answers together suffice. Intersect the surviving pairs from largest to smallest margin among correct classifications. Stop when the target is alone. The counts below use full precision, and cutoffs are rounded for display. Seven Solstice probes attain a cutoff of 0.050296 and isolate **ff**. All 36,198 correct rows strictly above that cutoff still allow two commas. The corresponding Cranmer cutoff is 0.040286, with **AA** surviving on all 36,611 rows strictly above it.

Even just asking whether the letters are *equal* requires a sufficiently difficult example. A space followed by a backtick agrees with Solstice on all 35,996 correct rows above margin 0.054811, and with Cranmer on all 36,081 correct rows above 0.054473. The replacement changes 351 and 299 winners respectively across the full 40,000.

This particular unequal pair has a useful property. Across all 4,465 choices of two different symbols, it uniquely minimizes the Euclidean distance between their mean-centered weight columns. Its distance is 0.022235. The next smallest is 0.118231. The difference of the two columns lives entirely in digit 0, with magnitude $3/128$ in the normalized units. See the [power calculation](../layout_fit/PROBE.md). This restores a small $M_s$ contribution to a single score. The replacement also changes the sum of the columns, so the winner changes cannot all be attributed to $M_s$.

## How to check the result

Run from the repository root with NumPy, SciPy, Matplotlib, a C++17 compiler and the training archive installed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest collective.labels.test_labels
python -m collective.labels.study
python -m collective.labels.plot
```

[study.py](study.py) computes the labels of every candidate by adding two columns to the known scores. [pairs.cpp](pairs.cpp) skips digits too far behind to win and tests every viable two-row intersection. With the target bit cleared, two rows isolate the target exactly when their survivor sets are disjoint. [triples.py](triples.py) branches on rows eliminating a rarely contradicted survivor, since every solution must include one. It excludes rows below the best current minimum margin and checks the remaining candidates before accepting a solution.

The search, rankings, random controls and margin cutoffs use floating point. [certificate.py](certificate.py) separately proves the reported survivor counts at every step of the short, high-margin and adaptive witnesses. It uses the [integer FFT stencil](../layout_fit/alphabet.py) and the [cosine enclosure](../../pairs/exact.py) to bound every candidate’s winning margin toward the observed digit. This certifies that no rounding or tie decision is needed for these labels. The shortest-set and maximum-margin comparisons across the full training pool are numerical.

[labels.json](labels.json) records the row numbers, label paths, controls, alternative strings and thresholds at full precision.
