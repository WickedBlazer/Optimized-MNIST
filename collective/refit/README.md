# Independent refits

The primary question is whether a relation observed in two published strings survives fitting different strings from random starts. The fit uses only MNIST training images 0 through 39,999. Neither published string initializes any parameter. All ten seeds (8141–8150) run on both dictionaries, and every run is retained.

The power dictionary contains the signed wrapped powers 11 through 20 of each printable value. The second dictionary permutes the digits independently **within each character** with one fixed NumPy random draw (seed 207717). This preserves every character’s mean, norm and ten values but changes which digit each value affects. All runs share the same images, unrestricted teacher, allowed alphabet and fitting schedule. They are different optimization trajectories. They cannot establish population-level differences between distributions of dictionaries. For fitting we exclude double quote and backslash to allow direct inclusion in a Python bytes literal. Both full 95 by 10 arrays are in [keys.json](keys.json). The shuffled table would require separate storage and supplies an experimental control only.

## Fitting

1. Compute the 54 unmodified Fourier measurements and divide each row by its Euclidean norm. Fit a continuous L2-regularized multinomial logistic regression. This common teacher uses a positive-is-better convention. The optimizer therefore negates the centered printable weight columns.
2. Fit 24 random strings against a local quadratic approximation to the teacher. Each string starts uniformly over the 93 choices. Quantization uses the existing heat-bath optimizer in [anneal.cpp](../../reduction/anneal.cpp). The loss uses a softmax curvature matrix including the covariance between feature columns. Temporarily eliminating an intercept by a Schur complement and restoring it to zero gradually lets the choices coordinate their score offsets.
3. Retain the three lowest smooth losses. Refine through 110 rounds, each using a random subset of 6,200 rows to construct a new quadratic against two noisy competitors per row. Keep the best observed solution by smooth loss on all 40,000 rows. Every proposal is evaluated without the extra intercept. The loss for strongest wrong score minus true score g is g / √(g² + 0.022²) + 0.24 max(g, 0).
4. Check both leading initial and final strings with a literal unnormalized NumPy FFT and Python-integer powers. The final and initial counts use the original lowest-score-wins convention.

## Reproduction

From the repository root, with the [locked environment](../../requirements.lock), g++ supporting C++17, and [canonical data](../../get_data.py), run the following commands. Fitting writes the result atomically after each completed trajectory and takes several minutes on one CPU. Replaying exact strings can depend on compiler, C++ random shuffling, BLAS and floating-point order. Verification evaluates the saved strings without refitting.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m collective.refit.train
python -m collective.refit.verify
python -m collective.refit.disconnect
python -m unittest collective.refit.test_refit
~~~

To decode a saved record, take the code point of each character minus 32 as an index into its dictionary. Include leading and trailing spaces. Multiply the image features by the resulting 54 by 10 matrix. The lowest score is the prediction. The optional per-image normalization is unnecessary for prediction.

## Distinct strings, similar decisions

Independent FFT checks in [checks.json](checks.json) reproduced all 20 fitted keys' training hit counts, along with all 20 leading initial keys. Averaging equal-seed runs for each dictionary yields the following results. "Shared positions" and "same decisions" average over the 45 distinct seed pairs within a dictionary.

| Dictionary | Initial fit | Final fit | Shared positions / 54 | Same decisions |
|---|---:|---:|---:|---:|
| Signed powers | 91.94% | 92.51% | 11.24 | 92.10% |
| Digit-permuted | 91.12% | 91.81% | 9.31 | 91.28% |

These are in-sample figures. High agreement on easy digits is expected of any two accurate rules. These numbers alone cannot show that the keys use the same mechanism.

## Does the missing letter depend on its own frequency?

When predicting a hidden letter from class means and covariances, it matters which correlations we remove. A global comparison of full and block-diagonal covariance confounds the missing letter's own dependencies with changes elsewhere in the classifier. For a group A of six positions, set just its cross-covariances with the remaining positions B to zero for each class. Keep all means and both within-side covariance matrices. This produces the moments of independent within-class draws for A and B after the original per-image normalization. The resulting matrix stays positive semidefinite and respects linear identities local to a frequency.

Hide one letter at a time, keeping every other letter visible. Repeat for each of the nine complete six-position groups that we might disconnect. Match the hidden letter's own frequency against the average of the other eight controls. For Cranmer, positions 55–57 are always visible and always belong to B. Thus each model contributes 54 omissions here. The full independence control also detaches that final incomplete group. The retrieval objective is the equally class-weighted expected number of rivals ahead, using a Gaussian distribution for each pairwise score gap.

| Keys | Omissions | Intact | Disconnect own group | Disconnect another group, mean | Disconnect all groups |
|---|---:|---:|---:|---:|---:|
| Both published | 108 | 92 | 64 | 82.375 | 52 |
| 10 power refits | 540 | 497 | 341 | 443.125 | 305 |
| 10 digit-permuted refits | 540 | 501 | 349 | 460.125 | 329 |

The table uses all 95 printable candidates. The effect holds in all 22 keys. Disabling the two escaped candidates leaves the power refit counts unchanged and moves the digit-permuted gap from 20.58 to 20.56 percentage points. [Full results](disconnect.json) include both alphabets.

Each 9 by 9 matrix of counts has a row per group of hidden letters and a column per disconnected group. Any permutation assigns every row to one column and uses each column exactly once. Among all 362,880 such assignments, the natural pairing uniquely minimized retrieval in each refit cohort. Eleven assignments did at least as badly for the published keys. This is a descriptive comparison. Rows are distinct frequencies with different influence, and a uniform permutation is not a physical model of training.

This control localizes a dependence in the conditional letter prediction. It does not by itself prove a causal interpretation of a stroke. The synthetic re-pairing can violate global constraints on real handwriting, including the total normalized energy. A separate check in [test_refit.py](test_refit.py) explicitly enumerates the Cartesian product of within-class draws, reconstructs all score gaps, and recovers the candidate loss with a missing value substituted for the hidden weight.
