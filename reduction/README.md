# What can we get from the redundancy?

**The best way to speed up this classifier was to skip the Fourier transform on each image.** The 147-byte model and its faster version agreed on all 70,000 MNIST images. We also trained models that dispense with the character powers entirely. One gets 97.06% with 105 bytes of learned weights. The smallest gets 94.62% with 42 bytes.

The [original challenge](https://x.com/MilesCranmer/status/2137236204248764563) counts **all printable Python source, including weights**. The new models below rely on shared code outside those weights. The shorter self-contained programs we tried all fell below 95%. See [sources and prior work](../SOURCES.md) for attribution, including prior Fourier projection and basis experiments.

## Try it with NumPy

From the repository root, pass a 28 × 28 image or a batch shaped (N, 28, 28). Use light digits on a dark background, either uint8 or floats in [0,1]. Build the classifier once.

```python
import numpy as np
from reduction import classifier

predict = classifier(45)     # also try 42, 52 or 105
with np.load("data/mnist.npz") as data:
    images = data["x_test"]
    print(predict(images[0]))
    print((predict(images) == data["y_test"]).mean())
print(predict.cache_bytes)
```

Run `python get_data.py` once if you need the dataset. Prediction only needs NumPy, the five modules `__init__`, `lossless`, `engine`, `compact`, `geometry` and the chosen file under `weights/`. The standard library reads the file at setup.

## What changed

Take a single zero-sum triple. For one digit, suppose the weights are (8, 5, 3). If the features are (4, 1, −5), the score contribution is 32 + 5 − 15 = 22. Substitute the last feature with minus the sum of the first two. The new weights are (5, 2) and the score is still 22. This works for all images and all ten digits. **The catch is that a difference of two weight columns need not be a column that one printable character can generate.** Recovering a feature for free does not automatically recover its ten weights for free.

* **43 measurements are enough for any image.** In each of nine frequency groups the last three features sum to zero. At zero frequency the second and third entries of *both* triples coincide. That removes eleven slots from 54. With the reconstruction matrix E in [engine.py](engine.py), the old score Wf equals (WE)z because f = Ez.
* **42 measurements require a condition.** A zero first-derivative term at zero frequency gives one more relation. Two blank outer rows and columns on each side suffice. On actual MNIST, 813 training images and 107 test images had feature reconstruction error above 1e−9 in our scaled units. One training prediction and zero test predictions changed. The 45-byte implementation keeps all 43 measurements.
* **For speed, multiply through the remaining linear maps.** Each score is a weighted sum of products of an image pixel and a finite difference. Distribute the difference and combine symmetric pairs. Flatten the image by rows. Only pixel separations 0, 1, 2, 27, 28, 29 and 56 remain. Out-of-row wraps have zero coefficients. This gives 5,210 distinct products, padded to 5,345 for easy NumPy slicing. A matrix multiply scores all ten digits. No per-image FFT, gradient or character powers remain.
* **For storage, pack the alphabet.** [Solstice’s version](https://x.com/SolsticeEm73365/status/2137307196853739661) stores 54 printable characters. They are digits in base 95. Any such string fits in 355 bits, or 45 binary bytes. A fixed width restores leading spaces. This saving comes from the alphabet. The original powers are evaluated once during setup. The new trained models below use no character powers at any stage of inference.

## Measured outcomes

All accuracies below use the standard 10,000 test images. Data for fitting came from the first 50,000 training examples. We used the final 10,000 training examples repeatedly to choose designs and hyperparameters. The [selection log](../STATE.md) records the model lock before test evaluation. Earlier studies already used this benchmark. Treat small differences as descriptive. The 52-byte result beats Cranmer by just three correct answers and trails Solstice by twelve.

| Model | Learned bytes | Test accuracy | Corrections / new errors vs 147-byte program |
|---|---:|---:|---:|
| Cranmer, 154 bytes of source | 57 printable | 95.11% | 187 / 202 |
| Solstice, 147 bytes of source | 54 printable | 95.26% | 0 / 0 |
| Same key packed, exact 43-coordinate calculation | 45 binary | 95.26% | 0 / 0 |
| 34 measurements, signs, slant correction | 42 binary | 94.62% | 250 / 314 |
| 42 measurements, signs, slant correction | 52 binary | 95.14% | 234 / 246 |
| Mixed precision, no slant correction | 54 binary | 94.80% | 206 / 252 |
| Two bits per weight, no slant correction | 105 binary | 96.11% | 244 / 159 |
| Two bits per weight, slant correction | 105 binary | 97.06% | 288 / 108 |
| Float64 weights, no slant correction | 3,360 binary | 97.25% | 287 / 88 |
| Float64 weights, slant correction | 3,360 binary | 97.92% | 340 / 74 |

The two-bit and floating-point models all use 42 measurements. The raw two-bit result already improves on 95.26% with the original image geometry. The slant-corrected two-bit fit adds another 95 correct predictions. This comparison includes refitting and a different quantization scale. Removing redundancy alone preserves the old decision rule.

The three [printable candidates](entries/) were **132 bytes at 90.07%, 144 at 92.78% and 146 at 93.88%**. The first two change the slice to omit a derivative channel. The last starts from the published key and drops five leading features. We count the source files as written, without a terminal newline. These results leave open whether a better short program exists.

## Speed and memory

Median microseconds per image after setup, including the decision and any slant correction.

| Calculation | One at a time | Batches of 64 |
|---|---:|---:|
| Cranmer’s 154-byte expression | 807.8 | — |
| Solstice’s 147-byte expression | 733.2 | — |
| Same FFT with precomputed weights | 838.4 | 365.9 |
| Same FFT, then keep 43 features | 718.7 | — |
| Four spatial fields, no FFT | 302.8 | 46.7 |
| Packed original, seven bands | **61.7** | **27.8** |
| 42-byte signs | 240.0 | 62.9 |
| 52-byte signs | 216.8 | 90.9 |
| 105-byte two-bit model | 198.2 | 73.3 |

The 45-byte model was **11.9× faster** than the 147-byte expression for single-image calls. It needs 427,600 bytes for its precomputed float64 table, plus temporary arrays. The other three use 384,840 bytes apiece. Median [setup time](setup.json) for the packed original was 15.7 ms after imports with files warm in the OS cache. At these rates the setup cost breaks even after about 24 single-image predictions. For a single prediction including setup, the original is faster.

These are measurements on a shared AMD EPYC 9V74 cloud CPU with one BLAS thread and CPU affinity set to core 2. There was substantial timing variation. The ratios of medians describe this run. The similar sign models execute essentially identical code. Their measured timing differences illustrate the noise. We used 11 repetitions in randomized order over the same 512 training images, after warm-up. File I/O, imports and input normalization were outside the prediction timer. Startup was measured separately over 31 repetitions.

The exact construction agrees over real arithmetic. Floating point can still affect nearly tied scores. Against the direct formula the largest absolute normalized score discrepancy on 60,000 training images was 4.27 × 10⁻¹³ or less. All 722 extra probes including borders and flat images agreed on the winning digit.

## How the small weights were learned

We estimated the slant of each digit from the covariance of ink position divided by its vertical variance, then corrected 75% of that slant by horizontally shifting each row with linear interpolation and zero padding. Averaging several slant settings gained at most three correct predictions out of 10,000 in the validation trials. We kept one pass.

For the binary models we first fit a continuous logistic classifier, then searched over sign patterns using a quadratic approximation to the loss. A shared parity rule lets us reconstruct the tenth sign in every row from the first nine. This restricts the allowed classifiers. After fitting the remaining zero-frequency coefficients, the 52-byte model stores 41 × 9 signs, nine 5-bit coefficients and two control bits. The 42-byte model discards another eight directions by keeping a difference of two measurements at each nonzero frequency. It stores 33 × 9 signs, nine 4-bit coefficients and three control bits. The omitted directions can contain information.

The 105-byte version instead rounds 420 weights to four values {−3, −1, 1, 3} using the fitted loss curvature. All three compiled models subtract digit 1’s score from all scores and use nine stored rows. This common shift preserves the winner. Their positive score scale is 9072/√3 relative to the direct FFT. Use argmax for these models and argmin for the original. The public function handles this choice.

## Reproduction

Use Python 3.12 from the repository root with NumPy 2.3.5 and SciPy 1.17.0. Linux and g++ 14.2 were used to replay the sign search. The inference path needs neither SciPy nor a compiler.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python get_data.py
python -m unittest reduction.test_reduction
python -m reduction.train
python -m reduction.measure
python -m reduction.fast
python -m reduction.startup
```

[Accuracy and paired counts](accuracy.json) · [Timing trials and controls](timings.json) · [Training replay](train.py) · [Speed checks](fast.py)

The replay reproduces the two selected sign runs and both two-bit fits byte for byte here. It skips the hyperparameter sweep. Compiler and BLAS differences can alter the rounding path. The auxiliary 54-byte mixed model and printable entries are supplied as fixed examples for evaluation. Their exploratory optimizers are outside this package.
