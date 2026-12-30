# How much of the key can we remove by algebra?

**Three measurements can share one weight character with a calculable error.** The [149-byte program](entries/fold149.py) classifies 9,521 of the 10,000 standard MNIST test images correctly. Its 52-character key follows from the [Solstice program](https://x.com/SolsticeEm73365/status/2137307196853739661) without fitting any new parameters. Only the scores for 0 and 1 change. The other eight scores are preserved for every input in exact arithmetic.

```python
from numpy import*
d=gradient
p=argmin([*b"u(:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:3,:3].flat[2:])
```

The input `X` is one light-on-dark 28 × 28 uint8 image. The output `p` is the predicted digit. The exact files use printable ASCII with two line feeds and no terminal newline. Only NumPy is imported. All code and weights count.

| Program | Weight characters | Total bytes | Train correct / 60,000 | Test correct / 10,000 |
|---|---:|---:|---:|---:|
| [Cranmer’s original](https://x.com/MilesCranmer/status/2137236204248764563) | 57 | 154 | 56,731 | 9,511 |
| [Folded first triple](entries/fold149.py) | 52 | 149 | 56,668 | 9,521 |
| [Solstice’s reference](../golf/entries/solstice147.py) | 54 | 147 | 56,687 | 9,526 |
| [Five dropped, retrained](entries/rivals146.py) | 49 | 146 | 56,361 | 9,442 |
| [Five dropped, original suffix](entries/naive146.py) | 49 | 146 | 45,551 | 7,683 |

The 149-byte entry is five bytes smaller than Cranmer’s and scores ten more hits on this benchmark. Its advantage over Cranmer is too small to draw a conclusion about new handwriting. It fixes 204 errors and loses 194 correct predictions. Relative to Solstice the two saved weight bytes cost four bytes of slicing syntax, so the full program grows by two bytes. Solstice still wins on both measures. No claim of a new record.

## Deriving the character

Let F₁, F₂, F₃ be the first three real numbers in the original 54-element vector. Let w(c) be the ten signed 64-bit powers of the character code c for exponents 11 through 20, divided by 2⁶³. This positive scaling preserves the winning digit. The first three characters of the Solstice key are space, u, space.

1. At zero spatial frequency the last two phases in this triple have equal real parts because cos(2π/3) = cos(4π/3). Hence **F₂ = F₃** for every image.
2. With two blank rows and columns on each boundary, **F₁ + F₂ + F₃ = 0**. The three phases cancel the second-derivative terms. What remains is proportional to the sum of the image times its horizontal minus vertical first difference. Opposite contributions from neighboring pixels cancel. At the borders the one-sided differences and endpoint weights can spoil this identity. The [direct expansion](../reduction/engine.py) implements the phases and endpoint weights.
3. Under that condition the three contributions combine into F₃ times **w(u) − w(space)**. We want a single printable character. A constant added to all ten digit scores cancels from every comparison. Subtract the mean of each candidate column, then compare Euclidean distances to the centered target. Among all 95 printable characters, u is closest at 0.11823. The runner-up h is at 1.09449. This calculation requires no images or labels.

### Exactly what changes, including at the border

Keeping just u on F₃ gives the following identity by step 1 alone. Here the scores are the ten numbers before argmin.

```text
old scores − new scores = (F₁ + F₃) × w(space)
w(space) = (1/256, 1/8, 0, 0, 0, 0, 0, 0, 0, 0)
```

Space has code 32 = 2⁵. The first two powers are 2⁵⁵ and 2⁶⁰. Every remaining exponent gives a multiple of 2⁶⁴, which becomes zero in the decoder. **Any changed prediction has to involve a 0 or a 1.** The second identity from the derivation failed above tolerance on 107 test images. The score formula still held on all 10,000. Only 15 predicted digits changed from Solstice, with four corrections and nine newly introduced errors.

## What happens at 146 bytes?

Dropping five leading characters pays for the four bytes in `[5:]` and saves one more. The first triple now has no representative. Keeping the remaining characters unchanged gets only 76.83%. The [new training method](train.py) raises it to 94.42% with exactly the same computation at prediction time. It recovered 1,759 net correct answers and missed 95% by 58.

We started from the two earlier 146-byte keys. A continuous logistic fit provides reference scores. At each optimization step, choose two plausible competing digits per training image and approximate the loss in those score differences. A temporary intercept allows one group of character changes to compensate for another. A series of discrete searches removes that freedom. Only proposals scored with the literal model, without any extra intercept, can enter the final file. Stage one used the first 50,000 images for fitting and the last 10,000 for comparisons. The second stage optimized on all 60,000. The replay runs the selected trajectory up to the two saved checkpoints. It skips the other exploratory runs.

The final 49-character key is a **strict local optimum for training hits under one-character changes**. We scanned all 49 × 94 = 4,606 substitutions, even allowing quote and backslash as hypothetical raw weights where Python could require escapes. Every change reduced the number correct. The closest competitor replaced S at position 47 with = and lost 24 hits. This is an empirical result for this fixed decoder and feature order. Coordinated changes or different algorithms remain possible.

## Verification

The [lock commit](https://github.com/WickedBlazer/Optimized-MNIST/commit/7c2022f) fixed all three programs before this round’s test runs. The standard test set was already used for earlier comparisons. No fitting used test labels. We ran each source file literally on every test image, then matched all predictions from an independent spatial evaluation. The largest absolute score-identity residual on train and test was below 9 × 10⁻¹⁴ in the [scaled feature units](../model.py).

[Counts and paired comparisons](results.json) · [All single-character changes, summary](scan.json) · [Prior work](../SOURCES.md)

Use Python 3.12 with the repository dependencies. The training and neighborhood checks also use g++ 14.2. The inference files require only 64-bit NumPy, tested with 2.3.5. From the repository root run the commands below. Omit the data preparation if the verified MNIST archive is already in place.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python get_data.py
python -m folding.fold
python -m folding.train
python -m folding.scan
python -m folding.benchmark
python -m unittest folding.test_fold
```

The selected training path reproduced the exact key here. Compiler and BLAS differences can affect the discrete search. The saved programs and the independent benchmark do not require retraining.
