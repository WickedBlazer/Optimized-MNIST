# A 151-byte MNIST classifier at 95.38%

This [complete Python file](entries/gamma151.py) scored **9,538 out of 10,000** on standard MNIST. It is three bytes shorter than [Miles Cranmer’s 154-byte program](https://x.com/MilesCranmer/status/2137236204248764563) and classified 27 more examples correctly. It costs four extra bytes compared with [Solstice’s 147-byte program](https://x.com/SolsticeEm73365/status/2137307196853739661).

```python
from numpy import*
d=gradient
p=argmin([*b" u@(:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"]**c_[11:21]@fft.irfftn(X*d(d(X**.8))).T[:3,:3].flat)
```

Supply a single 28 × 28 uint8 image as `X`. The predicted digit ends up in `p`. The space before `u@` matters. Each [entry](entries/) uses printable ASCII and two line feeds with no terminal newline. The count includes the NumPy import, assignments, weight string and prediction logic. There is no external model file. Checked with Python 3.12.14 and NumPy 2.3.5 on 64-bit Linux.

## Where the four bytes go

The entry starts with [ajanraj’s printable 147-byte variant](https://github.com/ajanraj/mnist/tree/4ff0f25e05d4c2d169a9d69134235d017bfe0a93). Its third weight character is `@`. Its code point is 64, so every power from 11 to 20 is divisible by 2⁶⁴. In NumPy’s 64-bit arithmetic that column contributes zero. A single-character search here recovered the same edit.

The change in this round is `X*d(d(X**.8))`. It keeps the outer pixel weighting intact and changes how the gradients see the image. A pixel one quarter as intense as the brightest pixel becomes about one third as intense **inside the gradients**. This gives faint ink more influence relative to solid ink there. Scaling the whole image by a positive factor multiplies scores by that factor to the power 1.8, preserving the winner in real arithmetic.

| Weight string | Original gradients | With `X**.8` inside | Net correct |
|---|---:|---:|---:|
| Solstice | [95.26%](entries/solstice147.py) | [95.33%](entries/control151.py) | +7 |
| ajanraj | [95.31%](entries/ajanraj147.py) | [95.38%](entries/gamma151.py) | +7 |

With the ajanraj key the change fixed 22 mistakes and introduced 15. Versus Cranmer it fixed 211 and introduced 184. These are small benchmark differences. An exact two-sided paired sign test gives p ≈ 0.19 versus Cranmer and p ≈ 0.32 versus ajanraj. These comparisons do not establish a reliable advantage on new samples. No claim of a size record or priority.

## Could we get below 147?

| Program | Source bytes | Correct on 60,000 train | Correct on 10,000 test |
|---|---:|---:|---:|
| [Paired substitution](entries/pair146.py) | 146 | 55,936 | 9,398 |
| [Solstice](entries/solstice147.py) | 147 | 56,687 | 9,526 |
| [Three substitutions](entries/triple147.py) | 147 | 56,704 | 9,528 |
| [ajanraj](entries/ajanraj147.py) | 147 | 56,703 | 9,531 |
| [Solstice key with gamma](entries/control151.py) | 151 | 56,745 | 9,533 |
| [ajanraj key with gamma](entries/gamma151.py) | 151 | 56,749 | 9,538 |
| [Cranmer](entries/cranmer154.py) | 154 | 56,731 | 9,511 |

We did not reach 95% below 147 bytes. The three-character edit won by one training image over ajanraj and trailed it by three test images. It uses the same measurement order as Solstice and changes positions 1, 3 and 52 counting from one. The 146-byte candidate replaces a repeated pair in [our earlier 146-byte program](../reduction/entries/bytes146.py), improving its test count by ten. That version drops five measurements and spends four bytes on a slice.

This is where feature redundancy meets the cost of the decoder. A zero-sum triple lets us subtract weight columns when we drop one feature. The resulting ten numbers need not be obtainable from any one printable character. The [previous experiment](../reduction/README.md) used an external decoder to take advantage of the exact identities.

Other unsuccessful searches included one-digit exponent starts, replacing powers with remainders, FFT variants, selecting different frequency blocks, and a beam search for character assignments. The shorter exponent changes the meaning of every weight byte. The ordinary complex FFT also changes the horizontal period from 54 to 28. No exhaustive lower bound follows from the attempts here.

## Audit and reproduction

The earlier studies already used the public test split. All fitting and selection in this round used training images only. We repeatedly compared results on the last 10,000 training rows and used all 60,000 for final comparisons. The reused keys also have prior search histories. The [candidate lock](../STATE.md) at commit `be8168a` precedes test evaluation of this round. The table includes all four frozen candidates and all three references.

From the repository root, with the versions in [requirements.txt](../requirements.txt), run the following commands.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python get_data.py
python -m golf.search
python -m golf.benchmark
python -m golf.verify
python -m unittest golf.test_golf
```

* [Search](search.py) replays the final training comparisons. It checks 93 paired edits, 810 combinations of nearby symbols and a one-decimal grid of powers on both input keys. Earlier screening used additional powers, interpolated features and smoothed margin objectives. The replay starts from the earlier key files and omits the exploratory stochastic searches. [Training sweep](sweep.json)
* [Benchmark](benchmark.py) compiles each checked source once, executes it with a fresh namespace for each raw test image, and records the SHA-256 of the source and of the 10,000 predicted digits as uint8. [Test results and paired counts](results.json)
* [Verification](verify.py) evaluates the same scores from spatial coefficients without the Fourier transform. All seven prediction hashes matched. [Training counts](train_counts.json)
