# What does the third character buy?

[Four-page note](third.pdf) · [Editable source](third.tex) · [Executed notebook](../redundancy.ipynb) · [Weight search](search.json) · [Eight comparisons](sweep.json) · [Two images](evidence.json) · [Plane certificate](geometry.json)

**A third measurement can carry zero new information about the image and still give a compressed model a useful way to store weights.** One particular 6 needs the first two slots. One particular 9 needs the third. The same three letters in [Cranmer’s program](https://x.com/MilesCranmer/status/2137236204248764563) get both right.

![Correct printable weight pairs for three possible deletions, 101, 0, 0 on a 6 and 0, 177, 67 on a 9.](digits.png)

## What the three numbers mean

Consider features 52, 53 and 54 in the original 57-character model, numbering from one. They are three views of a spatial pattern of strokes. One coordinate measures a cosine response and the other a sine response. The FFT projects these onto three directions 120° apart. [Philip Mocz’s Noether example](https://github.com/pmocz/noether/blob/d6966dc1896ae3275ab79eaa540943e68287d632/examples/mnist/tiny_mnist.py#L145-L160) gives the zero-sum identity. It also applies to the other eight odd-channel triples. At zero frequency the sine term vanishes.

Call these three numbers a, b, c. Given any two we can reconstruct the third, since a + b + c = 0. Each weight character chooses a vector of ten scores, one number for each digit. Call the vectors u, v, w. The score contribution becomes

~~~text
a u + b v + c w  =  a (u − w) + b (v − w).
~~~

In the actual key the three characters are `]Ho`. The letter o changes **both** effective weights. To see what this means, pretend for a moment that each vector contains just one number. If a = 4, b = 1 and c = −5, weights 8, 5 and 3 give a score of 22. We get the same score with weights 5 and 2 on a and b. Now imagine the only allowed weights were 8, 5 and 3. We can reconstruct −5 from the input, but we have no direct way to store the new coefficient 2. Cranmer faces this constraint simultaneously across ten digit scores.

For the actual 6, the measurements are −8.87, 11.04, −2.16 after rescaling. The other 54 characters favor 5 over 6 by 26.15 points. The original triple adds 16.39, 14.68 and 0.21 to the gap in favor of 6. The resulting +5.14 beats 5 and the full model also beats all eight other rivals. Retaining just the first and last measurements, **even the best possible pair of letters** still loses to 5 by 5.75. Keeping just the middle and last loses by at least 2.70. So the 6 needs the first two. That pair leaves the 9 losing to 7 by at least 3.11. The examples are deliberately selected training rows, with zero-based indices 8488 and 9346. Among original hits, a single-rival bound rules out at least 9, 33 and 49 rows respectively for the three deletions shown above.

## Is that just the extra weight?

Hold the budget at three printable weight choices. We can use the third character on the third direction, or repeat one of the two retained directions. Repeating is given every choice of signs, with no charge for specifying the layout.

![Range of a digit comparison for three different axes and one repeated axis. The hexagon has twice the minimum projection width of the parallelogram.](directions.png)

Pick two competing digits. Each dot shows a possible pair of coefficients for their score gap. Project the dots along the direction of an input. The distance between the extremes is the range of gaps obtainable by changing the letters. The figure uses a 5 versus 6 comparison, centered and normalized, and the same 3,600 sampled strings on each side. The outlines come from the exactly attainable extreme coefficients. The weak direction of the repeated layout has half the range. Three equally spaced axes maximize this worst-case range among all triples of unit axes. See the short proof on page 2.

**Prediction check.** We exhaustively optimized the edited group on the 60,000 MNIST training images, restoring the original model before each new group. Each side has three weight characters. Each row is a separate experiment. The counts cannot be added to predict a joint change.

| Features | All three phases | Two phases, one repeated | Difference |
|---|---:|---:|---:|
| 10–12 | 56,731 | 56,560 | +171 |
| 16–18 | 56,731 | 56,529 | +202 |
| 22–24 | 56,731 | 56,731 | 0 |
| 28–30 | 56,731 | 56,663 | +68 |
| 34–36 | 56,731 | 56,661 | +70 |
| 40–42 | 56,731 | 56,734 | −3 |
| 46–48 | 56,731 | 56,652 | +79 |
| 52–54 | 56,731 | 56,557 | +174 |

For 52–54, two unmodified slots with one character each peak at 56,353. Adding or subtracting one more character on a retained slot reaches 56,517. Allowing independent signs on all three terms gives the stronger 56,557 result. The best expression is `a (w("]") − w("o")) − b w("e")`. The original beats it by 174 net training hits.

Two exceptions help interpret the comparison. At 22, `Wxx` already gives exactly `a (w("W") − w("x"))`. The two x terms combine. At 40, the triple ends in a space. That character affects only the 0 and 1 scores. Moving this contribution from the third phase to the second gives three more correct answers. The geometry guarantees a range for one comparison at a time. Nine rivals compete for each correct digit.

## Five questions to expect

**Can we keep two features and regenerate the third?** Yes. Computing c = −a − b and retaining all three letters is exact in real arithmetic. The scalar activations are temporary. The letters are stored. You can also fold the weights once before inference, as in [Part III](../reduction/README.md).

**Could we just rotate the two inputs?** For the exact vector of score differences in `]Ho`, no. The output plane spanned by its two edges contains no nonzero printable column after subtracting common score offsets. A rotation leaves that plane unchanged. This holds in seven of the eight nonzero-frequency groups. The statement concerns the complete map on the two input coordinates. A different map can still predict the same labels on many images.

**How much does the alphabet matter?** There are 95² = 9,025 ordered column pairs on two fixed coordinates. With three letters there are 95³ − 95 + 1 = 857,281 different maps of digit score differences. All 95 constant triples give zero. Every nonzero ordered difference identifies its two endpoints, as the integer check in the tests confirms. A nonzero difference therefore pins down the shared endpoint, and the other difference fixes the last letter. These counts concern linear maps. The extra letter costs storage.

**Could a redesigned two-column dictionary work?** Yes. To reproduce every triangle plane with free linear mixing, the smallest fixed dictionary has 4,418 directions. Page 4 gives the proof and [geometry.py](geometry.py) verifies its incidence premise over the integers via reduction modulo 61. This is a family-wide bound for this form of decoder. It says nothing about the minimum length of one MNIST program.

**Did the redundancy cause 95% accuracy?** We established an advantage for six particular local fits, with a tie and a reversal elsewhere. The other 54 characters retain the context of the original solution. Full retraining, another feature basis, or rescaling the directions may change the comparison. No held-out improvement follows from this study.

## Reproduction

Run `bash reproduce-redundancy.sh` from the repository root. Use Linux x86-64, Python 3.12 with venv, g++ with C++17, and the [locked dependencies](../requirements.lock). Allow several minutes. The script uses [get_data.py](../get_data.py) to prepare and verify the standard MNIST archives. Only the training arrays enter this analysis. The first run needs package and dataset access unless these are cached. PDF rebuilding additionally uses pdfLaTeX and the TeX packages listed in the [root instructions](../README.md). Figure sampling uses seed 71. Search is deterministic.

- [search.py](search.py) and [grid.cpp](grid.cpp) bound each candidate’s errors by testing one rival per image with a conservative rounding allowance. The grid serves only to reject provably inferior candidates in exact arithmetic. Numerical runs add a further tolerance. Candidates capable of tying the incumbent are checked on unrounded ten-way scores. [The output](search.json) uses `correct_below` for a layout ruled out at the stated cutoff.
- [sweep.py](sweep.py) compares one three-phase layout with all 36 signed repetitions on each group. Its signed slot numbers are relative to the triple, starting at one. Three letters give 857,375 strings per layout including quote and backslash, which can require escaping in actual source. The cost here counts weight symbols only. [evidence.py](evidence.py) checks the two examples with NumPy’s literal FFT and independently verifies the winning keys using all three original coordinates.
- [Tests](test_redundancy.py) compare the pruning algorithm with brute force on small tables for all 40 layouts, and verify the measurements, ranks, plane intersections, formulas and recorded counts. [Figures](figures.py) use the underlying training images. MNIST by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. Adapted digit graphic under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- [Prior work](../SOURCES.md) includes [paul-tian’s basis experiment](https://github.com/paul-tian/mnist-154/tree/b915b1af269b2d21a078763866fa603d7c5f8489/experiments/basis46), which already highlights folded columns outside the printable set. Our questions concern the joint geometry of two differences and what happens at equal weight length. We make no priority claim.
