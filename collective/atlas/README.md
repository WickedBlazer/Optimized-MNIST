# How a 3 becomes a 7

[Download the interactive guide](https://github.com/WickedBlazer/Optimized-MNIST/raw/refs/heads/main/collective/atlas/guide.html) and open it in a browser. Everything runs locally. [Two-pixel shift](shift.pdf) · [One letter on two digits](poster.pdf) · [Math behind the pictures](MATH.md)

![One fixed pattern weights pairs of neighboring ink pixels. Moving a 3 two pixels left changes the model’s answer to 7.](shift.png)

Look at the left end of the bottom curve. It moves deeper into the green region. For this particular pattern, horizontal pairs of dark pixels there help 7. Those same pairs in the red region help 3. The entire drawing moves across the pattern. This one calculation accounts for 10.64 points of the 23.64-point swing in the comparison.

## Which letters matter?

In [Solstice’s 147-byte version](https://x.com/SolsticeEm73365/status/2137307196853739661) of [Miles Cranmer’s program](https://x.com/MilesCranmer/status/2137236204248764563), a slot determines **what to measure**. The letter in that slot determines **how much each digit pays** for a unit of the measurement. Add up the costs and take the lowest.

The three letters `&zw` in slots 37–39 jointly set the strength of the illustrated pattern and two others. They favor **3 in both pictures**. Their support falls from 61.41 to 43.78 points. That drop alone is enough for 7 to win. The table uses all ten digits to identify the winner, and reports one pairwise comparison in common scaled units.

| Where the measurements come from | Lead of 7 over 3 | Model’s answer |
|---|---:|---:|
| Original 3 | −16.19 | 3 |
| Move only the three readings used by `&zw` | +1.45 | 7 |
| Move the other 51, holding `&zw` fixed | −10.19 | 3 |
| Move the whole drawing | +7.45 | 7 |

The middle rows mix measurements internally. They need not correspond to real images. Only this triple out of the 18 consecutive, disjoint triples flips the answer by itself. No individual reading does. Some other combinations work too. For example, substituting just slots 38 and 39 also suffices. On the shifted drawing the runner-up is 2.

This is a selected case. Among the first 40,000 MNIST training examples, 3,325 threes have two blank border layers both before and after this shift. Of the 3,134 the model initially got right, 49 became sevens. Among those 49, moving only this triple gives 7 in 36 cases and freezing this triple preserves 3 in 39 cases. Both happen in 31 cases. These descriptive counts include the example and use no held-out images.

## Try the same stroke in different places

In the guide, scroll to **Where does a tiny stroke count most?** Compare `u`, `&zw` and **All 54**. Each pixel in those four maps is an actual score comparison for a separate image containing one three-pixel stroke. In the `u` view the colors change with orientation and stay constant across positions. With `&zw` the same stroke can switch sides as you slide it horizontally. The whole key combines several patterns. Interactions between nearby ink pixels prevent us from simply adding up isolated strokes to explain a whole digit.

![The letter u gives nearly the same advantage to 7 on a real 7 and a real 3. It changes the winner only on the first.](poster.png)

The slots for `u` and the following space always have identical readings. You could calculate them once and multiply by the sum of two weight vectors. That sum may have no one-character spelling. The last triple `Sv~` has a different redundancy. Its three readings sum to zero, so it needs only two measurements, multiplied by **differences** of the original weight vectors. See [the derivation](MATH.md) and [what this buys under a byte budget](../../redundancy/README.md).

## Reproduce

With the repository dependencies, Node.js and `data/mnist.npz` in place, run from the repository root.

```sh
python -m collective.atlas.build
python -m collective.atlas.shift
python -m collective.atlas.poster
```

The builder checks the JavaScript calculation against the literal inverse FFT on the two handwritten examples, both shifts, 20 random blank-rim inputs and all 1,936 isolated strokes. It checks all ten class costs, each single-character replacement by `@`, the two hybrids and the cohort counts. For an optional browser check with Playwright installed, run `CHROMIUM=/usr/bin/chromium node collective/atlas/ui-check.cjs` or omit the variable to use Playwright’s bundled Chromium.

MNIST training rows 5531 and 16871 are numbered from zero. Digit images by Y. LeCun, C. Cortes and C. J. C. Burges. Adaptations under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See also [the source record](../../SOURCES.md) and [Philip Mocz’s phase analysis](https://github.com/pmocz/noether/blob/d6966dc1896ae3275ab79eaa540943e68287d632/examples/mnist/tiny_mnist.py).
