# Draft reply to Miles Cranmer

1. I tried reading the weights in Solstice’s 147-byte MNIST classifier, built on Miles Cranmer’s program. A three-pixel bar in 19 positions was enough to recover its entire score function. Yet even seeing the scores on every image can’t tell you what deleting weight 2 will do.

2. The second and third image measurements are always equal. Swap their letters and all ten scores stay the same in exact arithmetic. Now zero slot 2. One spelling changes 7,728 predictions on 40,000 digits. The other changes 46.

3. Moving the bar separates Fourier frequencies. Each letter must fit nine score gaps. For both programs we allowed unknown positive byte intensities and errors up to 0.005 per normalized gap. Only two interchangeable pairs remain.

4. This assumes the feature code, power table and score units are known. A label-only observer gets much less. Proof, rounded observations and an interactive 9 → 7 experiment are here. https://github.com/WickedBlazer/Optimized-MNIST/tree/main/collective

---

Suggested attachment for the second post is [the handwritten 7](twins.png). Link [Cranmer’s original](https://x.com/MilesCranmer/status/2137236204248764563) and [Solstice’s reply](https://x.com/SolsticeEm73365/status/2137307196853739661). Credit [Philip Mocz’s phase analysis](https://github.com/pmocz/noether/blob/d6966dc1896ae3275ab79eaa540943e68287d632/examples/mnist/tiny_mnist.py). No claim of a new byte record.
