# Pixel interventions in the 147-byte MNIST classifier

[Second note](../switches.pdf) · [TeX](../switches.tex) · [Executed notebook](../paired.ipynb) · [Offline explorer](../explorer.html) · [Five-page guide](GUIDE.pdf) · [Guide source](GUIDE.md) · [Main graphic](../ten.png) · [Counterexamples](../pairs.png) · [Draft thread](X-DRAFT.md)

## What to read first

Open the downloaded HTML file in a browser. It contains four experiments, all data embedded and no network requests. In **Ten labels**, use the slider to move along the proved family. The slider evaluates the exact score law with floating arithmetic. Each numbered button also displays an FFT check on actual fitted pixels. The signed image shows the difference between the measured 9 and 3 settings at fixed magnification. The canvases use a false-color intensity scale.

In **Handwriting**, try one keyboard step below the maximum amplitude. The near-boundary switch disappears. Rounding both endpoints always returns the original image. In **All 45 switches**, compare the backgrounds and the identical difference map. In **Missing holes**, change any subset of slots. An independent connected-component check verifies both adjacency conventions. The displayed class is the mathematical prediction for the synthetic family.

## Reproduction

Use the same environment and network prerequisites as the [first study](../README.md). Run from the repository root in a writable directory.

~~~bash
bash reproduce-pairs.sh
~~~

This creates or reuses a Python 3.12 environment, installs the hash-pinned dependencies, downloads and verifies MNIST, executes the notebook, regenerates every experiment and graphic, runs eight tests and builds the four-page note if pdfLaTeX is available. Run without Python optimization so assertions remain enabled. Set PAIR_WORKERS to control the number of independent CPU workers for the handwriting sweep, default 3. The notebook calls Python modules from the checkout. Launch it from the repository root for interactive use. The fixed discovery witnesses are supplied as plain decimal and integer tables. Search also runs in the notebook, so numerical solver variation can be distinguished from failure to verify a given witness.

To rebuild the optional personal guide, run **bash pairs/make-guide.sh** with Pandoc and pdfLaTeX installed after generating the figures. Keep **pairs/dial.pdf** with the paper and **pairs/chord.pdf** with the guide. The original notebook has a separate command, **bash reproduce.sh**. The studies use the same pinned dependencies. Deterministic experiments use no sampling. The extra random-boundary regression test uses seed 5736.

## Evidence map

All data files below are under [results/pairs](../results/pairs/). Array indices and row numbers start at zero, feature numbers in the text start at one. The **ideal** model uses real arithmetic after the specified signed 64-bit power expansion. Literal NumPy checks independently measure discrepancies. Do not infer exact equality of the finite arrays from the existence proof.

| Module | Input or output | What is checked |
|---|---|---|
| [dial.py](dial.py) | [center.json](center.json), dial.json, dial.npz | A decimal fitted center in row-major order on the support of train 8709, scaled by $10^{12}$. Right-inverse bounds, contraction, unchanging sign, exact precision constants, 10 approximate raw images ordered by increasing $T$, and the original image. |
| [exact.py](exact.py) | No input table required | A cosine table with error below $10^{-30}$ via Machin and Taylor, Python integer powers, compact interior stencils, score and gradient bounds. |
| [switch.py](switch.py) | [backgrounds.json](backgrounds.json), switches.json | Key digits are higher-$T$ then lower-$T$ winners. Each value lists 35 isolated intensities in row-major order. All 90 integer endpoints, sign, margin and interpolation checks. |
| [topology.py](topology.py) | topology.json | All 256 binary arrays. Integer derivative tensors cancel at the retained frequencies. A one-sided score enclosure certifies label 9 at the common vector. |
| [radius.py](radius.py) | radius.json, radius.npz | Training 5736. A corrected feasible witness and two dual bounds. The denominator in the archive scales the stored displacement, right inverse and duals. |
| [handwriting.py](handwriting.py) | handwriting.json, edits.csv | Three records per image in original order. Minus and plus are winners. Leak is the largest absolute difference across the first 52 outputs. Rounded columns give the same quantities after conventional 8-bit rounding. |
| [population.py](population.py) | population.json | All nine competitors per image. The file lists each case requiring a tighter bound. A negative lower bound is inconclusive. A separate verified witness establishes an exception. The witness sign convention can reverse the CSV order. |
| [exhibit.py](exhibit.py) | exhibit.html template | Two vector figures, two social graphics and the offline explorer. |
| [test_pairs.py](test_pairs.py) | Eight tests | Literal FFT comparisons, direct replay of the saved proof, audit counts, integer switches and an independent Euler characteristic calculation. |

**Scale conversion.** In the note and the proof routines we use raw intensity and $4\cdot9072$ times the selected FFT. Divide by $4\sqrt3\cdot255^2$ for the first study's unit-ink scale. The CSV and the real-digit FFT portions of radius.json use that unit scale, except amplitude and radius are raw gray levels. The T values and gaps in switches.json use the first study's FFT multiplier on raw pixels, so divide by $255^2$ for unit ink. In dial.json, T_mid and T_span are in unit-ink scale. All proof and precision bounds use the raw proof scale. Slope values agree across scales.

## What was chosen and what was held out

The second study reuses the first study's training split. The earlier audit is not independent confirmation. No new test-set evaluation was performed. The published weights may have seen all training images. See the [log](../STATE.md) for the prospective follow-up before applying symmetric edits to the 3,983 later training cases. The exact post-audit exclusions, the relaxed constraints, alphabet theorem and constructed examples are exploratory.

For the ten-label example we screened 24 development 3s or 9s with two blank border layers and small ten-class score spread divided by the pixel Euclidean norm, plus 5736. Thirteen numerical fits reached maximum absolute score differences below $10^{-8}$ in unit scale. We chose 8709 after considering appearance and numerical conditioning. One may repeat the shortlist in the notebook. The verifier depends only on the fitted center and the original image. For the selected 3/9 switch, rank all 8,097 development 3s and 9s by distance to a joint winning tie, measured by the worse of their two scores minus the lowest overall. Image 5736 ranks first. These deliberately selected examples serve existence claims.

## Reviews and attribution

- [Continuous family and coding proof](DIAL-REVIEW.md)
- [Integer switch derivation](REVIEW.md)
- [Selected margin and correction](RADIUS-REVIEW.md)
- [Exhaustive quarter-level test](POP-REVIEW.md)
- [Precedents and scope](SOURCES.md) and [original program sources](../SOURCES.md)

MNIST by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. Derived illustrations and digit samples under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The two programs are credited to [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563) and [@SolsticeEm73365](https://x.com/SolsticeEm73365/status/2137307196853739661). All drafts remain local.
