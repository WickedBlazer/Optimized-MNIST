# Inside a 147-byte MNIST classifier

**[Start with the pictures](collective/atlas/README.md)** · [Download the offline guide](https://github.com/WickedBlazer/Optimized-MNIST/raw/refs/heads/main/collective/atlas/guide.html) · [Read the math](collective/atlas/MATH.md)

Move the same handwritten 3 two pixels left. The model now reads 7. Explore how three characters account for most of that change, then select any of the 54 weights and try a stroke in different places.

![The same handwritten 3 moves across fixed weights for pairs of ink pixels](collective/atlas/shift.png)

## Part VII · Can you read the letters from three pixels?

[Four-page note](collective/reading.pdf) · [Worked example](collective/GUIDE.md) · [Downloadable interactive guide](collective/reader.html) · [Both research questions and results](collective/README.md) · [Notebook](collective.ipynb) · [Offline stroke experiment](collective/experiment.html)

Move a three-pixel bar to 19 positions and record nine normalized score gaps to two decimals at each one. For both published classifiers those observations determine the entire score function. They still leave two ways to predict what happens if you erase the second weight. We give an integer proof, test physical edits on 50,000 additional QMNIST digits, and refit 190 strings to quantify what a third direction buys.

![One function, two outcomes when slot 2 is erased](collective/twins.png)

Run `bash reproduce-collective.sh check` to test the saved results and execute the notebook, or select [full reproduction](collective/README.md#reproduce).

## Part VI · What does the third character buy?

[Four-page note](redundancy/third.pdf) · [Worked example and proof](redundancy/README.md) · [Notebook](redundancy.ipynb) · [Two handwritten digits](redundancy/digits.png)

Three features add to zero on every image. Their weights still matter. The third letter changes two effective coefficients at once. We gave both versions three weight characters and refit one group at a time in Cranmer’s original program. Using three distinct directions beat repeating a direction in six of eight groups, with one tie and one reversal. These are training results with the surrounding weights fixed.

## Part V · Folding three measurements into one

[149-byte program](folding/entries/fold149.py) · [Derivation, training and tests](folding/README.md) · [146-byte experiment](folding/entries/rivals146.py)

Combining Solstice’s first three weights into one changes only two digit scores. The resulting program gets 95.21% with 52 weight characters and no new fitting. At 146 bytes, retraining raised accuracy from 76.83% to 94.42%. All 4,606 single-character changes to that fitted key decreased training accuracy.

## Part IV · 95.38% in 151 bytes

[Run the complete NumPy program](golf/entries/gamma151.py) · [Read the results and reproduction steps](golf/README.md) · [Check all seven entries](golf/results.json)

Raising pixel intensities to the power 0.8 before taking gradients gave seven additional correct test predictions with each of two published weight strings. With ajanraj’s key the program got 9,538 of 10,000 correct, three bytes shorter and 27 more correct than Cranmer’s original. The 146-byte attempt reached 93.98%.

## Part III · Faster predictions and smaller weight files

The [new experiment](reduction/README.md) folds 54 features into 43, then computes scores directly from neighboring pixels. Its 45-byte binary key preserves every MNIST prediction of the 147-byte program. After setup it ran about 12× faster here. A separately trained model scored 97.06% with 105 bytes of two-bit weights. Both require additional code. The shortest complete programs we tried fell below 95%.

[NumPy inference](reduction/__init__.py) · [Recorded accuracies](reduction/accuracy.json) · [Timings](reduction/timings.json) · [Replay training](reduction/train.py)

## Part II · One shape, ten predictions

Can one measurement make every label win while the first 52 features stay fixed? A continuous family of fitted, real-valued images does it. All ten examples round to one image. The same study checks all 3,983 original training 3s and 9s in the earlier audit split. Only one admits a winner change at a quarter gray level under the matched constraints. The accompanying note proves an exact precision bound for a scalar encoder on a specified family.

[Read the four-page note](switches.pdf) · [Try the offline explorer](explorer.html) · [See the figure](ten.png) · [Personal guide](pairs/GUIDE.pdf) · [Notebook](paired.ipynb) · [Reproduction and reviews](pairs/README.md)

Run **bash reproduce-pairs.sh** to reproduce Part II. The HTML explorer is self-contained. Download it and open it locally to interact.

## Part I · Why a 9 changes sides


A reproducible investigation of the 147-byte MNIST program in [@SolsticeEm73365’s reply](https://x.com/SolsticeEm73365/status/2137307196853739661) to [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563). The two final weight bytes select the strongest opposing slopes for digits 3 and 9 among the ten classes. A signed diagonal edge measurement explains how this feature responds to position. Its precision matters mainly when a class boundary lies nearby.

[Four-page note](note.pdf) · [Editable TeX](note.tex) · [Notebook](investigation.ipynb) · [Personal guide](GUIDE.pdf) · [Guide source](GUIDE.md) · [Graphic](two-moves.png) · [Draft thread](X-DRAFT.md) · [Review](REVIEW.md) · [Sources](SOURCES.md) · [Research log](STATE.md)

![Signed edge energy of MNIST threes and nines and response to translation](phase.png)

## Reproduce

Run from a writable copy of the project on Linux x86-64 with CPython 3.12, venv and pip. The script uses uv if installed. A CPU suffices. Allow a few minutes, around 2 GB of free disk and at least 4 GB of RAM. The first run requires HTTPS access to PyPI, files.pythonhosted.org and raw.githubusercontent.com. For the PDF, install TeX Live with pdfLaTeX, Latin Modern, microtype, fancyhdr, booktabs, amsmath, amssymb, xcolor, graphicx and hyperref. Without TeX the numerical and figure checks still run.

~~~bash
bash reproduce.sh
~~~

The command creates or reuses .venv-study, installs the hashed requirements.lock, checks dependencies, executes the notebook in that interpreter, updates its outputs and the result files, runs seven tests and compiles note.tex when pdfLaTeX is available. To edit the note in another TeX installation keep phase.pdf beside note.tex. To run the experiments interactively, open investigation.ipynb from the repository root with the prepared interpreter. The notebook calls the adjacent modules. To rerun a step manually, activate .venv-study and run the corresponding script. Setting OPENBLAS_NUM_THREADS=1 avoids unnecessary thread overhead.

## Data and protocol

- get_data.py downloads the four canonical MNIST IDX gzip files from [fgnt/mnist](https://github.com/fgnt/mnist), verifies SHA-256 digests and header dimensions, and builds data/mnist.npz. Offline users with the dependencies installed can supply the four files named in get_data.py under data/ and call the scripts directly. No MNIST archive is included.
- The 10,000 test images only reproduce the prior observations. The audit concerns the 60,000 canonical training images in their original order. Use indices 0 through 39,999 for development and 40,000 through 59,999 for audit. The shift pair was chosen during development. Commit bd5fab4 contains the audit lock in STATE.md. A ZIP contains the log but no Git history.
- The last 20,000 images were held back from our exploratory work. The published model may have seen all 60,000. The study makes no external generalization claim. Image-level intervals ignore dependencies among writers.
- The measurements and split are deterministic. Seed 1729 controls the randomized unit tests. Unit intensity is raw intensity divided by 255. Coordinates are zero-based with row increasing downward. Shifts are in row, column order. Signed 64-bit integer wraparound precedes float scaling. Feature numbers in prose start at 1. See the note for the positive common scale factors.
- Only the pasted brief was available. The separately mentioned RESEARCH.md, two-bytes.ipynb, check_seed.py and START.txt were absent. The checks in seed.py are an independent reproduction from the supplied text. Access to X, its video and the two fallback articles was restricted. See SOURCES.md for archived records, direct sources and limits.

## Code and machine-readable results

| Component | Purpose and output |
|---|---|
| seed.py | Literal per-image FFT, original and short classifiers, byte swap, direct triplet, AUC and empirical sign information. results/seed.json and results/ending_counts.csv. CSV rows and columns are characters 53 and 54 in increasing ASCII order 32 through 126. |
| model.py | Exact four-field score decoder, signed gradient surrogate, rigid shift and reflected-patch operators. H in Python denotes endpoint factors alone. H in the note is the diagonal matrix of the full spatial modulation. |
| study.py | Main experiment in results/development.json and results/audit.json. results/translations.csv contains all 45 audit displacements, angles in radians, predicted and measured AUC and mean gaps. Rows in the JSON split fields are half-open intervals. |
| precision.py | Strict winner intervals, contiguous scalar partition, witness against monotone recalibration and fixed encoders. results/books.json holds development thresholds and reconstructions. A missing bound in the conflict pair denotes an infinite endpoint. |
| diagnostics.py | Post-audit phase controls, boundary decomposition, example selection, directional slope counts and shift confusion counts in results/diagnostics.json. |
| shortcuts.py | Failed center approximation and block-pooling probes on development subsets in results/shortcuts.json. |
| figures.py | Main figure in vector and PNG formats and the social image. The latter uses a nonlinear brightness scale for legibility. The displayed scores use the original numerical arrays. |
| execute.py and test_study.py | Notebook execution, modular power check, full field versus FFT checks including nonzero borders, interior translations, exhaustive small partition comparisons, intervals, ties and numerical regression. |

The 54-byte parameter string is embedded in a 147-byte source program. The 1, 2 and 4 bit experiments replace **one intermediate scalar per image**. The residual terms and reconstruction tables stay available. Neither source length nor runtime cost is reduced by that experiment.

## Attribution

MNIST is by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The derived digit illustrations, including the recolored and shifted example, are shared under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See the [Keras dataset documentation](https://keras.io/api/datasets/mnist/) for the dataset license. The two programs are attributed above. No external publication or submission was made.
