# What a string of 54 letters knows about handwriting

**[Start with a moving 3](atlas/README.md)** · [Download the guide to all 54 letters](https://github.com/WickedBlazer/Optimized-MNIST/raw/refs/heads/main/collective/atlas/guide.html) · [Exact formulas](atlas/MATH.md)

The easiest way to see what the letters mean is to **move the same stroke**. Moving it changes several Fourier measurements at once. A classifier can use three letters to set two coefficients, give useful information zero weight, or let a shift in one measurement cancel a shift in another. Which of these is happening can be tested.

[Four-page note](reading.pdf) · [Source](reading.tex) · [Offline illustrated guide](reader.html) · [Guide text](GUIDE.md) · [Executed notebook](../collective.ipynb) · [Interactive 9](experiment.html) · [Draft reply](POST.md)

We started from [Miles Cranmer’s 154-byte program](https://x.com/MilesCranmer/status/2137236204248764563), [Solstice’s 147-byte variant](https://x.com/SolsticeEm73365/status/2137307196853739661) and [Mocz’s phase analysis](https://github.com/pmocz/noether/blob/d6966dc1896ae3275ab79eaa540943e68287d632/examples/mnist/tiny_mnist.py). This round tackles [how to test an explanation](https://github.com/WickedBlazer/Optimized-MNIST/issues/1) and [how to forecast the value of a repeated coordinate](https://github.com/WickedBlazer/Optimized-MNIST/issues/2).

## Can you infer what an individual letter does?

![One stroke translated to 19 locations and the score differences it produces](responses.png)

Hide the string. Give the model a three-pixel bar on a black background at 19 known positions. Observe nine score gaps per position, each rounded to two decimal places. For **both published classifiers**, the only compatible strings give exactly the same ten scores on every image. They even agree on the bar's two unknown positive byte intensities. We assume the architecture, signed power table, 95 printable characters and fixed score units are known.

Now erase weight 2. Two spellings of that identical function give different results. On Solstice, one edit changes 7,728 of 40,000 winners. The other changes 46. Slots 2 and 3 always have identical input, so the original scores reveal the sum of their weights. A slot-specific edit depends on the individual summands. There is one more such pair at 5 and 6. Knowing the source resolves these swaps. If we study the effect of removing **both** slots, the ambiguity disappears.

The surprise is how much we can recover. The [integer calculation](latent/calibration/README.md) tests **every** alternate spelling and positive byte-level pair by exclusion, including arbitrary errors up to 0.005 per gap. It overcomes the first decoder's failure at two decimal places by resolving one frequency at a time. A single space-to-backtick change in Solstice shows the worst-case guarantee cannot extend to 0.006858. These are statements about ideal scores after integer wraparound. [A deliberate near-tie](latent/inverse/roundoff.py) exposes the numerical limit of the exact swap identity.

| Different observation | What it determines |
|---|---|
| [One exact digit-1 minus digit-0 gap per bar](latent/inverse/BAR_SCALAR.md) | Both published and ten refitted functions, also allowing unknown positive real intensities |
| [19 winning labels on the bars](latent/inverse/README.md) | Even given Solstice’s other 52 letters, 91 candidate pairs survive at slots 23–24 |
| [Three specially chosen handwritten digits](labels/README.md) | Their winners identify **ff** if all 52 other letters are fixed. Hide the neighbor too and 61 triples survive |
| [Nine nearby shifts of one image](latent/README.md) | Enough to predict other interior shifts in Solstice. Cranmer has a hidden direction tied to two **&** characters |
| [Exact symbolic scores](symbolic/README.md) | Stronger conclusions at a very high precision cost |

Counts of observations and numbers of stored bits answer different questions. The rounded score table itself is much larger than the string.

## Which measurements cause which decisions?

![Erasing a stroke and removing a signal can produce the same winning label for different reasons](strokes/nine.png)

The contrast in Solstice’s **v~** best ranks true 6s against 9s (AUC 0.99966). Its largest slope difference is between 3 and 9. Yet among the 1,809 winner changes when we set it to zero, the most common was 9 → 7 (608), with only 68 between 3 and 9. The steepest favorable movement alone gets 182 new winners right. Knowing the initial gaps and taking the first rival to pass the original winner gets 1,771. In the other 38 a later rival overtakes it. The **ff** contrast ranks 1 against 3 at AUC 0.95967 and has exactly zero direct effect. Removing the whole shared component of its triple changes 739 decisions.

We erased the same square on every image. Of 4,504 correctly recognized 9s, 2,233 became 7s. Among those switches, transferring only the induced change in the last contrast reproduced 49. Holding the contrast fixed preserved 1,633 switches. In 98 the induced contrast change actually favored 9. The figure was chosen to illustrate that rare case. [Download the offline experiment](experiment.html) and open it in a browser to vary the cut.

For a different test, rotate a 5 × 5 pixel patch chosen from the unedited image. Among 9,042 changes of winner, ink, edge energy and interactions across the boundary predict 1,368 replacement digits. Adding just two orientation statistics gives **7,833**. The fuller spatial calculation gives 8,462 and 496 false alarms. These forecasts use the model weights and original scores. Holding Solstice's maps fixed predicts only 51.0% of Cranmer's switches. On a separate pixel ReLU network they predict 35.1%, compared to 84.8% for that network’s own gradient. The explanations are model-specific. We have no human labels for edited images.

[Interventions and transfer](strokes/RESULTS.md) · [Exact spatial maps and approximations](strokes/README.md) · [All contrasts](RESULTS.md) · [Controls](strokes/LOCK.md)

## Why do distant parts of the string cooperate?

The exact redundancy within a triple holds for any image. A second kind of structure comes from handwriting. Two measurements of a changing stroke can rise and fall together. If their contributions to the correct digit's lead have opposite signs, the lead can be stable even when the measurements vary substantially.

![Real and mixed digits reverse which training objective works, and the Gaussian prediction ranks the 255 cuts](mix.png)

We fitted 54-letter strings using just the class means and covariances. We then zeroed all covariances between frequencies and trained a second set from scratch with the same budget and seeds. In each of ten matched comparisons **the order reversed** when the test distribution changed.

| Training statistics | Real digits | Frequencies independently shuffled within each digit class |
|---|---:|---:|
| Full covariance | **91.74%** | 86.21% |
| Only within-frequency covariance | 85.45% | **96.37%** |

The intact advantage is 6.30 percentage points, with a paired interval of [5.59, 7.01] over seeds and [5.86, 6.74] over writers. The reversal also occurs with unrestricted real weights. The shuffles require the actual labels and can make classification easier. They preserve each frequency's entire within-class distribution while destroying cross-frequency structure, including higher moments. These are artificial internal states.

**A harder forecast.** For two donors of the same digit, split the frequency groups between them. On the assumption of independent draws the change in margin variance is exactly minus twice the sum of the covariances cut by the partition. A Gaussian approximation converts each changed variance to an expected number of rivals ahead of the truth. Its predicted ranking of harm on the separate sample correlates **0.986 and 0.991** with observations across all 255 and 511 partitions of Solstice and Cranmer. Group size alone gives 0.378 and 0.275. These are descriptive Spearman correlations across overlapping interventions. Accuracy gives lower correlations, 0.927 and 0.944.

**A compact explanation.** One signed interaction per frequency pair, 36 or 45 numbers, nearly matches those rankings. Six principal directions per digit plus restored within-block variances also work well. Neither result turns the original classifier into a six-number model. On real opposite shears the full-covariance strings show 0.555 times the score variation of independent signs across frequencies. Strings trained without the cross terms give 1.671 times. Width changes show that the same cancellation need not occur.

**Where do the correlations come from?** Small smooth displacements at opposite edges of a stroke give opposite intensity changes. With measured means and within-frequency covariances, a motion model built on three examples per digit reached 88.71%. Using the wrong digit's prototypes still reached 87.89%. Most of the motion improvement survives reassignment. Our prediction of a matched-prototype advantage in shear cancellation failed to separate from zero. The sign controls on [development data](generative/signs.md) support signed motion as one useful source. They do not identify a unique handwriting process.

[Equations and masked-letter results](MOMENTS.md) · [Summary tables](RESULTS.md) · [Motion controls](generative/README.md) · [Normalization controls](generative/TANGENT.md)

## Is the third letter worth keeping?

The 54 measurements span 43 directions, or 42 with a blank two-pixel border. Cranmer's 57 span 46 or 45. If three inputs are $a,b,-a-b$, the readout needs $w_1-w_3$ and $w_2-w_3$. Both differences are available from the three letters but may be unavailable as single printable columns. Three axes can realize a different set of maps even if a third independent input would be redundant.

We changed the eight nonconstant odd triples simultaneously in Cranmer's layout. We refitted all 57 letters from scratch with 10 paired seeds for each of 19 designs. All use an equal 276-byte implementation and have executable shorter versions. The [forecast lock](https://github.com/WickedBlazer/Optimized-MNIST/commit/926504d7339e7511bab603d8df76fb17b6708e59) predates the fits and the [fit lock](https://github.com/WickedBlazer/Optimized-MNIST/commit/e0b791a) predates external scoring.

![Mean external error versus forecast and executable source cost](layout/cost.png)

* The seven triangles average **7.151% error** and the twelve repeated-axis layouts **7.514%**. The 0.363-point advantage has a paired seed-and-writer resampling range of [0.296, 0.431]. At matched angles the advantage is 0.351 points at 0° and 0.264 at 30°. The smallest rendered program is the ordinary 154-byte layout. We found no convincing advantage for a particular rotation.
* The margin model beats distortion on the specified all-layout rank score, 0.835 against 0.723. The paired difference ranges from −0.002 to +0.191 under resampling. It wins 10 of 11 contested comparisons across families and **loses 5 of 9 inside families**. Width alone orders 82/84 cross-family pairs and ties every within-family pair. The evidence for finer prediction is weak. Average absolute error of the margin forecast is 0.135 points externally, but 0.782 on validation, where it overpredicts all 19 errors.
* The [old 40–42 reversal](layout/LOCAL.md) fails to transfer. Moving a space to a repeated axis gained three correct training answers but lost three externally, with only ten changed predictions. Slots 28–30 went the other way, losing 68 training hits and gaining 15 externally. Both external intervals include zero. Slots 22–24 tie exactly on both samples, as the algebra predicts.

[All forecasts, prices and reversals](layout/RESULTS.md) · [Program source](layout/programs.json) · [Derivation](layout/MODEL.md) · [Exact overlap](layout/OVERLAP.md) · [Fitting](layout_fit/README.md) · [Design review](layout/REVIEW.md)

## Evidence and limits

Unless marked as training, development or validation, the empirical comparisons above use the **50,000 additional QMNIST images** from 488 writers. The two samples share an underlying digit collection. We used MNIST training rows 0–39,999 for development, 40,000–59,999 to reproduce issue 1, and 50,000–59,999 for checks on the 54-letter experiments. The separate 57-letter layout study fits on 0–49,999 and uses labels on 50,000–59,999 for forecasting and validation. The published programs may have seen MNIST training rows. No standard test images were used to evaluate this round. All indices start at zero for images and one for letters.

The [protocol](PROTOCOL.md) distinguishes pilots, predictions and secondary studies. Uncertainty intervals are descriptive and conditional. The 19 layouts are fixed choices, and a finite search conflates expressive power with ease of optimization. The 190 jointly fitted keys address a different question from matching a byte-golf record.

**Assessment — suitable for a short technical article.** The strongest objection is that a finite known dictionary and engineered probes make model identification much easier than explaining an unknown visual system. The result worth defending is the precise line between recovering the function and predicting interventions on the implementation. The signed covariance tests then explain one way the letters cooperate on real data. They leave open why these particular strings were found, whether better rotations exist, and whether the same principles apply beyond this family. We make no priority claim.

[Earlier work and sources](../SOURCES.md) · [Independent review](review/REVIEW.md) · [Run verification](VERIFICATION.md) · [Investigation log](../STATE.md)

## Reproduce

Use Linux x86-64, Python 3.12 with venv, g++ with C++17 and pdfLaTeX with the [root prerequisites](../README.md). From the repository root run

~~~sh
bash reproduce-collective.sh refit
~~~

Download [reader.html](reader.html) and open it locally to read the illustrated guide and try the eraser offline. Rebuild this optional companion with `python -m collective.reader` and Pandoc 3.

The script installs [pinned dependencies](../requirements.lock) in a dedicated environment, verifies the dataset archives, fits from scratch, scores all models, regenerates reports, tests, executes the notebook and rebuilds the paper. Allow several hours on a CPU. Run in a clean copy as generated outputs are replaced. Optimizer paths and floating-point ties can vary by hardware and libraries.

* `bash reproduce-collective.sh audit` skips training and uses the frozen keys. This is the default.
* `bash reproduce-collective.sh check` uses all saved large-run results and runs tests, figures, the notebook and paper. The notebook independently recomputes all 190 external final error counts.
* For offline use, install dependencies, provide the four MNIST and two QMNIST gzip files under `data/` and run the modules in [script order](../reproduce-collective.sh). All input filenames and SHA-256 digests are in [get_data.py](../get_data.py) and [data.py](data.py). No paid services or remote compute are required.
