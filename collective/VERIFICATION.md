# Verification of the complete investigation

## What was frozen

1. [926504d](https://github.com/WickedBlazer/Optimized-MNIST/commit/926504d) fixes the layout forecasts before the 190 joint searches. The primary comparison uses the mean of the ten matched fits in each layout. The [design](layout/PLAN.md) documents earlier development choices.
2. [018095a](https://github.com/WickedBlazer/Optimized-MNIST/commit/018095a) records the masked strings and substantive intervention procedures. See also the [whole-key protocol](PROTOCOL.md) and [stroke protocol](strokes/LOCK.md). Secondary controls followed. The [three-hit training exception](layout/LOCAL_PLAN.md) was a separate late check, committed at [b55590f](https://github.com/WickedBlazer/Optimized-MNIST/commit/b55590f).
3. [e0b791a](https://github.com/WickedBlazer/Optimized-MNIST/commit/e0b791a) fixes the 190 fitted strings and 570 independent training replays. We extracted that commit for the first external scoring. No additional QMNIST labels or images were inspected before the lock. Compressed archives had been downloaded and verified by checksum. The 10,000 overlapping QMNIST rows were skipped.
4. [9f149b7](https://github.com/WickedBlazer/Optimized-MNIST/commit/9f149b7) contains the outcomes, notebook and replication command. The post-scoring report adds descriptive breakdowns by type of pair, calibration, explanatory text and arithmetic consistency tests. It does not change the predictions.

## How we tested it

We used local CPU on Linux with 64-bit NumPy, one BLAS thread per process, Python 3.12 and [locked requirements](../requirements.lock). The large refits, development replay and audits were run in separate fresh archive extractions so the work could proceed concurrently. We ran the constituent stages of the full reproduction that way. A subsequent end-to-end `check` run used another fresh archive and environment with copies of the verified data files.

| Check | Outcome |
|---|---|
| Two independent 190-fit searches | All fields in all 190 records identical except elapsed setup and fit times. Initial strings, intermediate strings, final strings, hit trajectories and losses all agreed. |
| Direct training replay with literal FFT and scalar wrapped powers | All 570 counts agreed on 50,000 training rows. Maximum loss discrepancy $3.33\times10^{-16}$, [digest and record](layout_fit/checks.json). |
| Deployment | Three source renderings for each key compiled and ran on 20 training and five synthetic images. All 570 matched the expected winners. Full external counts used the common vectorized computation. |
| Development and proof reruns | 36 regenerated JSON records, one fitted array archive and the original offline eraser demo matched byte for byte. The compact size table and independent review calculations also agreed. |
| Layout audit | Both sets of 171 signed errors, ranks and reversal classifications checked. The notebook independently recalculated every final fit’s QMNIST miss count using raw features. |
| Inverse problem | Independent scalar and vector checks. Separate exclusion tests for competing intensity levels and the known-level alphabet. Replaying the actual rounded table recovers exactly the four spellings per published key. |
| Stroke study | Compared the exact maps with an inverse FFT on clean and edited inputs and separate border cases. The offline eraser was checked at 594 settings. The selected example is labeled as such. |
| Fresh `bash reproduce-collective.sh check` | 70 tests passed. All 27 notebook cells executed with matching displayed text and figures. The three audit reports matched and pdfLaTeX produced four pages. 37 earlier tests passed separately. |

The notebook can split printed text into different stream messages from one run to the next. The display comparison concatenates those messages for each cell. Solver trajectories may change on a different platform. The rounded-gap and rank arguments use checked integer bounds, while compilation and agreement checks on floating-point implementations are empirical.

See [independent criticism](review/REVIEW.md) and [layout criticisms](layout/REVIEW.md). The most important empirical limits are the dependence between artificial same-label mixtures, the distinction between motion and a model of the writing process, weak transfer of frozen maps outside the Fourier family, and uncertainty about the ranking of individual rotations. The strongest mathematical limitation is the fixed, known dictionary and feature map. An arbitrary classifier is outside the problem we solved.
