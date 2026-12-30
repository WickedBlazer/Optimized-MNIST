# Joint training on the 19 layouts

[PROBE.md](PROBE.md) gives an independent result about which individual digit scores determine every other score. This directory also implements the discrete search used to check the [prospective layout forecasts](../layout/PLAN.md).

## Reproduce the experiment

From the repository root, with the project dependencies, `data/mnist.npz` and a C++17 compiler available as `g++`, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest collective.layout_fit.test_fit collective.layout_fit.test_probe
python -m collective.layout_fit.run --workers 2
python -m collective.layout_fit.verify
python -m collective.layout_fit.probe
```

[run.py](run.py) uses one or two workers. It reads the forecast SHA-256 and the expected layouts and seeds. It writes [fits.json](fits.json) atomically after every result and rechecks saved final training counts when resumed. Use `--output /tmp/new-fits.json` with an unused filename to run a fresh search. [verify.py](verify.py) checks the default file. It recomputes all 570 combinations of saved stage and key via the literal FFT, the layout expressions and Python integer powers.

Fitting uses training rows 0 through 49,999. All reported hit counts here are in-sample. The unrestricted fit is shared across layouts. Every layout uses the canonical feature vector’s Euclidean norm for each image. The same normalization applies to all scores on a given image and has no effect on its winning label.

The search schedule was developed on the canonical 57-feature layout using the first 40,000 training rows. We explored target scales, ridge strengths and how to treat redundant coordinates, then checked three pilot seeds (8141–8143). The [separate 54-letter experiment](../refit/README.md) uses a different schedule. The 19-way experiment uses paired seeds 10031–10040 and the same budget for each fit.

## What one fit does

1. Train one L2-regularized multinomial readout on the canonical features, with penalty 0.008 and at most 85 L-BFGS iterations. Check that the ten target logits are representable in the new coordinates to $10^{-7}$ absolute error. We use the shared logits directly in the rounding loss, so no choice of a particular inverse in a redundant basis enters the target.
2. Start 56 independent random keys over the 93 unescaped printable characters. Every slot is free. Use the softmax Fisher quadratic at temperature 1.8 with a random target divisor between 11.5 and 17.5. A temporary intercept is removed in five stages. Each stage runs [heat-bath updates](../../reduction/anneal.cpp) followed by two greedy passes. A fixed diagonal penalty 0.014 acts on the candidate weights.
3. Keep three low-loss starts and make four joint proposals per round for 120 rounds. Each round uses 6,200 random rows with two competing digits per row. If $g$ is the true cost minus the best rival cost on a row, the full-data loss averages $g/\sqrt{g^2+0.022^2}+0.24\max(g,0)$. The first path accepts strict improvements. The other two allow small random uphill moves. The best smooth-loss string survives.
4. Apply four randomized greedy passes over all 57 positions. Each position tests all 93 choices and accepts only a strict increase in training hits. [sweep.cpp](sweep.cpp) skips rival comparisons that cannot change. Each weight has magnitude at most one, so a slot change can move a margin by at most four times the absolute input to that slot. This optimization is checked against brute force.

Each start, round and final pass gets a separate random stream. The chosen letters can change the two competing digits and their strengths, while the random batch and proposal schedule stay paired. To avoid an arbitrary coordinate dependence in the local temperature, we use a third of the mean canonical feature curvature. With unit input norm and squared digit-contrast norm 2 this is $2\sum w/(3\cdot57\cdot10)$ for pair strengths $w$. The factor of one third approximates the previous median on the development layout.

The comparison estimates accuracy at this particular search budget. Any result mixes representational effects with the ease of finding good strings. The search need not find the globally best string. Annealing paths can vary with compiler, numerical libraries and architecture.

## Programmatic use

```python
from collective.layout_fit.train import fit_layout, reference_logits

norm = np.linalg.norm(canonical_features, axis=1)
target = reference_logits(canonical_features, labels, norm=norm)
records = fit_layout(layout.change(canonical_features), labels, seeds,
                     norm=norm, target=target, callback=print)
```

Inputs use the raw units of `golf.features.features`. The teacher uses a higher-is-better logit convention. The executable programs minimize the decoded cost. The records keep keys, hits and losses after initialization, smooth refinement and final hit optimization. The final loss can increase during hit optimization. Shared setup times repeat in each record of a worker batch. Per-seed times exclude setup.
