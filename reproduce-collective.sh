#!/usr/bin/env bash
# Run at the repo root. "refit" regenerates the fitted artifacts from scratch.
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-audit}"
if [[ "$mode" != "audit" && "$mode" != "refit" && "$mode" != "check" ]]; then
    echo 'Use check, audit (default) or refit' >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 MPLBACKEND=Agg
mkdir -p .cache/{ipython,mpl,jupyter}
export XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.cache/mpl"
export IPYTHONDIR="$PWD/.cache/ipython" JUPYTER_RUNTIME_DIR="$PWD/.cache/jupyter"
if [ ! -x .venv-study/bin/python ]; then
    python3.12 -m venv .venv-study
fi
source .venv-study/bin/activate
if command -v uv >/dev/null; then
    uv pip install --python .venv-study/bin/python --require-hashes -r requirements.lock
else
    python -m pip install --require-hashes -r requirements.lock
fi
python -m pip check
python get_data.py
if [[ "$mode" == "refit" ]]; then
    # Archive the published model and forecast in the local study cache.
    run=$(mktemp -d "$PWD/.cache/collective-XXXXXXXX")
    echo "Keeping the previous fit and forecast in $run"
    cp collective/layout/predictions.json "$run/"
    if [ -e collective/layout_fit/fits.json ]; then
        cp collective/layout_fit/fits.json "$run/"
    fi
    python -m collective.layout.predict
    python -m collective.layout_fit.run --workers 2 --output "$run/new.json"
    cp "$run/new.json" collective/layout_fit/fits.json
    python -m collective.refit.train
    python -m collective.synthesize
    python -m collective.motion_fit
    python -m collective.strokes.transfer
fi
if [[ "$mode" != "check" ]]; then
    for step in refit.verify refit.disconnect mask contrasts \
        latent.ranks latent.witness latent.forecast latent.plot \
        latent.inverse.exact latent.inverse.study latent.inverse.stress latent.inverse.roundoff \
        latent.precision.certify latent.calibration.levels latent.calibration.alternate \
        latent.calibration.read latent.calibration.limits labels.study labels.plot symbolic.check review.independent review.symbolic_review \
        strokes.study strokes.figure strokes.normalization strokes.challenge \
        generative.study generative.confirm generative.white generative.stress \
        generative.alignment generative.polarity generative.report generative.bridge generative.tangent generative.figure \
        layout_fit.probe layout_fit.verify layout.cavity_example layout.overlap layout.deploy \
        audit strokes.audit layout.evaluate
    do
        echo "Running collective.$step"
        python -m "collective.$step"
    done
    python -m collective.layout.local
    python -m collective.layout.local --audit
    python -m collective.latent.inverse.bar_scalar --digits > collective/latent/inverse/scalar.json
    python -m collective.layout.compact > collective/layout/sizes.csv
fi
python -m unittest discover -s collective -t .
python -m collective.figures
python -m collective.interactive
python -m collective.report
python -m collective.strokes.report --tex
python execute.py collective.ipynb
(
    cd collective
    pdflatex -interaction=nonstopmode -halt-on-error reading.tex > ../.cache/reading.log
    pdflatex -interaction=nonstopmode -halt-on-error reading.tex > ../.cache/reading.log
    grep 'Output written on reading.pdf' ../.cache/reading.log
)
