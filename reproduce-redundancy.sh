#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD"
mkdir -p .cache/ipython .cache/mpl .cache/jupyter
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.cache/mpl"
export IPYTHONDIR="$PWD/.cache/ipython" JUPYTER_RUNTIME_DIR="$PWD/.cache/jupyter"
export MPLBACKEND=Agg PYTHONNOUSERSITE=1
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
python execute.py redundancy.ipynb
python -m unittest -v redundancy.test_redundancy
if command -v pdflatex >/dev/null; then
    cd redundancy
    pdflatex -interaction=nonstopmode -halt-on-error third.tex > ../.cache/third.log
    grep 'Output written on third.pdf' ../.cache/third.log
fi
