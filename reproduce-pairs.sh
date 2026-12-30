#!/usr/bin/env bash
# Run from any directory. Scripts and data stay relative to this checkout.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.cache/mpl"
export IPYTHONDIR="$PWD/.cache/ipython" JUPYTER_RUNTIME_DIR="$PWD/.cache/jupyter"
export MPLBACKEND=Agg PYTHONNOUSERSITE=1
mkdir -p "$IPYTHONDIR" "$JUPYTER_RUNTIME_DIR" "$MPLCONFIGDIR"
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
python execute.py paired.ipynb
python -m unittest -v pairs.test_pairs
if [ -f switches.tex ] && command -v pdflatex >/dev/null; then
  pdflatex -interaction=nonstopmode -halt-on-error switches.tex > .cache/latex-first.log
  pdflatex -interaction=nonstopmode -halt-on-error switches.tex > .cache/latex.log
  grep 'Output written on switches.pdf (4 pages' .cache/latex.log
else
  echo 'pdflatex unavailable. Experiments complete. Install TeX Live to rebuild switches.pdf.'
fi
