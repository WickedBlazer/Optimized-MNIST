#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pandoc GUIDE.md -o GUIDE.pdf --lua-filter=guide.lua -H guide-preamble.tex -V geometry:margin=0.85in -V fontsize=11pt -V papersize:letter -V fontfamily:lmodern --pdf-engine=pdflatex
