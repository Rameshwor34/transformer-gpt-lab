#!/usr/bin/env bash
# Everything reported in the README, on a 4-core CPU without a GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
[ -f data/gutenberg/meta.json ] || $PY scripts/prepare_data.py --corpus gutenberg --vocab-size 8192 --out data/gutenberg
[ -f runs/gpt-14m-gutenberg/summary.json ] || $PY -m tglab.train --config configs/gpt_gutenberg_14m.yaml
[ -f runs/bert-14m-gutenberg/summary.json ] || $PY -m tglab.train --config configs/bert_gutenberg_14m.yaml
$PY scripts/run_ablations.py --sweep configs/ablations/sweep.yaml --workers 2 --threads 2
$PY scripts/plot_results.py --runs runs --out results
