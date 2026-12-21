#!/usr/bin/env bash
# The full-scale A1 runs on TinyStories (needs a CUDA GPU and access to huggingface.co).
# Rough budget on one RTX 3060/4060-class GPU: data prep ~20 min (8 workers),
# GPT ~1-2 h, BERT ~1 h, ablation sweep (39 runs x 3k steps) several hours.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
[ -f data/tinystories/meta.json ] || $PY scripts/prepare_data.py --corpus tinystories \
    --vocab-size 8192 --out data/tinystories --workers "${WORKERS:-8}"
$PY -m tglab.train --config configs/gpu/gpt_tinystories_23m.yaml
$PY -m tglab.train --config configs/gpu/bert_tinystories_23m.yaml
$PY scripts/run_ablations.py --sweep configs/gpu/ablation_sweep.yaml
$PY scripts/plot_results.py --runs runs --out results-tinystories \
    --gpt gpt-23m-tinystories --bert bert-23m-tinystories --ablations ablations-tinystories
