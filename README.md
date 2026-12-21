# Transformer & GPT lab (A1)

[**Open website**](https://rameshwor34.github.io/transformer-gpt-lab/)

A from-scratch PyTorch implementation of the three pieces behind modern language models, plus
the experiments that show how they behave:

1. **Byte-level BPE tokenizer** (GPT-2/GPT-4 style) with a heap-based incremental trainer.
2. **Decoder-only GPT** (10–30M parameters) with learned or rotary positions and a KV-cache sampler.
3. **Mini-BERT** encoder trained with masked language modelling (MLM).
4. **Ablations** of attention-head count, weight initialisation and learning-rate schedule, each
   with three seeds, plus perplexity curves, bits-per-byte, samples and a per-head attention analysis.

Nothing is imported from Hugging Face `transformers`, `tokenizers` or `tiktoken`: the tokenizer,
attention, blocks, masking, schedules and training loop are all in `src/tglab/`.

> **Status (21 Dec 2026).** The GPT and first mini-BERT runs below are complete. The 39-run
> ablation sweep and two longer mini-BERT runs are training on the same CPU machine right now;
> their tables and figures will be added to this README as they finish. Every number on this page is from an actual run; anything
> not yet run is labelled as such.

---

## Contents

| Path | What it is |
|---|---|
| `src/tglab/tokenizer/bpe.py` | Byte-level BPE: regex pre-tokenisation (cl100k pattern), incremental merge training, special tokens, cached encoder, JSON save/load |
| `src/tglab/models/common.py` | Pre-LN transformer block, multi-head attention (fused SDPA or explicit softmax that can return weights), RoPE, four init schemes |
| `src/tglab/models/gpt.py` | Decoder-only GPT with tied embeddings; greedy / temperature / top-k / nucleus sampling with a KV cache |
| `src/tglab/models/bert.py` | Mini-BERT with a BERT-style MLM head (dense, GELU, LayerNorm, tied decoder + bias) |
| `src/tglab/data/` | Corpus download + sharding (TinyStories, OpenWebText, Gutenberg, Tiny Shakespeare), LM batches, BERT 80/10/10 masking |
| `src/tglab/optim.py` | AdamW (decay on matrices only) and six LR schedules |
| `src/tglab/train.py` | Config-driven trainer: bf16 autocast, grad accumulation and clipping, fixed eval batches, exact whole-split perplexity and bits-per-byte, JSONL metrics, samples, checkpoints |
| `configs/` | YAML experiments for the CPU campaign; `configs/gpu/` holds the full TinyStories runs |
| `scripts/` | Data prep, ablation runner (resumable, parallel), plotting, sampling, attention analysis |
| `tests/` | 41 tests: tokenizer invariants, causality, cache equivalence, masking statistics, schedules, end-to-end runs |
| `results/` | Metrics, summaries, samples and figures from the runs on this page |

---

## Where the reported runs come from (read this first)

The roadmap asks for training on a TinyStories or OpenWebText subset. Both are hosted on the
Hugging Face Hub, which the machine used for these runs could not reach. Rather than report numbers
that were not measured, the runs on this page use the **18 Project Gutenberg books distributed with
NLTK** (Austen, Melville, Carroll, Chesterton, the King James Bible, Shakespeare and others),
downloaded from the NLTK data repository on GitHub.

| | Train | Validation |
|---|---|---|
| Documents | 18 books | last 5% of each of the same 18 books |
| Bytes | 11,209,617 | 583,611 |
| BPE tokens (vocab 8,192) | 2,986,971 | 157,446 |
| Bytes per token | 3.75 | 3.71 |

The tokenizer is trained on the train split only. Holding out the end of every book keeps train and
validation from the same distribution without leaking text.

The TinyStories pipeline is implemented (`--corpus tinystories`; its document splitting is
unit-tested), and `scripts/run_gpu_full.sh` runs the full-size experiments on it. **Those TinyStories
runs have not been run yet.**

**Hardware for every number on this page:** 4 vCPUs of an Intel Xeon @ 2.30 GHz, 15 GB RAM, no GPU,
PyTorch 2.16, bf16 autocast (the CPU supports AVX-512 BF16, and bf16 matmuls ran about 8x faster
than fp32 in a micro-benchmark).

---

## Results

### Decoder-only GPT, 13.9M parameters

`configs/gpt_gutenberg_14m.yaml`: 6 layers, 6 heads, d_model 384, context 256, learned positions,
GPT-2 init, tied embeddings, no biases, residual/embedding dropout 0.1, AdamW (β = 0.9/0.95,
weight decay 0.1 on matrices), peak LR 1e-3 with 100 warmup steps and cosine decay to 1e-4,
batch 32 × 256 tokens.

| Metric (whole validation split, 157,440 scored tokens) | Value |
|---|---|
| Parameters | 13,865,856 total, 10,621,824 non-embedding |
| Training tokens | 12.29M (1,500 steps; about 4.1 epochs of the train split) |
| Wall time / throughput | 36.4 min including periodic evaluation; 5,630 tokens/s |
| **Validation loss** | **4.308 nats/token** |
| **Validation perplexity** | **74.3** |
| **Bits per byte** | **1.677** |
| Next-token accuracy | 24.3% |
| Unigram baseline (train counts, add-one) | 6.905 nats/token, perplexity ≈ 998 |

![GPT training curves](results/figures/gpt_curves.png)

Validation loss was still falling at the end (4.310 → 4.295 on the fixed batches over the last
100 steps) while the train/validation gap had grown to about 0.49 nats. With 2.99M training tokens
for 13.9M parameters the run is far below the ~20 tokens per parameter of Hoffmann et al. (2022), so
it is data-limited: more epochs mostly widen the gap. This is the main reason the full runs target
TinyStories (~470M tokens).

Bits per byte (`loss / ln 2 × tokens per byte`) is reported because perplexity depends on the
tokenizer, while bits per byte is comparable across vocabularies and corpora.

**Samples** (full set in [`results/runs/gpt-14m-gutenberg/samples.md`](results/runs/gpt-14m-gutenberg/samples.md)),
temperature 0.8, nucleus p = 0.95, prompt "Once upon a time":

```text
Once upon a time, the discovery of his
fitted quantity in the outer air, was now at last at
the whole night.  "But," said the lady, "or I can tell me, too," said I
knew that he had the whole God would be soon held to himself.

"Well, indeed, sir," said he, "you will come again, Mr. Winthin'
at my father."
```

Unconditional samples (starting from `<|endoftext|>`) reproduce King James verse numbering
("6:5 … 6:6 …") because the Bible is 37% of the corpus. Greedy decoding falls into repetition loops
("a land for a land for a land"), the usual failure of argmax decoding that nucleus sampling avoids.

### Per-head attention on held-out text

`scripts/analyze_attention.py` records each head's attention on 8 validation windows and reports
the entropy of its attention distribution and the mean distance it looks back.

![Attention heads](results/figures/attention_heads.png)

Layers 0–1 attend broadly (entropy 3.6–4.5 nats against 4.58 for uniform causal attention; mean
look-back 28–67 tokens), acting as context averagers. Layers 3–4 are sharper (entropy 1.5–3.1) and
mostly local: 9 of their 12 heads look back fewer than 13 tokens on average. No head is a pure
previous-token head (mean distance < 1.5). The sharpest head, layer 3 head 4, is also long-range
(53.5 tokens), the profile expected of a copy or induction-style head (Olsson et al. 2022); this
analysis does not test that directly.

### Mini-BERT (MLM)

`configs/bert_gutenberg_14m.yaml`: the same 6 × 384 pre-LN backbone with bidirectional attention,
15% of non-special tokens selected as targets (80% replaced by `<|mask|>`, 10% by a random token,
10% left unchanged), a BERT-style MLM head tied to the input embedding, no next-sentence
objective (as in RoBERTa). Same optimiser, schedule, batch and token budget as the GPT.

| Metric (whole validation split, 15% masked, 23,640 scored tokens) | Value |
|---|---|
| Parameters | 14,022,656 total, 10,778,624 non-embedding |
| Training tokens | 12.29M (1,500 steps); 26.8 min, 7,650 tokens/s |
| MLM loss / perplexity | 6.134 nats / 461 |
| Masked-token accuracy | 12.6% |
| Unigram baseline | 6.905 nats; always guessing "," is right 5.2% of the time |

![Mini-BERT training curves](results/figures/bert_curves.png)

**This run did not get far past frequency statistics.** It beats the unigram baseline by 0.77 nats
and the fill-mask predictions are still mostly frequent tokens (`,` `the` `and`, see
[`samples.md`](results/runs/bert-14m-gutenberg/samples.md)). Two things explain most of it:

- **About 6.7× fewer prediction targets.** The GPT gets a loss term at every position; MLM scores
  only the masked 15%, so the same 12.3M tokens give the BERT about 1.8M targets.
- **The MLM loss plateau.** Small masked LMs typically sit near unigram loss for a while before
  attention learns syntactic structure and the loss drops sharply (Chen et al. 2024,
  *Sudden Drops in the Loss*). The curve here is still in that slow phase.

The architecture itself learns bidirectional dependencies: the same model trained on a
palindrome task (predicting token *i* needs token *T-1-i*) gets from 3.7 nats (chance) to 0.24 nats in 400
steps (`tests/test_bert_learns.py`). Two follow-up runs are queued to test the explanation, both 3,000 steps and both evaluated
at 15% masking: one at 15% training masking, one at 40% (Wettig et al. 2023 found 40% better than
15%). Their results will be added here.

### Ablations: heads, initialisation, LR schedule

*Training now.* 13 configurations × 3 seeds = 39 runs of a 5.3M-parameter GPT (4 layers,
d_model 256) for 400 steps (3.3M tokens, about 1.1 epochs, so the arms are compared before
over-fitting), one factor changed at a time around the baseline (4 heads, GPT-2 init, cosine):

| Factor | Arms |
|---|---|
| Attention heads (d_model fixed at 256) | 1, 2, **4**, 8, 16 (head dim 256 … 16) |
| Initialisation | **gpt2** (N(0, 0.02), residual projections scaled by 1/√(2L)), normal (no scaling), xavier, torch_default |
| LR schedule | **cosine**, constant (no warmup), constant + warmup, linear, warmup-stable-decay, inverse-sqrt |

All arms see identical evaluation batches; final numbers are on the whole validation split.

---

## Reproduce

```bash
git clone https://github.com/Rameshwor34/transformer-gpt-lab && cd transformer-gpt-lab
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch                                     # or the CUDA build for your GPU
pip install -e ".[dev]"
pytest                                                # 41 tests, a few seconds on CPU

# Everything on this page (CPU, a few hours):
bash scripts/run_cloud_campaign.sh

# Or step by step
python scripts/prepare_data.py --corpus gutenberg --vocab-size 8192 --out data/gutenberg
python -m tglab.train --config configs/gpt_gutenberg_14m.yaml
python -m tglab.train --config configs/bert_gutenberg_14m.yaml
python scripts/run_ablations.py --sweep configs/ablations/sweep.yaml --workers 2 --threads 2
python scripts/plot_results.py --runs runs --out results
python scripts/analyze_attention.py runs/gpt-14m-gutenberg --out results/figures
python scripts/sample.py runs/gpt-14m-gutenberg --prompt "Once upon a time" --top-p 0.95
```

Any config value can be overridden from the command line, for example
`python -m tglab.train --config configs/gpt_gutenberg_14m.yaml model.pos_emb=rope train.lr=6e-4`.

### Full-size TinyStories runs on a GPU (not yet run)

```bash
bash scripts/run_gpu_full.sh
```

This prepares TinyStoriesV2-GPT4 (needs access to `huggingface.co`), then trains a
23.3M-parameter GPT (6 × 512, context 512, 328M tokens), a 23.5M-parameter mini-BERT and the same
ablation sweep at 6 × 384 for 3,000 steps per run, and writes `results-tinystories/`.

---

## Design notes

**Tokenizer.** Text is split with the cl100k regex so merges never cross word, number or
whitespace boundaries (a test checks every learned token is a single pre-token). Unique chunks are
counted once; training then keeps pair counts and a pair → words index and updates them only for
words that contain the merged pair, with a lazily invalidated max-heap to find the next merge. Ties
go to the smallest pair of ids, so training is deterministic. On the 11.2 MB Gutenberg train split,
learning 7,933 merges takes about 4 s and encoding the whole corpus about 2 s (with a chunk cache)
in pure Python.

**Model.** Pre-LayerNorm blocks (stable without post-LN warmup tricks), GELU MLP with 4×
expansion, no biases, tied input/output embeddings. Attention uses
`F.scaled_dot_product_attention` by default; an explicit-softmax path is kept for analysis and is
tested to match it. Attention-probability dropout is a separate setting and off by default: on CPU
it disables the fused kernel and doubled step time in a profile, while residual dropout cost 13%.

**Initialisation schemes** (`init_weights`): `gpt2` scales residual output projections by
1/√(2L) so the residual stream's variance does not grow with depth; `torch_default` leaves
`nn.Embedding` at N(0, 1), which with tied embeddings gives very large initial logits (a test
checks its initial loss is well above ln V).

**Evaluation.** Curves use the same fixed, seeded batches for every run, so differences between
arms are not sampling noise in the evaluation. Final numbers use every token of the validation
split once (non-overlapping windows), reported as loss, perplexity, bits per byte and accuracy.

**Sampling.** The KV cache is exact while the sequence fits the context window and falls back to
a sliding window beyond it; a test checks cached and uncached greedy decoding produce identical
tokens, for both learned and rotary positions.

**Reproducibility.** Python, NumPy and torch seeds are set per run; every run writes its fully
resolved config, hardware, parameter counts and data checksums (`config.json`).

---

## References

- Vaswani et al., *Attention Is All You Need*, 2017.
- Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019.
- Devlin et al., *BERT*, 2019; Liu et al., *RoBERTa*, 2019.
- Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units*, 2016.
- Eldan & Li, *TinyStories*, 2023.
- Su et al., *RoFormer: Rotary Position Embedding*, 2021.
- Press & Wolf, *Using the Output Embedding to Improve Language Models*, 2017.
- Loshchilov & Hutter, *SGDR* (2017) and *Decoupled Weight Decay Regularization* (2019).
- Hu et al., *MiniCPM* (warmup-stable-decay schedule), 2024.
- Kaplan et al., *Scaling Laws for Neural Language Models*, 2020; Hoffmann et al., *Training Compute-Optimal Large Language Models*, 2022.
- Olsson et al., *In-context Learning and Induction Heads*, 2022.
- Chen et al., *Sudden Drops in the Loss: Syntax Acquisition, Phase Transitions, and Simplicity Bias in MLMs*, 2024.
- Wettig et al., *Should You Mask 15% in Masked Language Modeling?*, 2023.
- Karpathy, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) and
  [nanoGPT](https://github.com/karpathy/nanoGPT) (MIT); Raschka,
  [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (Apache-2.0). These were used as
  study references; no code was copied from them.

## Licence

MIT, see [LICENSE](LICENSE).
