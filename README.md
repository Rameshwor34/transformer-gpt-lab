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

> **Status (22 Dec 2026).** All runs on this page are complete: one GPT, three mini-BERTs and
> 48 ablation runs (39 + a 9-run peak-LR follow-up). Every number on this page is from an actual run; anything
> not yet run is labelled as such.

### Key findings

| Experiment | Result (validation split, CPU runs on Project Gutenberg) |
|---|---|
| GPT, 13.9M params, 12.3M tokens | perplexity **74.3**, **1.677 bits/byte** (unigram baseline: perplexity ≈ 998) |
| Mini-BERT, 14.0M params, 15% masking | stays on the MLM plateau: loss 6.06–6.13 nats, 13% accuracy |
| Mini-BERT, 40% masking, same steps | leaves the plateau after ~1,300 steps: loss **4.19**, **30%** accuracy |
| Attention heads (1 → 16, fixed width) | no effect beyond seed noise at this scale (Welch t within ±0.6) |
| Initialisation | GPT-2 scaled init best; no residual scaling +0.06, Xavier +0.26, PyTorch defaults +1.64 nats |
| LR schedule (peak 1e-3) | warmup-stable-decay best, 0.17 nats ahead of cosine; inverse-sqrt worst |
| Peak LR for cosine | 2e-3 best; it closes two-thirds of the gap to WSD, and 3e-3 is seed-unstable |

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
and its fill-mask predictions are mostly frequent tokens (`,` `the` `and`, newline; see
[`samples.md`](results/runs/bert-14m-gutenberg/samples.md)). Two likely reasons:

- **About 6.7× fewer prediction targets.** The GPT gets a loss term at every position; MLM scores
  only the masked 15%, so the same 12.3M tokens give the BERT about 1.8M targets.
- **The MLM loss plateau.** Small masked LMs often sit near unigram loss for a while before
  attention learns syntactic structure and the loss drops sharply (Chen et al. 2024,
  *Sudden Drops in the Loss*).

The encoder can learn bidirectional dependencies: a 2-layer version of the same code trained on a
palindrome task (predicting token *i* needs token *T-1-i*) goes from 3.7 nats (chance) to 0.24
nats in 400 steps (`tests/test_bert_learns.py`).

#### Follow-up: longer training and a higher masking rate

Two more runs of the same model, 3,000 steps each (24.6M tokens), both **scored at 15% masking**
so the numbers are comparable: one trained at 15% masking, one at 40% (Wettig et al. 2023 found
40% better than 15% for BERT-size models). One seed each; both ran side by side on the 4 cores.

| Run (whole validation split, 15% masked) | MLM loss | MLM perplexity | Masked-token accuracy |
|---|---|---|---|
| 1,500 steps, 15% masking (above) | 6.134 | 461 | 12.6% |
| 3,000 steps, 15% masking | 6.061 | 429 | 13.4% |
| 3,000 steps, **40% masking** | **4.185** | **65.7** | **30.2%** |

![Mini-BERT masking comparison](results/figures/bert_masking.png)

(Curves are the fixed evaluation batches; the numbers at the line ends are the whole-split losses.)

**The 40% run leaves the plateau; the 15% run never does.** Both sit near 6.0 nats for the first
~1,200 steps. Between steps 1,300 and 1,800 the 40% run's validation loss falls from 5.93 to 5.13,
the sharp drop described by Chen et al., and it ends at 4.19 nats with 30% of masked tokens
predicted exactly. Doubling training at 15% masking only moves the loss from 6.13 to 6.06. A
consistent reading (one seed, so a hypothesis rather than a result) is that escaping the plateau
depends on how many prediction targets the model has seen: the 40% run had about 4.3M targets by
step 1,300, when its drop began, while the 15% run saw only 3.7M in its whole 3,000 steps.

Fill-mask after the drop (40% run, [`samples.md`](results/runs/bert-14m-gutenberg-3k-mask40/samples.md)):

| Input | Top-5 predictions for the mask |
|---|---|
| The man went to the`<\|mask\|>` to buy some bread. | priest, man, door, day, plague |
| She was very`<\|mask\|>` to see him again. | thought, obliged, going, sure, likely |
| The`<\|mask\|>` of the whale was white. | length, side, one, end, height |

The mask is written without a space before it because a byte-level BPE token carries its own
leading space (" door"). Writing "the <|mask|>" leaves a lone space token before the mask, and in
this corpus a lone space mostly comes before a new sentence (57% of full stops followed by a space
are followed by two), so the model then predicts sentence openers like "And" and "But".
`Trainer.write_samples` now removes that space automatically.

### Ablations: heads, initialisation, LR schedule

13 configurations × 3 seeds = 39 runs of a 5.3M-parameter GPT (4 layers, d_model 256, no
dropout) for 400 steps (3.3M tokens, about 1.1 epochs, so the arms are compared before
over-fitting), one factor changed at a time around the baseline (4 heads, GPT-2 init, cosine,
peak LR 1e-3, 40 warmup steps, floor 1e-4). The seed sets both the initial weights and the batch
order; the same three seeds are used in every arm, and every arm is scored on identical
evaluation batches. Final numbers below are on the whole validation split.

| Factor | Arms |
|---|---|
| Attention heads (d_model fixed at 256) | 1, 2, **4**, 8, 16 (head dim 256 … 16) |
| Initialisation | **gpt2** (N(0, 0.02), residual projections scaled by 1/√(2L)), normal (N(0, 0.02), no scaling), xavier (Glorot-uniform), torch_default (PyTorch defaults; N(0, 1) tied embedding) |
| LR schedule | **cosine**, constant (no warmup), constant + warmup, linear, warmup-stable-decay (flat, then linear decay over the last 20%), inverse-sqrt |

![LR schedules](results/figures/lr_schedules.png)

Full table with bits per byte and throughput: [`results/ablations.md`](results/ablations.md).
Δ is the change in mean validation loss against the baseline arm (negative is better). Welch's
*t* is Δ divided by its standard error over seeds; with three seeds per arm, |t| above about 4 is
significant at the 5% level.

| Factor | Arm | Val loss (mean ± sd, 3 seeds) | Δ vs baseline | Welch t | Val ppl |
|---|---|---|---|---|---|
| heads | 1 | 5.2110 ± 0.0149 | +0.0052 | +0.6 | 183.3 |
| heads | 2 | 5.2073 ± 0.0080 | +0.0015 | +0.2 | 182.6 |
| heads | **4** (baseline) | 5.2058 ± 0.0066 | | | 182.3 |
| heads | 8 | 5.2023 ± 0.0097 | −0.0035 | −0.5 | 181.7 |
| heads | 16 | 5.2071 ± 0.0098 | +0.0013 | +0.2 | 182.6 |
| init | **gpt2** (baseline) | 5.2058 ± 0.0066 | | | 182.3 |
| init | normal | 5.2630 ± 0.0252 | +0.0572 | +3.8 | 193.1 |
| init | xavier | 5.4646 ± 0.0327 | +0.2588 | +13.4 | 236.3 |
| init | torch_default | 6.8469 ± 0.0401 | +1.6411 | +69.9 | 941.5 |
| schedule | **cosine** (baseline) | 5.2058 ± 0.0066 | | | 182.3 |
| schedule | constant, no warmup | 5.1747 ± 0.0414 | −0.0311 | −1.3 | 176.8 |
| schedule | constant + warmup | 5.0518 ± 0.0053 | −0.1541 | −31.6 | 156.3 |
| schedule | linear | 5.1960 ± 0.0063 | −0.0098 | −1.9 | 180.6 |
| schedule | warmup-stable-decay | **5.0351 ± 0.0029** | **−0.1707** | −41.2 | **153.7** |
| schedule | inverse-sqrt | 5.2462 ± 0.0106 | +0.0403 | +5.6 | 189.8 |

**Heads: no measurable effect at this scale.** Every head count from 1 to 16 lands within
0.009 nats of the others, and no difference is distinguishable from seed noise (|t| ≤ 0.6). The
loss curves overlap for the whole run. At 4 layers, 256 dimensions and 400 steps the model is
limited by data and steps, not by how attention is split; splitting into more, smaller heads
mainly costs speed (16 heads of 16 dimensions ran slowest). Multi-head benefits reported in the
literature appear at larger scale and longer training, which the TinyStories configs are sized to test.

![Heads ablation](results/figures/ablation_heads.png)

**Initialisation: the largest effect in the study.** GPT-2 init is best. Removing only the
1/√(2L) scaling of residual projections ("normal") costs 0.057 nats even with 4 layers, consistent
with its purpose of keeping the residual stream's variance from growing with depth. Glorot-uniform
weights (larger than 0.02 for these shapes) cost 0.26 nats. PyTorch's defaults are catastrophic
here: the tied N(0, 1) embedding produces huge initial logits (initial loss 173 nats, against 9.05 for
GPT-2 init and ln 8192 = 9.01 for a uniform guess), and after 400 steps the model is still 1.64 nats behind, with perplexity 941 against 182.

![Initialisation ablation](results/figures/ablation_init.png)

**LR schedule: the schedules that keep the LR high for longer win.** Warmup-stable-decay and
constant-with-warmup are 0.17 and 0.15 nats better than cosine, while cosine, linear and
inverse-sqrt, which spend most of the run at lower LR, are close to each other. The curves show
why: cosine, linear, WSD and constant-with-warmup track each other until about step 250, then cosine and linear slow
down as their LR falls, while WSD keeps the peak LR until step 320 and then gets an extra drop
from its short decay (beating flat constant-with-warmup by another 0.017 nats, t ≈ 5). Skipping
warmup entirely makes results 8× more seed-dependent (sd 0.041 vs 0.005).

![Schedule ablation](results/figures/ablation_schedule.png)

#### Follow-up: is it the schedule shape or the peak LR?

The schedule result suggested the 1e-3 peak LR is below optimal for this short budget, so a
schedule that lowers the LR early pays for it. To separate the two, cosine was rerun at four peak
LRs (3 seeds each; the 1e-3 arm is the shared baseline):

| Cosine peak LR | Val loss (mean ± sd) | Δ vs 1e-3 | Welch t | Val ppl |
|---|---|---|---|---|
| 3e-4 | 5.5699 ± 0.0036 | +0.3640 | +84.1 | 262.4 |
| 1e-3 (baseline) | 5.2058 ± 0.0066 | | | 182.3 |
| **2e-3** | **5.0955 ± 0.0102** | **−0.1104** | −15.8 | **163.3** |
| 3e-3 | 5.2010 ± 0.1212 | −0.0049 | −0.1 | 182.3 |

![Peak LR sweep](results/figures/ablation_peak_lr.png)

**Both effects are real.** Raising cosine's peak LR to 2e-3 recovers 0.110 of the 0.171 nats by
which WSD beat it, so about two-thirds of the schedule gap was the peak LR. The rest is the
shape: WSD at 1e-3 (5.0351 ± 0.0029) still beats the best cosine run (5.0955 ± 0.0102) by 0.060
nats (t ≈ 9.9). At 3e-3 the outcome depends on the seed (final losses 5.08, 5.20 and 5.32, with
no loss spikes or gradient-norm blow-ups; the largest logged norm before clipping was 1.8), which places 3e-3 at
the edge of stable training for this model. For this budget the practical recipe is peak LR around
2e-3 with a schedule that holds it and decays only at the end.

Throughput numbers in `results/ablations.md` come from two runs sharing the 4 CPU cores, so they
are only rough.

---

## Not done yet

- **TinyStories / OpenWebText training.** Everything above is on Project Gutenberg because the
  Hugging Face Hub was unreachable from the training machine. The TinyStories pipeline and configs
  are ready (`scripts/run_gpu_full.sh`), but no TinyStories number exists yet.
- **The 23M-parameter GPU configs** (`configs/gpu/`) have not been run; their throughput and
  results are unknown.
- **One seed for the BERT runs.** The ablations use three seeds; the masking comparison uses one
  per arm, so its plateau-escape explanation is a hypothesis.

## Reproduce

```bash
git clone https://github.com/Rameshwor34/transformer-gpt-lab && cd transformer-gpt-lab
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch                                     # or the CUDA build for your GPU
pip install -e ".[dev]"
pytest                                                # 41 tests, under a minute on CPU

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
