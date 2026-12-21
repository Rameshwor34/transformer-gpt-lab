"""Generate text from a trained GPT run.

python scripts/sample.py runs/gpt-14m-gutenberg --prompt "Once upon a time" --top-p 0.95
"""

from __future__ import annotations

import argparse

import torch

from tglab.checkpoint import load_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg, model, tok = load_run(a.run_dir)
    assert cfg.task == "gpt", "sampling needs a GPT run"
    g = torch.Generator().manual_seed(a.seed)
    ids = tok.encode(a.prompt) if a.prompt else [tok.eot_id]
    for i in range(a.n):
        out = model.generate(
            torch.tensor([ids]),
            a.max_new_tokens,
            a.temperature,
            a.top_k,
            a.top_p,
            eos_id=tok.eot_id,
            generator=g,
        )
        print(f"--- sample {i + 1} ---")
        print(a.prompt + tok.decode(out[0, len(ids) :].tolist()).replace("<|endoftext|>", ""))


if __name__ == "__main__":
    main()
