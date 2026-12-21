"""Training loop for the GPT (causal LM) and mini-BERT (masked LM).

Usage::

    python -m tglab.train --config configs/gpt_gutenberg_cpu.yaml
    python -m tglab.train --config configs/gpt_gutenberg_cpu.yaml train.max_steps=200 model.n_head=4

Each run writes to ``<out_dir>/<name>/``:

    config.json      fully resolved config (+ parameter counts, hardware)
    metrics.jsonl    one line per log/eval step
    summary.json     final exact held-out metrics, throughput, wall time
    samples.md       generated text (GPT) or fill-mask predictions (BERT)
    ckpt.pt          weights (git-ignored)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch

from .config import RunConfig, load_config
from .data import iter_eval_windows, load_token_data, mask_tokens, sample_blocks, sample_lm_batch
from .models import GPT, MiniBERT
from .optim import build_optimizer, lr_at
from .tokenizer import BPETokenizer

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def hardware_info(device: str) -> dict:
    info = {
        "device": device,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "threads": torch.get_num_threads(),
    }
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


class Trainer:
    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg
        tc = cfg.train
        if tc.threads:
            torch.set_num_threads(tc.threads)
        seed_everything(tc.seed)
        self.device = pick_device(tc.device)
        self.data = load_token_data(cfg.data_dir)
        self.tok = BPETokenizer.load(Path(cfg.data_dir) / "tokenizer.json")
        cfg.model.vocab_size = self.tok.vocab_size
        model_cls = GPT if cfg.task == "gpt" else MiniBERT
        if cfg.task not in ("gpt", "bert"):
            raise ValueError("task must be 'gpt' or 'bert'")
        self.model = model_cls(cfg.model).to(self.device)
        self.raw_model = self.model
        if tc.compile:
            self.model = torch.compile(self.model)
        self.opt = build_optimizer(self.raw_model, tc.lr, tc.weight_decay, (tc.beta1, tc.beta2))
        self.dtype = DTYPES[tc.dtype]
        self.scaler = torch.amp.GradScaler(enabled=(tc.dtype == "float16" and self.device == "cuda"))
        self.rng = np.random.default_rng(tc.seed)
        self.mask_gen = torch.Generator().manual_seed(tc.seed + 1)
        self.special_ids = list(self.tok.special_tokens.values())
        self.n_ordinary = len(self.tok.vocab)
        self.eval_mask_prob = tc.eval_mask_prob if tc.eval_mask_prob is not None else tc.mask_prob
        self.out = Path(cfg.out_dir) / cfg.name
        self.out.mkdir(parents=True, exist_ok=True)
        # Fixed evaluation batches: identical across runs that share data and
        # eval settings, so curves from different ablation arms are comparable.
        erng = np.random.default_rng(12345)
        T, B = cfg.model.block_size, tc.batch_size
        self.eval_sets = {
            split: [
                self._make_batch(arr, B, T, erng, torch.Generator().manual_seed(999 + i), self.eval_mask_prob)
                for i in range(tc.eval_batches)
            ]
            for split, arr in (("val", self.data.val), ("train", self.data.train))
        }

    # ---------------------------------------------------------------- utils
    def autocast(self):
        if self.dtype == torch.float32:
            return contextlib.nullcontext()
        dev = "cuda" if self.device == "cuda" else "cpu"
        return torch.autocast(device_type=dev, dtype=self.dtype)

    def _make_batch(self, arr, B, T, rng, gen, mask_prob=None):
        if self.cfg.task == "gpt":
            return sample_lm_batch(arr, B, T, rng)
        blocks = sample_blocks(arr, B, T, rng)
        return mask_tokens(
            blocks,
            self.tok.mask_id,
            self.n_ordinary,
            self.special_ids,
            gen,
            mask_prob=self.cfg.train.mask_prob if mask_prob is None else mask_prob,
        )

    def _to(self, batch):
        return tuple(t.to(self.device, non_blocking=True) for t in batch)

    @torch.no_grad()
    def evaluate_fixed(self) -> dict:
        self.model.eval()
        out = {}
        for split, batches in self.eval_sets.items():
            losses = []
            for b in batches:
                x, y = self._to(b)
                with self.autocast():
                    _, loss = self.model(x, y)
                losses.append(loss.item())
            out[f"{split}_loss"] = float(np.mean(losses))
        self.model.train()
        return out

    @torch.no_grad()
    def evaluate_exact(self) -> dict:
        """Loss over the *whole* validation split (non-overlapping windows)."""
        self.model.eval()
        tc, T = self.cfg.train, self.cfg.model.block_size
        tot_loss, tot_n, correct = 0.0, 0, 0
        gen = torch.Generator().manual_seed(2024)
        for x, y in iter_eval_windows(self.data.val, T, tc.batch_size, tc.final_eval_windows):
            if self.cfg.task == "gpt":
                x, y = self._to((x, y))
                with self.autocast():
                    logits, _ = self.model(x)
                lf = logits.float().view(-1, logits.size(-1))
                tot_loss += torch.nn.functional.cross_entropy(lf, y.view(-1), reduction="sum").item()
                tot_n += y.numel()
                correct += (lf.argmax(-1) == y.view(-1)).sum().item()
            else:
                inp, lab = mask_tokens(
                    x, self.tok.mask_id, self.n_ordinary, self.special_ids, gen, mask_prob=self.eval_mask_prob
                )
                inp, lab = self._to((inp, lab))
                with self.autocast():
                    logits, _ = self.model(inp, lab)
                tgt = lab[lab != -100]
                tot_loss += torch.nn.functional.cross_entropy(logits.float(), tgt, reduction="sum").item()
                tot_n += tgt.numel()
                correct += (logits.argmax(-1) == tgt).sum().item()
        self.model.train()
        loss = tot_loss / max(1, tot_n)
        res = {
            "loss": loss,
            "ppl": math.exp(loss),
            "accuracy": correct / max(1, tot_n),
            "scored_tokens": tot_n,
        }
        if self.cfg.task == "gpt":
            res["bits_per_byte"] = loss / math.log(2) * self.data.val_tokens_per_byte
        return res

    # ------------------------------------------------------------------ run
    def fit(self) -> dict:
        cfg, tc = self.cfg, self.cfg.train
        m = self.raw_model
        params = {"total": m.num_params(), "non_embedding": m.num_params(non_embedding=True)}
        tokens_per_step = tc.batch_size * tc.grad_accum * cfg.model.block_size
        meta = {
            **cfg.to_dict(),
            "params": params,
            "tokens_per_step": tokens_per_step,
            "hardware": hardware_info(self.device),
            "data_meta": self.data.meta,
        }
        (self.out / "config.json").write_text(json.dumps(meta, indent=2))
        print(
            f"[{cfg.name}] params total={params['total']:,} non-emb={params['non_embedding']:,} "
            f"tokens/step={tokens_per_step} device={self.device}"
        )

        log_f = open(self.out / "metrics.jsonl", "w")  # noqa: SIM115 - closed after the loop
        t0 = time.time()
        diverged = False
        ema = None
        ev = self.evaluate_fixed()
        log_f.write(json.dumps({"step": 0, "tokens": 0, "time_s": 0.0, **ev}) + "\n")
        for step in range(tc.max_steps):
            lr = lr_at(
                step, tc.max_steps, tc.lr, tc.schedule, tc.warmup_steps, tc.min_lr_ratio, tc.decay_fraction
            )
            for g in self.opt.param_groups:
                g["lr"] = lr
            loss_acc = 0.0
            for _ in range(tc.grad_accum):
                x, y = self._to(
                    self._make_batch(
                        self.data.train, tc.batch_size, cfg.model.block_size, self.rng, self.mask_gen
                    )
                )
                with self.autocast():
                    _, loss = self.model(x, y)
                self.scaler.scale(loss / tc.grad_accum).backward()
                loss_acc += loss.item() / tc.grad_accum
            self.scaler.unscale_(self.opt)
            gnorm = torch.nn.utils.clip_grad_norm_(
                m.parameters(), tc.grad_clip if tc.grad_clip > 0 else float("inf")
            )
            self.scaler.step(self.opt)
            self.scaler.update()
            self.opt.zero_grad(set_to_none=True)

            if not math.isfinite(loss_acc):
                diverged = True
                print(f"[{cfg.name}] loss is {loss_acc} at step {step}; stopping")
                break
            ema = loss_acc if ema is None else 0.95 * ema + 0.05 * loss_acc
            done = step + 1
            rec = None
            if done % tc.log_interval == 0 or done == tc.max_steps:
                el = time.time() - t0
                rec = {
                    "step": done,
                    "tokens": done * tokens_per_step,
                    "time_s": el,
                    "lr": lr,
                    "train_loss_step": loss_acc,
                    "train_loss_ema": ema,
                    "grad_norm": float(gnorm),
                    "tok_per_s": done * tokens_per_step / el,
                }
            if done % tc.eval_interval == 0 or done == tc.max_steps:
                rec = rec or {
                    "step": done,
                    "tokens": done * tokens_per_step,
                    "time_s": time.time() - t0,
                    "lr": lr,
                }
                rec.update(self.evaluate_fixed())
                print(
                    f"[{cfg.name}] step {done}/{tc.max_steps} lr {lr:.2e} "
                    f"train {rec['train_loss']:.4f} val {rec['val_loss']:.4f} "
                    f"({rec['time_s']:.0f}s)"
                )
            if rec is not None:
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
        log_f.close()
        train_time = time.time() - t0

        final = self.evaluate_exact() if not diverged else {}
        summary = {
            "name": cfg.name,
            "task": cfg.task,
            "diverged": diverged,
            "params": params,
            "steps": tc.max_steps,
            "tokens_seen": tc.max_steps * tokens_per_step,
            "train_time_s": train_time,
            "tok_per_s": tc.max_steps * tokens_per_step / train_time,
            "final_val": final,
            "hardware": hardware_info(self.device),
        }
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2))
        if not diverged:
            self.write_samples()
        if tc.save_checkpoint:
            torch.save({"model": m.state_dict(), "config": cfg.to_dict()}, self.out / "ckpt.pt")
        print(f"[{cfg.name}] final {json.dumps(final)}")
        return summary

    # -------------------------------------------------------------- samples
    def write_samples(self) -> None:
        lines = [f"# Samples: {self.cfg.name}\n"]
        g = torch.Generator(device="cpu").manual_seed(7)
        if self.cfg.task == "gpt":
            prompts = self.cfg.sample_prompts or ["", "Once upon a time", "The king said"]
            for p in prompts:
                ids = self.tok.encode(p) if p else [self.tok.eot_id]
                x = torch.tensor([ids], device=self.device)
                for label, kw in (
                    ("greedy", {"temperature": 0.0}),
                    ("T=0.8, top-p=0.95", {"temperature": 0.8, "top_p": 0.95}),
                ):
                    with self.autocast():
                        y = self.raw_model.generate(x, 160, generator=g, eos_id=self.tok.eot_id, **kw)
                    text = self.tok.decode(y[0, len(ids) :].tolist()).replace("<|endoftext|>", "")
                    lines.append(f"**Prompt:** `{p or '<|endoftext|>'}` ({label})\n")
                    lines.append("```text\n" + (p + text).strip() + "\n```\n")
        else:
            examples = self.cfg.sample_prompts or [
                "The man went to the <|mask|> to buy some bread.",
                "And God said, Let there be <|mask|>: and there was light.",
                "She was very <|mask|> to see him again.",
            ]
            for s in examples:
                # A byte-level BPE token carries its leading space (" store"), so the mask
                # stands for the whole token: "the <|mask|>" would leave a lone " " token in
                # front of it, which in this corpus mostly precedes a new sentence.
                s = s.replace(" <|mask|>", "<|mask|>")
                ids = self.tok.encode(s)
                x = torch.tensor([ids], device=self.device)
                pos, top_ids, top_p = self.raw_model.fill_mask(x, self.tok.mask_id)
                lines.append(f"**Input:** `{s}`\n")
                for _, ii, pp in zip(pos, top_ids, top_p, strict=True):
                    cands = ", ".join(
                        f"`{(self.tok.token_str(i).strip() or repr(self.tok.token_str(i)))}` {p:.2f}"
                        for i, p in zip(ii, pp, strict=True)
                    )
                    lines.append(f"- top-5: {cands}\n")
        (self.out / "samples.md").write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. train.lr=3e-4")
    ap.add_argument(
        "--samples-only", action="store_true", help="load <out_dir>/<name>/ckpt.pt and rewrite samples.md"
    )
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    trainer = Trainer(cfg)
    if args.samples_only:
        ck = torch.load(trainer.out / "ckpt.pt", map_location=trainer.device, weights_only=True)
        trainer.raw_model.load_state_dict(ck["model"])
        trainer.write_samples()
        return {}
    return trainer.fit()


if __name__ == "__main__":
    main()
