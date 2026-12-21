"""Optimiser construction and learning-rate schedules."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

SCHEDULES = ("constant", "constant_warmup", "cosine", "linear", "wsd", "inverse_sqrt")


def lr_at(
    step: int,
    max_steps: int,
    lr: float,
    schedule: str = "cosine",
    warmup_steps: int = 100,
    min_lr_ratio: float = 0.1,
    decay_fraction: float = 0.2,
) -> float:
    """Learning rate at ``step`` (0-based) for each schedule in the LR ablation.

    constant         lr everywhere, no warmup.
    constant_warmup  linear warmup, then flat.
    cosine           linear warmup, then cosine decay to min_lr (Loshchilov & Hutter 2017).
    linear           linear warmup, then linear decay to min_lr.
    wsd              warmup-stable-decay (Hu et al. 2024, MiniCPM): flat until the
                     last ``decay_fraction`` of training, then linear decay to min_lr.
    inverse_sqrt     linear warmup, then lr * sqrt(warmup / step) (Vaswani et al. 2017).
    """
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r}; choose from {SCHEDULES}")
    min_lr = lr * min_lr_ratio
    if schedule == "constant":
        return lr
    if warmup_steps > 0 and step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if schedule == "constant_warmup":
        return lr
    if schedule == "inverse_sqrt":
        return lr * math.sqrt(max(1, warmup_steps) / max(step + 1, 1))
    span = max(1, max_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / span)
    if schedule == "cosine":
        return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * progress))
    if schedule == "linear":
        return lr - (lr - min_lr) * progress
    # wsd
    decay_start = max_steps - int(decay_fraction * max_steps)
    if step < decay_start:
        return lr
    p = (step - decay_start) / max(1, max_steps - decay_start)
    return lr - (lr - min_lr) * min(1.0, p)


def build_optimizer(
    model: nn.Module, lr: float, weight_decay: float, betas: tuple[float, float]
) -> torch.optim.Optimizer:
    """AdamW with decoupled weight decay on matrices only.

    Weight decay is applied to every >=2-D parameter (Linear weights and the
    embedding) and not to biases or LayerNorm gains, matching GPT-2/nanoGPT.
    """
    decay, no_decay, seen = [], [], set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)
