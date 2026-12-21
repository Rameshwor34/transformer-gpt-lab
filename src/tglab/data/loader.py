"""Batch sampling for causal LM and masked LM from flat uint16 shards."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class TokenData:
    train: np.ndarray
    val: np.ndarray
    meta: dict

    @property
    def val_tokens_per_byte(self) -> float:
        return float(self.meta["val"]["tokens_per_byte"])


def load_token_data(data_dir: str | Path) -> TokenData:
    d = Path(data_dir)
    meta = json.loads((d / "meta.json").read_text())
    train = np.memmap(d / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(d / "val.bin", dtype=np.uint16, mode="r")
    return TokenData(train, val, meta)


def sample_lm_batch(
    data: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random contiguous windows (nanoGPT-style): x = t[i:i+T], y = t[i+1:i+T+1]."""
    ix = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[i : i + block_size] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1 : i + 1 + block_size] for i in ix]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def sample_blocks(
    data: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator
) -> torch.Tensor:
    ix = rng.integers(0, len(data) - block_size, size=batch_size)
    return torch.from_numpy(np.stack([data[i : i + block_size] for i in ix]).astype(np.int64))


def iter_eval_windows(
    data: np.ndarray, block_size: int, batch_size: int, max_windows: int | None = None
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Non-overlapping windows that cover the split once (exact held-out loss).

    Every target token after the first of each window is scored exactly once,
    with between 1 and ``block_size`` tokens of context.
    """
    n = (len(data) - 1) // block_size
    if max_windows is not None:
        n = min(n, max_windows)
    for start in range(0, n, batch_size):
        idx = range(start, min(n, start + batch_size))
        x = np.stack([data[i * block_size : (i + 1) * block_size] for i in idx]).astype(np.int64)
        y = np.stack([data[i * block_size + 1 : (i + 1) * block_size + 1] for i in idx])
        yield torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))


def mask_tokens(
    tokens: torch.Tensor,
    mask_id: int,
    n_ordinary: int,
    special_ids: list[int],
    generator: torch.Generator,
    mask_prob: float = 0.15,
    p_mask: float = 0.8,
    p_random: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT masking (Devlin et al. 2019).

    ``mask_prob`` of the non-special positions are selected as prediction
    targets; of those, ``p_mask`` become ``<|mask|>``, ``p_random`` a uniformly
    random ordinary token, and the rest stay unchanged. Labels are -100 at
    unselected positions so the loss ignores them.
    """
    inputs = tokens.clone()
    labels = tokens.clone()
    eligible = torch.ones_like(tokens, dtype=torch.bool)
    for s in special_ids:
        eligible &= tokens != s
    probs = torch.full(tokens.shape, mask_prob)
    selected = (torch.rand(tokens.shape, generator=generator) < probs) & eligible
    labels[~selected] = -100

    u = torch.rand(tokens.shape, generator=generator)
    to_mask = selected & (u < p_mask)
    to_random = selected & (u >= p_mask) & (u < p_mask + p_random)
    inputs[to_mask] = mask_id
    rand_tok = torch.randint(0, n_ordinary, tokens.shape, generator=generator)
    inputs[to_random] = rand_tok[to_random]
    return inputs, labels
