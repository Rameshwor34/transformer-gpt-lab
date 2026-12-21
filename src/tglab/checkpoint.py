"""Load a trained model + its tokenizer from a run directory."""

from __future__ import annotations

from pathlib import Path

import torch

from .config import from_dict
from .models import GPT, MiniBERT
from .tokenizer import BPETokenizer


def load_run(run_dir: str | Path, data_dir: str | Path | None = None, device: str = "cpu"):
    run_dir = Path(run_dir)
    ck = torch.load(run_dir / "ckpt.pt", map_location=device, weights_only=True)
    cfg = from_dict(ck["config"])
    model = (GPT if cfg.task == "gpt" else MiniBERT)(cfg.model)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    tok = BPETokenizer.load(Path(data_dir or cfg.data_dir) / "tokenizer.json")
    return cfg, model, tok
