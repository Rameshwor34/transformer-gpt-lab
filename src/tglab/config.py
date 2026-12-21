"""YAML experiment configs with dotted command-line overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .models.common import ModelConfig


@dataclass
class TrainConfig:
    batch_size: int = 32
    grad_accum: int = 1
    max_steps: int = 2000
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    schedule: str = "cosine"
    warmup_steps: int = 100
    decay_fraction: float = 0.2  # for wsd
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 200
    eval_batches: int = 20  # fixed, seeded batches for the curves during training
    final_eval_windows: int | None = None  # None = whole validation split
    log_interval: int = 10
    dtype: str = "bfloat16"  # autocast dtype: "bfloat16" | "float32" | "float16"
    device: str = "auto"
    threads: int | None = None
    seed: int = 1337
    compile: bool = False
    save_checkpoint: bool = True
    # MLM only
    mask_prob: float = 0.15  # fraction of tokens selected as targets during training
    eval_mask_prob: float | None = None  # masking rate for evaluation (default: mask_prob)


@dataclass
class RunConfig:
    task: str = "gpt"  # "gpt" (causal LM) | "bert" (masked LM)
    name: str = "run"
    data_dir: str = "data/gutenberg"
    out_dir: str = "runs"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sample_prompts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _coerce(value: str) -> Any:
    return yaml.safe_load(value)


def _fix_numbers(cls, d: dict) -> dict:
    """YAML 1.1 reads ``3e-4`` as a string; cast to the dataclass field's default type."""
    out = dict(d)
    for f in dataclasses.fields(cls):
        v = out.get(f.name)
        default = f.default if f.default is not dataclasses.MISSING else None
        if isinstance(v, str) and isinstance(default, float | int) and not isinstance(default, bool):
            out[f.name] = type(default)(float(v)) if isinstance(default, int) else float(v)
    return out


def apply_overrides(d: dict, overrides: list[str]) -> dict:
    """Apply ``a.b=c`` style overrides (values parsed as YAML)."""
    for o in overrides:
        if "=" not in o:
            raise ValueError(f"override {o!r} must look like key.sub=value")
        key, value = o.split("=", 1)
        parts = key.split(".")
        cur = d
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = _coerce(value)
    return d


def _build(cls, d: dict):
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise KeyError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**_fix_numbers(cls, d))


def from_dict(d: dict) -> RunConfig:
    d = dict(d)
    model = _build(ModelConfig, d.pop("model", {}) or {})
    train = _build(TrainConfig, d.pop("train", {}) or {})
    return _build(RunConfig, {**d, "model": model, "train": train})


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> RunConfig:
    d: dict = {}
    if path is not None:
        d = yaml.safe_load(Path(path).read_text()) or {}
        base = d.pop("base", None)
        if base is not None:  # single-level inheritance: configs/ablations/x.yaml -> base
            parent = yaml.safe_load((Path(path).parent / base).read_text()) or {}
            d = _deep_merge(parent, d)
    d = apply_overrides(d, overrides or [])
    return from_dict(d)


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
