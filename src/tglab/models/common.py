"""Transformer building blocks shared by the GPT (causal) and mini-BERT (bidirectional)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

INIT_SCHEMES = ("gpt2", "normal", "xavier", "torch_default")


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.0  # embedding + residual-branch dropout
    attn_dropout: float = 0.0  # on attention probabilities (disables the fused CPU kernel)
    bias: bool = False  # biases in Linear/LayerNorm (GPT-2 had them; modern LMs drop them)
    pos_emb: str = "learned"  # "learned" | "rope"
    init: str = "gpt2"  # see INIT_SCHEMES
    init_std: float = 0.02
    attn_impl: str = "sdpa"  # "sdpa" (fused) | "math" (explicit softmax, can return weights)
    tie_weights: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class LayerNorm(nn.Module):
    """LayerNorm with optional bias (torch's only gained ``bias=False`` in 2.1)."""

    def __init__(self, dim: int, bias: bool) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding (Su et al. 2021), applied to q and k."""

    def __init__(self, head_dim: int, max_len: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)  # (T, hd/2)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        # x: (B, H, T, hd)
        T = x.size(-2)
        cos = self.cos[offset : offset + T].to(x.dtype)
        sin = self.sin[offset : offset + T].to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return out.flatten(-2)


class SelfAttention(nn.Module):
    """Multi-head self-attention with an optional KV cache for generation."""

    def __init__(self, cfg: ModelConfig, causal: bool) -> None:
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.causal = causal
        self.n_head = cfg.n_head
        self.head_dim = cfg.head_dim
        self.attn_impl = cfg.attn_impl
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.is_residual_proj = True  # scaled init in GPT-2 scheme
        self.attn_dropout = cfg.attn_dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.block_size) if cfg.pos_emb == "rope" else None
        self.last_attn: torch.Tensor | None = None  # filled when record_attn is set
        self.record_attn = False

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        offset = 0 if kv_cache is None else kv_cache[0].size(2)
        if self.rope is not None:
            q, k = self.rope(q, offset), self.rope(k, offset)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v) if use_cache else None

        S = k.size(2)  # total key length
        # With a cache, query i (absolute position offset+i) may see keys 0..offset+i.
        causal_now = self.causal and T > 1
        dropout_p = self.attn_dropout if self.training else 0.0
        if self.attn_impl == "sdpa" and not self.record_attn:
            if causal_now and offset == 0:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
            elif causal_now:
                mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=offset)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout_p)
            else:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        else:
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if causal_now:
                mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=offset)
                att = att.masked_fill(~mask, float("-inf"))
            att = F.softmax(att.float(), dim=-1).to(q.dtype)
            if self.record_attn:
                self.last_attn = att.detach()
            if dropout_p > 0:
                att = F.dropout(att, p=dropout_p)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y, new_cache


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.c_proj.is_residual_proj = True
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate="tanh")))


class Block(nn.Module):
    """Pre-LayerNorm transformer block: x + Attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, cfg: ModelConfig, causal: bool) -> None:
        super().__init__()
        self.ln_1 = LayerNorm(cfg.n_embd, cfg.bias)
        self.attn = SelfAttention(cfg, causal)
        self.ln_2 = LayerNorm(cfg.n_embd, cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x, kv_cache=None, use_cache=False):
        a, new_cache = self.attn(self.ln_1(x), kv_cache, use_cache)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, new_cache


def init_weights(model: nn.Module, cfg: ModelConfig) -> None:
    """Apply one of the initialisation schemes compared in the init ablation.

    gpt2          N(0, std) for Linear/Embedding, zero biases, and residual output
                  projections scaled by 1/sqrt(2 * n_layer) (Radford et al. 2019),
                  so the residual stream variance does not grow with depth.
    normal        N(0, std) everywhere, no residual scaling.
    xavier        Glorot-uniform Linear weights, N(0, std) embeddings.
    torch_default leave PyTorch defaults: Kaiming-uniform(a=sqrt 5) Linear,
                  N(0, 1) Embedding. With tied input/output embeddings this gives
                  very large initial logits, which is what the ablation probes.
    """
    scheme, std = cfg.init, cfg.init_std
    if scheme not in INIT_SCHEMES:
        raise ValueError(f"unknown init {scheme!r}; choose from {INIT_SCHEMES}")
    if scheme == "torch_default":
        return
    resid_std = std / math.sqrt(2 * cfg.n_layer)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if scheme == "xavier":
                nn.init.xavier_uniform_(m.weight)
            elif scheme == "gpt2" and getattr(m, "is_residual_proj", False):
                nn.init.normal_(m.weight, 0.0, resid_std)
            else:
                nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, std)
