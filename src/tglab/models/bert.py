"""Mini-BERT encoder trained with masked language modelling (Devlin et al. 2019).

Same pre-LN blocks as the GPT but with bidirectional attention. The MLM head
follows BERT: Linear -> GELU -> LayerNorm -> decoder tied to the token
embedding, plus a per-token output bias. Next-sentence prediction is omitted,
as in RoBERTa (Liu et al. 2019), which found it does not help.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import Block, LayerNorm, ModelConfig, init_weights


class MiniBERT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos_emb == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg, causal=False) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(cfg.n_embd, cfg.bias)
        # MLM head
        self.head_dense = nn.Linear(cfg.n_embd, cfg.n_embd, bias=True)
        self.head_ln = LayerNorm(cfg.n_embd, True)
        self.decoder = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.decoder_bias = nn.Parameter(torch.zeros(cfg.vocab_size))
        if cfg.tie_weights:
            self.decoder.weight = self.wte.weight
        init_weights(self, cfg)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.wte.weight.numel()
            if self.wpe is not None:
                n -= self.wpe.weight.numel()
        return n

    def encode(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if self.cfg.block_size < T:
            raise ValueError(f"sequence length {T} > block_size {self.cfg.block_size}")
        x = self.wte(idx)
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(T, device=idx.device))
        x = self.drop(x)
        for block in self.blocks:
            x, _ = block(x)
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor, labels: torch.Tensor | None = None):
        h = self.encode(idx)
        if labels is not None:
            # Only run the (vocab-sized) head on the ~15% masked positions.
            sel = labels != -100
            hs = h[sel]
            logits = self._head(hs)
            loss = F.cross_entropy(logits.float(), labels[sel])
            return logits, loss
        return self._head(h), None

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        h = self.head_ln(F.gelu(self.head_dense(h), approximate="tanh"))
        return self.decoder(h) + self.decoder_bias

    @torch.no_grad()
    def fill_mask(self, idx: torch.Tensor, mask_id: int, top_k: int = 5):
        """Return top-k (ids, probs) for every ``mask_id`` position in ``idx`` (B=1)."""
        was = self.training
        self.eval()
        logits, _ = self(idx)
        self.train(was)
        pos = (idx[0] == mask_id).nonzero().flatten()
        probs = F.softmax(logits[0, pos].float(), dim=-1)
        top = probs.topk(top_k, dim=-1)
        return pos.tolist(), top.indices.tolist(), top.values.tolist()
