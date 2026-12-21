"""Decoder-only GPT (Radford et al. 2018/2019), written from scratch.

Token + (learned or rotary) position embeddings -> N pre-LN causal blocks ->
final LayerNorm -> LM head tied to the token embedding (Press & Wolf 2017).
Generation supports temperature, top-k, nucleus (top-p) sampling and a
key/value cache so each new token costs O(T) instead of O(T^2).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import Block, LayerNorm, ModelConfig, init_weights


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd) if cfg.pos_emb == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg, causal=True) for _ in range(cfg.n_layer)])
        self.ln_f = LayerNorm(cfg.n_embd, cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.wte.weight
        init_weights(self, cfg)

    # ----------------------------------------------------------- accounting
    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())  # tied weights counted once
        if non_embedding:
            n -= self.wte.weight.numel()
            if self.wpe is not None:
                n -= self.wpe.weight.numel()
        return n

    def flops_per_token(self, seq_len: int | None = None) -> float:
        """Training FLOPs/token ~ 6N + 12 L T d (Kaplan et al. 2020; PaLM appendix B)."""
        T = seq_len or self.cfg.block_size
        N = self.num_params(non_embedding=True) + self.cfg.vocab_size * self.cfg.n_embd  # + head
        return 6 * N + 12 * self.cfg.n_layer * T * self.cfg.n_embd

    # -------------------------------------------------------------- forward
    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list | None = None,
        use_cache: bool = False,
    ):
        B, T = idx.shape
        offset = 0 if not kv_caches or kv_caches[0] is None else kv_caches[0][0].size(2)
        if offset + T > self.cfg.block_size:
            raise ValueError(f"sequence length {offset + T} > block_size {self.cfg.block_size}")
        x = self.wte(idx)
        if self.wpe is not None:
            pos = torch.arange(offset, offset + T, device=idx.device)
            x = x + self.wpe(pos)
        x = self.drop(x)
        new_caches = []
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches else None
            x, c = block(x, cache, use_cache)
            new_caches.append(c)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )
        if use_cache:
            return logits, loss, new_caches
        return logits, loss

    # ----------------------------------------------------------- generation
    @staticmethod
    def _filter_logits(logits: torch.Tensor, top_k: int | None, top_p: float | None):
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1)
            cum = probs.cumsum(dim=-1)
            remove = cum - probs > top_p  # keep the smallest prefix with mass >= top_p
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
        return logits

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        use_cache: bool = True,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling. ``temperature == 0`` means greedy decoding."""
        was_training = self.training
        self.eval()
        caches = None
        out = idx
        for _ in range(max_new_tokens):
            # The cache is exact while the whole sequence fits in the context window;
            # past that we fall back to a sliding window without a cache.
            if use_cache and out.size(1) <= self.cfg.block_size:
                inp = out if caches is None else out[:, -1:]
                logits, _, caches = self(inp, kv_caches=caches, use_cache=True)
            else:
                logits, _ = self(out[:, -self.cfg.block_size :])
            logits = logits[:, -1, :].float()
            if temperature == 0.0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = self._filter_logits(logits / temperature, top_k, top_p)
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=generator)
            out = torch.cat([out, nxt], dim=1)
            if eos_id is not None and bool((nxt == eos_id).all()):
                break
        self.train(was_training)
        return out
