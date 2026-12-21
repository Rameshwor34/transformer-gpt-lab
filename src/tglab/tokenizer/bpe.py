"""Byte-level Byte-Pair-Encoding tokenizer, written from scratch.

Design (follows GPT-2 / GPT-4 style byte-level BPE, Sennrich et al. 2016):

* The base alphabet is the 256 byte values, so every string is encodable and
  there is no <unk> token.
* Text is first split into "chunks" with a regex pre-tokenizer (the cl100k
  pattern by default). Merges never cross chunk boundaries, which keeps
  words, numbers, punctuation and whitespace runs from fusing.
* Training counts unique chunks once, then repeatedly merges the most frequent
  adjacent pair. Pair counts are updated incrementally and the best pair is
  found with a lazily invalidated max-heap, so each merge costs time
  proportional to the chunks that contain the pair, not to the corpus.
* Ties are broken deterministically (highest count, then the smallest pair of
  ids), so training is reproducible bit-for-bit.
* Special tokens (``<|endoftext|>``, ``<|mask|>``, ``<|pad|>``) get ids after
  the merges and are never produced by merging ordinary text.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import regex as re

# GPT-4 (cl100k_base) pre-tokenization pattern.
CL100K_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*"""
    r"""|\s*[\r\n]|\s+(?!\S)|\s+"""
)
# GPT-2 pre-tokenization pattern.
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

EOT = "<|endoftext|>"
MASK = "<|mask|>"
PAD = "<|pad|>"
DEFAULT_SPECIALS = (EOT, MASK, PAD)

Pair = tuple[int, int]


def _merge_word(word: Sequence[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` (left to right)."""
    a, b = pair
    out: list[int] = []
    i, n = 0, len(word)
    while i < n:
        if i < n - 1 and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


def _pairs(word: Sequence[int]) -> Iterable[Pair]:
    return zip(word, word[1:], strict=False)


class BPETokenizer:
    """Byte-level BPE with regex pre-tokenization and special tokens."""

    def __init__(
        self,
        merges: list[Pair] | None = None,
        special_tokens: Sequence[str] = DEFAULT_SPECIALS,
        pattern: str = CL100K_PATTERN,
    ) -> None:
        self.pattern = pattern
        self._re = re.compile(pattern)
        self.merges: list[Pair] = list(merges or [])
        self.ranks: dict[Pair, int] = {p: 256 + i for i, p in enumerate(self.merges)}
        # id -> bytes
        self.vocab: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        base = len(self.vocab)
        self.special_tokens: dict[str, int] = {s: base + i for i, s in enumerate(special_tokens)}
        self.inverse_special = {i: s for s, i in self.special_tokens.items()}
        self._special_re = (
            re.compile("(" + "|".join(re.escape(s) for s in special_tokens) + ")") if special_tokens else None
        )
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ props
    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    @property
    def eot_id(self) -> int:
        return self.special_tokens[EOT]

    @property
    def mask_id(self) -> int:
        return self.special_tokens[MASK]

    @property
    def pad_id(self) -> int:
        return self.special_tokens[PAD]

    # --------------------------------------------------------------- training
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        special_tokens: Sequence[str] = DEFAULT_SPECIALS,
        pattern: str = CL100K_PATTERN,
        min_frequency: int = 2,
        verbose: bool = False,
    ) -> BPETokenizer:
        """Learn ``vocab_size - 256 - len(special_tokens)`` merges from ``texts``.

        Special-token strings inside the texts are treated as hard boundaries
        and are not learned as ordinary bytes.
        """
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError("vocab_size too small for 256 bytes + special tokens")
        pat = re.compile(pattern)
        special_re = re.compile("|".join(re.escape(s) for s in special_tokens)) if special_tokens else None

        chunk_counts: Counter[str] = Counter()
        for text in texts:
            parts = special_re.split(text) if special_re else [text]
            for part in parts:
                chunk_counts.update(pat.findall(part))

        words: list[list[int]] = []
        counts: list[int] = []
        for chunk, c in chunk_counts.items():
            ids = list(chunk.encode("utf-8"))
            if len(ids) >= 2:
                words.append(ids)
                counts.append(c)

        pair_counts: dict[Pair, int] = defaultdict(int)
        where: dict[Pair, set[int]] = defaultdict(set)
        for wi, (w, c) in enumerate(zip(words, counts, strict=True)):
            for p in _pairs(w):
                pair_counts[p] += c
                where[p].add(wi)

        heap = [(-c, p[0], p[1]) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges: list[Pair] = []
        next_id = 256
        while len(merges) < n_merges and heap:
            negc, a, b = heapq.heappop(heap)
            pair = (a, b)
            cur = pair_counts.get(pair, 0)
            if cur != -negc:  # stale heap entry
                if cur > 0:
                    heapq.heappush(heap, (-cur, a, b))
                continue
            if cur < min_frequency:
                break
            merges.append(pair)
            delta: dict[Pair, int] = defaultdict(int)
            for wi in list(where.pop(pair, ())):
                old = words[wi]
                new = _merge_word(old, pair, next_id)
                if len(new) == len(old):
                    continue
                c = counts[wi]
                for p in _pairs(old):
                    delta[p] -= c
                for p in _pairs(new):
                    delta[p] += c
                    where[p].add(wi)
                words[wi] = new
            for p, d in delta.items():
                if d == 0:
                    continue
                nc = pair_counts[p] + d
                if nc <= 0:
                    pair_counts.pop(p, None)
                else:
                    pair_counts[p] = nc
                    heapq.heappush(heap, (-nc, p[0], p[1]))
            pair_counts.pop(pair, None)
            if verbose and len(merges) % 500 == 0:
                print(f"merge {len(merges)}/{n_merges}: {pair} count={cur}")
            next_id += 1

        return cls(merges=merges, special_tokens=special_tokens, pattern=pattern)

    # --------------------------------------------------------------- encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        ranks = self.ranks
        while len(ids) >= 2:
            best_rank, best_pair = None, None
            for p in _pairs(ids):
                r = ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pair = r, p
            if best_pair is None:
                break
            ids = _merge_word(ids, best_pair, best_rank)
        if len(self._cache) < 1_000_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating special-token strings as plain text."""
        out: list[int] = []
        for chunk in self._re.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, allowed_special: bool = True) -> list[int]:
        """Encode text. If ``allowed_special`` the special strings map to their ids."""
        if not allowed_special or self._special_re is None:
            return self.encode_ordinary(text)
        out: list[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            sid = self.special_tokens.get(part)
            if sid is not None:
                out.append(sid)
            else:
                out.extend(self.encode_ordinary(part))
        return out

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        parts = []
        for i in ids:
            if i in self.inverse_special:
                parts.append(self.inverse_special[i].encode("utf-8"))
            else:
                parts.append(self.vocab[i])
        return b"".join(parts)

    def decode(self, ids: Iterable[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def token_str(self, i: int) -> str:
        return self.decode([i])

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        payload = {
            "type": "byte-level-bpe",
            "pattern": self.pattern,
            "merges": [list(p) for p in self.merges],
            "special_tokens": list(self.special_tokens),
        }
        Path(path).write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        payload = json.loads(Path(path).read_text())
        return cls(
            merges=[tuple(p) for p in payload["merges"]],
            special_tokens=payload["special_tokens"],
            pattern=payload["pattern"],
        )
