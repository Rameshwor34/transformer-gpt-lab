"""Corpus download + preparation into flat uint16 token shards.

Each prepared dataset directory contains::

    tokenizer.json   byte-level BPE trained on the *train* split only
    train.bin        uint16 token ids, documents joined by <|endoftext|>
    val.bin          same for the held-out split
    meta.json        token/byte counts (bits-per-byte needs bytes/token),
                     source URLs and sha256 of the downloaded files

Corpora:

* ``tinystories``  TinyStoriesV2-GPT4 (Eldan & Li, 2023) from the Hugging Face Hub.
                   ``max_train_bytes`` takes a prefix subset.
* ``openwebtext``  OpenWebText via the optional ``datasets`` package (streaming),
                   first ``max_docs`` documents, ``val_fraction`` held out.
* ``gutenberg``    the 18 Project Gutenberg books shipped with NLTK; the last
                   ``val_fraction`` of every book is held out, so train and val
                   share a distribution.
* ``shakespeare``  Tiny Shakespeare (Karpathy, char-rnn), last 10% held out.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..tokenizer import EOT, BPETokenizer

URLS = {
    "tinystories_train": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
    "tinystories_valid": "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    "gutenberg": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip",
    "shakespeare": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
    tmp.rename(dest)
    return dest


# ----------------------------------------------------------------- loaders
@dataclass
class Splits:
    train: list[str]
    val: list[str]
    sources: dict[str, str]


def split_eot_documents(text: str) -> list[str]:
    """Split a file whose documents are separated by ``<|endoftext|>``."""
    return [d.strip() for d in text.split(EOT) if d.strip()]


def load_tinystories(raw_dir: Path, max_train_bytes: int | None = None) -> Splits:
    tr = download(URLS["tinystories_train"], raw_dir / "TinyStoriesV2-GPT4-train.txt")
    va = download(URLS["tinystories_valid"], raw_dir / "TinyStoriesV2-GPT4-valid.txt")
    with open(tr, encoding="utf-8") as f:
        train_text = f.read(max_train_bytes) if max_train_bytes else f.read()
    if max_train_bytes:  # drop the partial last story
        cut = train_text.rfind(EOT)
        train_text = train_text[:cut] if cut > 0 else train_text
    val_text = va.read_text(encoding="utf-8")
    return Splits(
        split_eot_documents(train_text),
        split_eot_documents(val_text),
        {
            "train": URLS["tinystories_train"],
            "valid": URLS["tinystories_valid"],
            "train_sha256": sha256_file(tr),
            "valid_sha256": sha256_file(va),
        },
    )


def load_gutenberg(raw_dir: Path, val_fraction: float = 0.05) -> Splits:
    zpath = download(URLS["gutenberg"], raw_dir / "gutenberg.zip")
    train, val = [], []
    with zipfile.ZipFile(zpath) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".txt"):
                continue
            raw_bytes = z.read(name)
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text = raw_bytes.decode("latin-1")
            # cut at a paragraph boundary near the split point
            cut = int(len(text) * (1 - val_fraction))
            nl = text.find("\n\n", cut)
            cut = nl if 0 < nl < len(text) - 1000 else cut
            train.append(text[:cut].strip())
            val.append(text[cut:].strip())
    return Splits(train, val, {"zip": URLS["gutenberg"], "zip_sha256": sha256_file(zpath)})


def load_shakespeare(raw_dir: Path, val_fraction: float = 0.1) -> Splits:
    p = download(URLS["shakespeare"], raw_dir / "tinyshakespeare.txt")
    text = p.read_text(encoding="utf-8")
    cut = int(len(text) * (1 - val_fraction))
    return Splits([text[:cut]], [text[cut:]], {"txt": URLS["shakespeare"], "sha256": sha256_file(p)})


def load_tinystories_local(path: Path, val_fraction: float = 0.1) -> Splits:
    """A single local TinyStories file (e.g. TinyStoriesV2-GPT4-valid.txt), split by story.

    Used when the Hugging Face Hub is unreachable: the last ``val_fraction`` of the
    stories (in file order) is held out, the rest is used for training.
    """
    docs = split_eot_documents(Path(path).read_text(encoding="utf-8"))
    n_val = max(1, int(len(docs) * val_fraction))
    return Splits(
        docs[:-n_val],
        docs[-n_val:],
        {"file": Path(path).name, "sha256": sha256_file(Path(path)), "val_fraction": str(val_fraction)},
    )


def load_openwebtext(max_docs: int = 100_000, val_fraction: float = 0.01) -> Splits:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("pip install 'tglab[hf]' to use openwebtext") from e
    ds = load_dataset("Skylion007/openwebtext", split="train", streaming=True)
    docs: list[str] = []
    for ex in ds:
        docs.append(ex["text"])
        if len(docs) >= max_docs:
            break
    n_val = max(1, int(len(docs) * val_fraction))
    return Splits(docs[n_val:], docs[:n_val], {"hf": "Skylion007/openwebtext", "docs": str(max_docs)})


# ------------------------------------------------------------- tokenizing
_WORKER_TOK: BPETokenizer | None = None


def _init_worker(tok_path: str) -> None:
    global _WORKER_TOK
    _WORKER_TOK = BPETokenizer.load(tok_path)


def _encode_docs(docs: list[str]) -> list[int]:
    assert _WORKER_TOK is not None
    out: list[int] = []
    eot = _WORKER_TOK.eot_id
    for d in docs:
        out.extend(_WORKER_TOK.encode_ordinary(d))
        out.append(eot)
    return out


def _batches(docs: list[str], n: int) -> Iterator[list[str]]:
    for i in range(0, len(docs), n):
        yield docs[i : i + n]


def encode_documents(docs: list[str], tok: BPETokenizer, tok_path: Path, workers: int = 1) -> np.ndarray:
    if workers <= 1 or len(docs) < 64:
        ids: list[int] = []
        for d in docs:
            ids.extend(tok.encode_ordinary(d))
            ids.append(tok.eot_id)
        return np.asarray(ids, dtype=np.uint16)
    parts: list[list[int]] = []
    with Pool(workers, initializer=_init_worker, initargs=(str(tok_path),)) as pool:
        for chunk in pool.imap(_encode_docs, _batches(docs, 2048), chunksize=1):
            parts.append(chunk)
    return np.concatenate([np.asarray(p, dtype=np.uint16) for p in parts])


def prepare(
    corpus: str,
    out_dir: str | Path,
    vocab_size: int = 8192,
    raw_dir: str | Path = "data/raw",
    tokenizer_train_bytes: int = 200_000_000,
    max_train_bytes: int | None = None,
    max_docs: int = 100_000,
    workers: int = 1,
    local_file: str | Path | None = None,
) -> dict:
    """Download ``corpus``, train a BPE tokenizer on its train split, write shards."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = Path(raw_dir)
    t0 = time.time()
    if corpus == "tinystories_local":
        if local_file is None:
            raise ValueError("tinystories_local needs local_file")
        sp = load_tinystories_local(Path(local_file))
    elif corpus == "tinystories":
        sp = load_tinystories(raw / "tinystories", max_train_bytes)
    elif corpus == "gutenberg":
        sp = load_gutenberg(raw / "gutenberg")
    elif corpus == "shakespeare":
        sp = load_shakespeare(raw / "shakespeare")
    elif corpus == "openwebtext":
        sp = load_openwebtext(max_docs)
    else:
        raise ValueError(f"unknown corpus {corpus!r}")

    # Tokenizer is trained on (a prefix of) the train split only.
    budget, tok_texts = tokenizer_train_bytes, []
    for d in sp.train:
        if budget <= 0:
            break
        tok_texts.append(d[:budget])
        budget -= len(d)
    t1 = time.time()
    tok = BPETokenizer.train(tok_texts, vocab_size)
    tok_path = out / "tokenizer.json"
    tok.save(tok_path)
    t2 = time.time()

    assert tok.vocab_size <= 65535, "uint16 shards need vocab < 65536"
    meta: dict = {"corpus": corpus, "vocab_size": tok.vocab_size, "sources": sp.sources}
    for name, docs in (("train", sp.train), ("val", sp.val)):
        arr = encode_documents(docs, tok, tok_path, workers)
        arr.tofile(out / f"{name}.bin")
        n_bytes = sum(len(d.encode("utf-8")) for d in docs)
        meta[name] = {
            "documents": len(docs),
            "tokens": int(arr.size),
            "bytes": int(n_bytes),
            # bits/byte = mean_token_loss / ln 2 * tokens_per_byte (EOT tokens included,
            # since predicting document ends is part of the modelling task)
            "tokens_per_byte": arr.size / max(1, n_bytes),
        }
    meta["timing_s"] = {"load": t1 - t0, "tokenizer": t2 - t1, "encode": time.time() - t2}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta
