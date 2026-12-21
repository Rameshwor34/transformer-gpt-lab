import json

import numpy as np
import pytest
import torch

from tglab.tokenizer import BPETokenizer

CORPUS = [
    "Once upon a time there was a little girl named Lily. She loved to play in the park.",
    "One day, Lily saw a big red ball. She ran to the ball and kicked it high in the sky!",
    "Tom was a happy dog. He liked to run, jump and play with his friends every day.",
    "The sun was hot. The children went to the sea and swam until the evening came.",
] * 20


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


@pytest.fixture(scope="session")
def tokenizer():
    return BPETokenizer.train(CORPUS, vocab_size=400)


@pytest.fixture()
def data_dir(tmp_path, tokenizer):
    """A tiny prepared dataset directory (tokenizer + shards + meta)."""
    tokenizer.save(tmp_path / "tokenizer.json")
    ids = []
    for d in CORPUS:
        ids.extend(tokenizer.encode(d) + [tokenizer.eot_id])
    arr = np.asarray(ids, dtype=np.uint16)
    arr.tofile(tmp_path / "train.bin")
    arr[: len(arr) // 4].tofile(tmp_path / "val.bin")
    nbytes = sum(len(d.encode()) for d in CORPUS)
    meta = {
        "corpus": "toy",
        "vocab_size": tokenizer.vocab_size,
        "train": {"tokens": int(arr.size), "bytes": nbytes, "tokens_per_byte": arr.size / nbytes},
        "val": {"tokens": int(arr.size // 4), "bytes": nbytes // 4, "tokens_per_byte": arr.size / nbytes},
    }
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return tmp_path
