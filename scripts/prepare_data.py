"""Download a corpus, train the BPE tokenizer on its train split, write uint16 shards.

Examples:
    python scripts/prepare_data.py --corpus gutenberg --vocab-size 8192 --out data/gutenberg
    python scripts/prepare_data.py --corpus tinystories --vocab-size 8192 --out data/tinystories \
        --workers 8
"""

from __future__ import annotations

import argparse
import json

from tglab.data import prepare


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--corpus",
        choices=["tinystories", "tinystories_local", "openwebtext", "gutenberg", "shakespeare"],
        required=True,
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--tokenizer-train-bytes", type=int, default=200_000_000)
    ap.add_argument(
        "--max-train-bytes",
        type=int,
        default=None,
        help="TinyStories: use only this many bytes of the train file",
    )
    ap.add_argument("--max-docs", type=int, default=100_000, help="OpenWebText: documents to use")
    ap.add_argument("--local-file", default=None, help="tinystories_local: path to a TinyStories .txt file")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    meta = prepare(
        a.corpus,
        a.out,
        a.vocab_size,
        a.raw_dir,
        a.tokenizer_train_bytes,
        a.max_train_bytes,
        a.max_docs,
        a.workers,
        a.local_file,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
