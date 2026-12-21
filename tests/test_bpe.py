import random

import regex as re

from tglab.tokenizer import EOT, MASK, BPETokenizer
from tglab.tokenizer.bpe import CL100K_PATTERN, _merge_word

from .conftest import CORPUS


def test_first_merge_is_most_frequent_pair():
    # Wikipedia's BPE example: "aa" is the most frequent pair in "aaabdaaabac".
    tok = BPETokenizer.train(
        ["aaabdaaabac"],
        vocab_size=256 + 3 + 1,
        special_tokens=[EOT, MASK, "<|pad|>"],
        pattern=r".+",
        min_frequency=1,
    )
    assert tok.merges[0] == (ord("a"), ord("a"))


def test_merge_word_non_overlapping():
    assert _merge_word([1, 1, 1], (1, 1), 9) == [9, 1]
    assert _merge_word([1, 2, 1, 2], (1, 2), 9) == [9, 9]


def test_roundtrip_unicode(tokenizer):
    rng = random.Random(0)
    alphabet = "abc xyz ÄÖü नेपाल 日本語 🙂\n\t,.!?'0123456789"
    for _ in range(200):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        assert tokenizer.decode(tokenizer.encode(s)) == s


def test_training_is_deterministic():
    a = BPETokenizer.train(CORPUS, vocab_size=350)
    b = BPETokenizer.train(list(CORPUS), vocab_size=350)
    assert a.merges == b.merges


def test_vocab_size_and_specials(tokenizer):
    assert tokenizer.vocab_size == 400
    assert tokenizer.eot_id == 397 and tokenizer.mask_id == 398 and tokenizer.pad_id == 399
    ids = tokenizer.encode(f"hello{EOT}world")
    assert tokenizer.eot_id in ids
    plain = tokenizer.encode(f"hello{EOT}world", allowed_special=False)
    assert tokenizer.eot_id not in plain
    assert tokenizer.decode(plain) == f"hello{EOT}world"


def test_merges_compress(tokenizer):
    text = CORPUS[0]
    assert len(tokenizer.encode(text)) < len(text.encode()) / 2


def test_tokens_never_cross_pretokenizer_chunks(tokenizer):
    pat = re.compile(CL100K_PATTERN)
    for i in range(256, len(tokenizer.vocab)):
        s = tokenizer.vocab[i].decode("utf-8", errors="ignore")
        if s:
            assert len(pat.findall(s)) == 1, s


def test_save_load(tmp_path, tokenizer):
    p = tmp_path / "tok.json"
    tokenizer.save(p)
    t2 = BPETokenizer.load(p)
    s = "Lily kicked the big red ball. 🙂"
    assert t2.encode(s) == tokenizer.encode(s)
    assert t2.vocab_size == tokenizer.vocab_size
