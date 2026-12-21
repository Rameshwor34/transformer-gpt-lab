import math

import pytest
import torch

from tglab.models import GPT, MiniBERT, ModelConfig
from tglab.models.common import RotaryEmbedding


def cfg(**kw):
    base = dict(vocab_size=97, block_size=32, n_layer=2, n_head=4, n_embd=32)
    base.update(kw)
    return ModelConfig(**base)


@pytest.mark.parametrize("pos_emb", ["learned", "rope"])
@pytest.mark.parametrize("attn_impl", ["sdpa", "math"])
def test_gpt_is_causal(pos_emb, attn_impl):
    m = GPT(cfg(pos_emb=pos_emb, attn_impl=attn_impl)).eval()
    x = torch.randint(0, 97, (2, 16))
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % 97
    a, _ = m(x)
    b, _ = m(x2)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)
    assert not torch.allclose(a[:, 10:], b[:, 10:], atol=1e-5)


def test_bert_is_bidirectional():
    m = MiniBERT(cfg()).eval()
    x = torch.randint(0, 97, (1, 16))
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % 97
    a, _ = m(x)
    b, _ = m(x2)
    assert not torch.allclose(a[0, 0], b[0, 0], atol=1e-6)


def test_sdpa_matches_math():
    torch.manual_seed(0)
    m1 = GPT(cfg(attn_impl="sdpa")).eval()
    m2 = GPT(cfg(attn_impl="math")).eval()
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 97, (3, 20))
    assert torch.allclose(m1(x)[0], m2(x)[0], atol=1e-5)


def test_initial_loss_near_uniform():
    m = GPT(cfg(vocab_size=500, n_embd=64))
    x, y = torch.randint(0, 500, (2, 8, 32))
    _, loss = m(x, y)
    assert abs(loss.item() - math.log(500)) < 0.3


def test_torch_default_init_starts_far_from_uniform():
    m = GPT(cfg(vocab_size=500, n_embd=64, init="torch_default"))
    x, y = torch.randint(0, 500, (2, 8, 32))
    _, loss = m(x, y)
    assert loss.item() > math.log(500) + 1.0


def test_param_count_formula():
    c = cfg(n_layer=3, n_embd=48, n_head=4)
    m = GPT(c)
    d, L = c.n_embd, c.n_layer
    expected = L * (12 * d * d + 2 * d) + d  # blocks + final LN, no biases
    assert m.num_params(non_embedding=True) == expected
    assert m.num_params() == expected + c.vocab_size * d + c.block_size * d  # tied head


@pytest.mark.parametrize("pos_emb", ["learned", "rope"])
def test_kv_cache_generation_matches_full_recompute(pos_emb):
    torch.manual_seed(1)
    m = GPT(cfg(pos_emb=pos_emb)).eval()
    x = torch.randint(0, 97, (2, 5))
    a = m.generate(x, 20, temperature=0.0, use_cache=True)
    b = m.generate(x, 20, temperature=0.0, use_cache=False)
    assert torch.equal(a, b)


def test_generation_past_block_size():
    m = GPT(cfg(block_size=8)).eval()
    out = m.generate(torch.zeros(1, 3, dtype=torch.long), 20, temperature=0.0)
    assert out.shape == (1, 23)


def test_rope_is_relative():
    rope = RotaryEmbedding(8, 64)
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, 1, 8)

    def score(i, j):
        return (rope(q, i) * rope(k, j)).sum().item()

    assert abs(score(3, 1) - score(13, 11)) < 1e-5


def test_top_p_filter():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    out = GPT._filter_logits(logits, None, 0.7)
    assert torch.isfinite(out[0, :2]).all() and torch.isinf(out[0, 2:]).all()
    out = GPT._filter_logits(logits, 1, None)
    assert torch.isfinite(out).sum() == 1


def test_gpt_overfits_one_batch():
    torch.manual_seed(0)
    m = GPT(cfg(n_embd=64))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(0, 97, (4, 32))
    for _ in range(150):
        _, loss = m(x[:, :-1], x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.3


def test_bert_mlm_loss_only_on_masked():
    m = MiniBERT(cfg())
    x = torch.randint(0, 97, (2, 16))
    labels = torch.full_like(x, -100)
    labels[0, 3] = 5
    logits, loss = m(x, labels)
    assert logits.shape == (1, 97) and torch.isfinite(loss)
