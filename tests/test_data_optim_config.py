import numpy as np
import pytest
import torch

from tglab.config import load_config
from tglab.data import iter_eval_windows, mask_tokens, sample_lm_batch
from tglab.data.corpora import split_eot_documents
from tglab.models import GPT, ModelConfig
from tglab.optim import SCHEDULES, build_optimizer, lr_at


def test_lm_batch_is_shifted():
    data = np.arange(1000, dtype=np.uint16)
    x, y = sample_lm_batch(data, 4, 16, np.random.default_rng(0))
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert torch.equal(y - x, torch.ones_like(x))


def test_eval_windows_cover_split_once():
    data = np.arange(101, dtype=np.uint16)
    ys = torch.cat([y.flatten() for _, y in iter_eval_windows(data, 10, 3)])
    assert ys.tolist() == list(range(1, 101))


def test_mask_tokens_statistics():
    g = torch.Generator().manual_seed(0)
    toks = torch.randint(0, 1000, (64, 256))
    toks[:, ::50] = 1001  # special token, never a target
    inp, lab = mask_tokens(toks, mask_id=1002, n_ordinary=1000, special_ids=[1001, 1002], generator=g)
    sel = lab != -100
    assert 0.13 < sel.float().mean() < 0.17
    assert not sel[toks == 1001].any()
    frac_mask = (inp[sel] == 1002).float().mean()
    frac_same = (inp[sel] == toks[sel]).float().mean()
    assert 0.77 < frac_mask < 0.83
    assert 0.08 < frac_same < 0.13  # ~10% unchanged (+ rare random==original)
    assert torch.equal(inp[~sel], toks[~sel])


def test_split_eot_documents():
    assert split_eot_documents("a<|endoftext|>\nb<|endoftext|>  ") == ["a", "b"]


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_schedules_are_bounded(schedule):
    lrs = [lr_at(s, 1000, 1e-3, schedule, 100, 0.1) for s in range(1000)]
    assert max(lrs) <= 1e-3 + 1e-12 and min(lrs) > 0


def test_schedule_shapes():
    assert lr_at(0, 1000, 1.0, "cosine", 100) == pytest.approx(0.01)
    assert lr_at(99, 1000, 1.0, "cosine", 100) == pytest.approx(1.0)
    assert lr_at(999, 1000, 1.0, "cosine", 100, 0.1) == pytest.approx(0.1, abs=1e-3)
    assert lr_at(500, 1000, 1.0, "wsd", 100, 0.1, 0.2) == 1.0
    assert lr_at(999, 1000, 1.0, "wsd", 100, 0.1, 0.2) == pytest.approx(0.1, abs=0.01)
    assert lr_at(0, 1000, 1.0, "constant", 100) == 1.0
    assert lr_at(399, 1000, 1.0, "inverse_sqrt", 100) == pytest.approx(0.5)


def test_no_weight_decay_on_norms_and_biases():
    m = GPT(ModelConfig(vocab_size=50, block_size=8, n_layer=1, n_head=2, n_embd=16, bias=True))
    opt = build_optimizer(m, 1e-3, 0.1, (0.9, 0.95))
    decay, no_decay = opt.param_groups
    assert all(p.dim() >= 2 for p in decay["params"])
    assert all(p.dim() == 1 for p in no_decay["params"])
    n = len({id(p) for p in m.parameters()})
    assert len(decay["params"]) + len(no_decay["params"]) == n


def test_config_overrides_and_inheritance(tmp_path):
    (tmp_path / "base.yaml").write_text("task: gpt\nmodel: {n_head: 4, n_embd: 64}\ntrain: {lr: 0.001}\n")
    (tmp_path / "child.yaml").write_text("base: base.yaml\nname: c\nmodel: {n_head: 8}\n")
    c = load_config(tmp_path / "child.yaml", ["train.lr=3e-4", "model.init=normal"])
    assert c.model.n_head == 8 and c.model.n_embd == 64
    assert c.train.lr == pytest.approx(3e-4) and c.model.init == "normal" and c.name == "c"
    with pytest.raises(KeyError):
        load_config(tmp_path / "child.yaml", ["model.nonsense=1"])


def test_prepare_tinystories_local_file(tmp_path):
    import json

    from tglab.data import load_token_data, prepare

    stories = [f"Once upon a time there was a cat named Tom number {i}. Tom liked milk." for i in range(50)]
    f = tmp_path / "TinyStoriesV2-GPT4-valid.txt"
    f.write_text("\n<|endoftext|>\n".join(stories) + "\n<|endoftext|>\n", encoding="utf-8")
    meta = prepare("tinystories_local", tmp_path / "ts", vocab_size=300, local_file=f)
    assert meta["train"]["documents"] == 45 and meta["val"]["documents"] == 5
    d = load_token_data(tmp_path / "ts")
    eot = json.loads((tmp_path / "ts" / "tokenizer.json").read_text())["special_tokens"].index(
        "<|endoftext|>"
    )
    assert (d.val == 256 + (300 - 256 - 3) + eot).sum() == 5  # one end-of-text per held-out story
