import json

import pytest

from tglab.config import from_dict
from tglab.train import Trainer


@pytest.mark.parametrize("task", ["gpt", "bert"])
def test_end_to_end_tiny_run(tmp_path, data_dir, task):
    cfg = from_dict(
        {
            "task": task,
            "name": f"smoke-{task}",
            "data_dir": str(data_dir),
            "out_dir": str(tmp_path / "runs"),
            "model": {"block_size": 32, "n_layer": 2, "n_head": 2, "n_embd": 32},
            "train": {
                "batch_size": 8,
                "max_steps": 30,
                "eval_interval": 15,
                "eval_batches": 2,
                "log_interval": 5,
                "warmup_steps": 5,
                "lr": 3e-3,
                "dtype": "float32",
                "save_checkpoint": False,
            },
        }
    )
    summary = Trainer(cfg).fit()
    out = tmp_path / "runs" / f"smoke-{task}"
    assert not summary["diverged"]
    assert summary["final_val"]["loss"] < 6.0  # ln(400) = 5.99 at init
    lines = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert lines[0]["step"] == 0 and lines[-1]["step"] == 30
    assert (out / "samples.md").exists() and (out / "summary.json").exists()


def test_checkpoint_roundtrip_and_attention_stats(tmp_path, data_dir):
    import torch

    from tglab.checkpoint import load_run

    cfg = from_dict(
        {
            "task": "gpt",
            "name": "ck",
            "data_dir": str(data_dir),
            "out_dir": str(tmp_path),
            "model": {"block_size": 16, "n_layer": 1, "n_head": 2, "n_embd": 16},
            "train": {
                "batch_size": 4,
                "max_steps": 3,
                "eval_interval": 3,
                "eval_batches": 1,
                "dtype": "float32",
                "save_checkpoint": True,
            },
        }
    )
    tr = Trainer(cfg)
    tr.fit()
    _, model, tok = load_run(tmp_path / "ck")
    x = torch.randint(0, tok.vocab_size, (2, 16))
    assert torch.allclose(model(x)[0], tr.raw_model.eval()(x)[0], atol=1e-6)
    model.blocks[0].attn.record_attn = True
    model(x)
    a = model.blocks[0].attn.last_attn
    assert a.shape == (2, 2, 16, 16)
    assert torch.allclose(a.sum(-1), torch.ones(2, 2, 16), atol=1e-5)
    assert torch.all(a.triu(1) == 0)
