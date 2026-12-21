"""Per-head attention statistics of a trained GPT on held-out text.

For every layer/head we measure, averaged over query positions of real
validation windows:

* entropy of the attention distribution (nats), compared with the entropy of
  uniform causal attention, and
* mean attention distance |i - j| weighted by the attention probability.

Low-entropy, distance~1 heads are "previous-token" heads; low-entropy heads
that look far back are candidates for induction/copy heads (Olsson et al. 2022).

    python scripts/analyze_attention.py runs/gpt-14m-gutenberg --out results/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from tglab.checkpoint import load_run  # noqa: E402
from tglab.data import iter_eval_windows, load_token_data  # noqa: E402


@torch.no_grad()
def head_stats(model, windows: torch.Tensor):
    for b in model.blocks:
        b.attn.record_attn = True
    model(windows)
    T = windows.size(1)
    i = torch.arange(T)[:, None].float()
    j = torch.arange(T)[None, :].float()
    dist = (i - j).clamp(min=0)
    ent, d = [], []
    for b in model.blocks:
        a = b.attn.last_attn.float()  # (B, H, T, T)
        e = -(a * torch.log(a.clamp_min(1e-12))).sum(-1)  # (B, H, T)
        ent.append(e[:, :, 1:].mean(dim=(0, 2)))
        d.append((a * dist).sum(-1)[:, :, 1:].mean(dim=(0, 2)))
        b.attn.record_attn = False
    uniform = torch.log(torch.arange(2, T + 1).float()).mean().item()
    return torch.stack(ent).numpy(), torch.stack(d).numpy(), uniform


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--windows", type=int, default=16)
    a = ap.parse_args()
    cfg, model, tok = load_run(a.run_dir)
    data = load_token_data(cfg.data_dir)
    x, _ = next(iter_eval_windows(data.val, cfg.model.block_size, a.windows))
    ent, dist, uniform = head_stats(model, x)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, m, title, cmap in (
        (axs[0], ent, f"attention entropy, nats (uniform = {uniform:.2f})", "Blues"),
        (axs[1], dist, "mean attention distance, tokens", "Oranges"),
    ):
        im = ax.imshow(m, cmap=cmap, aspect="auto")
        ax.set_xlabel("head")
        ax.set_ylabel("layer")
        ax.set_xticks(range(m.shape[1]))
        ax.set_yticks(range(m.shape[0]))
        ax.set_title(title, loc="left", fontsize=10)
        for (r, c), v in np.ndenumerate(m):
            ax.text(
                c,
                r,
                f"{v:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if v > (m.max() + m.min()) / 2 else "#191919",
            )
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle(
        f"{cfg.name}: per-head attention on held-out text", x=0.01, ha="left", fontweight="bold", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(out / "attention_heads.png", dpi=160)
    stats = {"entropy": ent.tolist(), "mean_distance": dist.tolist(), "uniform_entropy": uniform}
    (out / "attention_heads.json").write_text(json.dumps(stats, indent=2))
    prev = [(int(r), int(c)) for (r, c), v in np.ndenumerate(dist) if v < 1.5]
    print(f"heads with mean distance < 1.5 tokens (previous-token-like): {prev}")


if __name__ == "__main__":
    main()
