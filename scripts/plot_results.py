"""Turn run directories into the figures and tables used in the README.

    python scripts/plot_results.py --runs runs --out results

Copies the small per-run artefacts (config, metrics, summary, samples) into
``<out>/runs`` so results are versioned without checkpoints or token shards.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tglab.optim import SCHEDULES, lr_at  # noqa: E402

# Categorical slots in fixed order (validated light-mode palette), plus text inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
    }
)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def series(rows: list[dict], key: str, x: str = "tokens"):
    pts = [(r[x], r[key]) for r in rows if key in r and r[key] is not None]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def copy_run(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "metrics.jsonl", "summary.json", "samples.md"):
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)


# --------------------------------------------------------------- main runs
def plot_main(run: Path, out: Path, task: str) -> dict:
    rows = read_jsonl(run / "metrics.jsonl")
    summ = json.loads((run / "summary.json").read_text())
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    xt, yt = series(rows, "train_loss")
    xv, yv = series(rows, "val_loss")
    xe, ye = series(rows, "train_loss_ema")
    ax.plot(
        xe / 1e6, ye, color=SERIES[0], alpha=0.35, linewidth=1.2, label="train minibatches (EMA, dropout on)"
    )
    ax.plot(xt / 1e6, yt, color=SERIES[0], label="train (fixed batches)")
    ax.plot(xv / 1e6, yv, color=SERIES[1], label="validation (fixed batches)")
    lo = min(yv.min(), yt.min())
    hi = max(yv[1:].max(), yt[1:].max()) if len(yv) > 1 else max(yv.max(), yt.max())
    ax.set_ylim(lo - 0.3, min(hi + 0.3, lo + 6))
    ax.set_xlabel("training tokens (millions)")
    ax.set_ylabel("cross-entropy (nats / token)" if task == "gpt" else "MLM loss (nats / masked token)")
    best = int(np.argmin(yv))
    ax.annotate(
        f"best val {yv[best]:.3f}\n(ppl {math.exp(yv[best]):.1f})",
        (xv[best] / 1e6, yv[best]),
        xytext=(0, 28),
        textcoords="offset points",
        ha="center",
        color=TEXT,
        fontsize=9,
        arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.8},
    )
    fv = summ["final_val"]
    title = f"{summ['name']}: {summ['params']['total'] / 1e6:.1f}M params, final val ppl {fv['ppl']:.1f}"
    ax.set_title(title, loc="left")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out / f"{task}_curves.png")
    plt.close(fig)
    return summ


# --------------------------------------------------------------- ablations
def load_ablations(abl_dir: Path):
    plan = []
    for pf in sorted(abl_dir.glob("plan*.json")):  # one plan per sweep file
        plan += json.loads(pf.read_text())
    arms = defaultdict(list)  # (group, arm) -> [(seed, rows, summary)]
    for r in plan:
        d = abl_dir / r["name"]
        if not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        rows = read_jsonl(d / "metrics.jsonl")
        for g in r["groups"]:
            arms[(g, r["arm"])].append((r["seed"], rows, s))
    return plan, arms


def welch(a: list[float], b: list[float]) -> dict:
    """Difference in mean loss vs the baseline arm and Welch's t statistic."""
    if a == b:
        return {"delta_vs_baseline": 0.0, "welch_t": float("nan")}
    if len(a) < 2 or len(b) < 2:
        return {"delta_vs_baseline": float("nan"), "welch_t": float("nan")}
    d = float(np.mean(a) - np.mean(b))
    se = math.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
    return {"delta_vs_baseline": d, "welch_t": d / se if se > 0 else float("inf")}


def arm_label(arm: str) -> str:
    return (
        arm.replace("n_head-", "heads=").replace("init-", "").replace("schedule-", "").replace("lr-", "lr=")
    )


def group_order(plan: list[dict], group: str) -> list[str]:
    seen = []
    for r in plan:
        if group in r["groups"] and r["arm"] not in seen:
            seen.append(r["arm"])
    return seen


def plot_ablation_group(group, plan, arms, base_cfg, out: Path) -> list[dict]:
    order = group_order(plan, group)
    base_names = {
        "heads": "n_head-4",
        "init": "init-gpt2",
        "schedule": "schedule-cosine",
        "peak_lr": "lr-0.001",
    }
    names = {"baseline": base_names[group]}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.6, 1]})
    table = []
    finals_all = []
    base_finals = [s["final_val"]["loss"] for _, _, s in arms.get((group, "baseline"), [])]
    for i, arm in enumerate(order):
        runs = arms.get((group, arm), [])
        if not runs:
            continue
        color = SERIES[i % len(SERIES)]
        label = arm_label(names.get(arm, arm))
        curves = [series(rows, "val_loss", "step") for _, rows, _ in runs]
        n = min(len(c[0]) for c in curves)
        steps = curves[0][0][:n]
        ys = np.stack([c[1][:n] for c in curves])
        mean = ys.mean(0)
        ax.plot(steps, mean, color=color, label=label)
        if len(runs) > 1:
            ax.fill_between(steps, ys.min(0), ys.max(0), color=color, alpha=0.15, linewidth=0)
        finals = [s["final_val"]["loss"] for _, _, s in runs if not s["diverged"]]
        div = sum(s["diverged"] for _, _, s in runs)
        bpb = [s["final_val"]["bits_per_byte"] for _, _, s in runs if not s["diverged"]]
        tps = [s["tok_per_s"] for _, _, s in runs]
        finals_all.append((label, finals, color))
        table.append(
            {
                "group": group,
                "arm": label,
                "seeds": len(runs),
                "diverged": div,
                "val_loss_mean": float(np.mean(finals)) if finals else float("nan"),
                "val_loss_std": float(np.std(finals, ddof=1)) if len(finals) > 1 else 0.0,
                "val_ppl_mean": float(np.mean(np.exp(finals))) if finals else float("nan"),
                "bpb_mean": float(np.mean(bpb)) if bpb else float("nan"),
                "tok_per_s": float(np.mean(tps)),
                **welch(finals, base_finals),
            }
        )
    lo = min(float(np.nanmin([t["val_loss_mean"] for t in table])), 99)
    ax.set_ylim(lo - 0.15, lo + 2.2)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("validation loss (nats / token)")
    ax.set_title(f"Ablation: {group} (mean of seeds, band = min-max)", loc="left")
    ax.legend(loc="upper right", ncol=2, fontsize=9)

    diverged_idx = []
    for j, (_label, finals, color) in enumerate(finals_all):
        if not finals:
            diverged_idx.append(j)
            continue
        ppl = np.exp(finals)
        # dot plot (not bars): the axis does not start at zero, so length must not encode value
        bx.vlines(j, ppl.min(), ppl.max(), color=color, linewidth=2)
        bx.scatter(np.full(len(ppl), j), ppl, color=color, s=14, zorder=3, edgecolor="white")
        bx.scatter([j], [ppl.mean()], color=color, s=70, zorder=4, edgecolor="white", linewidth=2)
        bx.text(j + 0.12, ppl.mean(), f"{ppl.mean():.1f}", ha="left", va="center", color=TEXT, fontsize=8)
    bx.set_xticks(range(len(finals_all)), [f[0] for f in finals_all], rotation=30, ha="right")
    vals = [v for f in finals_all for v in np.exp(f[1])]  # every seed, so no dot is clipped
    spread = max(vals) - min(vals)
    bx.set_ylim(min(vals) - 0.25 * spread - 0.5, max(vals) + 0.25 * spread + 0.5)
    bx.set_xlim(-0.5, len(finals_all) - 0.3)
    for j in diverged_idx:
        bx.text(j, sum(bx.get_ylim()) / 2, "diverged", ha="center", color=TEXT2, fontsize=8, rotation=90)
    bx.set_ylabel("final validation perplexity (whole split)")
    bx.set_title("Final perplexity (large dot = mean, small = seeds)", loc="left")
    bx.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / f"ablation_{group}.png")
    plt.close(fig)
    return table


def plot_compare(run_dirs: list[Path], out_file: Path, title: str, ylabel: str) -> None:
    """Validation curves of several runs on one axis (e.g. MLM masking rates)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, d in enumerate(run_dirs):
        rows = read_jsonl(d / "metrics.jsonl")
        x, y = series(rows, "val_loss")
        fv = json.loads((d / "summary.json").read_text())["final_val"]
        ax.plot(x / 1e6, y, color=SERIES[i], label=d.name)
        ax.annotate(
            f"{fv['loss']:.2f}",
            (x[-1] / 1e6, y[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )
    ax.set_ylim(None, 7.0)
    ax.set_xlabel("training tokens (millions)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)


def plot_schedules(base_cfg: dict, out: Path) -> None:
    tc = base_cfg["train"]
    steps = np.arange(tc["max_steps"])
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, s in enumerate(SCHEDULES):
        y = [
            lr_at(
                int(k),
                tc["max_steps"],
                tc["lr"],
                s,
                tc["warmup_steps"],
                tc["min_lr_ratio"],
                tc.get("decay_fraction", 0.2),
            )
            for k in steps
        ]
        ax.plot(steps, np.array(y) * 1e3, color=SERIES[i], label=s)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("learning rate (x 1e-3)")
    ax.set_title("LR schedules compared in the ablation", loc="left")
    ax.legend(ncol=3, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "lr_schedules.png")
    plt.close(fig)


def fmt_t(t: float) -> str:
    return "baseline" if math.isnan(t) else f"{t:+.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--gpt", default="gpt-14m-gutenberg")
    ap.add_argument("--bert", default="bert-14m-gutenberg")
    ap.add_argument("--ablations", default="ablations")
    ap.add_argument(
        "--bert-compare",
        nargs="*",
        default=["bert-14m-gutenberg", "bert-14m-gutenberg-3k-mask15", "bert-14m-gutenberg-3k-mask40"],
    )
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    for task, name in (("gpt", a.gpt), ("bert", a.bert)):
        d = runs / name
        if (d / "summary.json").exists():
            summary[task] = plot_main(d, figs, task)
            copy_run(d, out / "runs" / name)
    cmp_dirs = [runs / n for n in a.bert_compare if (runs / n / "summary.json").exists()]
    if len(cmp_dirs) > 1:
        plot_compare(
            cmp_dirs,
            figs / "bert_masking.png",
            "Mini-BERT: validation MLM loss, scored at 15% masking",
            "MLM loss (nats / masked token)",
        )
        for d in cmp_dirs:
            copy_run(d, out / "runs" / d.name)
    abl = runs / a.ablations
    if any(abl.glob("plan*.json")):
        plan, arms = load_ablations(abl)
        base_cfg = json.loads(next(abl.glob("*/config.json")).read_text())
        plot_schedules(base_cfg, figs)
        table = []
        for g in ("heads", "init", "schedule", "peak_lr"):
            if any(k[0] == g for k in arms):
                table += plot_ablation_group(g, plan, arms, base_cfg, figs)
        summary["ablations"] = table
        for r in plan:
            if (abl / r["name"] / "summary.json").exists():
                copy_run(abl / r["name"], out / "runs" / "ablations" / r["name"])
        lines = [
            "| group | arm | seeds | diverged | val loss (mean ± sd) | Δ vs baseline | Welch t "
            "| val ppl | bits/byte | tok/s |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for t in table:
            lines.append(
                f"| {t['group']} | {t['arm']} | {t['seeds']} | {t['diverged']} | "
                f"{t['val_loss_mean']:.4f} ± {t['val_loss_std']:.4f} | "
                f"{t['delta_vs_baseline']:+.4f} | {fmt_t(t['welch_t'])} | {t['val_ppl_mean']:.2f} | "
                f"{t['bpb_mean']:.4f} | {t['tok_per_s']:,.0f} |"
            )
        (out / "ablations.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote figures to {figs}")


if __name__ == "__main__":
    main()
