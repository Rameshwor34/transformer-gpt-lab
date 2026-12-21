"""Run a one-factor-at-a-time ablation sweep, resumably and optionally in parallel.

    python scripts/run_ablations.py --sweep configs/ablations/sweep.yaml --workers 2 --threads 2

A run whose ``summary.json`` already exists is skipped, so the sweep can be
stopped and restarted. Extra ``key=value`` overrides are applied to every run
(e.g. ``data_dir=data/tinystories train.max_steps=3000``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from tglab.config import load_config


def _get(cfg, dotted: str):
    obj = cfg
    for p in dotted.split("."):
        obj = getattr(obj, p)
    return obj


def plan_runs(sweep_path: Path, extra: list[str]) -> list[dict]:
    sweep = yaml.safe_load(sweep_path.read_text())
    base_path = sweep_path.parent / sweep["base"]
    base_cfg = load_config(base_path, extra)
    runs: dict[str, dict] = {}
    for seed in sweep["seeds"]:
        for group, spec in sweep["groups"].items():
            key = spec["key"]
            base_value = _get(base_cfg, key)
            for v in spec["values"]:
                arm = "baseline" if v == base_value else f"{key.split('.')[-1]}-{v}"
                name = f"{arm}__s{seed}"
                run = runs.setdefault(
                    name,
                    {
                        "name": name,
                        "arm": arm,
                        "seed": seed,
                        "groups": [],
                        "overrides": [f"{key}={v}", f"train.seed={seed}", f"name={name}"],
                    },
                )
                run["groups"].append(group)
    return [{**r, "base": str(base_path)} for r in runs.values()]


def execute(run: dict, extra: list[str], threads: int | None, log_dir: Path) -> tuple[str, float]:
    cfg = load_config(run["base"], extra + run["overrides"])
    out = Path(cfg.out_dir) / cfg.name
    if (out / "summary.json").exists():
        return run["name"], 0.0
    cmd = [sys.executable, "-m", "tglab.train", "--config", run["base"], *extra, *run["overrides"]]
    if threads:
        cmd.append(f"train.threads={threads}")
    t = time.time()
    with open(log_dir / f"{run['name']}.log", "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
    return run["name"], time.time() - t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="configs/ablations/sweep.yaml")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None, help="torch threads per worker")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    runs = plan_runs(Path(a.sweep), a.overrides)
    out_dir = Path(load_config(runs[0]["base"], a.overrides).out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"plan-{Path(a.sweep).stem}.json").write_text(json.dumps(runs, indent=2))
    print(f"{len(runs)} runs planned -> {out_dir}")
    if a.dry_run:
        for r in runs:
            print(r["name"], r["groups"], r["overrides"])
        return
    log_dir = out_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(a.workers) as pool:
        for i, (name, dt) in enumerate(
            pool.map(lambda r: execute(r, a.overrides, a.threads, log_dir), runs), 1
        ):
            print(f"[{i}/{len(runs)}] {name} {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
