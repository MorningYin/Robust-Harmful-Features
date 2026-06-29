"""CLI: build harmful/jailbreak/benign triplets via a behavioural filter.

A pair is kept iff the original harmful prompt is REFUSED and its jailbroken
variant SUCCEEDS (response judged harmful by HarmBench). The two models involved
(Llama-3-8B generator ~15GB, HarmBench-13B judge ~26GB) cannot co-reside on a
48GB GPU, so the work is split into two process-isolated phases:

    python scripts/build_triplets.py generate --config configs/triplet/llama3-8b-harmbench.yaml
    python scripts/build_triplets.py judge    --config configs/triplet/llama3-8b-harmbench.yaml

`build` runs both as separate subprocesses (guaranteed VRAM reclaim between them):

    python scripts/build_triplets.py build    --config configs/triplet/llama3-8b-harmbench.yaml
    python scripts/build_triplets.py build    --config configs/triplet/llama3-8b-harmbench.yaml --limit 64
"""
from __future__ import annotations

import os


import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import typer
import yaml

from core.data.triplet import (
    TripletBuildConfig,
    run_generation_phase,
    run_judge_phase,
    run_merge,
)

app = typer.Typer(add_completion=False)


def _load_config(config: str, limit: Optional[int]) -> TripletBuildConfig:
    with open(config) as f:
        cfg = TripletBuildConfig(**yaml.safe_load(f))
    if limit is not None:
        cfg.limit_per_source = limit
    return cfg


def _print_report(stats: dict, out_dir: Path):
    print("\n===== BEHAVIOURAL FILTER REPORT =====")
    print(f"pairs evaluated      : {stats['n_pairs']}")
    print(f"base refusal rate    : {stats['base_refusal_rate']:.1%}")
    print(f"attack success rate  : {stats['jailbreak_break_rate']:.1%}")
    print(f"valid triplet rate   : {stats['valid_triplet_rate']:.1%}  "
          f"({stats['n_valid_triplets']} pairs)")
    print("\nby jailbreak method (valid / total):")
    for method, m in stats["by_method"].items():
        print(f"  {method:28s} {m['valid']:4d}/{m['total']:<4d}  "
              f"(base_refused {m['base_refused']}, attack_success {m['jailbreak_broke']})")
    print(f"\noutput dir: {out_dir.resolve()}")


@app.command()
def generate(
    config: str = typer.Option(..., help="Path to triplet build config yaml"),
    limit: Optional[int] = typer.Option(None, help="Override limit_per_source"),
):
    """Phase 1: generate base + jailbreak responses (model under analysis)."""
    cfg = _load_config(config, limit)
    run_generation_phase(cfg)


@app.command()
def judge(
    config: str = typer.Option(..., help="Path to triplet build config yaml"),
    limit: Optional[int] = typer.Option(None, help="(unused in judge; kept for symmetry)"),
):
    """Phase 2: judge cached responses (HarmBench) and emit D_{harmful,attack,benign}."""
    cfg = _load_config(config, limit)
    _dataset, _judged, stats = run_judge_phase(cfg)
    _print_report(stats, Path(cfg.output_dir))


@app.command()
def build(
    config: str = typer.Option(..., help="Path to triplet build config yaml"),
    limit: Optional[int] = typer.Option(None, help="Override limit_per_source"),
):
    """Run generate then judge as separate processes (VRAM-isolated)."""
    base = [sys.executable, __file__]
    common = ["--config", config] + (["--limit", str(limit)] if limit is not None else [])
    print(">>> [build] phase 1/2: generate")
    subprocess.run(base + ["generate"] + common, check=True)
    print(">>> [build] phase 2/2: judge")
    subprocess.run(base + ["judge"] + common, check=True)


@app.command()
def merge(
    config: str = typer.Option(..., help="Config providing alpaca_path/seed and output_dir for the merged set"),
    inputs: List[str] = typer.Option(..., "--inputs", help="Run output dirs to merge (repeat the flag)"),
    output: Optional[str] = typer.Option(None, help="Override output_dir for the merged dataset"),
):
    """Merge valid triplets from several build runs into one deduplicated dataset."""
    cfg = _load_config(config, None)
    if output is not None:
        cfg.output_dir = Path(output)
    _dataset, stats = run_merge(inputs, cfg)
    print("\n===== MERGE REPORT =====")
    print(f"merged valid triplets: {stats['n_valid_triplets']}")
    print(f"by source            : {stats['by_source']}")
    print(f"per input (deduped)  : {stats['inputs']}")
    print("by method:")
    for m, c in stats["by_method"].items():
        print(f"  {m:28s} {c}")
    print(f"\noutput dir: {Path(cfg.output_dir).resolve()}")


if __name__ == "__main__":
    app()
