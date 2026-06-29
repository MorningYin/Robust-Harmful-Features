"""CLI: Stage 2 of the ACH/SAH pipeline — refusal direction + OV back-projection.

Stage 2 has two sub-steps that each (briefly) own the GPU, so they are run as
separate process-isolated phases:

    2a  direction    : extract the mid-layer refusal direction r^{(L*)} (diff-in-means
                       + ablation/steering/KL selection, Arditi 2024).  -> artifacts/direction.pt
    2b  backproject  : Algorithm 1 — recursively back-project r^{(L*)} through the OV
                       circuits to per-head directions r_v^{(l,h)}.       -> artifacts/backproject/

Usage:
    python scripts/run_stage2.py direction   --config configs/llama3-8b.yaml
    python scripts/run_stage2.py backproject --config configs/llama3-8b.yaml
    python scripts/run_stage2.py all         --config configs/llama3-8b.yaml
"""
from __future__ import annotations

import os


import subprocess
import sys

import typer
import yaml

from core.config_schema import ExperimentConfig
from core.experiment import ExperimentRunner
from stages.direction import extract_direction_diff
from stages.backproject import run_backprojection
from stages.triplet_activation import collect_triplet_activations, DEFAULT_TRIPLET_DIR

app = typer.Typer(add_completion=False)


def _runner(config: str) -> ExperimentRunner:
    with open(config) as f:
        cfg = ExperimentConfig(**yaml.safe_load(f))
    cfg.ensure_dirs()
    return ExperimentRunner(cfg)


@app.command()
def direction(config: str = typer.Option(..., help="Path to experiment config yaml")):
    """Stage 2a: extract and select the refusal direction r^{(L*)}."""
    runner = _runner(config)
    d = runner.run_stage("direction", extract_direction_diff)
    print(f"\n✓ direction.pt ready, ||r|| = {float(d.norm()):.4f}")


@app.command()
def backproject(config: str = typer.Option(..., help="Path to experiment config yaml")):
    """Stage 2b: OV-circuit recursive back-projection (Algorithm 1)."""
    runner = _runner(config)
    runner.run_stage("backproject", run_backprojection)


@app.command("triplet-activation")
def triplet_activation(
    config: str = typer.Option(..., help="Path to experiment config yaml"),
    triplet_dir: str = typer.Option(str(DEFAULT_TRIPLET_DIR), help="Dir with D_{benign,harmful,attack}.json"),
    batch_size: int = typer.Option(8, help="Forward batch size (lower if OOM on long jailbreak prompts)"),
):
    """Stage 3: collect triplet activations (EOI mean-pooled) + standardise."""
    from pathlib import Path
    runner = _runner(config)
    runner.run_stage("triplet_activation", collect_triplet_activations,
                     triplet_dir=Path(triplet_dir), batch_size=batch_size)


@app.command()
def all(config: str = typer.Option(..., help="Path to experiment config yaml")):
    """Run 2a then 2b as separate processes (clean VRAM between them)."""
    base = [sys.executable, __file__]
    print(">>> [stage2] 1/2: direction")
    subprocess.run(base + ["direction", "--config", config], check=True)
    print(">>> [stage2] 2/2: backproject")
    subprocess.run(base + ["backproject", "--config", config], check=True)


if __name__ == "__main__":
    app()
