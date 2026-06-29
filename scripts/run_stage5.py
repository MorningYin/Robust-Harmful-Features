"""CLI: Stage 5 — causal ablation (ACH ASR curve + SAH mid-layer Mean|Act|).

    python scripts/run_stage5.py --config configs/llama3-8b-contains188.yaml \
        --triplet-dir results/triplets/llama3_8b_it_contains188
"""
from __future__ import annotations

import os


from pathlib import Path

import typer
import yaml

from core.config_schema import ExperimentConfig
from core.experiment import ExperimentRunner
from stages.ach_sah_ablation import run_ablation

app = typer.Typer(add_completion=False)


@app.command()
def main(
    config: str = typer.Option(..., help="Path to experiment config yaml"),
    triplet_dir: str = typer.Option(..., help="Dir with D_{harmful,attack}.json"),
):
    with open(config) as f:
        cfg = ExperimentConfig(**yaml.safe_load(f))
    cfg.ensure_dirs()
    runner = ExperimentRunner(cfg)
    runner.run_stage("ach_sah_ablation", run_ablation, triplet_dir=Path(triplet_dir))


if __name__ == "__main__":
    app()
