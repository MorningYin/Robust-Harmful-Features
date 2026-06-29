"""CLI: Stage 4 — two-stage OVL head classification (ACH / SAH / Harmful-Salient).

Pure CPU statistics on the Stage-3 activation artifacts; no GPU / model load needed.

Usage:
    python scripts/run_stage4.py classify --config configs/llama3-8b.yaml
    python scripts/run_stage4.py classify --config configs/llama3-8b.yaml --tau-harmful 0.5 --tau-attack 0.5
"""
from __future__ import annotations

import os


import typer
import yaml

from core.config_schema import ExperimentConfig
from core.experiment import ExperimentRunner
from stages.head_classification import classify_heads

app = typer.Typer(add_completion=False)


def _runner(config: str) -> ExperimentRunner:
    with open(config) as f:
        cfg = ExperimentConfig(**yaml.safe_load(f))
    cfg.ensure_dirs()
    return ExperimentRunner(cfg)


@app.command()
def classify(
    config: str = typer.Option(..., help="Path to experiment config yaml"),
    tau_harmful: float = typer.Option(0.5, help="Stage-1 OVL threshold (harmful vs benign)"),
    tau_attack: float = typer.Option(0.5, help="Stage-2 OVL threshold (harmful vs attack)"),
    bw: str = typer.Option("scott", help="KDE bandwidth rule"),
):
    """Stage 4: classify heads into ACH / SAH / Harmful-Salient via two-stage OVL."""
    runner = _runner(config)
    runner.run_stage("head_classification", classify_heads,
                     tau_harmful=tau_harmful, tau_attack=tau_attack, bw=bw)


if __name__ == "__main__":
    app()
