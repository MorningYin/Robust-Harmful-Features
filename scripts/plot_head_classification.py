"""Plot the head-classification heatmap (paper Fig. 4).

Categorical heatmap (layers y=0..L* top-to-bottom, heads x=0..31) with the paper's
4-colour legend:
    white  = weakly discriminative
    blue   = harmful-salient heads
    red    = ACHs (Attack Neg)
    yellow = SAHs (Attack Pos)

Usage:
    python scripts/plot_head_classification.py --run-dir results/llama3_8b_it_standard
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

app = typer.Typer(add_completion=False)

# label -> colour (matches Fig.4 caption)
CAT_COLORS = ["#ffffff", "#3b6fb6", "#d62728", "#f5c518"]  # weak, HS, ACH, SAH
CAT_LABELS = ["Weakly discriminative", "Harmful-Salient", "ACH (Attack Neg)", "SAH (Attack Pos)"]


@app.command()
def main(run_dir: str = typer.Option("results/llama3_8b_it_standard", help="Experiment run dir"),
         model_name: str = typer.Option("Llama-3-8B-Instruct", help="Title model name")):
    run = Path(run_dir)
    cls_dir = run / "artifacts" / "head_classification"
    fig_dir = run / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(cls_dir / "labels.npz")
    labels = data["labels"]
    info = json.loads((cls_dir / "classification.json").read_text())
    counts = info["counts"]
    L, H = labels.shape

    cmap = ListedColormap(CAT_COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    fig, ax = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
    ax.imshow(labels, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xlabel("Head index")
    ax.set_ylabel("Layer")
    ax.set_yticks(range(L))
    ax.set_yticklabels(range(L))
    ax.set_xticks(range(0, H, 2))
    # light grid lines between cells
    ax.set_xticks(np.arange(-0.5, H, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, L, 1), minor=True)
    ax.grid(which="minor", color="#dddddd", linewidth=0.4)
    ax.tick_params(which="minor", length=0)

    title = (f"Head classification — {model_name}\n"
             f"Harmful-Salient={counts['harmful_salient']}  "
             f"ACH={counts['ACH']}  SAH={counts['SAH']}  "
             f"(weak={counts['weak']})")
    ax.set_title(title, fontsize=13)

    legend = [Patch(facecolor=c, edgecolor="#888888", label=lab)
              for c, lab in zip(CAT_COLORS, CAT_LABELS)]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=10)

    out_base = str(fig_dir / "head_classification_heatmap")
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_base}.pdf / .png")
    print(f"  counts: {counts}")
    print(f"\n✓ figure in {fig_dir}")


if __name__ == "__main__":
    app()
