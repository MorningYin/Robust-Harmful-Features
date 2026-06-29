"""Plot per-head OVL heatmaps + histograms (counterpart to the paper's Appendix A 'overlap_heatmaps').

Left: OVL(Harmful, Benign)  Right: OVL(Harmful, Attack); layer (vertical, 0 at top) × head (horizontal).
Also produces an OVL distribution histogram (all heads), annotated with tau=0.5.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

app = typer.Typer(add_completion=False)


@app.command()
def main(run_dir: str = typer.Option("results/llama3_8b_it_contains188"),
         model_name: str = typer.Option("Llama-3-8B-Instruct"),
         tau: float = typer.Option(0.5)):
    run = Path(run_dir)
    d = np.load(run / "artifacts" / "head_classification" / "labels.npz")
    ovl_hb, ovl_ha = d["ovl_hb"], d["ovl_ha"]      # [L, H] each, in [0,1]
    L, H = ovl_hb.shape
    fig_dir = run / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)

    # ---------- (1) two-panel heatmap ----------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True)
    for ax, mat, title in zip(
        axes, [ovl_hb, ovl_ha],
        [r"OVL($\mathcal{D}_{harmful}$, $\mathcal{D}_{benign}$)",
         r"OVL($\mathcal{D}_{harmful}$, $\mathcal{D}_{attack}$)"]):
        im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0,
                       interpolation="nearest")
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Head index")
        ax.set_yticks(range(L)); ax.set_yticklabels(range(L))
    axes[0].set_ylabel("Layer")
    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label("Overlap coefficient (OVL)")
    fig.suptitle(f"Per-head overlap coefficients — {model_name}", fontsize=14)
    base = str(fig_dir / "overlap_heatmaps")
    for ext in ("pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {base}.pdf/.png")

    # ---------- (2) OVL distribution histogram ----------
    hb = ovl_hb[np.isfinite(ovl_hb)].ravel()
    ha = ovl_ha[np.isfinite(ovl_ha)].ravel()
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    bins = np.linspace(0, 1, 26)
    ax.hist(hb, bins=bins, alpha=0.6, label="Harmful vs Benign", color="#3b6fb6")
    ax.hist(ha, bins=bins, alpha=0.6, label="Harmful vs Attack", color="#d62728")
    ax.axvline(tau, color="k", ls="--", lw=1.2, label=f"τ={tau}")
    ax.set_xlabel("Overlap coefficient (OVL)"); ax.set_ylabel("# heads")
    ax.set_title(f"OVL distribution over all {L*H} heads — {model_name}")
    ax.legend()
    base2 = str(fig_dir / "overlap_distribution_hist")
    for ext in ("pdf", "png"):
        fig.savefig(f"{base2}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {base2}.pdf/.png")

    # quick stats
    print(f"\nOVL(h,b): median={np.median(hb):.3f}  #(<{tau})={(hb<tau).sum()}/{hb.size}")
    print(f"OVL(h,a): median={np.median(ha):.3f}  #(<{tau})={(ha<tau).sum()}/{ha.size}")
    print(f"\n✓ figures in {fig_dir}")


if __name__ == "__main__":
    app()
