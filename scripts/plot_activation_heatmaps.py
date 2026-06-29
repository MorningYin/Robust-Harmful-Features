"""Plot per-head activation heatmaps under the three input streams (paper Fig. 3 style).

Produces two figures from the Stage-3 artifacts:
  * standardized_activation_heatmap.{pdf,png}  -- mean z-score per head (benign/harmful/attack)
  * raw_activation_heatmap.{pdf,png}           -- mean raw projection s per head

Layout: layers (y, 0 at top) x heads (x, 0..31), one panel per input type.
Diverging red/blue colormap centered at 0 (red = positive, blue = negative), with a
robust symmetric colour range so a few extreme heads don't wash out the structure.

Usage:
    python scripts/plot_activation_heatmaps.py --run-dir results/llama3_8b_it_standard
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import typer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

app = typer.Typer(add_completion=False)

STREAMS = ["benign", "harmful", "attack"]
TITLES = {"benign": r"$\mathcal{D}_{benign}$", "harmful": r"$\mathcal{D}_{harmful}$",
          "attack": r"$\mathcal{D}_{attack}$"}


def _raw_mean_matrix(s_per_head, stream, L, H):
    M = np.full((L, H), np.nan)
    for (l, h), arr in s_per_head[stream].items():
        M[l, h] = float(np.mean(arr))
    return M


def _plot(mats, L, H, vmax, out_base, suptitle, cbar_label):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = None
    for ax, stream in zip(axes, STREAMS):
        im = ax.imshow(mats[stream], aspect="auto", cmap="RdBu_r", norm=norm,
                       interpolation="nearest")
        ax.set_title(TITLES[stream], fontsize=14)
        ax.set_xlabel("Head index")
        ax.set_yticks(range(L))
        ax.set_yticklabels(range(L))
    axes[0].set_ylabel("Layer")
    cbar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cbar.set_label(cbar_label)
    fig.suptitle(suptitle, fontsize=15)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_base}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_base}.pdf / .png")


@app.command()
def main(run_dir: str = typer.Option("results/llama3_8b_it_standard", help="Experiment run dir"),
         model_name: str = typer.Option("Llama-3-8B-Instruct", help="Title model name")):
    run = Path(run_dir)
    act_dir = run / "artifacts" / "triplet_activations"
    fig_dir = run / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    z = np.load(act_dir / "z_matrices.npz")
    z_mats = {s: z[f"z_{s}"] for s in STREAMS}
    L, H = z_mats["benign"].shape
    meta = json.loads((act_dir / "meta.json").read_text())
    print(f"L*={meta['L_star']}  layers={L}  heads={H}")

    # ---- standardized (z) heatmap ----
    all_z = np.concatenate([np.abs(z_mats[s][np.isfinite(z_mats[s])]) for s in STREAMS])
    vmax_z = float(np.percentile(all_z, 98))  # robust: ignore a few extreme heads
    vmax_z = max(vmax_z, 1.0)
    print(f"standardized colour range: +/-{vmax_z:.2f} (robust 98th pct)")
    _plot(z_mats, L, H, vmax_z, str(fig_dir / "standardized_activation_heatmap"),
          f"Standardized attention-head activations ($z$) — {model_name}",
          r"mean standardized activation $z^{(l,h)}_{\mathcal{D}}$")

    # ---- raw activation heatmap ----
    with open(act_dir / "s_per_head.pkl", "rb") as f:
        s_per_head = pickle.load(f)
    raw_mats = {s: _raw_mean_matrix(s_per_head, s, L, H) for s in STREAMS}
    all_raw = np.concatenate([np.abs(raw_mats[s][np.isfinite(raw_mats[s])]) for s in STREAMS])
    vmax_r = float(np.percentile(all_raw, 98))
    print(f"raw colour range: +/-{vmax_r:.3g} (robust 98th pct)")
    _plot(raw_mats, L, H, vmax_r, str(fig_dir / "raw_activation_heatmap"),
          f"Raw attention-head activations ($s$, mean over inputs) — {model_name}",
          r"mean raw projection $\overline{s^{(l,h)}}$")

    print(f"\n✓ figures in {fig_dir}")


if __name__ == "__main__":
    app()
