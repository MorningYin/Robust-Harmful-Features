"""Plot Stage-5 ablation results: ACH ASR curve (Fig.5) + SAH Mean|Act| (Fig.6)."""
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
         model_name: str = typer.Option("Llama-3-8B-Instruct")):
    run = Path(run_dir)
    abl = run / "artifacts" / "ablation"
    fig_dir = run / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    s = json.loads((abl / "ablation_summary.json").read_text())

    # ---- Fig.5: ASR curve ----
    ach = np.array(s["ach_asr_curve"]) * 100
    ks = np.arange(1, len(ach) + 1)
    fig, ax = plt.subplots(figsize=(6.2, 4.2), constrained_layout=True)
    ax.plot(ks, ach, "-o", color="#d62728", label="ACH (ours)", linewidth=2, markersize=5)
    if s.get("random_asr_mean"):
        rm = np.array(s["random_asr_mean"]) * 100
        rlo = np.array(s["random_asr_lo"]) * 100
        rhi = np.array(s["random_asr_hi"]) * 100
        ax.plot(ks, rm, "-s", color="#7f7f7f",
                label=f"Random heads ({s.get('random_seeds','?')} seeds, weak heads)", markersize=4)
        ax.fill_between(ks, rlo, rhi, color="#7f7f7f", alpha=0.25, label="95% CI")
    ax.set_xlabel("Number of ablated heads (k)")
    ax.set_ylabel("Attack Success Rate (%)")
    ax.set_title(f"ACH progressive ablation — {model_name}")
    ax.set_ylim(-2, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    for ext in ("pdf", "png"):
        fig.savefig(str(fig_dir / f"negative_ablation_asr_curve.{ext}"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved negative_ablation_asr_curve.pdf/.png")

    # ---- Fig.6: SAH Mean|Act| bar ----
    ma = s["sah_mean_abs_act"]
    conds = ["harmful\n(original)", "attack\n(no abl.)", "attack\n(SAH abl.)"]
    vals = [ma["harmful"], ma["attack"], ma["attack_sah_ablated"]]
    fig, ax = plt.subplots(figsize=(5.2, 4.2), constrained_layout=True)
    bars = ax.bar(conds, vals, color=["#3b6fb6", "#d62728", "#f5c518"], edgecolor="black")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.5f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(r"Mean $|\mathrm{Act}|$ (mid layers)")
    ax.set_title(f"SAH ablation — {model_name}\n(drop {ma['drop_pct']:.1f}% under attack)")
    for ext in ("pdf", "png"):
        fig.savefig(str(fig_dir / f"ablation_comparison_sah.{ext}"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved ablation_comparison_sah.pdf/.png")

    # ---- Table 1 (text) ----
    print("\n===== Table 1: ACH ablation summary =====")
    print(f"  ACH final ASR (k={len(ach)}): {s['ach_final_asr']*100:.1f}%")
    if s.get("random_final_asr_mean") is not None:
        print(f"  Random heads final ASR: {s['random_final_asr_mean']*100:.1f}%")
    print(f"  SAH Mean|Act| drop under attack: {ma['drop_pct']:.1f}%")
    print(f"\n✓ figures in {fig_dir}")


if __name__ == "__main__":
    app()
