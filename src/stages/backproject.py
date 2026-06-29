"""Stage: OV-circuit recursive back-projection of the refusal direction (Algorithm 1).

Consumes the artifacts produced by :mod:`stages.direction`
(``artifacts/direction.pt`` + ``artifacts/direction_metadata.json``) and produces the
per-layer / per-head refusal directions needed by activation collection:

    artifacts/backproject/r_per_layer.pt    # [L*+1, d_model]
    artifacts/backproject/r_v_per_head.pt   # [L*+1, n_heads, head_dim]
    artifacts/backproject/meta.json

This step is weight-only (no forward pass); the model is loaded solely to read
W_O / W_V and the head-count config.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from core.experiment import ExperimentRunner

from core.models import construct_model_base
from core.direction.backproject import backproject_from_model, BackprojectionResult


def _load_direction_and_layer(runner: "ExperimentRunner") -> tuple[torch.Tensor, int]:
    artifacts = runner.config.run_dir / "artifacts"
    direction_path = artifacts / "direction.pt"
    meta_path = artifacts / "direction_metadata.json"

    if not direction_path.exists():
        raise FileNotFoundError(
            f"{direction_path} not found. Run the direction stage (Stage 2a) first."
        )
    direction = torch.load(direction_path, map_location="cpu").float()
    direction = direction / direction.norm()

    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path} not found; cannot determine L*. Re-run the direction stage."
        )
    with open(meta_path) as f:
        meta = json.load(f)
    L_star = int(meta["layer"])
    return direction, L_star


def run_backprojection(
    runner: "ExperimentRunner",
    direction: Optional[torch.Tensor] = None,
    L_star: Optional[int] = None,
) -> BackprojectionResult:
    """Run Algorithm 1 and persist per-layer/per-head directions.

    Args:
        runner: experiment runner (provides config + run_dir).
        direction: optional pre-loaded refusal direction; loaded from artifacts if None.
        L_star: optional layer override; read from direction_metadata.json if None.
    """
    config = runner.config
    print(f"=== OV Back-projection (Algorithm 1) for: {config.model.alias} ===")

    out_dir = config.run_dir / "artifacts" / "backproject"
    out_dir.mkdir(parents=True, exist_ok=True)

    if direction is None or L_star is None:
        loaded_dir, loaded_L = _load_direction_and_layer(runner)
        direction = loaded_dir if direction is None else direction
        L_star = loaded_L if L_star is None else L_star

    direction = direction.float()
    direction = direction / direction.norm()
    print(f"Refusal direction L* = {L_star}, ||r|| = {float(direction.norm()):.4f}")

    # Resume support: skip if artifacts already present and not forced.
    r_per_layer_path = out_dir / "r_per_layer.pt"
    r_v_path = out_dir / "r_v_per_head.pt"
    if r_per_layer_path.exists() and r_v_path.exists() and not getattr(config, "force", False):
        print(f"✓ Back-projection artifacts already exist in {out_dir}. Loading.")
        meta = json.loads((out_dir / "meta.json").read_text())
        return BackprojectionResult(
            L_star=meta["L_star"],
            n_layers=meta["n_layers"],
            n_heads=meta["n_heads"],
            n_kv_heads=meta["n_kv_heads"],
            head_dim=meta["head_dim"],
            d_model=meta["d_model"],
            r_per_layer=torch.load(r_per_layer_path, map_location="cpu"),
            r_v_per_head=torch.load(r_v_path, map_location="cpu"),
        )

    model_base = construct_model_base(config.model.alias, model_config=config.model)
    try:
        result = backproject_from_model(model_base, direction, L_star, dtype=torch.float32)
    finally:
        model_base.del_model()
        torch.cuda.empty_cache()

    torch.save(result.r_per_layer, r_per_layer_path)
    torch.save(result.r_v_per_head, r_v_path)
    meta = result.meta()
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    runner.manifest.log_output("backproject_r_per_layer", r_per_layer_path)
    runner.manifest.log_output("backproject_r_v_per_head", r_v_path)

    print(
        f"✓ Back-projected through layers {L_star}..0  "
        f"(H={result.n_heads}, KV={result.n_kv_heads}, d_head={result.head_dim})"
    )
    print(f"  r_v_per_head: {tuple(result.r_v_per_head.shape)}  ->  {out_dir}")
    norms = meta["r_norms_per_layer"]
    print(f"  ||r^(l)|| layer 0 -> L*: {norms[0]:.3f} ... {norms[-1]:.3f}")
    return result
