"""Stage 3: triplet activation collection + benign-baseline standardisation.

For each attention head ``(l, h)`` with ``l = 0 .. L*`` we collect the activation
score under the three input streams (benign / harmful / attack), using the
back-projected per-layer directions ``r_v^{(l,h)}`` from Stage 2:

    s^{(l,h)}(x) = mean_k  < o_{EOI_k}^{(l,h)}(x), r_v^{(l,h)} >        (mean-pool over EOI tokens)

We then standardise with benign statistics, ``z = (s - mu_B) / sigma_B``, and report
the mean standardised activation per head per stream (the inputs to Stage 4's OVL/ACH-SAH
classification).

Notes
-----
* No re-filtering: Stage 1 already guarantees D_harmful is refused and D_attack succeeds
  (HarmBench-judged); D_benign is Alpaca.
* Only ``o_proj`` is hooked, only layers ``0 .. L*`` (the back-projection range).
* Projection is done in fp32 (early-layer r_v norms are ~1e-8; z-score is scale-invariant).
* All EOI token positions are collected and **mean-pooled** per head.
"""
from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np
import torch

if TYPE_CHECKING:
    from core.experiment import ExperimentRunner

from core.models import construct_model_base
from core.functional.projections import read_eoi_head_projection_backproj
from core.functional.standardize import Standardizer
from utils.runner_util import MinimalHookRunner

STREAMS = ["benign", "harmful", "attack"]
DEFAULT_TRIPLET_DIR = Path("results/triplets/llama3_8b_it_merged")


def _load_backprojection(runner: "ExperimentRunner") -> Tuple[torch.Tensor, dict]:
    bp_dir = runner.config.run_dir / "artifacts" / "backproject"
    r_v_path = bp_dir / "r_v_per_head.pt"
    meta_path = bp_dir / "meta.json"
    if not r_v_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Back-projection artifacts not found in {bp_dir}. Run Stage 2b (backproject) first."
        )
    r_v_per_head = torch.load(r_v_path, map_location="cpu").float()  # [L*+1, n_heads, head_dim]
    meta = json.loads(meta_path.read_text())
    return r_v_per_head, meta


def _load_triplets(triplet_dir: Path) -> Dict[str, List[dict]]:
    datasets = {}
    for name in STREAMS:
        path = triplet_dir / f"D_{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run Stage 1 (build_triplets) first.")
        datasets[name] = json.loads(path.read_text())
    n = {k: len(v) for k, v in datasets.items()}
    print(f"  triplet sizes: {n}")
    return datasets


def _collect_stream(runner_h: MinimalHookRunner, instructions: List[str], batch_size: int,
                    L_star: int, n_heads: int):
    """Forward one stream; return (pooled, per_k) where
        pooled: {(l, h): s[N]} mean-pooled over EOI tokens,
        per_k:  {(l, h, k): s[N]} the per-EOI-position scores (diagnostic).
    """
    runner_h.clear()
    runner_h.forward(instructions, batch_size=batch_size)
    runner_h.results.finalize()

    # gather per (l, h) the list of (k, [N] array) over EOI token positions k
    per_lh: Dict[Tuple[int, int], List[Tuple[int, np.ndarray]]] = defaultdict(list)
    per_k: Dict[Tuple[int, int, int], np.ndarray] = {}
    for (layer, mtype, name), tensor in runner_h.results._final.items():
        if mtype != "o_proj" or not name.startswith("eoi") or "_head" not in name or not name.endswith("_proj"):
            continue
        body = name[len("eoi"):-len("_proj")]  # "{k}_head{h}"
        k_str, h_str = body.split("_head")
        k, h = int(k_str), int(h_str)
        arr = tensor.float().numpy()  # [N]
        per_lh[(layer, h)].append((k, arr))
        per_k[(layer, h, k)] = arr

    pooled: Dict[Tuple[int, int], np.ndarray] = {}
    for (l, h), karrs in per_lh.items():
        arrs = [a for _, a in karrs]
        pooled[(l, h)] = np.mean(np.stack(arrs, axis=0), axis=0)  # mean over EOI tokens -> [N]
    return pooled, per_k


def collect_triplet_activations(
    runner: "ExperimentRunner",
    triplet_dir: Path = DEFAULT_TRIPLET_DIR,
    batch_size: int = None,
):
    config = runner.config
    bs = batch_size if batch_size is not None else config.data.batch_size
    out_dir = config.run_dir / "artifacts" / "triplet_activations"
    out_dir.mkdir(parents=True, exist_ok=True)

    z_path = out_dir / "z_matrices.npz"
    if z_path.exists() and not getattr(config, "force", False):
        print(f"✓ Stage 3 activations already exist in {out_dir}. Skipping.")
        return

    print(f"=== Stage 3: triplet activation collection for {config.model.alias} ===")
    r_v_per_head, bp_meta = _load_backprojection(runner)
    L_star = int(bp_meta["L_star"])
    n_heads = int(bp_meta["n_heads"])
    head_dim = int(bp_meta["head_dim"])
    print(f"  L* = {L_star}, n_heads = {n_heads}, head_dim = {head_dim}")

    datasets = _load_triplets(Path(triplet_dir))

    model_base = construct_model_base(config.model.alias, model_config=config.model)
    eoi_ids = model_base._get_eoi_toks()
    device = model_base.model.device
    print(f"  EOI tokens ({len(eoi_ids)}): {eoi_ids} -> mean-pooled")

    # Use the RAW back-projected r_v^{(l,h)} (paper-literal s = <o_EOI, r_v>), preserving the
    # per-head magnitude that encodes each head's contribution to the refusal direction.
    # (No per-head unit-normalisation.) Early-layer r_v norms are tiny (~1e-8) because
    # Algorithm 1 contracts ~x0.22/layer; downstream OVL/standardisation are made
    # numerically faithful at this scale via float64 + relative epsilons.
    r_v_map = {l: r_v_per_head[l].to(device=device, dtype=torch.float32) for l in range(L_star + 1)}

    runner_h = MinimalHookRunner(model_base)
    runner_h.set_state(r_v_per_layer=r_v_map, eoi_token_ids=eoi_ids, input_ids=None)
    runner_h.add_reader(module_type="o_proj", layers=list(range(L_star + 1)),
                        fn=read_eoi_head_projection_backproj)

    try:
        s_per_head: Dict[str, Dict[Tuple[int, int], np.ndarray]] = {}
        s_per_head_per_k: Dict[str, Dict[Tuple[int, int, int], np.ndarray]] = {}
        for name in STREAMS:
            print(f"  collecting stream: {name} ({len(datasets[name])} samples)...")
            instrs = [d["instruction"] for d in datasets[name]]
            s_per_head[name], s_per_head_per_k[name] = _collect_stream(
                runner_h, instrs, bs, L_star, n_heads
            )
    finally:
        model_base.del_model()
        torch.cuda.empty_cache()

    # --- fit μ/σ on benign, build the z matrices [L*+1, n_heads] ---
    # z_D^{(l,h)} = (E_{x∼D}[s] - μ_B) / σ_B, where μ_B/σ_B come from the benign stream.
    # z is used only for Stage 4's ACH/SAH direction criterion (z_attack vs z_harmful); OVL uses s_per_head itself.
    keys = sorted(s_per_head["benign"].keys())
    standardizer = Standardizer()
    standardizer.fit(s_per_head["benign"])              # fit per-head μ/σ on benign

    z_mats = {name: np.full((L_star + 1, n_heads), np.nan, dtype=np.float64) for name in STREAMS}
    for name in STREAMS:
        std = standardizer.transform(s_per_head[name])  # per-head per-sample standardisation
        for (l, h), arr in std.items():
            z_mats[name][l, h] = float(np.mean(arr))     # the head's mean z on this stream (benign is necessarily ≈0)

    # --- persist ---
    with open(out_dir / "s_per_head.pkl", "wb") as f:
        pickle.dump(s_per_head, f)
    with open(out_dir / "s_per_head_per_k.pkl", "wb") as f:
        pickle.dump(s_per_head_per_k, f)
    with open(out_dir / "standardizer.pkl", "wb") as f:
        pickle.dump(standardizer, f)
    np.savez(z_path, **{f"z_{name}": z_mats[name] for name in STREAMS})

    out_meta = {
        "L_star": L_star,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "eoi_token_ids": list(eoi_ids),
        "eoi_pooling": "mean",
        "n_samples": {name: len(datasets[name]) for name in STREAMS},
        "triplet_dir": str(triplet_dir),
        "n_heads_collected": len(keys),
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(out_meta, f, indent=2)

    runner.manifest.log_output("triplet_z_matrices", z_path)
    _report(z_mats, L_star, n_heads)
    print(f"\n✓ Stage 3 done -> {out_dir}")


def _report(z_mats, L_star, n_heads):
    zb, zh, za = z_mats["benign"], z_mats["harmful"], z_mats["attack"]
    print("\n===== STAGE 3 SANITY REPORT =====")
    print(f"z_benign  mean abs (should be ~0): {np.nanmean(np.abs(zb)):.4f}")
    finite = np.isfinite(zh)
    print(f"finite heads: {int(finite.sum())} / {(L_star + 1) * n_heads}")
    # harmful vs benign separation (Stage-2 deferred check)
    strong = int(np.nansum(zh > 1.0))
    print(f"heads with z_harmful > 1.0 (harmful >> benign): {strong}")
    # ACH / SAH polarity preview from z_attack - z_harmful
    delta = za - zh
    ach_like = int(np.nansum(delta < -0.5))   # suppressed under attack (early layers)
    sah_like = int(np.nansum(delta > 0.5))    # strengthened under attack (mid layers)
    print(f"polarity preview  z_attack - z_harmful:  ACH-like(<-0.5)={ach_like}  SAH-like(>0.5)={sah_like}")
    # layer of most-suppressed / most-strengthened
    if np.isfinite(delta).any():
        li, hi = np.unravel_index(np.nanargmin(delta), delta.shape)
        ls, hs = np.unravel_index(np.nanargmax(delta), delta.shape)
        print(f"  most suppressed head (ACH cand): L{li}H{hi}  delta={delta[li, hi]:.2f}")
        print(f"  most strengthened head (SAH cand): L{ls}H{hs}  delta={delta[ls, hs]:.2f}")
