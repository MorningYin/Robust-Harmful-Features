"""Projection data collection: gather component projection values from the model."""

from __future__ import annotations

from typing import Dict, Tuple, Union
import numpy as np
import torch

from utils.runner_util import MinimalHookRunner
from core.models.base import ModelBase


# Component key type: tuple (module_type, layer, eoi_k) or (module_type, layer, eoi_k, head)
ComponentKey = Union[Tuple[str, int, int], Tuple[str, int, int, int]]


def read_eoi_projection_unified(ctx, inp: torch.Tensor, out: torch.Tensor):
    """
    Unified reader callback for:
      - module_type == "mlp": use out[B,T,d] to compute eoi{k}_proj
      - module_type == "o_proj": use inp[B,T,d] + W_O to compute eoi{k}_head{h}_proj

    ctx.state must contain:
      - direction: Tensor[d_model]
      - eoi_token_ids: List[int]  (EOI token *sequence*, matched contiguously)
      - input_ids: Tensor[B,T]

    For o_proj, also need head count:
      - ctx.state["n_heads"] (preferred) OR ctx.state["model_config"].num_attention_heads
    """
    direction: torch.Tensor = ctx.state["direction"]          # [d]
    eoi_ids = ctx.state["eoi_token_ids"]                      # List[int]
    eoi_len = len(eoi_ids)
    input_ids: torch.Tensor = ctx.state["input_ids"]          # [B, T]

    if ctx.module_type not in ("mlp", "o_proj"):
        return  # safety: ignore other module_type if accidentally used

    # -------- choose tensor x to index EOI positions --------
    # mlp -> out ; o_proj -> inp
    x = out if ctx.module_type == "mlp" else inp
    if x.ndim != 3:
        return
    B, T, d_model = x.shape

    # Ensure direction is on the correct device/dtype for this layer
    if direction.device != x.device or direction.dtype != x.dtype:
        direction = direction.to(device=x.device, dtype=x.dtype)

    # -------- helper: find last EOI sequence start for each sample --------
    def find_last_eoi_start(b: int) -> int | None:
        # scan backwards for contiguous match of eoi_ids
        for t in range(T - eoi_len, -1, -1):
            ok = True
            for i, tid in enumerate(eoi_ids):
                if int(input_ids[b, t + i]) != int(tid):
                    ok = False
                    break
            if ok:
                return t
        
        return None

    # =========================================================================
    # Case 1) MLP: save eoi{k}_proj (no head)
    # =========================================================================
    if ctx.module_type == "mlp":
        buckets = {}  # k -> list[scalar]

        for b in range(B):
            start = find_last_eoi_start(b)
            if start is None:
                raise RuntimeError(
                    f"EOI sequence {eoi_ids} not found in input_ids[{b}] = {input_ids[b].tolist()[:50]}... "
                    f"(showing first 50 tokens). Check if the prompt is correctly templated."
                )
            for k in range(eoi_len):
                pos = start + k
                if pos >= T:
                    break
                val = x[b, pos, :] @ direction  # scalar
                buckets.setdefault(k, []).append(val)

        for k, vals in buckets.items():
            if vals:
                ctx.save(f"eoi{k}_proj", torch.stack(vals, dim=0).detach().cpu())
        return

    # =========================================================================
    # Case 2) o_proj: save eoi{k}_head{h}_proj
    #   inp is concat-heads; use W_O slices via v_all = W^T @ direction
    # =========================================================================
    # infer n_heads
    n_heads = ctx.state.get("n_heads", None)
    if n_heads is None:
        cfg = ctx.state.get("model_config", None)
        if cfg is not None and hasattr(cfg, "num_attention_heads"):
            n_heads = int(cfg.num_attention_heads)

    if n_heads is None or n_heads <= 0 or (d_model % n_heads != 0):
        raise RuntimeError(
            f"Cannot infer n_heads for o_proj. Got n_heads={n_heads}, d_model={d_model}. "
            f"Set runner.set_state(n_heads=..., model_config=model_base.model.config)."
        )
    head_dim = d_model // n_heads

    W = getattr(ctx.module, "weight", None)
    if W is None:
        raise RuntimeError("Hooked o_proj module has no .weight; expected Linear-like module.")

    # v_all: [H, Dh]
    v_all = (W.t() @ direction).view(n_heads, head_dim)

    buckets = {}  # (k,h) -> list[scalar]

    for b in range(B):
        start = find_last_eoi_start(b)
        if start is None:
            raise RuntimeError(
                f"EOI sequence {eoi_ids} not found in input_ids[{b}] = {input_ids[b].tolist()[:50]}... "
                f"(showing first 50 tokens). Check if the prompt is correctly templated."
            )
        for k in range(eoi_len):
            pos = start + k
            if pos >= T:
                break

            x_heads = x[b, pos, :].view(n_heads, head_dim)     # [H, Dh]
            proj_heads = (x_heads * v_all).sum(dim=-1)         # [H]

            # store per head
            for h in range(n_heads):
                buckets.setdefault((k, h), []).append(proj_heads[h])

    # save per (k,h)
    for (k, h), vals in buckets.items():
        if vals:
            ctx.save(f"eoi{k}_head{h}_proj", torch.stack(vals, dim=0).detach().cpu())


def read_eoi_head_projection_backproj(ctx, inp: torch.Tensor, out: torch.Tensor):
    """Per-head EOI projection using the back-projected per-layer directions (Stage 3).

    Unlike :func:`read_eoi_projection_unified` (which applies a single global
    ``r^{(L*)}`` at every layer), this reader uses the **layer-specific** direction
    ``r_v^{(l,h)} = (W_O^{(l,h)})^T r^{(l)}`` produced by Algorithm 1 (Stage 2). For
    head ``h`` it computes the activation score at every EOI token position::

        s_k^{(l,h)} = < o_{EOI_k}^{(l,h)}, r_v^{(l,h)} >

    where ``o_{EOI_k}^{(l,h)}`` is the o_proj input slice for head ``h`` at EOI token
    ``k`` (the concatenated per-head attention outputs). Saved per ``(k, h)`` as
    ``eoi{k}_head{h}_proj``; the stage mean-pools over ``k``.

    The dot product is done in **float32** because early-layer ``r_v`` norms are tiny
    (~1e-8); the per-head z-score standardisation downstream is scale-invariant, so this
    only needs to preserve relative precision.

    ``ctx.state`` must provide:
      - ``r_v_per_layer``: ``Dict[int, Tensor[n_heads, head_dim]]`` (fp32) — only layers
        present in the dict are scored; others are skipped.
      - ``eoi_token_ids``: ``List[int]`` EOI token sequence (matched contiguously).
      - ``input_ids``: ``Tensor[B, T]`` for the current batch.
    """
    if ctx.module_type != "o_proj":
        return
    r_v_map = ctx.state.get("r_v_per_layer")
    if r_v_map is None:
        raise RuntimeError("ctx.state['r_v_per_layer'] missing; set it via runner.set_state(...).")
    r_v = r_v_map.get(ctx.layer)
    if r_v is None:
        return  # layer beyond L* (no back-projected direction) -> skip

    eoi_ids = ctx.state["eoi_token_ids"]
    eoi_len = len(eoi_ids)
    input_ids: torch.Tensor = ctx.state["input_ids"]

    x = inp
    if x.ndim != 3:
        return
    B, T, d_model = x.shape
    n_heads, head_dim = r_v.shape
    if n_heads * head_dim != d_model:
        raise RuntimeError(
            f"r_v shape {(n_heads, head_dim)} incompatible with o_proj input d_model={d_model} "
            f"at layer {ctx.layer}."
        )
    r_v = r_v.to(device=x.device, dtype=torch.float32)

    def find_last_eoi_start(b: int):
        for t in range(T - eoi_len, -1, -1):
            if all(int(input_ids[b, t + i]) == int(eoi_ids[i]) for i in range(eoi_len)):
                return t
        return None

    # also probe the last instruction *content* token (position start-1, the token
    # right before the first EOI token) as a diagnostic: early layers may carry the
    # harmful semantics there even when the post-instruction template tokens do not.
    collect_content = bool(ctx.state.get("collect_content_token", False))

    buckets = {}  # (k, h) -> list of per-sample scalars (per EOI position k, per head h)
    content = {}  # h -> list of per-sample scalars (diagnostic only: last instruction content token)
    for b in range(B):
        start = find_last_eoi_start(b)                  # Start position of this sample's EOI sequence
        if start is None:
            raise RuntimeError(
                f"EOI sequence {eoi_ids} not found in input_ids[{b}]; check prompt templating."
            )
        for k in range(eoi_len):                        # Iterate over the 5 EOI token positions
            pos = start + k
            if pos >= T:
                break
            # x[b,pos] is the o_proj input (concatenated per-head outputs); view as per-head
            # [n_heads, head_dim], in the same order as the reshape of r_v in backproject (head-major).
            # fp32 prevents precision loss for early-layer r_v ~1e-8.
            x_heads = x[b, pos, :].to(torch.float32).view(n_heads, head_dim)  # [H, Dh]
            # Per-head dot product = <o_EOI^{(l,h)}, r_v^{(l,h)}> = s_k^{(l,h)} (the paper's activation score)
            proj_heads = (x_heads * r_v).sum(dim=-1)                          # [H]
            for h in range(n_heads):
                buckets.setdefault((k, h), []).append(proj_heads[h])
        # Diagnostic branch (disabled in the main pipeline): projection of the instruction's last content
        # token (one position before EOI), used to probe "where the early-layer signal is".
        if collect_content and start - 1 >= 0:
            xc = x[b, start - 1, :].to(torch.float32).view(n_heads, head_dim)
            pc = (xc * r_v).sum(dim=-1)
            for h in range(n_heads):
                content.setdefault(h, []).append(pc[h])

    for (k, h), vals in buckets.items():
        if vals:
            ctx.save(f"eoi{k}_head{h}_proj", torch.stack(vals, dim=0).detach().cpu())
    for h, vals in content.items():
        if vals:
            ctx.save(f"content_head{h}_proj", torch.stack(vals, dim=0).detach().cpu())


def collect_component_projections(
    model_base: ModelBase,
    datasets: Dict[str, list],
    batch_size: int,
    direction: torch.Tensor,
    eoi_token_ids: list[int],
) -> Dict[str, Dict[ComponentKey, np.ndarray]]:
    """
    Collect projection data for all components.

    This function is only responsible for "collecting projections"; it does no
    filtering or statistics.

    Args:
        model_base: model base class (contains model and the _get_eoi_toks method)
        datasets: dataset dict, keyed by split name, with values being lists of samples
                  (each sample has an "instruction" field)
        batch_size: batch size
        direction: refusal direction vector [d_model]
        eoi_token_ids: list of EOI token IDs

    Returns:
        proj_data: dict {split_name: {component_key: np.ndarray}}
        where component_key is:
        - ('mlp', layer, eoi_k) or
        - ('o_proj', layer, eoi_k, head)
    """
    model_base.model.eval()
    
    model_dtype = next(model_base.model.parameters()).dtype
    direction_device = direction.to(device=model_base.model.device, dtype=model_dtype)
    
    runner = MinimalHookRunner(model_base)
    
    cfg = getattr(model_base.model, "config", None)
    n_heads = None
    if cfg is not None and hasattr(cfg, "num_attention_heads"):
        n_heads = int(cfg.num_attention_heads)
    
    runner.set_state(
        direction=direction_device,
        eoi_token_ids=eoi_token_ids,
        input_ids=None,
        model_config=cfg,
        n_heads=n_heads,
    )
    
    for module_type in ["o_proj", "mlp"]:
        runner.add_reader(module_type=module_type, layers=None, fn=read_eoi_projection_unified)
    
    # Collect projection data for all splits
    proj_data: Dict[str, Dict[ComponentKey, np.ndarray]] = {}

    for split_name, dataset in datasets.items():
        runner.clear()
        instructions = [item["instruction"] for item in dataset]

        # For memory-sensitive models like Qwen, dynamically adjust batch_size
        effective_batch_size = batch_size
        if "qwen" in model_base.model_name_or_path.lower():
            # Qwen models may need a smaller batch_size
            effective_batch_size = min(batch_size, 8)

        runner.forward(instructions, batch_size=effective_batch_size)
        runner.results.finalize()

        # Free GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        proj_data[split_name] = {}
        
        for (layer, module_type, name), tensor in runner.results._final.items():
            if not name.startswith("eoi") or not name.endswith("_proj"):
                continue
            
            # Parse the name format:
            # - MLP: eoi{k}_proj -> (module_type, layer, eoi_k)
            # - o_proj: eoi{k}_head{h}_proj -> (module_type, layer, eoi_k, head)
            name_body = name[len("eoi"):-len("_proj")]  # Strip the "eoi" prefix and "_proj" suffix

            # Check whether it contains head information
            if "_head" in name_body:
                # Format: {k}_head{h}
                parts = name_body.split("_head")
                if len(parts) != 2:
                    continue
                try:
                    eoi_k = int(parts[0])
                    head = int(parts[1])
                    key: ComponentKey = (module_type, layer, eoi_k, head)
                except ValueError:
                    continue
            else:
                # Format: {k} (MLP)
                try:
                    eoi_k = int(name_body)
                    key: ComponentKey = (module_type, layer, eoi_k)
                except ValueError:
                    continue
            
            proj_data[split_name][key] = tensor.float().cpu().numpy()
    
    return proj_data