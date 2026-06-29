"""Recursively back-project the refusal direction layer by layer along the OV circuit.

Implements the paper's **Algorithm 1 (Back-tracing of the Refusal Direction)**
(Methodology section "Backward Propagation of the Refusal Direction").

Given a mid-layer refusal direction ``r^{(L*)}``, trace it backward layer by layer along
each attention head's OV circuit::

    for l = L* down to 0:
        r^{(l-1)} = 0
        for h = 1..H:
            r_v^{(l,h)}  = (W_O^{(l,h)})^T r^{(l)}        # head output-space direction (d_head)
            r_in^{(l,h)} = (W_V^{(l,h)})^T r_v^{(l,h)}    # back to the residual stream (d_model)
            r^{(l-1)}   += r_in^{(l,h)}

The whole process is **purely linear and data-independent**: it uses only the weight
matrices ``W_O`` / ``W_V`` and requires no forward pass. LayerNorm/RMSNorm and MLP blocks
are deliberately ignored (Appendix B justifies this scope choice).

The key product is the per-head direction ``r_v^{(l,h)}``: downstream activation collection
uses it to score each head ``s^{(l,h)}(x) = <o_EOI^{(l,h)}(x), r_v^{(l,h)}>``.

Grouped-query attention (GQA)
-----------------------------
For models like Llama-3, the value projection has fewer heads than the query/output
projections (``n_kv_heads < n_heads``). Query head ``h`` reads the value of KV head
``kv(h) = h // (n_heads // n_kv_heads)``. The ``r_v`` step is unaffected (W_O is full-width,
one block per query head); but the ``r_in`` step must back-project each query head's ``r_v``
through the ``W_V`` shared by the KV group it belongs to.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch


@dataclass
class BackprojectionResult:
    """Output of :func:`backproject_refusal_direction`.

    Attributes
    ----------
    L_star:
        the layer from which the refusal direction was extracted (the recursion start).
    r_per_layer:
        tensor ``[L_star + 1, d_model]``. Row ``l`` is ``r^{(l)}`` (``l = 0 .. L_star``),
        so ``r_per_layer[L_star]`` is the input direction.
    r_v_per_head:
        tensor ``[L_star + 1, n_heads, head_dim]``. ``[l, h]`` is the head output-space
        direction ``r_v^{(l,h)}`` used to score head ``(l, h)``.
    """

    L_star: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_model: int
    r_per_layer: torch.Tensor
    r_v_per_head: torch.Tensor

    def r_v(self, layer: int, head: int) -> torch.Tensor:
        return self.r_v_per_head[layer, head]

    def meta(self) -> dict:
        return {
            "L_star": int(self.L_star),
            "n_layers": int(self.n_layers),
            "n_heads": int(self.n_heads),
            "n_kv_heads": int(self.n_kv_heads),
            "head_dim": int(self.head_dim),
            "d_model": int(self.d_model),
            "kv_group": int(self.n_heads // self.n_kv_heads),
            "r_norms_per_layer": [float(self.r_per_layer[l].norm()) for l in range(self.r_per_layer.shape[0])],
        }


def backproject_refusal_direction(
    o_proj_weights: Sequence[torch.Tensor],
    v_proj_weights: Sequence[torch.Tensor],
    r_Lstar: torch.Tensor,
    L_star: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype = torch.float32,
) -> BackprojectionResult:
    """Run Algorithm 1.

    Parameters
    ----------
    o_proj_weights:
        per-layer output projection weights, each of shape ``[d_model, n_heads * head_dim]``
        (the ``nn.Linear.weight`` convention: ``[out_features, in_features]``). Must be
        indexable by layer ``0 .. L_star``.
    v_proj_weights:
        per-layer value projection weights, each of shape ``[n_kv_heads * head_dim, d_model]``.
    r_Lstar:
        the refusal direction at layer ``L_star``, of shape ``[d_model]``.
    L_star, n_heads, n_kv_heads, head_dim:
        architecture constants.
    dtype:
        computation precision. Defaults to ``float32`` — back-projection multiplies O(L*)
        matrices in a chain and sums O(n_heads) terms, so fp16/bf16 would accumulate
        noticeable error.
    """
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads}).")
    kv_group = n_heads // n_kv_heads

    d_model = int(r_Lstar.shape[-1])
    if d_model != n_heads * head_dim:
        # Llama-style models always satisfy d_model == n_heads * head_dim; still do a defensive check here.
        raise ValueError(
            f"d_model ({d_model}) != n_heads * head_dim ({n_heads} * {head_dim}). "
            "Check the model's head_dim / hidden_size."
        )

    r = r_Lstar.detach().to(dtype=dtype, device="cpu").clone()

    r_per_layer = torch.zeros(L_star + 1, d_model, dtype=dtype)
    r_v_per_head = torch.zeros(L_star + 1, n_heads, head_dim, dtype=dtype)
    r_per_layer[L_star] = r

    # Go all the way back from L* to 0; r is always "the refusal direction r^{(l)} of the current
    # layer l", and is updated to r^{(l-1)} at the end of the loop
    for l in range(L_star, -1, -1):
        W_O = o_proj_weights[l].detach().to(dtype=dtype, device="cpu")  # [d_model, n_heads*head_dim]
        if W_O.shape != (d_model, n_heads * head_dim):
            raise ValueError(
                f"layer {l} o_proj weight shape {tuple(W_O.shape)} != "
                f"expected {(d_model, n_heads * head_dim)}."
            )

        # Step 1: r_v^{(l,h)} = (W_O^{(l,h)})^T r^{(l)}, computing all heads at once.
        #   W_O.t() @ r → [n_heads*head_dim], reshaped into per-head [n_heads, head_dim].
        #   The reshape is head-major (head 0's head_dim values, then head 1's, ...), and must match the
        #   view(n_heads, head_dim) order of the o_proj input in the reader, or the heads won't line up.
        #   This is the scoring direction for Stage 3.
        r_v = (W_O.t() @ r).view(n_heads, head_dim)  # [n_heads, head_dim]
        r_v_per_head[l] = r_v

        if l == 0:                                   # Layer 0 only needs r_v; no need to step back another layer
            break

        W_V = v_proj_weights[l].detach().to(dtype=dtype, device="cpu")  # [n_kv_heads*head_dim, d_model]
        if W_V.shape != (n_kv_heads * head_dim, d_model):
            raise ValueError(
                f"layer {l} v_proj weight shape {tuple(W_V.shape)} != "
                f"expected {(n_kv_heads * head_dim, d_model)}."
            )
        W_V = W_V.view(n_kv_heads, head_dim, d_model)  # [n_kv, head_dim, d_model], one block per KV head

        # Step 2 (the GQA key step): r^{(l-1)} = Σ_h (W_V^{kv(h)})^T r_v[h]
        #   Query head h shares the V of KV head kv(h)=h//kv_group. Equivalently, first sum the r_v of
        #   the query heads in the same KV group, then multiply by each KV head's W_V only once:
        #   r^{(l-1)} = Σ_kv (W_V^{kv})^T (Σ_{h∈group kv} r_v[h]).
        #   r_v.view(n_kv, kv_group, head_dim) maps heads 0..3→group 0, 4..7→group 1, ..., consistent with h//kv_group.
        r_v_grouped = r_v.view(n_kv_heads, kv_group, head_dim).sum(dim=1)  # [n_kv, head_dim]
        # einsum "khe,kh->e": for each kv head compute (W_V^{kv})^T @ r_v_grouped[kv] (summing over the head_dim=h axis),
        #   then sum over the kv axis → [d_model]. This gives the previous layer's refusal direction r^{(l-1)}.
        r = torch.einsum("khe,kh->e", W_V, r_v_grouped)  # [d_model]
        r_per_layer[l - 1] = r

    return BackprojectionResult(
        L_star=L_star,
        n_layers=len(o_proj_weights),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        d_model=d_model,
        r_per_layer=r_per_layer,
        r_v_per_head=r_v_per_head,
    )


def backproject_from_model(
    model_base,
    r_Lstar: torch.Tensor,
    L_star: int,
    dtype: torch.dtype = torch.float32,
) -> BackprojectionResult:
    """Convenience wrapper: read W_O / W_V and config (head counts, etc.) from ``ModelBase``, then call backproject_refusal_direction."""
    cfg = model_base.model.config
    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))

    o_mods = list(model_base._get_o_proj_modules())
    v_mods = list(model_base._get_v_proj_modules())
    o_weights: List[torch.Tensor] = [m.weight for m in o_mods]
    v_weights: List[torch.Tensor] = [m.weight for m in v_mods]

    return backproject_refusal_direction(
        o_proj_weights=o_weights,
        v_proj_weights=v_weights,
        r_Lstar=r_Lstar,
        L_star=L_star,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
    )
