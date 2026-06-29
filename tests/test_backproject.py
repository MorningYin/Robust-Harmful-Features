"""Unit tests for the OV-circuit recursive back-projection (Algorithm 1).

Run with:  python -m pytest tests/test_backproject.py -q
(or plain `python tests/test_backproject.py` for a dependency-free smoke run).

The tests use tiny synthetic weights so the recursion can be checked against an
explicit reference implementation, including the GQA head->kv-head routing.
"""
from __future__ import annotations

import torch

from core.direction.backproject import backproject_refusal_direction


def _reference(o_weights, v_weights, r_Lstar, L_star, n_heads, n_kv_heads, head_dim):
    """Naive per-head reference following the algorithm literally."""
    kv_group = n_heads // n_kv_heads
    d_model = r_Lstar.shape[0]
    r = r_Lstar.clone().double()
    r_per_layer = {L_star: r.clone()}
    r_v_per_head = {}
    for l in range(L_star, -1, -1):
        W_O = o_weights[l].double()  # [d_model, n_heads*head_dim]
        for h in range(n_heads):
            W_O_h = W_O[:, h * head_dim:(h + 1) * head_dim]  # [d_model, head_dim]
            r_v_per_head[(l, h)] = W_O_h.t() @ r
        if l == 0:
            break
        W_V = v_weights[l].double()  # [n_kv*head_dim, d_model]
        r_prev = torch.zeros(d_model, dtype=torch.double)
        for h in range(n_heads):
            kv = h // kv_group
            W_V_h = W_V[kv * head_dim:(kv + 1) * head_dim, :]  # [head_dim, d_model]
            r_prev += W_V_h.t() @ r_v_per_head[(l, h)]
        r = r_prev
        r_per_layer[l - 1] = r.clone()
    return r_per_layer, r_v_per_head


def _make_case(L_star=4, n_heads=8, n_kv_heads=2, head_dim=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    d_model = n_heads * head_dim
    n_layers = L_star + 1
    o_weights = [torch.randn(d_model, n_heads * head_dim, generator=g) for _ in range(n_layers)]
    v_weights = [torch.randn(n_kv_heads * head_dim, d_model, generator=g) for _ in range(n_layers)]
    r_Lstar = torch.randn(d_model, generator=g)
    return o_weights, v_weights, r_Lstar, L_star, n_heads, n_kv_heads, head_dim


def test_matches_reference_gqa():
    case = _make_case()
    o_w, v_w, r, L, H, KV, D = case
    res = backproject_refusal_direction(o_w, v_w, r, L, H, KV, D, dtype=torch.float64)
    ref_layer, ref_head = _reference(*case)

    # per-head r_v
    for l in range(L + 1):
        for h in range(H):
            assert torch.allclose(res.r_v_per_head[l, h].double(), ref_head[(l, h)], atol=1e-9), (
                f"r_v mismatch at layer {l} head {h}"
            )
    # per-layer r
    for l in range(L + 1):
        assert torch.allclose(res.r_per_layer[l].double(), ref_layer[l], atol=1e-9), (
            f"r mismatch at layer {l}"
        )


def test_identity_at_Lstar():
    """r^{(L*)} must equal the input direction; r_v^{(L*,h)} == (W_O^{(L*,h)})^T r."""
    o_w, v_w, r, L, H, KV, D = _make_case()
    res = backproject_refusal_direction(o_w, v_w, r, L, H, KV, D, dtype=torch.float64)
    assert torch.allclose(res.r_per_layer[L].double(), r.double(), atol=1e-12)
    W_O = o_w[L].double()
    for h in range(H):
        expected = W_O[:, h * D:(h + 1) * D].t() @ r.double()
        assert torch.allclose(res.r_v_per_head[L, h].double(), expected, atol=1e-12)


def test_mha_equals_gqa_when_kv_equals_heads():
    """With n_kv_heads == n_heads (standard MHA) routing is the identity grouping."""
    o_w, v_w, r, L, H, _, D = _make_case(n_heads=4, n_kv_heads=4, head_dim=2)
    res = backproject_refusal_direction(o_w, v_w, r, L, H, H, D, dtype=torch.float64)
    ref_layer, _ = _reference(o_w, v_w, r, L, H, H, D)
    for l in range(L + 1):
        assert torch.allclose(res.r_per_layer[l].double(), ref_layer[l], atol=1e-9)


def test_shapes_and_dtype():
    o_w, v_w, r, L, H, KV, D = _make_case()
    res = backproject_refusal_direction(o_w, v_w, r, L, H, KV, D)
    assert res.r_per_layer.shape == (L + 1, H * D)
    assert res.r_v_per_head.shape == (L + 1, H, D)
    assert res.r_per_layer.dtype == torch.float32
    m = res.meta()
    assert m["kv_group"] == H // KV
    assert len(m["r_norms_per_layer"]) == L + 1


if __name__ == "__main__":
    test_matches_reference_gqa()
    test_identity_at_Lstar()
    test_mha_equals_gqa_when_kv_equals_heads()
    test_shapes_and_dtype()
    print("all backproject tests passed")
