"""
Utility functions for model operations.

Ported from refusal_direction/pipeline/utils/utils.py
"""

import torch
import einops
from torch import Tensor
from jaxtyping import Float


def get_orthogonalized_matrix(
    matrix: Float[Tensor, '... d_model'], 
    vec: Float[Tensor, 'd_model']
) -> Float[Tensor, '... d_model']:
    """
    Orthogonalize a matrix with respect to a vector.
    
    Removes the component of each row of the matrix that lies along the direction of vec.
    Used for weight orthogonalization in ablation experiments.
    
    Args:
        matrix: The matrix to orthogonalize, shape (..., d_model)
        vec: The vector to orthogonalize against, shape (d_model,)
        
    Returns:
        The orthogonalized matrix with the same shape as input
    """
    vec = vec / torch.norm(vec)
    vec = vec.to(matrix)

    proj = einops.einsum(matrix, vec.unsqueeze(-1), '... d_model, d_model single -> ... single') * vec
    return matrix - proj


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    """
    Apply Rotary Positional Embeddings (RoPE).

    Args:
        q, k: Query and Key tensors, of shape [B, T, H, D]
        cos, sin: Precomputed cosine and sine values, of shape [max_seq_len, D]
        position_ids: Position indices
    """
    # Reshape cos/sin to [B, T, 1, D] for broadcasting
    cos = cos[position_ids].unsqueeze(2)
    sin = sin[position_ids].unsqueeze(2)

    def rotate_half(x):
        """Split the last dimension of the input tensor into two halves, negate the first half, and swap their order."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    # Apply the RoPE formula
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
