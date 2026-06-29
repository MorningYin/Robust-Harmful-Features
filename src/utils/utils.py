# -*- coding: utf-8 -*-
"""
direction_utils.py

Low-level utility functions related to direction vectors: loading, normalization, mode parsing, etc.
Pure functions, side-effect free, reusable.
"""

from pathlib import Path
import torch

def load_direction_global(path: Path) -> torch.Tensor:
    """Load and normalize the global direction vector.

    Low-level logic: pure function, side-effect free.

    Args:
        path: Path to the global direction file (typically direction.pt)

    Returns:
        The normalized global direction vector, shape (d_model,)
    """
    if not path.exists():
        raise FileNotFoundError(f"Global direction file not found: {path}")
    vec = torch.load(path, map_location="cpu")
    return vec / vec.norm()


def resolve_eoi_marker(model_base) -> str:
    """Get the EOI marker from model_base."""
    try:
        # Get the EOI tokens, then decode them to a string
        eoi_tokens = model_base._get_eoi_toks()
        marker = model_base.tokenizer.decode(eoi_tokens)
        return marker
    except Exception as e:
        raise ValueError(f"Unable to obtain marker from model_base: {e}") from e


def normalize_token_index(idx: int, length: int) -> int:
    """Normalize a token index (supports negative values).

    Low-level logic: pure function, side-effect free.

    Args:
        idx: Token index (supports negative values; -1 means the last one)
        length: Sequence length

    Returns:
        The normalized index (0 to length-1)
    """
    if idx < 0:
        idx = length + idx
    if idx < 0 or idx >= length:
        raise ValueError(f"Token index out of bounds: {idx} (length {length})")
    return idx
