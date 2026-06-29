"""top-m aggregate scoring."""

from __future__ import annotations

from typing import Dict, Set, Union, Tuple
import numpy as np

# ComponentKey is defined as Union[Tuple[str, int, int], Tuple[str, int, int, int]]
ComponentKey = Union[Tuple[str, int, int], Tuple[str, int, int, int]]


def compute_topm_scores(
    standardized_proj: Dict[ComponentKey, np.ndarray],
    component_subset: Set[ComponentKey],
    m_cap: int = 20,
) -> np.ndarray:
    """
    Compute the top-m aggregate score z(x) for each sample.

    For each sample x, select the m components with the highest standardized
    scores from component_subset and take their mean as z(x).

    Args:
        standardized_proj: standardized projection data {component_key: np.ndarray}
        component_subset: set of components to use, S_p
        m_cap: the m in top-m (default 20)

    Returns:
        z_scores: aggregate score per sample [n_samples]
    """
    # Keep only the components that are in the subset
    available_keys = [k for k in component_subset if k in standardized_proj]
    
    if len(available_keys) == 0:
        return np.array([])
    
    # Determine the number of samples (inferred from the first component)
    first_key = available_keys[0]
    first_scores = standardized_proj[first_key].flatten()
    n_samples = len(first_scores)
    
    if n_samples == 0:
        return np.array([])
    
    # Collect every component's scores. All components must cover the same samples — a
    # ragged length means the projections are malformed, so fail loudly rather than silently
    # dropping or truncating components (which would corrupt the aggregate).
    component_scores = []
    for key in available_keys:
        scores = standardized_proj[key].flatten()
        if len(scores) != n_samples:
            raise ValueError(
                f"Component {key} has {len(scores)} samples, expected {n_samples}; "
                f"projections must be complete and aligned."
            )
        component_scores.append(scores)

    if len(component_scores) == 0:
        return np.zeros(n_samples)
    
    # Stack into a matrix [n_components, n_samples]
    score_matrix = np.stack(component_scores, axis=0)

    # For each sample, take the mean of the top-m components
    m_actual = max(1, min(int(m_cap), score_matrix.shape[0]))

    # Sort each column (sample) and take the largest m_actual values
    topm_scores = np.partition(score_matrix, -m_actual, axis=0)[-m_actual:]
    z_scores = np.mean(topm_scores, axis=0)
    
    return z_scores







