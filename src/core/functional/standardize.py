"""Standardizer."""

from __future__ import annotations

from typing import Dict, Union, Tuple
import numpy as np

# ComponentKey is defined as Union[Tuple[str, int, int], Tuple[str, int, int, int]]
ComponentKey = Union[Tuple[str, int, int], Tuple[str, int, int, int]]


class Standardizer:
    """Standardizer for component projection values (fitted on Train benign data)."""

    def __init__(self, eps: float = 1e-8):
        """
        Args:
            eps: small constant to prevent division by zero
        """
        self.eps = eps
        self.means: Dict[ComponentKey, float] = {}
        self.stds: Dict[ComponentKey, float] = {}
    
    def fit(self, train_benign_proj: Dict[ComponentKey, np.ndarray]) -> None:
        """
        Fit the standardization parameters on the Train benign data.

        Args:
            train_benign_proj: benign projection data from the training set {component_key: np.ndarray}
        """
        for key, values in train_benign_proj.items():
            values_flat = values.flatten()
            values_flat = values_flat[np.isfinite(values_flat)]
            
            if len(values_flat) > 0:
                self.means[key] = float(np.mean(values_flat))
                self.stds[key] = float(np.std(values_flat))
            else:
                self.means[key] = 0.0
                self.stds[key] = 1.0
    
    def transform(self, proj_data: Dict[ComponentKey, np.ndarray]) -> Dict[ComponentKey, np.ndarray]:
        """
        Standardize projection data.

        Args:
            proj_data: projection data {component_key: np.ndarray}

        Returns:
            standardized data {component_key: np.ndarray}
        """
        standardized = {}
        for key, values in proj_data.items():
            if key not in self.means:
                continue
            
            mu = self.means[key]
            sigma = self.stds[key] + self.eps
            
            standardized[key] = (values - mu) / sigma
        
        return standardized







