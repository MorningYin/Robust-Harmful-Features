"""KDE-OVL overlap computation."""

from __future__ import annotations

import numpy as np
from scipy.stats import gaussian_kde

# Try to import KDEpy; fall back to scipy if it fails
try:
    from KDEpy import FFTKDE
    HAS_KDEpy = True
    # Suppress the Silverman-rule failure warning to avoid spamming the terminal
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="KDEpy.bw_selection")
except ImportError:
    HAS_KDEpy = False


def overlap_kde(a: np.ndarray, b: np.ndarray, x_points: int = 128, seed=42) -> float:
    """
    Use KDE to compute the overlap coefficient of two distributions, OVL = ∫ min(p, q) dx.

    Computes the overlap coefficient of two distributions, in the range [0, 1]:
    - 0 means no overlap at all
    - 1 means complete overlap

    Args:
        a, b: sample arrays
        x_points: number of evaluation points (default 128, balancing accuracy and speed)

    Returns:
        overlap coefficient, in the range [0, 1]
    """
    # Convert to arrays and filter out non-finite values
    np.random.seed(seed)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    if len(a) < 2 or len(b) < 2:
        return 1.0  # No data, so treat as complete overlap

    # 0. Common-scale normalization (for numerical stability): divide both a and b by the
    # combined standard deviation so the data is ~O(1).
    # OVL is invariant under the same affine transform applied to the variable, so the result
    # is identical to the original; this just avoids KDE bandwidth / jitter-threshold / floating-point
    # precision issues when r_v magnitudes are very small (early layers ~1e-8). Dividing both
    # distributions by the same constant leaves their relationship unchanged.
    _scale = float(np.std(np.concatenate([a, b])))
    if _scale > 0 and np.isfinite(_scale):
        a = a / _scale
        b = b / _scale

    # 1. Check variance and add a tiny jitter
    # If the data is all the same value, KDE will crash. Add tiny noise (relative to the normalized scale).
    std_a = np.std(a)
    std_b = np.std(b)
    if std_a < 1e-9:
        a = a + np.random.normal(0, 1e-8, size=a.shape)
    if std_b < 1e-9:
        b = b + np.random.normal(0, 1e-8, size=b.shape)

    try:
        # Use a more robust bandwidth selection
        kde1 = gaussian_kde(a, bw_method='scott')
        kde2 = gaussian_kde(b, bw_method='scott')

        # Compute the evaluation range
        data_min = min(a.min(), b.min())
        data_max = max(a.max(), b.max())
        if data_max - data_min < 1e-10:
            return 1.0

        # Add a margin to avoid boundary effects
        margin = (data_max - data_min) * 0.1
        x_eval = np.linspace(data_min - margin, data_max + margin, x_points)

        # Compute the PDFs of the two distributions
        pdf1 = kde1(x_eval)
        pdf2 = kde2(x_eval)

        # Compute the overlap coefficient: ∫ min(p, q) dx
        min_pdf = np.minimum(pdf1, pdf2)
        overlap = np.trapz(min_pdf, x_eval)

        # Ensure the result is within [0, 1]
        return float(max(0.0, min(1.0, overlap)))
    except Exception:
        # If the KDE computation fails, return 1.0 (complete overlap)
        return 1.0


def overlap_kde_fast(a: np.ndarray, b: np.ndarray, x_points: int = 128, use_fftkde: bool = True, seed=42) -> float:
    """
    Compute the overlap coefficient using FFT-based KDE.

    Falls back to scipy.stats.gaussian_kde if KDEpy is unavailable or use_fftkde=False.

    Args:
        a: samples of the first distribution
        b: samples of the second distribution
        x_points: number of evaluation points (default 128, balancing accuracy and speed)
        use_fftkde: whether to use FFT-KDE (requires KDEpy); otherwise use scipy

    Returns:
        overlap coefficient, in the range [0, 1]
    """
    np.random.seed(seed)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    
    if len(a) < 2 or len(b) < 2:
        return 1.0

    # 1. Add jitter to prevent zero variance from causing bandwidth failure
    std_a = np.std(a)
    std_b = np.std(b)
    if std_a < 1e-9:
        a = a + np.random.normal(0, 1e-7, size=a.shape)
    if std_b < 1e-9:
        b = b + np.random.normal(0, 1e-7, size=b.shape)

    try:
        data_min, data_max = min(a.min(), b.min()), max(a.max(), b.max())
        if data_max - data_min < 1e-10:
            return 1.0
        
        margin = (data_max - data_min) * 0.1
        x_eval = np.linspace(data_min - margin, data_max + margin, x_points)
        
        if use_fftkde and HAS_KDEpy:
            # Try the Silverman rule; fall back if it fails (raises a Warning)
            # Here we directly set a relatively robust bw
            try:
                # Explicitly use a smaller grid point count to speed up the computation
                kde1 = FFTKDE(kernel='gaussian', bw='silverman').fit(a)
                kde2 = FFTKDE(kernel='gaussian', bw='silverman').fit(b)
                pdf1 = kde1.evaluate(x_eval)
                pdf2 = kde2.evaluate(x_eval)
            except:
                # Fall back to the basic approach
                return overlap_kde(a, b, x_points=x_points)
        else:
            # Fall back to Scipy
            kde1 = gaussian_kde(a, bw_method='scott')
            kde2 = gaussian_kde(b, bw_method='scott')
            pdf1 = kde1(x_eval)
            pdf2 = kde2(x_eval)
        
        min_pdf = np.minimum(pdf1, pdf2)
        overlap = np.trapz(min_pdf, x_eval)
        return float(max(0.0, min(1.0, overlap)))
    except Exception:
        return 1.0


def overlap_kde_batch_vectorized(
    a_batch: np.ndarray,
    b_batch: np.ndarray,
    x_points: int = 128,
) -> np.ndarray:
    """
    Batch-compute KDE overlap coefficients for multiple components (vectorized version).

    By precomputing a shared evaluation grid and processing in batch, this significantly
    reduces function-call overhead.

    Args:
        a_batch: shape (n_components, n_samples_a) - first class of samples
        b_batch: shape (n_components, n_samples_b) - second class of samples
        x_points: number of evaluation points

    Returns:
        overlaps: shape (n_components,) - overlap coefficient per component
    """
    n_components = a_batch.shape[0]
    overlaps = np.ones(n_components, dtype=np.float32)

    # Compute the global evaluation range (shared by all components)
    global_min = min(np.nanmin(a_batch), np.nanmin(b_batch))
    global_max = max(np.nanmax(a_batch), np.nanmax(b_batch))
    
    if global_max - global_min < 1e-10:
        return overlaps
    
    margin = (global_max - global_min) * 0.1
    x_eval = np.linspace(global_min - margin, global_max + margin, x_points)
    dx = x_eval[1] - x_eval[0]

    # Compute per component (still a loop, but avoids function-call overhead)
    for i in range(n_components):
        a = a_batch[i]
        b = b_batch[i]

        # Filter out non-finite values
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]

        if len(a) < 2 or len(b) < 2:
            continue

        # Add jitter to prevent zero variance
        if np.std(a) < 1e-9:
            a = a + np.random.normal(0, 1e-7, size=a.shape)
        if np.std(b) < 1e-9:
            b = b + np.random.normal(0, 1e-7, size=b.shape)
        
        try:
            if HAS_KDEpy:
                kde1 = FFTKDE(kernel='gaussian', bw='silverman').fit(a)
                kde2 = FFTKDE(kernel='gaussian', bw='silverman').fit(b)
                pdf1 = kde1.evaluate(x_eval)
                pdf2 = kde2.evaluate(x_eval)
            else:
                kde1 = gaussian_kde(a, bw_method='scott')
                kde2 = gaussian_kde(b, bw_method='scott')
                pdf1 = kde1(x_eval)
                pdf2 = kde2(x_eval)
            
            min_pdf = np.minimum(pdf1, pdf2)
            overlap = np.trapz(min_pdf, x_eval)
            overlaps[i] = max(0.0, min(1.0, overlap))
        except Exception:
            pass  # Keep the default value of 1.0
    
    return overlaps
