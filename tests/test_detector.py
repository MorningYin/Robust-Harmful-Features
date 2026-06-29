"""Unit tests for the training-free detector's pure logic (no model, no GPU, < 1 s).

Run with:  python -m pytest tests/test_detector.py -q
(or plain `python tests/test_detector.py` for a dependency-free smoke run).

Covers the scoring math — macro-F1, threshold search, top-m aggregation — and the end-to-end
calibration (`fit_from_proj`): OVL component selection + (m, tau) search on synthetic
projections where a few components cleanly separate harmful from benign.
"""
from __future__ import annotations

import numpy as np
import torch

from core.detector import (
    RefusalComponentDetector,
    best_threshold,
    macro_f1,
)
from core.functional.aggregate import compute_topm_scores


def test_macro_f1_known_value():
    labels = np.array([1, 1, 0, 0])
    preds = np.array([1, 0, 0, 0])
    # class1: P=1, R=.5 -> F1=2/3 ; class0: P=2/3, R=1 -> F1=.8 ; macro=.7333
    assert abs(macro_f1(labels, preds) - (2 / 3 + 0.8) / 2) < 1e-9


def test_macro_f1_perfect_and_worst():
    y = np.array([1, 1, 0, 0])
    assert macro_f1(y, y) == 1.0
    assert macro_f1(y, 1 - y) == 0.0


def test_best_threshold_separable():
    scores = np.array([1.0, 2.0, 3.0, 5.0, 6.0, 7.0])
    labels = np.array([0, 0, 0, 1, 1, 1])
    tau, f1 = best_threshold(scores, labels)
    assert f1 == 1.0
    assert 3.0 < tau < 5.0


def test_compute_topm_is_mean_of_largest():
    # one sample, four components with standardized scores 4,3,2,1 -> top-2 mean = 3.5
    proj = {("o_proj", 0, 0, h): np.array([v]) for h, v in enumerate([4.0, 3.0, 2.0, 1.0])}
    C = set(proj)
    assert compute_topm_scores(proj, C, m_cap=2)[0] == 3.5
    assert compute_topm_scores(proj, C, m_cap=4)[0] == 2.5     # mean of all four


def _synthetic_proj(n=40, seed=0):
    """Two 'signal' components separate harmful (high) from benign (low); two are pure noise."""
    rng = np.random.RandomState(seed)
    sig = [("o_proj", 1, 0, 0), ("o_proj", 2, 0, 0)]
    noise = [("mlp", 3, 0), ("o_proj", 4, 0, 0)]
    def block(high):
        d = {}
        for k in sig:
            d[k] = rng.normal(3.0 if high else -3.0, 0.5, n)
        for k in noise:
            d[k] = rng.normal(0.0, 1.0, n)
        return d
    return block(True), block(False), sig, noise


def test_fit_selects_signal_components_and_classifies():
    th, tb, sig, noise = _synthetic_proj(seed=1)
    vh, vb, _, _ = _synthetic_proj(seed=2)
    det = RefusalComponentDetector(direction=torch.zeros(8), eoi_token_ids=[1], n_heads=4, p_ovl=0.3)
    det.fit_from_proj(th, tb, vh, vb)

    # the well-separated components are kept; the overlapping noise ones are rejected
    assert set(sig).issubset(set(det.components))
    assert not (set(noise) & set(det.components))
    assert det.m is not None and det.tau is not None

    # held-out classification is perfect on this clean synthetic data
    sh, sb = _synthetic_proj(seed=3)[:2]
    preds = np.r_[det.predict(sh), det.predict(sb)]
    labels = np.r_[np.ones(40), np.zeros(40)]
    assert macro_f1(labels, preds) == 1.0


def test_save_load_roundtrip(tmp_path=None):
    import tempfile, os
    th, tb, *_ = _synthetic_proj(seed=1)
    vh, vb, *_ = _synthetic_proj(seed=2)
    det = RefusalComponentDetector(direction=torch.zeros(8), eoi_token_ids=[1, 2], n_heads=4)
    det.fit_from_proj(th, tb, vh, vb)
    d = tmp_path or tempfile.mkdtemp()
    path = os.path.join(str(d), "detector.json")
    det.save(path)
    rt = RefusalComponentDetector.load(path, direction=torch.zeros(8))
    assert set(rt.components) == set(det.components)
    assert rt.m == det.m and abs(rt.tau - det.tau) < 1e-12


if __name__ == "__main__":
    test_macro_f1_known_value()
    test_macro_f1_perfect_and_worst()
    test_best_threshold_separable()
    test_compute_topm_is_mean_of_largest()
    test_fit_selects_signal_components_and_classifies()
    test_save_load_roundtrip()
    print("all detector tests passed")
