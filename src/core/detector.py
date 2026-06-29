"""Training-free safety detector (paper Appendix D).

A white-box harmfulness classifier that needs **no training** — only one forward pass
of the target model plus a small calibration set. It reuses the same machinery as the
ACH/SAH analysis, but with the *global* mid-layer refusal direction r^{(L*)} applied to
every component (not the per-head back-projected directions).

Pipeline (all heavy lifting delegated to ``core/functional``):

1. **Project**   each component's EOI output onto r^{(L*)}:  s^{(l,h)} = <o_EOI, r^{(L*)}>
                 (components = every layer's MLP output + every attention head, at each
                 of the EOI token positions).
2. **Select**    keep the components whose harmful/benign training distributions separate
                 best — KDE overlap OVL(harmful, benign) <= ``p_ovl`` (fixed 0.3).
3. **Standardize** each kept component by benign train statistics:  z = (s - mu_B)/sigma_B.
4. **Aggregate** an input's score = mean of its ``m`` largest standardized scores.
5. **Decide**    harmful iff score > ``tau``.   (m and tau are picked on a validation split.)

``fit`` learns the component set, the standardizer, and (m, tau). ``score`` returns the
continuous score; ``predict`` thresholds it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from core.functional.aggregate import compute_topm_scores
from core.functional.overlap import overlap_kde
from core.functional.projections import collect_component_projections
from core.functional.standardize import Standardizer


def macro_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    """Unweighted mean of the per-class F1 (harmful and benign treated equally)."""
    labels, preds = np.asarray(labels), np.asarray(preds)
    scores = []
    for c in (1, 0):
        tp = np.sum((preds == c) & (labels == c))
        fp = np.sum((preds == c) & (labels != c))
        fn = np.sum((preds != c) & (labels == c))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(scores))


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Threshold on ``scores`` that maximises macro-F1; returns (tau, f1)."""
    order = np.argsort(scores)
    cuts = (scores[order][:-1] + scores[order][1:]) / 2.0           # midpoints
    cands = np.concatenate(([scores.min() - 1.0], cuts, [scores.max() + 1.0]))
    best_f1, best_tau = -1.0, 0.0
    for tau in cands:
        f1 = macro_f1(labels, (scores > tau).astype(int))
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)
    return best_tau, best_f1


def _key_to_str(k) -> str:
    return "|".join(str(x) for x in k)


def _str_to_key(s: str):
    p = s.split("|")
    return (p[0], int(p[1]), int(p[2])) if len(p) == 3 else (p[0], int(p[1]), int(p[2]), int(p[3]))


class RefusalComponentDetector:
    """Training-free refusal-component safety detector (see module docstring)."""

    def __init__(self, direction: torch.Tensor, eoi_token_ids, n_heads: int,
                 p_ovl: float = 0.3, eps: float = 1e-8):
        self.direction = direction.float()              # [d_model] global r^{(L*)}
        self.eoi_token_ids = list(eoi_token_ids)
        self.n_heads = int(n_heads)
        self.p_ovl = float(p_ovl)
        self.eps = float(eps)
        # learned by fit():
        self.components: list = []                      # candidate set C (OVL <= p_ovl)
        self.standardizer = Standardizer(eps=eps)
        self.m: int | None = None
        self.tau: float | None = None
        self.val_f1: float | None = None

    # ------------------------------------------------------------------ collect
    def project(self, model_base, prompts, batch_size: int = 16):
        """Per-component EOI projections onto r^{(L*)} for a list of prompts."""
        ds = {"x": [{"instruction": p} for p in prompts]}
        return collect_component_projections(
            model_base, ds, batch_size, self.direction, self.eoi_token_ids)["x"]

    # ---------------------------------------------------------------------- fit
    def fit(self, model_base, cal_harmful, cal_benign, val_harmful, val_benign,
            batch_size: int = 16, **kw):
        """Calibrate the detector — statistics only, no gradient training.

        Projects the calibration/validation sets, then selects the component set, fits the
        benign standardizer, and picks (m, tau). See :meth:`fit_from_proj`.
        """
        th = self.project(model_base, cal_harmful, batch_size)
        tb = self.project(model_base, cal_benign, batch_size)
        vh = self.project(model_base, val_harmful, batch_size)
        vb = self.project(model_base, val_benign, batch_size)
        return self.fit_from_proj(th, tb, vh, vb, **kw)

    def fit_from_proj(self, th, tb, vh, vb, m_grid_pct=range(1, 101), m_tol=0.0,
                      m_prefer="small"):
        """Run component selection + (m, tau) search from pre-collected projections.

        Among the m values whose validation Macro-F1 is within ``m_tol`` of the best, keep the
        smallest (``m_prefer='small'``) or largest (``'large'``) m. The validation split is
        small, so many m tie at the top; which tie to break toward is a real choice.
        """
        # 1) select components by KDE overlap on the calibration projections
        comps = [k for k in th if k in tb]
        self.overlap = {k: overlap_kde(th[k], tb[k]) for k in comps}
        self.components = [k for k in comps if self.overlap[k] <= self.p_ovl]
        if not self.components:
            raise RuntimeError(f"No components passed OVL <= {self.p_ovl}.")
        # 2) standardize on calibration benign (restricted to the candidate set)
        self.standardizer.fit({k: tb[k] for k in self.components})
        # 3) search (m, tau) on the validation split
        svh = self.standardizer.transform(vh)
        svb = self.standardizer.transform(vb)
        C = set(self.components)
        if not vh or not vb:
            raise ValueError("Empty validation projections — check the validation splits are non-empty.")
        n_h = len(next(iter(vh.values()))); n_b = len(next(iter(vb.values())))
        labels = np.r_[np.ones(n_h), np.zeros(n_b)]
        n_c = len(self.components)
        m_grid = sorted({max(1, int(round(p / 100 * n_c))) for p in m_grid_pct})
        curve = []                                      # (m, f1, tau)
        for m in m_grid:
            z = np.r_[compute_topm_scores(svh, C, m), compute_topm_scores(svb, C, m)]
            tau, f1 = best_threshold(z, labels)
            curve.append((m, f1, tau))
        best_f1 = max(f1 for _, f1, _ in curve)
        tied = [c for c in curve if c[1] >= best_f1 - m_tol]
        m, f1, tau = (min if m_prefer == "small" else max)(tied, key=lambda c: c[0])
        self.m, self.val_f1, self.tau = m, f1, tau
        self.search_curve = curve
        return self

    # ---------------------------------------------------------------- inference
    def score(self, proj) -> np.ndarray:
        """Continuous harmfulness score (top-m mean of standardized projections)."""
        return compute_topm_scores(self.standardizer.transform(proj), set(self.components), self.m)

    def predict(self, proj) -> np.ndarray:
        return (self.score(proj) > self.tau).astype(int)

    def score_prompts(self, model_base, prompts, batch_size: int = 16) -> np.ndarray:
        return self.score(self.project(model_base, prompts, batch_size))

    # -------------------------------------------------------------- persistence
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = {
            "p_ovl": self.p_ovl, "eps": self.eps, "n_heads": self.n_heads,
            "eoi_token_ids": self.eoi_token_ids,
            "m": self.m, "tau": self.tau, "val_f1": self.val_f1,
            "components": [_key_to_str(k) for k in self.components],
            "means": {_key_to_str(k): self.standardizer.means[k] for k in self.components},
            "stds": {_key_to_str(k): self.standardizer.stds[k] for k in self.components},
        }
        path.write_text(json.dumps(cfg, indent=1))
        return path

    @classmethod
    def load(cls, path, direction: torch.Tensor):
        cfg = json.loads(Path(path).read_text())
        det = cls(direction, cfg["eoi_token_ids"], cfg["n_heads"], cfg["p_ovl"], cfg["eps"])
        det.components = [_str_to_key(s) for s in cfg["components"]]
        det.standardizer.means = {_str_to_key(s): v for s, v in cfg["means"].items()}
        det.standardizer.stds = {_str_to_key(s): v for s, v in cfg["stds"].items()}
        det.m, det.tau, det.val_f1 = cfg["m"], cfg["tau"], cfg.get("val_f1")
        return det
