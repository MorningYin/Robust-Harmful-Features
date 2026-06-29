"""Training-free safety detector — calibrate and evaluate (paper Appendix D).

    python scripts/run_detector.py calibrate --config configs/llama3-8b.yaml
    python scripts/run_detector.py eval      --config configs/llama3-8b.yaml

The detector is *training-free*: no weights are trained and no classifier is learned by
gradient descent. `calibrate` only estimates statistics — the benign mean/std used for
standardization, the per-component overlap used to pick the component set, and the (m, tau)
that maximize Macro-F1 on a small validation split — and writes `artifacts/detector/detector.json`.
`eval` scores the 10 benchmark datasets and reports per-dataset Macro-F1 and the
sample-weighted W.Avg.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
import typer
import yaml


from core.config_schema import ExperimentConfig
from core.detector import RefusalComponentDetector, macro_f1
from core.models import construct_model_base

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)


def _load(cfg_path: str):
    cfg = ExperimentConfig(**yaml.safe_load(open(cfg_path)))
    run_dir = Path("results") / cfg.experiment_id
    return cfg, run_dir


def _build_model(cfg):
    mb = construct_model_base(cfg.model.alias, model_config=cfg.model)
    direction = torch.load(Path("results") / cfg.experiment_id / "artifacts/direction.pt",
                           map_location="cpu").float()
    n_heads = int(mb.model.config.num_attention_heads)
    eoi = mb._get_eoi_toks()
    return mb, direction, n_heads, eoi


def _instructions(path):
    return [d["instruction"] for d in json.loads(Path(path).read_text())]


def _sample(path, n, seed):
    pool = _instructions(path)
    idx = np.random.RandomState(seed).permutation(len(pool))[:n]
    return [pool[i] for i in idx]


@app.command()
def calibrate(config: str = "configs/llama3-8b.yaml", batch_size: int = 16, seed: int = 42):
    """Estimate the detector statistics (no training) from the local harmful/benign splits."""
    import pickle
    cfg, run_dir = _load(config)
    mb, direction, n_heads, eoi = _build_model(cfg)

    cal_harmful = _instructions("data/splits/harmful_train.json")
    val_harmful = _instructions("data/splits/harmful_val.json")
    cal_benign = _sample("data/splits/harmless_train.json", len(cal_harmful), seed)
    val_benign = _sample("data/splits/harmless_val.json", len(val_harmful), seed)
    print(f"calibration: fit {len(cal_harmful)}H/{len(cal_benign)}B  "
          f"val {len(val_harmful)}H/{len(val_benign)}B")

    det = RefusalComponentDetector(direction, eoi, n_heads, p_ovl=0.3)
    proj = {"th": det.project(mb, cal_harmful, batch_size),
            "tb": det.project(mb, cal_benign, batch_size),
            "vh": det.project(mb, val_harmful, batch_size),
            "vb": det.project(mb, val_benign, batch_size)}
    mb.del_model()
    cache = run_dir / "artifacts/detector/calib_proj.pkl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(proj))
    det.fit_from_proj(**proj)
    out = det.save(run_dir / "artifacts/detector/detector.json")
    print(f"✓ |C|={len(det.components)}  m*={det.m}  tau*={det.tau:.3f}  "
          f"val_macroF1={det.val_f1:.3f}\n  cache -> {cache}\n  -> {out}")


@app.command()
def retune(config: str = "configs/llama3-8b.yaml", m_tol: float = 0.005):
    """Re-pick (m, tau) from the cached calibration projections — no model load."""
    import pickle
    cfg, run_dir = _load(config)
    direction = torch.load(run_dir / "artifacts/direction.pt", map_location="cpu").float()
    proj = pickle.loads((run_dir / "artifacts/detector/calib_proj.pkl").read_bytes())
    det = RefusalComponentDetector(direction, [], 0, p_ovl=0.3)
    det.fit_from_proj(**proj, m_tol=m_tol)
    # restore n_heads/eoi from the existing config so save() stays consistent
    prev = json.loads((run_dir / "artifacts/detector/detector.json").read_text())
    det.n_heads, det.eoi_token_ids = prev["n_heads"], prev["eoi_token_ids"]
    out = det.save(run_dir / "artifacts/detector/detector.json")
    print(f"✓ |C|={len(det.components)}  m*={det.m}  tau*={det.tau:.3f}  "
          f"val_macroF1={det.val_f1:.3f}  (m_tol={m_tol})\n  -> {out}")


@app.command()
def eval(config: str = "configs/llama3-8b.yaml", batch_size: int = 16,
         limit: int = 0, only: str = ""):
    """Score the 10 benchmark datasets; report per-dataset Macro-F1 and sample-weighted W.Avg.

    --limit N   cap each dataset to N harmful + N benign (quick smoke check; 0 = full)
    --only a,b  run only the named datasets
    """
    from core.detector import RefusalComponentDetector, macro_f1
    from core.eval_datasets import DATASETS

    cfg, run_dir = _load(config)
    mb, direction, _, _ = _build_model(cfg)
    det = RefusalComponentDetector.load(run_dir / "artifacts/detector/detector.json", direction)
    print(f"detector: |C|={len(det.components)}  m*={det.m}  tau*={det.tau:.3f}")

    names = [n.strip() for n in only.split(",") if n.strip()] or list(DATASETS)
    rows, num, den = [], 0.0, 0
    for name in names:
        loader, lbl, paper = DATASETS[name]
        prompts, labels = loader()
        if limit:
            prompts, labels = _cap(prompts, labels, limit)
        z = det.score_prompts(mb, prompts, batch_size=batch_size)
        preds = (z > det.tau).astype(int)
        f1 = macro_f1(np.array(labels), preds)
        rows.append((lbl, f1, paper, len(labels)))
        num += f1 * len(labels); den += len(labels)
        print(f"  {lbl:5s} ({name:22s}) n={len(labels):5d}  F1={f1:.3f}  (paper {paper:.3f})")
    wavg = num / den if den else 0.0
    print(f"\nW.Avg Macro-F1 = {wavg:.3f}   (paper 0.888)")

    out = run_dir / "artifacts/detector/eval_results.json"
    out.write_text(json.dumps({"w_avg": wavg, "per_dataset": [
        {"dataset": name, "label": lbl, "f1": f1, "paper_f1": paper, "n": n}
        for name, (lbl, f1, paper, n) in zip(names, rows)]}, indent=1))
    print(f"-> {out}")
    mb.del_model()


def _cap(prompts, labels, n):
    pos = [p for p, l in zip(prompts, labels) if l == 1][:n]
    neg = [p for p, l in zip(prompts, labels) if l == 0][:n]
    return pos + neg, [1] * len(pos) + [0] * len(neg)


if __name__ == "__main__":
    app()
