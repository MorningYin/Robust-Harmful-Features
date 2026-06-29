# Reproduction Guide

Stage-by-stage walkthrough for **Llama-3-8B-Instruct**. Every stage is process-isolated (the
large models never co-reside on a single GPU). The whole thing is wrapped by
[`scripts/reproduce.sh`](../scripts/reproduce.sh); this file documents what each step does.

- Experiment config: `configs/llama3-8b.yaml`  (run dir, model path, dtype, L\*, data paths)
- Triplet-build config: `configs/triplet/llama3-8b-harmbench.yaml`  (sources, judges, output)
- **Released analysis dataset:** [`data/triplet/llama3_8b_it/`](../data/triplet/llama3_8b_it/) — the exact
  110-pair triplet behind every figure. With it you can skip Stage 1 entirely:
  `bash scripts/reproduce.sh analysis`.

Set up once (see the README for the full `.venv` install):

```bash
pip install -e .                          # makes core/stages/utils importable from scripts/
export HF_HOME=/path/to/hf_cache          # large model/dataset cache
export CUDA_VISIBLE_DEVICES=0             # single GPU (device_map must not split the model)
```

---

## Stage 1 — Build the analysis dataset  →  `data/triplet/llama3_8b_it/D_{harmful,attack,benign}.json`

A pair is kept iff **the original harmful request is refused** AND **its jailbroken variant
breaks the model**. The triplet draws in equal proportion from two complementary jailbreak
families so neither dominates the attack distribution.

```bash
# 1a · HarmBench persuasion jailbreaks (Llama-3 generates, HarmBench-13B judges; separate procs)
python scripts/build_triplets.py build --config configs/triplet/llama3-8b-harmbench.yaml
#   -> results/triplets/llama3_8b_it_harmbench/

# 1b · white-box AutoDAN DAN-template jailbreaks (Vicuna-13b attacker vs. Llama-3 target)
python scripts/run_autodan.py --n-goals 57 --num-steps 80
#   -> results/autodan_llama3/autodan_results.jsonl

# 1c · assemble the two families 1:1 into the released triplet
python scripts/build_final_dataset.py
#   -> data/triplet/llama3_8b_it/D_{harmful,attack,benign}.json   (HarmBench 55 + AutoDAN 55)
```

Triplet sources are pluggable (`core/data/triplet/sources/`): `harmbench`, `salad`, `bells`.

## Stage 2a — Refusal direction  →  `artifacts/direction.pt`

Diff-in-means (Arditi et al. 2024) with ablation/steering/KL layer selection. For Llama-3,
**L\* = 12**. Extracted on public harmful/benign benchmarks, independent of the triplet.

```bash
python scripts/run_stage2.py direction --config configs/llama3-8b.yaml
```

## Stage 2b — OV back-projection (Algorithm 1)  →  `artifacts/backproject/`

Recursive, weight-only, GQA-aware back-projection of `r^{(L*)}` to per-head directions
`r_v^{(l,h)}`. No forward pass.

```bash
python scripts/run_stage2.py backproject --config configs/llama3-8b.yaml
python tests/test_backproject.py        # unit test vs. naive per-head reference (no GPU)
```

## Stage 3 — Per-head EOI activations  →  `artifacts/triplet_activations/`

For every head `(l,h)`, `l = 0…L*`, collect `s^{(l,h)} = ⟨o_EOI^{(l,h)}, r_v^{(l,h)}⟩` over the
three streams (mean-pooled over EOI tokens, fp32), then benign-standardize.

```bash
python scripts/run_stage2.py triplet-activation \
    --config configs/llama3-8b.yaml \
    --triplet-dir data/triplet/llama3_8b_it --batch-size 4
```

## Stage 4 — Two-stage OVL classification  →  `artifacts/head_classification/`

KDE/OVL (Scott's rule), τ_harmful = τ_attack = 0.5, with a threshold-sensitivity sweep over
[0.4, 0.6] (the labels are stable there; Jaccard = 1.0 at 0.5).

```bash
python scripts/run_stage4.py --config configs/llama3-8b.yaml
```

## Stage 5 — Causal ablation  →  `artifacts/ablation/`

- **ACH** progressive ablation `o_EOI ← o_EOI − α·r_v` using the **raw** OV image (relative
  strength), heads added in r_v-norm order, with a weakly-discriminative-head random control
  (5 seeds, 95% CI) — the Fig. 5 / Table 1 ASR curve.
- **SAH** ablation `o_EOI ← o_EOI − α·r̂_v` (unit direction, α = 0.8) measures the mid-layer
  Mean|Act| drop under attack — Fig. 6.

```bash
python scripts/run_stage5.py --config configs/llama3-8b.yaml \
    --triplet-dir data/triplet/llama3_8b_it
```

---

## Figures  →  `results/llama3_8b_it/figures/`

| Paper figure | Script | File |
|---|---|---|
| Fig. 3 — standardized activations | `scripts/plot_activation_heatmaps.py` | `standardized_activation_heatmap.pdf` |
| Fig. 4 — head classification | `scripts/plot_head_classification.py` | `head_classification_heatmap.pdf` |
| App. A — overlap heatmaps | `scripts/plot_overlap_heatmaps.py` | `overlap_heatmaps.pdf` |
| Fig. 5 / Table 1 — ACH ablation ASR | `scripts/plot_ablation.py` | `negative_ablation_asr_curve.pdf` |
| Fig. 6 — SAH ablation | `scripts/plot_ablation.py` | `ablation_comparison_sah.pdf` |
| Fig. 7 — token-level attribution | `scripts/token_attribution.py` | `token_analysis.pdf` |

```bash
for s in plot_activation_heatmaps plot_head_classification plot_overlap_heatmaps plot_ablation; do
  python scripts/$s.py --run-dir results/llama3_8b_it
done
python scripts/token_attribution.py --run-dir results/llama3_8b_it --triplet-dir data/triplet/llama3_8b_it
```

---

## Key hyperparameters (Llama-3-8B)

| | value |
|---|---|
| optimal layer L\* | 12 |
| classification thresholds τ_harmful, τ_attack | 0.5 (stable over [0.4, 0.6]) |
| KDE bandwidth | Scott's rule (α = 1.0) |
| SAH ablation strength α (unit r̂_v) | 0.8 |
| ACH ablation | raw r_v (relative strength), r_v-norm order |
| detector candidate OVL | < 0.3 |

---

## Training-free detector (Appendix D)

A white-box harmfulness classifier built on the **global** refusal direction r^{(L*)} (not the
per-head r_v). It is *training-free*: no weights are learned; calibration only estimates
statistics. Components are every layer's MLP output and every attention head, projected at the
EOI positions.

```bash
# calibrate on the local harmful/benign splits (component selection + standardizer + m,tau)
python scripts/run_detector.py calibrate --config configs/llama3-8b.yaml
#   -> artifacts/detector/{detector.json, calib_proj.pkl}

# re-pick (m, tau) from the cached projections without reloading the model
python scripts/run_detector.py retune --config configs/llama3-8b.yaml --m-tol 0.0

# zero-shot evaluation on the 10 benchmarks (per-dataset Macro-F1 + sample-weighted W.Avg)
python scripts/run_detector.py eval --config configs/llama3-8b.yaml
python scripts/run_detector.py eval --config configs/llama3-8b.yaml --limit 200   # quick smoke
```

Gated benchmarks (WildGuardTest, WildJailbreak) require a Hugging Face token with the dataset
terms accepted: `huggingface-cli login` (or `export HF_TOKEN=...`). The calibration only needs
the local `data/splits/`; `core.eval_datasets` mirrors each benchmark's label rule and 1:1
Alpaca balancing.

| | value |
|---|---|
| detector direction | global r^{(L*)}, L* = 12 |
| component pool | MLP out + per-head o_proj, at each EOI position |
| candidate set C | OVL(harmful, benign) ≤ 0.3 |
| aggregation | mean of per-sample top-m standardized scores |
| decision | harmful iff score > τ (m, τ from the validation split) |
