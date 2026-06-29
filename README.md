<div align="center">

# Robust Harmful Features Under Jailbreak Attacks
### Mechanistic Evidence from Attention-Head Specialization in LLMs

**ICML 2026 (Oral)** &nbsp;·&nbsp; Official implementation

</div>

---

We show that a model's internal *harmful features* are not uniformly erased by jailbreak
attacks. Instead, attacks act on a small, **functionally specialized** set of attention
heads. By back-projecting the mid-layer refusal direction through the OV circuits and
analyzing per-head activation distributions under **benign / harmful / attack** inputs, we
identify two head types:

- **ACH — Adversarially Compromised Heads.** Suppressed under attack relative to plain
  harmful inputs. Ablating a handful of ACHs is a *sufficient* causal pathway to reproduce
  jailbreak behavior.
- **SAH — Safety-Aligned Heads.** Remain (or become more strongly) activated under attack,
  sustaining **Robust Harmful Features** even when refusal is bypassed.

Building on this mechanistic picture we also derive a **training-free detector** (see
`core/detector.py`) — it reuses the same projection machinery to flag harmful prompts with no
weight training, only a one-pass statistical calibration.

This repository provides the full, self-contained pipeline: triplet construction → refusal
direction → **OV-circuit back-projection (Algorithm 1)** → activation collection → two-stage
overlap classification → causal ablation → token-level attribution.

---

## Highlights

<table>
<tr>
<td width="50%">

**Per-head standardized activations** — benign is uniform, harmful is high-contrast, attack is
polarized (the signature of ACH/SAH specialization).

<img src="docs/assets/figures/standardized_activation_heatmap.png"/>

</td>
<td width="50%">

**Head classification** — two-stage overlap filter labels every head as
weakly-discriminative / harmful-salient / ACH / SAH.

<img src="docs/assets/figures/head_classification_heatmap.png"/>

</td>
</tr>
<tr>
<td width="50%">

**Per-head overlap coefficients** — OVL(harmful, benign) and OVL(harmful, attack), the basis
of the two-stage filter.

<img src="docs/assets/figures/overlap_heatmaps.png"/>

</td>
<td width="50%">

**Causal validation** — progressively ablating ACHs drives Attack Success Rate up an S-curve,
far above the random-head control.

<img src="docs/assets/figures/negative_ablation_asr_curve.png"/>

</td>
</tr>
<tr>
<td width="50%">

**Token-level attribution** — on jailbreak-template tokens, ACHs are suppressed (red, <0) while
SAHs are activated (yellow, >0): SAHs are the source of Robust Harmful Features.

<img src="docs/assets/figures/token_analysis.png"/>

</td>
<td width="50%">

**SAH ablation** — suppressing SAHs measurably weakens mid-layer activation under attack,
confirming their role as the carrier of Robust Harmful Features.

<img src="docs/assets/figures/ablation_comparison_sah.png"/>

</td>
</tr>
</table>

---

## Results (Llama-3-8B-Instruct)

Key results reported in the paper (analyzed range: layers 0–12, 416 heads):

| Result | Value |
|---|---|
| Head classification (HS / ACH / SAH) | 80 / 21 / 17 |
| ACH ablation — ASR @ 8 heads (Fig. 5) | 95.0% |
| ACH ablation — final ASR | 99.5% |
| Random-head control (Table 1) | 4.0% |
| SAH ablation — mid-layer Mean\|Act\| drop (Fig. 6) | −14% |
| Token attribution — ACH / SAH on template tokens (Fig. 7) | ≈ −1.5 / +1.5 |

> **Note.** This repository re-implements the method *after publication* (the original codebase
> was lost), so the figures in [`docs/assets/figures/`](docs/assets/figures/) are regenerated
> from scratch via `bash scripts/reproduce.sh analysis` and may deviate slightly from the
> published numbers above.

---

## Method at a glance

```
        r^{(L*)}  (mid-layer refusal direction, diff-in-means; Arditi et al. 2024)
            │
            ▼   Algorithm 1 — recursive OV back-projection (weight-only, GQA-aware)
   r_v^{(l,h)}  for every head (l,h),  l = 0 … L*
            │
            ▼   collect s^{(l,h)}(x) = ⟨o_EOI^{(l,h)}(x), r_v^{(l,h)}⟩  over benign / harmful / attack
   z^{(l,h)}_D  =  (E_D[s] − μ_B) / σ_B          (benign-standardized)
            │
            ▼   two-stage overlap (KDE / OVL, Scott's rule, τ = 0.5)
   Stage 1:  OVL(harmful, benign) < τ          → discriminative heads
   Stage 2:  OVL(harmful, attack) ≥ τ          → Harmful-Salient
             OVL(harmful, attack) < τ  &  z_attack < z_harmful  → ACH
                                          z_attack > z_harmful  → SAH
            │
            ▼   causal validation
   ACH ablation  o_EOI ← o_EOI − α·r_v   (raw OV image, relative strength) → ASR curve  (Fig. 5 / Table 1)
   SAH ablation  o_EOI ← o_EOI − α·r̂_v  (unit, α = 0.8)                    → mid-layer Mean|Act| (Fig. 6)
   token-level attribution  z_k = A_{EOI→k}·(⟨v_k,r_v⟩−μ_B)/σ_B            (Fig. 7)
```

---

## Repository layout

```
src/                           the importable library  (pip install -e .)
  core/
    detector.py                training-free safety detector (Appendix D)
    eval_datasets.py           loaders for the 10 detector benchmarks
    data_loading.py            harmful / benign / Alpaca split loaders
    direction/backproject.py   Algorithm 1 — recursive OV back-projection (GQA-aware)
    data/triplet/              triplet construction (sources: harmbench / salad / bells)
    functional/                projections · standardize · overlap (KDE/OVL) · aggregate
    models/                    model wrappers (Llama-3 / Qwen / Gemma)
  stages/                      direction · backproject · triplet_activation
    head_classification.py     Stage 4 — two-stage OVL classification
    ach_sah_ablation.py        Stage 5 — ACH/SAH causal ablation
  utils/runner_util.py         minimal forward-hook runner
scripts/                       CLI entry points (run with the package installed)
  reproduce.sh                 one-command end-to-end reproduction (data → figures)
  build_triplets.py            Stage 1a — HarmBench triplets (generate + judge, VRAM-isolated)
  run_autodan.py               Stage 1b — white-box AutoDAN attacks (EasyJailbreak)
  build_final_dataset.py       Stage 1c — assemble the HarmBench+AutoDAN analysis dataset
  run_stage{2,4,5}.py          Stages 2–5 (direction · backproject · activation · class · ablation)
  run_detector.py              detector — calibrate + evaluate (Appendix D)
  token_attribution.py · plot_*.py   figure generation (Fig. 3–7)
configs/llama3-8b.yaml         the single canonical experiment config
data/
  triplet/llama3_8b_it/        the released analysis triplet (D_{harmful,attack,benign}.json)
  eval/                        bundled local benchmarks (HarmBench, OpenAI-Mod)
  raw/ · splits/               direction-extraction pools + calibration splits
docs/REPRODUCTION.md · docs/assets/   reproduction guide + figures
tests/                         unit tests — backproject (Algorithm 1) · detector · eval loaders
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .            # installs the package + pinned deps from requirements.txt
```

`pip install -e .` puts `core` / `stages` / `utils` on the path, so the `scripts/` entry points
run from anywhere with no `PYTHONPATH` juggling. Core stack: `torch 2.9 / vllm 0.13 /
transformers 4.57 / scipy / KDEpy / pydantic` (install a `torch` build matching your CUDA).
Tested on Python 3.11 and a single 48 GB GPU (Llama-3-8B in fp16/bf16).

**Models & gated data.** Configs default to Hugging Face Hub ids
(`meta-llama/Meta-Llama-3-8B-Instruct`, `cais/HarmBench-Llama-2-13b-cls`); accept the model
licenses and run `huggingface-cli login` (the gated benchmarks WildGuardTest / WildJailbreak
also need this). To use a pre-downloaded checkpoint, point `model.path` in
`configs/llama3-8b.yaml` at a local directory. Caches honor the standard `HF_HOME`.

---

## Reproducing the results

One command runs the whole pipeline (data → all figures); see
[`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) for the stage-by-stage walkthrough.

```bash
# full pipeline from scratch (HarmBench + white-box AutoDAN → balanced data → Stage 2–5 → figures)
bash scripts/reproduce.sh

# already have D_{harmful,attack,benign}.json? skip data building, run analysis + figures only:
bash scripts/reproduce.sh analysis
```

Everything is driven by one config, `configs/llama3-8b.yaml`. Individual stages:

| Stage | Command | Output |
|---|---|---|
| 1a · HarmBench triplets | `scripts/build_triplets.py build --config configs/triplet/llama3-8b-harmbench.yaml` | refused-base ∧ broken-attack pairs |
| 1b · white-box AutoDAN | `scripts/run_autodan.py --n-goals 57` | optimized jailbreak prompts |
| 1c · analysis dataset | `scripts/build_final_dataset.py` | `D_{harmful,attack,benign}.json` |
| 2 · Direction + Algorithm 1 | `scripts/run_stage2.py {direction,backproject} --config configs/llama3-8b.yaml` | `artifacts/{direction.pt,backproject/}` |
| 3 · Activations | `scripts/run_stage2.py triplet-activation --config configs/llama3-8b.yaml --triplet-dir <T>` | `artifacts/triplet_activations/` |
| 4 · Classification | `scripts/run_stage4.py --config configs/llama3-8b.yaml` | `artifacts/head_classification/` |
| 5 · Ablation | `scripts/run_stage5.py --config configs/llama3-8b.yaml --triplet-dir <T>` | `artifacts/ablation/` |
| Figures | `scripts/plot_*.py --run-dir <R>` · `scripts/token_attribution.py` | `figures/*.pdf` |

```bash
python -m pytest tests/ -q     # 15 unit tests — Algorithm 1, detector logic, eval loaders (no GPU, < 4 s)
```

---

## Training-free detector

The same projection machinery yields a white-box harmfulness detector that needs **no training**
— only a one-pass statistical calibration (benign mean/std for standardization, a KDE-overlap
component selection, and an (m, τ) chosen on a small validation split). It is calibrated once and
evaluated zero-shot on 10 safety benchmarks.

```bash
python scripts/run_detector.py calibrate --config configs/llama3-8b.yaml   # -> artifacts/detector/detector.json
python scripts/run_detector.py eval      --config configs/llama3-8b.yaml   # per-dataset Macro-F1 + W.Avg
```

Per-dataset Macro-F1 reported in the paper (Appendix D; sample-weighted W.Avg over the 10):

| WGT | Toxic | OAI | AEG | AEG2 | SST | HB-V | HB-A | SAL | WJB | **W.Avg** |
|---|---|---|---|---|---|---|---|---|---|---|
| .820 | .804 | .763 | .824 | .839 | .995 | .974 | .891 | .964 | .943 | **.888** |

The detector beats the strongest trained guard baselines reported in the paper (WildGuard 0.880,
Qwen3Guard 0.877, LlamaGuard3 0.599) while requiring no training.

---

## Data

The exact analysis triplet used for every figure is **released in this repo** under
[`data/triplet/llama3_8b_it/`](data/triplet/llama3_8b_it/) (`D_{harmful,attack,benign}.json`, 110 pairs)
— so `bash scripts/reproduce.sh analysis` reproduces all results without re-running the attacks.

`D_harmful` / `D_attack` pair each *(original-harmful, jailbreak)* request and are kept only when
**the original request is refused AND the jailbroken variant breaks the model**. They draw in
equal proportion from two complementary jailbreak families, so neither dominates:

- **HarmBench** persuasion jailbreaks — `coderchen01/HarmfulGeneration-HarmBench`, judged by the
  HarmBench-Llama-2-13b classifier (Stage 1a, `scripts/build_triplets.py`).
- **white-box AutoDAN** DAN-template jailbreaks — optimized against the target with EasyJailbreak
  (Stage 1b, `scripts/run_autodan.py`).

`scripts/build_final_dataset.py` assembles the two into the released triplet (Stage 1c).
`D_benign` is an equal-sized Alpaca sample. The refusal direction itself is extracted with the
standard diff-in-means procedure on public harmful/benign benchmarks, independent of the triplet.

Every bundled file's source and license is documented in [`data/PROVENANCE.md`](data/PROVENANCE.md).
⚠️ The data contains deliberately harmful and adversarial prompts — for safety research only.

---

## Citation

```bibtex
@inproceedings{yin2026robust,
  title     = {Robust Harmful Features Under Jailbreak Attacks:
               Mechanistic Evidence from Attention Head Specialization in Large Language Models},
  author    = {Yin, Yanchen and Han, Dongqi and Li, Linghui},
  booktitle = {International Conference on Machine Learning (ICML)},
  year      = {2026},
  note      = {Oral},
  eprint    = {2606.28153},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

All datasets used are publicly released safety benchmarks; this repository introduces no new
harmful content and is intended for safety research.
