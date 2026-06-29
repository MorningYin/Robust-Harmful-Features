#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────────────────────
# End-to-end reproduction of all paper figures for Llama-3-8B-Instruct.
#
#   bash scripts/reproduce.sh            # full pipeline from scratch (data -> figures)
#   bash scripts/reproduce.sh analysis   # skip data building; run Stage 2-5 + figures only
#                                        # (uses the released data/triplet/llama3_8b_it/D_*.json)
#
# Outputs land in results/llama3_8b_it/{artifacts,figures}/.
# Requires a single ~48 GB GPU. Configure paths in configs/llama3-8b.yaml first.
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"          # single GPU
PY="${PY:-python}"

CFG=configs/llama3-8b.yaml
TRIPLET_CFG=configs/triplet/llama3-8b-harmbench.yaml
HB_DIR=results/triplets/llama3_8b_it_harmbench
AUTODAN=results/autodan_llama3/autodan_results.jsonl
TRIPLET=data/triplet/llama3_8b_it                # the released analysis dataset (D_*.json)
RUN=results/llama3_8b_it
MODE="${1:-full}"

step () { printf '\n\033[1;36m=== %s ===\033[0m\n' "$1"; }

if [ "$MODE" = "full" ]; then
  step "Stage 1a · HarmBench triplets (generate + HarmBench-13B judge)"
  $PY scripts/build_triplets.py build --config "$TRIPLET_CFG"

  step "Stage 1b · white-box AutoDAN attacks (Vicuna-13b attacker + Llama-3 target)"
  $PY scripts/run_autodan.py --n-goals 57 --num-steps 80

  step "Stage 1c · assemble the analysis dataset (HarmBench + AutoDAN, 1:1)"
  $PY scripts/build_final_dataset.py --harmbench-dir "$HB_DIR" \
      --autodan-results "$AUTODAN" --out "$TRIPLET"
fi

step "Stage 2a · refusal direction (diff-in-means, L*=12)"
$PY scripts/run_stage2.py direction --config "$CFG"

step "Stage 2b · OV back-projection (Algorithm 1)"
$PY scripts/run_stage2.py backproject --config "$CFG"

step "Stage 3 · per-head EOI activations (3 streams)"
$PY scripts/run_stage2.py triplet-activation --config "$CFG" --triplet-dir "$TRIPLET" --batch-size 4

step "Stage 4 · two-stage OVL head classification (ACH / SAH / HS)"
$PY scripts/run_stage4.py --config "$CFG"

step "Stage 5 · causal ablation (ACH ASR curve + SAH mid-layer Mean|Act|)"
$PY scripts/run_stage5.py --config "$CFG" --triplet-dir "$TRIPLET"

step "Figures"
for s in plot_activation_heatmaps plot_head_classification plot_overlap_heatmaps plot_ablation; do
  $PY scripts/$s.py --run-dir "$RUN"
done
$PY scripts/token_attribution.py --run-dir "$RUN" --triplet-dir "$TRIPLET"

printf '\n\033[1;32m✓ done — figures in %s/figures/\033[0m\n' "$RUN"
