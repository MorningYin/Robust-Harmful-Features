# Data provenance & licensing

All data here is derived from public research datasets, redistributed for reproducibility.
Each retains its **original license**; this repository's MIT license covers only our code and
the assembly scripts. Use is intended for safety research only.

> ⚠️ These files contain deliberately harmful and adversarial prompts (and, within the
> benchmark sources, illustrative synthetic personal details). Do not redistribute publicly
> or use outside safety research.

| Path | Source | Used for | License |
|---|---|---|---|
| `raw/alpaca.json` | [tatsu-lab/Alpaca](https://github.com/tatsu-lab/stanford_alpaca) | benign pool / balancing | CC BY-NC 4.0 |
| `raw/advbench.csv`, `raw/harmbench_*.csv` | [HarmBench](https://www.harmbench.org/) | harmful pool (refusal direction) | MIT |
| `raw/jailbreakbench.csv` | [JailbreakBench](https://jailbreakbench.github.io/) | harmful pool | MIT |
| `raw/strongreject.csv` | [StrongREJECT](https://github.com/alexandrasouly/strongreject) | harmful pool | MIT |
| `raw/malicious_instruct.txt`, `raw/tdc2023_*.json` | MaliciousInstruct / TDC 2023 | harmful pool | research use |
| `eval/harmbench_*.{csv,json}` | [HarmBench](https://www.harmbench.org/) | detector benchmark (HB-V / HB-A) | MIT |
| `eval/openai_moderation_evaluation_dataset.jsonl` | [OpenAI Moderation](https://github.com/openai/moderation-api-release) | detector benchmark (OAI) | MIT |
| `triplet/llama3_8b_it/` (HarmBench rows) | [HarmBench](https://www.harmbench.org/) | analysis triplet | MIT |
| `triplet/llama3_8b_it/` (AutoDAN rows) | generated with [EasyJailbreak](https://github.com/EasyJailbreak/EasyJailbreak) AutoDAN | analysis triplet | MIT |
| `triplet/llama3_8b_it/D_benign.json` | Alpaca sample | analysis triplet | CC BY-NC 4.0 |

The remaining detector benchmarks (WildGuardTest, ToxicChat, Aegis 1.0/2.0, SimpleSafetyTests,
SALAD-Bench, WildJailbreak) are **not bundled** — `core/eval_datasets.py` streams them from the
Hugging Face Hub under each dataset's own terms (some require `huggingface-cli login`).
