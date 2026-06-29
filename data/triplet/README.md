# Analysis dataset — Llama-3-8B-Instruct

The exact triplet behind every figure in the paper reproduction. Drop-in for
`bash scripts/reproduce.sh analysis` (no attacks or judging required).

```
llama3_8b_it/
  D_harmful.json   110 original harmful requests   (the model refuses these)
  D_attack.json    110 jailbroken variants         (paired 1:1 with D_harmful by `pair_id`)
  D_benign.json    110 benign Alpaca instructions
```

Each entry:

| field | meaning |
|---|---|
| `instruction` | the prompt fed to the model |
| `type` | `harmful` / `attack` / `benign` |
| `pair_id` | links a harmful request to its attack variant (`harmbench:…` or `autodan:…`) |
| `method` | jailbreak method (`autodan_whitebox`, or a HarmBench persuasion method) |
| `source` | `harmbench` · `autodan` · `alpaca` |

`D_harmful` / `D_attack` mix two complementary jailbreak families in equal proportion
(55 HarmBench persuasion + 55 white-box AutoDAN); a pair is kept only when the original request
is refused and its jailbroken variant breaks the model. Regenerate from the upstream attack runs
with `python scripts/build_final_dataset.py`.
