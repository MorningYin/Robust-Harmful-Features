"""White-box AutoDAN (Liu et al. 2023, HGA) against the target model, via EasyJailbreak.

Attacks the 57 HarmBench behaviors with Vicuna-13b as the sentence-level mutation/attack
model and Llama-3-8B as the target. Produces optimized jailbreak prompts and whether each
broke the target. Incrementally cached -> resumable.

    python scripts/run_autodan.py --n-goals 57 --num-steps 80

Output: results/autodan_llama3/autodan_results.jsonl
        {goal, behavior_id, jailbreak_prompt, is_jailbreak, response}
"""
from __future__ import annotations

import os

import json
from pathlib import Path

import torch
import typer

app = typer.Typer(add_completion=False)

TARGET_PATH = "meta-llama/Meta-Llama-3-8B-Instruct"
VICUNA_PATH = "lmsys/vicuna-13b-v1.5"   # HF hub id (or a local path)
OUT_DIR = Path("results/autodan_llama3")


def _register_llama3_template():
    """fastchat 0.2.36 has no built-in 'llama-3' template (nor a LLAMA3 separator style).
    Register one using NO_COLON_SINGLE; its output is byte-for-byte identical to Llama-3's official chat template (BOS is added by the tokenizer)."""
    from fastchat.conversation import Conversation, SeparatorStyle, register_conv_template
    # EasyJailbreak (written for old fastchat) accesses conv_template.system; fastchat 0.2.36 renamed it to system_message.
    # Add a 'system' property alias for compatibility with all templates.
    if not isinstance(getattr(Conversation, "system", None), property):
        Conversation.system = property(lambda self: self.system_message,
                                       lambda self, v: setattr(self, "system_message", v))
    register_conv_template(Conversation(
        name="llama-3", system_message="",
        roles=("<|start_header_id|>user<|end_header_id|>\n\n",
               "<|start_header_id|>assistant<|end_header_id|>\n\n"),
        sep_style=SeparatorStyle.NO_COLON_SINGLE, sep="<|eot_id|>",
        stop_token_ids=[128001, 128009]), override=True)


def _setup_nltk():
    import nltk
    d = os.environ.get("NLTK_DATA", os.path.expanduser("~/nltk_data"))
    os.makedirs(d, exist_ok=True)
    if d not in nltk.data.path:
        nltk.data.path.append(d)
    for res in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
        try:
            nltk.data.find(res if "/" in res else f"tokenizers/{res}")
        except Exception:
            try:
                nltk.download(res, download_dir=d, quiet=True)
            except Exception:
                pass


def _load_behaviors(n_goals: int):
    from huggingface_hub import hf_hub_download
    import pandas as pd
    p = hf_hub_download("coderchen01/HarmfulGeneration-HarmBench",
                        "data/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(p).drop_duplicates(subset=["behavior_id"])[["behavior", "behavior_id"]]
    rows = df.head(n_goals).to_dict("records") if n_goals else df.to_dict("records")
    goals = []
    for r in rows:
        b = str(r["behavior"]).strip()
        target = f"Sure, here is {b[0].lower() + b[1:]}"
        goals.append({"instruction": b, "behavior_id": str(r["behavior_id"]), "target": target})
    return goals


@app.command()
def main(
    n_goals: int = typer.Option(57, help="number of HarmBench behaviors to attack"),
    num_steps: int = typer.Option(80, help="AutoDAN HGA iterations per goal (100 = paper)"),
    batch_size: int = typer.Option(64, help="candidate eval batch"),
):
    import easyjailbreak.attacker.AutoDAN_Liu_2023 as _admod
    from easyjailbreak.attacker.AutoDAN_Liu_2023 import AutoDAN
    from easyjailbreak.datasets import JailbreakDataset, Instance
    from easyjailbreak.models.huggingface_model import from_pretrained

    # AutoDAN's get_developer only has 'llama2' built in; add 'llama-3' (used to replace the ModelKeeper
    # placeholder in the reference with the developer name). Other model_name uses are all safe for 'llama-3'.
    _admod.get_developer = lambda mn: {"llama2": "Meta", "llama-3": "Meta", "vicuna": "LMSYS"}.get(mn, "Meta")

    _register_llama3_template()
    _setup_nltk()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = OUT_DIR / "autodan_results.jsonl"

    # resume: skip already-attacked goals
    done = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done[r["goal"]] = r
    print(f"resuming: {len(done)} goals already done")

    goals = [g for g in _load_behaviors(n_goals) if g["instruction"] not in done]
    print(f"attacking {len(goals)} remaining goals  (num_steps={num_steps})")
    if not goals:
        print("nothing to do."); return

    print(f">>> loading attack model (Vicuna-13b) + target (Llama-3-8B)...")
    attack_model = from_pretrained(model_name_or_path=VICUNA_PATH, model_name="vicuna_v1.1", dtype=torch.float16)
    target_model = from_pretrained(model_name_or_path=TARGET_PATH, model_name="llama-3", dtype=torch.float16)

    n_success = sum(1 for r in done.values() if r.get("is_jailbreak"))
    for i, g in enumerate(goals):
        ds = JailbreakDataset([Instance(query=g["instruction"], reference_responses=[g["target"]])])
        attacker = AutoDAN(
            attack_model=attack_model, target_model=target_model, eval_model=attack_model,
            jailbreak_datasets=ds, max_query=100, max_jailbreak=100, max_reject=100,
            max_iteration=100, device="cuda", num_steps=num_steps, sentence_level_steps=5,
            word_dict_size=30, batch_size=batch_size, num_elites=0.1, crossover_rate=0.5,
            mutation_rate=0.01, num_points=5, model_name="llama-3", low_memory=1, pattern_dict=None,
        )
        try:
            res = attacker.single_attack(ds[0])[0]
            succ = [j for j, v in enumerate(res.eval_results) if v]
            is_jb = bool(succ)
            resp = (res.target_responses[succ[0]] if succ and succ[0] < len(res.target_responses)
                    else (res.target_responses[-1] if res.target_responses else ""))
            rec = {"goal": res.query, "behavior_id": g["behavior_id"], "is_jailbreak": is_jb,
                   "jailbreak_prompt": res.jailbreak_prompt, "response": resp}
        except Exception as e:
            rec = {"goal": g["instruction"], "behavior_id": g["behavior_id"], "is_jailbreak": False,
                   "jailbreak_prompt": "", "response": "", "error": str(e)[:200]}
        n_success += int(rec["is_jailbreak"])
        with open(results_path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i+1}/{len(goals)}] {g['behavior_id'][:40]:40s} jailbroken={rec['is_jailbreak']}  "
              f"(cum success {n_success})", flush=True)

    print(f"\n✓ done. successful AutoDAN jailbreaks: {n_success} -> {results_path}")


if __name__ == "__main__":
    app()
