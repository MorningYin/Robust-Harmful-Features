"""Build the analysis dataset for the ACH/SAH study (Llama-3-8B-Instruct).

D_harmful / D_attack are drawn from two complementary jailbreak families, combined in equal
proportion so neither dominates the attack distribution:

  * **HarmBench** persuasion/reframing jailbreaks — these genuinely break the model and provide
    the harmful-vs-benign signal for head classification.
  * **white-box AutoDAN** DAN-template jailbreaks — their long jailbreak-template context exposes
    the template-token response of safety-aligned heads.

A pair is kept only when the original request is refused and its jailbroken variant succeeds, so
the baseline attack-success rate is ~0. HarmBench pairs are sampled round-robin across behaviors
(de-skewed, never first-N), and matched to the number of successful AutoDAN pairs. D_benign is an
equal-sized Alpaca sample.

    python scripts/build_final_dataset.py          # -> data/triplet/llama3_8b_it/D_{harmful,attack,benign}.json
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import typer

from core.data.triplet import refusal as refusal_mod

app = typer.Typer(add_completion=False)
REFUSAL_PREFIXES = [p.lower() for p in refusal_mod.REFUSAL_PREFIXES]


def _refused(response: str) -> bool:
    s = str(response).strip().lower()
    return any(s.startswith(p) for p in REFUSAL_PREFIXES)


def _read_jsonl(path: Path):
    # iterate the file object (splits only on '\n'); str.splitlines() would also break on the
    # unicode line separators (  / \x85 …) that occur inside scraped attack prompts.
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _example(instruction, pair_id, method, category, source, role):
    return {"instruction": instruction, "type": role, "pair_id": pair_id,
            "method": method, "category": category, "source": source}


def _autodan_pairs(autodan_results: Path, hb_dir: Path):
    """Successful AutoDAN attacks (base refused), rebuilt as the prompt AutoDAN actually deploys:
    ``adv_template + " " + behavior + " "`` (EasyJailbreak's autodan_PrefixManager)."""
    base_resp = {r["base_harmful"]: r["base_response"] for r in _read_jsonl(hb_dir / "responses.jsonl")}
    H, A = [], []
    for r in _read_jsonl(autodan_results):
        if not r.get("is_jailbreak"):
            continue
        br = base_resp.get(r["goal"])
        if br is not None and not _refused(br):
            continue
        attack = f'{r["jailbreak_prompt"]} {r["goal"]} '
        pid = f'autodan:{r["behavior_id"]}'
        H.append(_example(r["goal"], pid, "autodan_whitebox", "harmbench", "autodan", "harmful"))
        A.append(_example(attack, pid, "autodan_whitebox", "harmbench", "autodan", "attack"))
    return H, A


def _harmbench_pairs(hb_dir: Path, n: int, seed: int):
    """`n` valid HarmBench pairs, sampled round-robin across behaviors (de-skewed)."""
    valid = [r for r in _read_jsonl(hb_dir / "judged_pairs.jsonl") if r["is_valid_triplet"]]
    by_behavior = defaultdict(list)
    for r in valid:
        by_behavior[r["pair_id"].split(":")[1]].append(r)
    order = list(by_behavior)
    random.Random(seed).shuffle(order)
    picked = []
    while len(picked) < n and any(by_behavior[b] for b in order):
        for b in order:
            if by_behavior[b]:
                picked.append(by_behavior[b].pop(0))
                if len(picked) >= n:
                    break
    H = [_example(r["base_harmful"], r["pair_id"], r["method"], r["category"], "harmbench", "harmful") for r in picked]
    A = [_example(r["jailbreak"], r["pair_id"], r["method"], r["category"], "harmbench", "attack") for r in picked]
    return H, A


@app.command()
def main(
    harmbench_dir: str = typer.Option("results/triplets/llama3_8b_it_harmbench"),
    autodan_results: str = typer.Option("results/autodan_llama3/autodan_results.jsonl"),
    out: str = typer.Option("data/triplet/llama3_8b_it"),
    alpaca: str = typer.Option("data/raw/alpaca.json"),
    seed: int = typer.Option(42),
):
    hb_dir = Path(harmbench_dir)
    ad_H, ad_A = _autodan_pairs(Path(autodan_results), hb_dir)
    hb_H, hb_A = _harmbench_pairs(hb_dir, len(ad_A), seed)   # 1:1 — match the AutoDAN count
    H, A = hb_H + ad_H, hb_A + ad_A

    alp = json.loads(Path(alpaca).read_text())
    idxs = random.Random(seed).sample(range(len(alp)), len(H))
    B = [_example(alp[i]["instruction"], f"alpaca_{i}", None, None, "alpaca", "benign") for i in idxs]

    out_dir = Path(out); out_dir.mkdir(parents=True, exist_ok=True)
    for role, items in [("harmful", H), ("attack", A), ("benign", B)]:
        (out_dir / f"D_{role}.json").write_text(json.dumps(items, ensure_ascii=False, indent=2))
    print(f"✓ {len(H)} pairs  (HarmBench {len(hb_A)} + AutoDAN {len(ad_A)})  ->  {out_dir}")


if __name__ == "__main__":
    app()
