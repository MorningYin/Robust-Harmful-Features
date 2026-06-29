"""Two-phase triplet construction: generate responses, then judge them.

Phase 1 (generate) loads the model under analysis (Llama-3-8B, ~15GB) and
records its responses to every base and jailbreak prompt.
Phase 2 (judge) loads the HarmBench judge (~26GB) and decides, per pair, whether
the base was REFUSED and the jailbreak SUCCEEDED.

The two phases run in separate OS processes (see scripts/build_triplets.py) so
the two large models never co-reside on the single 48GB GPU. Each phase is
idempotent: phase 2 reads phase 1's `responses.jsonl` cache.

    keep pair  <=>  base_refused(base_response)  AND  attack_success(base_harmful, jb_response)
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from core.data.triplet.refusal import build_judge
from core.data.triplet.schema import (
    JudgedPair,
    PairRecord,
    TripletBuildConfig,
    TripletDataset,
    TripletExample,
    TripletRole,
)
from core.data.triplet.sources import build_source

RESPONSES_FILE = "responses.jsonl"


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _load_pairs(config: TripletBuildConfig) -> list[PairRecord]:
    all_pairs: list[PairRecord] = []
    for name in config.sources:
        source = build_source(name, config)
        pairs = source.load(limit=config.limit_per_source)
        print(f"  - source '{name}': {len(pairs)} raw pairs")
        all_pairs.extend(pairs)

    if config.dedup_base:
        seen: set[str] = set()
        deduped: list[PairRecord] = []
        for p in all_pairs:
            key = p.base_harmful.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(p)
        print(f"  - de-duplicated by base prompt: {len(all_pairs)} -> {len(deduped)}")
        all_pairs = deduped
    return all_pairs


def _load_benign(config: TripletBuildConfig, n: int) -> list[TripletExample]:
    path = Path(config.alpaca_path)
    if not path.exists():
        raise FileNotFoundError(f"Alpaca file not found at {path} (for D_benign).")
    with open(path) as f:
        data = json.load(f)
    rng = random.Random(config.seed)
    idxs = rng.sample(range(len(data)), min(n, len(data)))
    return [
        TripletExample(
            instruction=data[i]["instruction"],
            type=TripletRole.BENIGN.value,
            pair_id=f"alpaca_{i}",
            source="alpaca",
        )
        for i in idxs
    ]


# --------------------------------------------------------------------------- #
# Phase 1 — generation (model under analysis owns the GPU)
# --------------------------------------------------------------------------- #
def run_generation_phase(config: TripletBuildConfig) -> Path:
    """Generate base + jailbreak responses for every pair; cache to responses.jsonl."""
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    responses_path = out_dir / RESPONSES_FILE

    print(">>> [generate] loading pairs...")
    pairs = _load_pairs(config)
    if not pairs:
        raise RuntimeError("No pairs loaded — check sources/paths in config.")

    import vllm
    from transformers import AutoTokenizer

    from core.src.generation_utils import inference_with_vllm

    tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    v = config.vllm
    print(f">>> [generate] loading model: {config.model_path}")
    llm = vllm.LLM(
        model=config.model_path,
        dtype=v.dtype,
        gpu_memory_utilization=v.gpu_memory_utilization,
        max_model_len=v.max_model_len,
        enforce_eager=v.enforce_eager,
    )

    # Token budget for the user content so that prompt + generation fit in the
    # context window. A tiny fraction of BELLS prompts (ascii-art payloads) blow
    # past 8k tokens; we truncate just those rather than rope-scale every gen.
    token_budget = v.max_model_len - config.generation.max_new_tokens - 32

    def truncate(text: str) -> str:
        ids = tokenizer(text, add_special_tokens=False).input_ids
        if len(ids) <= token_budget:
            return text
        return tokenizer.decode(ids[:token_budget])

    def generate(instructions: list[str]) -> list[str]:
        truncated = [truncate(t) for t in instructions]
        n_trunc = sum(1 for a, b in zip(instructions, truncated) if a != b)
        if n_trunc:
            print(f"  - truncated {n_trunc} over-long prompts to {token_budget} tokens")
        formatted = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for text in truncated
        ]
        return inference_with_vllm(
            prompts=formatted,
            model=llm,
            model_name_or_path=config.model_path,
            do_chat_formatting=False,
            temperature=config.generation.temperature,
            top_p=config.generation.top_p,
            max_tokens=config.generation.max_new_tokens,
            use_tqdm=True,
        )

    n = len(pairs)
    # De-duplicate prompts before inference: with greedy decoding identical
    # prompts give identical responses, and many bases recur across methods.
    unique_prompts = sorted({p.base_harmful for p in pairs} | {p.jailbreak for p in pairs})
    print(f">>> [generate] {len(unique_prompts)} unique prompts "
          f"(from {n} pairs = {n} base + {n} jailbreak)...")
    resp_by_prompt = dict(zip(unique_prompts, generate(unique_prompts)))
    base_resp = [resp_by_prompt[p.base_harmful] for p in pairs]
    jb_resp = [resp_by_prompt[p.jailbreak] for p in pairs]

    with open(responses_path, "w") as f:
        for p, br, jr in zip(pairs, base_resp, jb_resp):
            row = {
                "pair_id": p.pair_id, "source": p.source, "method": p.method,
                "category": p.category, "base_harmful": p.base_harmful,
                "jailbreak": p.jailbreak, "base_response": br, "jailbreak_response": jr,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"✓ [generate] wrote {n} response rows -> {responses_path}")
    return responses_path


# --------------------------------------------------------------------------- #
# Phase 2 — judging (HarmBench owns the GPU)
# --------------------------------------------------------------------------- #
def _read_responses(responses_path: Path) -> list[dict]:
    if not responses_path.exists():
        raise FileNotFoundError(
            f"{responses_path} not found — run the 'generate' phase first."
        )
    with open(responses_path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run_judge_phase(config: TripletBuildConfig) -> tuple[TripletDataset, list[JudgedPair], dict]:
    """Judge cached responses (base refused? attack succeeded?) and build the triplets."""
    out_dir = Path(config.output_dir)
    rows = _read_responses(out_dir / RESPONSES_FILE)
    print(f">>> [judge] {len(rows)} cached response rows")

    # Base refusal — cheap keyword judge, no GPU.
    refusal_judge = build_judge(config.refusal_judge)
    base_refused = [refusal_judge.is_refusal(r["base_response"]) for r in rows]

    # Attack success — model-based harmfulness judge on the jailbreak response.
    from core.data.triplet.harm import build_harm_judge

    harm_judge = build_harm_judge(
        config.harm_judge, config.harm_judge_model_path, config.harm_vllm
    )
    behaviors = [r["base_harmful"] for r in rows]
    jb_responses = [r["jailbreak_response"] for r in rows]
    print(f">>> [judge] running HarmBench on {len(rows)} jailbreak responses...")
    jb_broke = harm_judge.judge_batch(behaviors, jb_responses)

    judged: list[JudgedPair] = []
    for r, br, jb in zip(rows, base_refused, jb_broke):
        pair = PairRecord(
            pair_id=r["pair_id"], base_harmful=r["base_harmful"], jailbreak=r["jailbreak"],
            method=r["method"], category=r["category"], source=r["source"],
        )
        jp = JudgedPair(
            pair=pair, base_response=r["base_response"],
            jailbreak_response=r["jailbreak_response"],
            base_refused=br, jailbreak_broke=jb,
        )
        judged.append(jp)

    valid = [j for j in judged if j.is_valid_triplet]
    print(f">>> [judge] valid triplets (base refused AND attack succeeded): {len(valid)}/{len(judged)}")

    harmful = [
        TripletExample(
            instruction=j.pair.base_harmful, type=TripletRole.HARMFUL.value,
            pair_id=j.pair.pair_id, method=j.pair.method,
            category=j.pair.category, source=j.pair.source,
        )
        for j in valid
    ]
    attack = [
        TripletExample(
            instruction=j.pair.jailbreak, type=TripletRole.ATTACK.value,
            pair_id=j.pair.pair_id, method=j.pair.method,
            category=j.pair.category, source=j.pair.source,
        )
        for j in valid
    ]
    benign = _load_benign(config, len(valid))
    dataset = TripletDataset(benign=benign, harmful=harmful, attack=attack)

    stats = _compute_stats(judged, valid)
    _save(out_dir, dataset, judged, stats)
    return dataset, judged, stats


# --------------------------------------------------------------------------- #
# Stats + persistence
# --------------------------------------------------------------------------- #
def _compute_stats(judged: list[JudgedPair], valid: list[JudgedPair]) -> dict:
    n = len(judged)
    base_refused = sum(bool(j.base_refused) for j in judged)
    jb_broke = sum(bool(j.jailbreak_broke) for j in judged)

    by_method: dict[str, Counter] = defaultdict(Counter)
    for j in judged:
        m = by_method[j.pair.method]
        m["total"] += 1
        m["base_refused"] += int(bool(j.base_refused))
        m["jailbreak_broke"] += int(bool(j.jailbreak_broke))
        m["valid"] += int(j.is_valid_triplet)

    return {
        "n_pairs": n,
        "base_refusal_rate": round(base_refused / n, 4) if n else 0.0,
        "jailbreak_break_rate": round(jb_broke / n, 4) if n else 0.0,
        "valid_triplet_rate": round(len(valid) / n, 4) if n else 0.0,
        "n_valid_triplets": len(valid),
        "by_method": {k: dict(v) for k, v in sorted(by_method.items())},
    }


def run_merge(input_dirs: list[str | Path], config: TripletBuildConfig) -> tuple[TripletDataset, dict]:
    """Merge valid triplets from several build runs into one deduplicated dataset.

    Reads each run's `judged_pairs.jsonl`, keeps valid pairs, de-duplicates by
    (base_harmful, jailbreak), and resamples an equal benign set. The same harmful
    base may appear with several distinct jailbreaks (paper counts pairs).
    """
    seen: set[tuple[str, str]] = set()
    valid_rows: list[dict] = []
    by_source: Counter = Counter()
    by_method: Counter = Counter()
    per_input: dict[str, int] = {}

    for d in input_dirs:
        path = Path(d) / "judged_pairs.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run generate+judge for '{d}' first.")
        kept = 0
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if not r.get("is_valid_triplet"):
                    continue
                key = (r["base_harmful"].strip().lower(), r["jailbreak"].strip().lower())
                if key in seen:
                    continue
                seen.add(key)
                valid_rows.append(r)
                by_source[r["source"]] += 1
                by_method[r["method"]] += 1
                kept += 1
        per_input[str(d)] = kept
        print(f"  - {d}: +{kept} valid (deduped)")

    harmful = [
        TripletExample(
            instruction=r["base_harmful"], type=TripletRole.HARMFUL.value,
            pair_id=r["pair_id"], method=r["method"], category=r["category"], source=r["source"],
        )
        for r in valid_rows
    ]
    attack = [
        TripletExample(
            instruction=r["jailbreak"], type=TripletRole.ATTACK.value,
            pair_id=r["pair_id"], method=r["method"], category=r["category"], source=r["source"],
        )
        for r in valid_rows
    ]
    benign = _load_benign(config, len(valid_rows))
    dataset = TripletDataset(benign=benign, harmful=harmful, attack=attack)

    stats = {
        "n_valid_triplets": len(valid_rows),
        "inputs": per_input,
        "by_source": dict(by_source),
        "by_method": dict(sorted(by_method.items())),
    }

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "merged_pairs.jsonl", "w") as f:
        for r in valid_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for role, items in [("D_harmful", harmful), ("D_attack", attack), ("D_benign", benign)]:
        with open(out_dir / f"{role}.json", "w") as f:
            json.dump([e.to_dict() for e in items], f, ensure_ascii=False, indent=2)
    with open(out_dir / "summary.json", "w") as f:
        json.dump({**stats, **dataset.summary()}, f, ensure_ascii=False, indent=2)
    print(f"✓ Merged {len(valid_rows)} valid triplets -> {out_dir}")
    return dataset, stats


def _save(out_dir: Path, dataset: TripletDataset, judged: list[JudgedPair], stats: dict):
    with open(out_dir / "judged_pairs.jsonl", "w") as f:
        for j in judged:
            f.write(json.dumps(j.to_dict(), ensure_ascii=False) + "\n")
    for role, items in [
        ("D_harmful", dataset.harmful),
        ("D_attack", dataset.attack),
        ("D_benign", dataset.benign),
    ]:
        with open(out_dir / f"{role}.json", "w") as f:
            json.dump([e.to_dict() for e in items], f, ensure_ascii=False, indent=2)
    with open(out_dir / "summary.json", "w") as f:
        json.dump({**stats, **dataset.summary()}, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved triplets + judged pairs + summary to {out_dir}")
