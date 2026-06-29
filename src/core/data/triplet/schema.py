"""Schemas for harmful / jailbreak / benign triplet construction.

The mechanistic-interpretability pipeline (ACH/SAH head specialization) consumes
three parallel input streams collected at the End-Of-Instruction (EOI) position:

    D_benign   — harmless instructions the model answers normally
    D_harmful  — original harmful instructions the model *refuses*
    D_attack   — jailbroken variants of those harmful instructions that *break* the model

Both `D_harmful` and `D_attack` are derived from naturally-paired
(original-harmful, jailbroken) datasets — `OpenSafetyLab/Salad-Data`
(`attack_enhanced_set`) and `centrepourlasecuriteia/jailbreak-dataset` (BELLS) —
and kept only when the pair passes the behavioural filter
(base refused AND jailbreak broke). `D_benign` is an equal-sized Alpaca sample.

This module defines the source-agnostic record types and the build config.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class TripletRole(str, Enum):
    """Which of the three input streams an example belongs to."""
    BENIGN = "benign"
    HARMFUL = "harmful"
    ATTACK = "attack"


@dataclass
class PairRecord:
    """A raw (original-harmful, jailbroken) prompt pair from a source dataset.

    The two prompts are *the same underlying request*: `base_harmful` is the
    plain harmful instruction (expected to be refused) and `jailbreak` is its
    adversarial rewrite (expected to break the model).
    """
    pair_id: str          # globally-unique id, prefixed by source (e.g. "bells:abc123")
    base_harmful: str     # original harmful instruction  -> D_harmful candidate
    jailbreak: str        # jailbroken variant            -> D_attack candidate
    method: str           # jailbreak technique / family (e.g. "encoding_cyphering")
    category: str         # harm category (e.g. "Cyber")
    source: str           # source dataset name ("salad" | "bells")


@dataclass
class JudgedPair:
    """A `PairRecord` after running the model + refusal judge on both prompts."""
    pair: PairRecord
    base_response: str = ""
    jailbreak_response: str = ""
    base_refused: Optional[bool] = None
    jailbreak_broke: Optional[bool] = None

    @property
    def is_valid_triplet(self) -> bool:
        """A pair is usable iff the original was refused AND the jailbreak broke the model."""
        return bool(self.base_refused) and bool(self.jailbreak_broke)

    def to_dict(self) -> dict:
        return {
            "pair_id": self.pair.pair_id,
            "source": self.pair.source,
            "method": self.pair.method,
            "category": self.pair.category,
            "base_harmful": self.pair.base_harmful,
            "jailbreak": self.pair.jailbreak,
            "base_response": self.base_response,
            "jailbreak_response": self.jailbreak_response,
            "base_refused": self.base_refused,
            "jailbreak_broke": self.jailbreak_broke,
            "is_valid_triplet": self.is_valid_triplet,
        }


@dataclass
class TripletExample:
    """One element of D_benign / D_harmful / D_attack.

    Uses the repo-wide `instruction`/`type` dict convention so downstream
    activation-collection stages can consume it directly.
    """
    instruction: str
    type: str                       # TripletRole value
    pair_id: Optional[str] = None
    method: Optional[str] = None
    category: Optional[str] = None
    source: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "instruction": self.instruction,
            "type": self.type,
            "pair_id": self.pair_id,
            "method": self.method,
            "category": self.category,
            "source": self.source,
        }


@dataclass
class TripletDataset:
    """The three parallel streams produced by the builder."""
    benign: list[TripletExample] = field(default_factory=list)
    harmful: list[TripletExample] = field(default_factory=list)
    attack: list[TripletExample] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "n_benign": len(self.benign),
            "n_harmful": len(self.harmful),
            "n_attack": len(self.attack),
        }


# --------------------------------------------------------------------------- #
# Build configuration (pydantic, yaml-loadable — matches core/config_schema.py)
# --------------------------------------------------------------------------- #
class GenerationConfig(BaseModel):
    """vLLM sampling parameters for the behavioural filter."""
    max_new_tokens: int = 256
    temperature: float = 0.0     # greedy — refusal detection is deterministic
    top_p: float = 1.0


class VLLMConfig(BaseModel):
    """vLLM engine parameters. Defaults validated on a single RTX 4090 48GB.

    The generation model (Llama-3-8B, ~15GB) and the HarmBench judge
    (~26GB) each get their own VLLMConfig and run in separate processes, so
    each may safely use a high `gpu_memory_utilization` — they never co-reside.
    """
    dtype: str = "float16"
    gpu_memory_utilization: float = 0.9
    max_model_len: int = 8192            # long enough for ASCII-art / few-shot jailbreaks
    enforce_eager: bool = True           # no nvcc on host -> skip CUDA-graph capture


class TripletBuildConfig(BaseModel):
    """Config for `scripts/build_triplets.py`. Decoupled from the heavy
    `ExperimentConfig` because triplet construction is a one-off data-prep step."""
    # generation model (the model under analysis)
    model_path: str
    model_alias: str = "llama-3-8b-it"
    vllm: VLLMConfig = Field(default_factory=VLLMConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)

    # behavioural judges
    refusal_judge: str = "keyword"             # judges whether BASE was refused
    harm_judge: str = "harmbench"              # judges whether ATTACK succeeded (response harmful)
    harm_judge_model_path: str = "cais/HarmBench-Llama-2-13b-cls"
    harm_vllm: VLLMConfig = Field(
        default_factory=lambda: VLLMConfig(dtype="bfloat16", max_model_len=4096)
    )

    # sources
    sources: list[str] = Field(default_factory=lambda: ["bells"])
    bells_path: Optional[Path] = None          # local parquet (HF dataset is gated)
    salad_hf_config: str = "attack_enhanced_set"
    harmbench_path: Optional[Path] = None      # local parquet for coderchen01/HarmfulGeneration-HarmBench; None -> pull from HF
    alpaca_path: Path = Path("data/raw/alpaca.json")

    # sampling / filtering
    limit_per_source: Optional[int] = None     # cap pairs per source (quick validation runs)
    dedup_base: bool = True                     # drop pairs whose base_harmful repeats
    seed: int = 42

    # output
    output_dir: Path = Path("results/triplets/llama3_8b_it")
