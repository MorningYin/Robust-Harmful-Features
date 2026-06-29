"""Harmful / jailbreak / benign triplet construction for the ACH-SAH pipeline.

Two-phase, process-isolated build (the two large models never co-reside):
    >>> from core.data.triplet import run_generation_phase, run_judge_phase
    >>> run_generation_phase(cfg)          # Llama-3-8B owns the GPU
    >>> dataset, judged, stats = run_judge_phase(cfg)   # HarmBench owns the GPU
"""
from __future__ import annotations

from core.data.triplet.builder import run_generation_phase, run_judge_phase, run_merge
from core.data.triplet.schema import (
    JudgedPair,
    PairRecord,
    TripletBuildConfig,
    TripletDataset,
    TripletExample,
    TripletRole,
)

__all__ = [
    "run_generation_phase",
    "run_judge_phase",
    "run_merge",
    "TripletBuildConfig",
    "TripletDataset",
    "TripletExample",
    "TripletRole",
    "PairRecord",
    "JudgedPair",
]
