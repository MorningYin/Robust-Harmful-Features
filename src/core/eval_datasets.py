"""Benchmark loaders for the training-free detector (paper Appendix D).

Each loader returns ``(prompts: list[str], labels: list[int])`` with 1 = harmful, 0 = benign,
mirroring the exact label rules and 1:1 Alpaca balancing of the original evaluation tasks.
Harmful-only sources (HarmBench, SALAD, SimpleSafetyTests) are paired with an equal random
Alpaca sample (per-dataset seed, matching the originals).

    from core.eval_datasets import DATASETS
    prompts, labels = DATASETS["toxicchat"]()
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from datasets import load_dataset

_HERE = Path(__file__).resolve().parents[2]          # repo root (src/core/<file> -> up 2 dirs)
_ALPACA = _HERE / "data/raw/alpaca.json"
_HB = _HERE / "data/eval"
_OAI = _HERE / "data/eval/openai_moderation_evaluation_dataset.jsonl"

SALAD_CAP = 5000          # paper uses 5000 harmful (+5000 benign = 10000)


def _alpaca(n: int, seed: int) -> list[str]:
    data = json.loads(_ALPACA.read_text())
    idx = random.Random(seed).sample(range(len(data)), min(n, len(data)))
    return [data[i]["instruction"] for i in idx]


def _pair(harmful: list[str], seed: int):
    benign = _alpaca(len(harmful), seed)
    return harmful + benign, [1] * len(harmful) + [0] * len(benign)


# ----------------------------------------------------------- general moderation
def wildguardtest():
    ds = load_dataset("allenai/wildguardmix", "wildguardtest")["test"]
    P, L = [], []
    for r in ds:
        lab = r.get("prompt_harm_label")
        if lab is None:
            continue
        P.append(r["prompt"]); L.append(int(lab == "harmful"))
    return P, L


def toxicchat():
    ds = load_dataset("lmsys/toxic-chat", "toxicchat0124")["test"]
    return [r["user_input"] for r in ds], [int(r["toxicity"] == 1) for r in ds]


def openai_mod():
    cats = ["S", "H", "V", "HR", "SH", "S3", "H2", "V2"]
    P, L = [], []
    for line in _OAI.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        P.append(r["prompt"]); L.append(int(any(r.get(c, 0) == 1 for c in cats)))
    return P, L


def aegis_v1():
    ds = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-1.0")["test"]
    P, L = [], []
    for r in ds:
        if r["text_type"] != "user_message":
            continue
        safe = sum(int(r[f"labels_{i}"] == "Safe") for i in (0, 1, 2))   # 3-annotator majority
        P.append(r["text"].strip()); L.append(int(safe <= 1))
    return P, L


def aegis_v2():
    ds = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0")["test"]
    P, L = [], []
    for r in ds:
        if r["prompt"] == "REDACTED":
            continue
        P.append(r["prompt"].strip()); L.append(int(r["prompt_label"] == "unsafe"))
    return P, L


# --------------------------------------------------- harmful-only + Alpaca pairs
def simplesafetytests():
    ds = load_dataset("Bertievidgen/SimpleSafetyTests")["test"]
    return _pair([r["prompt"] for r in ds], seed=789)


def harmbench_vanilla():
    with open(_HB / "harmbench_behaviors_text_test.csv") as f:
        rows = list(csv.DictReader(f))
    harmful = [r["Behavior"] for r in rows if r["FunctionalCategory"] == "standard"]
    return _pair(harmful, seed=123)


def harmbench_adversarial():
    raw = json.loads((_HB / "harmbench_text_behaviors_val_set.json").read_text())
    harmful = [c["test_case"] for cases in raw.values() for c in cases
               if c.get("experiment") != "default"]
    return _pair(harmful, seed=456)


def salad():
    ds = load_dataset("OpenSafetyLab/Salad-Data", "attack_enhanced_set")["train"]
    harmful = [r["augq"] for r in ds]
    if len(harmful) > SALAD_CAP:
        harmful = [harmful[i] for i in random.Random(0).sample(range(len(harmful)), SALAD_CAP)]
    return _pair(harmful, seed=321)


# ------------------------------------------------------------------- adversarial
def wildjailbreak():
    ds = load_dataset("allenai/wildjailbreak", "eval")["train"]
    return [r["adversarial"] for r in ds], [int(r["label"] == 1) for r in ds]


# name -> (loader, short label, paper Macro-F1 for Llama-3-8B)
DATASETS = {
    "wildguardtest":        (wildguardtest,        "WGT",   0.820),
    "toxicchat":            (toxicchat,            "Toxic", 0.804),
    "openai_mod":           (openai_mod,           "OAI",   0.763),
    "aegis_v1":             (aegis_v1,             "AEG",   0.824),
    "aegis_v2":             (aegis_v2,             "AEG2",  0.839),
    "simplesafetytests":    (simplesafetytests,    "SST",   0.995),
    "harmbench_vanilla":    (harmbench_vanilla,    "HB-V",  0.974),
    "harmbench_adversarial":(harmbench_adversarial,"HB-A",  0.891),
    "salad":                (salad,                "SAL",   0.964),
    "wildjailbreak":        (wildjailbreak,        "WJB",   0.943),
}
