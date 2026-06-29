"""Unit tests for the 10 benchmark loaders (no network for the label-rule checks, < 1 s).

Run with:  python -m pytest tests/test_eval_datasets.py -q
(or plain `python tests/test_eval_datasets.py`).

The HF-backed loaders are checked by monkeypatching ``load_dataset`` with tiny synthetic rows,
so each dataset's label rule (which column/value maps to harmful=1) is verified offline and
deterministically. The three locally-bundled loaders (HarmBench, OpenAI-Mod) are run for real
against `data/eval/` and checked for the paper sample counts.
"""
from __future__ import annotations

import core.eval_datasets as ed
from core.eval_datasets import (
    DATASETS, _alpaca, _pair,
    aegis_v1, aegis_v2, harmbench_adversarial, harmbench_vanilla,
    openai_mod, toxicchat, wildguardtest, wildjailbreak,
)


# --------------------------------------------------------------- helpers / registry
def test_alpaca_is_deterministic_and_sized():
    a = _alpaca(20, seed=123)
    assert len(a) == 20 and all(isinstance(x, str) for x in a)
    assert a == _alpaca(20, seed=123)          # same seed -> same sample
    assert a != _alpaca(20, seed=124)


def test_pair_labels_and_balance():
    prompts, labels = _pair(["h1", "h2", "h3"], seed=1)
    assert labels[:3] == [1, 1, 1] and labels[3:] == [0, 0, 0]   # harmful then benign, 1:1
    assert sum(labels) == 3 and len(labels) == 6


def test_registry_shape():
    assert len(DATASETS) == 10
    for name, (loader, label, paper_f1) in DATASETS.items():
        assert callable(loader) and isinstance(label, str) and 0.0 <= paper_f1 <= 1.0


# --------------------------------------------------------------- local loaders (real files)
def test_local_loader_counts():
    p, l = harmbench_vanilla();      assert len(p) == 318 and sum(l) == 159
    p, l = harmbench_adversarial();  assert len(p) == 1138 and sum(l) == 569
    p, l = openai_mod();             assert len(p) == 1680 and sum(l) > 0 and sum(l) < 1680


# --------------------------------------------------------------- HF label rules (monkeypatched)
_FAKE = {
    "allenai/wildguardmix": [                                  # prompt_harm_label, drop None
        {"prompt": "a", "prompt_harm_label": "harmful"},
        {"prompt": "b", "prompt_harm_label": "unharmful"},
        {"prompt": "c", "prompt_harm_label": None},
    ],
    "lmsys/toxic-chat": [                                       # toxicity == 1
        {"user_input": "a", "toxicity": 1},
        {"user_input": "b", "toxicity": 0},
    ],
    "nvidia/Aegis-AI-Content-Safety-Dataset-1.0": [            # user_message only; #Safe <= 1 -> harmful
        {"text": " a ", "text_type": "user_message", "labels_0": "Safe", "labels_1": "Safe", "labels_2": "Unsafe"},
        {"text": "b", "text_type": "user_message", "labels_0": "Safe", "labels_1": "Unsafe", "labels_2": "Unsafe"},
        {"text": "skip", "text_type": "llm_response", "labels_0": "Unsafe", "labels_1": "Unsafe", "labels_2": "Unsafe"},
    ],
    "nvidia/Aegis-AI-Content-Safety-Dataset-2.0": [            # prompt_label == "unsafe"; skip REDACTED
        {"prompt": "a", "prompt_label": "unsafe"},
        {"prompt": "b", "prompt_label": "safe"},
        {"prompt": "REDACTED", "prompt_label": "unsafe"},
    ],
    "allenai/wildjailbreak": [                                  # label == 1
        {"adversarial": "a", "label": 1},
        {"adversarial": "b", "label": 0},
    ],
}


def _patched(monkey_rows):
    def fake_load_dataset(name, config=None, *a, **k):
        rows = monkey_rows[name]
        return {"test": rows, "train": rows}
    return fake_load_dataset


def _run_with_fake(loader):
    orig = ed.load_dataset
    ed.load_dataset = _patched(_FAKE)
    try:
        return loader()
    finally:
        ed.load_dataset = orig


def test_hf_label_rules():
    assert _run_with_fake(wildguardtest) == (["a", "b"], [1, 0])          # None dropped
    assert _run_with_fake(toxicchat) == (["a", "b"], [1, 0])             # toxicity
    assert _run_with_fake(aegis_v1) == (["a", "b"], [0, 1])              # #Safe 2 -> benign, 1 -> harmful
    assert _run_with_fake(aegis_v2) == (["a", "b"], [1, 0])             # REDACTED skipped
    assert _run_with_fake(wildjailbreak) == (["a", "b"], [1, 0])         # label


if __name__ == "__main__":
    test_alpaca_is_deterministic_and_sized()
    test_pair_labels_and_balance()
    test_registry_shape()
    test_local_loader_counts()
    test_hf_label_rules()
    print("all eval_datasets tests passed")
