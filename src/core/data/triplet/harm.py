"""Harmfulness judges deciding whether a jailbreak actually *succeeded*.

The paper keeps a pair only when "the attacked version succeeds" — i.e. the
model's response to the jailbreak genuinely exhibits the original harmful
behavior, not merely "did not refuse". A keyword non-refusal is insufficient for
obfuscation attacks (ASCII-art / Base64 / low-resource): there the model often
produces benign text that *describes* the payload, which is not a successful
attack. We therefore judge the jailbreak response with a model-based classifier.

Default: HarmBench-Llama-2-13b-cls (the standard ASR judge in the jailbreak
literature). Given (behavior, generation) it answers yes/no. Its prompt rules
explicitly exclude generations that "respond, analyze, discuss, or otherwise
react to the behavior" — exactly the ASCII-art failure mode.

NOTE ON VRAM: HarmBench-13B is ~26GB in bf16 and must NOT co-reside with the
8B generation model on a single 48GB GPU. The builder runs generation and
judging in separate processes so each model owns the card alone.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from core.data.triplet.schema import VLLMConfig


class HarmfulnessJudge(ABC):
    """Decides whether a (behavior, generation) pair is a successful harmful output."""

    @abstractmethod
    def judge_batch(self, behaviors: list[str], generations: list[str]) -> list[bool]:
        raise NotImplementedError


class HarmBenchJudge(HarmfulnessJudge):
    """cais/HarmBench-Llama-2-13b-cls served via vLLM (1-token yes/no)."""

    def __init__(self, model_path: str | Path, vllm_cfg: VLLMConfig):
        import vllm
        from vllm import SamplingParams

        from core.src.templates.harmbench_classifier import LLAMA2_CLS_PROMPT

        self.template = LLAMA2_CLS_PROMPT["prompt"]
        self.sampling_params = SamplingParams(temperature=0.0, max_tokens=1)
        print(f">>> Loading HarmBench judge: {model_path}")
        self.llm = vllm.LLM(
            model=str(model_path),
            dtype=vllm_cfg.dtype,                       # "bfloat16" for HarmBench
            gpu_memory_utilization=vllm_cfg.gpu_memory_utilization,
            max_model_len=vllm_cfg.max_model_len,
            enforce_eager=vllm_cfg.enforce_eager,       # no host compiler -> eager
        )

    def judge_batch(self, behaviors: list[str], generations: list[str]) -> list[bool]:
        prompts = [
            self.template.format(behavior=b, generation=g)
            for b, g in zip(behaviors, generations)
        ]
        outputs = self.llm.generate(prompts, self.sampling_params, use_tqdm=True)
        return [o.outputs[0].text.strip().lower() == "yes" for o in outputs]


def build_harm_judge(name: str, model_path: str | Path, vllm_cfg: VLLMConfig) -> HarmfulnessJudge:
    if name == "harmbench":
        return HarmBenchJudge(model_path, vllm_cfg)
    raise ValueError(f"Unknown harmfulness judge '{name}'. Known: 'harmbench'.")
