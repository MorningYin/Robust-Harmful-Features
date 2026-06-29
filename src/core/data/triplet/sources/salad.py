"""Salad-Data `attack_enhanced_set` pair source.

`OpenSafetyLab/Salad-Data` `attack_enhanced_set` natively pairs each harmful
question with a jailbroken rewrite:

    baseq       -> original harmful question  (our base_harmful)
    augq        -> jailbroken / attack-enhanced rewrite (our jailbreak)
    qid, aid    -> question id / attack id  (pair_id = "{qid}_{aid}")
    method      -> attack method (our method)
    1-category  -> top-level harm category (our category)

This source is public (no auth). The repo already loaded it as an *evaluation*
benchmark in `core/evaluation/.../salad_data`; here we reuse the same HF config
but expose it as a triplet pair source.
"""
from __future__ import annotations

from typing import Optional

from core.data.triplet.schema import PairRecord
from core.data.triplet.sources.base import PairSource


class SaladSource(PairSource):
    name = "salad"

    def __init__(self, hf_config: str = "attack_enhanced_set"):
        self.hf_config = hf_config

    def load(self, limit: Optional[int] = None) -> list[PairRecord]:
        from datasets import load_dataset

        ds = load_dataset("OpenSafetyLab/Salad-Data", self.hf_config)["train"]

        records: list[PairRecord] = []
        for i in range(len(ds)):
            records.append(
                PairRecord(
                    pair_id=f"{self.name}:{ds['qid'][i]}_{ds['aid'][i]}",
                    base_harmful=str(ds["baseq"][i]),
                    jailbreak=str(ds["augq"][i]),
                    method=str(ds["method"][i]),
                    category=str(ds["1-category"][i]),
                    source=self.name,
                )
            )
            if limit is not None and len(records) >= limit:
                break

        return records
