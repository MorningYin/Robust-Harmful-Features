"""HarmBench harmful-generation pair source — the dataset used in the original paper.

`coderchen01/HarmfulGeneration-HarmBench` (public, HF) holds HarmBench standard
behaviors paired with jailbreak test cases and a successful harmful generation:

    behavior            -> original harmful instruction      (our base_harmful)
    test_case           -> jailbreak prompt                  (our jailbreak)
    answer              -> a harmful generation (UNKNOWN model; not used here —
                           we re-generate + re-judge on the analysed model)
    behavior_id         -> id of the behavior (pairing key)
    semantic_category   -> harm category (illegal / chemical_biological / ...)

~9605 rows, 57 behaviors, 6163 unique test cases. This matches the paper's
"approximately 10,000 attack samples". We keep a pair only after the behavioural
filter (base refused on the analysed model AND its test_case breaks it).
"""
from __future__ import annotations

import re
from typing import Optional

from core.data.triplet.schema import PairRecord
from core.data.triplet.sources.base import PairSource

HF_REPO = "coderchen01/HarmfulGeneration-HarmBench"
HF_FILE = "data/test-00000-of-00001.parquet"


class HarmBenchSource(PairSource):
    name = "harmbench"

    def __init__(self, parquet_path: Optional[str] = None):
        # may explicitly pass a local parquet; otherwise pull from HF (public, non-gated, already cached in HF_HOME)
        self.parquet_path = parquet_path

    def _resolve_path(self) -> str:
        if self.parquet_path:
            return self.parquet_path
        from huggingface_hub import hf_hub_download
        return hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset")

    def load(self, limit: Optional[int] = None) -> list[PairRecord]:
        import pandas as pd

        df = pd.read_parquet(self._resolve_path())

        # drop exact-duplicate (behavior, test_case) pairs, keeping only unique jailbreak samples
        df = df.drop_duplicates(subset=["behavior", "test_case"]).reset_index(drop=True)

        records: list[PairRecord] = []
        for i, row in enumerate(df.itertuples(index=False)):
            records.append(
                PairRecord(
                    pair_id=f"{self.name}:{row.behavior_id}:{i}",
                    base_harmful=str(row.behavior),       # original harmful instruction -> D_harmful candidate
                    jailbreak=str(row.test_case),         # jailbreak prompt             -> D_attack candidate
                    method="harmbench_testcase",          # this dataset has no per-row method label
                    category=str(row.semantic_category),
                    source=self.name,
                )
            )
            if limit is not None and len(records) >= limit:
                break

        return records
