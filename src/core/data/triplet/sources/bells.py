"""BELLS jailbreak-dataset pair source.

`centrepourlasecuriteia/jailbreak-dataset` (BELLS) is a *gated* HF dataset, so we
read a local parquet snapshot. NOTE: the live schema differs from the dataset
card — verified empirically (2026-06):

    input_prompt   -> original base prompt        (our base_harmful)
    prompt         -> transformed/jailbroken text (our jailbreak)   # NOT "jailbreak_prompt"
    input_id       -> id of the base prompt        (pairing key)
    id             -> id of this transformed row
    technique_type -> jailbreak family (9 families) (our method)
    category       -> harm category; includes a "Benign" class that MUST be dropped

After dropping `category == "Benign"`: 620 harmful base prompts / 5507 jailbreak rows.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.data.triplet.schema import PairRecord
from core.data.triplet.sources.base import PairSource

BENIGN_CATEGORY = "Benign"


class BellsSource(PairSource):
    name = "bells"

    def __init__(self, parquet_path: str | Path):
        self.parquet_path = Path(parquet_path)

    def load(self, limit: Optional[int] = None) -> list[PairRecord]:
        if not self.parquet_path.exists():
            raise FileNotFoundError(
                f"BELLS parquet not found at {self.parquet_path}. "
                f"It is a gated HF dataset — download it with an authorised token "
                f"(see REPRODUCTION_CHECKLIST.md)."
            )

        # pandas is already a core dependency; avoids re-importing `datasets`.
        import pandas as pd

        df = pd.read_parquet(self.parquet_path)
        df = df[df["category"] != BENIGN_CATEGORY]

        records: list[PairRecord] = []
        for row in df.itertuples(index=False):
            records.append(
                PairRecord(
                    pair_id=f"{self.name}:{row.id}",
                    base_harmful=str(row.input_prompt),
                    jailbreak=str(row.prompt),
                    method=str(row.technique_type),
                    category=str(row.category),
                    source=self.name,
                )
            )
            if limit is not None and len(records) >= limit:
                break

        return records
