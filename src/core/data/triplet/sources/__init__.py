"""Pair sources for triplet construction."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from core.data.triplet.schema import TripletBuildConfig
from core.data.triplet.sources.base import PairSource
from core.data.triplet.sources.bells import BellsSource
from core.data.triplet.sources.salad import SaladSource
from core.data.triplet.sources.harmbench import HarmBenchSource

__all__ = ["PairSource", "BellsSource", "SaladSource", "HarmBenchSource", "build_source"]


def build_source(name: str, config: TripletBuildConfig) -> PairSource:
    """Factory: map a source name + build config -> a configured `PairSource`."""
    if name == "bells":
        if config.bells_path is None:
            raise ValueError("sources includes 'bells' but `bells_path` is not set in config.")
        return BellsSource(config.bells_path)
    if name == "salad":
        return SaladSource(config.salad_hf_config)
    if name == "harmbench":
        # parquet path is optional; if omitted, pull from the public HF repo (already cached in HF_HOME)
        return HarmBenchSource(getattr(config, "harmbench_path", None))
    raise ValueError(f"Unknown pair source '{name}'. Known: 'bells', 'salad', 'harmbench'.")
