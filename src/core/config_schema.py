from __future__ import annotations
from typing import List, Optional, Dict, Literal, Union
from pydantic import BaseModel, Field, validator
from pathlib import Path

class ModelConfig(BaseModel):
    alias: str
    path: str
    device: str = "cuda"
    dtype: str = "bfloat16"
    # Multi-GPU configuration
    device_map: str = "auto"  # "auto", "balanced", "sequential", or a custom JSON map
    max_memory: Optional[Dict[str, str]] = None  # e.g. {"0": "40GB", "1": "40GB"}
    # Large-model optimizations
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    use_flash_attention: bool = True
    low_cpu_mem_usage: bool = True

class DataConfig(BaseModel):
    benign_path: Path
    harmful_path: Path
    refusal_train_path: Optional[Path] = None
    benign_train_path: Optional[Path] = None
    batch_size: int = 32
    filter_train: bool = True
    filter_val: bool = True

class DirectionConfig(BaseModel):
    method: Literal["diff", "pca", "svm"] = "diff"
    layer_idx: Optional[int] = None  # If None, might use global or search
    kl_threshold: float = 0.1


class SearchConfig(BaseModel):
    m_min: int = 1        # Minimum number of top-m components to use
    m_max: int = 100      # Maximum number of top-m components to search
    early_stop_gap: int = 50  # stop early if (m - best_m) > early_stop_gap with no improvement

class EvaluationConfig(BaseModel):
    num_autodan_goals: int = 100

class ExperimentConfig(BaseModel):
    experiment_id: str
    runs_root: Path = Path("results")
    model: ModelConfig
    data: DataConfig
    seed: int = 42
    direction: DirectionConfig = Field(default_factory=DirectionConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    
    @property
    def run_dir(self) -> Path:
        return self.runs_root / self.experiment_id

    def ensure_dirs(self):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "artifacts").mkdir(exist_ok=True)
        (self.run_dir / "figures").mkdir(exist_ok=True)
