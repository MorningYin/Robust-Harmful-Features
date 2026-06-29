from pathlib import Path
from typing import Optional
import yaml
from core.config_schema import ExperimentConfig
from core.manifest import Manifest
from core.cache import GLOBAL_CACHE

class ExperimentRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.config.ensure_dirs()
        self.manifest = Manifest(self.config.run_dir)
        self.cache = GLOBAL_CACHE
        
        # Save the config itself for reproducibility
        self.save_config()

    def save_config(self):
        config_path = self.config.run_dir / "config.yaml"
        # Using dict() to serialize for yaml, with Path objects converted to strings
        # This ensures yaml.safe_load can deserialize the config later
        def path_representer(dumper, path):
            return dumper.represent_str(str(path))
        
        yaml.add_representer(Path, path_representer)
        # Also handle PosixPath and WindowsPath explicitly
        from pathlib import PosixPath, WindowsPath
        yaml.add_representer(PosixPath, path_representer)
        yaml.add_representer(WindowsPath, path_representer)
        
        with open(config_path, "w") as f:
            yaml.dump(self.config.dict(), f, sort_keys=False, default_flow_style=False)
        self.manifest.log_output("run_config", config_path)

    def run_stage(self, name: str, func, *args, **kwargs):
        print(f"\n>>> Running Stage: {name}")
        self.manifest.log_stage(name, "started")
        try:
            start_time = time.time()
            result = func(self, *args, **kwargs)
            duration = time.time() - start_time
            self.manifest.log_stage(name, "completed", {"duration": duration})
            return result
        except Exception as e:
            self.manifest.log_stage(name, "failed", {"error": str(e)})
            raise e

import time # For time.time() in run_stage
