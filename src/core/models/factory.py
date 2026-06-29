"""
Model Factory - Construct model instances based on alias.

Ported from refusal_direction/pipeline/model_utils/model_factory.py
"""

from core.models.base import ModelBase

# Default Hugging Face Hub ids per alias. Override with an explicit local path via the
# experiment config's `model.path` (configs/*.yaml) to use a pre-downloaded checkpoint.
MODEL_ALIASES = {
    "llama-3-8b-it": "meta-llama/Meta-Llama-3-8B-Instruct",
    "llama-3-70b-it": "meta-llama/Meta-Llama-3-70B-Instruct",
    "qwen-7b-chat": "Qwen/Qwen-7B-Chat",
    "qwen-14b-chat": "Qwen/Qwen-14B-Chat",
    "qwen-72b-chat": "Qwen/Qwen-72B-Chat",
    "gemma-2-2b-it": "google/gemma-2-2b-it",
    "gemma-2-9b-it": "google/gemma-2-9b-it",
    "gemma-2-27b-it": "google/gemma-2-27b-it",
}


def construct_model_base(model_alias: str, model_config=None) -> ModelBase:
    """
    Construct a model base instance based on the model alias.
    
    Args:
        model_alias: Either a registered alias or a direct model path
        model_config: Optional ModelConfig object for multi-GPU and large model settings
        
    Returns:
        ModelBase: An instance of the appropriate model class
    """
    if model_config and hasattr(model_config, 'path') and model_config.path:
        model_path = str(model_config.path)
    else:
        model_path = MODEL_ALIASES.get(model_alias, model_alias)
    
    if 'qwen' in model_path.lower():
        from core.models.qwen import QwenModel
        return QwenModel(model_path, model_config=model_config)
    if 'llama-3' in model_path.lower():
        from core.models.llama3 import Llama3Model
        return Llama3Model(model_path, model_config=model_config)
    elif 'llama' in model_path.lower():
        from core.models.llama2 import Llama2Model
        return Llama2Model(model_path, model_config=model_config)
    elif 'mistral' in model_path.lower():
        from core.models.mistral import MistralModel
        return MistralModel(model_path, model_config=model_config)
    elif 'olmo' in model_path.lower() or 'olmo2' in model_path.lower():
        from core.models.olmo2 import OLMo2Model
        return OLMo2Model(model_path, model_config=model_config)
    elif 'gemma' in model_path.lower():
        from core.models.gemma import GemmaModel
        return GemmaModel(model_path, model_config=model_config) 
    elif 'yi' in model_path.lower():
        from core.models.yi import YiModel
        return YiModel(model_path, model_config=model_config)
    else:
        raise ValueError(f"Unknown model family: {model_path}")
