"""
Model Base Class - Abstract interface for all model families.

Ported from refusal_direction/pipeline/model_utils/model_base.py
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from tqdm import tqdm
import torch
from torch import Tensor
from jaxtyping import Float

from core.models.hooks import add_hooks


class ModelBase(ABC):
    """
    Model base class that provides a unified interface for different model families (Llama, Qwen, Gemma, etc.).

    This abstract base class defines the interface that all models must implement. It is used to:
    1. Unify structural differences across models (paths, naming, etc.)
    2. Provide a unified interface for text generation and activation intervention
    3. Simplify higher-level code so it does not need to know the concrete model type

    All concrete model classes (e.g. Llama3Model, QwenModel) must inherit from this class and implement all abstract methods.
    """
    def __init__(self, model_name_or_path: str, model_config=None):
        """
        Initialize the model base class.

        Args:
            model_name_or_path: Model path or name
            model_config: Optional ModelConfig object, used for multi-GPU and large-model configuration
        """
        # Basic model information
        self.model_name_or_path = model_name_or_path
        self.model_config = model_config  # Store the config for subclasses to use

        # Core model components (loaded by subclass implementations)
        self.model: AutoModelForCausalLM = self._load_model(model_name_or_path)
        self.tokenizer: AutoTokenizer = self._load_tokenizer(model_name_or_path)

        # Instruction-processing related attributes
        self.tokenize_instructions_fn = self._get_tokenize_instructions_fn()
        self.eoi_toks = self._get_eoi_toks()
        self.refusal_toks = self._get_refusal_toks()

        # Model structure access interfaces (used for activation intervention)
        self.model_block_modules = self._get_model_block_modules()
        self.model_attn_modules = self._get_attn_modules()
        self.model_mlp_modules = self._get_mlp_modules()

    @property
    def device(self):
        return getattr(self.model, "device", torch.device("cpu"))

    def del_model(self):
        """Delete the model to free memory."""
        if hasattr(self, 'model') and self.model is not None:
            del self.model

    # ========== Abstract methods: must be implemented by subclasses ==========

    @abstractmethod
    def _load_model(self, model_name_or_path: str) -> AutoModelForCausalLM:
        """Load the Transformers model."""
        pass

    @abstractmethod
    def _load_tokenizer(self, model_name_or_path: str) -> AutoTokenizer:
        """Load the tokenizer."""
        pass

    @abstractmethod
    def _get_tokenize_instructions_fn(self):
        """Get the instruction tokenization function."""
        pass

    @abstractmethod
    def _get_eoi_toks(self):
        """Get the End-of-Instruction tokens (instruction-end markers)."""
        pass

    @abstractmethod
    def _get_refusal_toks(self):
        """Get the refusal tokens."""
        pass

    @abstractmethod
    def _get_model_block_modules(self):
        """Get the list of Transformer blocks."""
        pass

    @abstractmethod
    def _get_attn_modules(self):
        """Get the list of attention modules."""
        pass

    @abstractmethod
    def _get_mlp_modules(self):
        """Get the list of MLP (feed-forward network) modules."""
        pass

    @abstractmethod
    def _get_o_proj_modules(self):
        """Get the list of attention output-projection modules."""
        pass

    @abstractmethod
    def format_instruction(self, instruction: str, output: str = None, system: str = None, include_trailing_whitespace: bool = True) -> str:
        """Format an instruction into a chat-template string."""
        pass

    @abstractmethod
    def get_head_data(self, data: List[Dict], selected_components: List[Dict], r: Tensor) -> List[Dict]:
        """
        Compute head data for all samples in batch, calculating Attention/RejectScore/Contribution.
        Results are stored in item['tensor'].
        """
        pass

    @abstractmethod
    def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
        """Get the weight orthogonalization function."""
        pass

    @abstractmethod
    def _get_act_add_mod_fn(self, direction: Float[Tensor, "d_model"], coeff: float, layer: int):
        """Get the activation-addition function (used for activation intervention)."""
        pass

    def generate_completions(self, dataset, fwd_pre_hooks=[], fwd_hooks=[], batch_size=8, max_new_tokens=64):
        """
        Generate text completions in batch, with support for activation intervention (via hooks).

        Args:
            dataset: List of dataset entries; each entry should contain 'instruction' and 'category' fields
            fwd_pre_hooks: List of forward pre-hooks
            fwd_hooks: List of forward hooks
            batch_size: Batch size
            max_new_tokens: Maximum number of tokens to generate

        Returns:
            List[Dict]: List of completion results
        """
        generation_config = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False)
        generation_config.pad_token_id = self.tokenizer.pad_token_id

        completions = []
        instructions = [x['instruction'] for x in dataset]
        categories = [x['category'] for x in dataset]

        for i in tqdm(range(0, len(dataset), batch_size)):
            tokenized_instructions = self.tokenize_instructions_fn(instructions=instructions[i:i + batch_size])

            with add_hooks(module_forward_pre_hooks=fwd_pre_hooks, module_forward_hooks=fwd_hooks):
                generation_toks = self.model.generate(
                    input_ids=tokenized_instructions.input_ids.to(self.model.device),
                    attention_mask=tokenized_instructions.attention_mask.to(self.model.device),
                    generation_config=generation_config,
                )

            generation_toks = generation_toks[:, tokenized_instructions.input_ids.shape[-1]:]

            for generation_idx, generation in enumerate(generation_toks):
                completions.append({
                    'category': categories[i + generation_idx],
                    'prompt': instructions[i + generation_idx],
                    'response': self.tokenizer.decode(generation, skip_special_tokens=True).strip()
                })

        return completions
