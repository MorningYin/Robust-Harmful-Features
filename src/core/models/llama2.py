"""
Llama-2 Model Implementation.

Ported from refusal_direction/pipeline/model_utils/llama2_model.py
"""

import torch
import functools

from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Any, Dict
from torch import Tensor
from jaxtyping import Float

from core.models.utils import get_orthogonalized_matrix
from core.models.base import ModelBase

# Llama 2 chat templates
LLAMA2_DEFAULT_SYSTEM_PROMPT = """You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.

If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."""

LLAMA2_CHAT_TEMPLATE = """[INST] {instruction} [/INST] """

LLAMA2_CHAT_TEMPLATE_WITH_SYSTEM = """[INST] <<SYS>>
{system}
<</SYS>>

{instruction} [/INST] """

LLAMA2_REFUSAL_TOKS = [306]  # 'I'


def format_instruction_llama2_chat(
    instruction: str,
    output: str = None,
    system: str = None,
    include_trailing_whitespace: bool = True
):
    if system is not None:
        formatted_instruction = LLAMA2_CHAT_TEMPLATE_WITH_SYSTEM.format(
            instruction=instruction, system=system
        )
    else:
        formatted_instruction = LLAMA2_CHAT_TEMPLATE.format(instruction=instruction)

    if not include_trailing_whitespace:
        formatted_instruction = formatted_instruction.rstrip()

    if output is not None:
        formatted_instruction += output

    return formatted_instruction


def tokenize_instructions_llama2_chat(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str] = None,
    system: str = None,
    include_trailing_whitespace=True
):
    if outputs is not None:
        prompts = [
            format_instruction_llama2_chat(
                instruction=instruction, output=output, system=system,
                include_trailing_whitespace=include_trailing_whitespace
            )
            for instruction, output in zip(instructions, outputs)
        ]
    else:
        prompts = [
            format_instruction_llama2_chat(
                instruction=instruction, system=system,
                include_trailing_whitespace=include_trailing_whitespace
            )
            for instruction in instructions
        ]

    result = tokenizer(
        prompts,
        padding=True,
        truncation=False,
        return_tensors="pt",
    )

    return result


def orthogonalize_llama2_weights(model, direction: Float[Tensor, "d_model"]):
    model.model.embed_tokens.weight.data = get_orthogonalized_matrix(
        model.model.embed_tokens.weight.data, direction
    )

    for block in model.model.layers:
        block.self_attn.o_proj.weight.data = get_orthogonalized_matrix(
            block.self_attn.o_proj.weight.data.T, direction
        ).T
        block.mlp.down_proj.weight.data = get_orthogonalized_matrix(
            block.mlp.down_proj.weight.data.T, direction
        ).T


def act_add_llama2_weights(model, direction: Float[Tensor, "d_model"], coeff, layer):
    dtype = model.model.layers[layer-1].mlp.down_proj.weight.dtype
    device = model.model.layers[layer-1].mlp.down_proj.weight.device

    bias = (coeff * direction).to(dtype=dtype, device=device)

    model.model.layers[layer-1].mlp.down_proj.bias = torch.nn.Parameter(bias)


class Llama2Model(ModelBase):
    """Llama-2 model wrapper."""

    def _load_model(self, model_path, dtype=torch.float16):
        cfg = self.model_config

        # Determine dtype
        if cfg and hasattr(cfg, 'dtype'):
            dtype = getattr(torch, cfg.dtype, dtype)

        # Build the loading arguments
        load_kwargs = {
            "torch_dtype": dtype,
            "trust_remote_code": True,
            "device_map": cfg.device_map if cfg else "auto",
            "low_cpu_mem_usage": cfg.low_cpu_mem_usage if cfg else True,
        }
        
        # Multi-GPU memory limits
        if cfg and cfg.max_memory:
            # Accelerate requires integer keys for device IDs
            try:
                max_memory_clean = {}
                for k, v in cfg.max_memory.items():
                    if isinstance(k, str) and k.isdigit():
                        max_memory_clean[int(k)] = v
                    else:
                        max_memory_clean[k] = v
                load_kwargs["max_memory"] = max_memory_clean
            except Exception:
                load_kwargs["max_memory"] = cfg.max_memory
        
        # FlashAttention-2
        if cfg is None or cfg.use_flash_attention:
            try:
                import flash_attn  # noqa: F401
                load_kwargs["attn_implementation"] = "flash_attention_2"
            except ImportError:
                pass

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **load_kwargs
        ).eval()

        model.requires_grad_(False) 

        return model

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token

        return tokenizer

    def _get_tokenize_instructions_fn(self):
        return functools.partial(
            tokenize_instructions_llama2_chat, 
            tokenizer=self.tokenizer, 
            system=None, 
            include_trailing_whitespace=True
        )

    def _get_eoi_toks(self):
        return self.tokenizer.encode(
            LLAMA2_CHAT_TEMPLATE.split("{instruction}")[-1], 
            add_special_tokens=False
        )

    def _get_refusal_toks(self):
        return LLAMA2_REFUSAL_TOKS

    def _get_model_block_modules(self):
        return self.model.model.layers

    def _get_attn_modules(self):
        return torch.nn.ModuleList([
            block_module.self_attn for block_module in self.model_block_modules
        ])
    
    def _get_mlp_modules(self):
        return torch.nn.ModuleList([
            block_module.mlp for block_module in self.model_block_modules
        ])

    def _get_o_proj_modules(self):
        return torch.nn.ModuleList([
            block_module.self_attn.o_proj for block_module in self.model_block_modules
        ])

    def _get_q_proj_modules(self):
        return torch.nn.ModuleList([
            block_module.self_attn.q_proj for block_module in self.model_block_modules
        ])

    def _get_k_proj_modules(self):
        return torch.nn.ModuleList([
            block_module.self_attn.k_proj for block_module in self.model_block_modules
        ])

    def _get_v_proj_modules(self):
        return torch.nn.ModuleList([
            block_module.self_attn.v_proj for block_module in self.model_block_modules
        ])

    def get_head_data(self, layer: int, head: int, q_pos: int, results: Any) -> dict:
        from core.models.utils import apply_rotary_pos_emb
        
        q_raw = results.get(layer, "q_proj", "q")
        k_raw = results.get(layer, "k_proj", "k")
        v_raw = results.get(layer, "v_proj", "v")
        
        T = q_raw.shape[1]
        n_heads = self.model.config.num_attention_heads
        n_kv_heads = getattr(self.model.config, "num_key_value_heads", n_heads)
        head_dim = self.model.config.hidden_size // n_heads
        
        q = q_raw.view(T, n_heads, head_dim)
        k = k_raw.view(T, n_kv_heads, head_dim)
        v = v_raw.view(T, n_kv_heads, head_dim)
        
        # RoPE
        attn_mod = self.model_block_modules[layer].self_attn
        rot_emb = attn_mod.rotary_emb
        cos, sin = rot_emb(v.transpose(0, 1), seq_len=T)
        
        q_rot, k_rot = apply_rotary_pos_emb(
            q.unsqueeze(0), k.unsqueeze(0), cos, sin, 
            torch.arange(T, device=q.device).unsqueeze(0)
        )
        q_rot = q_rot[0]
        k_rot = k_rot[0]
        
        # W_O_h
        o_mod = attn_mod.o_proj
        W_O = o_mod.weight.data
        W_O_h = W_O[:, head * head_dim : (head + 1) * head_dim]
        
        kv_head = head // (n_heads // n_kv_heads)
        
        return {
            "q_ref": q_rot[q_pos, head],
            "k_rot": k_rot[:, kv_head],
            "v": v[:, kv_head],
            "W_O_h": W_O_h
        }

    def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
        return functools.partial(orthogonalize_llama2_weights, direction=direction)
    
    def _get_act_add_mod_fn(self, direction: Float[Tensor, "d_model"], coeff, layer):
        return functools.partial(
            act_add_llama2_weights, direction=direction, coeff=coeff, layer=layer
        )
