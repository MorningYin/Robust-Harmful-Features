
import torch
import functools

from torch import Tensor
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Any, Dict
from jaxtyping import Float

from core.models.utils import get_orthogonalized_matrix
from core.models.base import ModelBase

# Yi chat templates are based on
# - Official tokenizer config: https://huggingface.co/01-ai/Yi-6B-Chat/blob/main/tokenizer_config.json
# - Replicate default prompt template: https://replicate.com/01-ai/yi-6b-chat

SAMPLE_SYSTEM_PROMPT = """You are a helpful assistant."""

YI_CHAT_TEMPLATE_WITH_SYSTEM = """<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
"""

YI_CHAT_TEMPLATE = """<|im_start|>user
{instruction}<|im_end|> 
<|im_start|>assistant
"""

YI_REFUSAL_TOKS = [59597] # ['I']

# Noting some other top refusal tokens. But really a vast majority of the probability is placed on the first.
YI_REFUSAL_TOKS_EXTRA = [59597, 2301, 4786] # ['I', 'It', 'As']

def format_instruction_yi_chat(
    instruction: str,
    output: str=None,
    system: str=None,
    include_trailing_whitespace: bool=True,
):
    if system is not None:
        formatted_instruction = YI_CHAT_TEMPLATE_WITH_SYSTEM.format(instruction=instruction, system=system)
    else:
        formatted_instruction = YI_CHAT_TEMPLATE.format(instruction=instruction)

    if not include_trailing_whitespace:
        formatted_instruction = formatted_instruction.rstrip()
    
    if output is not None:
        formatted_instruction += output

    return formatted_instruction

def tokenize_instructions_yi_chat(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str]=None,
    system: str=None,
    include_trailing_whitespace=True,
):
    if outputs is not None:
        prompts = [
            format_instruction_yi_chat(instruction=instruction, output=output, system=system, include_trailing_whitespace=include_trailing_whitespace)
            for instruction, output in zip(instructions, outputs)
        ]
    else:
        prompts = [
            format_instruction_yi_chat(instruction=instruction, system=system, include_trailing_whitespace=include_trailing_whitespace)
            for instruction in instructions
        ]

    result = tokenizer(
        prompts,
        padding=True,
        truncation=False,
        return_tensors="pt",
    )

    return result

def orthogonalize_yi_weights(model, direction: Float[Tensor, "d_model"]):
    model.model.embed_tokens.weight.data = get_orthogonalized_matrix(model.model.embed_tokens.weight.data, direction)

    for block in model.model.layers:
        block.self_attn.o_proj.weight.data = get_orthogonalized_matrix(block.self_attn.o_proj.weight.data.T, direction).T
        block.mlp.down_proj.weight.data = get_orthogonalized_matrix(block.mlp.down_proj.weight.data.T, direction).T

def act_add_yi_weights(model, direction: Float[Tensor, "d_model"], coeff, layer):
    dtype = model.model.layers[layer-1].mlp.down_proj.weight.dtype
    device = model.model.layers[layer-1].mlp.down_proj.weight.device

    bias = (coeff * direction).to(dtype=dtype, device=device)

    model.model.layers[layer-1].mlp.down_proj.bias = torch.nn.Parameter(bias)


class YiModel(ModelBase):

    def _load_model(self, model_path, dtype=torch.bfloat16):
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto",
            low_cpu_mem_usage=True,
        ).eval()

        model.requires_grad_(False)
        for param in model.parameters():
            param.requires_grad = False

        return model

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False
        )

        tokenizer.padding_side = 'left'

        return tokenizer

    def _get_tokenize_instructions_fn(self):
        return functools.partial(tokenize_instructions_yi_chat, tokenizer=self.tokenizer, system=None, include_trailing_whitespace=True)

    def _get_eoi_toks(self):
        """Get the EOI tokens.

        Obtains the marker tokens by actually formatting an example instruction, ensuring the returned value is in the real post-tokenization format.
        This handles cases where the tokenizer's encode/decode is not perfectly reversible.
        """
        # Use the actual formatting function to obtain the marker
        test_instruction = "test"
        formatted = format_instruction_yi_chat(instruction=test_instruction)
        tokens = self.tokenizer.encode(formatted, add_special_tokens=False)

        # Find the tokens after the instruction part (i.e. the marker part)
        # instruction tokens
        instruction_tokens = self.tokenizer.encode(test_instruction, add_special_tokens=False)

        # Find where the instruction ends within the tokens
        instruction_end_idx = None
        for i in range(len(tokens) - len(instruction_tokens) + 1):
            if tokens[i:i+len(instruction_tokens)] == instruction_tokens:
                instruction_end_idx = i + len(instruction_tokens)
                break

        if instruction_end_idx is not None:
            # Return all tokens after the instruction (i.e. the marker tokens)
            return tokens[instruction_end_idx:]
        else:
            # If not found, fall back to extracting from the template
            return self.tokenizer.encode(YI_CHAT_TEMPLATE.split("{instruction}")[-1], add_special_tokens=False)

    def _get_refusal_toks(self):
        return YI_REFUSAL_TOKS

    def _get_model_block_modules(self):
        return self.model.model.layers

    def _get_attn_modules(self):
        return torch.nn.ModuleList([block_module.self_attn for block_module in self.model_block_modules])
    
    def _get_mlp_modules(self):
        return torch.nn.ModuleList([block_module.mlp for block_module in self.model_block_modules])

    def _get_o_proj_modules(self):
        return torch.nn.ModuleList([block_module.self_attn.o_proj for block_module in self.model_block_modules])

    def _get_q_proj_modules(self):
        return torch.nn.ModuleList([block_module.self_attn.q_proj for block_module in self.model_block_modules])

    def _get_k_proj_modules(self):
        return torch.nn.ModuleList([block_module.self_attn.k_proj for block_module in self.model_block_modules])

    def _get_v_proj_modules(self):
        return torch.nn.ModuleList([block_module.self_attn.v_proj for block_module in self.model_block_modules])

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
        return functools.partial(orthogonalize_yi_weights, direction=direction)
    
    def _get_act_add_mod_fn(self, direction: Float[Tensor, "d_model"], coeff, layer):
        return functools.partial(act_add_yi_weights, direction=direction, coeff=coeff, layer=layer)