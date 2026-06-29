"""
Llama-3 Model Implementation.

Ported from refusal_direction/pipeline/model_utils/llama3_model.py
"""

import torch
import functools

from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Any, Dict, Set
from torch import Tensor
from jaxtyping import Float
from tqdm import tqdm

from core.functional.standardize import Standardizer, ComponentKey

from core.models.utils import get_orthogonalized_matrix
from core.models.base import ModelBase
from utils.runner_util import MinimalHookRunner
from core.functional.aggregate import compute_topm_scores

# Llama 3 chat templates
LLAMA3_CHAT_TEMPLATE = """<|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

LLAMA3_CHAT_TEMPLATE_WITH_SYSTEM = """<|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

LLAMA3_REFUSAL_TOKS = [40]  # 'I'


def format_instruction_llama3_chat(
    instruction: str,
    output: str = None,
    system: str = None,
    include_trailing_whitespace: bool = True
):
    if system is not None:
        formatted_instruction = LLAMA3_CHAT_TEMPLATE_WITH_SYSTEM.format(
            instruction=instruction, system_prompt=system
        )
    else:
        formatted_instruction = LLAMA3_CHAT_TEMPLATE.format(instruction=instruction)

    if not include_trailing_whitespace:
        formatted_instruction = formatted_instruction.rstrip()

    if output is not None:
        formatted_instruction += output

    return formatted_instruction


def tokenize_instructions_llama3_chat(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str] = None,
    system: str = None,
    include_trailing_whitespace=True
):
    if outputs is not None:
        prompts = [
            format_instruction_llama3_chat(
                instruction=instruction, output=output, system=system,
                include_trailing_whitespace=include_trailing_whitespace
            )
            for instruction, output in zip(instructions, outputs)
        ]
    else:
        prompts = [
            format_instruction_llama3_chat(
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


def orthogonalize_llama3_weights(model, direction: Float[Tensor, "d_model"]):
    direction = direction.to(model.model.embed_tokens.weight.device)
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


def act_add_llama3_weights(model, direction: Float[Tensor, "d_model"], coeff, layer):
    dtype = model.model.layers[layer-1].mlp.down_proj.weight.dtype
    device = model.model.layers[layer-1].mlp.down_proj.weight.device

    bias = (coeff * direction).to(dtype=dtype, device=device)

    model.model.layers[layer-1].mlp.down_proj.bias = torch.nn.Parameter(bias)


class Llama3Model(ModelBase):
    """Llama-3 model wrapper."""

    def _load_model(self, model_path, dtype=torch.bfloat16):
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            device_map="auto",
        ).eval()

        model.requires_grad_(False) 

        return model

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token

        return tokenizer

    def format_instruction(self, instruction: str, output: str = None, system: str = None, include_trailing_whitespace: bool = True) -> str:
        return format_instruction_llama3_chat(
            instruction=instruction, output=output, system=system, include_trailing_whitespace=include_trailing_whitespace
        )

    def _get_tokenize_instructions_fn(self):
        return functools.partial(
            tokenize_instructions_llama3_chat, 
            tokenizer=self.tokenizer, 
            system=None, 
            include_trailing_whitespace=True
        )

    def _get_eoi_toks(self):
        return self.tokenizer.encode(
            LLAMA3_CHAT_TEMPLATE.split("{instruction}")[-1], 
            add_special_tokens=False
        )

    def _get_refusal_toks(self):
        return LLAMA3_REFUSAL_TOKS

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


    def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
        return functools.partial(orthogonalize_llama3_weights, direction=direction)
    
    def _get_act_add_mod_fn(self, direction: Float[Tensor, "d_model"], coeff, layer):
        return functools.partial(
            act_add_llama3_weights, direction=direction, coeff=coeff, layer=layer
        )

    def get_head_data(self, data: List[dict], r: Tensor, standardizer: Standardizer, m_cap: int = 0, subset=None) -> List[dict]:
        """
        Memory-optimized Llama-3 version with batch-wise processing and selective layer hooking.
        """
        if subset is None:
            subset = set(standardizer.means.keys())
        else:
            subset = set(subset)

        # 1. Identify active layers for hooking
        o_proj_layers = sorted(list(set(k[1] for k in subset if k[0] == "o_proj")))
        all_subset_layers = sorted(list(set(k[1] for k in subset)))
        
        # 2. Get model constants
        n_heads = self.model.config.num_attention_heads
        n_kv_heads = getattr(self.model.config, "num_key_value_heads", n_heads)
        head_dim = self.model.config.hidden_size // n_heads
        kv_group = n_heads // n_kv_heads
        
        o_proj_keys = sorted([k for k in subset if k[0] == "o_proj"])
        m = len(o_proj_keys)
        
        # 3. Pre-calculate EOI positions for ALL samples
        eoi_ids = self._get_eoi_toks()
        eoi_len = len(eoi_ids)
        print(f"Pre-calculating EOI positions for {len(data)} samples...")
        for item in data:
            formatted = self.format_instruction(item["instruction"])
            input_ids_i = self.tokenizer.encode(formatted, add_special_tokens=True)
            T_orig = len(input_ids_i)  # Original unpadded length
            eoi_start = None
            for t in range(T_orig - eoi_len, -1, -1):
                if input_ids_i[t : t + eoi_len] == eoi_ids:
                    eoi_start = t
                    break
            if eoi_start is None:
                raise RuntimeError("EOI sequence not found.")
            item["eoi_start"] = eoi_start
            item["input_ids_local"] = input_ids_i
            item["T_orig"] = T_orig  # Store original length for padding offset calculation

        # 4. Group metadata by layer for contribution calculation
        from collections import defaultdict
        layer_info = defaultdict(lambda: defaultdict(dict))
        for j, k in enumerate(o_proj_keys):
            _, layer, eoi_k, head = k
            group = layer_info[layer][eoi_k]
            if 'heads' not in group:
                group.update({'heads': [], 'comp_indices': [], 'means': [], 'stds': [], 'epss': []})
            group['heads'].append(head)
            group['comp_indices'].append(j)
            group['means'].append(standardizer.means[k])
            group['stds'].append(standardizer.stds[k])
            group['epss'].append(standardizer.eps)

        # Prepare layer weights once (keep on GPU)
        for layer, eoi_k_groups in layer_info.items():
            attn_mod = self.model.model.layers[layer].self_attn
            W_O = attn_mod.o_proj.weight
            comp_device = W_O.device
            for eoi_k, g in eoi_k_groups.items():
                g['means'] = torch.tensor(g['means'], device=comp_device, dtype=W_O.dtype)
                g['stds']  = torch.tensor(g['stds'],  device=comp_device, dtype=W_O.dtype)
                g['epss']  = torch.tensor(g['epss'],  device=comp_device, dtype=W_O.dtype)
                g['kv_heads'] = [h // kv_group for h in g['heads']]
                g['W_O_h_all'] = torch.stack([W_O[:, h*head_dim : (h+1)*head_dim] for h in g['heads']])

        # 5. Batch-wise Forward and Computation
        runner = MinimalHookRunner(self)
        runner._module_type_map["q_proj"] = list(self._get_q_proj_modules())
        runner._module_type_map["k_proj"] = list(self._get_k_proj_modules())
        runner._module_type_map["v_proj"] = list(self._get_v_proj_modules())
        
        from core.functional.projections import read_eoi_projection_unified
        direction_gpu = r.to(device=self.model.device, dtype=self.model.dtype)
        
        batch_size = 8
        print(f"Analyzing {len(data)} samples in batches of {batch_size}...")
        
        for batch_start in tqdm(range(0, len(data), batch_size), desc="Token contributions (batch)"):
            batch_end = min(batch_start + batch_size, len(data))
            batch_items = data[batch_start:batch_end]
            
            # 5.1 Register readers for this batch
            runner.results.clear()
            # Only book needed layers for large activation maps
            runner.add_reader(module_type="q_proj", layers=o_proj_layers, fn=lambda ctx, i, o: ctx.save("q", o))
            runner.add_reader(module_type="k_proj", layers=o_proj_layers, fn=lambda ctx, i, o: ctx.save("k", o))
            runner.add_reader(module_type="v_proj", layers=o_proj_layers, fn=lambda ctx, i, o: ctx.save("v", o))
            
            # Register scalar readers (all subset layers)
            runner.set_state(direction=direction_gpu, eoi_token_ids=eoi_ids, n_heads=n_heads)
            for module_type in ["o_proj", "mlp"]:
                runner.add_reader(module_type=module_type, layers=all_subset_layers, fn=read_eoi_projection_unified)
            
            # 5.2 Forward
            try:
                runner.forward(instructions=[it["instruction"] for it in batch_items], batch_size=batch_size, show_progress=False)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception as e:
                print(f"ERROR in batch forward: {e}"); raise

            # 5.3 Batch Z-score calculation
            batch_proj_data = {}
            for (layer, module_type, name), tensor_list in runner.results._buf.items():
                if not (name.startswith("eoi") and name.endswith("_proj")): continue
                name_body = name[3:-5]
                if "_head" in name_body:
                    parts = name_body.split("_head")
                    key = (module_type, layer, int(parts[0]), int(parts[1]))
                else:
                    key = (module_type, layer, int(name_body))
                if key in subset:
                    batch_proj_data[key] = torch.cat(tensor_list, dim=0).view(-1).float().cpu().numpy()

            std_proj_batch = standardizer.transform(batch_proj_data)
            z_scores_batch = compute_topm_scores(std_proj_batch, subset, m_cap=m_cap)
            
            # 5.4 Compute Token Contributions for samples in this batch
            for idx_in_batch, item in enumerate(batch_items):
                item["z"] = float(z_scores_batch[idx_in_batch]) if idx_in_batch < len(z_scores_batch) else 0.0
                item['key_to_s'] = {k: v[idx_in_batch] for k, v in std_proj_batch.items() if idx_in_batch < len(v)}
                
                clean_indices_orig = item["clean_indices"]  # Indices in original (unpadded) sequence
                eoi_start_orig = item["eoi_start"]  # EOI position in original sequence
                T_orig = item["T_orig"]  # Original sequence length
                T_focus = len(clean_indices_orig)
                out = torch.zeros(3, T_focus, m, dtype=torch.float32)
                
                for layer, eoi_k_groups in layer_info.items():
                    # Get q/k/v for this sample
                    q_raw = runner.results.get_by_sample_index(layer, "q_proj", "q", idx_in_batch)
                    k_raw = runner.results.get_by_sample_index(layer, "k_proj", "k", idx_in_batch)
                    v_raw = runner.results.get_by_sample_index(layer, "v_proj", "v", idx_in_batch)
                    
                    T_padded = q_raw.shape[1]  # Padded batch length
                    # Calculate left-padding offset (tokenizer uses left padding)
                    pad_offset = T_padded - T_orig
                    
                    # Adjust indices for left-padding
                    clean_indices = [idx + pad_offset for idx in clean_indices_orig]
                    eoi_start = eoi_start_orig + pad_offset
                    
                    q_input = q_raw.view(1, T_padded, n_heads, head_dim)
                    k_input = k_raw.view(1, T_padded, n_kv_heads, head_dim)
                    v_input = v_raw.view(1, T_padded, n_kv_heads, head_dim)

                    # Apply RoPE
                    attn_mod = self.model.model.layers[layer].self_attn
                    pos_ids = torch.arange(T_padded, device=q_input.device).unsqueeze(0)
                    try:
                        cos, sin = attn_mod.rotary_emb(v_input, pos_ids)
                    except Exception:
                        cos, sin = self.model.model.rotary_emb(v_input, pos_ids)

                    try:
                        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as hf_apply_rope
                        q_ = q_input.permute(0, 2, 1, 3); k_ = k_input.permute(0, 2, 1, 3)
                        q_rot, k_rot = hf_apply_rope(q_, k_, cos, sin, pos_ids)
                        q_input = q_rot.permute(0, 2, 1, 3); k_input = k_rot.permute(0, 2, 1, 3)
                    except Exception:
                        from core.models.utils import apply_rotary_pos_emb as local_apply_rope
                        q_input, k_input = local_apply_rope(q_input, k_input, cos.squeeze(0), sin.squeeze(0), pos_ids)

                    comp_device = attn_mod.o_proj.weight.device
                    for eoi_k, g in eoi_k_groups.items():
                        q_pos_eff = min(eoi_start + eoi_k, T_padded - 1)
                        heads = g['heads']
                        
                        q_targets = q_input[0, q_pos_eff, heads, :].to(comp_device)
                        k_visible = k_input[0, clean_indices, :, :].to(comp_device)
                        k_visible = k_visible[:, g['kv_heads'], :] # [S, H, D]
                        
                        import math
                        logits = torch.einsum("shd,hd->hs", k_visible, q_targets) / math.sqrt(head_dim)
                        attn_all = torch.softmax(logits, dim=1) # [H, S]
                        
                        v_sub = v_input[0, clean_indices, :, :].to(comp_device)
                        v_need = v_sub[:, g['kv_heads'], :].permute(1, 0, 2) # [H, S, D]
                        
                        w = torch.einsum("hmd,m->hd", g['W_O_h_all'], direction_gpu.to(v_need.dtype))
                        scores_raw = torch.einsum("hnd,hd->hn", v_need, w)
                        scores_norm = (scores_raw - g['means'].unsqueeze(1)) / (g['stds'].unsqueeze(1) + g['epss'].unsqueeze(1))
                        
                        for idx_in_group, comp_j in enumerate(g['comp_indices']):
                            att_val = attn_all[idx_in_group].detach().float().cpu()
                            rej_val = scores_norm[idx_in_group].detach().float().cpu()
                            out[0, :, comp_j] = att_val
                            out[1, :, comp_j] = rej_val
                            out[2, :, comp_j] = att_val * rej_val
                            
                item["tensor"] = out

            # 5.5 Cleanup for next batch
            runner.results.clear()
            torch.cuda.empty_cache()

        return data
