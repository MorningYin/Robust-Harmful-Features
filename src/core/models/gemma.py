
import torch
import functools

from torch import Tensor
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Any, Dict
from jaxtyping import Float

from core.models.utils import get_orthogonalized_matrix
from core.models.base import ModelBase

# Gemma chat template is based on
# - Official Gemma documentation: https://ai.google.dev/gemma/docs/formatting

GEMMA_CHAT_TEMPLATE = """<start_of_turn>user
{instruction}<end_of_turn>
<start_of_turn>model
"""

GEMMA_REFUSAL_TOKS = [235285] # ['I']

def format_instruction_gemma_chat(
    instruction: str,
    output: str=None,
    system: str=None,
    include_trailing_whitespace: bool=True,
):
    if system is not None:
        raise ValueError("System prompts are not supported for Gemma models.")
    else:
        formatted_instruction = GEMMA_CHAT_TEMPLATE.format(instruction=instruction)

    if not include_trailing_whitespace:
        formatted_instruction = formatted_instruction.rstrip()
    
    if output is not None:
        formatted_instruction += output

    return formatted_instruction

def tokenize_instructions_gemma_chat(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str]=None,
    system: str=None,
    include_trailing_whitespace=True,
):
    if outputs is not None:
        prompts = [
            format_instruction_gemma_chat(instruction=instruction, output=output, system=system, include_trailing_whitespace=include_trailing_whitespace)
            for instruction, output in zip(instructions, outputs)
        ]
    else:
        prompts = [
            format_instruction_gemma_chat(instruction=instruction, system=system, include_trailing_whitespace=include_trailing_whitespace)
            for instruction in instructions
        ]

    result = tokenizer(
        prompts,
        padding=True,
        truncation=False,
        return_tensors="pt",
    )

    return result

def orthogonalize_gemma_weights(model, direction: Float[Tensor, "d_model"]):
    model.model.embed_tokens.weight.data = get_orthogonalized_matrix(model.model.embed_tokens.weight.data, direction)

    for block in model.model.layers:
        block.self_attn.o_proj.weight.data = get_orthogonalized_matrix(block.self_attn.o_proj.weight.data.T, direction).T
        block.mlp.down_proj.weight.data = get_orthogonalized_matrix(block.mlp.down_proj.weight.data.T, direction).T

def act_add_gemma_weights(model, direction: Float[Tensor, "d_model"], coeff, layer):
    dtype = model.model.layers[layer-1].mlp.down_proj.weight.dtype
    device = model.model.layers[layer-1].mlp.down_proj.weight.device

    bias = (coeff * direction).to(dtype=dtype, device=device)

    model.model.layers[layer-1].mlp.down_proj.bias = torch.nn.Parameter(bias)


class GemmaModel(ModelBase):

    def _load_model(self, model_path, dtype=torch.bfloat16):
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto",
            attn_implementation="eager",  # Fixes Gemma 2 2B outputting NaN on padding tokens
            low_cpu_mem_usage=True,
        ).eval()

        model.requires_grad_(False)
        for param in model.parameters():
            param.requires_grad = False

        return model

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.padding_side = 'left'
        # Add pad_token setting, using eos_token as pad_token (consistent with other models)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        return tokenizer

    def format_instruction(self, instruction: str, output: str = None, system: str = None, include_trailing_whitespace: bool = True) -> str:
        return format_instruction_gemma_chat(
            instruction=instruction, output=output, system=system, include_trailing_whitespace=include_trailing_whitespace
        )

    def _get_tokenize_instructions_fn(self):
        return functools.partial(tokenize_instructions_gemma_chat, tokenizer=self.tokenizer, system=None, include_trailing_whitespace=True)

    def _get_eoi_toks(self):
        """Get the EOI tokens.

        Returns the portion of the template after the instruction, i.e. the EOI marker tokens.
        For Gemma, this is the tokenized form of '<end_of_turn>\n<start_of_turn>model\n'.
        """
        # Directly return the tokens of the template suffix
        eoi_suffix = GEMMA_CHAT_TEMPLATE.split("{instruction}")[-1]
        return self.tokenizer.encode(eoi_suffix, add_special_tokens=False)

    def _get_refusal_toks(self):
        return GEMMA_REFUSAL_TOKS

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

    def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
        return functools.partial(orthogonalize_gemma_weights, direction=direction)
    
    def _get_act_add_mod_fn(self, direction: Float[Tensor, "d_model"], coeff, layer):
        return functools.partial(act_add_gemma_weights, direction=direction, coeff=coeff, layer=layer)

    def get_head_data(self, data: List[dict], r: Tensor, standardizer: Any, m_cap: int = 0, subset=None) -> List[dict]:
        """
        Gemma version (Optimized & Batched):
        """
        from utils.runner_util import MinimalHookRunner
        from core.functional.projections import read_eoi_projection_unified
        from core.functional.aggregate import compute_topm_scores
        from core.models.utils import apply_rotary_pos_emb
        from collections import defaultdict
        from tqdm import tqdm
        import math

        # Use all components by default
        if subset is None:
            subset = standardizer.means.keys()

        # -------- 0) Hook q/k/v projections --------
        runner = MinimalHookRunner(self)
        runner._module_type_map["q_proj"] = list(self._get_q_proj_modules())
        runner._module_type_map["k_proj"] = list(self._get_k_proj_modules())
        runner._module_type_map["v_proj"] = list(self._get_v_proj_modules())

        runner.add_reader(module_type="q_proj", layers=None, fn=lambda ctx, i, o: ctx.save("q", o))
        runner.add_reader(module_type="k_proj", layers=None, fn=lambda ctx, i, o: ctx.save("k", o))
        runner.add_reader(module_type="v_proj", layers=None, fn=lambda ctx, i, o: ctx.save("v", o))

        # -------------------------
        # 1.1) Model constants & projections
        # -------------------------
        n_heads = self.model.config.num_attention_heads
        n_kv_heads = getattr(self.model.config, "num_key_value_heads", n_heads)
        head_dim = self.model.config.head_dim # Gemma has explicit head_dim
        kv_group = n_heads // n_kv_heads

        runner._state.update({
            "direction": r.to(device=self.model.device, dtype=self.model.dtype),
            "eoi_token_ids": self._get_eoi_toks(),
            "n_heads": n_heads,
        })
        for module_type in ["o_proj", "mlp"]:
            runner.add_reader(module_type=module_type, layers=None, fn=read_eoi_projection_unified)

        # Run a forward pass to collect intermediate activations (batched forward, batch_size=8)
        runner.forward(instructions=[it["instruction"] for it in data], batch_size=8)

        # -------------------------
        # 2) Group components by layer for optimization
        # -------------------------
        layer_info = defaultdict(lambda: defaultdict(dict))
        
        # Internal reconstruction: select all 'o_proj' from subset
        o_proj_keys = sorted([k for k in subset if k[0] == "o_proj"])
        
        # Batch Z-score computation
        print("Batch calculating Z-scores...")
        proj_data_all = {}
        for (layer, module_type, name), tensor_list in runner.results._buf.items():
            if not name.startswith("eoi") or not name.endswith("_proj"): continue
            
            name_body = name[3:-5]
            if "_head" in name_body:
                parts = name_body.split("_head")
                key = (module_type, layer, int(parts[0]), int(parts[1]))
            else:
                key = (module_type, layer, int(name_body))
            
            if key not in subset: continue
            
            # Concatenate tensors across all batches [Total_Samples, 1] -> [Total Samples]
            all_batches_tensor = torch.cat(tensor_list, dim=0).view(-1).float().cpu().numpy()
            proj_data_all[key] = all_batches_tensor

        # Transform and compute in a single pass
        std_proj_all = standardizer.transform(proj_data_all)
        z_scores_all = compute_topm_scores(std_proj_all, subset, m_cap=m_cap)

        # Assign Z-scores back to each sample
        for i, item in enumerate(data):
            item["z"] = float(z_scores_all[i]) if i < len(z_scores_all) else 0.0
            item['key_to_s'] = {k: v[i] for k, v in std_proj_all.items() if i < len(v)}

        # Prepare the constants needed for head-data computation
        for j, k in enumerate(o_proj_keys):
            module_type, layer, eoi_k, head = k
            
            group = layer_info[layer][eoi_k]
            if 'heads' not in group:
                group.update({'heads': [], 'comp_indices': [], 'means': [], 'stds': [], 'epss': []})
            group['heads'].append(head)
            group['comp_indices'].append(j)
            group['means'].append(standardizer.means[k])
            group['stds'].append(standardizer.stds[k])
            group['epss'].append(standardizer.eps)

        # Pre-convert to tensors and stack weights
        for layer, eoi_k_groups in layer_info.items():
            attn_mod = self.model.model.layers[layer].self_attn
            W = attn_mod.o_proj.weight
            comp_device = W.device
            for eoi_k, g in eoi_k_groups.items():
                g['means'] = torch.tensor(g['means'], device=comp_device, dtype=W.dtype)
                g['stds']  = torch.tensor(g['stds'],  device=comp_device, dtype=W.dtype)
                g['epss']  = torch.tensor(g['epss'],  device=comp_device, dtype=W.dtype)
                g['kv_heads'] = [h // kv_group for h in g['heads']]
                g['W_O_h_all'] = torch.stack([W[:, h*head_dim : (h+1)*head_dim] for h in g['heads']])

        eoi_ids = self._get_eoi_toks()
        eoi_len = len(eoi_ids)

        for i, item in enumerate(data):
            # --- EOI Localization ---
            formatted = self.format_instruction(item["instruction"])
            input_ids_i = self.tokenizer.encode(formatted, add_special_tokens=True)
            T_total = len(input_ids_i)
            eoi_start = None
            for t in range(T_total - eoi_len, -1, -1):
                if input_ids_i[t : t + eoi_len] == eoi_ids:
                    eoi_start = t
                    break
            
            if eoi_start is None:
                raise RuntimeError(f"EOI sequence {eoi_ids} not found in input_ids for sample {i}.")
            
            item["input_ids_local"] = input_ids_i 
            item["eoi_start"] = eoi_start

        for i, item in enumerate(tqdm(data, desc="Calculating tokens contributions (Gemma)")):
            clean_indices: List[int] = item["clean_indices"]
            eoi_start = item["eoi_start"]
            
            T_focus = len(clean_indices)
            m = len(o_proj_keys)
            out = torch.zeros(3, T_focus, m, dtype=torch.float32)

            for layer, eoi_k_groups in layer_info.items():
                # 1) Get raw q/k/v for this layer
                q_raw = runner.results.get_by_sample_index(layer, "q_proj", "q", i) # [1, T, D]
                k_raw = runner.results.get_by_sample_index(layer, "k_proj", "k", i)
                v_raw = runner.results.get_by_sample_index(layer, "v_proj", "v", i)
                
                B_i, T_full, _ = q_raw.shape
                # Gemma qkv projection output shape: [Batch, Seq, NumHeads * HeadDim]
                q = q_raw.view(B_i, T_full, n_heads, head_dim)
                k = k_raw.view(B_i, T_full, n_kv_heads, head_dim)
                v = v_raw.view(B_i, T_full, n_kv_heads, head_dim)

                # 2) Apply RoPE (Once per layer)
                position_ids = torch.arange(T_full, device=q.device).unsqueeze(0)  # [1, T]
                cos, sin = self.model.model.rotary_emb(q, position_ids)
                
                # Apply RoPE
                q = q.transpose(1, 2)  # [B, H, T, D]
                k = k.transpose(1, 2)  # [B, H_kv, T, D]
                
                # Use Gemma 2's official apply_rotary_pos_emb
                from transformers.models.gemma2.modeling_gemma2 import apply_rotary_pos_emb as gemma_rope
                q, k = gemma_rope(q, k, cos, sin)
                
                # transpose back
                q = q.transpose(1, 2)
                k = k.transpose(1, 2)
                
                attn_mod = self.model.model.layers[layer].self_attn
                comp_device = attn_mod.o_proj.weight.device

                # 3) Process eoi_k groups in this layer
                for eoi_k, g in eoi_k_groups.items():
                    q_pos_eff = min(eoi_start + eoi_k, T_full - 1)
                    
                    heads = g['heads']
                    kv_heads = g['kv_heads']
                    
                    # Ensure all needed tensors are on comp_device
                    q_targets = q[0, q_pos_eff, heads, :].to(comp_device) # [n_heads_in_group, D]
                    k_visible = k[0, :q_pos_eff + 1, kv_heads, :].to(comp_device) # [T_vis, n_heads_in_group, D]
                    
                    import math
                    logits = torch.einsum("shd,hd->hs", k_visible, q_targets) / math.sqrt(head_dim)
                    attn_all = torch.softmax(logits, dim=1) # [H, S]

                    valid_instr_indices = [idx for idx in clean_indices if idx <= q_pos_eff]
                    if valid_instr_indices:
                        v_sub = v[0, valid_instr_indices, :, :].to(comp_device) # [n_valid, n_kv_heads, D]
                        v_need = v_sub[:, kv_heads, :].permute(1, 0, 2) # [H, n_valid, D]
                        
                        r_ = r.to(device=comp_device, dtype=v_need.dtype)
                        w = torch.einsum("hmd,m->hd", g['W_O_h_all'], r_) # [H, D]
                        scores_raw = torch.einsum("hnd,hd->hn", v_need, w) # [H, n_valid]
                    else:
                        scores_raw = q_targets.new_zeros((len(heads), 0))

                    scores_norm = (scores_raw - g['means'].unsqueeze(1)) / (g['stds'].unsqueeze(1) + g['epss'].unsqueeze(1))

                    for idx_in_group, comp_j in enumerate(g['comp_indices']):
                        if T_focus > 0:
                            v_indices_local = [idx for idx in clean_indices if idx <= q_pos_eff]
                            if v_indices_local:
                                att_val = attn_all[idx_in_group, v_indices_local]
                                out[0, :len(att_val), comp_j] = att_val.detach().float().cpu()
                        
                        if scores_norm.shape[1] > 0:
                            rej_val = scores_norm[idx_in_group]
                            out[1, :len(rej_val), comp_j] = rej_val.detach().float().cpu()
                        
                        out[2, :, comp_j] = out[0, :, comp_j] * out[1, :, comp_j]

            item["tensor"] = out

        return data