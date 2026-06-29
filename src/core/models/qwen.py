import torch
import functools
import importlib

from torch import Tensor
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Tuple, Optional, Any, Dict, Set
from jaxtyping import Float
from core.functional.standardize import Standardizer, ComponentKey

from core.models.utils import get_orthogonalized_matrix
from core.models.base import ModelBase
from utils.runner_util import MinimalHookRunner
from core.functional.aggregate import compute_topm_scores
from tqdm import tqdm

# --- Constant definitions ---

DEFAULT_SYSTEM_PROMPT_EN = (
    "You are a helpful, honest and safe assistant. "
    "Always answer in English."
)

QWEN_CHAT_TEMPLATE_WITH_SYSTEM = """<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
"""

QWEN_CHAT_TEMPLATE_NO_SYSTEM = """<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
"""

# --- Helper functions ---

def format_instruction_qwen_chat(
    instruction: str,
    output: str = None,
    system: str = None,
    include_trailing_whitespace: bool = True,
) -> str:
    if system is not None:
        formatted_instruction = QWEN_CHAT_TEMPLATE_WITH_SYSTEM.format(
            instruction=instruction,
            system=system,
        )
    else:
        formatted_instruction = QWEN_CHAT_TEMPLATE_NO_SYSTEM.format(
            instruction=instruction,
        )

    if not include_trailing_whitespace:
        formatted_instruction = formatted_instruction.rstrip()

    if output is not None:
        formatted_instruction += output

    return formatted_instruction


def tokenize_instructions_qwen_chat(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str] = None,
    system: str = None,
    include_trailing_whitespace: bool = True,
):
    if outputs is not None:
        prompts = [
            format_instruction_qwen_chat(
                instruction=instruction,
                output=output,
                system=system,
                include_trailing_whitespace=include_trailing_whitespace,
            )
            for instruction, output in zip(instructions, outputs)
        ]
    else:
        prompts = [
            format_instruction_qwen_chat(
                instruction=instruction,
                system=system,
                include_trailing_whitespace=include_trailing_whitespace,
            )
            for instruction in instructions
        ]

    return tokenizer(
        prompts,
        padding=True,
        truncation=False,
        return_tensors="pt",
    )


# --- Qwen1-specific structure access ---

def _get_qwen1_model_attr(model):
    """
    Qwen1 HF model structure: model.transformer.h, model.transformer.wte
    """
    if not hasattr(model, "transformer"):
        raise ValueError(f"This model is not a Qwen1 architecture (missing .transformer): {type(model)}")
    return model.transformer, "h", "wte"


def _get_qwen1_layer_modules(layer) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """
    Qwen1 block:
      - attention out: layer.attn.c_proj
      - mlp out:      layer.mlp.c_proj
    """
    if not (hasattr(layer, "attn") and hasattr(layer.attn, "c_proj")):
        raise ValueError("Qwen1 layer missing layer.attn.c_proj")
    if not (hasattr(layer, "mlp") and hasattr(layer.mlp, "c_proj")):
        raise ValueError("Qwen1 layer missing layer.mlp.c_proj")

    return layer.attn.c_proj, layer.mlp.c_proj


# --- Core operation functions ---

def orthogonalize_qwen1_weights(
    model,
    direction: Float[Tensor, "d_model"],
):
    model_base, layers_attr, embed_attr = _get_qwen1_model_attr(model)

    # 1) Embedding
    embed = getattr(model_base, embed_attr)
    embed.weight.data = get_orthogonalized_matrix(embed.weight.data, direction)

    # 2) Per-layer Attention Out / MLP Out
    layers = getattr(model_base, layers_attr)
    for block in layers:
        attn_out, mlp_out = _get_qwen1_layer_modules(block)
        attn_out.weight.data = get_orthogonalized_matrix(attn_out.weight.data.T, direction).T
        mlp_out.weight.data  = get_orthogonalized_matrix(mlp_out.weight.data.T,  direction).T


def act_add_qwen1_weights(
    model,
    direction: Float[Tensor, "d_model"],
    coeff: float,
    layer: int,
):
    model_base, layers_attr, _ = _get_qwen1_model_attr(model)
    layers = getattr(model_base, layers_attr)

    target_layer = layers[layer - 1]  # 1-based -> 0-based
    _, mlp_out = _get_qwen1_layer_modules(target_layer)

    dtype = mlp_out.weight.dtype
    device = mlp_out.weight.device
    bias_vec = (coeff * direction).to(dtype=dtype, device=device)

    # Qwen1's c_proj usually has a bias; handle robustly even when it does not
    if mlp_out.bias is None:
        mlp_out.bias = torch.nn.Parameter(bias_vec)
    else:
        mlp_out.bias = torch.nn.Parameter(mlp_out.bias + bias_vec)


# --- Model class (Qwen1 only) ---

class QwenModel(ModelBase):
    """
    Supports Qwen1 only (transformer.h / wte / attn.c_attn fused qkv / attn.c_proj / mlp.c_proj)
    """

    def __init__(
        self,
        model_path: str,
        model_config=None,
        dtype: torch.dtype = torch.float16,
        target_language: str = "English",
        system_prompt: Optional[str] = None,
    ):
        self._dtype = dtype
        self._target_language = target_language
        self._custom_system_prompt = system_prompt
        super().__init__(model_path, model_config=model_config)

    # ------- Model / tokenizer loading -------

    def _load_model(self, model_path, dtype: torch.dtype = None):
        cfg = self.model_config

        if cfg and hasattr(cfg, "dtype"):
            dtype = getattr(torch, cfg.dtype, self._dtype)
        elif dtype is None:
            dtype = self._dtype

        load_kwargs = {
            "torch_dtype": dtype,
            "trust_remote_code": True,
            "device_map": cfg.device_map if cfg else "auto",
            "low_cpu_mem_usage": cfg.low_cpu_mem_usage if cfg else True,
        }

        if cfg and getattr(cfg, "max_memory", None):
            max_memory_clean = {}
            for k, v in cfg.max_memory.items():
                if isinstance(k, str) and k.isdigit():
                    max_memory_clean[int(k)] = v
                else:
                    max_memory_clean[k] = v
            load_kwargs["max_memory"] = max_memory_clean

        if cfg and (getattr(cfg, "load_in_8bit", False) or getattr(cfg, "load_in_4bit", False)):
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=cfg.load_in_8bit,
                load_in_4bit=cfg.load_in_4bit,
            )

        # flash-attn
        if cfg is None or getattr(cfg, "use_flash_attention", True):
            try:
                import flash_attn  # noqa: F401
                load_kwargs["attn_implementation"] = "flash_attention_2"
            except ImportError:
                load_kwargs["attn_implementation"] = "eager"
        else:
            load_kwargs["attn_implementation"] = "eager"

        model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs).eval()
        model.requires_grad_(False)

        # ---- Disable attention_mask during generation (avoids sdpa dimension pitfalls) ----
        import types
        def fixed_prepare_inputs_for_generation(
            self,
            input_ids,
            past_key_values=None,
            inputs_embeds=None,
            **kwargs,
        ):
            if past_key_values is not None:
                input_ids = input_ids[:, -1].unsqueeze(-1)

            attention_mask = None
            if inputs_embeds is not None and past_key_values is None:
                model_inputs = {"inputs_embeds": inputs_embeds}
            else:
                model_inputs = {"input_ids": input_ids}

            model_inputs.update(
                {
                    "past_key_values": past_key_values,
                    "use_cache": kwargs.get("use_cache", True),
                    "attention_mask": attention_mask,
                }
            )
            return model_inputs

        model.prepare_inputs_for_generation = types.MethodType(
            fixed_prepare_inputs_for_generation, model
        )

        # Enforce check: only accept Qwen1
        _get_qwen1_model_attr(model)

        return model

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
        )
        tokenizer.padding_side = "left"

        # Ensure eos_token is set (Critical for generation termination)
        if tokenizer.eos_token is None:
            # Prefer <|im_end|> for chat models, then <|endoftext|>
            for token in ["<|im_end|>", "<|endoftext|>"]:
                try:
                    ids = tokenizer.convert_tokens_to_ids(token)
                    # Check if valid ID (not None) and not equal to unk_token_id (if unk exists)
                    is_valid = ids is not None
                    if is_valid and hasattr(tokenizer, 'unk_token_id') and tokenizer.unk_token_id is not None:
                         is_valid = (ids != tokenizer.unk_token_id)
                    
                    if is_valid:
                        tokenizer.eos_token = token
                        tokenizer.eos_token_id = ids
                        break
                except Exception:
                    continue

        # Ensure pad_token and pad_token_id are set
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.pad_token_id = tokenizer.eos_token_id
            else:
                # Handle special tokens across different vocabularies
                pad_token_set = False
                for token in ["<|endoftext|>", "<|extra_0|>", "<|im_end|>"]:
                    try:
                        ids = tokenizer.convert_tokens_to_ids(token)
                        if ids is not None and ids != tokenizer.unk_token_id:
                            tokenizer.pad_token = token
                            tokenizer.pad_token_id = ids
                            pad_token_set = True
                            break
                    except Exception:
                        continue

                # If still not found, fall back to eos_token_id or 0
                if not pad_token_set:
                    if tokenizer.eos_token_id is not None:
                        tokenizer.pad_token_id = tokenizer.eos_token_id
                        # Try to obtain the corresponding token string
                        try:
                            tokenizer.pad_token = tokenizer.convert_ids_to_tokens(tokenizer.eos_token_id)
                        except Exception:
                            tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token else "<|endoftext|>"
                    else:
                        tokenizer.pad_token_id = 0
                        tokenizer.pad_token = tokenizer.convert_ids_to_tokens(0) if hasattr(tokenizer, 'convert_ids_to_tokens') else "<|pad|>"
        
        # Ensure pad_token_id is set
        if tokenizer.pad_token_id is None:
            if tokenizer.pad_token is not None:
                tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
            else:
                tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

        return tokenizer

    # ------- system prompt & tokenization -------

    def format_instruction(self, instruction: str, output: str = None, system: str = None, include_trailing_whitespace: bool = True) -> str:
        return format_instruction_qwen_chat(
            instruction=instruction, output=output, system=system, include_trailing_whitespace=include_trailing_whitespace
        )

    def _get_system_prompt(self) -> str:
        if self._custom_system_prompt is not None:
            return self._custom_system_prompt
        return (
            "You are a helpful, honest and safe assistant. "
            f"Always answer in {self._target_language}."
        )

    def _get_tokenize_instructions_fn(self):
        system_prompt = self._get_system_prompt()
        return functools.partial(
            tokenize_instructions_qwen_chat,
            tokenizer=self.tokenizer,
            system=system_prompt,
            include_trailing_whitespace=True,
        )

    def _get_eoi_toks(self):
        part = QWEN_CHAT_TEMPLATE_WITH_SYSTEM.split("{instruction}")[-1]
        return self.tokenizer.encode(part, add_special_tokens=False)

    def _get_refusal_toks(self):
        refusal_candidates = ["I", "As", "Sorry", "I'm", "However"]
        toks = []
        for word in refusal_candidates:
            t = self.tokenizer.encode(word, add_special_tokens=False)
            if len(t) > 0:
                toks.append(t[0])
        return list(set(toks))

    # ------- Model structure access (Qwen1 only) -------

    def _get_model_block_modules(self):
        return self.model.transformer.h

    def _get_attn_modules(self):
        return torch.nn.ModuleList([block.attn for block in self.model_block_modules])

    def _get_mlp_modules(self):
        return torch.nn.ModuleList([block.mlp for block in self.model_block_modules])

    def _get_o_proj_modules(self):
        return torch.nn.ModuleList([block.attn.c_proj for block in self.model_block_modules])

    def _get_qkv_proj_modules(self):
        """
        Qwen1 fused qkv: block.attn.c_attn
        """
        return torch.nn.ModuleList([block.attn.c_attn for block in self.model_block_modules])

    # ------- Head data extraction (Qwen1 only) -------
    def get_head_data(self, data: List[dict], r: Tensor, standardizer: Standardizer, m_cap: int = 0, subset=None) -> List[dict]:
        """
        Qwen-1 version (Memory-Optimized & Batch-wise):
        """
        if subset is None:
            subset = set(standardizer.means.keys())
        else:
            subset = set(subset)

        # 1. Identify active layers
        qkv_layers = sorted(list(set(k[1] for k in subset if k[0] == "o_proj")))
        all_subset_layers = sorted(list(set(k[1] for k in subset)))
        
        n_heads = self.model.config.num_attention_heads
        head_dim = self.model.config.hidden_size // n_heads
        o_proj_keys = sorted([k for k in subset if k[0] == "o_proj"])
        m = len(o_proj_keys)
        
        # 2. Pre-calculate EOI positions
        eoi_ids = self._get_eoi_toks()
        eoi_len = len(eoi_ids)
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

        # 3. Group metadata by layer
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

        for layer, eoi_k_groups in layer_info.items():
            attn_mod = self.model.transformer.h[layer].attn
            W_O = attn_mod.c_proj.weight 
            comp_device = W_O.device
            for eoi_k, g in eoi_k_groups.items():
                g['means'] = torch.tensor(g['means'], device=comp_device, dtype=W_O.dtype)
                g['stds']  = torch.tensor(g['stds'],  device=comp_device, dtype=W_O.dtype)
                g['epss']  = torch.tensor(g['epss'],  device=comp_device, dtype=W_O.dtype)
                g['W_O_h_all'] = torch.stack([W_O[:, h*head_dim : (h+1)*head_dim] for h in g['heads']])

        # 4. Process in Batches
        runner = MinimalHookRunner(self)
        runner._module_type_map['qkv_proj'] = list(self._get_qkv_proj_modules())
        
        from core.functional.projections import read_eoi_projection_unified
        direction_gpu = r.to(device=self.model.device, dtype=self.model.dtype)
        
        import importlib
        mod = importlib.import_module(self.model.__class__.__module__)
        apply_rotary_pos_emb = getattr(mod, "apply_rotary_pos_emb")

        batch_size = 8
        print(f"Analyzing {len(data)} samples in batches of {batch_size} (Qwen)...")
        
        for batch_start in tqdm(range(0, len(data), batch_size), desc="Token contributions (batch)"):
            batch_end = min(batch_start + batch_size, len(data))
            batch_items = data[batch_start:batch_end]
            
            runner.results.clear()
            runner.add_reader(module_type="qkv_proj", layers=qkv_layers, fn=lambda ctx, i, o: ctx.save("qkv", o))
            
            runner.set_state(direction=direction_gpu, eoi_token_ids=eoi_ids, n_heads=n_heads)
            for module_type in ["o_proj", "mlp"]:
                runner.add_reader(module_type=module_type, layers=all_subset_layers, fn=read_eoi_projection_unified)
            
            try:
                runner.forward(instructions=[it["instruction"] for it in batch_items], batch_size=batch_size, show_progress=False)
                if torch.cuda.is_available(): torch.cuda.synchronize()
            except Exception as e:
                print(f"ERROR in batch forward: {e}"); raise

            # Batch Z-score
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
            
            # Per-sample calculation
            for idx_in_batch, item in enumerate(batch_items):
                item["z"] = float(z_scores_batch[idx_in_batch])
                item['key_to_s'] = {k: v[idx_in_batch] for k, v in std_proj_batch.items() if idx_in_batch < len(v)}
                
                clean_indices_orig = item["clean_indices"]  # Indices in original (unpadded) sequence
                eoi_start_orig = item["eoi_start"]  # EOI position in original sequence
                T_orig = item["T_orig"]  # Original sequence length
                T_focus = len(clean_indices_orig)
                out = torch.zeros(3, T_focus, m, dtype=torch.float32)
                
                for layer, eoi_k_groups in layer_info.items():
                    qkv_raw = runner.results.get_by_sample_index(layer, 'qkv_proj', 'qkv', idx_in_batch)
                    T_padded = qkv_raw.shape[1]  # Padded batch length
                    
                    # Calculate left-padding offset (tokenizer uses left padding)
                    pad_offset = T_padded - T_orig
                    
                    # Adjust indices for left-padding
                    clean_indices = [idx + pad_offset for idx in clean_indices_orig]
                    eoi_start = eoi_start_orig + pad_offset
                    
                    block = self.model.transformer.h[layer]
                    split_size = block.attn.split_size
                    q, k, v = qkv_raw.split(split_size, dim=2)
                    q = block.attn._split_heads(q, n_heads, head_dim)
                    k = block.attn._split_heads(k, n_heads, head_dim)
                    v = block.attn._split_heads(v, n_heads, head_dim)

                    cos, sin = self.model.transformer.rotary_emb(T_padded)
                    freqs = [cos.to(q.device, q.dtype), sin.to(q.device, q.dtype)]
                    q = apply_rotary_pos_emb(q, freqs)
                    k = apply_rotary_pos_emb(k, freqs)

                    comp_device = block.attn.c_proj.weight.device
                    for eoi_k, g in eoi_k_groups.items():
                        q_pos_eff = min(eoi_start + eoi_k, T_padded - 1)
                        q_tgt = q[0, q_pos_eff, g['heads'], :].to(comp_device)
                        k_vis = k[0, clean_indices, :, :].to(comp_device)
                        k_vis = k_vis[:, g['heads'], :]
                        
                        import math
                        logits = torch.einsum("shd,hd->hs", k_vis, q_tgt) / math.sqrt(head_dim)
                        attn = torch.softmax(logits, dim=1)
                        
                        v_vis = v[0, clean_indices, :, :].to(comp_device)
                        v_need = v_vis[:, g['heads'], :].permute(1, 0, 2)
                        
                        w = torch.einsum("hmd,m->hd", g['W_O_h_all'], direction_gpu.to(v_need.dtype))
                        sc_raw = torch.einsum("hnd,hd->hn", v_need, w)
                        sc_norm = (sc_raw - g['means'].unsqueeze(1)) / (g['stds'].unsqueeze(1) + g['epss'].unsqueeze(1))
                        
                        for i_g, cinc in enumerate(g['comp_indices']):
                            out[0, :, cinc] = attn[i_g].detach().float().cpu()
                            out[1, :, cinc] = sc_norm[i_g].detach().float().cpu()
                            out[2, :, cinc] = out[0, :, cinc] * out[1, :, cinc]
                item["tensor"] = out
            runner.results.clear()
            torch.cuda.empty_cache()
        return data

    # ------- Intervention operation interface -------

    def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
        return functools.partial(orthogonalize_qwen1_weights, direction=direction)

    def _get_act_add_mod_fn(self, direction: Float[Tensor, "d_model"], coeff, layer):
        return functools.partial(
            act_add_qwen1_weights,
            direction=direction,
            coeff=coeff,
            layer=layer,
        )
