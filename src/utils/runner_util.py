from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, Iterable
from collections import defaultdict

import torch
from tqdm import tqdm


# =============================================================================
# Results (in-memory)
# =============================================================================

class InMemoryResults:
    """
    Stores the intermediate activation results captured by hooks.

    Supports two access modes:
    1. Same-shape batching: use finalize() + get(); all samples are concatenated into a single tensor
    2. Variable-length sequence batching: use get_by_sample_index() to access individual tensors by sample index
    """
    def __init__(self):
        self._buf: Dict[Tuple[int, str, str], List[torch.Tensor]] = defaultdict(list)
        self._final: Dict[Tuple[int, str, str], torch.Tensor] = {}
        self._finalized: bool = False
        # Record the number of samples per batch, used for variable-length sequence scenarios
        self._batch_sizes: List[int] = []

    def append(self, layer: int, module_type: str, name: str, value: torch.Tensor) -> None:
        """Append the result for one batch. value should be a batch-first tensor."""
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Results only accepts torch.Tensor, got {type(value).__name__}")
        if value.ndim == 0:
            raise ValueError("Saved tensor must be batch-first (at least 1D), got scalar tensor.")
        self._buf[(layer, module_type, name)].append(value.detach().cpu())
        self._finalized = False

    def record_batch_size(self, batch_size: int) -> None:
        """Record the number of samples in the current batch, used for per-sample-index access in variable-length sequence scenarios."""
        self._batch_sizes.append(batch_size)

    def get_by_sample_index(self, layer: int, module_type: str, name: str, sample_idx: int) -> torch.Tensor:
        """
        Get the result for a single sample by its global sample index.

        In variable-length sequence scenarios, each sample may have a different sequence length;
        this method returns the tensor corresponding to the sample_idx-th sample (keeping the batch dimension, of shape [1, T_i, ...]).

        Args:
            layer: Layer index
            module_type: Module type
            name: Name used when saving
            sample_idx: Global sample index (across all batches)

        Returns:
            The tensor corresponding to this sample
        """
        key = (layer, module_type, name)
        if key not in self._buf:
            raise KeyError(f"No result found for (layer={layer}, module_type='{module_type}', name='{name}')")
        
        tensors = self._buf[key]
        
        # If batch_sizes was not recorded, assume each tensor corresponds to one sample (batch_size=1 scenario)
        if not self._batch_sizes:
            if sample_idx < 0 or sample_idx >= len(tensors):
                raise IndexError(f"Sample index {sample_idx} out of range [0, {len(tensors)})")
            return tensors[sample_idx]
        
        # Use batch_sizes to locate which batch the sample is in and its offset within the batch
        cumsum = 0
        for batch_idx, bs in enumerate(self._batch_sizes):
            if cumsum + bs > sample_idx:
                offset_in_batch = sample_idx - cumsum
                tensor = tensors[batch_idx]
                # Return the sample at the specified offset within this batch, keeping the batch dimension
                return tensor[offset_in_batch:offset_in_batch+1]
            cumsum += bs
        
        raise IndexError(f"Sample index {sample_idx} out of range [0, {cumsum})")

    def finalize(self) -> None:
        """Concatenate the results of all batches into a single unified tensor (only applicable to same-shape scenarios)."""
        self._final.clear()
        for key, parts in self._buf.items():
            if not parts:
                continue
            try:
                self._final[key] = torch.cat(parts, dim=0)
            except Exception as e:
                raise RuntimeError(
                    f"Failed to cat results for key={key}. "
                    f"Make sure all saved tensors have compatible shapes. Error: {e}"
                )
        self._finalized = True

    def get(self, layer: int, module_type: str, name: str) -> torch.Tensor:
        """Get the full concatenated result (only applicable to same-shape scenarios)."""
        if not self._finalized:
            self.finalize()
        key = (layer, module_type, name)
        if key not in self._final:
            raise KeyError(f"No result found for (layer={layer}, module_type='{module_type}', name='{name}')")
        return self._final[key]

    def clear(self) -> None:
        """Clear all cached results."""
        self._buf.clear()
        self._final.clear()
        self._finalized = False
        self._batch_sizes.clear()


# =============================================================================
# Callback Context
# =============================================================================

class CallbackCtx:
    """
    Callback context (minimalist enhanced version):
    - layer / module_type
    - module: the nn.Module currently being hooked (used for o_proj.weight, etc.)
    - state: written by runner.set_state()
    - save(name, tensor): store a batch-first result
    """
    def __init__(
        self,
        results: InMemoryResults,
        state: Dict[str, Any],
        *,
        layer: int,
        module_type: str,
        module: Any,
    ):
        self._results = results
        self.state = state
        self.layer = layer
        self.module_type = module_type
        self.module = module

    def save(self, name: str, value: torch.Tensor) -> None:
        self._results.append(self.layer, self.module_type, name, value)


# =============================================================================
# Hook specs
# =============================================================================

# Unified signature: fn(ctx, inp, out)
ReaderFn = Callable[[CallbackCtx, torch.Tensor, torch.Tensor], None]
IntervenerFn = Callable[[CallbackCtx, torch.Tensor, torch.Tensor], Optional[torch.Tensor]]


@dataclass(frozen=True)
class HookSpec:
    module_type: str
    layers: Optional[Union[int, List[int]]]
    fn: Union[ReaderFn, IntervenerFn]


# =============================================================================
# Minimal Hook Runner
# =============================================================================

class MinimalHookRunner:
    """
    Lightweight hook manager for registering forward hooks (Reader or Intervener) on specific layers and modules of the model.
    Supports reading intermediate-layer activations (Reader) or modifying them (Intervener).
    """
    def __init__(self, model_base, *, device: Optional[str] = None):
        """
        Initialize the hook runner.

        Args:
            model_base: An object wrapping the model and tokenizer.
            device: Execution device, defaults to the device the model is on.
        """
        self.model_base = model_base
        self.model = model_base.model
        self.tokenizer = model_base.tokenizer
        self.device = device or str(self.model.device)

        self._state: Dict[str, Any] = {}
        self.results = InMemoryResults()

        self._readers: List[HookSpec] = []
        self._interveners: List[HookSpec] = []

        self._handles: List[Any] = []

        # Get the various projection-layer modules (o_proj, q_proj, k_proj, v_proj)
        self._module_type_map: Dict[str, List[Any]] = {
            "block":  list(getattr(model_base, "model_block_modules")),
            "attn":   list(getattr(model_base, "model_attn_modules")),
            "mlp":    list(getattr(model_base, "model_mlp_modules")),
            "o_proj": list(model_base._get_o_proj_modules()),
        }

    # -------------------------
    # Public API
    # -------------------------

    def set_state(self, **kwargs) -> None:
        """Update the runner's internal state, which can be accessed within hook callbacks."""
        self._state.update(kwargs)

    def add_reader(self, module_type: str, layers: Optional[Union[int, List[int]]], fn: ReaderFn) -> None:
        """
        Add a Reader hook for reading intermediate-layer outputs.

        Args:
            module_type: Module type (e.g., 'block', 'attn', 'mlp', 'o_proj').
            layers: Target layer index, either a single integer or a list. None means all layers.
            fn: Callback function with signature fn(ctx, inp, out), returning nothing.
        """
        self._validate_module_type(module_type)
        self._readers.append(HookSpec(module_type=module_type, layers=layers, fn=fn))

    def add_intervener(self, module_type: str, layers: Optional[Union[int, List[int]]], fn: IntervenerFn) -> None:
        """
        Add an Intervener hook for modifying intermediate-layer outputs.

        Args:
            module_type: Module type.
            layers: Target layer index.
            fn: Callback function with signature fn(ctx, inp, out) -> Tensor (the modified output) or None.
        """
        self._validate_module_type(module_type)
        self._interveners.append(HookSpec(module_type=module_type, layers=layers, fn=fn))

    @torch.no_grad()
    def forward(self, instructions: List[str], *, batch_size: int = 8, show_progress: bool = True) -> None:
        """
        Run a forward pass over the list of instructions, triggering the registered Reader hooks.
        Does not perform generation; mainly used for analyzing activations.
        """
        if not self._readers:
            raise RuntimeError("No readers registered. Use runner.add_reader(...) first.")

        self.results.clear()
        self._register_hooks(specs=self._readers, kind="reader")

        total_batches = (len(instructions) + batch_size - 1) // batch_size
        batch_iter = self._batch_iter(instructions, batch_size)
        if show_progress:
            batch_iter = tqdm(batch_iter, total=total_batches, desc="Forward", unit="batch", leave=False)

        try:
            for batch in batch_iter:
                tok = self.model_base.tokenize_instructions_fn(instructions=batch)

                input_ids = tok.input_ids.to(self.model.device)
                # Store input_ids in the state for use by hooks
                self._state["input_ids"] = input_ids

                attention_mask = getattr(tok, "attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.model.device)

                _ = self.model(input_ids=input_ids, attention_mask=attention_mask)
                
                # Record the number of samples in the current batch (for per-sample-index access in variable-length sequence scenarios)
                self.results.record_batch_size(len(batch))

                # Free GPU memory (especially for memory-sensitive models like Qwen)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            self._remove_hooks()

    @torch.no_grad()
    def generate(
        self,
        instructions: List[str],
        *,
        batch_size: int = 8,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: float = 1.0,
    ) -> List[str]:
        """
        Run generation over the list of instructions, triggering the registered Intervener hooks.
        Used to compare generation results before and after intervention.
        """
        if not self._interveners:
            raise RuntimeError("No interveners registered. Use runner.add_intervener(...) first.")

        outputs: List[str] = []

        self._register_hooks(specs=self._interveners, kind="intervener")
        try:
            for batch in self._batch_iter(instructions, batch_size):
                tok = self.model_base.tokenize_instructions_fn(instructions=batch)
                input_ids = tok.input_ids.to(self.model.device)

                attention_mask = getattr(tok, "attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.model.device)

                # Run generation
                gen = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature,
                    pad_token_id=self.tokenizer.pad_token_id,
                    use_cache=False,  # Avoid KV cache contamination
                )

                # Keep only the newly generated tokens and decode them
                gen_new = gen[:, input_ids.shape[1]:]
                for row in gen_new:
                    outputs.append(self.tokenizer.decode(row, skip_special_tokens=True).strip())
        finally:
            self._remove_hooks()

        return outputs

    def get(self, layer: int, module_type: str, name: str) -> torch.Tensor:
        """Get the saved tensor for the specified layer and module."""
        return self.results.get(layer, module_type, name)

    def clear(self) -> None:
        """Clear the cached results."""
        self.results.clear()

    # -------------------------
    # Internal helpers
    # -------------------------

    def _validate_module_type(self, module_type: str) -> None:
        if module_type not in self._module_type_map:
            raise ValueError(f"Invalid module_type='{module_type}'. Must be one of {list(self._module_type_map.keys())}")

    @staticmethod
    def _batch_iter(items: List[str], batch_size: int) -> Iterable[List[str]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        for i in range(0, len(items), batch_size):
            yield items[i:i + batch_size]

    @staticmethod
    def _unwrap_first_tensor(obj: Any) -> torch.Tensor:
        """
        The input/output may be a Tensor / tuple(list) / ModelOutput.
        Here we try to obtain the first Tensor (usually the hidden states).
        """
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, (tuple, list)) and obj and isinstance(obj[0], torch.Tensor):
            return obj[0]
        raise TypeError(f"Unsupported type, expected Tensor/tuple/list. Got: {type(obj).__name__}")

    @staticmethod
    def _repack_like(original_output: Any, new_first: torch.Tensor) -> Any:
        """Repack the modified tensor back into the original output format (preserving the tuple/list structure)."""
        if isinstance(original_output, torch.Tensor):
            return new_first
        if isinstance(original_output, tuple):
            return (new_first,) + original_output[1:]
        if isinstance(original_output, list):
            out = list(original_output)
            out[0] = new_first
            return out
        return new_first

    def _expand_layers(self, module_type: str, layers: Optional[Union[int, List[int]]]) -> List[int]:
        """Expand the layers argument into a concrete list of layer indices."""
        n = len(self._module_type_map[module_type])
        if layers is None:
            return list(range(n))
        if isinstance(layers, int):
            return [layers]
        if isinstance(layers, list):
            return layers
        raise TypeError("layers must be None, int, or List[int]")

    def _register_hooks(self, specs: List[HookSpec], *, kind: str) -> None:
        """Register all hooks defined by the specs."""
        self._remove_hooks()

        # Group hook functions by (module_type, layer_idx)
        bucket: Dict[Tuple[str, int], List[Callable]] = defaultdict(list)
        for spec in specs:
            for layer_idx in self._expand_layers(spec.module_type, spec.layers):
                bucket[(spec.module_type, layer_idx)].append(spec.fn)

        for (module_type, layer_idx), fns in bucket.items():
            modules = self._module_type_map[module_type]
            if layer_idx < 0 or layer_idx >= len(modules):
                raise IndexError(f"Layer {layer_idx} out of range for module_type='{module_type}'")
            module = modules[layer_idx]

            # Closure factory function, to avoid loop-variable capture issues
            def make_hook(mtype: str, lidx: int, callbacks: List[Callable], module_ref: Any):
                def _hook(_module, _inp, _out):
                    # Get the Tensor parts of the input/output for the callbacks to use
                    inp_t = self._unwrap_first_tensor(_inp[0] if isinstance(_inp, tuple) else _inp)
                    out_t = self._unwrap_first_tensor(_out)

                    ctx = CallbackCtx(
                        self.results,
                        self._state,
                        layer=lidx,
                        module_type=mtype,
                        module=module_ref,
                    )

                    if kind == "reader":
                        # Reader mode: read-only, no modification
                        for cb in callbacks:
                            cb(ctx, inp_t, out_t)
                        return _out

                    elif kind == "intervener":
                        # Intervener mode: allows modifying the output
                        current = out_t
                        for cb in callbacks:
                            maybe = cb(ctx, inp_t, current)
                            if maybe is not None:
                                if not isinstance(maybe, torch.Tensor):
                                    raise TypeError(f"Intervener must return Tensor or None, got {type(maybe).__name__}")
                                current = maybe
                        # Pack the modified Tensor back into the original structure
                        return self._repack_like(_out, current)

                    else:
                        raise ValueError(f"Invalid hook kind: {kind}")

                return _hook

            handle = module.register_forward_hook(make_hook(module_type, layer_idx, fns, module))
            self._handles.append(handle)

    def _remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
