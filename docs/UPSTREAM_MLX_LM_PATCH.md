# Upstream `mlx-lm` Integration Guide (`Delta-RoPE KV Edit` & `ArraysCache` Speculative Snapshot)

Two of the inference mechanisms in `sdq-mlx` are pure, zero-config drop-in additions to Apple's [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) cache layer (`mlx_lm/models/cache.py` and `mlx_lm/generate.py`):

1. **`KVCache.shift_suffix_rope(...)` (`~35` lines)**: Rotates cached suffix keys `[active_front_end .. tail_start)` in `O(1)` GEMMs via `mx.fast.rope(keys.reshape(-1, 1, 1, D), ..., offset=delta_pos)` when a mid-prompt edit inserts or deletes `delta_pos` tokens upstream (`5x–30x` lower TTFT in IDE coding agents).
2. **`ArraysCache` Pre-Verify State Snapshot (`~25` lines)**: Enables prompt-lookup / draft-model speculative decoding on hybrid `GatedDeltaNet` / `Mamba` models (such as `Qwen3.5` and `Qwen3-Next`), where `can_trim_prompt_cache(cache)` currently returns `False` and raises an error on speculative rejection.

---

## Minimal Reference Patch Concept for `mlx_lm/models/cache.py`

```python
import mlx.core as mx

def rotate_cached_keys_delta_rope(
    keys: mx.array,
    delta_pos: int,
    dims: int,
    traditional: bool = False,
    base: float = 10000.0,
    scale: float = 1.0,
) -> mx.array:
    """Exact O(1) RoPE position shift R_{pos + delta_pos} = R_{delta_pos} @ R_{pos}."""
    if delta_pos == 0:
        return keys
    orig_shape, orig_dtype = keys.shape, keys.dtype
    flat = keys.reshape(-1, 1, 1, orig_shape[-1])
    shifted = mx.fast.rope(
        flat, dims, traditional=traditional, base=base, scale=scale, offset=delta_pos
    )
    return shifted.reshape(orig_shape).astype(orig_dtype)
```

For full standalone implementations and unit tests, see:
- [`sdq_mlx/kernels.py`](../sdq_mlx/kernels.py) (`rotate_cached_keys_delta_rope`)
- [`sdq_mlx/inference.py`](../sdq_mlx/inference.py) (`DeltaPrefillSession` & `PromptLookupSpeculativeDecoder`)
- [`docs/papers/02_delta_prefill_and_hybrid_speculative_decode.pdf`](papers/02_delta_prefill_and_hybrid_speculative_decode.pdf) (formal proofs & multi-edit drift bounds)
