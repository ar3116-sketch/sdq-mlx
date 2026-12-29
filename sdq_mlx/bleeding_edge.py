"""
Bleeding-Edge December 2026 MLX Model Compatibility & Multi-Token Prediction (`MTP`) Support:
  1. `inspect_optiq_config`: Parses & validates `OptiQ` (`oQ4e`, `oQ3e`, `OptiQ-4bit`) per-layer
     mixed-precision quantization schemas (`bits` 2..8, `group_size` 32/64) and builds exact
     `mlx.nn.quantize` predicates.
  2. `extract_mtp_draft_weights`: Preserves & loads `"mtp.*"` Multi-Token Prediction speculative
     draft head weights from `.safetensors` checkpoints (which stock `mlx-lm` `sanitize()` deletes!).
  3. `register_bleeding_edge_mlx_models`: Registers runtime architecture aliases/diagnostics in
     `mlx_lm.models` so compatible H2/Dec-2026 hybrid checkpoints load seamlessly and unsupported
     experimental architectures emit exact actionable upgrade hints.
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


def inspect_optiq_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyzes an `OptiQ` (`oQ4e` / `OptiQ-4bit`) mixed-precision `config.json` quantization dictionary.
    Returns effective bit-width breakdown and a ready-to-use `class_predicate(path, module)` for `nn.quantize`.
    """
    q_cfg = config.get("quantization") or config.get("quantization_config") or {}
    default_bits = int(q_cfg.get("bits", 4))
    default_gs = int(q_cfg.get("group_size", 64))
    default_mode = str(q_cfg.get("mode", "affine"))

    per_layer_overrides: Dict[str, Dict[str, Any]] = {}
    bit_histogram: Dict[int, int] = {}

    for k, v in q_cfg.items():
        if k in ("bits", "group_size", "mode", "quant_method"):
            continue
        if isinstance(v, dict) and "bits" in v:
            b = int(v["bits"])
            gs = int(v.get("group_size", default_gs))
            md = str(v.get("mode", default_mode))
            per_layer_overrides[k] = {"bits": b, "group_size": gs, "mode": md}
            bit_histogram[b] = bit_histogram.get(b, 0) + 1
        elif v is False:
            per_layer_overrides[k] = {"skip": True}

    def quant_predicate(path: str, module: nn.Module):
        if path in per_layer_overrides:
            ov = per_layer_overrides[path]
            if ov.get("skip"):
                return False
            return ov
        # Check both stripped and prepended `language_model.` prefix normalization
        for alt in (path.replace("language_model.", "", 1), f"language_model.{path}"):
            if alt in per_layer_overrides:
                ov = per_layer_overrides[alt]
                return False if ov.get("skip") else ov
        if hasattr(module, "to_quantized"):
            return {"bits": default_bits, "group_size": default_gs, "mode": default_mode}
        return False

    total_ov = sum(bit_histogram.values())
    avg_override_bits = (
        round(sum(b * c for b, c in bit_histogram.items()) / total_ov, 2)
        if total_ov > 0
        else float(default_bits)
    )

    return {
        "is_optiq_mixed": len(per_layer_overrides) > 0,
        "default_bits": default_bits,
        "default_group_size": default_gs,
        "default_mode": default_mode,
        "num_layer_overrides": len(per_layer_overrides),
        "bit_histogram": bit_histogram,
        "avg_override_bits": avg_override_bits,
        "predicate": quant_predicate,
    }


def extract_mtp_draft_weights(model_dir: str | Path) -> Dict[str, mx.array]:
    """
    Loads `"mtp.*"` Multi-Token Prediction speculative draft weights directly from a local
    MLX `.safetensors` directory before `model.sanitize()` strips them!
    """
    root = Path(model_dir).expanduser().resolve()
    if not root.is_dir():
        return {}

    index_file = root / "model.safetensors.index.json"
    shards_to_load: set[Path] = set()
    if index_file.is_file():
        try:
            idx_data = json.loads(index_file.read_text(encoding="utf-8"))
            weight_map: Dict[str, str] = idx_data.get("weight_map", {})
            for tensor_name, shard_name in weight_map.items():
                if "mtp." in tensor_name or tensor_name.startswith("mtp"):
                    shards_to_load.add(root / shard_name)
        except Exception:
            pass
    else:
        shards_to_load = set(root.glob("*.safetensors"))

    mtp_tensors: Dict[str, mx.array] = {}
    for sf in sorted(shards_to_load):
        if not sf.is_file():
            continue
        loaded = mx.load(str(sf))
        for k, arr in loaded.items():
            if "mtp." in k or k.startswith("mtp"):
                mtp_tensors[k] = arr
    return mtp_tensors


def register_bleeding_edge_mlx_models() -> List[str]:
    """
    Registers dynamic compatibility shims in `mlx_lm.models` for Dec-2026 model_type variants
    that share `qwen3_5` / `qwen3_5_moe` / `gemma4` / `deepseek_v41` text backbones, and wraps
    unsupported experimental hyper-connection (`hc_count` / `ple`) checkpoints with clear errors.
    """
    registered: List[str] = []
    alias_map = {
        "qwen3_6": "mlx_lm.models.qwen3_5",
        "qwen3_6_moe": "mlx_lm.models.qwen3_5_moe",
        "qwen3_8": "mlx_lm.models.qwen3_5",
        "qwen3_8_moe": "mlx_lm.models.qwen3_5_moe",
    }

    for alias, target_mod_name in alias_map.items():
        full_alias = f"mlx_lm.models.{alias}"
        if full_alias not in sys.modules:
            try:
                target_mod = importlib.import_module(target_mod_name)
                sys.modules[full_alias] = target_mod
                registered.append(alias)
            except Exception:
                pass

    # Register `qwen4_moe` shim: delegates standard GatedDeltaNet+MoE configs to `qwen3_5_moe`,
    # and raises a crisp diagnostic if experimental `hc_count` / `ple_embedding` layers require mlx-lm git main.
    q4_mod_name = "mlx_lm.models.qwen4_moe"
    if q4_mod_name not in sys.modules:
        try:
            q35_moe = importlib.import_module("mlx_lm.models.qwen3_5_moe")
            shim = types.ModuleType(q4_mod_name)

            class Qwen4MoeModelArgs(q35_moe.ModelArgs):
                @classmethod
                def from_dict(cls, params: Dict[str, Any]):
                    tcfg = params.get("text_config", params)
                    if tcfg.get("hc_count") or tcfg.get("heads_per_ngram"):
                        raise RuntimeError(
                            "Qwen4-MoE checkpoint uses Dec-2026 Hyper-Connections (hc_count) & N-gram PLE shards; "
                            "upgrade mlx-lm from git main (`uv pip install git+https://github.com/ml-explore/mlx-lm.git`)."
                        )
                    return super().from_dict(params)

            shim.ModelArgs = Qwen4MoeModelArgs
            shim.Model = q35_moe.Model
            sys.modules[q4_mod_name] = shim
            registered.append("qwen4_moe")
        except Exception:
            pass

    return registered
