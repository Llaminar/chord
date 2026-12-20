# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""HuggingFace geometry detection, cache synchronization, compact mask hook, and stats summarization."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Sequence
from dataclasses import replace as _dc_replace
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.adaptive_retrieval.config import (
    AdaptiveAttentionStatsV80,
    _validate_int_strict,
    compute_exact_p95_from_histogram_v80,
)


def _infer_attn_head_geometry(orig_attn: nn.Module) -> tuple[int, int, int]:
    """Safely infer `(num_heads, num_kv_heads, head_dim)` for BOTH Qwen2.5 AND gated Qwen3.5 (`B17`).

    NEVER uses `q_proj.out_features // head_dim` alone (which doubles `num_heads` on Qwen3.5's 2x gated `q_proj`!).
    """
    head_dim = int(orig_attn.head_dim)
    cfg = getattr(orig_attn, "config", None)
    if cfg is not None and hasattr(cfg, "num_attention_heads"):
        num_heads = int(cfg.num_attention_heads)
    elif hasattr(orig_attn, "num_heads"):
        num_heads = int(orig_attn.num_heads)
    elif hasattr(orig_attn, "o_proj"):
        # `o_proj.in_features` is ALWAYS `num_heads * head_dim` even when `q_proj` is 2x gated!
        num_heads = int(orig_attn.o_proj.in_features) // head_dim
    else:
        num_heads = int(orig_attn.q_proj.out_features) // head_dim

    if cfg is not None and hasattr(cfg, "num_key_value_heads"):
        num_kv_heads = int(cfg.num_key_value_heads)
    elif hasattr(orig_attn, "num_key_value_heads"):
        num_kv_heads = int(orig_attn.num_key_value_heads)
    else:
        num_kv_heads = int(orig_attn.k_proj.out_features) // head_dim

    return num_heads, num_kv_heads, head_dim


def _detect_rotary_dim_from_config(model_cfg: Any, head_dim: int) -> int:
    """Extract exact `rotary_dim` inspecting `text_config`, `rope_parameters`, and `partial_rotary_factor` (`B17`)."""
    txt_cfg = getattr(model_cfg, "text_config", model_cfg)
    p_rot: float | None = None
    for attr in ("rope_parameters", "rope_scaling"):
        rp = getattr(txt_cfg, attr, None)
        if isinstance(rp, dict) and rp.get("partial_rotary_factor") is not None:
            p_rot = float(rp["partial_rotary_factor"])
            break
        if rp is not None and getattr(rp, "partial_rotary_factor", None) is not None:
            p_rot = float(rp.partial_rotary_factor)
            break
    if p_rot is None and getattr(txt_cfg, "partial_rotary_factor", None) is not None:
        p_rot = float(txt_cfg.partial_rotary_factor)
    if p_rot is None:
        p_rot = 1.0
    rot_dim = int(round(head_dim * p_rot))
    if rot_dim % 2 != 0:
        rot_dim -= 1
    return max(0, min(head_dim, rot_dim))


def _extract_key_valid_mask_from_attn_mask(attention_mask: Tensor | None, bsz: int, kv_len: int) -> Tensor | None:
    """Validate and convert compact 2D `[B, K]` HF `attention_mask` into key validity `[B, K]` (`B19`, `R3-05`, `#786`).

    Strictly enforces the causal-plus-shared-key-padding contract across ALL backends with ZERO
    CUDA host syncs: rejects 4D / arbitrary query-or-head-specific masks fail-closed (patched HF
    models preserve compact 2D masks automatically before `create_causal_mask` via `R3-08`).
    """
    if attention_mask is None:
        return None
    if not isinstance(attention_mask, Tensor):
        raise ValueError(f"attention_mask must be None or a 2D Tensor, got {type(attention_mask).__name__} (`R3-05`)")
    if attention_mask.ndim != 2:
        raise ValueError(
            f"Unsupported {attention_mask.ndim}D attention_mask (shape {tuple(attention_mask.shape)}): "
            "only None or compact 2D [B, K] causal-plus-key-padding masks are supported across all backends "
            "(query/head-specific 4D masks and quadratic [B, 1, T, T] masks are rejected fail-closed `R3-05`, `#786`)."
        )
    if tuple(attention_mask.shape) != (bsz, kv_len):
        raise ValueError(
            f"2D attention_mask shape {tuple(attention_mask.shape)} != expected ({bsz}, {kv_len}) (`R3-05`)."
        )
    if attention_mask.dtype == torch.bool:
        return attention_mask
    return attention_mask != 0


def _get_hf_cache_seq_len(hf_cache: Any, layer_idx: int) -> int | None:
    """Read current cached sequence length for `layer_idx` from an HF Cache object (`R3-06`)."""
    if hf_cache is None:
        return None
    if hasattr(hf_cache, "layers"):
        try:
            if layer_idx < len(hf_cache.layers):
                lyr = hf_cache.layers[layer_idx]
                return int(lyr.get_seq_length()) if hasattr(lyr, "get_seq_length") else 0
            return 0
        except Exception:
            pass
    if hasattr(hf_cache, "key_cache"):
        try:
            if layer_idx < len(hf_cache.key_cache):
                return int(hf_cache.key_cache[layer_idx].size(-2))
            return 0
        except Exception:
            pass
    if hasattr(hf_cache, "get_seq_length"):
        try:
            return int(hf_cache.get_seq_length(layer_idx))
        except TypeError:
            try:
                return int(hf_cache.get_seq_length())
            except Exception:
                pass
        except Exception:
            pass
    return None


def _invalidate_stats_for_prefix_mismatch(
    st: AdaptiveAttentionStatsV80,
    prefix_changed_b: Tensor,
) -> AdaptiveAttentionStatsV80:
    """Fail-closed device-side certificate invalidation if historical key_valid prefix mutated on CUDA (`R4-04`, `#666`
    pure).
    """
    bad = prefix_changed_b.view(-1, 1, 1).expand_as(st.argmax_certified)
    return _dc_replace(
        st,
        argmax_certified=st.argmax_certified & (~bad),
        row_unresolved=st.row_unresolved | bad,
        best_exact_raw=torch.where(bad, torch.full_like(st.best_exact_raw, float("nan")), st.best_exact_raw),
        max_closed_u=torch.where(bad, torch.full_like(st.max_closed_u, float("inf")), st.max_closed_u),
        eta_ub=torch.where(bad, torch.ones_like(st.eta_ub), st.eta_ub),
        max_closed_spread=torch.where(bad, torch.full_like(st.max_closed_spread, float("inf")), st.max_closed_spread),
        tv_bound=torch.where(bad, torch.ones_like(st.tv_bound), st.tv_bound),
        kl_bound=torch.where(bad, torch.full_like(st.kl_bound, float("inf")), st.kl_bound),
    )


def _get_hf_text_model(model: nn.Module) -> nn.Module:
    """Resolve inner text model owning `layers` for Qwen2, Qwen3.5 LM, AND Qwen3.5 VLM (`B18`, `R3-08`)."""
    if (
        hasattr(model, "model")
        and hasattr(model.model, "language_model")
        and hasattr(model.model.language_model, "layers")
    ):
        return model.model.language_model
    if hasattr(model, "language_model"):
        lm = model.language_model
        if hasattr(lm, "model") and hasattr(lm.model, "layers"):
            return lm.model
        if hasattr(lm, "layers"):
            return lm
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise ValueError(f"Unsupported HF model structure: {type(model).__name__}")


def _get_hf_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve decoder layers for Qwen2, Qwen3.5 LM, AND Qwen3.5 VLM (`Qwen3_5ForConditionalGeneration`, `B18`)."""
    return _get_hf_text_model(model).layers


def _create_device_safe_hf_cache(config: Any, device: torch.device) -> Any:
    """Create HF `DynamicCache` with device-native linear-attention counters (ZERO CPU `aten.lift_fresh` `R4-06`,
    `#666`).
    """
    from transformers import DynamicCache
    from transformers.cache_utils import (
        DYNAMIC_LAYER_TYPE_MAPPING,
        LinearAttentionCacheLayerMixin,
        get_layer_types_and_kwargs,
    )

    decoder_config = config.get_text_config(decoder=True)
    layer_types, per_layer_kwargs = get_layer_types_and_kwargs(decoder_config)
    layers: list[Any] = []
    for lt, lkw in zip(layer_types, per_layer_kwargs, strict=True):
        cls = DYNAMIC_LAYER_TYPE_MAPPING[lt]
        if issubclass(cls, LinearAttentionCacheLayerMixin):
            obj = object.__new__(cls)
            num_s = int(lkw.get("number_of_states", 1))
            obj.number_of_states = num_s
            obj.conv_states = dict.fromkeys(range(num_s))
            obj.recurrent_states = dict.fromkeys(range(num_s))
            obj.is_conv_states_initialized = dict.fromkeys(range(num_s), False)
            obj.is_recurrent_states_initialized = dict.fromkeys(range(num_s), False)
            obj.has_previous_state = dict.fromkeys(range(num_s), False)
            obj.conv_kernel_size = dict.fromkeys(range(num_s))
            obj.cumulative_length_linear = torch.zeros((), device=device, dtype=torch.int64)
            obj.device = None
            obj.dtype = None
            obj.record_past = False
            layers.append(obj)
        else:
            layers.append(cls(**lkw))
    cache_obj = DynamicCache.__new__(DynamicCache)
    super(DynamicCache, cache_obj).__init__(layers=layers)
    return cache_obj


class _Qwen35PureLinearAttnWrapperV80(nn.Module):
    """Thin reversible wrapper routing fallback `Qwen3_5GatedDeltaNet` chunk solves to pure-GPU matmul substitution
    (`R4-06`, `#666`).
    """

    def __init__(self, orig_linear_attn: nn.Module) -> None:
        super().__init__()
        self.orig_linear_attn = orig_linear_attn

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        mod = sys.modules.get(type(self.orig_linear_attn).__module__)
        if mod is not None and hasattr(mod, "is_torchdynamo_exporting"):
            orig_fn = mod.is_torchdynamo_exporting
            mod.is_torchdynamo_exporting = lambda: True
            try:
                return self.orig_linear_attn(*args, **kwargs)
            finally:
                mod.is_torchdynamo_exporting = orig_fn
        return self.orig_linear_attn(*args, **kwargs)


def _chord_v80_compact_mask_pre_hook(
    mod: nn.Module,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Bypass HF's quadratic `[B, 1, T, T]` `create_causal_mask` AND init device-safe hybrid caches (`R3-08`, `R4-06`,
    `#786`, `#666`).
    """
    layer_types = getattr(getattr(mod, "config", None), "layer_types", None)
    if not layer_types:
        return None
    inp_ids = kwargs.get("input_ids", args[0] if len(args) >= 1 else None)
    inp_emb = kwargs.get("inputs_embeds", None)
    q_len: int | None = None
    target_dev: torch.device | None = None
    if isinstance(inp_ids, Tensor) and inp_ids.ndim >= 2:
        q_len = int(inp_ids.size(1))
        target_dev = inp_ids.device
    elif isinstance(inp_emb, Tensor) and inp_emb.ndim >= 2:
        q_len = int(inp_emb.size(1))
        target_dev = inp_emb.device

    new_kwargs = dict(kwargs)
    modified = False

    # R4-06: Device-safe recurrent-cache initialization for hybrid linear+full attention models (ZERO CPU lift_fresh!)
    if target_dev is not None and "linear_attention" in layer_types:
        use_cache_eff = new_kwargs.get("use_cache")
        if use_cache_eff is None:
            use_cache_eff = bool(getattr(getattr(mod, "config", None), "use_cache", False))
        cur_cache = new_kwargs.get("cache")
        if cur_cache is None and "past_key_values" in new_kwargs:
            cur_cache = new_kwargs.get("past_key_values")
        if cur_cache is None and len(args) >= 4:
            cur_cache = args[3]
        if use_cache_eff and cur_cache is None:
            new_kwargs["cache"] = _create_device_safe_hf_cache(mod.config, target_dev)
            if "past_key_values" in new_kwargs and new_kwargs["past_key_values"] is None:
                new_kwargs.pop("past_key_values", None)
            modified = True
        elif cur_cache is not None and hasattr(cur_cache, "layers"):
            for lyr in cur_cache.layers:
                if (
                    hasattr(lyr, "cumulative_length_linear")
                    and getattr(lyr, "device", None) is None
                    and not any(getattr(lyr, "is_conv_states_initialized", {}).values())
                ):
                    cll = lyr.cumulative_length_linear
                    if isinstance(cll, Tensor) and cll.device != target_dev:
                        lyr.cumulative_length_linear = torch.zeros((), device=target_dev, dtype=torch.int64)

    has_kw_am = "attention_mask" in new_kwargs
    am = new_kwargs["attention_mask"] if has_kw_am else (args[1] if len(args) >= 2 else None)
    if isinstance(am, dict):
        return (args, new_kwargs) if modified else None
    if am is not None:
        if not isinstance(am, Tensor) or am.ndim != 2:
            raise ValueError(
                f"Unsupported attention_mask ({type(am).__name__}, ndim={getattr(am, 'ndim', None)}): "
                "only None or compact 2D [B, K] causal-plus-key-padding masks are supported (`R3-05`, `R3-08`, `#786`)."
            )
    linear_mask = None if (am is None or q_len is None or q_len <= 1) else am[:, -q_len:].contiguous()
    mapping = {lt: (linear_mask if lt == "linear_attention" else am) for lt in set(layer_types)}
    if has_kw_am or len(args) < 2:
        new_kwargs["attention_mask"] = mapping
        return args, new_kwargs
    new_args = args[:1] + (mapping,) + args[2:]
    return new_args, new_kwargs


def _remove_compact_mask_hook(text_model: nn.Module) -> None:
    """Remove any installed `R3-08` compact-mask hook or 4.x `_update_causal_mask` wrapper cleanly."""
    handle = getattr(text_model, "_chord_v80_mask_hook_handle", None)
    if handle is not None:
        try:
            handle.remove()
        except Exception:
            pass
        delattr(text_model, "_chord_v80_mask_hook_handle")
    if hasattr(text_model, "_chord_v80_orig_update_causal_mask"):
        orig_fn = text_model._chord_v80_orig_update_causal_mask
        if orig_fn is None:
            if hasattr(text_model, "_update_causal_mask"):
                delattr(text_model, "_update_causal_mask")
        else:
            text_model._update_causal_mask = orig_fn
        delattr(text_model, "_chord_v80_orig_update_causal_mask")


def _summarize_stats_host(stats_list: Sequence[AdaptiveAttentionStatsV80], b_open: int) -> dict[str, Any]:
    """Fail-closed host-boundary aggregation returning strict RFC-8259 JSON-safe fields (`B12`, `B15`)."""
    b_i = _validate_int_strict(b_open, "b_open", min_val=0)
    if not stats_list:
        return {
            "rows": 0,
            "mean_extra_pages": 0.0,
            "p95_extra_pages": 0.0,
            "max_extra_pages": 0,
            "argmax_certified_pct": 0.0,
            "unresolved_rows": 0,
            "mean_tv_bound": 0.0,
            "mean_kl_bound": 0.0,
            "kl_bound_status": "empty",
            "total_splits": 0,
            "total_envelope_evals": 0,
        }
    total_rows = 0
    total_opens = 0
    max_opens = 0
    cert_rows = 0
    unres_rows = 0
    tv_sum = 0.0
    kl_sum = 0.0
    kl_all_finite = True
    tv_all_finite = True
    splits_sum = 0
    evals_sum = 0
    hist_tot = torch.zeros((b_i + 1,), dtype=torch.int64)
    int_dtypes = (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8)
    for st in stats_list:
        h_cpu = st.opened_histogram.detach().to(device="cpu")
        if h_cpu.ndim != 1 or int(h_cpu.numel()) != b_i + 1:
            raise ValueError(
                f"Histogram length mismatch in _summarize_stats_host: got {tuple(h_cpu.shape)}, expected ({b_i + 1},) "
                "(`B12`)"
            )
        if h_cpu.dtype not in int_dtypes:
            raise ValueError(f"Histogram must have integer dtype, got {h_cpu.dtype} (`B12`)")
        ovf_cpu = st.histogram_overflow.detach().to(device="cpu")
        if ovf_cpu.dtype not in int_dtypes:
            raise ValueError(f"histogram_overflow must have integer dtype, got {ovf_cpu.dtype} (`R2-08`)")
        ovf_val = int(ovf_cpu.item())
        if ovf_val != 0:
            raise ValueError(f"Invalid histogram_overflow={ovf_val} (must be 0; `B12`, `R2-08`)!")
        if bool((h_cpu < 0).any().item()):
            raise ValueError("Negative histogram count detected (`B12`)!")

        op_cpu = st.opened_pages.detach().to(device="cpu")
        if op_cpu.dtype not in int_dtypes:
            raise ValueError(f"opened_pages must have integer dtype, got {op_cpu.dtype} (`R2-08`)")
        n_r = int(op_cpu.numel())
        if int(h_cpu.sum().item()) != n_r:
            raise ValueError(
                f"Histogram total ({int(h_cpu.sum().item())}) != opened_pages row count ({n_r}) (`R2-08`)!"
            )
        if n_r > 0:
            op_min = int(op_cpu.amin().item())
            op_max = int(op_cpu.amax().item())
            if op_min < 0 or op_max > b_i:
                raise ValueError(f"opened_pages range [{op_min}, {op_max}] outside [0, {b_i}] (`R2-08`)!")
            expected_h = torch.bincount(op_cpu.reshape(-1).to(dtype=torch.int64), minlength=b_i + 1)
            if not torch.equal(h_cpu.to(dtype=torch.int64), expected_h):
                raise ValueError("Histogram distribution does not match opened_pages counts (`R2-08`)!")
            max_opens = max(max_opens, op_max)
        hist_tot += h_cpu.to(dtype=torch.int64)

        total_rows += n_r
        total_opens += int(op_cpu.sum().item())
        if n_r > 0:
            cert_rows += int(st.argmax_certified.sum().item())
            unres_rows += int(st.row_unresolved.sum().item())
            tv_t = st.tv_bound.to(dtype=torch.float64)
            kl_t = st.kl_bound.to(dtype=torch.float64)
            if bool(torch.isfinite(tv_t).all().item()):
                tv_sum += float(tv_t.sum().item())
            else:
                tv_all_finite = False
            if bool(torch.isfinite(kl_t).all().item()):
                kl_sum += float(kl_t.sum().item())
            else:
                kl_all_finite = False
        splits_sum += int(st.total_splits.item())
        evals_sum += int(st.total_envelope_evals.item())

    return {
        "rows": total_rows,
        "mean_extra_pages": float(total_opens) / float(max(1, total_rows)),
        "p95_extra_pages": compute_exact_p95_from_histogram_v80(hist_tot),
        "max_extra_pages": max_opens,
        "argmax_certified_pct": 100.0 * float(cert_rows) / float(max(1, total_rows)),
        "unresolved_rows": unres_rows,
        "mean_tv_bound": (tv_sum / float(max(1, total_rows))) if tv_all_finite else None,
        "mean_kl_bound": (kl_sum / float(max(1, total_rows))) if kl_all_finite else None,
        "kl_bound_status": "bounded" if kl_all_finite else "unbounded_or_uncomputed",
        "total_splits": splits_sum,
        "total_envelope_evals": evals_sum,
    }


def _hf_cache_kwarg_name(model: nn.Module) -> str:
    """Return `'cache'` on Transformers >=5.x when accepted by `model.forward`, else `'past_key_values'`."""

    try:
        params = inspect.signature(model.forward).parameters
        if "cache" in params:
            return "cache"
    except Exception:
        pass
    return "past_key_values"


def _forward_last_logit_only(model: nn.Module, **call_kw: Any) -> tuple[Tensor, Any]:
    """Compute ONLY the last token's logits (`logits_to_keep=1`, preventing 60.63 GiB 128K OOM `B21`!)."""
    # Map legacy `past_key_values` kwarg to `cache` on Transformers 5.x to avoid deprecation warnings.
    kw = dict(call_kw)
    if "past_key_values" in kw and _hf_cache_kwarg_name(model) == "cache":
        kw["cache"] = kw.pop("past_key_values")
    try:
        out = model(**kw, logits_to_keep=1)
        pkv = getattr(out, "past_key_values", None)
        if pkv is None:
            pkv = getattr(out, "cache", None)
        return out.logits[:, -1:, :], pkv
    except TypeError:
        # Fallback for older Transformers: run base backbone and project ONLY final hidden state!
        base = getattr(model, "model", None)
        head = getattr(model, "lm_head", None)
        if base is not None and head is not None:
            out = base(**kw)
            h_last = out.last_hidden_state[:, -1:, :]
            pkv = getattr(out, "past_key_values", None)
            if pkv is None:
                pkv = getattr(out, "cache", None)
            return head(h_last), pkv
        out = model(**kw)
        pkv = getattr(out, "past_key_values", None)
        if pkv is None:
            pkv = getattr(out, "cache", None)
        return out.logits[:, -1:, :], pkv
