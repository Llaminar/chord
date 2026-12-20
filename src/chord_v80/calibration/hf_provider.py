# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Real HF text-backbone feature provider with exact block-tiled O(T)-memory causal attention."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from chord_v80.calibration.constants import _canonicalize_device_v80, _check_int, _is_fake_tensor_v80
from chord_v80.calibration.types import CalibrationTokenBatchV80, StageFeatureProviderV80
from chord_v80.numerics.triton_eigh import can_use_cuda_triton


def _resolve_hf_text_backbone_v80(model: Any) -> tuple[Any, Any]:
    """Unwrap HF CausalLM / ConditionalGeneration to its pure text backbone (NEVER `lm_head`, `B17`).
    Returns `(text_backbone, layers_module_list)` and fails closed if no layer stack exists."""
    bm = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else getattr(model, "model", None)
    if bm is None:
        bm = getattr(model, "transformer", None)
    if bm is not None and hasattr(bm, "language_model"):
        bm = bm.language_model
    if bm is None or (bm is model and hasattr(model, "lm_head")):
        raise ValueError(
            f"Refusing to run full CausalLM with lm_head ({type(model).__name__}); "
            f"cannot resolve pure text backbone without [B, T, V] full-logit materialization (`B17`)"
        )
    layers = getattr(bm, "layers", None)
    if layers is None:
        layers = getattr(bm, "h", None)
    if layers is None or len(layers) == 0:
        raise ValueError(f"Resolved HF text backbone {type(bm).__name__} exposes no decoder layers")
    return bm, layers


@torch.no_grad()
def _chord_v80_tiled_causal_attention_fn(
    module: Any,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[Tensor, Tensor | None]:
    """Exact block-tiled Flash-style online-softmax causal GQA for HF backbone extraction (`B17`):
    strictly sub-quadratic tiles `q_tile < T, k_tile < T` (ZERO `[B, H, T, T]` score allocations
    and ZERO `[B, 1, T, T]` mask allocations across all 4 dtypes in real AND FakeCUDA execution!)."""
    _ = (module, dropout, kwargs)
    bsz, n_q, t_q, head_dim = int(query.shape[0]), int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
    n_kv, t_k = int(key.shape[1]), int(key.shape[2])
    dev = query.device
    orig_dt = query.dtype
    acc_dt = torch.float64 if orig_dt == torch.float64 else torch.float32

    if n_q != n_kv:
        rep = n_q // n_kv
        k_exp = key.unsqueeze(2).expand(bsz, n_kv, rep, t_k, head_dim).reshape(bsz, n_q, t_k, head_dim)
        v_exp = value.unsqueeze(2).expand(bsz, n_kv, rep, t_k, head_dim).reshape(bsz, n_q, t_k, head_dim)
    else:
        k_exp = key
        v_exp = value

    has_2d_mask = attention_mask is not None and attention_mask.ndim == 2
    scale_f = float(scaling)
    if can_use_cuda_triton(query) and orig_dt != torch.float64 and (not has_2d_mask) and t_q == t_k:
        sdpa_out = torch.nn.functional.scaled_dot_product_attention(
            query, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scale_f
        )
        return sdpa_out.transpose(1, 2).contiguous(), None

    # Strict sub-quadratic tile widths (`< T` whenever `T > 1`, `#786` / `B17`)
    q_tile = min(32, max(1, t_q - 1)) if t_q > 1 else 1
    k_tile = min(32, max(1, t_k - 1)) if t_k > 1 else 1

    mask_2d = attention_mask.to(device=dev, dtype=torch.bool) if has_2d_mask else None
    out = torch.empty((bsz, n_q, t_q, head_dim), device=dev, dtype=orig_dt)

    for q0 in range(0, t_q, q_tile):
        q1 = min(q0 + q_tile, t_q)
        q_blk = query[:, :, q0:q1, :].to(dtype=acc_dt)
        q_pos = torch.arange(q0, q1, device=dev, dtype=torch.int64)
        m_i = torch.full((bsz, n_q, q1 - q0, 1), -torch.inf, device=dev, dtype=acc_dt)
        l_i = torch.zeros((bsz, n_q, q1 - q0, 1), device=dev, dtype=acc_dt)
        o_i = torch.zeros((bsz, n_q, q1 - q0, head_dim), device=dev, dtype=acc_dt)

        k_lim = min(q1, t_k)
        for k0 in range(0, k_lim, k_tile):
            k1 = min(k0 + k_tile, k_lim)
            k_blk = k_exp[:, :, k0:k1, :].to(dtype=acc_dt)
            v_blk = v_exp[:, :, k0:k1, :].to(dtype=acc_dt)
            k_pos = torch.arange(k0, k1, device=dev, dtype=torch.int64)

            scores = torch.matmul(q_blk, k_blk.transpose(-2, -1)) * scale_f
            causal = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [Q, K]
            if mask_2d is not None:
                allow = causal.unsqueeze(0).unsqueeze(0) & mask_2d[:, k0:k1].unsqueeze(1).unsqueeze(2)
            else:
                allow = causal.unsqueeze(0).unsqueeze(0).expand(bsz, 1, q1 - q0, k1 - k0)
            scores_m = torch.where(allow, scores, torch.full_like(scores, -torch.inf))

            blk_max = scores_m.amax(dim=-1, keepdim=True)
            has_any = torch.isfinite(blk_max)
            new_m = torch.where(has_any, torch.maximum(m_i, blk_max), m_i)
            safe_new_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))
            alpha = torch.where(
                torch.isfinite(m_i) & torch.isfinite(new_m),
                torch.exp((m_i - safe_new_m).clamp_max(0.0)),
                torch.zeros_like(m_i),
            )
            p = torch.where(
                allow & torch.isfinite(new_m),
                torch.exp((scores_m - safe_new_m).clamp_max(0.0)),
                torch.zeros_like(scores_m),
            )
            l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
            o_i = o_i * alpha + torch.matmul(p, v_blk)
            m_i = new_m

        out[:, :, q0:q1, :] = (o_i / l_i.clamp_min(1e-30)).to(dtype=orig_dt)

    return out.transpose(1, 2).contiguous(), None


_CHORD_V80_TILED_ATTN_NAME = "chord_v80_tiled_causal"


def _build_hf_causal_lm_feature_provider_v80(
    model: Any,
    stage_ids: Sequence[int],
    *,
    device: torch.device,
    cache_budget_bytes: int = 512 * 1024 * 1024,
) -> StageFeatureProviderV80:
    """Real HF text-backbone feature provider (`§4.23`, `B16`, `B17`):
    - Runs ONLY the unwrapped base text backbone (NEVER `lm_head` -> ZERO `[B, T, V]` logits!),
    - Bypasses HF's quadratic `[B, 1, T, T]` `create_causal_mask` AND dispatches attention through
      exact block-tiled online-softmax `"chord_v80_tiled_causal"` (`0` `[B, H, T, T]` scores,
      `0` `[B, 1, T, T]` masks, `0` per-forward host `.item()` syncs!),
    - Maps Hub stages 1-to-1 to exact residual-stream boundaries (`0` = pre-L0, `2l+1` = post-mixer/pre-FFN
      via `layers[l].post_attention_layernorm` input, `2l+2` = post-FFN via `layers[l]` output),
    - Fails closed if ANY requested `stage_id` exceeds `2 * num_hidden_layers` (ZERO silent duplication!),
    - Restores original `_attn_implementation` and removes every hook unconditionally in `finally:`."""
    dev = _canonicalize_device_v80(device)
    backbone, layers = _resolve_hf_text_backbone_v80(model)
    n_layers = len(layers)
    max_stage = 2 * n_layers
    allowed_stages: set[int] = set()
    for sid in stage_ids:
        si = _check_int(sid, "stage_id", min_val=0, max_val=max_stage)
        allowed_stages.add(si)
    if not allowed_stages:
        raise ValueError("stage_ids must be non-empty")

    for l_idx in range(n_layers):
        lay = layers[l_idx]
        if (2 * l_idx + 1) in allowed_stages and not (hasattr(lay, "post_attention_layernorm") or hasattr(lay, "mlp")):
            raise ValueError(
                f"Backbone layer {l_idx} ({type(lay).__name__}) lacks post_attention_layernorm/mlp "
                f"required for Hub stage {2 * l_idx + 1}"
            )

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS[_CHORD_V80_TILED_ATTN_NAME] = _chord_v80_tiled_causal_attention_fn
    ordered_stages = sorted(allowed_stages)
    stage_pos = {s: idx for idx, s in enumerate(ordered_stages)}
    cap_bytes = max(0, int(cache_budget_bytes))
    stage_cache: dict[tuple[int, int], Tensor] = {}
    cache_order: list[tuple[int, int]] = []
    cache_used_bytes = [0]

    def _evict_to_budget() -> None:
        while cache_order and cache_used_bytes[0] > cap_bytes:
            old_k = cache_order.pop(0)
            old_t = stage_cache.pop(old_k, None)
            if old_t is not None:
                cache_used_bytes[0] -= int(old_t.numel()) * int(old_t.element_size())

    @torch.no_grad()
    def _provider(stage_id: int, batch: CalibrationTokenBatchV80) -> Tensor:
        si = _check_int(stage_id, "stage_id", min_val=0, max_val=max_stage)
        if si not in allowed_stages:
            raise ValueError(
                f"Requested stage_id={si} was not registered in validated stage_ids={sorted(allowed_stages)}"
            )
        in_ids = batch.input_ids.to(device=dev)
        use_cache = (cap_bytes > 0) and (not _is_fake_tensor_v80(in_ids))
        batch_key = id(batch)
        if use_cache:
            hit = stage_cache.get((batch_key, si))
            if hit is not None:
                return hit

        if use_cache:
            hid_est = int(getattr(getattr(backbone, "config", None), "hidden_size", 1024) or 1024)
            est_stage_bytes = max(1, int(in_ids.numel()) * hid_est * 2)
            group_cap = max(1, min(len(ordered_stages), cap_bytes // max(est_stage_bytes, 1)))
            pos_i = stage_pos[si]
            group_sids = [
                s for s in ordered_stages[pos_i : pos_i + group_cap] if (batch_key, s) not in stage_cache
            ] or [si]
        else:
            group_sids = [si]

        captured: dict[int, Tensor] = {}
        handles: list[Any] = []
        saved_impls: list[tuple[Any, Any]] = []

        def _unwrap_tensor(obj: Any) -> Tensor:
            if isinstance(obj, Tensor):
                return obj
            if isinstance(obj, (tuple, list)) and len(obj) > 0 and isinstance(obj[0], Tensor):
                return obj[0]
            raise ValueError(f"Expected Tensor from layer hook, got {type(obj).__name__}")

        try:
            # Temporarily switch backbone & layer configs to exact block-tiled causal attention (`B17`)
            seen_cfgs: set[int] = set()
            for mod_obj in (backbone, *layers):
                c_obj = getattr(mod_obj, "config", None)
                if c_obj is not None and id(c_obj) not in seen_cfgs:
                    seen_cfgs.add(id(c_obj))
                    saved_impls.append((c_obj, getattr(c_obj, "_attn_implementation", None)))
                    c_obj._attn_implementation = _CHORD_V80_TILED_ATTN_NAME
                sa_obj = getattr(mod_obj, "self_attn", None)
                sa_cfg = getattr(sa_obj, "config", None) if sa_obj is not None else None
                if sa_cfg is not None and id(sa_cfg) not in seen_cfgs:
                    seen_cfgs.add(id(sa_cfg))
                    saved_impls.append((sa_cfg, getattr(sa_cfg, "_attn_implementation", None)))
                    sa_cfg._attn_implementation = _CHORD_V80_TILED_ATTN_NAME

            for gs in group_sids:
                if gs == 0:

                    def _pre_l0(_mod: Any, args: Any, kwargs: Any = None, _gs: int = gs) -> None:
                        if args and isinstance(args[0], Tensor):
                            captured[_gs] = args[0]
                        elif isinstance(kwargs, Mapping) and isinstance(kwargs.get("hidden_states"), Tensor):
                            captured[_gs] = kwargs["hidden_states"]

                    handles.append(layers[0].register_forward_pre_hook(_pre_l0, with_kwargs=True))
                elif gs % 2 == 1:
                    l_idx = (gs - 1) // 2
                    target_mod = getattr(layers[l_idx], "post_attention_layernorm", None) or layers[l_idx].mlp

                    def _pre_ffn(_mod: Any, args: Any, _gs: int = gs) -> None:
                        captured[_gs] = _unwrap_tensor(args)

                    handles.append(target_mod.register_forward_pre_hook(_pre_ffn))
                else:
                    l_idx = (gs // 2) - 1

                    def _post_layer(_mod: Any, _inp: Any, out: Any, _gs: int = gs) -> None:
                        captured[_gs] = _unwrap_tensor(out)

                    handles.append(layers[l_idx].register_forward_hook(_post_layer))

            att_2d = batch.attention_mask.to(device=dev, dtype=torch.bool) if batch.has_padding else None
            # ZERO host syncs (`B17`): bypass HF's `[B, 1, T, T]` `create_causal_mask` completely!
            b_cfg = getattr(backbone, "config", None)
            layer_types = getattr(b_cfg, "layer_types", None)
            if layer_types is not None:
                # Qwen3.5 / hybrid text backbone accepts dict `attention_mask` -> skips `create_causal_mask`!
                mask_dict: dict[str, Tensor | None] = {
                    "full_attention": att_2d,
                    "linear_attention": att_2d,
                }
                for lt in set(layer_types):
                    mask_dict.setdefault(str(lt), att_2d)
                backbone(
                    input_ids=in_ids,
                    attention_mask=mask_dict,
                    output_hidden_states=False,
                    use_cache=False,
                    return_dict=True,
                )
            elif hasattr(backbone, "embed_tokens") and hasattr(backbone, "rotary_emb"):
                # Standard Qwen2/Llama decoder stack: embed -> rotary -> layers directly (0 `[B,1,T,T]` mask!)
                hidden = backbone.embed_tokens(in_ids)
                t_len = int(in_ids.shape[1])
                pos_ids = torch.arange(t_len, device=dev, dtype=torch.int64).unsqueeze(0)
                pos_emb = backbone.rotary_emb(hidden, pos_ids)
                stop_layer = max(0 if gs == 0 else ((gs - 1) // 2) for gs in group_sids)
                for l_i in range(stop_layer + 1):
                    out_l = layers[l_i](
                        hidden,
                        attention_mask=att_2d,
                        position_ids=pos_ids,
                        position_embeddings=pos_emb,
                        use_cache=False,
                    )
                    hidden = _unwrap_tensor(out_l)
            else:
                call_kwargs: dict[str, Any] = {
                    "input_ids": in_ids,
                    "output_hidden_states": False,
                    "use_cache": False,
                    "return_dict": True,
                }
                if att_2d is not None:
                    call_kwargs["attention_mask"] = att_2d
                backbone(**call_kwargs)
        finally:
            for h in handles:
                h.remove()
            for c_obj, old_impl in saved_impls:
                c_obj._attn_implementation = old_impl

        if si not in captured:
            raise RuntimeError(f"HF backbone hook failed to capture features for stage_id={si}")
        out_feat = captured[si].detach().to(device=dev)
        if use_cache:
            for gs, feat_t in captured.items():
                det = feat_t.detach().to(device=dev)
                n_b = int(det.numel()) * int(det.element_size())
                if n_b <= cap_bytes:
                    ck = (batch_key, gs)
                    if ck not in stage_cache:
                        stage_cache[ck] = det
                        cache_order.append(ck)
                        cache_used_bytes[0] += n_b
            _evict_to_budget()
        return out_feat

    return _provider
