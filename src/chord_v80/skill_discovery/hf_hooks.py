# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Transformers 5.27.1 cache-clean HF hooks, branch-isolated counterfactual replay & decode."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.skill_discovery.dev_manifest import (
    format_dev_task_prompt_v80,
    normalize_dev_test_setup_v80,
)
from chord_v80.skill_discovery.sandbox_eval import (
    extract_python_completion_v80,
    run_python_unittest_isolated_v80,
    strip_eos_and_decode_v80,
)
from chord_v80.skill_discovery.static_graph_engine import (
    StaticCUDAGraphDecoderV80,
    chunked_completion_ce_loss_v80,
    chunked_greedy_argmax_step_v80,
)
from chord_v80.skill_discovery.synthetic_models import discover_decoder_projections_v80


def _call_backbone_v80(
    backbone: nn.Module,
    input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
    cache_obj: Any = None,
    cache_position: Tensor | None = None,
    use_cache: bool = False,
) -> Any:
    """Invoke HF backbone cleanly on Transformers 5.27.1 (``cache=`` without deprecation warnings, B12)."""
    params = inspect.signature(backbone.forward).parameters
    kw: dict[str, Any] = {"input_ids": input_ids}
    if "use_cache" in params:
        kw["use_cache"] = bool(use_cache)
    if "return_dict" in params:
        kw["return_dict"] = True
    if attention_mask is not None and "attention_mask" in params:
        kw["attention_mask"] = attention_mask
    if cache_position is not None and "cache_position" in params:
        kw["cache_position"] = cache_position
    if cache_obj is not None:
        if "cache" in params:
            kw["cache"] = cache_obj
        elif "past_key_values" in params:
            kw["past_key_values"] = cache_obj
    return backbone(**kw)


def _extract_hidden_and_cache(out: Any) -> tuple[Tensor, Any]:
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    if hasattr(out, "cache"):
        return hidden, out.cache
    if hasattr(out, "past_key_values"):
        return hidden, out.past_key_values
    if isinstance(out, tuple) and len(out) > 1:
        return hidden, out[1]
    return hidden, None


def extract_hf_backbone_hidden_v80(
    model: nn.Module,
    input_ids: Tensor,
    *,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Run ONLY the decoder backbone with explicit ``attention_mask`` (zero ``[B, T, V]`` alloc)."""
    if hasattr(model, "forward_hidden"):
        return model.forward_hidden(input_ids, attention_mask=attention_mask)
    info = discover_decoder_projections_v80(model)
    out = _call_backbone_v80(info["backbone"], input_ids, attention_mask=attention_mask, use_cache=False)
    hidden, _ = _extract_hidden_and_cache(out)
    return hidden


@torch.no_grad()
def capture_layer_site_io_v80(
    model: nn.Module,
    input_ids: Tensor,
    layer_indices: Sequence[int],
    *,
    attention_mask: Tensor | None = None,
    capture_inputs: bool = True,
    capture_outputs: bool = True,
    branches: Sequence[str] = ("mixer", "ffn"),
) -> tuple[Tensor, dict[tuple[int, str], dict[str, Tensor]]]:
    """Capture mixer (``o_proj``/``out_proj``) & FFN (``down_proj``) I/O in one masked pass."""
    info = discover_decoder_projections_v80(model)
    sites = info["sites"]
    br_set = set(branches)
    captured: dict[tuple[int, str], dict[str, Tensor]] = {}
    handles: list[Any] = []

    def _make_hook(key: tuple[int, str]) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
        def _hook(_mod: nn.Module, inp: tuple[Any, ...], out: Any) -> None:
            rec: dict[str, Tensor] = {}
            if capture_inputs and len(inp) > 0 and isinstance(inp[0], Tensor):
                rec["x"] = inp[0].detach()
            if capture_outputs:
                out_t = out[0] if isinstance(out, tuple) else out
                if isinstance(out_t, Tensor):
                    rec["y"] = out_t.detach()
            captured[key] = rec

        return _hook

    try:
        for l_idx in sorted({int(i) for i in layer_indices}):
            meta = sites[l_idx]
            if "mixer" in br_set:
                m_mod = getattr(meta["mixer_parent"], meta["mixer_attr"])
                handles.append(m_mod.register_forward_hook(_make_hook((l_idx, "mixer"))))
            if "ffn" in br_set:
                f_mod = getattr(meta["ffn_parent"], meta["ffn_attr"])
                handles.append(f_mod.register_forward_hook(_make_hook((l_idx, "ffn"))))
        hidden = extract_hf_backbone_hidden_v80(model, input_ids, attention_mask=attention_mask)
    finally:
        for h in handles:
            h.remove()
    return hidden, captured


def _ffn_entry_module_v80(site: Mapping[str, Any]) -> nn.Module:
    """Resolve the exact FFN branch-entry module (pre-FFN layernorm if present, else MLP block)."""
    layer = site["layer_module"]
    if site.get("ffn_norm_attr") and hasattr(layer, str(site["ffn_norm_attr"])):
        return getattr(layer, str(site["ffn_norm_attr"]))
    if site.get("ffn_block_attr") and hasattr(layer, str(site["ffn_block_attr"])):
        return getattr(layer, str(site["ffn_block_attr"]))
    return site["ffn_parent"]


@torch.no_grad()
def capture_counterfactual_branch_replay_v80(
    mod_base: nn.Module,
    mod_coder: nn.Module,
    input_ids: Tensor,
    layer_indices: Sequence[int],
    *,
    attention_mask: Tensor | None = None,
    natural_layers: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Capture TRUE branch-isolated counterfactuals ``F^C_mix(H_B)`` & ``F^C_ffn(H_B_mid)`` (B03/B15).

    Injects Base's layer-entry ``H_B^(l)`` for mixer counterfactuals and separately injects Base's
    post-mixer FFN-entry residual ``H_B_mid^(l)`` directly into Coder's FFN sub-block (pre-FFN norm
    + MLP) so Coder's mixer NEVER confounds FFN branch-local displacements!
    """
    idxs = sorted({int(i) for i in layer_indices})
    nat_idxs = sorted({int(i) for i in (natural_layers if natural_layers is not None else idxs)})
    b_sites = discover_decoder_projections_v80(mod_base)["sites"]
    c_sites = discover_decoder_projections_v80(mod_coder)["sites"]

    # 1. Natural Base pass: capture outputs ONLY (no huge input-x captures) + exact branch-entry states
    base_mix_in: dict[int, Tensor] = {}
    base_ffn_in: dict[int, Tensor] = {}
    pre_h: list[Any] = []

    def _cap_store(store: dict[int, Tensor], l_i: int) -> Callable[[nn.Module, tuple[Any, ...]], None]:
        def _pre(_m: nn.Module, inp: tuple[Any, ...]) -> None:
            if len(inp) > 0 and isinstance(inp[0], Tensor):
                store[l_i] = inp[0].detach().clone()

        return _pre

    try:
        for l_i in idxs:
            pre_h.append(b_sites[l_i]["layer_module"].register_forward_pre_hook(_cap_store(base_mix_in, l_i)))
            pre_h.append(_ffn_entry_module_v80(b_sites[l_i]).register_forward_pre_hook(_cap_store(base_ffn_in, l_i)))
        hb_seq, cap_base = capture_layer_site_io_v80(
            mod_base, input_ids, idxs, attention_mask=attention_mask, capture_inputs=False, capture_outputs=True
        )
    finally:
        for h in pre_h:
            h.remove()
    if len(base_mix_in) != len(idxs) or len(base_ffn_in) != len(idxs):
        raise RuntimeError(
            f"Counterfactual branch-entry hooks failed to fire for all {len(idxs)} layers "
            f"(mixer={len(base_mix_in)}, ffn={len(base_ffn_in)})"
        )

    # 2. Natural Coder pass (only requested natural_layers, outputs ONLY)
    hc_seq, cap_coder_nat = capture_layer_site_io_v80(
        mod_coder, input_ids, nat_idxs, attention_mask=attention_mask, capture_inputs=False, capture_outputs=True
    )

    def _inject_from(
        store: dict[int, Tensor], l_i: int
    ) -> Callable[[nn.Module, tuple[Any, ...]], tuple[Any, ...] | None]:
        def _pre(_m: nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...] | None:
            if l_i in store and len(inp) > 0 and isinstance(inp[0], Tensor):
                t_in = store[l_i].to(device=inp[0].device, dtype=inp[0].dtype)
                return (t_in, *inp[1:])
            return None

        return _pre

    # 3a. Counterfactual Mixer-on-H_B pass
    mix_h: list[Any] = []
    try:
        for l_i in idxs:
            mix_h.append(c_sites[l_i]["layer_module"].register_forward_pre_hook(_inject_from(base_mix_in, l_i)))
        _, cap_mix_cf = capture_layer_site_io_v80(
            mod_coder, input_ids, idxs, attention_mask=attention_mask,
            capture_inputs=False, capture_outputs=True, branches=("mixer",),
        )
    finally:
        for h in mix_h:
            h.remove()
    base_mix_in.clear()

    # 3b. Counterfactual FFN-on-H_B_mid pass (completely isolated from Coder's mixer!)
    ffn_h: list[Any] = []
    try:
        for l_i in idxs:
            ffn_h.append(_ffn_entry_module_v80(c_sites[l_i]).register_forward_pre_hook(_inject_from(base_ffn_in, l_i)))
        _, cap_ffn_cf = capture_layer_site_io_v80(
            mod_coder, input_ids, idxs, attention_mask=attention_mask,
            capture_inputs=False, capture_outputs=True, branches=("ffn",),
        )
    finally:
        for h in ffn_h:
            h.remove()
    base_ffn_in.clear()

    cap_coder_on_hb = {**cap_mix_cf, **cap_ffn_cf}
    return {
        "hb_seq": hb_seq,
        "hc_seq": hc_seq,
        "base_io": cap_base,
        "coder_on_hb": cap_coder_on_hb,
        "coder_on_hc": cap_coder_nat,
    }


@torch.no_grad()
def evaluate_pathway_swap_nll_v80(
    mod_base: nn.Module,
    mod_coder: nn.Module,
    input_ids: Tensor,
    target_mask: Tensor,
    *,
    attention_mask: Tensor | None = None,
    vocab_chunk_size: int = 16384,
    scored_bytes: float | None = None,
) -> dict[str, float]:
    """Measure genuine Base / complete-Mixer / complete-FFN / Both swapped completion NLLs (B03)."""
    b_info = discover_decoder_projections_v80(mod_base)
    c_info = discover_decoder_projections_v80(mod_coder)
    lm_w = b_info["lm_head"].weight
    lm_b = getattr(b_info["lm_head"], "bias", None)
    tgt = input_ids[:, 1:].reshape(-1)
    t_msk = target_mask[:, 1:].reshape(-1)
    n_tok = float(t_msk.to(torch.float64).sum().clamp_min(1.0).item())
    n_byt = float(scored_bytes) if (scored_bytes is not None and scored_bytes > 0.0) else n_tok

    def _eval_cur() -> float:
        h = extract_hf_backbone_hidden_v80(mod_base, input_ids, attention_mask=attention_mask)
        ce_tok = float(
            chunked_completion_ce_loss_v80(
                h[:, :-1, :].reshape(-1, int(h.shape[-1])),
                tgt, t_msk, lm_w, lm_bias=lm_b, vocab_chunk_size=vocab_chunk_size,
            ).item()
        )
        return ce_tok * (n_tok / n_byt)

    s_base = _eval_cur()
    scores: dict[str, float] = {"base": s_base}
    b_sites, c_sites = b_info["sites"], c_info["sites"]

    def _swap_attr(saved: list[tuple[nn.Module, str, Any]], bp: nn.Module, ba: str, cp: nn.Module, ca: str) -> None:
        saved.append((bp, ba, getattr(bp, ba)))
        setattr(bp, ba, getattr(cp, ca))

    def _swap_branch(
        saved: list[tuple[nn.Module, str, Any]], bs: Mapping[str, Any], cs: Mapping[str, Any], pfx: str
    ) -> None:
        blk_k, nrm_k = f"{pfx}_block_attr", f"{pfx}_norm_attr"
        if bs.get(blk_k) and cs.get(blk_k):
            _swap_attr(saved, bs["layer_module"], bs[blk_k], cs["layer_module"], cs[blk_k])
            if bs.get(nrm_k) and cs.get(nrm_k):
                _swap_attr(saved, bs["layer_module"], bs[nrm_k], cs["layer_module"], cs[nrm_k])
        else:
            _swap_attr(saved, bs[f"{pfx}_parent"], bs[f"{pfx}_attr"], cs[f"{pfx}_parent"], cs[f"{pfx}_attr"])

    for mode, swap_mix, swap_ffn in (("mixer", True, False), ("ffn", False, True), ("both", True, True)):
        saved: list[tuple[nn.Module, str, Any]] = []
        try:
            for bs, cs in zip(b_sites, c_sites, strict=True):
                if swap_mix:
                    _swap_branch(saved, bs, cs, "mixer")
                if swap_ffn:
                    _swap_branch(saved, bs, cs, "ffn")
            scores[mode] = _eval_cur()
        finally:
            for parent, attr, orig in reversed(saved):
                setattr(parent, attr, orig)
    return scores


@torch.no_grad()
def forward_with_residual_injections_v80(
    model: nn.Module,
    input_ids: Tensor,
    injections: Mapping[tuple[int, str], Tensor],
    *,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Execute one masked backbone pass adding causal ``injections[(layer, branch)]`` into outputs."""
    sites = discover_decoder_projections_v80(model)["sites"]
    handles: list[Any] = []

    def _make_add_hook(delta: Tensor) -> Callable[[nn.Module, tuple[Any, ...], Any], Any]:
        def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> Any:
            if isinstance(out, tuple):
                t0 = out[0] + delta.to(device=out[0].device, dtype=out[0].dtype)
                return (t0, *out[1:])
            return out + delta.to(device=out.device, dtype=out.dtype)

        return _hook

    try:
        for (l_idx, branch), delta in sorted(injections.items()):
            meta = sites[int(l_idx)]
            parent = meta["mixer_parent"] if branch == "mixer" else meta["ffn_parent"]
            attr = meta["mixer_attr"] if branch == "mixer" else meta["ffn_attr"]
            handles.append(getattr(parent, attr).register_forward_hook(_make_add_hook(delta)))
        return extract_hf_backbone_hidden_v80(model, input_ids, attention_mask=attention_mask)
    finally:
        for h in handles:
            h.remove()


def _make_cache_snapshot_restore_v80(state: dict[str, Any]) -> tuple[Callable[[], Any], Callable[[Any], None]]:
    """Build exact in-place snapshot/restore callbacks for HF StaticCache & Qwen3.5 GDN caches (B13)."""

    def _collect_entries(obj: Any, seen: set[int], out: list[tuple[str, Any, Any, Any, Any]]) -> None:
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, Tensor):
                    out.append(("dict_tensor", obj, k, v, v.detach().clone()))
                elif isinstance(v, (bool, int, float)):
                    out.append(("dict_scalar", obj, k, v, v))
                else:
                    _collect_entries(v, seen, out)
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                if isinstance(v, Tensor):
                    out.append(("list_tensor", obj, idx, v, v.detach().clone()))
                else:
                    _collect_entries(v, seen, out)
        elif hasattr(obj, "__dict__"):
            for attr, v in vars(obj).items():
                if isinstance(v, Tensor):
                    out.append(("attr_tensor", obj, attr, v, v.detach().clone()))
                elif isinstance(v, (bool, int, float)):
                    out.append(("attr_scalar", obj, attr, v, v))
                elif isinstance(v, (dict, list)) or hasattr(v, "__dict__"):
                    _collect_entries(v, seen, out)

    def _snapshot() -> Any:
        entries: list[tuple[str, Any, Any, Any, Any]] = []
        _collect_entries(state["cache"], set(), entries)
        return (state["cache"], entries)

    def _restore(snap: Any) -> None:
        orig_cache, entries = snap
        state["cache"] = orig_cache
        for kind, parent, key, orig_obj, saved in entries:
            if kind == "dict_tensor":
                orig_obj.copy_(saved)
                parent[key] = orig_obj
            elif kind == "list_tensor":
                orig_obj.copy_(saved)
                parent[key] = orig_obj
            elif kind == "attr_tensor":
                orig_obj.copy_(saved)
                setattr(parent, key, orig_obj)
            elif kind == "dict_scalar":
                parent[key] = saved
            elif kind == "attr_scalar":
                setattr(parent, key, saved)

    return _snapshot, _restore


def _encode_prompt_ids(tokenizer: Any, prompt: str, *, max_len: int, device: torch.device) -> Tensor:
    ids = [int(t) for t in tokenizer.encode(prompt, add_special_tokens=False)]
    if not ids:
        eos = getattr(tokenizer, "eos_token_id", 0)
        ids = [0 if eos is None else int(eos)]
    return torch.tensor([ids[-max_len:]], dtype=torch.int64, device=device)


@torch.no_grad()
def greedy_decode_zero_mv_v80(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    vocab_chunk_size: int,
    device: torch.device,
    max_prompt_tokens: int = 384,
) -> str:
    """Zero-``[B, V]`` cached greedy decode separating prefill tok-0 from warmup-safe CUDAGraph steps (B13)."""
    if int(max_new_tokens) < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    info = discover_decoder_projections_v80(model)
    lm_w = info["lm_head"].weight
    lm_b = getattr(info["lm_head"], "bias", None)
    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_id = int(eos_raw) if eos_raw is not None else None
    prompt_ids = _encode_prompt_ids(tokenizer, prompt, max_len=max_prompt_tokens, device=device)
    p_len = int(prompt_ids.shape[1])

    if hasattr(model, "forward_hidden"):
        buf = torch.zeros((1, p_len + int(max_new_tokens)), dtype=torch.int64, device=device)
        buf[:, :p_len] = prompt_ids
        h_pre = model.forward_hidden(buf[:, :p_len])
        tok0 = chunked_greedy_argmax_step_v80(h_pre[:, -1, :], lm_w, lm_bias=lm_b, vocab_chunk_size=vocab_chunk_size)
        tok0_int = int(tok0[0].item())
        if int(max_new_tokens) == 1 or (eos_id is not None and tok0_int == eos_id):
            return strip_eos_and_decode_v80(tokenizer, [tok0_int])

        def _syn_step(ids_in: Tensor, pos_in: Tensor) -> Tensor:
            idx_cur = int(pos_in[0, 0].item())
            buf[:, idx_cur] = ids_in[:, 0]
            return model.forward_hidden(buf[:, : idx_cur + 1])[:, -1, :]

        dec = StaticCUDAGraphDecoderV80(
            _syn_step, lm_w, lm_bias=lm_b, vocab_chunk_size=vocab_chunk_size, use_cuda_graph=False
        )
        gen_rest = dec.generate(
            tok0, torch.full((1,), p_len, dtype=torch.int64, device=device),
            max_new_tokens=int(max_new_tokens) - 1, eos_token_id=eos_id,
        )
        return strip_eos_and_decode_v80(tokenizer, [tok0_int] + [int(x) for x in gen_rest[0].tolist()])

    # Real HF Transformers 5.27.1 path: prefill tok0 separately, then homogeneous warmup-safe graph steps!
    backbone = info["backbone"]
    total_cap = p_len + int(max_new_tokens) + 1
    static_cache: Any = None
    if hasattr(model, "config"):
        try:
            from transformers import StaticCache  # type: ignore[import-untyped]

            static_cache = StaticCache(config=model.config, max_cache_len=total_cap)
        except Exception:
            static_cache = None

    pre_pos = torch.arange(p_len, dtype=torch.int64, device=device)
    if static_cache is not None:
        try:
            prefill_out = _call_backbone_v80(
                backbone, prompt_ids, cache_obj=static_cache, cache_position=pre_pos, use_cache=True
            )
            h_pre, cache_obj = _extract_hidden_and_cache(prefill_out)
            if cache_obj is None:
                cache_obj = static_cache
        except Exception:
            static_cache = None
            prefill_out = _call_backbone_v80(backbone, prompt_ids, use_cache=True)
            h_pre, cache_obj = _extract_hidden_and_cache(prefill_out)
    else:
        prefill_out = _call_backbone_v80(backbone, prompt_ids, use_cache=True)
        h_pre, cache_obj = _extract_hidden_and_cache(prefill_out)
    if cache_obj is None:
        raise RuntimeError("HF backbone prefill with use_cache=True returned empty cache (B12)")

    tok0 = chunked_greedy_argmax_step_v80(h_pre[:, -1, :], lm_w, lm_bias=lm_b, vocab_chunk_size=vocab_chunk_size)
    tok0_int = int(tok0[0].item())
    if int(max_new_tokens) == 1 or (eos_id is not None and tok0_int == eos_id):
        return strip_eos_and_decode_v80(tokenizer, [tok0_int])

    state: dict[str, Any] = {"cache": cache_obj}
    snap_fn, rest_fn = _make_cache_snapshot_restore_v80(state)
    use_graph_on_cuda = static_cache is not None

    def _hf_step(ids_in: Tensor, pos_in: Tensor) -> Tensor:
        out = _call_backbone_v80(
            backbone, ids_in, cache_obj=state["cache"], cache_position=pos_in.view(-1), use_cache=True
        )
        h_s, next_c = _extract_hidden_and_cache(out)
        if next_c is not None:
            state["cache"] = next_c
        return h_s[:, -1, :]

    dec = StaticCUDAGraphDecoderV80(
        _hf_step, lm_w, lm_bias=lm_b, vocab_chunk_size=vocab_chunk_size,
        use_cuda_graph=use_graph_on_cuda, snapshot_state_fn=snap_fn, restore_state_fn=rest_fn,
    )
    gen_rest = dec.generate(
        tok0, torch.full((1,), p_len, dtype=torch.int64, device=device),
        max_new_tokens=int(max_new_tokens) - 1, eos_token_id=eos_id,
    )
    return strip_eos_and_decode_v80(tokenizer, [tok0_int] + [int(x) for x in gen_rest[0].tolist()])


def _default_sandbox_eval_v80(
    prompt_header: str,
    generated_text: str,
    task: Mapping[str, Any],
) -> tuple[bool, bool, str]:
    candidate = extract_python_completion_v80(prompt_header, generated_text)
    setup = normalize_dev_test_setup_v80(task)
    res = run_python_unittest_isolated_v80(candidate, list(task["test_list"]), test_setup_code=setup)
    return bool(res["passed"]), bool(res["syntax_valid"]), candidate


@torch.no_grad()
def evaluate_dev_functional_tasks_v80(
    model: nn.Module,
    tokenizer: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int,
    vocab_chunk_size: int,
    device: torch.device,
    sandbox_eval_fn: Callable[[str, str, Mapping[str, Any]], tuple[bool, bool, str]] | None = None,
    poll_stop_fn: Callable[[int], None] | None = None,
) -> tuple[list[bool], list[bool], list[str]]:
    """Evaluate a development task panel (``donor_screen_val`` or ``functional_val`` ONLY)."""
    evaluator = sandbox_eval_fn if sandbox_eval_fn is not None else _default_sandbox_eval_v80
    passed_list: list[bool] = []
    syntax_list: list[bool] = []
    extracted_list: list[str] = []
    for idx, task in enumerate(tasks):
        if poll_stop_fn is not None:
            poll_stop_fn(idx)
        header, _ = format_dev_task_prompt_v80(task)
        gen_text = greedy_decode_zero_mv_v80(
            model, tokenizer, header, max_new_tokens=max_new_tokens, vocab_chunk_size=vocab_chunk_size, device=device
        )
        ok, syn_ok, cand = evaluator(header, gen_text, task)
        passed_list.append(bool(ok))
        syntax_list.append(bool(syn_ok))
        extracted_list.append(str(cand))
    return passed_list, syntax_list, extracted_list


@torch.no_grad()
def build_verified_donor_trajectories_v80(
    coder_model: nn.Module,
    coder_tok: Any,
    cal_tasks: Sequence[Mapping[str, Any]],
    *,
    max_tasks: int,
    max_new_tokens: int,
    vocab_chunk_size: int,
    device: torch.device,
    sandbox_eval_fn: Callable[[str, str, Mapping[str, Any]], tuple[bool, bool, str]] | None = None,
    poll_stop_fn: Callable[[int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate and sandbox-verify Coder donor trajectories on ``cal_train`` (NO silent fallback, B16)."""
    subset = list(cal_tasks[: max(1, int(max_tasks))])
    passed, syn_ok, candidates = evaluate_dev_functional_tasks_v80(
        coder_model, coder_tok, subset, max_new_tokens=max_new_tokens,
        vocab_chunk_size=vocab_chunk_size, device=device,
        sandbox_eval_fn=sandbox_eval_fn, poll_stop_fn=poll_stop_fn,
    )
    verified: list[dict[str, Any]] = []
    for task, ok, cand in zip(subset, passed, candidates, strict=True):
        if ok:
            header, _ = format_dev_task_prompt_v80(task)
            verified.append({"task_id": task["task_id"], "prompt_header": header, "full_code": cand, "ref_task": task})
    return verified, {
        "n_attempted": len(subset),
        "n_verified_pass": len(verified),
        "n_syntax_valid": sum(1 for x in syn_ok if x),
        "verified_task_ids": [r["task_id"] for r in verified],
    }
