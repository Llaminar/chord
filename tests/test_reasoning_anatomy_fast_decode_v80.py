# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Verification suite for #2684 fast decode: decode_logit_dtype, zero-copy GQA/GDN steps, and FP64 scoring lock."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.reasoning_anatomy.causal_patching import (
    run_single_layer_causal_sweep_gpu_v80,
    run_surgical_causal_patches_gpu_v80,
)
from chord_v80.reasoning_anatomy.cli import build_arg_parser_v80
from chord_v80.reasoning_anatomy.live_loader import build_live_observatory_config_v80
from chord_v80.reasoning_anatomy.mixer_ops import (
    prefill_full_attn_mixer_v80,
    prefill_gdn_mixer_v80,
    step_full_attn_mixer_v80,
    step_gdn_mixer_v80,
)
from chord_v80.reasoning_anatomy.stage1_eval import (
    batched_score_prefixes_gpu_v80,
    collect_stage1_for_budget_v80,
)
from chord_v80.reasoning_anatomy.stateful_decode import StatefulHybridDecoderV80, chunked_greedy_argmax_v80
from chord_v80.reasoning_anatomy.synthetic_model import (
    TinyObservatoryTokenizerV80,
    build_synthetic_teacher_student_pair_v80,
)
from chord_v80.reasoning_anatomy.types import (
    ReasoningObservatoryConfigV80,
    resolve_decode_logit_dtype_v80,
)


class _OpDtypeShapeAuditor(TorchDispatchMode):
    def __init__(self) -> None:
        self.records: list[tuple[str, tuple[int, ...] | None, torch.dtype | None]] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        out = func(*args, **(kwargs or {}))
        sh = tuple(int(s) for s in out.shape) if isinstance(out, torch.Tensor) else None
        dt = out.dtype if isinstance(out, torch.Tensor) else None
        self.records.append((str(func), sh, dt))
        return out


def test_resolve_decode_logit_dtype_and_config_validation_v80() -> None:
    """Verify decode_logit_dtype resolution, config defaults, serialization, and CLI flags."""
    for nm, dt in (
        ("bfloat16", torch.bfloat16),
        ("FLOAT16", torch.float16),
        (" float32 ", torch.float32),
        ("float64", torch.float64),
    ):
        assert resolve_decode_logit_dtype_v80(nm) == dt
        assert resolve_decode_logit_dtype_v80(dt) == dt

    with pytest.raises(ValueError, match="Unsupported decode_logit_dtype"):
        resolve_decode_logit_dtype_v80("fp8")
    with pytest.raises(ValueError, match="Unsupported decode_logit_dtype"):
        resolve_decode_logit_dtype_v80(torch.int64)

    cfg = ReasoningObservatoryConfigV80()
    cfg.validate()
    assert cfg.decode_logit_dtype == "float32"
    assert cfg.to_dict()["decode_logit_dtype"] == "float32"

    with pytest.raises(ValueError, match="Unsupported decode_logit_dtype"):
        ReasoningObservatoryConfigV80(decode_logit_dtype="int8").validate()

    cfg_live = build_live_observatory_config_v80(
        [128], batch_size=4, max_seq_len=256, vocab_chunk_size=32, early_stop_check_every=16,
        decode_logit_dtype="bfloat16",
    )
    assert cfg_live.early_stop_check_every == 16
    assert cfg_live.decode_logit_dtype == "bfloat16"

    parsed = build_arg_parser_v80().parse_args(
        ["--live-hf", "--early-stop-check-every", "16", "--decode-logit-dtype", "bfloat16"]
    )
    assert parsed.early_stop_check_every == 16
    assert parsed.decode_logit_dtype == "bfloat16"


def test_decode_logit_dtype_no_fp64_in_greedy_and_fp64_preserved_for_scoring_v80() -> None:
    """Greedy decode avoids FP64 Ozaki on BF16 models while dual-prefix KLD/LSE & causal patches remain exact FP64."""
    dev = torch.device("cpu")
    t_bf16, s_bf16 = build_synthetic_teacher_student_pair_v80(
        vocab_size=48, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.bfloat16, device=dev, seed=31
    )
    h_bf16 = torch.randn(2, 16, device=dev, dtype=torch.bfloat16)

    # Default compute_dtype=None -> FP32 on BF16 input; explicit bfloat16/float64 honored
    id_f32, val_f32 = chunked_greedy_argmax_v80(t_bf16.lm_head, h_bf16, vocab_size=48, vocab_chunk_size=12)
    assert val_f32.dtype == torch.float32
    ref_f32 = torch.nn.functional.linear(h_bf16.float(), t_bf16.lm_head.weight.float()).argmax(dim=-1)
    assert torch.equal(id_f32, ref_f32)

    id_bf16, val_bf16 = chunked_greedy_argmax_v80(
        t_bf16.lm_head, h_bf16, vocab_size=48, vocab_chunk_size=12, compute_dtype="bfloat16"
    )
    assert val_bf16.dtype == torch.bfloat16 and id_bf16.shape == (2,)

    id_f64, val_f64 = chunked_greedy_argmax_v80(
        t_bf16.lm_head, h_bf16, vocab_size=48, vocab_chunk_size=12, compute_dtype=torch.float64
    )
    assert val_f64.dtype == torch.float64 and id_f64.shape == (2,)

    # FP64 input preserves exact FP64 non-downcast automatically
    t_f64, _ = build_synthetic_teacher_student_pair_v80(
        vocab_size=48, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float64, device=dev, seed=31
    )
    dec_f64 = StatefulHybridDecoderV80(
        t_f64, max_seq_len=32, vocab_chunk_size=12, use_cuda_graph=False, decode_logit_dtype="float32"
    )
    h_f64 = torch.randn(2, 16, device=dev, dtype=torch.float64)
    assert dec_f64._effective_decode_logit_dtype(h_f64) == torch.float64
    _, val_keep = chunked_greedy_argmax_v80(t_f64.lm_head, h_f64, vocab_size=48, vocab_chunk_size=12)
    assert val_keep.dtype == torch.float64

    # BF16 greedy rollout MUST execute ZERO float64 ops under FakeTensorMode(cuda)
    t_fk, _ = build_synthetic_teacher_student_pair_v80(
        vocab_size=48, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float32, device=dev, seed=31
    )
    _, s_fk = build_synthetic_teacher_student_pair_v80(
        vocab_size=48, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float32, device=dev, seed=33
    )
    with FakeTensorMode(allow_non_fake_inputs=True) as fm:
        with fm:
            cdev = torch.device("cuda")
            tm = t_fk.to(device=cdev, dtype=torch.bfloat16)
            sm = s_fk.to(device=cdev, dtype=torch.bfloat16)
            t_dec = StatefulHybridDecoderV80(
                tm, max_seq_len=32, vocab_chunk_size=12, use_cuda_graph=False, decode_logit_dtype="float32"
            )
            s_dec = StatefulHybridDecoderV80(
                sm, max_seq_len=32, vocab_chunk_size=12, use_cuda_graph=False, decode_logit_dtype="bfloat16"
            )
            inp = torch.arange(8, device=cdev, dtype=torch.int64).view(2, 4)
            m2 = torch.ones((2, 4), device=cdev, dtype=torch.bool)

            # Per-token decode_step_graphed MUST execute ZERO float64 ops on BF16 models (both float32 & bfloat16 head)!
            c_t = t_dec.allocate_cache(2, device=cdev, dtype=torch.bfloat16)
            c_s = s_dec.allocate_cache(2, device=cdev, dtype=torch.bfloat16)
            _ = t_dec.prefill(inp, c_t)
            _ = s_dec.prefill(inp, c_s)
            tok0 = torch.tensor([1, 2], device=cdev, dtype=torch.int64)
            act0 = torch.ones((2,), device=cdev, dtype=torch.bool)
            with _OpDtypeShapeAuditor() as aud_step:
                nt_t, val_t = t_dec.decode_step_graphed(tok0, c_t, active_mask=act0)
                nt_s, val_s = s_dec.decode_step_graphed(tok0, c_s, active_mask=act0)
            assert nt_t.shape == (2,) and val_t.dtype == torch.float32
            assert nt_s.shape == (2,) and val_s.dtype == torch.bfloat16
            f64_step_ops = [r for r in aud_step.records if r[2] == torch.float64]
            assert f64_step_ops == [], f"Unexpected FP64 ops during BF16 decode step: {f64_step_ops[:5]}"

            with _OpDtypeShapeAuditor() as aud_gen:
                _ = t_dec.generate_batched_gpu(inp, None, max_new_tokens=3, eos_token_id=None, dtype=torch.bfloat16)
                _ = s_dec.generate_batched_gpu(inp, None, max_new_tokens=3, eos_token_id=None, dtype=torch.bfloat16)
            f64_vocab_ops = [r for r in aud_gen.records if r[2] == torch.float64 and r[1] and r[1][-1] == 12]
            assert f64_vocab_ops == [], f"Unexpected FP64 vocab-tile ops during BF16 greedy decode: {f64_vocab_ops[:5]}"

            # Dual-prefix scoring & surgical causal patches MUST still compute in exact FP64!
            with _OpDtypeShapeAuditor() as aud_sc:
                sc = batched_score_prefixes_gpu_v80(t_dec, s_dec, [(inp, m2)], vocab_chunk_size=12)[0]
            assert sc["kl_forward"].dtype == torch.float64
            assert any(r[2] == torch.float64 for r in aud_sc.records)

            t1, t2 = sc["teacher_top1_id"][:1, 0], sc["teacher_runnerup_id"][:1, 0]
            with _OpDtypeShapeAuditor() as aud_cp:
                _ = run_surgical_causal_patches_gpu_v80(
                    tm, sm, inp[:1, :3], inp[:1, 3], t1, t2, max_seq_len=32, vocab_chunk_size=12,
                    device=cdev, dtype=torch.bfloat16,
                )
                _ = run_single_layer_causal_sweep_gpu_v80(
                    tm, sm, inp[:1, :3], inp[:1, 3], t1, t2, max_seq_len=32, vocab_chunk_size=12,
                    device=cdev, dtype=torch.bfloat16,
                )
            assert any(r[2] == torch.float64 for r in aud_cp.records)


def test_zero_copy_gqa_and_gdn_decode_steps_no_kv_cast_and_exact_parity_v80() -> None:
    """Verify ZERO repeat_interleave / full-KV FP32 casts in FakeCUDA AND exact FP64/BF16 numerical parity."""
    # 1. Exact FP64 prefill-vs-step parity (with GQA rep > 1, t_lim slicing, inactive empty rows, return_attn_weights)
    dev = torch.device("cpu")
    t_f64, _ = build_synthetic_teacher_student_pair_v80(
        vocab_size=32, hidden_size=24, ffn_size=48, n_macro_blocks=1, dtype=torch.float64, device=dev, seed=41
    )
    gdn_mx = t_f64.macro_blocks[0].deltas[0].mixer
    attn_mx = t_f64.macro_blocks[0].attn.mixer
    assert attn_mx.num_q_heads > attn_mx.num_kv_heads and gdn_mx.num_v_heads > gdn_mx.num_k_heads

    torch.manual_seed(42)
    xn = torch.randn(2, 6, 24, dtype=torch.float64)
    mask = torch.tensor([[False, False, True, True, True, True], [True, True, True, True, True, True]])

    gs_p = torch.zeros(2, gdn_mx.num_v_heads, gdn_mx.head_v_dim, gdn_mx.head_k_dim, dtype=torch.float64)
    cs_p = torch.zeros(2, gdn_mx.qkv_dim, gdn_mx.conv_kernel_size, dtype=torch.float64)
    out_gp = prefill_gdn_mixer_v80(gdn_mx, xn, gs_p, cs_p, mask)

    gs_s = torch.zeros_like(gs_p)
    cs_s = torch.zeros_like(cs_p)
    out_gs = torch.cat(
        [step_gdn_mixer_v80(gdn_mx, xn[:, t : t + 1], gs_s, cs_s, active_mask=mask[:, t]) for t in range(6)], dim=1
    )
    assert float((out_gp[mask] - out_gs[mask]).abs().max().item()) < 1e-13
    assert float((gs_p - gs_s).abs().max().item()) < 1e-13

    kc_p = torch.zeros(2, attn_mx.num_kv_heads, 16, attn_mx.head_dim, dtype=torch.float64)
    vc_p = torch.zeros_like(kc_p)
    sp_p = torch.zeros(2, dtype=torch.int64)
    kv_p = torch.zeros(2, 16, dtype=torch.bool)
    out_ap = prefill_full_attn_mixer_v80(attn_mx, xn, kc_p, vc_p, sp_p, kv_p, mask)

    kc_s, vc_s = torch.zeros_like(kc_p), torch.zeros_like(vc_p)
    sp_s, kv_s = torch.zeros_like(sp_p), torch.zeros_like(kv_p)
    outs_a = []
    for t in range(6):
        act_t = mask[:, t]
        o_t = step_full_attn_mixer_v80(
            attn_mx, xn[:, t : t + 1], kc_s, vc_s, sp_s, kv_s, active_mask=act_t, t_lim=t + 1
        )
        assert isinstance(o_t, torch.Tensor)
        outs_a.append(o_t)
        pos_s = sp_s.clamp(0, 15).view(2, 1)
        kv_s.scatter_(1, pos_s, kv_s.gather(1, pos_s) | act_t.view(2, 1))
        sp_s.add_(act_t.to(dtype=torch.int64))
    out_as = torch.cat(outs_a, dim=1)
    assert float((out_ap[mask] - out_as[mask]).abs().max().item()) < 1e-13
    # Inactive row 0 at t=0 has zero valid KV -> strictly zero output (ZERO NaN!)
    assert torch.isfinite(out_as).all() and float(out_as[0, 0].abs().max().item()) == 0.0

    # return_attn_weights=True preserves full [B, n_q, t_max] shape even when t_lim < t_max
    o_w, aw = step_full_attn_mixer_v80(
        attn_mx, xn[:, :1], kc_s.clone(), vc_s.clone(), sp_s, kv_s, return_attn_weights=True, t_lim=7
    )
    assert o_w.shape == (2, 1, 24) and aw.shape == (2, attn_mx.num_q_heads, 16)
    assert float((aw.sum(dim=-1) - 1.0).abs().max().item()) < 1e-13

    # 2. FakeCUDA BF16 op audit: ZERO repeat_interleave, ZERO FP32 cast of KV cache or in_proj_a/b weights!
    t_bf16, _ = build_synthetic_teacher_student_pair_v80(
        vocab_size=32, hidden_size=24, ffn_size=48, n_macro_blocks=1, dtype=torch.bfloat16, device=dev, seed=43
    )
    with FakeTensorMode(allow_non_fake_inputs=True) as fm:
        with fm:
            cdev = torch.device("cuda")
            tm = t_bf16.to(device=cdev, dtype=torch.bfloat16)
            gdn_c = tm.macro_blocks[0].deltas[0].mixer
            att_c = tm.macro_blocks[0].attn.mixer
            x_c = torch.randn(4, 1, 24, device=cdev, dtype=torch.bfloat16)
            gs_c = torch.zeros(
                4, gdn_c.num_v_heads, gdn_c.head_v_dim, gdn_c.head_k_dim, device=cdev, dtype=torch.float32
            )
            cs_c = torch.zeros(4, gdn_c.qkv_dim, gdn_c.conv_kernel_size, device=cdev, dtype=torch.bfloat16)
            kc_c = torch.zeros(4, att_c.num_kv_heads, 64, att_c.head_dim, device=cdev, dtype=torch.bfloat16)
            vc_c = torch.zeros_like(kc_c)
            sp_c = torch.full((4,), 10, device=cdev, dtype=torch.int64)
            kv_c = torch.zeros(4, 64, device=cdev, dtype=torch.bool)
            kv_c[:, :10] = True

            with _OpDtypeShapeAuditor() as aud_gdn:
                _ = step_gdn_mixer_v80(gdn_c, x_c, gs_c, cs_c)
            # Zero repeat_interleave AND zero FP32 cast of [num_v_heads, hidden_size] weights
            bad_gdn = [
                r for r in aud_gdn.records
                if "repeat_interleave" in r[0]
                or ("_to_copy" in r[0] and r[1] == (gdn_c.num_v_heads, 24) and r[2] == torch.float32)
            ]
            assert bad_gdn == [], f"Unexpected GDN repeat_interleave/weight-cast ops: {bad_gdn}"

            for tl in (None, 16):
                with _OpDtypeShapeAuditor() as aud_att:
                    _ = step_full_attn_mixer_v80(att_c, x_c, kc_c, vc_c, sp_c, kv_c, t_lim=tl)
                bad_att = [
                    r for r in aud_att.records
                    if "repeat_interleave" in r[0]
                    or (
                        "_to_copy" in r[0]
                        and r[1] is not None
                        and len(r[1]) == 4
                        and r[1][-1] == att_c.head_dim
                        and r[1][2] >= 16
                    )
                ]
                assert bad_att == [], f"Unexpected Full-Attn KV cast/repeat ops (t_lim={tl}): {bad_att}"


def test_collect_stage1_precomputed_rollouts_parity_v80() -> None:
    """Verify collect_stage1_for_budget_v80 with precomputed rollouts matches direct rollout bit-identically."""
    dev = torch.device("cpu")
    t_mod, s_mod = build_synthetic_teacher_student_pair_v80(
        vocab_size=64, hidden_size=16, ffn_size=32, n_macro_blocks=1, dtype=torch.float64, device=dev, seed=51
    )
    tok = TinyObservatoryTokenizerV80(vocab_size=64)
    probs = [{"problem_id": "p0", "prompt_ids": [5, 11, 17], "gold_answer": "42"}]
    cfg = ReasoningObservatoryConfigV80(
        max_new_tokens_short=5, max_new_tokens_long=5, batch_size=2, max_seq_len=32,
        vocab_chunk_size=16, grassmann_ks=(4,), use_cuda_graph=False,
    )
    t_dec = StatefulHybridDecoderV80(t_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    s_dec = StatefulHybridDecoderV80(s_mod, max_seq_len=32, vocab_chunk_size=16, use_cuda_graph=False)
    direct = collect_stage1_for_budget_v80(
        t_dec, s_dec, probs, tok, budget=5, cfg=cfg, device=dev, dtype=torch.float64, eos_id=(tok.eos_token_id,)
    )
    t_gens = [rec["teacher_gen_ids"] for rec in direct["_trace_bundle"]]
    s_gens = [rec["student_gen_ids"] for rec in direct["_trace_bundle"]]
    precomp = collect_stage1_for_budget_v80(
        t_dec, s_dec, probs, tok, budget=5, cfg=cfg, device=dev, dtype=torch.float64, eos_id=(tok.eos_token_id,),
        teacher_gens_precomputed=t_gens, student_gens_precomputed=s_gens,
    )
    direct.pop("_trace_bundle")
    precomp.pop("_trace_bundle")
    assert precomp == direct
