# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Synthetic OOC vs monolithic equivalence, FakeCUDA purity audit, and smoke verification suite."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub.json_strict import dumps_strict_rfc8259
from chord_v80.numerics.purity_spy import HardenedFakeCudaSpyV80
from chord_v80.ooc_streaming.config import (
    CheckpointSemanticsV80,
    OOCTranspileConfigV80,
    _ActivationSpillStoreV80,
    _extract_checkpoint_semantics_v80,
)
from chord_v80.ooc_streaming.kernels import (
    _apply_rope_device_v80,
    _device_spd_cholesky_solve_f64,
    _rms_norm_device_v80,
    _sym_eig_jacobi_device_f64,
    _tiled_causal_gqa_v80,
    block_schur_solve_v80,
    moe_expert_tile_forward_device_v80,
    solve_global_ffn_dp_device_v80,
    tiled_dual_ridge_and_woodbury_obs_v80,
)
from chord_v80.ooc_streaming.ledger import (
    KIB,
    MIB,
    SCHEMA_VERSION_V80,
    cache_aware_reads,
    canonical_six_model_l4_ledger_v80,
    dense_fisher_bytes,
    five_machine_schedule_exact,
    score_five_machine_pipeline_device_v80,
    spill_beats_re_stream,
    three_machine_schedule_exact,
    verify_double_buffered_non_overlap_ooc46,
    zero_stall_full_duplex_ok,
    zero_stall_shared_bus_ok,
)
from chord_v80.ooc_streaming.planner import ModelProfileV80, discover_live_hardware_profile_v80
from chord_v80.ooc_streaming.pure_schedule import _run_full_schedule_pure_device_v80
from chord_v80.ooc_streaming.reference import (
    evaluate_compiled_checkpoint_dense_fp64_v80,
    monolithic_incore_transpile_reference_v80,
)
from chord_v80.ooc_streaming.safetensors_io import HostWeightCacheV80
from chord_v80.ooc_streaming.safetensors_reader import LazySafetensorsReaderV80
from chord_v80.ooc_streaming.safetensors_writer import (
    StreamingSafetensorsWriterV80,
    write_checkpoint_safetensors_v80,
)
from chord_v80.ooc_streaming.streamer import DoubleBufferedGPUStreamerV80
from chord_v80.ooc_streaming.transpiler import StreamingOOCTranspilerV80
from chord_v80.ooc_streaming.transpiler_helpers import build_ooc_provenance_v80
from chord_v80.ooc_streaming.vocab_kernels import (
    estimate_diagonal_fisher_jvp_device_v80,
    exact_vocab_tiled_kl_and_ooc29_cert_v80,
    vocab_row_tile_svd_and_compile_v80,
)

# Dtype-aware hidden-state tolerance for held-out OOC vs monolithic 4-dtype check (#1239):
# FP16/BF16 midpoint rounding across tiled vs monolithic GEMMs can flip 1 ULP on different BLAS/CPU ISA.
# OOC29 sandwich stays strictly enforced and FP64 remains < 1e-10!
DTYPE_HELDOUT_HIDDEN_TOLS_V80: dict[str, float] = {
    "bf16": 2e-2,
    "fp16": 5e-3,
    "fp32": 1e-5,
    "fp64": 1e-10,
}


def _run_hardened_fake_cuda_purity_audit_v80() -> dict[str, Any]:
    """Hardened 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA audit covering isolated kernels + FULL schedules."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    cuda0 = torch.device("cuda:0")
    pos_controls: dict[str, bool] = {}

    with FakeTensorMode(allow_non_fake_inputs=False):

        def _probe(name: str, fn: Callable[[], Any], **spy_kw: Any) -> None:
            s = HardenedFakeCudaSpyV80(expected_device="cuda:0", **spy_kw)
            with s:
                try:
                    fn()
                except Exception:
                    pass
            pos_controls[name] = len(s.violations) > 0

        _probe("nonzero_trapped", lambda: torch.ones((4,), device=cuda0).nonzero())
        _probe("bool_index_trapped", lambda: (lambda x: x[x > 0])(torch.ones((4,), device=cuda0)))
        _probe(
            "bincount_trapped", lambda: torch.bincount(torch.zeros((4,), dtype=torch.long, device=cuda0), minlength=4)
        )
        _probe("linalg_qr_trapped", lambda: torch.linalg.qr(torch.eye(4, device=cuda0)))
        _probe("linalg_svd_trapped", lambda: torch.linalg.svd(torch.eye(4, device=cuda0)))
        _probe("cpu_factory_trapped", lambda: torch.zeros((4,), device="cpu"))
        cpu_src = torch.ones((4,), device="cpu")
        cuda_dst = torch.zeros((4,), device=cuda0)
        _probe("cpu_to_cuda_copy_trapped", lambda: cuda_dst.copy_(cpu_src))
        _probe("mv_cap_trapped", lambda: torch.zeros((16, 128), device=cuda0), mv_elem_cap=16 * 128)
        _probe("quad_attn_trapped", lambda: torch.zeros((1, 2, 19, 19), device=cuda0), quad_seq_len=19)
        _probe("ff_gram_trapped", lambda: torch.zeros((36, 36), device=cuda0), forbidden_sq_dims=(36,))

    if not all(pos_controls.values()):
        raise AssertionError(f"FakeCUDA spy positive control failed: {pos_controls}")

    total_ops = 0
    per_dtype_ops: dict[str, int] = {}
    t_len = 13
    bsz_f = 2
    m_tok = bsz_f * t_len
    v_tot = 64
    c_v = 16
    mv_cap = m_tok * v_tot
    f_dim_f = 24
    f_keep_f = 18

    for dt_name, dt in (
        ("bf16", torch.bfloat16),
        ("fp16", torch.float16),
        ("fp32", torch.float32),
        ("fp64", torch.float64),
    ):
        with FakeTensorMode(allow_non_fake_inputs=False):
            spy = HardenedFakeCudaSpyV80(
                expected_device="cuda:0",
                mv_elem_cap=mv_cap,
                quad_seq_len=t_len,
                forbidden_sq_dims=(f_dim_f, f_keep_f),
            )
            with spy:
                st = torch.ones((4, 6, 5), dtype=dt, device=cuda0)
                _ = score_five_machine_pipeline_device_v80(st, slots=2, return_ok=True)
                _ = score_five_machine_pipeline_device_v80(st, slots=1, return_ok=True)

                d = 8
                x_seq = torch.randn((1, t_len, d), dtype=dt, device=cuda0)
                nw = torch.ones((d,), dtype=dt, device=cuda0)
                xn = _rms_norm_device_v80(x_seq, nw)
                q = xn.view(1, t_len, 2, 4).transpose(1, 2)
                k = xn[..., :4].contiguous().view(1, t_len, 1, 4).transpose(1, 2)
                v = xn[..., 4:].contiguous().view(1, t_len, 1, 4).transpose(1, 2)
                q, k = _apply_rope_device_v80(q, k, rope_linear_factor=2.0)
                doc = torch.zeros((bsz_f, t_len), dtype=torch.long, device=cuda0)
                _ = _tiled_causal_gqa_v80(q, k, v, q_chunk=4, k_chunk=5, doc_ids=doc[:1])

                a_tiles = [torch.randn((8, 8), dtype=dt, device=cuda0) for _ in range(3)]
                wd_tiles = [torch.randn((d, 8), dtype=dt, device=cuda0) for _ in range(3)]
                y_tgt = torch.randn((8, d), dtype=dt, device=cuda0)
                _ = tiled_dual_ridge_and_woodbury_obs_v80(a_tiles, y_tgt, ridge_mu=1e-2, w_down_tiles=wd_tiles)
                _ = block_schur_solve_v80(
                    torch.eye(4, dtype=dt, device=cuda0) * 2.0,
                    torch.zeros((4, 4), dtype=dt, device=cuda0),
                    torch.eye(4, dtype=dt, device=cuda0) * 3.0,
                    torch.ones((4, 2), dtype=dt, device=cuda0),
                    torch.ones((4, 2), dtype=dt, device=cuda0),
                )
                _ = _sym_eig_jacobi_device_f64(torch.eye(6, dtype=dt, device=cuda0), sweeps=4)

                x2d = torch.randn((m_tok, d), dtype=dt, device=cuda0)
                rw = torch.randn((6, d), dtype=dt, device=cuda0)
                e_tiles = [
                    (
                        e0,
                        e0 + 2,
                        torch.randn((2, 8, d), dtype=dt, device=cuda0),
                        torch.randn((2, 8, d), dtype=dt, device=cuda0),
                        torch.randn((2, d, 8), dtype=dt, device=cuda0),
                    )
                    for e0 in range(0, 6, 2)
                ]
                _ = moe_expert_tile_forward_device_v80(x2d, rw, e_tiles, topk=2, router_tile_e=2)

                v_tiles_f = [
                    (r0, min(v_tot, r0 + c_v), torch.randn((min(v_tot, r0 + c_v) - r0, d), dtype=dt, device=cuda0))
                    for r0 in range(0, v_tot, c_v)
                ]
                _ = vocab_row_tile_svd_and_compile_v80(
                    lambda _vt=v_tiles_f: iter(_vt),
                    vocab_size=v_tot,
                    hidden_dim=d,
                    head_size=v_tot,
                    tail_rank=4,
                    device=cuda0,
                    orig_dtype=dt,
                    jacobi_sweeps=4,
                )

                prof_f = ModelProfileV80(
                    num_layers=2,
                    hidden_dim=d,
                    ffn_dim=f_dim_f,
                    vocab_size=v_tot,
                    num_heads=2,
                    num_kv_heads=1,
                    head_dim=4,
                    weight_elem_bytes=dt.itemsize,
                    act_elem_bytes=dt.itemsize,
                    out_elem_bytes=dt.itemsize,
                )
                sem_f = CheckpointSemanticsV80(
                    model_type="qwen2",
                    rms_norm_eps=1e-6,
                    rope_theta=1e6,
                    rope_linear_factor=1.0,
                    tie_word_embeddings=False,
                    attention_bias_expected=False,
                )
                w_fake: dict[str, Tensor] = {
                    "model.embed_tokens.weight": torch.randn((v_tot, d), dtype=dt, device=cuda0),
                    "model.norm.weight": torch.ones((d,), dtype=dt, device=cuda0),
                    "lm_head.weight": torch.randn((v_tot, d), dtype=dt, device=cuda0),
                }
                for li in range(2):
                    pfx = f"model.layers.{li}"
                    w_fake[f"{pfx}.input_layernorm.weight"] = torch.ones((d,), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.self_attn.q_proj.weight"] = torch.randn((8, d), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.self_attn.k_proj.weight"] = torch.randn((4, d), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.self_attn.v_proj.weight"] = torch.randn((4, d), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.self_attn.o_proj.weight"] = torch.randn((d, 8), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.post_attention_layernorm.weight"] = torch.ones((d,), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.mlp.gate_proj.weight"] = torch.randn((f_dim_f, d), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.mlp.up_proj.weight"] = torch.randn((f_dim_f, d), dtype=dt, device=cuda0)
                    w_fake[f"{pfx}.mlp.down_proj.weight"] = torch.randn((d, f_dim_f), dtype=dt, device=cuda0)
                ids_f = torch.zeros((bsz_f, t_len), dtype=torch.long, device=cuda0)
                for sched in ("1pass", "2pass"):
                    cfg_f = OOCTranspileConfigV80(
                        schedule=sched,
                        ffn_keep_ratio=0.75,
                        ridge_mu=1e-2,
                        vocab_head_size=16,
                        vocab_tail_rank=4,
                        jacobi_sweeps=4,
                        fit_terminal_rms_gain=True,
                        q_chunk=4,
                        k_chunk=5,
                    )
                    _ = _run_full_schedule_pure_device_v80(
                        w_fake,
                        prof_f,
                        sem_f,
                        ids_f,
                        cfg=cfg_f,
                        f_tile=8,
                        e_tile=2,
                        c_v=c_v,
                        microbatch_m=t_len,
                        compute_dtype=dt,
                        doc_ids=doc,
                    )

            if spy.violations:
                raise AssertionError(f"FakeCUDA purity violation ({dt_name}): {spy.violations[:5]}")
            per_dtype_ops[dt_name] = spy.op_count
            total_ops += spy.op_count

    return {
        "fake_cuda_purity_passed": True,
        "positive_controls_10_of_10": pos_controls,
        "per_dtype_dispatched_ops": per_dtype_ops,
        "total_dispatched_ops": total_ops,
        "full_schedules_1pass_and_2pass_audited_4dtypes": True,
        "violations": 0,
    }


def _build_synthetic_miniature_checkpoint_v80(
    ckpt_dir: Path,
    prof: ModelProfileV80,
    *,
    dtype: torch.dtype = torch.float64,
    seed: int = 8001,
    max_shard_bytes: int = 64 * KIB,
    pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
    rms_norm_eps: float = 1e-6,
    rope_theta: float = 1_000_000.0,
    rope_scaling: Mapping[str, Any] | None = None,
    tie_word_embeddings: bool = False,
) -> dict[str, Tensor]:
    """Create a deterministic multi-shard ``.safetensors`` miniature Dense or MoE checkpoint on disk."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    d = prof.hidden_dim
    q_dim = prof.num_heads * prof.head_dim
    kv_dim = prof.num_kv_heads * prof.head_dim
    scale = 1.0 / math.sqrt(float(d))

    def _r(shape: tuple[int, ...], s: float = scale) -> Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float64) * s).to(dtype)

    tensors: dict[str, Tensor] = {"model.embed_tokens.weight": _r((prof.vocab_size, d), 0.35)}
    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        tensors[f"{pfx}.input_layernorm.weight"] = torch.ones((d,), dtype=dtype)
        tensors[f"{pfx}.self_attn.q_proj.weight"] = _r((q_dim, d))
        tensors[f"{pfx}.self_attn.q_proj.bias"] = _r((q_dim,), 0.02)
        tensors[f"{pfx}.self_attn.k_proj.weight"] = _r((kv_dim, d))
        tensors[f"{pfx}.self_attn.k_proj.bias"] = _r((kv_dim,), 0.02)
        tensors[f"{pfx}.self_attn.v_proj.weight"] = _r((kv_dim, d))
        tensors[f"{pfx}.self_attn.v_proj.bias"] = _r((kv_dim,), 0.02)
        tensors[f"{pfx}.self_attn.o_proj.weight"] = _r((d, q_dim))
        tensors[f"{pfx}.post_attention_layernorm.weight"] = torch.ones((d,), dtype=dtype)
        if prof.num_experts > 0:
            tensors[f"{pfx}.mlp.router.weight"] = _r((prof.num_experts, d), 0.25)
            tensors[f"{pfx}.mlp.experts.gate_proj.weight"] = _r((prof.num_experts, prof.expert_ffn_dim, d))
            tensors[f"{pfx}.mlp.experts.up_proj.weight"] = _r((prof.num_experts, prof.expert_ffn_dim, d))
            tensors[f"{pfx}.mlp.experts.down_proj.weight"] = _r((prof.num_experts, d, prof.expert_ffn_dim))
        else:
            layer_mult = 0.5 + 0.5 * float(l_i + 1)
            tensors[f"{pfx}.mlp.gate_proj.weight"] = _r((prof.ffn_dim, d), scale * layer_mult)
            tensors[f"{pfx}.mlp.up_proj.weight"] = _r((prof.ffn_dim, d), scale)
            tensors[f"{pfx}.mlp.down_proj.weight"] = _r((d, prof.ffn_dim), scale * layer_mult)

    tensors["model.norm.weight"] = torch.ones((d,), dtype=dtype)
    if not tie_word_embeddings:
        tensors["lm_head.weight"] = _r((prof.vocab_size, d), 0.25)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg_json: dict[str, Any] = {
        "model_type": "qwen2",
        "num_hidden_layers": prof.num_layers,
        "hidden_size": prof.hidden_dim,
        "intermediate_size": prof.ffn_dim,
        "vocab_size": prof.vocab_size,
        "num_attention_heads": prof.num_heads,
        "num_key_value_heads": prof.num_kv_heads,
        "head_dim": prof.head_dim,
        "num_experts": prof.num_experts,
        "num_experts_per_tok": prof.moe_topk,
        "moe_intermediate_size": prof.expert_ffn_dim,
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": rope_theta,
        "tie_word_embeddings": tie_word_embeddings,
        "attention_bias": True,
    }
    if rope_scaling is not None:
        cfg_json["rope_scaling"] = dict(rope_scaling)
    (ckpt_dir / "config.json").write_text(
        dumps_strict_rfc8259(cfg_json, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_checkpoint_safetensors_v80(ckpt_dir, tensors, max_shard_bytes=max_shard_bytes, pwritev_fn=pwritev_fn)
    return tensors


def _read_all_tensors_via_lazy_reader(ckpt_dir: Path) -> dict[str, Tensor]:
    """Read all compiled tensors via ``LazySafetensorsReaderV80`` for equivalence testing."""
    out: dict[str, Tensor] = {}
    with LazySafetensorsReaderV80(ckpt_dir) as r:
        max_b = max((m.nbytes for m in r.entries.values()), default=64)
        buf = torch.empty((max(64, max_b),), dtype=torch.uint8)
        for name in r.entries:
            out[name] = r.read_tensor_into_buffer(name, buf, allow_cache=False).clone()
    return out


def _test_delayed_dma_stream_safety_v80() -> bool:
    """Reproduce delayed-DMA simulation (11 -> 22) proving host/GPU slot safety."""
    for slots in (1, 2):
        streamer = DoubleBufferedGPUStreamerV80(128, torch.device("cpu"), slots=slots)
        observed_dma: list[int] = []
        pending_dma: dict[int, tuple[Tensor, Tensor]] = {}

        class _FakeEvent:
            def __init__(
                self,
                pending: dict[int, tuple[Tensor, Tensor]],
                observed: list[int],
            ) -> None:
                self.recorded = 0
                self.synced = 0
                self._pending = pending
                self._observed = observed

            def record(self, _stream: Any = None) -> None:
                self.recorded += 1

            def synchronize(self) -> None:
                self.synced += 1
                for k in list(self._pending.keys()):
                    src_h, dst_g = self._pending.pop(k)
                    dst_g.copy_(src_h)
                    self._observed.append(int(dst_g[0].item()))

        class _FakeStream:
            def __init__(self) -> None:
                self.waited_streams: int = 0

            def __enter__(self) -> _FakeStream:
                return self

            def __exit__(self, *a: Any) -> None:
                pass

            def wait_event(self, ev: Any) -> None:
                assert ev.recorded > 0, "Waited on an unrecorded CUDA event!"

            def wait_stream(self, _other: Any) -> None:
                self.waited_streams += 1

        caller_stream = _FakeStream()
        streamer._use_real_cuda_streams = True
        streamer.stream_h2d = _FakeStream()
        streamer.stream_compute = _FakeStream()
        streamer.stream_d2h = _FakeStream()
        streamer.ev_h2d_done = [_FakeEvent(pending_dma, observed_dma) for _ in range(slots)]
        streamer.ev_compute_in_done = [_FakeEvent(pending_dma, observed_dma) for _ in range(slots)]
        streamer.ev_compute_out_done = [_FakeEvent(pending_dma, observed_dma) for _ in range(slots)]
        streamer.ev_d2h_done = [_FakeEvent(pending_dma, observed_dma) for _ in range(slots)]

        orig_stream_ctx = torch.cuda.stream
        orig_cur_stream = torch.cuda.current_stream
        torch.cuda.stream = lambda s: s  # type: ignore[assignment]
        torch.cuda.current_stream = lambda _d=None, _cs=caller_stream: _cs  # type: ignore[assignment]
        try:
            hb0 = streamer.acquire_host_in_slot(0)
            hb0[:16].fill_(11)
            pending_dma[0] = (hb0[:16], streamer.gpu_in[0][:16])
            with streamer.use_input_slot(0, hb0[:16]):
                pass
            assert streamer.ev_compute_in_done[0].recorded == 1
            assert streamer.stream_compute.waited_streams >= 1

            hb0_next = streamer.acquire_host_in_slot(0)
            assert streamer.ev_h2d_done[0].synced == 1
            hb0_next[:16].fill_(22)
            pending_dma[0] = (hb0_next[:16], streamer.gpu_in[0][:16])
            with streamer.use_input_slot(0, hb0_next[:16]):
                pass
            streamer.ev_h2d_done[0].synchronize()
            assert observed_dma == [11, 22]
        finally:
            torch.cuda.stream = orig_stream_ctx  # type: ignore[assignment]
            torch.cuda.current_stream = orig_cur_stream  # type: ignore[assignment]
    return True


def run_self_test_v80(device: torch.device | None = None) -> dict[str, Any]:
    """Explicitly labeled synthetic verification suite covering ALL OOC01-OOC65 & B01-B19 regressions."""
    from chord_v80.ooc_streaming.cli import _build_real_calibration_ids_v80

    t0 = time.perf_counter()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    results: dict[str, Any] = {
        "mode": "synthetic_self_test",
        "schema_version": SCHEMA_VERSION_V80,
        "device": str(dev),
    }

    ledger = canonical_six_model_l4_ledger_v80()
    expected_ledger = {
        "Qwen2.5-14B": (125_865_984, 9_630_269_440, 587_350_016, 29_540_067_328),
        "Qwen2.5-32B": (125_865_984, 9_630_269_440, 587_350_016, 75_808_280_576),
        "Qwen2.5-72B": (302_043_136, 14_361_509_888, 1_342_390_272, 236_332_630_016),
        "NemoChonk-Nano-95B": (123_412_480, 8_144_060_416, 644_644_864, 325_579_826_044),
        "Qwen3.8-Flash-Next-180B": (115_920_896, 7_870_824_448, 631_455_744, 664_796_806_592),
        "DeepSeek-v4.1-748B": (134_217_728, 9_663_676_416, 620_756_992, 2_936_786_182_144),
    }
    for e in ledger:
        exp_p, exp_v, exp_pin, exp_rd = expected_ledger[e.model_name]
        assert e.slot_p_bytes == exp_p and e.peak_gpu_bytes == exp_v
        assert e.pinned_ram_bytes == exp_pin and e.two_pass_ssd_reads_bytes == exp_rd
        assert e.fits_l4_vram and e.fits_colab_ram

    assert cache_aware_reads(10, 1, 4) == 16 < 20
    for cap_c, items, exp_rd in (
        (4, (("a", bytearray(b"123")), ("b", bytearray(b"456")), ("c", bytearray(b"7890"))), 16),
        (6, (("a", bytearray(b"12")), ("b", bytearray(b"345")), ("c", bytearray(b"678"))), 10),
    ):
        c_seq = HostWeightCacheV80(cap_c, policy="sequential_mru")
        seq_reads = 0
        for pass_i in range(2):
            for kname, payload in items:
                if c_seq.get((kname,)) is None:
                    seq_reads += len(payload)
                    c_seq.put_from_view((kname,), memoryview(payload))
            if pass_i == 0:
                c_seq.freeze()
        assert seq_reads == exp_rd

    assert three_machine_schedule_exact([(1, 10, 10), (1, 1, 1)])[2] == 22 > 13
    assert verify_double_buffered_non_overlap_ooc46(3, 5, 4, 12)
    assert dense_fisher_bytes(4096, 5120, 8) == 3_518_437_208_883_200
    assert spill_beats_re_stream(10, 100, 3, 1000) is True
    assert spill_beats_re_stream(10, 200, 3, 1000) is False
    assert zero_stall_full_duplex_ok(100, 50, 200, 10, 10, 15) is True
    assert zero_stall_shared_bus_ok(100, 50, 200, 10, 15) is False

    w_false, _, ok_f = solve_global_ffn_dp_device_v80(
        torch.tensor([[4.0, 0.0], [1.0, 0.0]], dtype=torch.float64, device=dev), [1, 2], 3, return_ok=True
    )
    w_true, _, ok_t = solve_global_ffn_dp_device_v80(
        torch.tensor([[4.0, 0.0], [9.0, 0.0]], dtype=torch.float64, device=dev), [1, 2], 3, return_ok=True
    )
    assert bool(ok_f.item()) and bool(ok_t.item()) and int(w_false[0].item()) == 2 and int(w_true[0].item()) == 1
    w_huge, c_huge, ok_huge = solve_global_ffn_dp_device_v80(
        torch.tensor([[2e300, 1.1e300]], dtype=torch.float64, device=dev), [1, 2], 2, return_ok=True
    )
    assert bool(ok_huge.item()) and int(w_huge[0].item()) == 2 and abs(float(c_huge.item()) - 1.1e300) < 1e290
    _, _, ok_nan_dp = solve_global_ffn_dp_device_v80(
        torch.tensor([[float("nan"), 1.0]], dtype=torch.float64, device=dev), [1, 2], 2, return_ok=True
    )
    assert not bool(ok_nan_dp.item())
    assert _test_delayed_dma_stream_safety_v80()

    test_tiles_5 = [(1.0, 2.0, 5.0, 1.5, 2.5), (3.0, 1.0, 2.0, 4.0, 1.0), (0.5, 3.0, 1.0, 0.5, 3.0)]
    st_dev = torch.tensor([test_tiles_5], dtype=torch.float64, device=dev)
    for sl in (1, 2):
        ref_mk = five_machine_schedule_exact(test_tiles_5, slots=sl)
        dev_mk, ok_5 = score_five_machine_pipeline_device_v80(st_dev, slots=sl, return_ok=True)
        assert bool(ok_5.item()) and abs(ref_mk - float(dev_mk[0].item())) < 1e-12
    _, ok_bad_5 = score_five_machine_pipeline_device_v80(
        torch.tensor([[[1.0, -1.0, 1.0, 1.0, 1.0]]], dtype=torch.float64, device=dev), slots=2, return_ok=True
    )
    assert not bool(ok_bad_5.item())
    results["1_lean_ooc01_ooc65_and_stream_safety"] = {
        "six_model_l4_ledger_exact": True,
        "b05_sequential_mru_exact_16b": True,
        "b02_delayed_dma_race_free": True,
        "b18_dp_inf_sentinel_and_nan_fail_closed": True,
        "models": [asdict(e) for e in ledger],
    }

    def _chunked_preadv(fd: int, iovs: Sequence[Any], offset: int) -> int:
        first = iovs[0]
        data = os.pread(fd, min(13, len(first)), offset)
        if not data:
            return 0
        first[: len(data)] = data
        return len(data)

    def _chunked_pwritev(fd: int, iovs: Sequence[Any], offset: int) -> int:
        first = iovs[0]
        return os.pwrite(fd, bytes(first[: min(17, len(first))]), offset)

    with tempfile.TemporaryDirectory(prefix="chord_ooc_io_") as td:
        td_p = Path(td)
        io_tensors: dict[str, Tensor] = {"scalar_f32": torch.tensor(3.5, dtype=torch.float32)}
        for dt_name, dt in (
            ("bf16", torch.bfloat16),
            ("fp16", torch.float16),
            ("fp32", torch.float32),
            ("fp64", torch.float64),
        ):
            io_tensors[f"t1d_{dt_name}"] = torch.arange(19, dtype=torch.float64).to(dt)
            io_tensors[f"t2d_{dt_name}"] = torch.arange(11 * 13, dtype=torch.float64).view(11, 13).to(dt)
            io_tensors[f"t3d_{dt_name}"] = torch.arange(5 * 3 * 7, dtype=torch.float64).view(5, 3, 7).to(dt)
        write_checkpoint_safetensors_v80(td_p / "shards", io_tensors, max_shard_bytes=1024, pwritev_fn=_chunked_pwritev)
        with LazySafetensorsReaderV80(td_p / "shards", host_cache_bytes=0, preadv_fn=_chunked_preadv) as r:
            buf = torch.empty((8192,), dtype=torch.uint8)
            assert torch.equal(r.read_tensor_into_buffer("scalar_f32", buf).clone(), io_tensors["scalar_f32"])
            for dt_name in ("bf16", "fp16", "fp32", "fp64"):
                assert torch.equal(
                    r.read_slice_1d_into_buffer(f"t1d_{dt_name}", 3, 11, buf).clone(),
                    io_tensors[f"t1d_{dt_name}"][3:14],
                )
                assert torch.equal(
                    r.read_slice_2d_into_buffer(f"t2d_{dt_name}", 2, 7, 4, 6, buf).clone(),
                    io_tensors[f"t2d_{dt_name}"][2:9, 4:10],
                )
                assert torch.equal(
                    r.read_slice_3d_first_dim_into_buffer(f"t3d_{dt_name}", 1, 3, buf).clone(),
                    io_tensors[f"t3d_{dt_name}"][1:4],
                )

        hub_root = td_p / "models--demo"
        blobs_dir = hub_root / "blobs"
        snap_dir = hub_root / "snapshots" / "rev123"
        blobs_dir.mkdir(parents=True)
        snap_dir.mkdir(parents=True)
        write_checkpoint_safetensors_v80(td_p / "blob_src", {"w": torch.ones((4, 4), dtype=torch.float32)})
        blob_file = blobs_dir / "deadbeef"
        shutil.copy2(td_p / "blob_src" / "model.safetensors", blob_file)
        os.symlink(os.path.relpath(blob_file, snap_dir), snap_dir / "model-00001-of-00001.safetensors")
        (snap_dir / "model.safetensors.index.json").write_text(
            '{"weight_map":{"w":"model-00001-of-00001.safetensors"}}', encoding="utf-8"
        )
        with LazySafetensorsReaderV80(snap_dir) as r_hub:
            assert r_hub.has_tensor("w")

        w_ovl = StreamingSafetensorsWriterV80(td_p / "ovl_w")
        w_ovl.prepare_planned_shards([("u", torch.uint8, (8,))])
        st_4 = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
        w_ovl.write_tensor_bytes_from_staging("u", st_4, 4, byte_offset_in_tensor=0)
        ovl_rejected = False
        try:
            w_ovl.write_tensor_bytes_from_staging("u", st_4, 4, byte_offset_in_tensor=0)
        except ValueError:
            ovl_rejected = True
        w_ovl.close_abort()
        assert ovl_rejected

        sp_test = _ActivationSpillStoreV80(td_p)
        empty_sp_rejected = False
        try:
            sp_test.spill("k", torch.ones((2, 2)), torch.empty((0,), dtype=torch.uint8))
        except ValueError:
            empty_sp_rejected = True
        sp_test.close()
        assert empty_sp_rejected and not sp_test.spill_path.exists()

    results["2_lazy_safetensors_io_b14_b16_b17"] = {
        "short_io_4dtypes_and_0d_scalar_passed": True,
        "hf_hub_blob_symlink_accepted": True,
        "b16_overlapping_write_rejected": True,
        "b17_empty_spill_rejected_and_cleaned": True,
    }

    # Adversaries B06-B13
    u_sing = 1_000_006.0
    h_b06 = torch.tensor(
        [[u_sing, u_sing, 0.0], [u_sing, u_sing + 1.0, 1.0], [0.0, 1.0, 1.0]], dtype=torch.float64, device=dev
    )
    assert not bool(_device_spd_cholesky_solve_f64(h_b06, torch.eye(3, dtype=torch.float64, device=dev))[1].item())
    assert not bool(
        _device_spd_cholesky_solve_f64(
            torch.tensor([[2.0, 4.0], [-4.0, 2.0]], dtype=torch.float64, device=dev),
            torch.eye(2, dtype=torch.float64, device=dev),
        )[1].item()
    )
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        two = torch.tensor([[2.0]], dtype=dt, device=dev)
        assert not bool(
            block_schur_solve_v80(
                two, two, two, torch.tensor([[1.0]], dtype=dt, device=dev), torch.tensor([[0.0]], dtype=dt, device=dev)
            )[2].item()
        )
    b_sch = 8192.0
    assert not bool(
        block_schur_solve_v80(
            torch.tensor(
                [[2.0, 2.0 * b_sch], [2.0 * b_sch, 2.0 * (b_sch * b_sch + 1.0)]], dtype=torch.float64, device=dev
            ),
            torch.tensor([[0.0], [2.0]], dtype=torch.float64, device=dev),
            torch.tensor([[2.0]], dtype=torch.float64, device=dev),
            torch.tensor([[2.0], [2.0 * b_sch]], dtype=torch.float64, device=dev),
            torch.tensor([[0.0]], dtype=torch.float64, device=dev),
        )[2].item()
    )
    assert not bool(
        tiled_dual_ridge_and_woodbury_obs_v80(
            [torch.tensor([[32768.0, 0.0]], dtype=torch.float64, device=dev)],
            torch.tensor([[1.0]], dtype=torch.float64, device=dev),
            ridge_mu=1e-8,
        )["ok"].item()
    )
    z_b09 = torch.tensor([[1.0, 0.0]], dtype=torch.float64, device=dev)
    s_b09 = torch.tensor([[1.0, 1e-18]], dtype=torch.float64, device=dev)
    c_rev = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (z_b09[:, v0:v1], s_b09[:, v0:v1], z_b09[:, v0:v1]),
        num_tokens=1,
        vocab_size=2,
        chunk_v=1,
        device=dev,
    )
    assert bool(c_rev["ooc29_sandwich_ok"].item()) and float(c_rev["delta_kl"].item()) < -9.8e-38
    q_b11 = torch.ones((1, 1, 3, 1), dtype=torch.float64, device=dev)
    k_b11 = torch.tensor([[[[-1000.0], [0.0], [0.0]]]], dtype=torch.float64, device=dev)
    v_b11 = torch.tensor([[[[float("nan")], [1.0], [1.0]]]], dtype=torch.float64, device=dev)
    assert torch.isnan(_tiled_causal_gqa_v80(q_b11, k_b11, v_b11, q_chunk=2, k_chunk=1)).all()
    f_b12 = estimate_diagonal_fisher_jvp_device_v80(
        torch.zeros((1, 1), dtype=torch.float64, device=dev),
        lambda: iter(
            [
                (0, 1, torch.tensor([[1e9 - 1.0]], dtype=torch.float64, device=dev)),
                (1, 2, torch.tensor([[1e9 + 1.0]], dtype=torch.float64, device=dev)),
            ]
        ),
    )
    assert abs(float(f_b12[0].item()) - 1.0) < 1e-12
    for bad_hf in ({"hidden_act": "gelu"}, {"use_sliding_window": True}, {"layer_types": ["sliding_attention"]}):
        rej_hf = False
        try:
            _extract_checkpoint_semantics_v80({"model_type": "qwen2", **bad_hf}, OOCTranspileConfigV80())
        except ValueError:
            rej_hf = True
        assert rej_hf
    for bad_b_fn in (
        lambda: discover_live_hardware_profile_v80(low_overhead_sim=1),  # type: ignore[arg-type]
        lambda: _build_real_calibration_ids_v80(
            Path("/tmp"), vocab_size=10, n_cal=4, seq_len=2, seed=1, allow_synthetic_cal=1
        ),  # type: ignore[arg-type]
    ):
        rej_b = False
        try:
            bad_b_fn()
        except ValueError:
            rej_b = True
        assert rej_b

    results["3_all_b06_to_b13_adversaries"] = {
        "b06_singular_3x3_and_nonsym_rejected": True,
        "b07_singular_schur_4dtypes_rejected": True,
        "b08_woodbury_cancel_and_nan_rejected": True,
        "b09_reversed_tiny_delta_kl": float(c_rev["delta_kl"].item()),
        "b11_gqa_nan_tile_independent": True,
        "b12_centered_fisher_1e9_exact": float(f_b12[0].item()),
    }

    # Held-out OOC vs monolithic equivalence + 4-dtype tolerance (#1239)
    gen = torch.Generator(device="cpu").manual_seed(8010)
    equiv_summary: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="chord_ooc_equiv_") as td:
        td_p = Path(td)
        prof_dense = ModelProfileV80(
            num_layers=3,
            hidden_dim=16,
            ffn_dim=32,
            vocab_size=128,
            num_heads=4,
            num_kv_heads=2,
            head_dim=4,
            weight_elem_bytes=8,
            act_elem_bytes=8,
            out_elem_bytes=8,
        )
        raw_dense = _build_synthetic_miniature_checkpoint_v80(
            td_p / "dense_in",
            prof_dense,
            dtype=torch.float64,
            seed=8010,
            max_shard_bytes=32 * KIB,
            rms_norm_eps=1e-4,
            rope_theta=50_000.0,
            rope_scaling={"type": "linear", "factor": 2.0},
        )
        inp_cal = torch.randint(0, prof_dense.vocab_size, (2, 8), generator=gen, dtype=torch.long)
        inp_heldout = torch.randint(0, prof_dense.vocab_size, (2, 8), generator=gen, dtype=torch.long)
        doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 1, 1, 2, 2, 2]], dtype=torch.long)
        sem_dense = CheckpointSemanticsV80(
            model_type="qwen2",
            rms_norm_eps=1e-4,
            rope_theta=50_000.0,
            rope_linear_factor=2.0,
            tie_word_embeddings=False,
            attention_bias_expected=True,
        )
        tight_hw = discover_live_hardware_profile_v80(
            max_vram_bytes=4 * MIB, max_ram_bytes=4 * MIB, max_disk_bytes=100 * MIB, device=dev, low_overhead_sim=True
        )

        total_w_dense = sum(t.numel() * t.element_size() for t in raw_dense.values())
        cfg_1p = OOCTranspileConfigV80(
            schedule="1pass",
            ffn_keep_ratio=1.0,
            ridge_mu=1e-3,
            vocab_head_size=0,
            vocab_tail_rank=0,
            fit_terminal_rms_gain=False,
            q_chunk=4,
            k_chunk=4,
            max_shard_bytes=32 * KIB,
        )
        rep_1p = StreamingOOCTranspilerV80(
            td_p / "dense_in", td_p / "dense_1p_out", cfg=cfg_1p, hw=tight_hw, device=dev, compute_dtype=torch.float64
        ).run(inp_cal, doc_ids=doc_ids, cache_cap_override=0, f_tile_override=16, c_v_override=32)
        assert rep_1p["io_accounting"]["compile_bytes_read_ssd"] == total_w_dense
        equiv_summary["dense_1pass_exact_1x_physical_reads"] = True

        cfg_2p = OOCTranspileConfigV80(
            schedule="2pass",
            ffn_keep_ratio=0.75,
            ridge_mu=1e-3,
            vocab_head_size=32,
            vocab_tail_rank=8,
            jacobi_sweeps=14,
            fit_terminal_rms_gain=True,
            force_activation_spill=True,
            q_chunk=4,
            k_chunk=4,
            max_shard_bytes=32 * KIB,
        )
        rep_2p = StreamingOOCTranspilerV80(
            td_p / "dense_in", td_p / "dense_2p_out", cfg=cfg_2p, hw=tight_hw, device=dev, compute_dtype=torch.float64
        ).run(inp_cal, doc_ids=doc_ids, cache_cap_override=total_w_dense // 2, f_tile_override=16, c_v_override=32)
        mono_2p, _, _, w_2p_mono = monolithic_incore_transpile_reference_v80(
            raw_dense,
            prof_dense,
            inp_cal,
            cfg=cfg_2p,
            device=dev,
            compute_dtype=torch.float64,
            doc_ids=doc_ids,
            sem=sem_dense,
        )
        comp_2p_ooc = _read_all_tensors_via_lazy_reader(td_p / "dense_2p_out")
        assert rep_2p["chosen_ffn_widths"] == w_2p_mono
        max_w_diff_2p = max(float((comp_2p_ooc[k].to(dev) - mono_2p[k]).abs().amax().item()) for k in mono_2p)
        assert max_w_diff_2p < 1e-10

        _, logits_tea_ho = evaluate_compiled_checkpoint_dense_fp64_v80(
            raw_dense, prof_dense, sem_dense, inp_heldout, device=dev, doc_ids=doc_ids
        )
        h_mono_ho, logits_mono_ho = evaluate_compiled_checkpoint_dense_fp64_v80(
            mono_2p, prof_dense, sem_dense, inp_heldout, device=dev, doc_ids=doc_ids
        )
        h_ooc_ho, logits_ooc_ho = evaluate_compiled_checkpoint_dense_fp64_v80(
            comp_2p_ooc, prof_dense, sem_dense, inp_heldout, device=dev, doc_ids=doc_ids
        )
        h_ho_diff = float((h_ooc_ho - h_mono_ho).abs().amax().item())
        ooc29_ho = exact_vocab_tiled_kl_and_ooc29_cert_v80(
            lambda v0, v1: (logits_tea_ho[:, v0:v1], logits_mono_ho[:, v0:v1], logits_ooc_ho[:, v0:v1]),
            num_tokens=inp_heldout.numel(),
            vocab_size=prof_dense.vocab_size,
            chunk_v=32,
            device=dev,
        )
        assert (
            h_ho_diff < 1e-10
            and abs(float(ooc29_ho["delta_kl"].item())) < 1e-10
            and bool(ooc29_ho["ooc29_sandwich_ok"].item())
        )
        manifest_2p = json.loads((td_p / "dense_2p_out" / "chord_manifest.json").read_text(encoding="utf-8"))
        assert "provenance" in manifest_2p and len(manifest_2p["provenance"]["evaluation_config"]["datasets"]) == 1
        equiv_summary["dense_2pass_heldout_ooc_vs_mono"] = {
            "max_weight_diff": max_w_diff_2p,
            "heldout_hidden_diff": h_ho_diff,
            "heldout_kld_diff": abs(float(ooc29_ho["delta_kl"].item())),
            "ooc29_sandwich_ok": True,
            "manifest_has_full_provenance": True,
        }

        prof_moe = ModelProfileV80(
            num_layers=2,
            hidden_dim=16,
            ffn_dim=16,
            vocab_size=64,
            num_heads=4,
            num_kv_heads=2,
            head_dim=4,
            num_experts=6,
            moe_topk=2,
            expert_ffn_dim=16,
            weight_elem_bytes=8,
            act_elem_bytes=8,
            out_elem_bytes=8,
        )
        _build_synthetic_miniature_checkpoint_v80(td_p / "moe_in", prof_moe, dtype=torch.float64, seed=8012)
        inp_moe = torch.randint(0, prof_moe.vocab_size, (2, 8), generator=gen, dtype=torch.long)
        cfg_moe = OOCTranspileConfigV80(
            schedule="2pass",
            ffn_keep_ratio=0.5,
            ridge_mu=1e-2,
            vocab_head_size=16,
            vocab_tail_rank=4,
            fit_terminal_rms_gain=True,
            q_chunk=4,
            k_chunk=4,
            max_shard_bytes=32 * KIB,
        )
        rep_moe = StreamingOOCTranspilerV80(
            td_p / "moe_in", td_p / "moe_out", cfg=cfg_moe, hw=tight_hw, device=dev, compute_dtype=torch.float64
        ).run(inp_moe, cache_cap_override=0, e_tile_override=2, c_v_override=16)
        comp_moe = _read_all_tensors_via_lazy_reader(td_p / "moe_out")
        assert comp_moe["model.layers.0.mlp.experts.gate_proj.weight"].shape == (6, 8, 16)
        assert rep_moe["chosen_ffn_widths"] == [8, 8]
        equiv_summary["moe_expert_compression_16_to_8"] = {"passed": True, "kl_ts": rep_moe["kld_cert"]["kl_ts"]}

        # 4-dtype (BF16/FP16/FP32/FP64) held-out OOC vs monolithic parity (#1239 dtype-aware tolerance!)
        ids_r2 = torch.arange(10, dtype=torch.long).reshape(2, 5)
        ids_r2_ho = (torch.arange(10, dtype=torch.long) * 3 + 5).remainder(43).reshape(2, 5)
        sem_r2 = CheckpointSemanticsV80("qwen2", 1e-6, 1e6, 1.0, False, True)
        for dt_k, dt_v in (
            ("bf16", torch.bfloat16),
            ("fp16", torch.float16),
            ("fp32", torch.float32),
            ("fp64", torch.float64),
        ):
            p_dt = ModelProfileV80(
                num_layers=2,
                hidden_dim=8,
                ffn_dim=18,
                vocab_size=43,
                num_heads=2,
                num_kv_heads=1,
                head_dim=4,
                weight_elem_bytes=dt_v.itemsize,
                act_elem_bytes=dt_v.itemsize,
                out_elem_bytes=dt_v.itemsize,
            )
            raw_dt = _build_synthetic_miniature_checkpoint_v80(td_p / f"dt_in_{dt_k}", p_dt, dtype=dt_v, seed=1126)
            cfg_dt = OOCTranspileConfigV80(
                schedule="2pass",
                ffn_keep_ratio=0.5,
                ridge_mu=1e-2,
                vocab_head_size=11,
                vocab_tail_rank=3,
                jacobi_sweeps=10,
                fit_terminal_rms_gain=True,
                q_chunk=2,
                k_chunk=2,
            )
            StreamingOOCTranspilerV80(
                td_p / f"dt_in_{dt_k}", td_p / f"dt_out_{dt_k}", cfg=cfg_dt, hw=tight_hw, device=dev, compute_dtype=dt_v
            ).run(ids_r2, f_tile_override=5, c_v_override=7)
            mono_dt, _, _, _ = monolithic_incore_transpile_reference_v80(
                raw_dt, p_dt, ids_r2, cfg=cfg_dt, device=dev, compute_dtype=dt_v, sem=sem_r2
            )
            ooc_dt = _read_all_tensors_via_lazy_reader(td_p / f"dt_out_{dt_k}")
            _, zt_dt = evaluate_compiled_checkpoint_dense_fp64_v80(raw_dt, p_dt, sem_r2, ids_r2_ho, device=dev)
            hm_dt, zm_dt = evaluate_compiled_checkpoint_dense_fp64_v80(mono_dt, p_dt, sem_r2, ids_r2_ho, device=dev)
            ho_dt, zo_dt = evaluate_compiled_checkpoint_dense_fp64_v80(ooc_dt, p_dt, sem_r2, ids_r2_ho, device=dev)
            c_dt = exact_vocab_tiled_kl_and_ooc29_cert_v80(
                lambda v0, v1, _zt=zt_dt, _zm=zm_dt, _zo=zo_dt: (_zt[:, v0:v1], _zm[:, v0:v1], _zo[:, v0:v1]),
                num_tokens=ids_r2_ho.numel(),
                vocab_size=43,
                chunk_v=7,
                device=dev,
            )
            tol_h = DTYPE_HELDOUT_HIDDEN_TOLS_V80[dt_k]
            assert bool(c_dt["ooc29_sandwich_ok"].item()) and float((ho_dt - hm_dt).abs().amax().item()) < tol_h

        equiv_summary["b01_b05_b12_b19_r2_regressions_and_4dtype_heldout"] = True

    results["4_ooc_vs_monolithic_and_guards"] = equiv_summary
    results["5_fake_cuda_purity_666"] = _run_hardened_fake_cuda_purity_audit_v80()
    results["self_test_passed"] = True
    results["elapsed_seconds"] = time.perf_counter() - t0
    results["provenance"] = build_ooc_provenance_v80(
        device=dev,
        dataset_name="synthetic_self_test_v80",
        split="test",
        domain="synthetic_ooc",
        token_count=64,
        n_docs=2,
        seeds={"self_test": 8010},
        student_path_label="synthetic_self_test_ooc_v80",
    )
    dumps_strict_rfc8259(results)
    return results


def run_smoke_v80(device: torch.device | None = None) -> dict[str, Any]:
    """Fast synthetic multi-shard 2-pass out-of-core transpilation smoke + L4 6-model ledger."""
    t0 = time.perf_counter()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    prof = ModelProfileV80(
        num_layers=2,
        hidden_dim=16,
        ffn_dim=32,
        vocab_size=128,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        weight_elem_bytes=4,
        act_elem_bytes=4,
        out_elem_bytes=4,
    )
    hw = discover_live_hardware_profile_v80(
        max_vram_bytes=4 * MIB, max_ram_bytes=4 * MIB, max_disk_bytes=100 * MIB, device=dev, low_overhead_sim=True
    )
    cfg = OOCTranspileConfigV80(
        schedule="2pass",
        ffn_keep_ratio=0.75,
        ridge_mu=1e-2,
        vocab_head_size=32,
        vocab_tail_rank=8,
        jacobi_sweeps=10,
        fit_terminal_rms_gain=True,
        q_chunk=4,
        k_chunk=4,
        max_shard_bytes=32 * KIB,
    )
    gen = torch.Generator(device="cpu").manual_seed(8080)
    inp = torch.randint(0, prof.vocab_size, (2, 8), generator=gen, dtype=torch.long)

    with tempfile.TemporaryDirectory(prefix="chord_ooc_smoke_") as td:
        td_p = Path(td)
        _build_synthetic_miniature_checkpoint_v80(
            td_p / "in", prof, dtype=torch.float32, seed=8080, max_shard_bytes=32 * KIB
        )
        rep = StreamingOOCTranspilerV80(
            td_p / "in", td_p / "out", cfg=cfg, hw=hw, device=dev, compute_dtype=torch.float32
        ).run(
            inp,
            f_tile_override=16,
            c_v_override=32,
            calibration_source="synthetic_smoke_uniform_seed_8080",
            mode_label="synthetic_smoke",
        )

    out = {
        "mode": "synthetic_smoke",
        "smoke_passed": bool(rep["obs_all_ok"] and rep["eig_ok"] and rep["kld_cert"]["ts_sandwich_ok"]),
        "schema_version": SCHEMA_VERSION_V80,
        "transpile_report": rep,
        "l4_six_model_ledger": [asdict(e) for e in canonical_six_model_l4_ledger_v80()],
        "elapsed_seconds": time.perf_counter() - t0,
        "provenance": build_ooc_provenance_v80(
            device=dev,
            dataset_name="synthetic_smoke_v80",
            split="calibration",
            domain="synthetic_ooc",
            token_count=16,
            n_docs=2,
            seeds={"smoke": 8080},
            student_path_label="synthetic_smoke_ooc_v80",
        ),
    }
    dumps_strict_rfc8259(out)
    return out
