# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Comprehensive unit, adversary, FakeCUDA purity, and CLI tests for ``chord_v80.ooc_streaming``."""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from tests._ooc_streaming_selftest import (
    _build_synthetic_miniature_checkpoint_v80,
    run_self_test_v80,
    run_smoke_v80,
)

from chord_v80 import ooc_streaming as ooc
from chord_v80.ooc_streaming import (
    CheckpointSemanticsV80,
    DoubleBufferedGPUStreamerV80,
    HardwareProfileV80,
    HostWeightCacheV80,
    LazySafetensorsReaderV80,
    ModelProfileV80,
    OOCTranspileConfigV80,
    StreamingOOCTranspilerV80,
    StreamingSafetensorsWriterV80,
    TileBudgetPlannerV80,
    _apply_rope_device_v80,
    _build_real_calibration_ids_v80,
    _extract_checkpoint_semantics_v80,
    _ffn_candidate_width_grid,
    _pread_exact,
    _preadv_exact,
    _publish_staged_checkpoint_atomically_v80,
    _pwritev_exact,
    _rms_norm_device_v80,
    _run_full_schedule_pure_device_v80,
    _select_compute_dtype,
    _tensor_byte_memoryview,
    _tiled_causal_gqa_v80,
    _validate_bool,
    _validate_checkpoint_tensor_inventory_v80,
    _validate_float,
    _validate_input_ids_v80,
    _validate_int,
    _validate_str,
    block_schur_solve_v80,
    discover_live_hardware_profile_v80,
    five_machine_schedule_exact,
    main,
    moe_expert_tile_forward_device_v80,
    parse_model_profile_from_config_json_v80,
    parse_safetensors_header_v80,
    resolve_hf_checkpoint_dir_v80,
    score_five_machine_pipeline_device_v80,
    solve_global_ffn_dp_device_v80,
    three_machine_schedule_exact,
    vocab_row_tile_svd_and_compile_v80,
    write_checkpoint_safetensors_v80,
)


def test_ooc_full_self_test_and_smoke() -> None:
    st = run_self_test_v80(device=torch.device("cpu"))
    assert st["self_test_passed"] is True
    assert st["5_fake_cuda_purity_666"]["fake_cuda_purity_passed"] is True
    sm = run_smoke_v80(device=torch.device("cpu"))
    assert sm["smoke_passed"] is True
    assert "StreamingOOCTranspilerV80" in ooc.__all__


def test_ledger_validators_and_schedule_edge_branches() -> None:
    assert _validate_int(5, "x", min_val=1, max_val=10) == 5
    with pytest.raises(ValueError):
        _validate_int(True, "x")
    with pytest.raises(ValueError):
        _validate_int(11, "x", max_val=10)

    assert _validate_bool(True, "b") is True
    with pytest.raises(ValueError):
        _validate_bool(1, "b")

    assert _validate_float(1.5, "f", min_val=0.0, max_val=2.0, strict_min=True) == 1.5
    with pytest.raises(ValueError):
        _validate_float(True, "f")
    with pytest.raises(ValueError):
        _validate_float(float("nan"), "f")
    with pytest.raises(ValueError):
        _validate_float(0.0, "f", min_val=0.0, strict_min=True)
    with pytest.raises(ValueError):
        _validate_float(-1.0, "f", min_val=0.0)
    with pytest.raises(ValueError):
        _validate_float(3.0, "f", max_val=2.0)

    assert _validate_str("ok", "s") == "ok"
    with pytest.raises(ValueError):
        _validate_str(123, "s")
    with pytest.raises(ValueError):
        _validate_str("", "s")

    cpu = torch.device("cpu")
    assert _select_compute_dtype("auto", cpu) == torch.float32
    assert _select_compute_dtype("bf16", cpu) == torch.bfloat16
    assert _select_compute_dtype("fp16", cpu) == torch.float16
    assert _select_compute_dtype("fp32", cpu) == torch.float32
    assert _select_compute_dtype("fp64", cpu) == torch.float64
    with pytest.raises(ValueError):
        _select_compute_dtype("int8", cpu)

    assert three_machine_schedule_exact([]) == (0, 0, 0)
    with pytest.raises(ValueError):
        three_machine_schedule_exact([(1, 2)])  # type: ignore[list-item]
    assert five_machine_schedule_exact([]) == 0.0
    with pytest.raises(ValueError):
        five_machine_schedule_exact([(1.0, 2.0)])  # type: ignore[list-item]

    empty_st = torch.empty((2, 0, 5), dtype=torch.float64)
    out_e, ok_e = score_five_machine_pipeline_device_v80(empty_st, return_ok=True)
    assert out_e.shape == (2,) and bool(ok_e)
    with pytest.raises(ValueError):
        score_five_machine_pipeline_device_v80(torch.zeros((2, 4)))


def test_safetensors_io_reader_writer_edge_branches(tmp_path: Path) -> None:
    # Low-level exact I/O zero-byte & EOF/OSError paths
    assert _pread_exact(-1, 0, 0) == b""
    with pytest.raises(EOFError):
        _pread_exact(-1, 4, 0, pread_fn=lambda fd, n, off: b"")
    assert _preadv_exact(-1, [], 0) == 0
    with pytest.raises(EOFError):
        _preadv_exact(-1, [memoryview(bytearray(4))], 0, preadv_fn=lambda fd, iovs, off: 0)
    assert _pwritev_exact(-1, [], 0) == 0
    with pytest.raises(OSError):
        _pwritev_exact(-1, [b"abcd"], 0, pwritev_fn=lambda fd, iovs, off: 0)

    # Multi-iov short preadv/pwritev advancing across buffers
    raw_file = tmp_path / "iov.bin"
    fd = os.open(raw_file, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        cnt = [0]
        _pwritev_exact(
            fd,
            [b"abc", b"defgh"],
            0,
            pwritev_fn=lambda f, iovs, o: os.pwrite(f, bytes(iovs[0][:2]), o),
            call_counter=cnt,
        )
        assert cnt[0] >= 4
        b1, b2 = bytearray(3), bytearray(5)
        rcnt = [0]
        _preadv_exact(
            fd,
            [memoryview(b1), memoryview(b2)],
            0,
            preadv_fn=lambda f, iovs, o: (lambda d: (iovs[0][: len(d)].__setitem__(slice(None), d), len(d))[1])(
                os.pread(f, min(2, len(iovs[0])), o)
            ),
            call_counter=rcnt,
        )
        assert bytes(b1) == b"abc" and bytes(b2) == b"defgh" and rcnt[0] >= 4
    finally:
        os.close(fd)

    # _tensor_byte_memoryview edges
    buf = torch.zeros((8,), dtype=torch.uint8)
    assert len(_tensor_byte_memoryview(buf, 0)) == 0
    with pytest.raises(ValueError):
        _tensor_byte_memoryview(torch.zeros((8,), dtype=torch.float32), 4)
    with pytest.raises(ValueError):
        _tensor_byte_memoryview(buf, 16)

    # Corrupt safetensors headers rejected fail-closed
    with pytest.raises(FileNotFoundError):
        parse_safetensors_header_v80(tmp_path / "missing.safetensors")

    def _write_raw(name: str, data: bytes) -> Path:
        p = tmp_path / name
        p.write_bytes(data)
        return p

    for bad_name, blob in (
        ("trunc.st", b"123"),
        ("zero_hdr.st", struct.pack("<Q", 0) + b"x"),
        ("past_eof.st", struct.pack("<Q", 100) + b"{}"),
        ("bad_json.st", struct.pack("<Q", 3) + b"{x}"),
        ("not_obj.st", struct.pack("<Q", 2) + b"[]"),
        ("bad_meta.st", struct.pack("<Q", 20) + b'{"__metadata__":[1]}'),
    ):
        with pytest.raises(ValueError):
            parse_safetensors_header_v80(_write_raw(bad_name, blob))

    # Huge header > max_header_bytes
    with pytest.raises(ValueError):
        parse_safetensors_header_v80(_write_raw("big_hdr.st", struct.pack("<Q", 50) + b" " * 50), max_header_bytes=10)

    # Bad tensor spec: gap, overlap, trailing bytes, wrong dtype, wrong length
    def _make_st(hdr_obj: dict[str, Any], payload: bytes, fname: str) -> Path:
        hb = json.dumps(hdr_obj).encode("utf-8")
        return _write_raw(fname, struct.pack("<Q", len(hb)) + hb + payload)

    with pytest.raises(ValueError):
        parse_safetensors_header_v80(
            _make_st({"a": {"dtype": "BOGUS", "shape": [1], "data_offsets": [0, 4]}}, b"0" * 4, "b1.st")
        )
    with pytest.raises(ValueError):
        parse_safetensors_header_v80(
            _make_st({"a": {"dtype": "F32", "shape": "bad", "data_offsets": [0, 4]}}, b"0" * 4, "b2.st")
        )
    with pytest.raises(ValueError):
        parse_safetensors_header_v80(
            _make_st({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}, b"0" * 4, "b3.st")
        )
    with pytest.raises(ValueError):
        parse_safetensors_header_v80(
            _make_st({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 8]}}, b"0" * 4, "b4.st")
        )
    with pytest.raises(ValueError):
        parse_safetensors_header_v80(
            _make_st({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"0" * 4, "b5.st")
        )
    with pytest.raises(ValueError):
        parse_safetensors_header_v80(
            _make_st({"a": {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]}}, b"0" * 6, "b6.st")
        )
    with pytest.raises(ValueError):
        parse_safetensors_header_v80(
            _make_st(
                {
                    "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                    "b": {"dtype": "F32", "shape": [1], "data_offsets": [2, 6]},
                },
                b"0" * 6,
                "b7.st",
            )
        )
    with pytest.raises(ValueError):
        parse_safetensors_header_v80(
            _make_st({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"0" * 8, "b8.st")
        )

    # HostWeightCacheV80 LRU, zero-cap, overwrite, unfreeze, clear, invalid policy
    with pytest.raises(ValueError):
        HostWeightCacheV80(10, policy="invalid")  # type: ignore[arg-type]
    c0 = HostWeightCacheV80(0)
    assert c0.get(("a",)) is None and not c0.put_from_view(("a",), memoryview(b"x"))
    clru = HostWeightCacheV80(6, policy="lru")
    clru.put(("a",), b"123")
    clru.put(("b",), b"456")
    assert clru.get(("a",)) == b"123"
    clru.put(("c",), b"789")
    assert clru.get(("b",)) is None and clru.get(("a",)) == b"123"
    clru.put(("a",), b"99")
    clru.freeze()
    assert not clru.put_from_view(("d",), memoryview(b"1"))
    clru.unfreeze()
    clru.clear()
    assert clru.used_bytes == 0

    # LazySafetensorsReaderV80 single-file, cache hits on full/1D/2D/3D, and error branches
    ckpt_dir = tmp_path / "rw_ckpt"
    tmap = {
        "t1": torch.arange(8, dtype=torch.float32),
        "t2": torch.arange(12, dtype=torch.float32).view(3, 4),
        "t3": torch.arange(24, dtype=torch.float32).view(2, 3, 4),
    }
    write_checkpoint_safetensors_v80(ckpt_dir, tmap, metadata={"tag": "ok"})
    with LazySafetensorsReaderV80(ckpt_dir / "model.safetensors", host_cache_bytes=4096) as r:
        st = torch.empty((1024,), dtype=torch.uint8)
        for _ in range(2):
            assert torch.equal(r.read_tensor_into_buffer("t1", st).clone(), tmap["t1"])
            assert torch.equal(r.read_slice_1d_into_buffer("t1", 2, 4, st).clone(), tmap["t1"][2:6])
            assert torch.equal(r.read_slice_2d_into_buffer("t2", 1, 2, 0, 4, st).clone(), tmap["t2"][1:3])
            assert torch.equal(r.read_slice_3d_first_dim_into_buffer("t3", 0, 1, st).clone(), tmap["t3"][:1])
        assert r.bytes_served_cache > 0
        r.reset_io_counters()
        assert r.bytes_read_ssd == 0
        with pytest.raises(KeyError):
            r.meta("missing")
        with pytest.raises(ValueError):
            r.read_slice_1d_into_buffer("t2", 0, 1, st)
        with pytest.raises(ValueError):
            r.read_slice_2d_into_buffer("t1", 0, 1, 0, 1, st)
        with pytest.raises(ValueError):
            r.read_slice_3d_first_dim_into_buffer("t2", 0, 1, st)

    # Single-file directory without index + missing checkpoint errors
    (ckpt_dir / "model.safetensors.index.json").unlink()
    with LazySafetensorsReaderV80(ckpt_dir) as r_single:
        assert r_single.has_tensor("t1")
    with pytest.raises(FileNotFoundError):
        LazySafetensorsReaderV80(tmp_path / "nope")
    empty_d = tmp_path / "empty_d"
    empty_d.mkdir()
    with pytest.raises(FileNotFoundError):
        LazySafetensorsReaderV80(empty_d)

    # StreamingSafetensorsWriterV80 error & unaligned float NaN scan branches
    with pytest.raises(ValueError):
        StreamingSafetensorsWriterV80(tmp_path / "w_badmeta", metadata={"k": 1})  # type: ignore[dict-item]
    w = StreamingSafetensorsWriterV80(tmp_path / "w_unaligned")
    with pytest.raises(RuntimeError):
        w.finalize()
    with pytest.raises(ValueError):
        w.prepare_planned_shards([])
    with pytest.raises(ValueError):
        w.prepare_planned_shards([("__metadata__", torch.float32, (2,))])
    with pytest.raises(ValueError):
        w.prepare_planned_shards([("a", torch.float32, (2,)), ("a", torch.float32, (2,))])
    w.prepare_planned_shards([("f", torch.float32, (2,))])
    with pytest.raises(RuntimeError):
        w.prepare_planned_shards([("f", torch.float32, (2,))])
    with pytest.raises(KeyError):
        w.write_tensor_bytes_from_staging("nope", torch.zeros((8,), dtype=torch.uint8), 4)
    with pytest.raises(ValueError):
        w.write_tensor_bytes_from_staging("f", torch.zeros((16,), dtype=torch.uint8), 12)
    # Write NaN via 3-byte unaligned staging so finalize() aligned scan catches it!
    bad_f = torch.tensor([1.0, float("nan")], dtype=torch.float32)
    w.write_tensor_from_cpu_tensor("f", bad_f, torch.empty((3,), dtype=torch.uint8))
    with pytest.raises(ValueError, match="Non-finite"):
        w.finalize()
    w.close_abort()

    # Aligned NaN rejected immediately & disk cap rejected before writing
    w_cap = StreamingSafetensorsWriterV80(tmp_path / "w_cap", max_disk_bytes=10)
    with pytest.raises(OSError):
        w_cap.prepare_planned_shards([("big", torch.float32, (16,))])
    w_nan = StreamingSafetensorsWriterV80(tmp_path / "w_nan")
    w_nan.prepare_planned_shards([("f", torch.float32, (2,))])
    with pytest.raises(ValueError, match="Non-finite"):
        w_nan.write_tensor_from_cpu_tensor("f", bad_f, torch.empty((16,), dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="Incomplete"):
        w_nan.finalize()
    w_nan.close_abort()


def test_planner_streamer_config_kernels_and_cli_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Planner: default live discovery, tight RAM spill path, infeasible plan, MoE validation
    hw_live = discover_live_hardware_profile_v80(device=torch.device("cpu"))
    hw_live.validate()
    prof_moe = ModelProfileV80(
        num_layers=2,
        hidden_dim=8,
        ffn_dim=16,
        vocab_size=32,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        num_experts=4,
        moe_topk=2,
        expert_ffn_dim=8,
    )
    prof_moe.validate()
    assert prof_moe.estimated_w_in_bytes() > 0
    with pytest.raises(ValueError):
        ModelProfileV80(1, 8, 16, 32, 3, 2, 4).validate()
    with pytest.raises(ValueError):
        ModelProfileV80(1, 8, 16, 32, 2, 1, 4, num_experts=2, moe_topk=5, expert_ffn_dim=4).validate()

    planner = TileBudgetPlannerV80()
    with pytest.raises(ValueError):
        planner._candidate_powers(1, strict_lt=True, min_v=1)
    hw_tiny = HardwareProfileV80(
        vram_cap_bytes=4096,
        ram_cap_bytes=4096,
        disk_cap_bytes=4096,
        host_os_overhead_bytes=0,
        cuda_runtime_overhead_bytes=0,
        gpu_solver_base_bytes=0,
    )
    with pytest.raises(ValueError, match="No feasible tile plan"):
        planner.plan(prof_moe, hw_tiny, n_cal=4)

    # Streamer cap checks + mock CUDA stream D2H + unreleased slot guard
    with pytest.raises(MemoryError):
        DoubleBufferedGPUStreamerV80(128, torch.device("cpu"), slots=2, vram_cap_bytes=100)
    with pytest.raises(MemoryError):
        DoubleBufferedGPUStreamerV80(128, torch.device("cpu"), slots=2, ram_cap_bytes=100)
    st = DoubleBufferedGPUStreamerV80(128, torch.device("cpu"), slots=1)
    with pytest.raises(ValueError):
        st.load_tensor_to_slot(0, torch.zeros((256,), dtype=torch.uint8))
    with pytest.raises(ValueError):
        st.enqueue_output_write(0, torch.zeros((256,), dtype=torch.uint8), lambda h, n: None)

    # Exercise mock CUDA stream output write + drain + synchronize_compute_to_current
    class _Ev:
        def record(self, _s: Any = None) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _Str:
        def __enter__(self) -> _Str:
            return self

        def __exit__(self, *a: Any) -> None:
            pass

        def wait_event(self, _e: Any) -> None:
            pass

        def wait_stream(self, _s: Any) -> None:
            pass

    st._use_real_cuda_streams = True
    st.stream_h2d, st.stream_compute, st.stream_d2h = _Str(), _Str(), _Str()
    st.ev_h2d_done, st.ev_compute_in_done, st.ev_compute_out_done, st.ev_d2h_done = [_Ev()], [_Ev()], [_Ev()], [_Ev()]
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: _Str())
    st.load_tensor_to_slot(0, torch.zeros((16,), dtype=torch.uint8))
    st.load_tensor_to_slot(0, torch.zeros((16,), dtype=torch.uint8))  # triggers unreleased guard!
    st.synchronize_compute_to_current()
    written: list[int] = []
    st.enqueue_output_write(0, torch.ones((16,), dtype=torch.uint8), lambda h, n: written.append(n))
    st.enqueue_output_write(0, torch.ones((8,), dtype=torch.uint8), lambda h, n: written.append(n))
    st.drain_outputs()
    assert written == [16, 8]

    # Config / semantics / inventory / atomic publish rollback
    with pytest.raises(ValueError):
        OOCTranspileConfigV80(schedule="3pass").validate()  # type: ignore[arg-type]
    OOCTranspileConfigV80(rms_eps=1e-5, rope_theta=10_000.0).validate()
    with pytest.raises(ValueError):
        _validate_input_ids_v80(torch.ones((2, 2), dtype=torch.bool), 10)
    with pytest.raises(ValueError):
        _validate_input_ids_v80(torch.empty((2, 0), dtype=torch.long), 10)
    with pytest.raises(ValueError):
        _validate_input_ids_v80(torch.tensor([[12]], dtype=torch.long), 10)
    with pytest.raises(ValueError):
        _validate_input_ids_v80(torch.tensor([1, 2], dtype=torch.long), 10)

    cfg_p = tmp_path / "vlm_config.json"
    cfg_p.write_text(
        json.dumps(
            {
                "text_config": {
                    "model_type": "llama",
                    "num_hidden_layers": 2,
                    "hidden_size": 8,
                    "intermediate_size": 16,
                    "vocab_size": 32,
                    "num_attention_heads": 2,
                    "num_local_experts": 2,
                    "num_experts_per_tok": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    vlm_prof, vlm_raw = parse_model_profile_from_config_json_v80(cfg_p)
    assert vlm_prof.head_dim == 4 and vlm_prof.num_experts == 2
    sem_vlm = _extract_checkpoint_semantics_v80(vlm_raw, OOCTranspileConfigV80())
    assert sem_vlm.attention_bias_expected is False
    with pytest.raises(ValueError):
        _extract_checkpoint_semantics_v80({"rope_scaling": "bad"}, OOCTranspileConfigV80())
    with pytest.raises(ValueError):
        _extract_checkpoint_semantics_v80({"rope_scaling": {"type": "yarn"}}, OOCTranspileConfigV80())
    with pytest.raises(ValueError):
        _validate_checkpoint_tensor_inventory_v80({"model.embed_tokens.weight"}, vlm_prof, sem_vlm)

    # Atomic publish rollback preserves original file when os.replace fails mid-publish
    stage_d = tmp_path / "stage_fail"
    final_d = tmp_path / "final_keep"
    stage_d.mkdir()
    final_d.mkdir()
    (final_d / "config.json").write_text('{"orig": 1}', encoding="utf-8")
    (stage_d / "config.json").write_text('{"new": 2}', encoding="utf-8")
    (stage_d / "model.safetensors").write_bytes(b"new_blob")
    real_replace = os.replace
    calls = {"n": 0}

    def _flaky_replace(src: Any, dst: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("simulated mid-publish failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _flaky_replace)
    with pytest.raises(OSError, match="simulated"):
        _publish_staged_checkpoint_atomically_v80(stage_d, final_d)
    monkeypatch.setattr(os, "replace", real_replace)
    assert (final_d / "config.json").read_text(encoding="utf-8") == '{"orig": 1}'

    # Kernel edge branches
    assert _ffn_candidate_width_grid(4, 0.5)[1] == 2
    x = torch.ones((1, 1, 4), dtype=torch.float32)
    assert _rms_norm_device_v80(x, torch.ones((4,)), cast_before_gain=False).shape == (1, 1, 4)
    q = torch.ones((1, 2, 1, 4), dtype=torch.float32)
    k = torch.ones((1, 2, 1, 4), dtype=torch.float32)
    v = torch.ones((1, 2, 1, 4), dtype=torch.float32)
    qr, kr = _apply_rope_device_v80(q, k, positions=torch.zeros((1, 1)))
    assert _tiled_causal_gqa_v80(qr, kr, v).shape == (1, 2, 1, 4)
    with pytest.raises(ValueError):
        _apply_rope_device_v80(torch.ones((1, 1, 1, 3)), torch.ones((1, 1, 1, 3)))
    with pytest.raises(ValueError):
        _tiled_causal_gqa_v80(torch.ones((1, 3, 2, 4)), torch.ones((1, 2, 2, 4)), torch.ones((1, 2, 2, 4)))
    with pytest.raises(ValueError):
        block_schur_solve_v80(torch.eye(2), torch.zeros((1, 1)), torch.eye(1), torch.zeros((2, 1)), torch.zeros((1, 1)))
    with pytest.raises(ValueError):
        moe_expert_tile_forward_device_v80(torch.ones((2, 4)), torch.ones((1, 4)), [], topk=2)
    with pytest.raises(ValueError):
        moe_expert_tile_forward_device_v80(torch.ones((2, 4)), lambda: iter([]), [], topk=1)
    with pytest.raises(ValueError):
        moe_expert_tile_forward_device_v80(torch.ones((2, 4)), torch.ones((2, 4)), [], topk=1)
    with pytest.raises(ValueError):
        vocab_row_tile_svd_and_compile_v80(
            lambda: iter([]),
            vocab_size=4,
            hidden_dim=2,
            head_size=2,
            tail_rank=1,
            device=torch.device("cpu"),
            orig_dtype=torch.float32,
        )
    with pytest.raises(ValueError):
        vocab_row_tile_svd_and_compile_v80(
            lambda: iter([(0, 4, torch.ones((4, 2)))]),
            vocab_size=4,
            hidden_dim=2,
            head_size=2,
            tail_rank=1,
            device=torch.device("cpu"),
            orig_dtype=torch.float32,
        )
    with pytest.raises(ValueError):
        solve_global_ffn_dp_device_v80(torch.ones((2,)), [1], 2)
    with pytest.raises(ValueError):
        solve_global_ffn_dp_device_v80(torch.ones((2, 2)), [1], 2)

    # Full pure-device schedule MoE + 1-pass passthrough
    prof_m = ModelProfileV80(
        1,
        8,
        8,
        16,
        2,
        1,
        4,
        num_experts=2,
        moe_topk=1,
        expert_ffn_dim=6,
        weight_elem_bytes=4,
        act_elem_bytes=4,
        out_elem_bytes=4,
    )
    w_m = _build_synthetic_miniature_checkpoint_v80(tmp_path / "moe_dev_in", prof_m, dtype=torch.float32, seed=55)
    sem_m = CheckpointSemanticsV80("qwen2", 1e-6, 1e6, 1.0, False, True)
    dev_m = _run_full_schedule_pure_device_v80(
        w_m,
        prof_m,
        sem_m,
        torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
        cfg=OOCTranspileConfigV80(schedule="2pass", ffn_keep_ratio=0.5, ridge_mu=1e-2, q_chunk=2, k_chunk=2),
        f_tile=4,
        e_tile=1,
        c_v=4,
        microbatch_m=4,
        compute_dtype=torch.float32,
    )
    assert bool(dev_m["all_ok"])

    # Calibration loader + resolve_hf_checkpoint_dir + CLI --hf-model & --smoke --out-json
    cal_file = tmp_path / "cal.json"
    cal_file.write_text(json.dumps([0, 1, 2, 3, 4, 5, 6, 7]), encoding="utf-8")
    ids_f, src_f = _build_real_calibration_ids_v80(
        tmp_path, vocab_size=16, n_cal=8, seq_len=4, seed=1, cal_tokens_file=str(cal_file)
    )
    assert ids_f.shape == (2, 4) and src_f.startswith("file:")
    with pytest.raises(FileNotFoundError):
        _build_real_calibration_ids_v80(
            tmp_path, vocab_size=16, n_cal=4, seq_len=4, seed=1, cal_tokens_file=str(tmp_path / "no.json")
        )
    bad_cal = tmp_path / "bad_cal.json"
    bad_cal.write_text(json.dumps([True, 1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError):
        _build_real_calibration_ids_v80(
            tmp_path, vocab_size=16, n_cal=4, seq_len=4, seed=1, cal_tokens_file=str(bad_cal)
        )
    with pytest.raises(FileNotFoundError):
        _build_real_calibration_ids_v80(tmp_path, vocab_size=16, n_cal=4, seq_len=4, seed=1, allow_synthetic_cal=False)
    ids_syn, _ = _build_real_calibration_ids_v80(
        tmp_path, vocab_size=16, n_cal=4, seq_len=4, seed=1, allow_synthetic_cal=True
    )
    assert ids_syn.shape == (1, 4)

    assert resolve_hf_checkpoint_dir_v80(str(tmp_path / "moe_dev_in")) == (tmp_path / "moe_dev_in").resolve()
    with pytest.raises(FileNotFoundError):
        resolve_hf_checkpoint_dir_v80(str(cal_file))
    with pytest.raises(FileNotFoundError):
        resolve_hf_checkpoint_dir_v80("/nonexistent/path")
    with pytest.raises(FileNotFoundError):
        resolve_hf_checkpoint_dir_v80("not_an_org_repo")

    # Run CLI --hf-model on local synthetic checkpoint & --smoke --out-json
    out_json = tmp_path / "smoke_out.json"
    assert main(["--smoke", "--device", "cpu", "--out-json", str(out_json)], smoke_fn=run_smoke_v80) == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["smoke_passed"] is True

    # B07: production --hf-model MUST fail closed on CPU or when CUDA is unavailable!
    hf_out_dir = tmp_path / "hf_cli_out"
    hf_cli_argv = [
        "--hf-model",
        str(tmp_path / "moe_dev_in"),
        "--output-dir",
        str(hf_out_dir),
        "--schedule",
        "1pass",
        "--ffn-keep-ratio",
        "0.5",
        "--n-cal",
        "4",
        "--seq-len",
        "4",
        "--allow-synthetic-cal",
        "--dtype",
        "fp32",
        "--max-vram-bytes",
        str(16 * 1024 * 1024 * 1024),
        "--max-ram-bytes",
        str(16 * 1024 * 1024 * 1024),
        "--max-disk-bytes",
        str(16 * 1024 * 1024 * 1024),
    ]
    with pytest.raises(RuntimeError, match="requires a live CUDA GPU"):
        main([*hf_cli_argv, "--device", "cpu"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires a live CUDA GPU"):
        main(hf_cli_argv)

    # Verify CLI --hf-model end-to-end wiring when CUDA guard passes (runs transpiler on CPU in unit test)
    import chord_v80.ooc_streaming.cli as _cli_mod

    orig_transpiler_cls = _cli_mod.StreamingOOCTranspilerV80
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        _cli_mod,
        "discover_live_hardware_profile_v80",
        lambda **kw: discover_live_hardware_profile_v80(
            max_vram_bytes=kw["max_vram_bytes"],
            max_ram_bytes=kw["max_ram_bytes"],
            max_disk_bytes=kw["max_disk_bytes"],
            device=torch.device("cpu"),
        ),
    )
    orig_cal_fn = _cli_mod._build_real_calibration_ids_v80
    monkeypatch.setattr(
        _cli_mod,
        "_build_real_calibration_ids_v80",
        lambda *a, **kw: orig_cal_fn(*a, **{**kw, "device": torch.device("cpu")}),
    )
    monkeypatch.setattr(
        _cli_mod,
        "StreamingOOCTranspilerV80",
        lambda ckpt, out_d, **kw: orig_transpiler_cls(
            ckpt, out_d, cfg=kw["cfg"], hw=kw["hw"], device=torch.device("cpu"), compute_dtype=kw["compute_dtype"]
        ),
    )
    assert main([*hf_cli_argv, "--device", "cuda"]) == 0
    assert (hf_out_dir / "chord_manifest.json").is_file()

    # Source/dest overlap guard in StreamingOOCTranspilerV80
    with pytest.raises(ValueError):
        StreamingOOCTranspilerV80(
            tmp_path / "moe_dev_in",
            tmp_path / "moe_dev_in",
            cfg=OOCTranspileConfigV80(),
            hw=hw_live,
            device=torch.device("cpu"),
        )

    # CLI mutually exclusive & missing mode errors
    with pytest.raises(SystemExit):
        main([])
    with pytest.raises(SystemExit):
        main(["--self-test", "--smoke"])
    assert isinstance(sys.version, str)


def test_ooc_reader_writer_config_and_streamer_edge_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from chord_v80.ooc_streaming.config import _ActivationSpillStoreV80
    from chord_v80.ooc_streaming.safetensors_reader import _resolve_trusted_shard_path
    from chord_v80.ooc_streaming.transpiler_ops import build_output_specs_v80

    # 1. _resolve_trusted_shard_path: untrusted symlink rejected + HF snapshots/../blobs symlink allowed
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"0" * 16)
    root_bad = tmp_path / "bad_root"
    root_bad.mkdir()
    bad_link = root_bad / "model.safetensors"
    bad_link.symlink_to(outside)
    with pytest.raises(ValueError, match="Path traversal/untrusted symlink"):
        _resolve_trusted_shard_path(root_bad, bad_link, "bad")

    hf_cache = tmp_path / "hf_cache"
    blobs = hf_cache / "blobs"
    snap = hf_cache / "snapshots" / "rev1"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    blob_f = blobs / "abc123"
    blob_f.write_bytes(b"0" * 16)
    snap_link = snap / "model.safetensors"
    snap_link.symlink_to(blob_f)
    assert _resolve_trusted_shard_path(snap, snap_link, "hf") == blob_f.resolve()

    # 2. LazySafetensorsReaderV80 malformed index, empty map, traversal, missing shard, dup/mismatch/extra, 0-byte reads
    def _mk_idx_dir(name: str, idx_obj: Any, shards: dict[str, dict[str, torch.Tensor]] | None = None) -> Path:
        d = tmp_path / name
        d.mkdir()
        (d / "model.safetensors.index.json").write_text(json.dumps(idx_obj), encoding="utf-8")
        if shards:
            for sname, td in shards.items():
                sub = d / f"_tmp_{sname}"
                write_checkpoint_safetensors_v80(sub, td)
                os.replace(sub / "model.safetensors", d / sname)
        return d

    with pytest.raises(ValueError, match="Malformed"):
        LazySafetensorsReaderV80(_mk_idx_dir("idx_bad", {"oops": 1}))
    with pytest.raises(ValueError, match="Empty weight_map"):
        LazySafetensorsReaderV80(_mk_idx_dir("idx_empty", {"weight_map": {}}))
    with pytest.raises(ValueError, match="Path traversal"):
        LazySafetensorsReaderV80(_mk_idx_dir("idx_trav", {"weight_map": {"a": "../a.safetensors"}}))
    with pytest.raises(FileNotFoundError, match="Missing shard"):
        LazySafetensorsReaderV80(_mk_idx_dir("idx_miss_sh", {"weight_map": {"a": "missing.safetensors"}}))
    with pytest.raises(ValueError, match="Duplicate tensor"):
        LazySafetensorsReaderV80(
            _mk_idx_dir(
                "idx_dup",
                {"weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}},
                {"s1.safetensors": {"a": torch.zeros((2,))}, "s2.safetensors": {"a": torch.zeros((2,))}},
            )
        )
    with pytest.raises(ValueError, match="missing from shard"):
        LazySafetensorsReaderV80(
            _mk_idx_dir(
                "idx_miss_t",
                {"weight_map": {"a": "s1.safetensors", "missing": "s1.safetensors"}},
                {"s1.safetensors": {"a": torch.zeros((2,))}},
            )
        )
    with pytest.raises(ValueError, match="shard mismatch"):
        LazySafetensorsReaderV80(
            _mk_idx_dir(
                "idx_mism",
                {"weight_map": {"a": "s2.safetensors", "b": "s1.safetensors"}},
                {"s1.safetensors": {"a": torch.zeros((2,))}, "s2.safetensors": {"b": torch.zeros((2,))}},
            )
        )
    with pytest.raises(ValueError, match="extra tensors"):
        LazySafetensorsReaderV80(
            _mk_idx_dir(
                "idx_extra",
                {"weight_map": {"a": "s1.safetensors"}},
                {"s1.safetensors": {"a": torch.zeros((2,)), "extra": torch.zeros((2,))}},
            )
        )

    # Zero-byte & oversized staging buffer reads on 0-elem, 1D, 2D, 3D tensors
    d_edge = tmp_path / "reader_edge"
    write_checkpoint_safetensors_v80(
        d_edge,
        {
            "empty": torch.zeros((0,), dtype=torch.float32),
            "v1": torch.ones((4,), dtype=torch.float32),
            "m2": torch.ones((2, 4), dtype=torch.float32),
            "e3": torch.ones((2, 2, 2), dtype=torch.float32),
        },
    )
    tiny_stg = torch.empty((4,), dtype=torch.uint8)
    big_stg = torch.empty((1024,), dtype=torch.uint8)
    with LazySafetensorsReaderV80(d_edge, host_cache_bytes=2048) as r_e:
        assert r_e.read_tensor_into_buffer("empty", big_stg).numel() == 0
        assert r_e.read_slice_2d_into_buffer("m2", 0, 0, 0, 4, big_stg).shape == (0, 4)
        assert r_e.read_slice_1d_into_buffer("v1", 0, 0, big_stg).shape == (0,)
        assert r_e.read_slice_3d_first_dim_into_buffer("e3", 0, 0, big_stg).shape == (0, 2, 2)
        with pytest.raises(ValueError, match="exceeds staging"):
            r_e.read_tensor_into_buffer("v1", tiny_stg)
        with pytest.raises(ValueError, match="exceeds staging"):
            r_e.read_slice_2d_into_buffer("m2", 0, 2, 0, 4, tiny_stg)
        with pytest.raises(ValueError, match="exceeds staging"):
            r_e.read_slice_1d_into_buffer("v1", 0, 4, tiny_stg)
        with pytest.raises(ValueError, match="exceeds staging"):
            r_e.read_slice_3d_first_dim_into_buffer("e3", 0, 2, tiny_stg)
        # Force OSError during close() fd cleanup
        r_e._fds[Path("fake_fd")] = 999999

    # 3. StreamingSafetensorsWriterV80 remaining error/edge branches
    w_bad = StreamingSafetensorsWriterV80(tmp_path / "w_bad")
    with pytest.raises(ValueError, match="Unsupported output dtype"):
        w_bad.prepare_planned_shards([("c", torch.complex64, (2,))])
    with pytest.raises(RuntimeError, match="prepared"):
        w_bad.write_tensor_bytes_from_staging("a", big_stg, 4)

    w_ok = StreamingSafetensorsWriterV80(tmp_path / "w_ok")
    w_ok.prepare_planned_shards([("a", torch.float32, (2,))])
    w_ok.write_tensor_bytes_from_staging("a", big_stg, 0)
    with pytest.raises(ValueError, match="non-empty"):
        w_ok.write_tensor_from_cpu_tensor("a", torch.ones((2,)), torch.empty((0,), dtype=torch.uint8))
    # Unaligned finite float bytes [0, 3) then [3, 8) -> unaligned finite scan + no-index finalize
    raw_f = torch.tensor([1.0, 2.0], dtype=torch.float32).view(torch.uint8)
    big_stg[:3].copy_(raw_f[:3])
    w_ok.write_tensor_bytes_from_staging("a", big_stg, 3, byte_offset_in_tensor=0)
    big_stg[:5].copy_(raw_f[3:8])
    w_ok.write_tensor_bytes_from_staging("a", big_stg, 5, byte_offset_in_tensor=3)
    fin = w_ok.finalize(write_index_always=False)
    assert fin["index_path"] is None
    with pytest.raises(RuntimeError, match="already finalized"):
        w_ok.finalize()

    w_gap = StreamingSafetensorsWriterV80(tmp_path / "w_gap")
    w_gap.prepare_planned_shards([("a", torch.float32, (2,))])
    big_stg[:4].copy_(raw_f[:4])
    w_gap.write_tensor_bytes_from_staging("a", big_stg, 4, byte_offset_in_tensor=4)
    with pytest.raises(RuntimeError, match="non-contiguous"):
        w_gap.finalize()
    w_gap._fds[Path("fake")] = 999999
    w_gap._created_files.append(tmp_path / "nonexistent_created_file")
    w_gap.close_abort()

    # write_checkpoint_safetensors_v80 abort path on NaN
    with pytest.raises(ValueError, match="Non-finite"):
        write_checkpoint_safetensors_v80(tmp_path / "w_nan_abort", {"x": torch.tensor([float("nan")])})
    # Fake non-CPU tensor check in write_tensor_from_cpu_tensor
    w_nc = StreamingSafetensorsWriterV80(tmp_path / "w_nc")
    w_nc.prepare_planned_shards([("a", torch.float32, (2,))])

    class _FakeGpuTensor:
        device = torch.device("cuda", 0)

    with pytest.raises(ValueError, match="CPU staging tensor"):
        w_nc.write_tensor_from_cpu_tensor("a", _FakeGpuTensor(), big_stg)  # type: ignore[arg-type]
    w_nc.close_abort()

    # 4. _ActivationSpillStoreV80, config.py, and atomic publish edge branches
    sp = _ActivationSpillStoreV80(tmp_path)
    sp.spill("k", torch.ones((2, 2)), big_stg)
    with pytest.raises(ValueError, match="non-empty"):
        sp.reload("k", torch.device("cpu"), torch.empty((0,), dtype=torch.uint8))
    os.close(sp._fd)  # make close() hit OSError branch
    sp.close()
    sp.close()  # second close hits self._fd < 0 and non-existent path

    with pytest.raises(FileNotFoundError):
        parse_model_profile_from_config_json_v80(tmp_path / "no_cfg.json")
    bad_list = tmp_path / "list_cfg.json"
    bad_list.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        parse_model_profile_from_config_json_v80(bad_list)
    miss_cfg = tmp_path / "miss_cfg.json"
    miss_cfg.write_text('{"num_hidden_layers": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required"):
        parse_model_profile_from_config_json_v80(miss_cfg)
    nondiv = tmp_path / "nondiv_cfg.json"
    nondiv.write_text(
        json.dumps(
            {
                "num_hidden_layers": 1,
                "hidden_size": 7,
                "intermediate_size": 8,
                "vocab_size": 16,
                "num_attention_heads": 2,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not divisible"):
        parse_model_profile_from_config_json_v80(nondiv)

    sem_def = _extract_checkpoint_semantics_v80(
        {"rope_scaling": {"type": "default"}, "layer_types": ["full_attention"], "tie_word_embeddings": True},
        OOCTranspileConfigV80(),
    )
    assert sem_def.rope_linear_factor == 1.0 and sem_def.tie_word_embeddings is True
    assert (
        _extract_checkpoint_semantics_v80(
            {"rope_scaling": {"type": "linear", "factor": 2.0}}, OOCTranspileConfigV80()
        ).rope_linear_factor
        == 2.0
    )
    with pytest.raises(ValueError, match="hidden_act"):
        _extract_checkpoint_semantics_v80({"hidden_act": "gelu"}, OOCTranspileConfigV80())
    with pytest.raises(ValueError, match="Sliding-window"):
        _extract_checkpoint_semantics_v80({"use_sliding_window": True}, OOCTranspileConfigV80())
    with pytest.raises(ValueError, match="Sliding-window"):
        _extract_checkpoint_semantics_v80({"layer_types": ["sliding_attention"]}, OOCTranspileConfigV80())

    prof_t = ModelProfileV80(1, 8, 8, 16, 2, 1, 4)
    w_tied = _build_synthetic_miniature_checkpoint_v80(
        tmp_path / "tied_in", prof_t, dtype=torch.float32, seed=7, tie_word_embeddings=True
    )
    sem_tied = CheckpointSemanticsV80("qwen2", 1e-6, 1e6, 1.0, True, True)
    with pytest.raises(ValueError, match="unsupported/unhandled"):
        _validate_checkpoint_tensor_inventory_v80(set(w_tied.keys()) | {"model.bogus.weight"}, prof_t, sem_tied)

    # Atomic publish: non-ckpt file in final_dir + subdir in stage_dir + double-fault rollback failure
    st_d, fn_d = tmp_path / "st_df", tmp_path / "fn_df"
    st_d.mkdir()
    fn_d.mkdir()
    (fn_d / "README.txt").write_text("keep", encoding="utf-8")
    (fn_d / "config.json").write_text('{"old":1}', encoding="utf-8")
    (st_d / "sub").mkdir()
    (st_d / "config.json").write_text('{"new":2}', encoding="utf-8")
    (st_d / "model.safetensors").write_bytes(b"x")
    real_replace = os.replace
    n_rep = {"c": 0}

    def _double_fault_replace(a: Any, b: Any) -> None:
        n_rep["c"] += 1
        if n_rep["c"] >= 3:
            raise OSError("double fault")
        real_replace(a, b)

    monkeypatch.setattr(os, "replace", _double_fault_replace)
    with pytest.raises(OSError, match="rollback failed"):
        _publish_staged_checkpoint_atomically_v80(st_d, fn_d)
    monkeypatch.setattr(os, "replace", real_replace)

    # 5. Streamer full mock-CUDA __init__, acquire_host_in_slot, nbytes==0, cur==stream_compute
    class _FakeEv:
        def record(self, _s: Any = None) -> None:
            pass

        def synchronize(self) -> None:
            pass

    class _FakeStr:
        def __init__(self, device: Any = None) -> None:
            self.device = device

        def __enter__(self) -> _FakeStr:
            return self

        def __exit__(self, *a: Any) -> None:
            pass

        def wait_event(self, _e: Any) -> None:
            pass

        def wait_stream(self, _s: Any) -> None:
            pass

    real_empty = torch.empty

    def _cpu_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        kwargs.pop("pin_memory", None)
        if "device" in kwargs:
            kwargs["device"] = torch.device("cpu")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStr)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEv)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)
    monkeypatch.setattr(torch, "empty", _cpu_empty)
    st_c = DoubleBufferedGPUStreamerV80(64, torch.device("cuda", 0), slots=2)
    monkeypatch.setattr(torch, "empty", real_empty)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: st_c.stream_compute)
    st_c.load_tensor_to_slot(0, torch.empty((0,), dtype=torch.uint8))
    assert st_c.acquire_host_in_slot(0).numel() == 64
    st_c.synchronize_compute_to_current()
    with st_c.compute_context():
        st_c.enqueue_output_write(0, torch.empty((0,), dtype=torch.uint8), lambda h, n: None)
    st_c.drain_outputs()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    st_cpu = DoubleBufferedGPUStreamerV80(64, torch.device("cpu"), slots=1)
    st_cpu.load_tensor_to_slot(0, torch.empty((0,), dtype=torch.uint8))
    st_cpu.enqueue_output_write(0, torch.empty((0,), dtype=torch.uint8), lambda h, n: None)
    st_cpu.drain_outputs()

    # 6. cli.py tokenizer + cal-tokens-file errors + main --self-test mock
    cal_short = tmp_path / "cal_short.json"
    cal_short.write_text("[0, 1]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON list"):
        _build_real_calibration_ids_v80(
            tmp_path, vocab_size=16, n_cal=4, seq_len=4, seed=1, cal_tokens_file=str(cal_short)
        )
    cal_oor = tmp_path / "cal_oor.json"
    cal_oor.write_text("[0, 1, 2, 99]", encoding="utf-8")
    with pytest.raises(ValueError, match="out of range"):
        _build_real_calibration_ids_v80(
            tmp_path, vocab_size=16, n_cal=4, seq_len=4, seed=1, cal_tokens_file=str(cal_oor)
        )

    tok_dir = tmp_path / "tok_dir"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    enc_ret: list[Any] = [0, 1, 2, 3]

    class _FakeTok:
        def encode(self, _txt: str, add_special_tokens: bool = False) -> list[Any]:
            return list(enc_ret)

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeTok())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    ids_t, src_t = _build_real_calibration_ids_v80(tok_dir, vocab_size=16, n_cal=8, seq_len=4, seed=1)
    assert ids_t.shape == (2, 4) and src_t == "hf_local_tokenizer_passages"
    enc_ret = []
    with pytest.raises(ValueError, match="empty token sequence"):
        _build_real_calibration_ids_v80(tok_dir, vocab_size=16, n_cal=4, seq_len=4, seed=1)
    enc_ret = [99]
    with pytest.raises(ValueError, match="out-of-range"):
        _build_real_calibration_ids_v80(tok_dir, vocab_size=16, n_cal=4, seq_len=4, seed=1)

    assert main(["--self-test", "--device", "cpu"], self_test_fn=lambda device=None: {"mock_st": True}) == 0
    with pytest.raises(RuntimeError, match="self_test_fn"):
        main(["--self-test"])
    with pytest.raises(RuntimeError, match="smoke_fn"):
        main(["--smoke"])

    # 7. build_output_specs_v80 head=0 and head=vocab_size edge branches
    s0 = build_output_specs_v80(
        prof_t, set(w_tied.keys()), [4], compute_dtype=torch.float32, has_lm_head=False, v_head_eff=0, r_eff_vocab=2
    )
    s1 = build_output_specs_v80(
        prof_t, set(w_tied.keys()), [4], compute_dtype=torch.float32, has_lm_head=False, v_head_eff=16, r_eff_vocab=2
    )
    assert any(n == "chord_lm_head.u_tail" for n, _, _ in s0) and not any(n == "chord_lm_head.w_head" for n, _, _ in s0)
    assert any(n == "chord_lm_head.w_head" for n, _, _ in s1) and not any(n == "chord_lm_head.u_tail" for n, _, _ in s1)


def test_ooc_planner_reference_and_transpiler_edge_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    from chord_v80.ooc_streaming import transpiler as tr_mod
    from chord_v80.ooc_streaming.reference import (
        evaluate_compiled_checkpoint_dense_fp64_v80,
        monolithic_incore_transpile_reference_v80,
    )

    # 1. Planner: dense expert_bytes==0, mocked CUDA discovery, statvfs OSError, tight RAM spill, nt <= 4
    prof_d = ModelProfileV80(1, 4, 2, 4, 1, 1, 4, weight_elem_bytes=4, act_elem_bytes=4, out_elem_bytes=4)
    assert prof_d.expert_bytes() == 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (8 * 1024**3, 16 * 1024**3))
    monkeypatch.setattr(os, "statvfs", lambda _p: (_ for _ in ()).throw(OSError("no statvfs")))
    hw_m = discover_live_hardware_profile_v80(device=torch.device("cuda", 0))
    assert hw_m.vram_cap_bytes > 0 and hw_m.disk_cap_bytes > 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.undo()

    # Tiny model hits nt <= 4 branch; tight RAM hits activation_spill_needed=True & vram_b > vram_cap_bytes skip!
    hw_tight = HardwareProfileV80(
        vram_cap_bytes=200_000,
        ram_cap_bytes=40_000,
        disk_cap_bytes=10 * 1024 * 1024,
        host_os_overhead_bytes=0,
        cuda_runtime_overhead_bytes=0,
        gpu_solver_base_bytes=0,
    )
    pl_small = TileBudgetPlannerV80().plan(prof_d, hw_tight, n_cal=1, work_bytes_override=0)
    assert pl_small.predicted_makespan_s > 0.0

    # Force activation_spill_needed=True: 2*fr > ram_cap - 4*p_slot but 2*m_frame fits!
    prof_sp = ModelProfileV80(1, 16, 16, 32, 2, 1, 8, weight_elem_bytes=2, act_elem_bytes=4, out_elem_bytes=4)
    # n_cal=64 => fr = 64*16*4 = 4096 B, 2*fr = 8192 B; p_slot = 4096 B; slots=1 => 2*p_slot = 8192 B
    # host_res without spill = 8192 + 8192 = 16384 B; with spill (m=1 => 2*m_frame=128 B) = 8320 B!
    hw_sp = HardwareProfileV80(
        vram_cap_bytes=8 * 1024 * 1024,
        ram_cap_bytes=12_000,
        disk_cap_bytes=10 * 1024 * 1024,
        host_os_overhead_bytes=0,
        cuda_runtime_overhead_bytes=0,
        gpu_solver_base_bytes=0,
    )
    pl_sp = TileBudgetPlannerV80().plan(prof_sp, hw_sp, n_cal=64, work_bytes_override=0)
    assert pl_sp.activation_spill_needed is True

    # 2. reference.py: MoE 2pass + 1pass + rep==1 + tied/untied + vocab_tail_rank=0 + fit_terminal_rms_gain=False
    prof_moe = ModelProfileV80(
        1,
        8,
        8,
        16,
        2,
        2,
        4,
        num_experts=2,
        moe_topk=1,
        expert_ffn_dim=6,
        weight_elem_bytes=4,
        act_elem_bytes=4,
        out_elem_bytes=4,
    )
    w_moe = _build_synthetic_miniature_checkpoint_v80(tmp_path / "ref_moe", prof_moe, dtype=torch.float32, seed=9)
    ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    comp_m, _, _, _ = monolithic_incore_transpile_reference_v80(
        w_moe,
        prof_moe,
        ids,
        cfg=OOCTranspileConfigV80(schedule="2pass", ffn_keep_ratio=0.5, vocab_tail_rank=0, fit_terminal_rms_gain=False),
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
    )
    sem_moe = CheckpointSemanticsV80("qwen2", 1e-6, 1e6, 1.0, False, True)
    hf_m, lg_m = evaluate_compiled_checkpoint_dense_fp64_v80(comp_m, prof_moe, sem_moe, ids, device=torch.device("cpu"))
    assert hf_m.shape == (4, 8) and lg_m.shape == (4, 16)

    # Dense 1pass passthrough + vocab head_size=0 (only u_tail) + no-bias llama checkpoint
    prof_dn = ModelProfileV80(1, 8, 8, 16, 2, 2, 4, weight_elem_bytes=4, act_elem_bytes=4, out_elem_bytes=4)
    w_dn_full = _build_synthetic_miniature_checkpoint_v80(
        tmp_path / "ref_dn_raw", prof_dn, dtype=torch.float32, seed=11, tie_word_embeddings=True
    )
    w_dn = {k: v for k, v in w_dn_full.items() if not k.endswith(".bias")}
    write_checkpoint_safetensors_v80(tmp_path / "ref_dn", w_dn)
    cfg_dn = json.loads((tmp_path / "ref_dn_raw" / "config.json").read_text(encoding="utf-8"))
    cfg_dn["model_type"] = "llama"
    cfg_dn["attention_bias"] = False
    (tmp_path / "ref_dn" / "config.json").write_text(json.dumps(cfg_dn), encoding="utf-8")
    comp_d, _, _, _ = monolithic_incore_transpile_reference_v80(
        w_dn,
        prof_dn,
        ids,
        cfg=OOCTranspileConfigV80(schedule="1pass", ffn_keep_ratio=1.0, vocab_head_size=0, vocab_tail_rank=2),
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
    )
    sem_dn = CheckpointSemanticsV80("llama", 1e-6, 1e6, 1.0, True, False)
    _, lg_d = evaluate_compiled_checkpoint_dense_fp64_v80(comp_d, prof_dn, sem_dn, ids, device=torch.device("cpu"))
    assert lg_d.shape == (4, 16)

    # resolve_hf_checkpoint_dir_v80 mocked huggingface_hub success & ImportError
    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.snapshot_download = lambda **kw: str(tmp_path / "ref_dn")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    assert resolve_hf_checkpoint_dir_v80("org/repo") == (tmp_path / "ref_dn").resolve()
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(RuntimeError, match="huggingface_hub is required"):
        resolve_hf_checkpoint_dir_v80("org/repo")

    # 3. transpiler.py & transpiler_ops.py: 1pass dense OBS + spill + single-tile f_tile + tied vocab
    hw_ok = HardwareProfileV80(
        vram_cap_bytes=4 * 1024 * 1024,
        ram_cap_bytes=4 * 1024 * 1024,
        disk_cap_bytes=10 * 1024 * 1024,
        host_os_overhead_bytes=0,
        cuda_runtime_overhead_bytes=0,
        gpu_solver_base_bytes=0,
    )
    rep_1p = StreamingOOCTranspilerV80(
        tmp_path / "ref_dn",
        tmp_path / "out_1p_dense_spill",
        cfg=OOCTranspileConfigV80(
            schedule="1pass",
            ffn_keep_ratio=0.5,
            vocab_tail_rank=0,
            fit_terminal_rms_gain=False,
            force_activation_spill=True,
        ),
        hw=hw_ok,
        device=torch.device("cpu"),
        compute_dtype=torch.float32,
    ).run(ids, f_tile_override=prof_dn.ffn_dim)
    assert rep_1p["obs_all_ok"] is True and rep_1p["effective_tiles"]["activation_spill_used"] is True

    # Post-staging total_staged_disk_bytes > disk_cap_bytes guard
    hw_tight_post = HardwareProfileV80(
        vram_cap_bytes=4 * 1024 * 1024,
        ram_cap_bytes=4 * 1024 * 1024,
        disk_cap_bytes=20_000,
        host_os_overhead_bytes=0,
        cuda_runtime_overhead_bytes=0,
        gpu_solver_base_bytes=0,
    )
    orig_aw = tr_mod.atomic_write_text
    monkeypatch.setattr(tr_mod, "atomic_write_text", lambda p, txt: orig_aw(p, txt + (" " * 25_000)))
    with pytest.raises(OSError, match="Total staged checkpoint"):
        StreamingOOCTranspilerV80(
            tmp_path / "ref_dn",
            tmp_path / "out_err_post_disk",
            cfg=OOCTranspileConfigV80(schedule="1pass", ffn_keep_ratio=1.0, fit_terminal_rms_gain=False),
            hw=hw_tight_post,
            device=torch.device("cpu"),
            compute_dtype=torch.float32,
        ).run(ids)
    monkeypatch.setattr(tr_mod, "atomic_write_text", orig_aw)

    # Reader failure inside try: exercises writer is None & reader is None in except/finally
    orig_rdr = tr_mod.LazySafetensorsReaderV80
    rdr_calls = {"n": 0}

    def _fail_second_reader(*a: Any, **kw: Any) -> Any:
        rdr_calls["n"] += 1
        if rdr_calls["n"] == 2:
            raise OSError("simulated reader open failure")
        return orig_rdr(*a, **kw)

    monkeypatch.setattr(tr_mod, "LazySafetensorsReaderV80", _fail_second_reader)
    with pytest.raises(OSError, match="simulated reader open failure"):
        StreamingOOCTranspilerV80(
            tmp_path / "ref_dn",
            tmp_path / "out_err_rdr",
            cfg=OOCTranspileConfigV80(schedule="1pass"),
            hw=hw_ok,
            device=torch.device("cpu"),
            compute_dtype=torch.float32,
        ).run(ids)
    monkeypatch.setattr(tr_mod, "LazySafetensorsReaderV80", orig_rdr)

    # transpiler.py error paths: cache_cap_override, pre/post disk cap, fail-closed gate
    with pytest.raises(ValueError, match="cache_cap_override"):
        StreamingOOCTranspilerV80(
            tmp_path / "ref_dn",
            tmp_path / "out_err1",
            cfg=OOCTranspileConfigV80(schedule="1pass"),
            hw=hw_ok,
            device=torch.device("cpu"),
            compute_dtype=torch.float32,
        ).run(ids, cache_cap_override=10**9)

    hw_tiny_disk = HardwareProfileV80(
        vram_cap_bytes=4 * 1024 * 1024,
        ram_cap_bytes=4 * 1024 * 1024,
        disk_cap_bytes=4096,
        host_os_overhead_bytes=0,
        cuda_runtime_overhead_bytes=0,
        gpu_solver_base_bytes=0,
    )
    with pytest.raises(OSError, match="disk overhead"):
        StreamingOOCTranspilerV80(
            tmp_path / "ref_dn",
            tmp_path / "out_err2",
            cfg=OOCTranspileConfigV80(schedule="1pass"),
            hw=hw_tiny_disk,
            device=torch.device("cpu"),
            compute_dtype=torch.float32,
        ).run(ids)

    # Fail-closed gate abort (exercises except/finally writer.close_abort + spill_store.close)
    orig_cert = tr_mod.exact_vocab_tiled_kl_and_ooc29_cert_v80
    monkeypatch.setattr(
        tr_mod,
        "exact_vocab_tiled_kl_and_ooc29_cert_v80",
        lambda *a, **kw: {**orig_cert(*a, **kw), "ts_sandwich_ok": torch.tensor(False)},
    )
    with pytest.raises(RuntimeError, match="Fail-closed checkpoint publication aborted"):
        StreamingOOCTranspilerV80(
            tmp_path / "ref_dn",
            tmp_path / "out_err3",
            cfg=OOCTranspileConfigV80(
                schedule="1pass",
                ffn_keep_ratio=1.0,
                fit_terminal_rms_gain=False,
                force_activation_spill=True,
            ),
            hw=hw_ok,
            device=torch.device("cpu"),
            compute_dtype=torch.float32,
        ).run(ids)
    monkeypatch.setattr(tr_mod, "exact_vocab_tiled_kl_and_ooc29_cert_v80", orig_cert)


def test_triton_ooc_kernels_and_cuda_graph_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    import ast
    import types

    import chord_v80.numerics.jacobi as jac_mod
    from chord_v80.numerics.chunked_kl import exact_vocab_tiled_kl_and_ooc29_cert_v80
    from chord_v80.ooc_streaming import triton_ooc_kernels as tok_mod
    from chord_v80.ooc_streaming.vocab_kernels import (
        estimate_diagonal_fisher_jvp_device_v80,
        vocab_row_tile_svd_and_compile_v80,
    )

    # 1. Verify Triton megakernel source parses cleanly as valid Python/Triton AST
    ast.parse(tok_mod._TRITON_OOC_KERNEL_SRC)

    # 2. Verify 1-pass Chan diagonal Fisher matches brute-force exact variance (even with 1e8 shift!)
    gen = torch.Generator(device="cpu").manual_seed(42)
    h = torch.randn((6, 8), generator=gen, dtype=torch.float64)
    w = torch.randn((32, 8), generator=gen, dtype=torch.float64) + 1e6
    z_full = h @ w.transpose(0, 1)
    p_full = torch.softmax(z_full, dim=-1)
    ew_full = p_full @ w
    var_ref = (p_full.unsqueeze(-1) * (w.unsqueeze(0) - ew_full.unsqueeze(1)).pow(2)).sum(dim=1).mean(dim=0)
    var_fast = estimate_diagonal_fisher_jvp_device_v80(
        h, lambda: iter([(0, 10, w[:10]), (10, 22, w[10:22]), (22, 32, w[22:32])])
    )
    assert float((var_fast - var_ref).abs().max().item()) < 1e-9
    w0 = w - 1e6
    p0 = torch.softmax(h @ w0.transpose(0, 1), dim=-1)
    ew0 = p0 @ w0
    var_ref0 = (p0.unsqueeze(-1) * (w0.unsqueeze(0) - ew0.unsqueeze(1)).pow(2)).sum(dim=1).mean(dim=0)
    var_fast0 = estimate_diagonal_fisher_jvp_device_v80(
        h, lambda: iter([(0, 10, w0[:10]), (10, 22, w0[10:22]), (22, 32, w0[22:32])])
    )
    assert float((var_fast0 - var_ref0).abs().max().item()) < 1e-14

    # 3. Verify top_k_eigh_f64 hook in vocab_row_tile_svd_and_compile_v80
    w_big = torch.randn((128, 70), generator=gen, dtype=torch.float32)
    monkeypatch.setattr(
        jac_mod,
        "top_k_eigh_f64",
        lambda m, r: (
            torch.ones((r,), dtype=torch.float64),
            torch.eye(m.shape[0], r, dtype=torch.float64),
            torch.tensor(True),
        ),
        raising=False,
    )
    vc = vocab_row_tile_svd_and_compile_v80(
        lambda: iter([(0, 64, w_big[:64]), (64, 128, w_big[64:])]),
        vocab_size=128,
        hidden_dim=70,
        head_size=16,
        tail_rank=4,
        device=torch.device("cpu"),
        orig_dtype=torch.float32,
    )
    assert bool(vc["eig_ok"].item()) and vc["v_basis"].shape == (70, 4)

    # 4. Exercise _load_triton_ooc_module (import missing + mocked triton), chan_centered_var, make_triton_kl_tile_hooks
    tok_mod._TRITON_MOD_CACHE.clear()
    monkeypatch.setitem(sys.modules, "triton", None)
    assert tok_mod._load_triton_ooc_module() is None
    assert tok_mod.can_use_triton_ooc_cuda(torch.device("cpu")) is False
    assert tok_mod.make_triton_kl_tile_hooks_v80(torch.device("cpu")) == (None, None)

    class _FakeKernel:
        def __init__(self, impl: Any) -> None:
            self._impl = impl

        def __getitem__(self, _grid: Any) -> Any:
            return self._impl

    def _fake_var_launch(p_c: Any, w_c: Any, mu_c: Any, out_var: Any, *_a: Any, **_kw: Any) -> None:
        out_var.copy_((p_c.unsqueeze(-1) * (w_c.unsqueeze(0) - mu_c.unsqueeze(1)).pow(2)).sum(dim=1))

    def _fake_p1_launch(
        zt: Any, zs: Any, mz: Any, ms: Any, sez: Any, ses: Any, sez_du: Any, dmin: Any, dmax: Any, *_a: Any, **_kw: Any
    ) -> None:
        mz.copy_(zt.amax(dim=-1))
        ms.copy_(zs.amax(dim=-1))
        ez = torch.exp(zt - mz.unsqueeze(-1))
        es = torch.exp(zs - ms.unsqueeze(-1))
        du = (zs - ms.unsqueeze(-1)) - (zt - mz.unsqueeze(-1))
        sez.copy_(ez.sum(dim=-1))
        ses.copy_(es.sum(dim=-1))
        sez_du.copy_((ez * du).sum(dim=-1))
        dmin.copy_(du.amin(dim=-1))
        dmax.copy_(du.amax(dim=-1))

    def _fake_p2_launch(
        zt: Any, zs: Any, mz: Any, ms: Any, sez: Any, mean_du: Any, out_v: Any, out_e: Any, *_a: Any, **_kw: Any
    ) -> None:
        pz = torch.exp(zt - mz.unsqueeze(-1)) / sez.clamp_min(1e-300).unsqueeze(-1)
        dc = ((zs - ms.unsqueeze(-1)) - (zt - mz.unsqueeze(-1))) - mean_du.unsqueeze(-1)
        out_v.copy_(torch.where(pz > 0.0, pz * dc * dc, torch.zeros_like(pz)).sum(dim=-1))
        out_e.copy_(
            torch.where(pz > 0.0, pz * (torch.expm1(dc.clamp(-500.0, 500.0)) - dc), torch.zeros_like(pz)).sum(dim=-1)
        )

    fake_mod = types.SimpleNamespace(
        _triton_chan_centered_var_tile_kernel=_FakeKernel(_fake_var_launch),
        _triton_kl_ooc29_pass1_kernel=_FakeKernel(_fake_p1_launch),
        _triton_kl_ooc29_pass2_kernel=_FakeKernel(_fake_p2_launch),
    )
    tok_mod._TRITON_MOD_CACHE["mod"] = fake_mod
    monkeypatch.setattr(tok_mod, "can_use_triton_ooc_cuda", lambda _d: True)
    p_b = torch.softmax(z_full[:, :8], dim=-1)
    wb = w[:8].mean(dim=0)
    wc = w[:8] - wb
    mub = wb + p_b @ wc
    v_trit = tok_mod.chan_centered_var_tile_v80(p_b, w[:8], mub, wb, wc)
    assert v_trit.shape == (6, 8) and torch.isfinite(v_trit).all()

    p1_h, p2_h = tok_mod.make_triton_kl_tile_hooks_v80(torch.device("cpu"))
    assert p1_h is not None and p2_h is not None
    zs_full = z_full + 0.05 * torch.randn_like(z_full)
    c_hook = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (z_full[:, v0:v1], zs_full[:, v0:v1], None),
        num_tokens=6,
        vocab_size=32,
        chunk_v=8,
        device=torch.device("cpu"),
        pass1_tile_fn=p1_h,
        pass2_tile_fn=p2_h,
    )
    c_ref = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (z_full[:, v0:v1], zs_full[:, v0:v1], None),
        num_tokens=6,
        vocab_size=32,
        chunk_v=8,
        device=torch.device("cpu"),
    )
    assert bool(c_hook["ts_sandwich_ok"].item())
    assert abs(float(c_hook["kl_ts"].item()) - float(c_ref["kl_ts"].item())) < 1e-12

    # Exercise _load_triton_ooc_module materialization branch with stubbed triton module
    tok_mod._TRITON_MOD_CACHE.clear()
    stub_triton = types.ModuleType("triton")
    stub_triton.jit = lambda fn: fn  # type: ignore[attr-defined]
    stub_tl = types.ModuleType("triton.language")
    stub_tl.constexpr = int  # type: ignore[attr-defined]
    stub_triton.language = stub_tl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "triton", stub_triton)
    monkeypatch.setitem(sys.modules, "triton.language", stub_tl)
    loaded = tok_mod._load_triton_ooc_module()
    assert loaded is not None and hasattr(loaded, "_triton_chan_centered_var_tile_kernel")
    assert tok_mod._load_triton_ooc_module() is loaded
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert tok_mod.can_use_triton_ooc_cuda(torch.device("cuda", 0)) is True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tok_mod._TRITON_MOD_CACHE.clear()
    import importlib.util as _ilu

    orig_spec_fn = _ilu.spec_from_file_location
    monkeypatch.setattr(_ilu, "spec_from_file_location", lambda *_a, **_kw: None)
    assert tok_mod._load_triton_ooc_module() is None
    monkeypatch.setattr(_ilu, "spec_from_file_location", orig_spec_fn)
    tok_mod._TRITON_MOD_CACHE.clear()

    # 5. CUDAGraphStageCacheV80: invalid cap, CPU direct call, mocked CUDA capture + replay + LRU eviction
    with pytest.raises(ValueError, match="max_entries"):
        tok_mod.CUDAGraphStageCacheV80(torch.device("cpu"), max_entries=0)
    gc_cpu = tok_mod.CUDAGraphStageCacheV80(torch.device("cpu"))
    (y_cpu,) = gc_cpu.run(("k",), (torch.ones((2,)),), lambda x: (x * 2.0,))
    assert torch.allclose(y_cpu, torch.full((2,), 2.0))

    class _FakeGraph:
        def __init__(self) -> None:
            self.replayed = 0

        def replay(self) -> None:
            self.replayed += 1

    class _FakeGraphCtx:
        def __init__(self, _g: Any) -> None:
            pass

        def __enter__(self) -> None:
            pass

        def __exit__(self, *a: Any) -> None:
            pass

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _d=None: types.SimpleNamespace(cuda_stream=7))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", _FakeGraphCtx)
    gc_gpu = tok_mod.CUDAGraphStageCacheV80(torch.device("cuda", 0), max_entries=1)
    (y1,) = gc_gpu.run(("k1",), (torch.ones((2,)),), lambda x: (x + 1.0,))
    (y2,) = gc_gpu.run(("k1",), (torch.full((2,), 3.0),), lambda x: (x + 1.0,))
    (y3,) = gc_gpu.run(("k2",), (torch.ones((3,)),), lambda x: (x + 2.0,))  # triggers LRU eviction
    assert gc_gpu.captures == 2 and gc_gpu.replays == 3 and y1.shape == (2,) and y2.shape == (2,) and y3.shape == (3,)
    # Nested-capture guard skips CUDAGraph capture
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    (y_nest,) = gc_gpu.run(("k_nest",), (torch.ones((2,)),), lambda x: (x + 5.0,))
    assert torch.allclose(y_nest, torch.full((2,), 6.0)) and gc_gpu.captures == 2
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    gc_gpu.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_round2_astra_1306_regressions(tmp_path: Path) -> None:
    """Explicit regression witnesses for EVERY #1306 Astra 6.3 Round 1 finding (B02-B12, N01-N02)."""
    import chord_v80.ooc_streaming.triton_ooc_kernels as tok_mod
    from chord_v80.ooc_streaming.kernels import _tiled_causal_gqa_v80
    from chord_v80.ooc_streaming.safetensors_writer import StreamingSafetensorsWriterV80
    from chord_v80.ooc_streaming.streamer import DoubleBufferedGPUStreamerV80
    from chord_v80.ooc_streaming.transpiler_ops import write_tensor_chunked_via_streamer_v80
    from chord_v80.ooc_streaming.vocab_kernels import (
        exact_vocab_tiled_kl_and_ooc29_cert_v80,
        fit_terminal_rms_gain_streamed_v80,
    )

    # B02: cross-tile overflow [0,0,0] vs [1e308,-1e308,0] MUST set all_finite=False
    zt_ov = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64)
    zs_ov = torch.tensor([[1e308, -1e308, 0.0]], dtype=torch.float64)
    c_ov = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (zt_ov[:, v0:v1], zs_ov[:, v0:v1], None),
        num_tokens=1,
        vocab_size=3,
        chunk_v=1,
        device=torch.device("cpu"),
    )
    assert not bool(c_ov["all_finite"].item())

    # B03: extreme-tail exp(-750) FP64 underflow [0,-750] vs [0,-250] stays accurate & finite
    zt_uf = torch.tensor([[0.0, -750.0]], dtype=torch.float64)
    zs_uf = torch.tensor([[0.0, -250.0]], dtype=torch.float64)
    c_uf = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (zt_uf[:, v0:v1], zs_uf[:, v0:v1], None),
        num_tokens=1,
        vocab_size=2,
        chunk_v=1,
        device=torch.device("cpu"),
    )
    assert bool(c_uf["all_finite"].item()) and float(c_uf["kl_ts"].item()) >= 0.0

    # B04: fit_terminal_rms_gain_streamed_v80 MUST never accept when ts_sandwich_ok is False!
    import chord_v80.ooc_streaming.vocab_kernels as _vk_mod

    w_b04 = torch.tensor([[0.0], [-1e6]], dtype=torch.float64)
    ht_b04 = torch.tensor([[1e-4]], dtype=torch.float64)
    g_b04 = torch.tensor([3.66e-5], dtype=torch.float64)
    _, acc_b04, _, _, cert_b04 = fit_terminal_rms_gain_streamed_v80(
        ht_b04,
        ht_b04,
        g_b04,
        lambda: iter([(0, 1, w_b04[:1]), (1, 2, w_b04[1:2])]),
        lambda v0, v1: w_b04[v0:v1],
        vocab_size=2,
        chunk_v=1,
        ridge_eps=1e-8,
        return_cert=True,
    )
    assert (not bool(acc_b04.item())) or bool(cert_b04["ts_sandwich_ok"].item())

    orig_cert_fn = _vk_mod.exact_vocab_tiled_kl_and_ooc29_cert_v80
    call_i = [0]

    def _fake_bad_sandwich(*a: Any, **kw: Any) -> dict[str, torch.Tensor]:
        call_i[0] += 1
        res = orig_cert_fn(*a, **kw)
        if call_i[0] == 2:
            res = dict(res)
            res["kl_ts"] = torch.tensor(0.0, dtype=torch.float64)
            res["ts_sandwich_ok"] = torch.tensor(False, dtype=torch.bool)
        return res

    _vk_mod.exact_vocab_tiled_kl_and_ooc29_cert_v80 = _fake_bad_sandwich  # type: ignore[assignment]
    try:
        _, acc_bad_sw, _, _ = fit_terminal_rms_gain_streamed_v80(
            ht_b04,
            ht_b04,
            g_b04,
            lambda: iter([(0, 1, w_b04[:1]), (1, 2, w_b04[1:2])]),
            lambda v0, v1: w_b04[v0:v1],
            vocab_size=2,
            chunk_v=1,
            ridge_eps=1e-8,
        )
        assert not bool(acc_bad_sw.item())
    finally:
        _vk_mod.exact_vocab_tiled_kl_and_ooc29_cert_v80 = orig_cert_fn  # type: ignore[assignment]

    # B05: adversarial cancellation witness h=-1, W=[1e12, 0, 1] -> exact ~0.1966119 (NOT 16777216!)
    w_b05 = torch.tensor([[1e12], [0.0], [1.0]], dtype=torch.float64)
    z_b05 = (-1.0) * w_b05.transpose(0, 1)
    p_b05 = torch.softmax(z_b05, dim=-1)
    wb_b05 = w_b05.mean(dim=0)
    wc_b05 = w_b05 - wb_b05
    mu_b05 = p_b05 @ w_b05
    v_b05 = tok_mod.chan_centered_var_tile_v80(p_b05, w_b05, mu_b05, wb_b05, wc_b05)
    assert abs(float(v_b05.item()) - 0.19661193324148185) < 1e-12

    # B06: FP32 GQA overflow q=k=1e20, v=1 propagates NaN (NOT silent 0)
    q_ov = torch.full((1, 1, 2, 4), 1e20, dtype=torch.float32)
    k_ov = torch.full((1, 1, 2, 4), 1e20, dtype=torch.float32)
    v_ov = torch.ones((1, 1, 2, 4), dtype=torch.float32)
    out_ov = _tiled_causal_gqa_v80(q_ov, k_ov, v_ov, q_chunk=1, k_chunk=1)
    assert torch.isnan(out_ov).all()

    # B11/B08: strided 2D writer + bisect interval coalescing + overlap rejection + GPU finiteness
    w_dir = tmp_path / "strided_writer"
    w_dir.mkdir()
    wr = StreamingSafetensorsWriterV80(w_dir, max_shard_bytes=1024 * 1024)
    wr.prepare_planned_shards([("mat", torch.float32, (4, 6)), ("full", torch.float32, (2, 3))])
    mat = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    st_buf = torch.empty((1024,), dtype=torch.uint8)
    # Write 2 column slabs + out-of-order coalescing
    raw_left = mat[:, :3].contiguous().reshape(-1).view(torch.uint8)
    raw_right = mat[:, 3:].contiguous().reshape(-1).view(torch.uint8)
    st_buf[: raw_right.numel()].copy_(raw_right)
    wr.write_strided_2d_tile_from_staging("mat", st_buf, rows=4, cols=3, col_start=3, total_cols=6)
    st_buf[: raw_left.numel()].copy_(raw_left)
    wr.write_strided_2d_tile_from_staging("mat", st_buf, rows=4, cols=3, col_start=0, total_cols=6)
    # Full-width slab fast-path + zero-byte no-op + out-of-bounds + overlap + non-finite rejections
    raw_full = mat[:2, :3].contiguous().reshape(-1).view(torch.uint8)
    st_buf[: raw_full.numel()].copy_(raw_full)
    wr.write_strided_2d_tile_from_staging("full", st_buf, rows=2, cols=3, col_start=0, total_cols=3)
    wr.write_strided_2d_tile_from_staging("mat", st_buf, rows=0, cols=3, col_start=0, total_cols=6)
    with pytest.raises(ValueError, match="out of bounds"):
        wr.write_strided_2d_tile_from_staging("mat", st_buf, rows=4, cols=4, col_start=3, total_cols=6)
    with pytest.raises(ValueError, match="Overlapping"):
        wr.write_strided_2d_tile_from_staging("mat", st_buf, rows=4, cols=3, col_start=0, total_cols=6)
    with pytest.raises(KeyError):
        wr.write_strided_2d_tile_from_staging("missing", st_buf, rows=1, cols=1, col_start=0, total_cols=1)
    nan_buf = torch.tensor([float("nan"), 1.0], dtype=torch.float32).view(torch.uint8)
    st_buf[: nan_buf.numel()].copy_(nan_buf)
    wr2 = StreamingSafetensorsWriterV80(tmp_path / "strided_nan", max_shard_bytes=1024 * 1024)
    wr2.prepare_planned_shards([("bad", torch.float32, (1, 2))])
    with pytest.raises(ValueError, match="Non-finite"):
        wr2.write_strided_2d_tile_from_staging("bad", st_buf, rows=1, cols=1, col_start=0, total_cols=2)
    wr2._fds and [os.close(fd) for fd in wr2._fds.values()]
    wr.finalize()
    with pytest.raises(RuntimeError, match="prepared and not yet finalized"):
        wr.write_strided_2d_tile_from_staging("mat", st_buf, rows=4, cols=3, col_start=0, total_cols=6)

    # Streamer GPU finiteness rejection before D2H staging (B08)
    st_gpu = DoubleBufferedGPUStreamerV80(slot_bytes=256, device=torch.device("cpu"), slots=2)
    with pytest.raises(ValueError, match="Non-finite"):
        st_gpu.enqueue_output_write(0, torch.tensor([float("inf")], dtype=torch.float32), lambda _b, _n: None)
    with pytest.raises(ValueError, match="Non-finite"):
        write_tensor_chunked_via_streamer_v80(st_gpu, wr, "mat", torch.tensor([float("nan")], dtype=torch.float32))

    # #1325 B03 streamed extreme-tail underflow witness: [0,-750] vs [0,-750] vs [0,-250]
    import math

    zt_s3 = torch.tensor([[0.0, -750.0]], dtype=torch.float64)
    zs_s3 = torch.tensor([[0.0, -750.0]], dtype=torch.float64)
    zst_s3 = torch.tensor([[0.0, -250.0]], dtype=torch.float64)
    c_s3 = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (zt_s3[:, v0:v1], zs_s3[:, v0:v1], zst_s3[:, v0:v1]),
        num_tokens=1,
        vocab_size=2,
        chunk_v=1,
        device=torch.device("cpu"),
    )
    assert bool(c_s3["all_finite"].item()) and bool(c_s3["ooc29_sandwich_ok"].item())
    assert abs(float(c_s3["delta_kl"].item()) - math.exp(-250.0)) < 1e-120
    assert float(c_s3["ooc29_ub"].item()) > float(c_s3["delta_kl"].item())

    # #1325 B05 production estimate_diagonal_fisher_jvp_device_v80 on h=-1, W=[1e12, 0, 1] + #1346 3-tile zero-mass!
    from chord_v80.ooc_streaming.vocab_kernels import estimate_diagonal_fisher_jvp_device_v80

    f_b05 = estimate_diagonal_fisher_jvp_device_v80(
        torch.tensor([[-1.0]], dtype=torch.float64),
        lambda: iter([(0, 3, w_b05)]),
    )
    assert abs(float(f_b05.item()) - 0.19661193324148185) < 1e-14
    u_tiny = 2.0**-14
    w_b05_3 = torch.tensor([[1e12], [u_tiny], [1.0 + u_tiny]], dtype=torch.float64)
    f_b05_3 = estimate_diagonal_fisher_jvp_device_v80(
        torch.tensor([[-1.0]], dtype=torch.float64),
        lambda: iter([(0, 1, w_b05_3[:1]), (1, 2, w_b05_3[1:2]), (2, 3, w_b05_3[2:3])]),
    )
    assert abs(float(f_b05_3.item()) - 0.19661193324148185) < 1e-14

    # #1346 B03 multi-row batch isolation: row 0 underflow MUST NOT corrupt row 1 (true = 0.34657359)
    zt_2r = torch.tensor([[0.0, -750.0], [0.0, -650.0]], dtype=torch.float64)
    zs_2r = torch.tensor([[0.0, -250.0], [0.0, 0.0]], dtype=torch.float64)
    c_2r = exact_vocab_tiled_kl_and_ooc29_cert_v80(
        lambda v0, v1: (zt_2r[:, v0:v1], zs_2r[:, v0:v1], None),
        num_tokens=2,
        vocab_size=2,
        chunk_v=1,
        device=torch.device("cpu"),
    )
    assert bool(c_2r["ts_sandwich_ok"].item())
    assert abs(float(c_2r["kl_ts"].item()) - 0.5 * (math.exp(-250.0) + math.log(2.0))) < 1e-12

    # #1325 B10 partial-bias mixer (Q-bias only) matches direct eager mixer to 0.0!
    from chord_v80.ooc_streaming.config import CheckpointSemanticsV80
    from chord_v80.ooc_streaming.layer_ops import _run_mixer_microbatched_device_v80
    from chord_v80.ooc_streaming.planner import ModelProfileV80
    from chord_v80.ooc_streaming.transpiler_helpers import _run_mixer_graph_or_eager_v80

    prof_pb = ModelProfileV80(
        num_layers=1,
        hidden_dim=8,
        ffn_dim=16,
        vocab_size=16,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
    )
    sem_pb = CheckpointSemanticsV80(
        model_type="qwen2",
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        rope_linear_factor=1.0,
        tie_word_embeddings=False,
        attention_bias_expected=True,
    )
    h_pb = torch.randn(1, 4, 8)
    nw_pb = torch.ones(8)
    wq_pb = torch.randn(8, 8) * 0.1
    wk_pb = torch.randn(4, 8) * 0.1
    wv_pb = torch.randn(4, 8) * 0.1
    wo_pb = torch.randn(8, 8) * 0.1
    bq_only = torch.randn(8) * 0.5
    out_g = _run_mixer_graph_or_eager_v80(
        st_gpu,
        h_pb,
        nw_pb,
        wq_pb,
        wk_pb,
        wv_pb,
        wo_pb,
        bq_only,
        None,
        None,
        prof=prof_pb,
        sem=sem_pb,
        q_chunk=2,
        k_chunk=2,
        microbatch_m=4,
        doc_ids=None,
    )
    out_e = _run_mixer_microbatched_device_v80(
        h_pb,
        nw_pb,
        wq_pb,
        wk_pb,
        wv_pb,
        wo_pb,
        bq_only,
        None,
        None,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        rms_eps=1e-6,
        rope_theta=10000.0,
        rope_linear_factor=1.0,
        q_chunk=2,
        k_chunk=2,
        microbatch_m=4,
        doc_ids=None,
    )
    assert torch.equal(out_g, out_e)


def test_option_a_delta_w_tikhonov_and_scale_relative_ridge_witnesses() -> None:
    """#1390/#1392 Option A witnesses: ΔW-centered nullspace preservation + 10^7x massive-activation ridge floor."""
    from chord_v80.ooc_streaming.layer_ops import (
        _effective_ridge_mu_device_v80,
        _refit_kept_down_proj_device_v80,
        _scaled_tiled_woodbury_obs_v80,
    )

    torch.manual_seed(1414)
    # 1. N_cal=4 < F_keep=16: ΔW-centered dual ridge matches primal (A^T A + mu I)^{-1}(A^T Y + mu W_init^T)
    #    and preserves 100% of orthogonal pretrained weights (zero change when Y == A W_init^T)!
    a_kept = torch.randn((4, 16), dtype=torch.float64)
    w_init = torch.randn((8, 16), dtype=torch.float64)
    y_exact = a_kept @ w_init.transpose(0, 1)
    w_zero_delta, ok_z = _refit_kept_down_proj_device_v80(
        a_kept, y_exact, w_init, ridge_mu=10.0, orig_dtype=torch.float64, ridge_rel_floor=0.0
    )
    assert bool(ok_z.item()) and torch.allclose(w_zero_delta, w_init, atol=1e-12, rtol=1e-12)

    y_pert = y_exact + 0.1 * torch.randn((4, 8), dtype=torch.float64)
    mu_val = 10.0
    w_dw, ok_dw = _refit_kept_down_proj_device_v80(
        a_kept, y_pert, w_init, ridge_mu=mu_val, orig_dtype=torch.float64, ridge_rel_floor=0.0
    )
    lhs = a_kept.transpose(0, 1) @ a_kept + mu_val * torch.eye(16, dtype=torch.float64)
    rhs = a_kept.transpose(0, 1) @ y_pert + mu_val * w_init.transpose(0, 1)
    w_primal = torch.linalg.solve(lhs, rhs).transpose(0, 1)
    assert bool(ok_dw.item()) and torch.allclose(w_dw, w_primal, atol=1e-12, rtol=1e-12)
    # Orthogonal nullspace norm preserved vs zero-centered collapse
    ratio_dw = float((w_dw.norm() / w_init.norm()).item())
    assert 0.95 <= ratio_dw <= 1.05

    # 2. Massive-activation L04-like witness (diag_max ~ 6.59e7) with ridge_mu=1e-4, ridge_rel_floor=5e-4:
    #    unscaled ridge_mu=1e-4 fails cancellation; scaled Woodbury passes ok=True and matches primal OBS < 1e-10!
    a_mass = torch.randn((8, 12), dtype=torch.float64)
    a_mass[0] *= 3000.0  # ||a_0||^2 ~ 1e8 (replicates Qwen2.5-14B L04 massive activation)
    wd_m = torch.randn((6, 12), dtype=torch.float64)
    y_m = a_mass @ wd_m.transpose(0, 1)
    obs_s, mu_eff = _scaled_tiled_woodbury_obs_v80(
        [a_mass[:, :6], a_mass[:, 6:]],
        y_m,
        ridge_mu=1e-4,
        ridge_rel_floor=5e-4,
        w_down_tiles=[wd_m[:, :6], wd_m[:, 6:]],
        compute_w_ridge=False,
    )
    assert bool(obs_s["ok"].item()) and float(mu_eff.item()) > 100.0
    g_p = a_mass.transpose(0, 1) @ a_mass + mu_eff * torch.eye(12, dtype=torch.float64)
    h_inv_ref = torch.diagonal(torch.linalg.inv(g_p))
    sal_ref = wd_m.pow(2).sum(dim=0) / h_inv_ref
    sal_got = torch.cat(obs_s["salience_tiles"], dim=0)
    h_inv_got = torch.cat(obs_s["h_inv_diag_tiles"], dim=0)
    assert torch.allclose(h_inv_got, h_inv_ref, rtol=1e-10, atol=1e-12)
    assert torch.allclose(sal_got, sal_ref, rtol=1e-10, atol=1e-10)

    # 3. NaN fail-closed preserved, w_down_tiles=None branch, & ridge_rel_floor=0.0 returns exact ridge_mu
    obs_nosal, _ = _scaled_tiled_woodbury_obs_v80([a_mass], y_m, ridge_mu=1e-4, ridge_rel_floor=5e-4)
    assert bool(obs_nosal["ok"].item()) and obs_nosal["salience_tiles"] is None
    assert float(_effective_ridge_mu_device_v80([a_mass], ridge_mu=1e-4, ridge_rel_floor=0.0).item()) == 1e-4
    a_nan = a_mass.clone()
    a_nan[1, 2] = float("nan")
    obs_nan, _ = _scaled_tiled_woodbury_obs_v80(
        [a_nan], y_m, ridge_mu=1e-4, ridge_rel_floor=5e-4, w_down_tiles=[wd_m], compute_w_ridge=False
    )
    assert bool(obs_nan["ok"].item()) is False
