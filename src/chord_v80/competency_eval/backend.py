# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Adapter to ``chord_v80.dense_bridge_decode``, multi-EOS helpers, calib loader & FakeCUDA audit."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import struct
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.competency_eval.backend_fallback import (
    MiniPureLinearLmV80,
    SyntheticByteTokenizerV80,
    _SyntheticTranspileWrapperV80,
    chunked_argmax_from_hidden_v80,
    chunked_token_logprobs_v80,
    generate_batched_fallback_v80,
    score_choices_fallback_v80,
    transpile_synthetic_fallback_v80,
)
from chord_v80.dense_bridge.arms import BucketCalibrationTableV80
from chord_v80.numerics.purity_spy import (
    FOUR_DTYPES_V80,
    FakeCudaPurityReport,
    HardenedFakeCudaSpyV80,
)

__all__ = [
    "CompetencyBridgeConfigV80",
    "DecodeBackendV80",
    "MiniPureLinearLmV80",
    "StrictLiftFreshFakeCudaSpyV80",
    "SyntheticByteTokenizerV80",
    "_SyntheticTranspileWrapperV80",
    "assert_generation_identity_v80",
    "chunked_argmax_from_hidden_v80",
    "chunked_token_logprobs_v80",
    "compute_calibration_table_sha256_v80",
    "decode_generated_until_eos_v80",
    "extract_finite_timing_ms_v80",
    "generate_batched_fallback_v80",
    "left_pad_token_batches_v80",
    "load_bucket_calibration_table_v80",
    "prepare_calibration_table_for_model_v80",
    "resolve_decode_backend_v80",
    "resolve_eos_token_ids_v80",
    "run_strict_fakecuda_audit_v80",
    "score_choices_fallback_v80",
    "transpile_synthetic_fallback_v80",
    "verify_transpiled_wrapper_config_v80",
]


class StrictLiftFreshFakeCudaSpyV80(HardenedFakeCudaSpyV80):
    """Hardened #666/#786 spy that ALSO traps ``aten.lift_fresh`` CPU-scalar materializations."""

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        op_name = str(func)
        if "lift_fresh" in op_name:
            self.violations.append(f"forbidden_lift_fresh:{op_name}")
        return super().__torch_dispatch__(func, types, args, kwargs)


def run_strict_fakecuda_audit_v80(
    fn: Callable[[torch.device, torch.dtype], Any],
    *,
    dtypes: Sequence[tuple[str, torch.dtype]] = FOUR_DTYPES_V80,
    expected_device: str = "cuda:0",
    mv_elem_cap: int | None = None,
    quad_seq_len: int | None = None,
) -> FakeCudaPurityReport:
    """Audit ``fn(device, dtype)`` across all 4 dtypes with zero forbidden ops and zero ``lift_fresh``."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    dev = torch.device(expected_device)
    controls: dict[str, bool] = {}
    with FakeTensorMode(allow_non_fake_inputs=False):
        with StrictLiftFreshFakeCudaSpyV80(expected_device=expected_device) as s_nz:
            try:
                _ = torch.nonzero(torch.ones((4,), device=dev))
            except Exception:
                pass
        controls["catches_nonzero"] = any("nonzero" in v for v in s_nz.violations)

        with StrictLiftFreshFakeCudaSpyV80(expected_device=expected_device) as s_lf:
            _ = torch.tensor([1.0, 2.0], device=dev)
        controls["catches_lift_fresh"] = any("lift_fresh" in v for v in s_lf.violations)

        with StrictLiftFreshFakeCudaSpyV80(expected_device=expected_device, mv_elem_cap=16, quad_seq_len=6) as s_cap:
            _ = torch.zeros((4, 4), device=dev)
            _ = torch.zeros((1, 6, 6), device=dev)
        controls["catches_mv_cap"] = any("mv_elem_cap" in v for v in s_cap.violations)
        controls["catches_quad_attn"] = any("quadratic attention" in v for v in s_cap.violations)

    op_counts: dict[str, int] = {}
    violations: dict[str, list[str]] = {}
    for dt_name, dt in dtypes:
        with FakeTensorMode(allow_non_fake_inputs=False):
            with StrictLiftFreshFakeCudaSpyV80(
                expected_device=expected_device,
                mv_elem_cap=mv_elem_cap,
                quad_seq_len=quad_seq_len,
            ) as spy:
                fn(dev, dt)
        op_counts[dt_name] = spy.op_count
        violations[dt_name] = list(spy.violations)

    passed = (
        all(controls.values())
        and all(len(v) == 0 for v in violations.values())
        and all(c > 0 for c in op_counts.values())
    )
    return FakeCudaPurityReport(
        passed=passed,
        op_counts=op_counts,
        violations=violations,
        positive_controls=controls,
    )


def compute_calibration_table_sha256_v80(calib_table: BucketCalibrationTableV80) -> str:
    """Compute deterministic canonical SHA-256 of fitted ``BucketCalibrationTableV80`` contents (`P0.3`)."""
    h = hashlib.sha256(b"chord.v8_0.bucket_calib.v1\n")
    edges = tuple(float(e) for e in calib_table.bucket_edges)
    h.update(
        struct.pack(f"<Q{len(edges) + 2}d", len(edges), *edges, float(calib_table.eta), float(calib_table.total_count))
    )
    for li in sorted(calib_table.c_table):
        t_cpu = calib_table.c_table[li].detach().to(device="cpu", dtype=torch.float64).contiguous()
        flat = [float(x) for x in t_cpu.reshape(-1).tolist()]
        h.update(struct.pack("<qQQ", int(li), int(t_cpu.shape[0]), int(t_cpu.shape[1])))
        if flat:
            h.update(struct.pack(f"<{len(flat)}d", *flat))
    return h.hexdigest()


def load_bucket_calibration_table_v80(path: str | Path) -> tuple[BucketCalibrationTableV80, str]:
    """Load & validate a fitted ``BucketCalibrationTableV80`` JSON artifact with canonical content SHA-256."""
    p = Path(path)
    raw_bytes = p.read_bytes()
    obj = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Calibration JSON at {p} must be a JSON object")
    cal_node = obj.get("calibration", obj)
    if not isinstance(cal_node, dict):
        raise ValueError(f"Calibration JSON at {p} missing calibration mapping")
    if "fitted" in cal_node and cal_node["fitted"] is not True:
        raise ValueError(f"Calibration JSON at {p} must have fitted=True when 'fitted' is present")

    edges_raw = cal_node.get("bucket_edges")
    c_table_raw = cal_node.get("c_table")
    eta_raw = cal_node.get("eta", 2.0)
    if not isinstance(edges_raw, list) or len(edges_raw) < 1:
        raise ValueError(f"Calibration JSON at {p} requires non-empty 'bucket_edges'")
    if any(type(x) is bool or not isinstance(x, (int, float)) for x in edges_raw):
        raise ValueError(f"Calibration bucket_edges must be numeric, got {edges_raw!r}")
    if not isinstance(c_table_raw, dict) or not c_table_raw:
        raise ValueError(f"Calibration JSON at {p} requires non-empty 'c_table' mapping layer_idx -> [H_kv, n_buckets]")
    edges = tuple(float(x) for x in edges_raw)
    if any(not math.isfinite(e) for e in edges) or any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
        raise ValueError(f"Calibration bucket_edges must be finite and strictly increasing, got {edges!r}")
    if type(eta_raw) is bool or not isinstance(eta_raw, (int, float)):
        raise ValueError(f"Calibration eta must be numeric, got {eta_raw!r}")
    eta = float(eta_raw)
    if not (math.isfinite(eta) and eta > 0.0):
        raise ValueError(f"Calibration eta must be finite > 0, got {eta_raw!r}")

    total_count_raw = cal_node.get("total_count")
    if total_count_raw is None or type(total_count_raw) is bool or not isinstance(total_count_raw, (int, float)):
        raise ValueError(f"Calibration JSON at {p} requires positive numeric 'total_count' (`P0.3`)")
    total_count = float(total_count_raw)
    if not (math.isfinite(total_count) and total_count > 0.0):
        raise ValueError(f"Calibration total_count must be finite > 0, got {total_count_raw!r} (`P0.3`)")

    n_buckets = len(edges) + 1
    c_table: dict[int, Tensor] = {}
    for k_str, mat_raw in c_table_raw.items():
        layer_idx = int(k_str)
        if layer_idx < 0:
            raise ValueError(f"Calibration layer index must be >= 0, got {layer_idx}")
        if not isinstance(mat_raw, list) or not mat_raw or not all(isinstance(r, list) for r in mat_raw):
            raise ValueError(f"Calibration c_table[{k_str!r}] must be a non-empty 2D list [H_kv, {n_buckets}]")
        if any(len(r) != n_buckets for r in mat_raw):
            raise ValueError(f"Calibration c_table[{k_str!r}] rows must all have length {n_buckets}")
        if any(type(v) is bool or not isinstance(v, (int, float)) for r in mat_raw for v in r):
            raise ValueError(f"Calibration c_table[{k_str!r}] entries must be numeric")
        t_layer = torch.tensor(mat_raw, dtype=torch.float64)
        if not bool(torch.isfinite(t_layer).all().item()):
            raise ValueError(f"Calibration c_table[{k_str!r}] contains non-finite values")
        c_table[layer_idx] = t_layer.clamp(-eta, eta)
    tbl = BucketCalibrationTableV80(bucket_edges=edges, eta=eta, c_table=c_table, total_count=total_count)
    return tbl, compute_calibration_table_sha256_v80(tbl)


def _infer_model_layer_and_kv_shape_v80(model: Any) -> tuple[int | None, int | None]:
    cfg = getattr(model, "config", None)
    n_layers = getattr(cfg, "num_hidden_layers", None)
    n_kv = getattr(cfg, "num_key_value_heads", None)
    if type(n_layers) is not int or n_layers <= 0:
        layers = getattr(getattr(model, "model", None), "layers", None)
        n_layers = len(layers) if (layers is not None and len(layers) > 0) else None
    if type(n_kv) is not int or n_kv <= 0:
        layers = getattr(getattr(model, "model", None), "layers", None)
        if layers is not None and len(layers) > 0:
            attn0 = getattr(layers[0], "self_attn", None)
            raw_kv = getattr(attn0, "num_key_value_heads", None)
            n_kv = int(raw_kv) if (type(raw_kv) is int and raw_kv > 0) else None
        else:
            n_kv = None
    return n_layers, n_kv


def prepare_calibration_table_for_model_v80(
    calib_table: BucketCalibrationTableV80,
    model: Any,
    device: str | torch.device,
) -> BucketCalibrationTableV80:
    """Validate fitted positive count + complete layer/H_kv coverage and move table onto ``device`` (`P0.3`/`P1.2`)."""
    if not isinstance(calib_table, BucketCalibrationTableV80):
        raise ValueError(f"Expected BucketCalibrationTableV80, got {type(calib_table).__name__}")
    tc = calib_table.total_count
    if type(tc) is bool or not isinstance(tc, (int, float)) or not (math.isfinite(float(tc)) and float(tc) > 0.0):
        raise ValueError(f"Calibration table requires positive finite total_count > 0, got {tc!r} (`P0.3`)")
    if not calib_table.bucket_edges or not calib_table.c_table:
        raise ValueError("Calibration table requires non-empty bucket_edges and c_table (`P0.3`)")
    n_buckets = len(calib_table.bucket_edges) + 1
    n_layers, n_kv = _infer_model_layer_and_kv_shape_v80(model)
    required_layers = range(n_layers) if n_layers is not None else (0,)
    missing = [li for li in required_layers if li not in calib_table.c_table]
    if missing:
        raise ValueError(
            f"Calibration table missing required model layers {missing!r} (expected {list(required_layers)!r}, `P0.3`)"
        )
    dev = torch.device(device)
    moved: dict[int, Tensor] = {}
    for li, tensor in calib_table.c_table.items():
        if not isinstance(tensor, Tensor) or tensor.ndim != 2 or int(tensor.shape[1]) != n_buckets:
            raise ValueError(f"Calibration c_table[{li}] must be 2D [H_kv, {n_buckets}] Tensor (`P0.3`)")
        if n_kv is not None and int(li) in required_layers and int(tensor.shape[0]) != n_kv:
            raise ValueError(
                f"Calibration c_table[{li}] H_kv={int(tensor.shape[0])} != model num_key_value_heads={n_kv} (`P0.3`)"
            )
        t_moved = (
            tensor.detach()
            if (tensor.device == dev and tensor.dtype == torch.float64)
            else tensor.detach().to(device=dev, dtype=torch.float64)
        )
        from torch._subclasses.fake_tensor import FakeTensor

        if not isinstance(t_moved, FakeTensor) and not bool(torch.isfinite(t_moved).all().item()):
            raise ValueError(f"Calibration c_table[{li}] contains non-finite values (`P0.3`)")
        moved[int(li)] = t_moved
    return BucketCalibrationTableV80(
        bucket_edges=tuple(calib_table.bucket_edges),
        eta=float(calib_table.eta),
        c_table=moved,
        total_count=float(tc),
    )


def verify_transpiled_wrapper_config_v80(
    model: Any,
    expected_arm: str,
    expected_cfg: CompetencyBridgeConfigV80,
    *,
    device: str | torch.device,
    require_calibrated_a8: bool = False,
    expected_calib_sha256: str | None = None,
) -> None:
    """Verify attached ``_chord_bridge_wrapper`` matches requested arm, config, & device-resident A8 table (`P0.3`)."""
    wrapper = getattr(model, "_chord_bridge_wrapper", None)
    if wrapper is None:
        raise RuntimeError(f"Transpilation for arm {expected_arm!r} failed to attach _chord_bridge_wrapper (`P0.3`)")
    w_cfg = getattr(wrapper, "config", None)
    if w_cfg is None:
        raise RuntimeError(f"Transpiled wrapper for arm {expected_arm!r} missing .config (`P0.3`)")
    actual_arm = str(getattr(w_cfg, "arm", ""))
    if actual_arm != str(expected_arm):
        raise RuntimeError(
            f"Transpiled wrapper arm mismatch: requested {expected_arm!r}, installed {actual_arm!r} (`P0.3`)"
        )
    for field_name in (
        "sink_len",
        "local_window",
        "page_size",
        "min_cross_level",
        "middle_b_open",
        "anchor_b_open",
        "max_seq_len",
    ):
        if getattr(w_cfg, field_name, None) != getattr(expected_cfg, field_name):
            raise RuntimeError(
                f"Transpiled wrapper config mismatch on {field_name}: expected {getattr(expected_cfg, field_name)!r}, "
                f"installed {getattr(w_cfg, field_name)!r} (`P0.3`)"
            )
    if str(expected_arm) == "A8" and (require_calibrated_a8 or expected_cfg.calib_table is not None):
        w_cal = getattr(w_cfg, "calib_table", None)
        if w_cal is None:
            raise RuntimeError("Transpiled A8 wrapper missing fitted calib_table (`P0.3`)")
        prepare_calibration_table_for_model_v80(w_cal, model, device)
        dev = torch.device(device)
        for li, t_c in w_cal.c_table.items():
            if t_c.device.type != dev.type:
                raise RuntimeError(
                    f"Transpiled A8 calib_table[{li}] on wrong device {t_c.device} != {dev} (`P1.2`)"
                )
        exp_cal = expected_cfg.calib_table
        if exp_cal is not None:
            from torch._subclasses.fake_tensor import FakeTensor

            has_fake = any(isinstance(t, FakeTensor) for t in w_cal.c_table.values()) or any(
                isinstance(t, FakeTensor) for t in exp_cal.c_table.values()
            )
            if has_fake:
                same_meta = (
                    tuple(w_cal.bucket_edges) == tuple(exp_cal.bucket_edges)
                    and float(w_cal.eta) == float(exp_cal.eta)
                    and float(w_cal.total_count) == float(exp_cal.total_count)
                    and set(w_cal.c_table) == set(exp_cal.c_table)
                    and all(w_cal.c_table[li] is exp_cal.c_table[li] for li in exp_cal.c_table)
                )
                if not same_meta:
                    raise RuntimeError("Transpiled A8 calib_table does not match prepared table (`P0.3`)")
            else:
                target_sha = (
                    expected_calib_sha256.strip().lower()
                    if expected_calib_sha256 is not None
                    else compute_calibration_table_sha256_v80(exp_cal)
                )
                if compute_calibration_table_sha256_v80(w_cal) != target_sha:
                    raise RuntimeError(
                        "Transpiled A8 calib_table content SHA-256 disagrees with requested table (`P0.3`)"
                    )


def extract_finite_timing_ms_v80(gen_out: dict[str, Any], key: str) -> float:
    """Strictly validate & extract finite non-negative millisecond timing field from ``generate_fn`` (`P1.4`)."""
    if key not in gen_out:
        raise KeyError(f"generate_fn output missing mandatory timing field {key!r} (`P1.4`)")
    raw = gen_out[key]
    if type(raw) is bool or not isinstance(raw, (int, float)):
        raise ValueError(f"generate_fn timing field {key!r} must be numeric, got {type(raw).__name__}")
    val = float(raw)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"generate_fn timing field {key!r} must be finite >= 0, got {val!r}")
    return val


_SPECIAL_EOS_TOKENS_V80: tuple[str, ...] = (
    "<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|end_of_text|>",
    "<|end|>", "<end_of_turn>", "<eos>", "</s>", "<｜end▁of▁sentence｜>",
)


def _is_nonneg_int_v80(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _append_eos_ids_v80(raw: Any, out: list[int], seen: set[int]) -> None:
    if _is_nonneg_int_v80(raw):
        if raw not in seen:
            seen.add(raw)
            out.append(int(raw))
    elif isinstance(raw, Collection) and not isinstance(raw, (str, bytes)):
        seq = sorted(x for x in raw if _is_nonneg_int_v80(x)) if isinstance(raw, (set, frozenset)) else raw
        for item in seq:
            if _is_nonneg_int_v80(item) and item not in seen:
                seen.add(item)
                out.append(int(item))


def _collect_tokenizer_eos_ids_v80(tokenizer: Any) -> list[int]:
    """Collect valid non-negative ``tokenizer.eos_token_id`` plus canonical special EOS tokens if present."""
    out: list[int] = []
    seen: set[int] = set()
    _append_eos_ids_v80(getattr(tokenizer, "eos_token_id", None), out, seen)
    explicit_eos = set(out)
    unk_raw = getattr(tokenizer, "unk_token_id", None)
    unk_id = int(unk_raw) if _is_nonneg_int_v80(unk_raw) else None
    added_raw = getattr(tokenizer, "added_tokens_encoder", None)
    added_map = added_raw if isinstance(added_raw, Mapping) else None
    get_vocab_fn = getattr(tokenizer, "get_vocab", None)
    vocab_raw = get_vocab_fn() if callable(get_vocab_fn) else None
    vocab_map = vocab_raw if isinstance(vocab_raw, Mapping) else None
    conv_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    inv_fn = getattr(tokenizer, "convert_ids_to_tokens", None)

    for tok_s in _SPECIAL_EOS_TOKENS_V80:
        cand: Any = None
        if added_map is not None and tok_s in added_map:
            cand = added_map[tok_s]
        elif vocab_map is not None and tok_s in vocab_map:
            cand = vocab_map[tok_s]
        elif callable(conv_fn):
            raw_c = conv_fn(tok_s)
            if _is_nonneg_int_v80(raw_c) and not (
                (callable(inv_fn) and inv_fn(raw_c) != tok_s) or (not callable(inv_fn) and vocab_map is not None)
            ):
                cand = raw_c
        if _is_nonneg_int_v80(cand) and not (unk_id is not None and cand == unk_id and cand not in explicit_eos):
            _append_eos_ids_v80(cand, out, seen)
    return out


def resolve_eos_token_ids_v80(
    model: Any,
    tokenizer: Any,
    explicit_eos: int | Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Collect ALL stopping EOS IDs from explicit arg, model configs, tokenizer, and special EOS tokens."""
    out: list[int] = []
    seen: set[int] = set()
    _append_eos_ids_v80(explicit_eos, out, seen)
    _append_eos_ids_v80(getattr(getattr(model, "generation_config", None), "eos_token_id", None), out, seen)
    _append_eos_ids_v80(getattr(getattr(model, "config", None), "eos_token_id", None), out, seen)
    _append_eos_ids_v80(_collect_tokenizer_eos_ids_v80(tokenizer), out, seen)
    return tuple(out)


def decode_generated_until_eos_v80(
    tokenizer: Any,
    token_ids: Sequence[int],
    *,
    eos_token_ids: Sequence[int] = (),
) -> str:
    """Truncate generated IDs at the FIRST occurrence of ANY EOS ID BEFORE decoding (`P1.5`)."""
    stop_set = {int(x) for x in eos_token_ids if _is_nonneg_int_v80(x)}
    stop_set.update(_collect_tokenizer_eos_ids_v80(tokenizer))
    special_ids = {int(x) for x in getattr(tokenizer, "all_special_ids", []) if _is_nonneg_int_v80(x)}
    kept: list[int] = []
    for raw_tid in token_ids:
        tid = int(raw_tid)
        if tid in stop_set:
            break
        if tid in special_ids:
            continue
        kept.append(tid)
    if not kept:
        return ""
    try:
        return str(tokenizer.decode(kept, skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(kept))


def assert_generation_identity_v80(gen_out: dict[str, Any], *, expect_transpiled: bool | None) -> None:
    """Fail closed if a generation call returns wrong Dense/Chord execution identity (`P0.3`)."""
    if expect_transpiled is None:
        return
    if "is_transpiled_chord" not in gen_out or type(gen_out["is_transpiled_chord"]) is not bool:
        raise RuntimeError("Generation output missing strict boolean 'is_transpiled_chord' identity field")
    actual = bool(gen_out["is_transpiled_chord"])
    if actual is not bool(expect_transpiled):
        raise RuntimeError(
            f"Execution identity violation: expected is_transpiled_chord={expect_transpiled}, got {actual}"
        )


@dataclass(frozen=True)
class CompetencyBridgeConfigV80:
    """Mirror of ``BridgeDecodeConfigV80`` (#1709) with strict Gate 11 binding export."""

    arm: str = "A7"
    max_seq_len: int = 32768
    sink_len: int = 4
    local_window: int = 64
    page_size: int = 16
    min_cross_level: int = 4
    middle_b_open: int = 32
    anchor_b_open: int = 64
    anchor_layers: tuple[int, ...] | None = None
    beam_width: int = 4
    tau_wake: float = 0.20
    gate_by_alarm: bool | None = None
    width_escalate_thresh: float | None = 2.0
    use_cross_moment: bool = True
    calib_table: Any = None
    prefill_q_chunk: int = 128
    use_cuda_graph: bool = True
    kv_dtype: torch.dtype | None = None
    acc_dtype: torch.dtype | None = None
    cross_dtype: torch.dtype | None = None

    def with_arm(self, arm: str, *, max_seq_len: int | None = None) -> CompetencyBridgeConfigV80:
        """Return a copy configured for a different bridge arm and optional ``max_seq_len``."""
        fields = {f: getattr(self, f) for f in self.__dataclass_fields__}
        fields["arm"] = str(arm)
        if max_seq_len is not None:
            fields["max_seq_len"] = int(max_seq_len)
        return CompetencyBridgeConfigV80(**fields)

    def to_gate11_binding(self, seq_len: int) -> dict[str, Any]:
        """Export exact Gate 11 bridge-config binding dictionary matching ``dense_bridge/diagnostics.py``."""
        return {
            "evaluated_arm": str(self.arm), "seq_len": int(seq_len), "sink_len": int(self.sink_len),
            "local_window": int(self.local_window), "page_size": int(self.page_size),
            "middle_b_open": int(self.middle_b_open), "anchor_b_open": int(self.anchor_b_open),
            "min_cross_level": int(self.min_cross_level),
        }

    def to_decode_config(self, config_cls: type[Any]) -> Any:
        """Instantiate ``dense_bridge_decode.BridgeDecodeConfigV80`` with matching fields."""
        target_fields = getattr(config_cls, "__dataclass_fields__", None)
        payload = {
            f: getattr(self, f)
            for f in self.__dataclass_fields__
            if target_fields is None or f in target_fields
        }
        return config_cls(**payload)


@dataclass(frozen=True)
class DecodeBackendV80:
    """Resolved decode/scoring/transpilation backend (either live ``dense_bridge_decode`` or synthetic)."""

    name: str
    is_live_bridge_decode: bool
    config_cls: type[Any]
    transpile_fn: Callable[..., Any]
    generate_fn: Callable[..., dict[str, Any]]
    score_choices_fn: Callable[..., Tensor]


def left_pad_token_batches_v80(
    sequences: Sequence[Sequence[int]],
    *,
    pad_token_id: int,
    device: str | torch.device,
) -> tuple[Tensor, Tensor]:
    """Left-pad variable-length token sequences on host CPU then transfer cleanly to ``device``."""
    if not sequences:
        raise ValueError("sequences must be non-empty")
    max_len = max(len(seq) for seq in sequences)
    if max_len < 1:
        raise ValueError("At least one token sequence must be non-empty")
    padded_ids: list[list[int]] = []
    masks: list[list[int]] = []
    pad_id = int(pad_token_id)
    for seq in sequences:
        cur = [int(t) for t in seq]
        pad_n = max_len - len(cur)
        padded_ids.append([pad_id] * pad_n + cur)
        masks.append([0] * pad_n + [1] * len(cur))
    dev = torch.device(device)
    return (
        torch.tensor(padded_ids, dtype=torch.int64).to(device=dev),
        torch.tensor(masks, dtype=torch.int64).to(device=dev),
    )


def resolve_decode_backend_v80(*, require_live: bool = False) -> DecodeBackendV80:
    """Resolve ``chord_v80.dense_bridge_decode`` when installed, failing closed if ``require_live=True``."""
    try:
        mod = importlib.import_module("chord_v80.dense_bridge_decode")
        return DecodeBackendV80(
            name="chord_v80.dense_bridge_decode",
            is_live_bridge_decode=True,
            config_cls=mod.BridgeDecodeConfigV80,
            transpile_fn=mod.transpile_qwen2_to_chord_bridge_v80,
            generate_fn=mod.generate_batched_v80,
            score_choices_fn=mod.score_choices_batched_v80,
        )
    except (ImportError, AttributeError) as exc:
        if require_live:
            raise RuntimeError(
                "chord_v80.dense_bridge_decode is required for --live-hf (zero dense fallback permitted)"
            ) from exc
        return DecodeBackendV80(
            name="synthetic_offline_fallback",
            is_live_bridge_decode=False,
            config_cls=CompetencyBridgeConfigV80,
            transpile_fn=transpile_synthetic_fallback_v80,
            generate_fn=generate_batched_fallback_v80,
            score_choices_fn=score_choices_fallback_v80,
        )
