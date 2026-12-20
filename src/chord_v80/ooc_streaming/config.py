# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Activation spill store, OOC transpile config, HF config/semantics parser, and atomic publication."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor

from chord_v80.hub.json_strict import loads_strict_rfc8259
from chord_v80.ooc_streaming.ledger import (
    GIB,
    _is_fake_mode_active,
    _validate_bool,
    _validate_float,
    _validate_int,
)
from chord_v80.ooc_streaming.planner import ModelProfileV80
from chord_v80.ooc_streaming.safetensors_io import (
    _preadv_exact,
    _pwritev_exact,
    _tensor_byte_memoryview,
)


class _ActivationSpillStoreV80:
    """Bounded-RAM SSD activation checkpoint store using unique temp file & microbatch I/O."""

    def __init__(
        self,
        spill_dir: Path,
        *,
        preadv_fn: Callable[[int, Sequence[Any], int], int] = os.preadv,
        pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
    ) -> None:
        spill_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix="chord_v80_spill_", suffix=".bin", dir=str(spill_dir))
        self.spill_path = Path(tmp_name)
        self._fd = fd
        self._preadv_fn = preadv_fn
        self._pwritev_fn = pwritev_fn
        self._offsets: dict[str, tuple[int, int, torch.dtype, tuple[int, ...]]] = {}
        self._cursor: int = 0
        self.bytes_spilled_write: int = 0
        self.bytes_spilled_read: int = 0
        self.pwritev_calls: int = 0
        self.preadv_calls: int = 0

    def spill(self, key: str, tensor: Tensor, staging_u8: Tensor, *, microbatch_rows: int = 0) -> None:
        cap = staging_u8.numel()
        if cap <= 0:
            raise ValueError("spill staging_u8 buffer must be non-empty")
        shape = tuple(tensor.shape)
        dt = tensor.dtype
        eb = tensor.element_size()
        t_flat = tensor.detach().reshape(-1, shape[-1]) if len(shape) >= 2 else tensor.detach().reshape(1, -1)
        total_rows, row_elems = t_flat.shape
        row_bytes = row_elems * eb
        m_rows = max(
            1,
            min(total_rows, microbatch_rows if microbatch_rows > 0 else max(1, cap // max(1, row_bytes))),
        )

        start_off = self._cursor
        cur_pos = 0
        for r0 in range(0, total_rows, m_rows):
            r1 = min(total_rows, r0 + m_rows)
            raw_chunk = t_flat[r0:r1].cpu().contiguous().reshape(-1).view(torch.uint8)
            c_len = raw_chunk.numel()
            p = 0
            while p < c_len:
                step = min(cap, c_len - p)
                staging_u8[:step].copy_(raw_chunk[p : p + step])
                mv = _tensor_byte_memoryview(staging_u8, step)
                w_cnt = [0]
                _pwritev_exact(
                    self._fd, [mv], start_off + cur_pos, pwritev_fn=self._pwritev_fn, call_counter=w_cnt
                )
                self.pwritev_calls += w_cnt[0]
                p += step
                cur_pos += step

        self._offsets[key] = (start_off, cur_pos, dt, shape)
        self._cursor = start_off + cur_pos
        self.bytes_spilled_write += cur_pos

    def reload(
        self, key: str, device: torch.device, staging_u8: Tensor, *, microbatch_rows: int = 0
    ) -> Tensor:
        cap = staging_u8.numel()
        if cap <= 0:
            raise ValueError("reload staging_u8 buffer must be non-empty")
        start_off, total, dt, shape = self._offsets[key]
        eb = torch.empty((), dtype=dt).element_size()
        row_elems = shape[-1] if len(shape) >= 2 else (math.prod(shape) if shape else 1)
        row_bytes = max(1, row_elems * eb)
        max_step = min(cap, microbatch_rows * row_bytes) if microbatch_rows > 0 else cap
        max_step = max(1, max_step)
        out_gpu_u8 = torch.empty((total,), dtype=torch.uint8, device=device)
        pos = 0
        while pos < total:
            step = min(max_step, total - pos)
            mv = _tensor_byte_memoryview(staging_u8, step)
            r_cnt = [0]
            _preadv_exact(self._fd, [mv], start_off + pos, preadv_fn=self._preadv_fn, call_counter=r_cnt)
            self.preadv_calls += r_cnt[0]
            out_gpu_u8[pos : pos + step].copy_(staging_u8[:step], non_blocking=False)
            pos += step
        self.bytes_spilled_read += total
        return out_gpu_u8.view(dt).view(shape)

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1
        try:
            if self.spill_path.exists():
                self.spill_path.unlink()
        except OSError:
            pass


def _validate_input_ids_v80(input_ids: Tensor, vocab_size: int) -> Tensor:
    """Strict fail-closed ``input_ids`` validator: integer dtype only & host bounds check on CPU only."""
    if not isinstance(input_ids, Tensor) or input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2D Tensor [B, T], got {type(input_ids).__name__}")
    if input_ids.dtype == torch.bool or input_ids.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ):
        raise ValueError(f"input_ids must have integer dtype (not bool/float), got {input_ids.dtype}")
    if input_ids.numel() == 0:
        raise ValueError("input_ids must be non-empty")
    if input_ids.device.type == "cpu" and not _is_fake_mode_active():
        lo = int(input_ids.amin().item())
        hi = int(input_ids.amax().item())
        if lo < 0 or hi >= vocab_size:
            raise ValueError(f"input_ids out of range [0, {vocab_size}): min={lo}, max={hi}")
    return input_ids.to(dtype=torch.long)


@dataclass(frozen=True)
class OOCTranspileConfigV80:
    schedule: Literal["1pass", "2pass"] = "2pass"
    ffn_keep_ratio: float = 0.75
    ridge_mu: float = 1e-4
    ridge_rel_floor: float = 5e-4
    vocab_head_size: int = 0
    vocab_tail_rank: int = 0
    jacobi_sweeps: int = 12
    fit_terminal_rms_gain: bool = True
    force_activation_spill: bool = False
    q_chunk: int = 64
    k_chunk: int = 64
    rms_eps: float | None = None
    rope_theta: float | None = None
    max_shard_bytes: int = 4 * GIB
    seed: int = 8001

    def validate(self) -> None:
        if self.schedule not in ("1pass", "2pass"):
            raise ValueError(f"schedule must be '1pass' or '2pass', got {self.schedule!r}")
        _validate_float(self.ffn_keep_ratio, "ffn_keep_ratio", min_val=0.0, max_val=1.0, strict_min=True)
        _validate_float(self.ridge_mu, "ridge_mu", min_val=0.0, strict_min=True)
        _validate_float(self.ridge_rel_floor, "ridge_rel_floor", min_val=0.0)
        _validate_int(self.vocab_head_size, "vocab_head_size", min_val=0)
        _validate_int(self.vocab_tail_rank, "vocab_tail_rank", min_val=0)
        _validate_int(self.jacobi_sweeps, "jacobi_sweeps", min_val=1)
        _validate_bool(self.fit_terminal_rms_gain, "fit_terminal_rms_gain")
        _validate_bool(self.force_activation_spill, "force_activation_spill")
        _validate_int(self.q_chunk, "q_chunk", min_val=1)
        _validate_int(self.k_chunk, "k_chunk", min_val=1)
        if self.rms_eps is not None:
            _validate_float(self.rms_eps, "rms_eps", min_val=0.0, strict_min=True)
        if self.rope_theta is not None:
            _validate_float(self.rope_theta, "rope_theta", min_val=1.0)
        _validate_int(self.max_shard_bytes, "max_shard_bytes", min_val=4096)
        _validate_int(self.seed, "seed", min_val=0)


@dataclass(frozen=True)
class CheckpointSemanticsV80:
    model_type: str
    rms_norm_eps: float
    rope_theta: float
    rope_linear_factor: float
    tie_word_embeddings: bool
    attention_bias_expected: bool


def parse_model_profile_from_config_json_v80(
    config_path: Path,
    *,
    total_w_in_bytes: int = 0,
    weight_elem_bytes: int = 2,
    out_elem_bytes: int = 0,
) -> tuple[ModelProfileV80, dict[str, Any]]:
    """Parse real HF decoder ``config.json`` (nested ``text_config``, nullable ``head_dim``, Mixtral)."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Model config.json not found: {config_path}")
    raw = loads_strict_rfc8259(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"config.json must be JSON object: {config_path}")

    src = (
        raw.get("text_config")
        if ("num_hidden_layers" not in raw and isinstance(raw.get("text_config"), dict))
        else raw
    )
    for req_k in ("num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size", "num_attention_heads"):
        if req_k not in src:
            raise ValueError(f"Missing required field {req_k!r} in {config_path}")

    n_layers = _validate_int(src["num_hidden_layers"], "num_hidden_layers", min_val=1)
    d = _validate_int(src["hidden_size"], "hidden_size", min_val=1)
    f_dim = _validate_int(src["intermediate_size"], "intermediate_size", min_val=1)
    vocab = _validate_int(src["vocab_size"], "vocab_size", min_val=2)
    n_heads = _validate_int(src["num_attention_heads"], "num_attention_heads", min_val=1)
    raw_kv = src.get("num_key_value_heads")
    n_kv = _validate_int(n_heads if raw_kv is None else raw_kv, "num_key_value_heads", min_val=1)
    raw_hd = src.get("head_dim")
    if raw_hd is None:
        if d % n_heads != 0:
            raise ValueError(f"hidden_size={d} not divisible by num_attention_heads={n_heads} and head_dim is null")
        head_dim = d // n_heads
    else:
        head_dim = _validate_int(raw_hd, "head_dim", min_val=1)

    raw_nexp = src.get("num_experts")
    if raw_nexp is None:
        raw_nexp = src.get("num_local_experts", 0)
    n_exp = _validate_int(0 if raw_nexp is None else raw_nexp, "num_experts", min_val=0)
    raw_topk = src.get("num_experts_per_tok", 0)
    moe_k = _validate_int(0 if raw_topk is None else raw_topk, "num_experts_per_tok", min_val=0)
    raw_exp_f = src.get("moe_intermediate_size")
    exp_f = _validate_int(
        (f_dim if n_exp > 0 else 0) if raw_exp_f is None else raw_exp_f,
        "moe_intermediate_size",
        min_val=0,
    )
    rails = _validate_int(src.get("chord_rails", 1), "chord_rails", min_val=1)
    eff_out = out_elem_bytes if out_elem_bytes > 0 else weight_elem_bytes
    prof = ModelProfileV80(
        num_layers=n_layers,
        hidden_dim=d,
        ffn_dim=f_dim,
        vocab_size=vocab,
        num_heads=n_heads,
        num_kv_heads=n_kv,
        head_dim=head_dim,
        num_experts=n_exp,
        moe_topk=moe_k,
        expert_ffn_dim=exp_f,
        rails=rails,
        weight_elem_bytes=weight_elem_bytes,
        act_elem_bytes=eff_out,
        out_elem_bytes=eff_out,
        total_w_in_bytes=total_w_in_bytes,
    )
    prof.validate()
    return prof, raw


def _extract_checkpoint_semantics_v80(
    raw_cfg: Mapping[str, Any],
    cfg: OOCTranspileConfigV80,
) -> CheckpointSemanticsV80:
    """Extract and validate checkpoint RoPE, RMSNorm eps, and ``tie_word_embeddings`` semantics."""
    src = (
        raw_cfg.get("text_config")
        if ("num_hidden_layers" not in raw_cfg and isinstance(raw_cfg.get("text_config"), dict))
        else raw_cfg
    )
    model_type = str(src.get("model_type", raw_cfg.get("model_type", "qwen2"))).lower()
    rms_eps = (
        float(cfg.rms_eps)
        if cfg.rms_eps is not None
        else _validate_float(src.get("rms_norm_eps", 1e-6), "config.rms_norm_eps", min_val=0.0, strict_min=True)
    )
    rope_params = src.get("rope_parameters") or src.get("rope_scaling")
    rope_theta_raw = src.get("rope_theta")
    if rope_theta_raw is None and isinstance(rope_params, Mapping):
        rope_theta_raw = rope_params.get("rope_theta")
    rope_theta = (
        float(cfg.rope_theta)
        if cfg.rope_theta is not None
        else _validate_float(
            1_000_000.0 if rope_theta_raw is None else rope_theta_raw, "config.rope_theta", min_val=1.0
        )
    )

    rope_linear_factor = 1.0
    if rope_params is not None:
        if not isinstance(rope_params, Mapping):
            raise ValueError(f"Unsupported non-mapping rope_scaling/rope_parameters: {rope_params!r}")
        rtype = str(rope_params.get("rope_type", rope_params.get("type", "default"))).lower()
        if rtype == "default":
            rope_linear_factor = 1.0
        elif rtype == "linear":
            rope_linear_factor = _validate_float(
                rope_params.get("factor", 1.0), "rope_scaling.factor", min_val=0.0, strict_min=True
            )
        else:
            raise ValueError(
                f"Unsupported rope_scaling/rope_parameters type {rtype!r} (only 'default' and 'linear' supported)"
            )

    hidden_act = str(src.get("hidden_act", "silu")).lower()
    if hidden_act != "silu":
        raise ValueError(f"Unsupported hidden_act={hidden_act!r}; only 'silu' (SwiGLU) is supported")
    if _validate_bool(src.get("use_sliding_window", False), "config.use_sliding_window"):
        raise ValueError("Sliding-window attention (use_sliding_window=True) is not supported")
    layer_types = src.get("layer_types")
    if layer_types is not None:
        if not isinstance(layer_types, list) or any(str(lt).lower() == "sliding_attention" for lt in layer_types):
            raise ValueError("Sliding-window layer_types ('sliding_attention') are not supported")

    tie_raw = src.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", False))
    tie_emb = _validate_bool(tie_raw, "config.tie_word_embeddings")
    if model_type == "qwen2":
        attn_bias_expected = True
    else:
        attn_bias_raw = src.get("attention_bias")
        attn_bias_expected = False if attn_bias_raw is None else _validate_bool(attn_bias_raw, "config.attention_bias")

    return CheckpointSemanticsV80(
        model_type=model_type,
        rms_norm_eps=rms_eps,
        rope_theta=rope_theta,
        rope_linear_factor=rope_linear_factor,
        tie_word_embeddings=tie_emb,
        attention_bias_expected=attn_bias_expected,
    )


def _validate_checkpoint_tensor_inventory_v80(
    tensor_names: set[str],
    prof: ModelProfileV80,
    sem: CheckpointSemanticsV80,
) -> tuple[bool, str]:
    """Fail-closed validation of EVERY tensor in a checkpoint against supported semantics."""
    expected_required: set[str] = {"model.embed_tokens.weight", "model.norm.weight"}
    expected_optional: set[str] = set()
    if sem.tie_word_embeddings:
        expected_optional.add("lm_head.weight")
    else:
        expected_required.add("lm_head.weight")

    is_moe = prof.num_experts > 0
    for l_i in range(prof.num_layers):
        pfx = f"model.layers.{l_i}"
        expected_required.update(
            {
                f"{pfx}.input_layernorm.weight",
                f"{pfx}.self_attn.q_proj.weight",
                f"{pfx}.self_attn.k_proj.weight",
                f"{pfx}.self_attn.v_proj.weight",
                f"{pfx}.self_attn.o_proj.weight",
                f"{pfx}.post_attention_layernorm.weight",
            }
        )
        bias_names = {
            f"{pfx}.self_attn.q_proj.bias",
            f"{pfx}.self_attn.k_proj.bias",
            f"{pfx}.self_attn.v_proj.bias",
        }
        if sem.attention_bias_expected:
            expected_required.update(bias_names)
        else:
            expected_optional.update(bias_names)
        if is_moe:
            expected_required.update(
                {
                    f"{pfx}.mlp.router.weight",
                    f"{pfx}.mlp.experts.gate_proj.weight",
                    f"{pfx}.mlp.experts.up_proj.weight",
                    f"{pfx}.mlp.experts.down_proj.weight",
                }
            )
        else:
            expected_required.update(
                {
                    f"{pfx}.mlp.gate_proj.weight",
                    f"{pfx}.mlp.up_proj.weight",
                    f"{pfx}.mlp.down_proj.weight",
                }
            )

    missing = sorted(expected_required - tensor_names)
    if missing:
        raise ValueError(
            f"Checkpoint missing required tensors for {sem.model_type!r} "
            f"(tie_word_embeddings={sem.tie_word_embeddings}, attention_bias={sem.attention_bias_expected}): "
            f"{missing[:8]}"
        )
    allowed = expected_required | expected_optional
    unsupported = sorted(tensor_names - allowed)
    if unsupported:
        raise ValueError(
            f"Checkpoint contains unsupported/unhandled tensors (fail-closed): {unsupported[:8]}"
        )
    has_lm_head = "lm_head.weight" in tensor_names
    lm_head_name = "lm_head.weight" if has_lm_head else "model.embed_tokens.weight"
    return has_lm_head, lm_head_name


def _publish_staged_checkpoint_atomically_v80(stage_dir: Path, final_dir: Path) -> None:
    """Transactional backup-and-restore checkpoint publication."""
    final_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(tempfile.mkdtemp(prefix=".chord_v80_bak_", dir=str(final_dir.parent)))
    moved_to_backup: list[str] = []
    placed_in_final: list[str] = []

    def _is_ckpt_file(name: str) -> bool:
        return name.endswith(".safetensors") or name in (
            "model.safetensors.index.json",
            "config.json",
            "chord_manifest.json",
        )

    restore_ok = True
    try:
        for existing in sorted(final_dir.iterdir(), key=lambda p: p.name):
            if existing.is_file() and _is_ckpt_file(existing.name):
                os.replace(existing, backup_dir / existing.name)
                moved_to_backup.append(existing.name)

        for src in sorted(stage_dir.iterdir(), key=lambda p: p.name):
            if src.is_file():
                os.replace(src, final_dir / src.name)
                placed_in_final.append(src.name)
    except Exception as pub_exc:
        for fname in placed_in_final:
            try:
                p = final_dir / fname
                if p.exists():
                    p.unlink()
            except OSError:
                restore_ok = False
        for fname in moved_to_backup:
            try:
                src_b = backup_dir / fname
                if src_b.exists():
                    os.replace(src_b, final_dir / fname)
            except OSError:
                restore_ok = False
        if not restore_ok:
            raise OSError(
                f"Checkpoint publication AND rollback failed; original backup preserved at {backup_dir}"
            ) from pub_exc
        raise
    finally:
        if restore_ok:
            shutil.rmtree(backup_dir, ignore_errors=True)
