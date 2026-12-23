# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Zero-dependency sharded .safetensors binary reader/writer & single-layer/MTP/PLE loaders."""

from __future__ import annotations

import ctypes
import json
import re
import struct
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

from chord_v80.qwen4_moe_transpile.composed_student import (
    Qwen4DecoderLayerV80,
    Qwen4MTPDraftBlockV80,
    Qwen4QSASparseAttentionV80,
    Qwen4TeacherMoELayerV80,
    W8LinearV80,
)
from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80
from chord_v80.qwen4_moe_transpile.gdn_and_hc import Qwen4GDNBlockV80
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import quantize_w8_per_row_v80
from chord_v80.qwen4_moe_transpile.tiered_ple import PLEAddressingBuffersV80

__all__ = [
    "SafetensorsShardReaderV80",
    "read_safetensors_header_v80",
    "write_safetensors_file_v80",
]

_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}
_ST_TO_TORCH_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _TORCH_TO_ST_DTYPE.items()}
_PLE_SHARD_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)(?:\.weight)?$")
_READ_CHUNK_BYTES_V80 = 64 * (1 << 20)


def write_safetensors_file_v80(path: str | Path, tensors: dict[str, Tensor]) -> Path:
    """Write ``dict[str, Tensor]`` to a standard HuggingFace ``.safetensors`` binary file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, Any] = {}
    payloads: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name].detach().to(device="cpu").contiguous()
        st_dt = _TORCH_TO_ST_DTYPE.get(t.dtype)
        if st_dt is None:
            raise ValueError(f"Unsupported safetensors dtype {t.dtype} for tensor {name!r}")
        raw = bytes(t.view(torch.uint8).reshape(-1).tolist()) if t.numel() > 0 else b""
        header[name] = {"dtype": st_dt, "shape": [int(d) for d in t.shape], "data_offsets": [offset, offset + len(raw)]}
        payloads.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for chunk in payloads:
            fh.write(chunk)
    return out_path


def read_safetensors_header_v80(path: str | Path) -> tuple[dict[str, Any], int]:
    """Read only the JSON metadata header of a ``.safetensors`` file without loading payloads."""
    p = Path(path)
    with p.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header length in {p}")
        hdr_len = int(struct.unpack("<Q", prefix)[0])
        hdr_raw = fh.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON header in {p}")
    parsed = json.loads(hdr_raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid safetensors header object in {p}")
    return parsed, 8 + hdr_len


class SafetensorsShardReaderV80:
    """On-demand streaming tensor reader over a sharded or single-file HF ``.safetensors`` checkpoint."""

    def __init__(self, checkpoint_dir: str | Path, *, index_filename: str = "model.safetensors.index.json") -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.index_path = self.checkpoint_dir / index_filename
        if self.index_path.is_file():
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            wmap = raw.get("weight_map") if isinstance(raw, dict) else None
            if not isinstance(wmap, dict) or not wmap:
                raise ValueError(f"Invalid safetensors index weight_map in {self.index_path}")
            self.weight_map: dict[str, str] = {str(k): str(v) for k, v in wmap.items()}
            for sf in sorted(set(self.weight_map.values())):
                if not (self.checkpoint_dir / sf).is_file():
                    raise FileNotFoundError(f"Safetensors index references missing shard: {sf}")
        else:
            single = self.checkpoint_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"Missing safetensors index: {self.index_path}")
            hdr, _ = read_safetensors_header_v80(single)
            self.weight_map = {str(k): "model.safetensors" for k in hdr if k != "__metadata__"}
        self._headers: dict[str, tuple[dict[str, Any], int]] = {}
        self.consumed_tensors: set[str] = set()

    def tensor_names(self) -> list[str]:
        return sorted(self.weight_map.keys())

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def _shard_header(self, shard_name: str) -> tuple[dict[str, Any], int]:
        if shard_name not in self._headers:
            self._headers[shard_name] = read_safetensors_header_v80(self.checkpoint_dir / shard_name)
        return self._headers[shard_name]

    def _resolve_meta(self, name: str) -> tuple[str, dict[str, Any], int, torch.dtype]:
        sf = self.weight_map.get(name)
        if sf is None:
            raise KeyError(f"Tensor {name!r} not found in checkpoint weight_map")
        hdr, data_off = self._shard_header(sf)
        meta = hdr.get(name)
        if not isinstance(meta, dict):
            raise KeyError(f"Tensor {name!r} missing from header of shard {sf!r}")
        dt = _ST_TO_TORCH_DTYPE.get(str(meta["dtype"]))
        if dt is None:
            raise ValueError(f"Unsupported safetensors dtype {meta['dtype']!r} for {name!r}")
        return sf, meta, data_off, dt

    def tensor_metadata(self, name: str) -> dict[str, Any]:
        """Inspect tensor dtype & shape directly from shard header without reading payload bytes."""
        sf, meta, _, dt = self._resolve_meta(name)
        return {"dtype": dt, "shape": [int(d) for d in meta["shape"]], "shard": sf}

    def load_tensor_into(self, name: str, dst: Tensor) -> Tensor:
        """Stream one tensor's payload directly into pre-allocated contiguous CPU ``dst`` (1x RAM, zero clone!)."""
        sf, meta, data_off, dt = self._resolve_meta(name)
        shape = tuple(int(d) for d in meta["shape"])
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        nbytes = end - start
        if dst.device.type != "cpu" or not dst.is_contiguous() or tuple(dst.shape) != shape or dst.dtype != dt:
            raise ValueError(
                f"Destination mismatch for {name!r}: expected contiguous CPU {shape}/{dt}, "
                f"got {dst.device}/{tuple(dst.shape)}/{dst.dtype}"
            )
        expected_b = int(dst.numel()) * int(dst.element_size())
        if nbytes != expected_b:
            raise ValueError(f"Payload byte mismatch for {name!r} in {sf!r}: header {nbytes} != expected {expected_b}")
        if nbytes > 0:
            base_ptr = int(dst.data_ptr())
            pos = 0
            with (self.checkpoint_dir / sf).open("rb") as fh:
                fh.seek(data_off + start)
                while pos < nbytes:
                    step = min(_READ_CHUNK_BYTES_V80, nbytes - pos)
                    mv = memoryview((ctypes.c_ubyte * step).from_address(base_ptr + pos))
                    n_read = fh.readinto(mv)
                    if not n_read:
                        raise ValueError(f"Truncated tensor payload for {name!r} in {sf!r}")
                    pos += int(n_read)
        self.consumed_tensors.add(name)
        return dst

    def load_tensor(self, name: str, *, device: torch.device | str = "cpu") -> Tensor:
        """Seek directly to one tensor's byte range inside its shard and stream into a single tensor."""
        _, meta, _, dt = self._resolve_meta(name)
        t = torch.empty([int(d) for d in meta["shape"]], dtype=dt, device="cpu")
        self.load_tensor_into(name, t)
        dev = torch.device(device)
        return t if dev.type == "cpu" else t.to(device=dev)


def _resolve_text_prefix_v80(reader: SafetensorsShardReaderV80) -> str:
    for cand in ("model", "model.language_model"):
        if reader.has_tensor(f"{cand}.embed_tokens.weight"):
            return cand
    raise KeyError("Checkpoint missing embed_tokens.weight under 'model.' or 'model.language_model.'")


def _resolve_lm_head_key_v80(reader: SafetensorsShardReaderV80, text_pfx: str) -> str:
    for cand in ("lm_head.weight", f"{text_pfx}.lm_head.weight"):
        if reader.has_tensor(cand):
            return cand
    raise KeyError("Checkpoint missing lm_head.weight")


def _detect_mtp_prefix_v80(reader: SafetensorsShardReaderV80) -> tuple[str | None, list[str]]:
    names = reader.tensor_names()
    for pfx in ("mtp", "model.mtp", "model.language_model.mtp"):
        hit = [n for n in names if n.startswith(f"{pfx}.")]
        if hit:
            return pfx, hit
    return None, []


def _load_first_v80(
    reader: SafetensorsShardReaderV80, candidates: tuple[str, ...], dev: torch.device, dt: torch.dtype
) -> Tensor:
    for k in candidates:
        if reader.has_tensor(k):
            return reader.load_tensor(k, device=dev).to(dt)
    raise KeyError(f"None of candidate tensors found in checkpoint: {candidates}")


def _copy_exact_v80(dst: Tensor, src: Tensor, label: str) -> None:
    """Copy ``src`` into ``dst`` only when shapes match verbatim (prevents silent broadcast corruption!)."""
    if tuple(dst.shape) != tuple(src.shape):
        raise ValueError(f"Shape mismatch for {label!r}: expected {tuple(dst.shape)}, got {tuple(src.shape)}")
    dst.copy_(src)


def _assign_linear_or_w8_v80(mod: nn.Module, weight: Tensor, label: str = "linear") -> None:
    if isinstance(mod, W8LinearV80):
        c_w, s_w = quantize_w8_per_row_v80(weight)
        _copy_exact_v80(mod.weight_w8, c_w, f"{label}.weight_w8")
        _copy_exact_v80(mod.weight_scales, s_w, f"{label}.weight_scales")
    else:
        _copy_exact_v80(cast(nn.Linear, mod).weight, weight, label)


@torch.no_grad()
def _load_hc_from_reader_v80(
    hc: nn.Module, reader: SafetensorsShardReaderV80, pfx: str, dev: torch.device, dt: torch.dtype
) -> None:
    _copy_exact_v80(
        hc.norm_weight, _load_first_v80(reader, (f"{pfx}.hc_norm.weight", f"{pfx}.norm_weight"), dev, dt), f"{pfx}.norm"
    )
    _assign_linear_or_w8_v80(
        hc.mix_down,
        _load_first_v80(reader, (f"{pfx}.input_mix_weight_down.weight", f"{pfx}.mix_down.weight"), dev, dt),
        f"{pfx}.mix_down",
    )
    _assign_linear_or_w8_v80(
        hc.mix_up,
        _load_first_v80(reader, (f"{pfx}.input_mix_weight_up.weight", f"{pfx}.mix_up.weight"), dev, dt),
        f"{pfx}.mix_up",
    )
    inj = getattr(hc, "inject_proj", None)
    if isinstance(inj, nn.Linear):
        _copy_exact_v80(
            inj.weight,
            _load_first_v80(reader, (f"{pfx}.block_inject_weight.weight", f"{pfx}.inject_proj.weight"), dev, dt),
            f"{pfx}.inject",
        )


@torch.no_grad()
def _load_qsa_from_reader_v80(
    qsa: Qwen4QSASparseAttentionV80, reader: SafetensorsShardReaderV80, sp: str, dev: torch.device, dt: torch.dtype
) -> None:
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
        _assign_linear_or_w8_v80(
            getattr(qsa, attr), reader.load_tensor(f"{sp}.{attr}.weight", device=dev).to(dt), f"{sp}.{attr}"
        )
    _copy_exact_v80(
        qsa.q_norm, _load_first_v80(reader, (f"{sp}.q_norm.weight", f"{sp}.q_norm"), dev, dt), f"{sp}.q_norm"
    )
    _copy_exact_v80(
        qsa.k_norm, _load_first_v80(reader, (f"{sp}.k_norm.weight", f"{sp}.k_norm"), dev, dt), f"{sp}.k_norm"
    )
    _copy_exact_v80(
        qsa.indexer.index_qk_proj.weight,
        reader.load_tensor(f"{sp}.indexer.index_qk_proj.weight", device=dev).to(dt),
        f"{sp}.indexer.index_qk_proj",
    )
    _copy_exact_v80(
        qsa.indexer.q_layernorm,
        _load_first_v80(reader, (f"{sp}.indexer.q_layernorm.weight", f"{sp}.indexer.q_layernorm"), dev, dt),
        f"{sp}.indexer.q_layernorm",
    )
    _copy_exact_v80(
        qsa.indexer.k_layernorm,
        _load_first_v80(reader, (f"{sp}.indexer.k_layernorm.weight", f"{sp}.indexer.k_layernorm"), dev, dt),
        f"{sp}.indexer.k_layernorm",
    )


@torch.no_grad()
def _load_moe_from_reader_v80(
    moe: Qwen4TeacherMoELayerV80, reader: SafetensorsShardReaderV80, mp: str, dev: torch.device, dt: torch.dtype
) -> None:
    """Load MoE router, shared expert, and routed experts (supports fused & HF unfused per-expert layouts)."""
    _copy_exact_v80(
        moe.router.weight, _load_first_v80(reader, (f"{mp}.gate.weight", f"{mp}.router.weight"), dev, dt), f"{mp}.gate"
    )
    _copy_exact_v80(
        moe.shared_gate.weight,
        _load_first_v80(reader, (f"{mp}.shared_expert_gate.weight", f"{mp}.shared_gate.weight"), dev, dt),
        f"{mp}.shared_gate",
    )
    if reader.has_tensor(f"{mp}.shared_expert.gate_up_proj.weight"):
        _copy_exact_v80(
            moe.shared_gate_up.weight,
            reader.load_tensor(f"{mp}.shared_expert.gate_up_proj.weight", device=dev).to(dt),
            f"{mp}.shared_gate_up",
        )
    else:
        sg = reader.load_tensor(f"{mp}.shared_expert.gate_proj.weight", device=dev).to(dt)
        su = reader.load_tensor(f"{mp}.shared_expert.up_proj.weight", device=dev).to(dt)
        _copy_exact_v80(moe.shared_gate_up.weight, torch.cat([sg, su], dim=0), f"{mp}.shared_gate_up")
        del sg, su
    _copy_exact_v80(
        moe.shared_down.weight,
        _load_first_v80(reader, (f"{mp}.shared_expert.down_proj.weight", f"{mp}.shared_down.weight"), dev, dt),
        f"{mp}.shared_down",
    )

    if reader.has_tensor(f"{mp}.experts.gate_up_proj") and reader.has_tensor(f"{mp}.experts.down_proj"):
        _copy_exact_v80(
            moe.gate_up_proj, reader.load_tensor(f"{mp}.experts.gate_up_proj", device=dev).to(dt), f"{mp}.gate_up_proj"
        )
        _copy_exact_v80(
            moe.down_proj, reader.load_tensor(f"{mp}.experts.down_proj", device=dev).to(dt), f"{mp}.down_proj"
        )
        return

    # Native transformers 5.27.1 `Qwen4MoeForCausalLM.save_pretrained()` unfused per-expert layout.
    if reader.has_tensor(f"{mp}.experts.0.gate_proj.weight"):
        for e_idx in range(moe.num_logical):
            g_w = reader.load_tensor(f"{mp}.experts.{e_idx}.gate_proj.weight", device=dev).to(dt)
            u_w = reader.load_tensor(f"{mp}.experts.{e_idx}.up_proj.weight", device=dev).to(dt)
            d_w = reader.load_tensor(f"{mp}.experts.{e_idx}.down_proj.weight", device=dev).to(dt)
            _copy_exact_v80(moe.gate_up_proj[e_idx], torch.cat([g_w, u_w], dim=0), f"{mp}.experts.{e_idx}.gate_up")
            _copy_exact_v80(moe.down_proj[e_idx], d_w, f"{mp}.experts.{e_idx}.down")
            del g_w, u_w, d_w
        return

    raise KeyError(
        f"Missing MoE experts under {mp!r}: expected fused '{mp}.experts.gate_up_proj' or unfused "
        f"'{mp}.experts.0.gate_proj.weight'"
    )


def _load_single_teacher_layer_v80(
    cfg: Qwen4OptionCConfigV80,
    l_idx: int,
    reader: SafetensorsShardReaderV80,
    *,
    text_pfx: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Qwen4DecoderLayerV80:
    """Materialize strictly ONE teacher decoder layer from sharded safetensors (never full 71.8 GB teacher)."""
    with torch.device(device):
        layer = Qwen4DecoderLayerV80(
            cfg, l_idx, num_physical_experts=cfg.num_logical_experts, is_teacher=True, dtype=dtype
        )
    lp = f"{text_pfx}.layers.{l_idx}"
    _load_hc_from_reader_v80(layer.attn_hc, reader, f"{lp}.attn_hyper_connection", device, dtype)
    _load_hc_from_reader_v80(layer.moe_hc, reader, f"{lp}.mlp_hyper_connection", device, dtype)
    if layer.ple_inject is not None:
        pp = f"{lp}.ple"
        layer.ple_inject.key_proj.weight.copy_(reader.load_tensor(f"{pp}.key_proj.weight", device=device).to(dtype))
        layer.ple_inject.value_proj.weight.copy_(reader.load_tensor(f"{pp}.value_proj.weight", device=device).to(dtype))
        layer.ple_inject.conv1d.weight.copy_(reader.load_tensor(f"{pp}.conv1d.weight", device=device).to(dtype))
        layer.ple_inject.q_norm.copy_(
            _load_first_v80(reader, (f"{pp}.norm_query.weight", f"{pp}.q_norm.weight"), device, dtype)
        )
        layer.ple_inject.k_norm.copy_(
            _load_first_v80(reader, (f"{pp}.norm_key.weight", f"{pp}.k_norm.weight"), device, dtype)
        )
        layer.ple_inject.out_norm.copy_(
            _load_first_v80(reader, (f"{pp}.norm_conv.weight", f"{pp}.out_norm.weight"), device, dtype)
        )
    if isinstance(layer.attn_block, Qwen4GDNBlockV80):
        gp = f"{lp}.linear_attn"
        gdn = layer.attn_block
        gdn.in_proj_qkv.weight.copy_(reader.load_tensor(f"{gp}.in_proj_qkv.weight", device=device).to(dtype))
        gdn.in_proj_z.weight.copy_(reader.load_tensor(f"{gp}.in_proj_z.weight", device=device).to(dtype))
        gdn.in_proj_a.weight.copy_(reader.load_tensor(f"{gp}.in_proj_a.weight", device=device).to(dtype))
        gdn.in_proj_b.weight.copy_(reader.load_tensor(f"{gp}.in_proj_b.weight", device=device).to(dtype))
        gdn.out_proj.weight.copy_(reader.load_tensor(f"{gp}.out_proj.weight", device=device).to(dtype))
        gdn.conv1d.weight.copy_(reader.load_tensor(f"{gp}.conv1d.weight", device=device).to(dtype))
        gdn.norm_weight.copy_(reader.load_tensor(f"{gp}.norm.weight", device=device).to(dtype))
        gdn.A_log.copy_(reader.load_tensor(f"{gp}.A_log", device=device).to(gdn.A_log.dtype))
        gdn.dt_bias.copy_(reader.load_tensor(f"{gp}.dt_bias", device=device).to(gdn.dt_bias.dtype))
    else:
        _load_qsa_from_reader_v80(
            cast(Qwen4QSASparseAttentionV80, layer.attn_block), reader, f"{lp}.self_attn", device, dtype
        )
    _load_moe_from_reader_v80(cast(Qwen4TeacherMoELayerV80, layer.moe_block), reader, f"{lp}.mlp", device, dtype)
    return layer


def _load_teacher_mtp_block_v80(
    cfg: Qwen4OptionCConfigV80,
    reader: SafetensorsShardReaderV80,
    *,
    mtp_pfx: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Qwen4MTPDraftBlockV80:
    """Materialize strictly ONE native teacher MTP block from sharded safetensors."""
    with torch.device(device):
        mtp = Qwen4MTPDraftBlockV80(cfg, num_physical_experts=cfg.num_logical_experts, is_teacher=True, dtype=dtype)
    has_l0 = any(n.startswith(f"{mtp_pfx}.layers.0.") for n in reader.tensor_names())
    lp = f"{mtp_pfx}.layers.0" if has_l0 else mtp_pfx

    en_cands = (
        f"{mtp_pfx}.pre_fc_norm_embedding.weight",
        f"{mtp_pfx}.enorm.weight",
        f"{mtp_pfx}.enorm_w",
        f"{lp}.pre_fc_norm_embedding.weight",
        f"{lp}.enorm.weight",
    )
    hn_cands = (
        f"{mtp_pfx}.pre_fc_norm_hidden.weight",
        f"{mtp_pfx}.hnorm.weight",
        f"{mtp_pfx}.hnorm_w",
        f"{lp}.pre_fc_norm_hidden.weight",
        f"{lp}.hnorm.weight",
    )
    _copy_exact_v80(mtp.enorm_w, _load_first_v80(reader, en_cands, device, dtype), f"{mtp_pfx}.enorm_w")
    _copy_exact_v80(mtp.hnorm_w, _load_first_v80(reader, hn_cands, device, dtype), f"{mtp_pfx}.hnorm_w")
    fc_cands = (f"{mtp_pfx}.fc.weight", f"{lp}.fc.weight", f"{mtp_pfx}.eh_proj.weight", f"{lp}.eh_proj.weight")
    fc_key = next((k for k in fc_cands if reader.has_tensor(k)), None)
    if fc_key is not None:
        fc_w = reader.load_tensor(fc_key, device=device).to(dtype)
        d = cfg.hidden_size
        if tuple(fc_w.shape) != (d, 2 * d):
            raise ValueError(f"Expected MTP fc.weight shape {(d, 2 * d)}, got {tuple(fc_w.shape)}")
        _copy_exact_v80(cast(nn.Linear, mtp.eh_proj_e).weight, fc_w[:, :d], f"{mtp_pfx}.eh_proj_e")
        _copy_exact_v80(cast(nn.Linear, mtp.eh_proj_h).weight, fc_w[:, d:], f"{mtp_pfx}.eh_proj_h")
        del fc_w
    else:
        e_cands = (
            f"{mtp_pfx}.fc_embedding.weight",
            f"{lp}.fc_embedding.weight",
            f"{mtp_pfx}.eh_proj_e.weight",
            f"{lp}.eh_proj_e.weight",
        )
        h_cands = (
            f"{mtp_pfx}.fc_hidden.weight",
            f"{lp}.fc_hidden.weight",
            f"{mtp_pfx}.eh_proj_h.weight",
            f"{lp}.eh_proj_h.weight",
        )
        _copy_exact_v80(
            cast(nn.Linear, mtp.eh_proj_e).weight,
            _load_first_v80(reader, e_cands, device, dtype),
            f"{mtp_pfx}.eh_proj_e",
        )
        _copy_exact_v80(
            cast(nn.Linear, mtp.eh_proj_h).weight,
            _load_first_v80(reader, h_cands, device, dtype),
            f"{mtp_pfx}.eh_proj_h",
        )

    attn_hc_p = (
        f"{lp}.attn_hyper_connection"
        if reader.has_tensor(f"{lp}.attn_hyper_connection.hc_norm.weight")
        else f"{lp}.attn_hc"
    )
    moe_hc_p = (
        f"{lp}.mlp_hyper_connection"
        if reader.has_tensor(f"{lp}.mlp_hyper_connection.hc_norm.weight")
        else f"{lp}.moe_hc"
    )
    _load_hc_from_reader_v80(mtp.attn_hc, reader, attn_hc_p, device, dtype)
    _load_hc_from_reader_v80(mtp.moe_hc, reader, moe_hc_p, device, dtype)
    _load_qsa_from_reader_v80(mtp.attn_block, reader, f"{lp}.self_attn", device, dtype)
    _load_moe_from_reader_v80(cast(Qwen4TeacherMoELayerV80, mtp.moe_block), reader, f"{lp}.mlp", device, dtype)

    term_cands = (
        f"{mtp_pfx}.hyper_connection_mixer",
        f"{lp}.hyper_connection_mixer",
        f"{mtp_pfx}.terminal_hc",
        f"{lp}.terminal_hc",
    )
    term_p = next(
        (p for p in term_cands if reader.has_tensor(f"{p}.hc_norm.weight") or reader.has_tensor(f"{p}.norm_weight")),
        None,
    )
    if term_p is None:
        raise KeyError(f"MTP checkpoint missing terminal hyper_connection_mixer under {term_cands}")
    _load_hc_from_reader_v80(mtp.terminal_hc, reader, term_p, device, dtype)
    return mtp


def _load_ple_from_reader_v80(
    cfg: Qwen4OptionCConfigV80, reader: SafetensorsShardReaderV80
) -> tuple[Tensor, PLEAddressingBuffersV80]:
    """Load PLE I64 addressing buffers and host-RAM BF16 backing table in-place (<= 41.28 GB, never 2x concat)."""
    names = reader.tensor_names()
    mult_k = [n for n in names if n.endswith("layer_multipliers")]
    offs_k = [n for n in names if n.endswith("ngram_heads_offsets")]
    vocs_k = [n for n in names if n.endswith("ngram_heads_vocab_sizes")]
    if not (mult_k and offs_k and vocs_k):
        raise ValueError("Safetensors checkpoint missing required PLE I64 addressing buffers")
    mults = reader.load_tensor(mult_k[0], device="cpu").to(torch.int64)
    offs = reader.load_tensor(offs_k[0], device="cpu").to(torch.int64)
    vocs = reader.load_tensor(vocs_k[0], device="cpu").to(torch.int64)
    if bool((offs < 0).any().item()) or bool((vocs <= 0).any().item()):
        raise ValueError("Invalid PLE addressing: offsets must be >= 0 and vocab_sizes must be > 0")
    min_req_rows = int((offs + vocs).amax().item())

    by_idx: dict[int, str] = {}
    for n in names:
        m = _PLE_SHARD_RE.search(n)
        if m is not None:
            idx = int(m.group(1))
            if idx in by_idx:
                raise ValueError(f"Duplicate PLE partition shard index {idx}: {by_idx[idx]!r} and {n!r}")
            by_idx[idx] = n

    if by_idx:
        n_parts = len(by_idx)
        if sorted(by_idx.keys()) != list(range(n_parts)):
            raise ValueError(f"Missing/non-contiguous PLE partition shard(s): found indices {sorted(by_idx.keys())}")
        if cfg.split_ngram_parts > 1 and n_parts != cfg.split_ngram_parts:
            raise ValueError(
                f"Incomplete PLE partitions: expected {cfg.split_ngram_parts} shards (0..{cfg.split_ngram_parts - 1}), "
                f"found {n_parts}"
            )
        metas = [reader.tensor_metadata(by_idx[i]) for i in range(n_parts)]
        dt0 = metas[0]["dtype"]
        d_head = int(metas[0]["shape"][1]) if len(metas[0]["shape"]) == 2 else -1
        shard_rows = int(metas[0]["shape"][0]) if len(metas[0]["shape"]) == 2 else 0
        total_rows = 0
        for i, mt in enumerate(metas):
            if (
                mt["dtype"] != dt0
                or len(mt["shape"]) != 2
                or int(mt["shape"][0]) <= 0
                or int(mt["shape"][1]) != d_head
                or d_head <= 0
            ):
                raise ValueError(f"Inconsistent PLE shard_{i} metadata: {mt}")
            total_rows += int(mt["shape"][0])
        if total_rows < min_req_rows:
            raise ValueError(f"PLE backing rows ({total_rows}) shorter than addressing table max row ({min_req_rows})")
        # Pre-allocate ONE contiguous CPU backing tensor (40.96 GB max) & stream shards directly in-place (1x RAM!).
        backing = torch.empty((total_rows, d_head), dtype=dt0, device="cpu")
        row_off = 0
        for i in range(n_parts):
            n_r = int(metas[i]["shape"][0])
            reader.load_tensor_into(by_idx[i], backing[row_off : row_off + n_r])
            row_off += n_r
    else:
        emb_ks = [n for n in names if n.endswith("ngram_embedding.weight")]
        if not emb_ks:
            raise ValueError("Safetensors checkpoint missing PLE ngram_embedding shards/weight")
        mt = reader.tensor_metadata(emb_ks[0])
        if len(mt["shape"]) != 2 or int(mt["shape"][0]) <= 0 or int(mt["shape"][1]) <= 0:
            raise ValueError(f"Invalid unsharded PLE metadata: {mt}")
        total_rows = int(mt["shape"][0])
        if total_rows < min_req_rows:
            raise ValueError(f"PLE backing rows ({total_rows}) shorter than addressing table max row ({min_req_rows})")
        backing = torch.empty((total_rows, int(mt["shape"][1])), dtype=mt["dtype"], device="cpu")
        reader.load_tensor_into(emb_ks[0], backing)
        shard_rows = max(1, total_rows // max(1, cfg.split_ngram_parts))

    eos_val = getattr(cfg, "eos_token_id", None)
    bufs = PLEAddressingBuffersV80(
        layer_multipliers=mults,
        ngram_heads_offsets=offs,
        ngram_heads_vocab_sizes=vocs,
        shard_rows=shard_rows,
        total_rows=int(backing.shape[0]),
        eos_token_id=None if eos_val is None else int(eos_val),
        from_checkpoint=True,
    )
    return backing, bufs
