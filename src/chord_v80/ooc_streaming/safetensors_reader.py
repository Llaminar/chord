# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lazy multi-shard ``safetensors`` reader using POSIX ``preadv`` into caller-owned staging views."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from torch import Tensor

from chord_v80.hub.json_strict import loads_strict_rfc8259
from chord_v80.ooc_streaming.ledger import DEFAULT_MAX_HEADER_BYTES, _validate_int, _validate_str
from chord_v80.ooc_streaming.safetensors_io import (
    HostWeightCacheV80,
    TensorEntryMetaV80,
    _preadv_exact,
    _tensor_byte_memoryview,
    parse_safetensors_header_v80,
)


def _resolve_trusted_shard_path(root_path: Path, raw_path: Path, label: str) -> Path:
    """Resolve ``raw_path`` strictly inside ``root_path`` or an official HF snapshot -> ``blobs/`` link."""
    cand = raw_path.resolve()
    try:
        cand.relative_to(root_path)
        return cand
    except ValueError:
        hf_blobs_ok = (
            raw_path.is_symlink()
            and root_path.parent.name == "snapshots"
            and cand.parent == (root_path.parent.parent / "blobs").resolve()
        )
        if not hf_blobs_ok:
            raise ValueError(f"Path traversal/untrusted symlink rejected for {label}: {raw_path}") from None
        return cand


class LazySafetensorsReaderV80:
    """Lazy multi-shard safetensors reader using POSIX ``preadv`` directly into pinned staging views.

    Never loads a full model or full unrequested tensor into RAM/VRAM.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
        host_cache_bytes: int = 0,
        pread_fn: Callable[[int, int, int], bytes] = os.pread,
        preadv_fn: Callable[[int, Sequence[Any], int], int] = os.preadv,
    ) -> None:
        self.root_path = Path(checkpoint_path).resolve()
        self._pread_fn = pread_fn
        self._preadv_fn = preadv_fn
        self.cache = HostWeightCacheV80(host_cache_bytes)
        self.entries: dict[str, TensorEntryMetaV80] = {}
        self.shard_paths: list[Path] = []
        self._fds: dict[Path, int] = {}
        self.total_weight_bytes: int = 0
        self.bytes_read_ssd: int = 0
        self.bytes_served_cache: int = 0
        self.preadv_calls: int = 0

        expected_map: dict[str, Path] | None = None
        if self.root_path.is_file():
            shard_files = [self.root_path]
        elif self.root_path.is_dir():
            idx_path = self.root_path / "model.safetensors.index.json"
            single_path = self.root_path / "model.safetensors"
            if idx_path.is_file():
                idx_obj = loads_strict_rfc8259(idx_path.read_text(encoding="utf-8"))
                if not isinstance(idx_obj, dict) or not isinstance(idx_obj.get("weight_map"), dict):
                    raise ValueError(f"Malformed safetensors index JSON: {idx_path}")
                weight_map = idx_obj["weight_map"]
                if len(weight_map) == 0:
                    raise ValueError(f"Empty weight_map in {idx_path}")
                expected_map = {}
                seen_shards: list[Path] = []
                seen_set: set[Path] = set()
                for tname, rel_shard in weight_map.items():
                    _validate_str(tname, "weight_map key")
                    _validate_str(rel_shard, f"weight_map[{tname}]")
                    rel_p = Path(rel_shard)
                    if rel_p.is_absolute() or ".." in rel_p.parts:
                        raise ValueError(f"Path traversal rejected in weight_map: {rel_shard!r}")
                    cand = _resolve_trusted_shard_path(self.root_path, self.root_path / rel_p, "weight_map")
                    if not cand.is_file():
                        raise FileNotFoundError(f"Missing shard referenced in index: {cand}")
                    expected_map[tname] = cand
                    if cand not in seen_set:
                        seen_set.add(cand)
                        seen_shards.append(cand)
                shard_files = seen_shards
            elif single_path.is_file():
                shard_files = [_resolve_trusted_shard_path(self.root_path, single_path, "single-file checkpoint")]
            else:
                raise FileNotFoundError(
                    f"No model.safetensors or model.safetensors.index.json found in {self.root_path}"
                )
        else:
            raise FileNotFoundError(f"Checkpoint path not found: {self.root_path}")

        self.shard_paths = shard_files
        for sp in shard_files:
            shard_entries, _, _ = parse_safetensors_header_v80(
                sp, max_header_bytes=max_header_bytes, pread_fn=pread_fn
            )
            for tname, meta in shard_entries.items():
                if tname in self.entries:
                    raise ValueError(f"Duplicate tensor {tname!r} across shards")
                self.entries[tname] = meta
                self.total_weight_bytes += meta.nbytes

        if expected_map is not None:
            for tname, exp_shard in expected_map.items():
                if tname not in self.entries:
                    raise ValueError(f"Tensor {tname!r} in weight_map missing from shard {exp_shard}")
                if self.entries[tname].shard_path != exp_shard:
                    raise ValueError(
                        f"Tensor {tname!r} shard mismatch: index={exp_shard}, actual={self.entries[tname].shard_path}"
                    )
            extra_tensors = set(self.entries.keys()) - set(expected_map.keys())
            if extra_tensors:
                raise ValueError(
                    f"Shard(s) contain extra tensors omitted from weight_map: {sorted(extra_tensors)[:5]}"
                )

    def __enter__(self) -> LazySafetensorsReaderV80:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        self.cache.clear()

    def _get_fd(self, shard_path: Path) -> int:
        fd = self._fds.get(shard_path)
        if fd is None:
            fd = os.open(shard_path, os.O_RDONLY)
            self._fds[shard_path] = fd
        return fd

    def has_tensor(self, name: str) -> bool:
        return name in self.entries

    def meta(self, name: str) -> TensorEntryMetaV80:
        if name not in self.entries:
            raise KeyError(f"Tensor {name!r} not found in checkpoint {self.root_path}")
        return self.entries[name]

    def reset_io_counters(self) -> None:
        self.bytes_read_ssd = 0
        self.bytes_served_cache = 0
        self.preadv_calls = 0

    def read_tensor_into_buffer(
        self,
        name: str,
        staging_u8: Tensor,
        *,
        allow_cache: bool = True,
    ) -> Tensor:
        """Stream a full single tensor into caller-owned contiguous CPU uint8 staging buffer."""
        m = self.meta(name)
        nbytes = m.nbytes
        if nbytes > staging_u8.numel():
            raise ValueError(f"Tensor {name!r} ({nbytes} B) exceeds staging buffer ({staging_u8.numel()} B)")
        mv = _tensor_byte_memoryview(staging_u8, nbytes)
        cache_key = (name, "full")
        if allow_cache and self.cache.max_bytes > 0:
            cached = self.cache.get(cache_key)
            if cached is not None:
                mv[:] = cached
                self.bytes_served_cache += nbytes
                return staging_u8[:nbytes].view(m.torch_dtype).view(m.shape)

        fd = self._get_fd(m.shard_path)
        file_off = m.data_base_offset + m.start_offset
        if nbytes > 0:
            cnt = [0]
            _preadv_exact(fd, [mv], file_off, preadv_fn=self._preadv_fn, call_counter=cnt)
            self.preadv_calls += cnt[0]
            self.bytes_read_ssd += nbytes
            if allow_cache and self.cache.max_bytes > 0:
                self.cache.put_from_view(cache_key, mv)
        return staging_u8[:nbytes].view(m.torch_dtype).view(m.shape)

    def read_slice_2d_into_buffer(
        self,
        name: str,
        row_start: int,
        num_rows: int,
        col_start: int,
        num_cols: int,
        staging_u8: Tensor,
        *,
        allow_cache: bool = True,
    ) -> Tensor:
        """Stream exact 2D rectangular slice ``[row_start:row_start+num_rows, col_start:col_start+num_cols]``."""
        m = self.meta(name)
        if len(m.shape) != 2:
            raise ValueError(f"read_slice_2d requires 2D tensor, got {name!r} shape={m.shape}")
        rows, cols = m.shape
        r0 = _validate_int(row_start, "row_start", min_val=0, max_val=rows)
        nr = _validate_int(num_rows, "num_rows", min_val=0, max_val=rows - r0)
        c0 = _validate_int(col_start, "col_start", min_val=0, max_val=cols)
        nc = _validate_int(num_cols, "num_cols", min_val=0, max_val=cols - c0)
        eb = m.elem_bytes
        slice_bytes = nr * nc * eb
        if slice_bytes > staging_u8.numel():
            raise ValueError(
                f"2D slice of {name!r} ({slice_bytes} B) exceeds staging buffer ({staging_u8.numel()} B)"
            )
        mv = _tensor_byte_memoryview(staging_u8, slice_bytes)
        cache_key = (name, "2d", r0, nr, c0, nc)
        if allow_cache and self.cache.max_bytes > 0:
            cached = self.cache.get(cache_key)
            if cached is not None:
                mv[:] = cached
                self.bytes_served_cache += slice_bytes
                return staging_u8[:slice_bytes].view(m.torch_dtype).view((nr, nc))

        if slice_bytes > 0:
            fd = self._get_fd(m.shard_path)
            base_off = m.data_base_offset + m.start_offset
            row_stride = cols * eb
            cnt = [0]
            if c0 == 0 and nc == cols:
                off = base_off + r0 * row_stride
                _preadv_exact(fd, [mv], off, preadv_fn=self._preadv_fn, call_counter=cnt)
            else:
                col_bytes = nc * eb
                col_off = c0 * eb
                for r_idx in range(nr):
                    dst_mv = mv[r_idx * col_bytes : (r_idx + 1) * col_bytes]
                    off = base_off + (r0 + r_idx) * row_stride + col_off
                    _preadv_exact(fd, [dst_mv], off, preadv_fn=self._preadv_fn, call_counter=cnt)
            self.preadv_calls += cnt[0]
            self.bytes_read_ssd += slice_bytes
            if allow_cache and self.cache.max_bytes > 0:
                self.cache.put_from_view(cache_key, mv)
        return staging_u8[:slice_bytes].view(m.torch_dtype).view((nr, nc))

    def read_slice_1d_into_buffer(
        self,
        name: str,
        start: int,
        length: int,
        staging_u8: Tensor,
        *,
        allow_cache: bool = True,
    ) -> Tensor:
        """Stream exact 1D slice ``[start:start+length]`` directly into pinned staging view."""
        m = self.meta(name)
        if len(m.shape) != 1:
            raise ValueError(f"read_slice_1d requires 1D tensor, got {name!r} shape={m.shape}")
        n_total = m.shape[0]
        s0 = _validate_int(start, "start", min_val=0, max_val=n_total)
        ln = _validate_int(length, "length", min_val=0, max_val=n_total - s0)
        eb = m.elem_bytes
        slice_bytes = ln * eb
        if slice_bytes > staging_u8.numel():
            raise ValueError(
                f"1D slice of {name!r} ({slice_bytes} B) exceeds staging buffer ({staging_u8.numel()} B)"
            )
        mv = _tensor_byte_memoryview(staging_u8, slice_bytes)
        cache_key = (name, "1d", s0, ln)
        if allow_cache and self.cache.max_bytes > 0:
            cached = self.cache.get(cache_key)
            if cached is not None:
                mv[:] = cached
                self.bytes_served_cache += slice_bytes
                return staging_u8[:slice_bytes].view(m.torch_dtype).view((ln,))
        if slice_bytes > 0:
            fd = self._get_fd(m.shard_path)
            off = m.data_base_offset + m.start_offset + s0 * eb
            cnt = [0]
            _preadv_exact(fd, [mv], off, preadv_fn=self._preadv_fn, call_counter=cnt)
            self.preadv_calls += cnt[0]
            self.bytes_read_ssd += slice_bytes
            if allow_cache and self.cache.max_bytes > 0:
                self.cache.put_from_view(cache_key, mv)
        return staging_u8[:slice_bytes].view(m.torch_dtype).view((ln,))

    def read_slice_3d_first_dim_into_buffer(
        self,
        name: str,
        e_start: int,
        num_e: int,
        staging_u8: Tensor,
        *,
        allow_cache: bool = True,
    ) -> Tensor:
        """Stream exact contiguous leading-dimension slice ``[e_start:e_start+num_e, :, :]`` (MoE experts)."""
        m = self.meta(name)
        if len(m.shape) != 3:
            raise ValueError(f"read_slice_3d requires 3D tensor, got {name!r} shape={m.shape}")
        e_total, d1, d2 = m.shape
        e0 = _validate_int(e_start, "e_start", min_val=0, max_val=e_total)
        ne = _validate_int(num_e, "num_e", min_val=0, max_val=e_total - e0)
        eb = m.elem_bytes
        expert_bytes = d1 * d2 * eb
        slice_bytes = ne * expert_bytes
        if slice_bytes > staging_u8.numel():
            raise ValueError(
                f"3D slice of {name!r} ({slice_bytes} B) exceeds staging buffer ({staging_u8.numel()} B)"
            )
        mv = _tensor_byte_memoryview(staging_u8, slice_bytes)
        cache_key = (name, "3d", e0, ne)
        if allow_cache and self.cache.max_bytes > 0:
            cached = self.cache.get(cache_key)
            if cached is not None:
                mv[:] = cached
                self.bytes_served_cache += slice_bytes
                return staging_u8[:slice_bytes].view(m.torch_dtype).view((ne, d1, d2))
        if slice_bytes > 0:
            fd = self._get_fd(m.shard_path)
            off = m.data_base_offset + m.start_offset + e0 * expert_bytes
            cnt = [0]
            _preadv_exact(fd, [mv], off, preadv_fn=self._preadv_fn, call_counter=cnt)
            self.preadv_calls += cnt[0]
            self.bytes_read_ssd += slice_bytes
            if allow_cache and self.cache.max_bytes > 0:
                self.cache.put_from_view(cache_key, mv)
        return staging_u8[:slice_bytes].view(m.torch_dtype).view((ne, d1, d2))
