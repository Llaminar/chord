# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Direct 1x-write streaming multi-shard ``safetensors`` writer using POSIX ``pwritev``."""

from __future__ import annotations

import bisect
import json
import math
import os
import struct
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.ooc_streaming.ledger import (
    FLOAT_SAFETENSORS_DTYPES,
    GIB,
    MIB,
    SAFETENSORS_DTYPE_INFO,
    SCHEMA_VERSION_V80,
    TORCH_TO_SAFETENSORS_DTYPE,
    _validate_int,
    _validate_str,
)
from chord_v80.ooc_streaming.safetensors_io import (
    TensorEntryMetaV80,
    _preadv_exact,
    _pwritev_exact,
    _tensor_byte_memoryview,
)


class StreamingSafetensorsWriterV80:
    """Direct 1x-write streaming multi-shard safetensors writer using POSIX ``pwritev``.

    Enforces exact non-overlapping byte-interval coverage for every declared tensor, validates
    string metadata, rejects ``__metadata__`` tensor names, supports 0-D scalars, enforces
    ``max_disk_bytes`` before writing, and verifies full floating-point finiteness.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        max_shard_bytes: int = 4 * GIB,
        max_disk_bytes: int | None = None,
        metadata: Mapping[str, str] | None = None,
        pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = _validate_int(max_shard_bytes, "max_shard_bytes", min_val=1)
        self.max_disk_bytes: int | None = (
            _validate_int(max_disk_bytes, "max_disk_bytes", min_val=1) if max_disk_bytes is not None else None
        )
        self.metadata: dict[str, str] = {}
        if metadata is not None:
            for mk, mv in metadata.items():
                if not isinstance(mk, str) or not isinstance(mv, str):
                    raise ValueError(f"Safetensors __metadata__ entries must be str->str, got {mk!r}: {mv!r}")
                self.metadata[mk] = mv
        self._pwritev_fn = pwritev_fn
        self._entries: dict[str, TensorEntryMetaV80] = {}
        self._fds: dict[Path, int] = {}
        self._created_files: list[Path] = []
        self._written_intervals: dict[str, list[tuple[int, int]]] = {}
        self._unaligned_float_tensors: set[str] = set()
        self.weight_map: dict[str, str] = {}
        self.shard_files: list[str] = []
        self.bytes_written_payload: int = 0
        self.bytes_written_headers: int = 0
        self.pwritev_calls: int = 0
        self._planned: bool = False
        self._finalized: bool = False

    def prepare_planned_shards(
        self,
        tensor_specs: Sequence[tuple[str, torch.dtype, tuple[int, ...]]],
    ) -> None:
        """Partition declared output tensors into shards, pre-check disk cap, & pre-write headers."""
        if self._planned:
            raise RuntimeError("prepare_planned_shards already called")
        if len(tensor_specs) == 0:
            raise ValueError("tensor_specs must be non-empty")

        seen: set[str] = set()
        shards: list[list[tuple[str, str, torch.dtype, int, tuple[int, ...], int]]] = []
        cur_shard: list[tuple[str, str, torch.dtype, int, tuple[int, ...], int]] = []
        cur_bytes = 0

        for name, dt, shape in tensor_specs:
            _validate_str(name, "tensor name")
            if name == "__metadata__":
                raise ValueError("Tensor name '__metadata__' is reserved in safetensors format")
            if name in seen:
                raise ValueError(f"Duplicate output tensor spec: {name!r}")
            seen.add(name)
            if dt not in TORCH_TO_SAFETENSORS_DTYPE:
                raise ValueError(f"Unsupported output dtype {dt!r} for {name!r}")
            dt_str = TORCH_TO_SAFETENSORS_DTYPE[dt]
            eb = SAFETENSORS_DTYPE_INFO[dt_str][1]
            clean_shape = tuple(_validate_int(d, f"{name}.shape", min_val=0) for d in shape)
            nbytes = (math.prod(clean_shape) if len(clean_shape) > 0 else 1) * eb
            if cur_shard and (cur_bytes + nbytes > self.max_shard_bytes):
                shards.append(cur_shard)
                cur_shard = []
                cur_bytes = 0
            cur_shard.append((name, dt_str, dt, eb, clean_shape, nbytes))
            cur_bytes += nbytes
        if cur_shard:
            shards.append(cur_shard)

        n_shards = len(shards)
        planned_shard_blobs: list[
            tuple[str, bytes, bytes, int, list[tuple[str, str, torch.dtype, int, tuple[int, ...], int]]]
        ] = []
        total_disk_needed = 0
        for s_idx, shard_items in enumerate(shards):
            fname = (
                "model.safetensors"
                if n_shards == 1
                else f"model-{s_idx + 1:05d}-of-{n_shards:05d}.safetensors"
            )
            hdr: dict[str, Any] = {}
            if self.metadata:
                hdr["__metadata__"] = dict(self.metadata)
            cursor = 0
            for name, dt_str, _, _, clean_shape, nbytes in shard_items:
                hdr[name] = {
                    "dtype": dt_str,
                    "shape": list(clean_shape),
                    "data_offsets": [cursor, cursor + nbytes],
                }
                cursor += nbytes
            hdr_bytes = json.dumps(hdr, separators=(",", ":"), allow_nan=False).encode("utf-8")
            prefix = struct.pack("<Q", len(hdr_bytes))
            total_disk_needed += 8 + len(hdr_bytes) + cursor
            planned_shard_blobs.append((fname, prefix, hdr_bytes, cursor, shard_items))

        if self.max_disk_bytes is not None and total_disk_needed > self.max_disk_bytes:
            raise OSError(
                f"Planned safetensors output ({total_disk_needed} B) exceeds max_disk_bytes={self.max_disk_bytes} B"
            )

        for fname, prefix, hdr_bytes, payload_len, shard_items in planned_shard_blobs:
            shard_path = self.output_dir / fname
            self.shard_files.append(fname)
            data_base = 8 + len(hdr_bytes)

            fd = os.open(shard_path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
            self._fds[shard_path] = fd
            self._created_files.append(shard_path)
            w_cnt = [0]
            _pwritev_exact(fd, [prefix, hdr_bytes], 0, pwritev_fn=self._pwritev_fn, call_counter=w_cnt)
            self.pwritev_calls += w_cnt[0]
            self.bytes_written_headers += data_base
            os.ftruncate(fd, data_base + payload_len)

            cursor = 0
            for name, dt_str, dt, eb, clean_shape, nbytes in shard_items:
                self._entries[name] = TensorEntryMetaV80(
                    name=name,
                    shard_path=shard_path,
                    dtype_str=dt_str,
                    torch_dtype=dt,
                    elem_bytes=eb,
                    shape=clean_shape,
                    data_base_offset=data_base,
                    start_offset=cursor,
                    end_offset=cursor + nbytes,
                )
                self._written_intervals[name] = []
                self.weight_map[name] = fname
                cursor += nbytes

        self._planned = True

    def _record_interval(self, name: str, off_in: int, end_in: int) -> None:
        """O(log N) overlap check + contiguous interval coalescing (keeps list size O(1) for sequential writes)."""
        ivs = self._written_intervals[name]
        idx = bisect.bisect_left(ivs, (off_in, end_in))
        if idx > 0 and ivs[idx - 1][1] > off_in:
            prev_s, prev_e = ivs[idx - 1]
            raise ValueError(f"Overlapping write for {name!r}: [{off_in},{end_in}) overlaps [{prev_s},{prev_e})")
        if idx < len(ivs) and ivs[idx][0] < end_in:
            nxt_s, nxt_e = ivs[idx]
            raise ValueError(f"Overlapping write for {name!r}: [{off_in},{end_in}) overlaps [{nxt_s},{nxt_e})")
        merge_prev = idx > 0 and ivs[idx - 1][1] == off_in
        merge_next = idx < len(ivs) and ivs[idx][0] == end_in
        if merge_prev and merge_next:
            ivs[idx - 1] = (ivs[idx - 1][0], ivs[idx][1])
            del ivs[idx]
        elif merge_prev:
            ivs[idx - 1] = (ivs[idx - 1][0], end_in)
        elif merge_next:
            ivs[idx] = (off_in, ivs[idx][1])
        else:
            ivs.insert(idx, (off_in, end_in))

    def write_tensor_bytes_from_staging(
        self,
        name: str,
        staging_u8: Tensor,
        n_bytes: int,
        *,
        byte_offset_in_tensor: int = 0,
        prevalidated_finite: bool = False,
    ) -> None:
        """Stream raw tensor (or contiguous tile) bytes directly to SSD via looping ``os.pwritev``."""
        if not self._planned or self._finalized:
            raise RuntimeError("Writer must be prepared and not yet finalized")
        if name not in self._entries:
            raise KeyError(f"Undeclared output tensor {name!r}")
        m = self._entries[name]
        off_in = _validate_int(byte_offset_in_tensor, "byte_offset_in_tensor", min_val=0)
        nb = _validate_int(n_bytes, "n_bytes", min_val=0)
        if off_in + nb > m.nbytes:
            raise ValueError(f"Write out of bounds for {name!r}: {off_in}+{nb} > {m.nbytes}")
        if nb > 0:
            if m.dtype_str in FLOAT_SAFETENSORS_DTYPES and not prevalidated_finite:
                if (off_in % m.elem_bytes == 0) and (nb % m.elem_bytes == 0):
                    t_view = staging_u8[:nb].view(m.torch_dtype)
                    lo_v = float(t_view.amin().item())
                    hi_v = float(t_view.amax().item())
                    if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
                        raise ValueError(
                            f"Non-finite floating-point value detected while writing tensor {name!r} (B10)"
                        )
                else:
                    self._unaligned_float_tensors.add(name)
            end_in = off_in + nb
            self._record_interval(name, off_in, end_in)
            mv = _tensor_byte_memoryview(staging_u8, nb)
            fd = self._fds[m.shard_path]
            file_off = m.data_base_offset + m.start_offset + off_in
            w_cnt = [0]
            _pwritev_exact(fd, [mv], file_off, pwritev_fn=self._pwritev_fn, call_counter=w_cnt)
            self.pwritev_calls += w_cnt[0]
            self.bytes_written_payload += nb

    def write_strided_2d_tile_from_staging(
        self,
        name: str,
        staging_u8: Tensor,
        *,
        rows: int,
        cols: int,
        col_start: int,
        total_cols: int,
        prevalidated_finite: bool = False,
    ) -> None:
        """Stream a 2D column-slab ``[rows, cols]`` at ``col_start`` in one batched D2H staging buffer."""
        if not self._planned or self._finalized:
            raise RuntimeError("Writer must be prepared and not yet finalized")
        if name not in self._entries:
            raise KeyError(f"Undeclared output tensor {name!r}")
        m = self._entries[name]
        eb = m.elem_bytes
        total_bytes = rows * cols * eb
        if col_start == 0 and cols == total_cols:
            self.write_tensor_bytes_from_staging(
                name, staging_u8, total_bytes, byte_offset_in_tensor=0, prevalidated_finite=prevalidated_finite
            )
            return
        if total_bytes == 0:
            return
        if col_start < 0 or col_start + cols > total_cols or rows * total_cols * eb > m.nbytes:
            raise ValueError(f"Strided 2D tile out of bounds for {name!r}")
        if m.dtype_str in FLOAT_SAFETENSORS_DTYPES and not prevalidated_finite:
            t_view = staging_u8[:total_bytes].view(m.torch_dtype)
            if not (math.isfinite(float(t_view.amin().item())) and math.isfinite(float(t_view.amax().item()))):
                raise ValueError(f"Non-finite floating-point value detected while writing tensor {name!r} (B10)")
        mv_all = _tensor_byte_memoryview(staging_u8, total_bytes)
        fd = self._fds[m.shard_path]
        base_file_off = m.data_base_offset + m.start_offset
        row_bytes = cols * eb
        row_stride = total_cols * eb
        col_off = col_start * eb
        w_cnt = [0]
        for r_i in range(rows):
            off_in = r_i * row_stride + col_off
            self._record_interval(name, off_in, off_in + row_bytes)
            src_mv = mv_all[r_i * row_bytes : (r_i + 1) * row_bytes]
            _pwritev_exact(fd, [src_mv], base_file_off + off_in, pwritev_fn=self._pwritev_fn, call_counter=w_cnt)
        self.pwritev_calls += w_cnt[0]
        self.bytes_written_payload += total_bytes

    def write_tensor_from_cpu_tensor(
        self,
        name: str,
        tensor: Tensor,
        staging_u8: Tensor,
        *,
        byte_offset_in_tensor: int = 0,
    ) -> None:
        """Copy contiguous CPU tensor payload (incl. 0-D scalars) into staging view and ``pwritev``."""
        if tensor.device.type != "cpu":
            raise ValueError("write_tensor_from_cpu_tensor expects a CPU staging tensor")
        t_contig = tensor.contiguous()
        raw_u8 = t_contig.reshape(-1).view(torch.uint8)
        total = raw_u8.numel()
        cap = staging_u8.numel()
        if cap <= 0:
            raise ValueError("staging_u8 must be non-empty")
        eb = t_contig.element_size()
        step_cap = (cap // eb) * eb if cap >= eb else cap
        pos = 0
        while pos < total:
            chunk = min(step_cap, total - pos)
            staging_u8[:chunk].copy_(raw_u8[pos : pos + chunk])
            self.write_tensor_bytes_from_staging(
                name,
                staging_u8,
                chunk,
                byte_offset_in_tensor=byte_offset_in_tensor + pos,
            )
            pos += chunk

    def finalize(self, *, write_index_always: bool = True) -> dict[str, Any]:
        """Verify 100% exact contiguous byte-interval coverage & full float finiteness."""
        if self._finalized:
            raise RuntimeError("Writer already finalized")
        if not self._planned:
            raise RuntimeError("Writer was never prepared")
        for name, m in self._entries.items():
            ivs = sorted(self._written_intervals[name])
            cursor = 0
            for s_off, e_off in ivs:
                if s_off != cursor:
                    raise RuntimeError(
                        f"Incomplete/non-contiguous write coverage for {name!r}: "
                        f"expected offset {cursor}, got [{s_off},{e_off})"
                    )
                cursor = e_off
            if cursor != m.nbytes:
                raise RuntimeError(f"Incomplete write coverage for {name!r}: covered {cursor}/{m.nbytes} bytes")
        if self._unaligned_float_tensors:
            scan_buf = torch.empty((4096,), dtype=torch.uint8)
            for name in sorted(self._unaligned_float_tensors):
                m = self._entries[name]
                fd = self._fds[m.shard_path]
                eb = m.elem_bytes
                step_b = (4096 // eb) * eb
                pos = 0
                while pos < m.nbytes:
                    nb = min(step_b, m.nbytes - pos)
                    mv = _tensor_byte_memoryview(scan_buf, nb)
                    _preadv_exact(fd, [mv], m.data_base_offset + m.start_offset + pos)
                    tv = scan_buf[:nb].view(m.torch_dtype)
                    if not (math.isfinite(float(tv.amin().item())) and math.isfinite(float(tv.amax().item()))):
                        raise ValueError(
                            f"Non-finite floating-point value detected in unaligned-written tensor {name!r} (B10)"
                        )
                    pos += nb
            self._unaligned_float_tensors.clear()
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        self._finalized = True

        index_path: Path | None = None
        if len(self.shard_files) > 1 or write_index_always:
            index_obj = {
                "metadata": {
                    "total_size": self.bytes_written_payload,
                    "schema_version": SCHEMA_VERSION_V80,
                },
                "weight_map": self.weight_map,
            }
            index_path = self.output_dir / "model.safetensors.index.json"
            index_path.write_text(
                json.dumps(index_obj, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        return {
            "output_dir": str(self.output_dir),
            "shard_files": list(self.shard_files),
            "index_path": str(index_path) if index_path is not None else None,
            "bytes_written_payload": self.bytes_written_payload,
            "bytes_written_headers": self.bytes_written_headers,
            "pwritev_calls": self.pwritev_calls,
        }

    def close_abort(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        for fpath in self._created_files:
            try:
                if fpath.exists():
                    fpath.unlink()
            except OSError:
                pass
        self._created_files.clear()


def write_checkpoint_safetensors_v80(
    output_dir: str | Path,
    tensors: Mapping[str, Tensor],
    *,
    max_shard_bytes: int = 4 * GIB,
    metadata: Mapping[str, str] | None = None,
    pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
) -> dict[str, Any]:
    """Convenience multi-shard safetensors writer using ``StreamingSafetensorsWriterV80``."""
    specs = [(k, v.dtype, tuple(v.shape)) for k, v in tensors.items()]
    writer = StreamingSafetensorsWriterV80(
        output_dir, max_shard_bytes=max_shard_bytes, metadata=metadata, pwritev_fn=pwritev_fn
    )
    max_tb = max(v.numel() * v.element_size() for v in tensors.values())
    staging = torch.empty((min(4 * MIB, max(4096, max_tb)),), dtype=torch.uint8)
    try:
        writer.prepare_planned_shards(specs)
        for name, t in tensors.items():
            writer.write_tensor_from_cpu_tensor(name, t.detach().cpu(), staging)
        return writer.finalize()
    except Exception:
        writer.close_abort()
        raise
