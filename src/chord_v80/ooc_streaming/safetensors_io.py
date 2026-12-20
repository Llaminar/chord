# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Low-level exact POSIX ``preadv``/``pwritev``, strict safetensors header parser, and host weight cache."""

from __future__ import annotations

import ctypes
import math
import os
import struct
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor

from chord_v80.hub.json_strict import loads_strict_rfc8259
from chord_v80.ooc_streaming.ledger import (
    DEFAULT_MAX_HEADER_BYTES,
    SAFETENSORS_DTYPE_INFO,
    _validate_int,
)


def _pread_exact(
    fd: int,
    n_bytes: int,
    offset: int,
    pread_fn: Callable[[int, int, int], bytes] = os.pread,
) -> bytes:
    if n_bytes == 0:
        return b""
    chunks: list[bytes] = []
    remaining = n_bytes
    cur_off = offset
    while remaining > 0:
        chunk = pread_fn(fd, remaining, cur_off)
        if not chunk:
            raise EOFError(f"Unexpected EOF during pread at offset={cur_off}, remaining={remaining}")
        chunks.append(chunk)
        n = len(chunk)
        remaining -= n
        cur_off += n
    return b"".join(chunks) if len(chunks) > 1 else chunks[0]


def _preadv_exact(
    fd: int,
    buffers: Sequence[memoryview],
    offset: int,
    preadv_fn: Callable[[int, Sequence[Any], int], int] = os.preadv,
    call_counter: list[int] | None = None,
) -> int:
    """Looping POSIX preadv handling arbitrary short reads and counting actual syscalls."""
    active: list[memoryview] = [mv for mv in buffers if len(mv) > 0]
    total_expected = sum(len(mv) for mv in active)
    if total_expected == 0:
        return 0
    cur_off = offset
    total_read = 0
    idx = 0
    cur_pos = 0
    while idx < len(active):
        iovs: list[memoryview] = []
        if cur_pos > 0:
            iovs.append(active[idx][cur_pos:])
            iovs.extend(active[idx + 1 :])
        else:
            iovs.extend(active[idx:])
        n = preadv_fn(fd, iovs, cur_off)
        if call_counter is not None:
            call_counter[0] += 1
        if n <= 0:
            raise EOFError(
                f"Unexpected EOF during preadv at offset={cur_off} (read {total_read}/{total_expected} bytes)"
            )
        total_read += n
        cur_off += n
        rem = n
        while rem > 0 and idx < len(active):
            avail = len(active[idx]) - cur_pos
            if rem < avail:
                cur_pos += rem
                rem = 0
            else:
                rem -= avail
                idx += 1
                cur_pos = 0
    return total_read


def _pwritev_exact(
    fd: int,
    buffers: Sequence[memoryview | bytes],
    offset: int,
    pwritev_fn: Callable[[int, Sequence[Any], int], int] = os.pwritev,
    call_counter: list[int] | None = None,
) -> int:
    """Looping POSIX pwritev handling arbitrary short writes and counting actual syscalls."""
    active: list[memoryview] = [
        (b if isinstance(b, memoryview) else memoryview(b)) for b in buffers if len(b) > 0
    ]
    total_expected = sum(len(mv) for mv in active)
    if total_expected == 0:
        return 0
    cur_off = offset
    total_written = 0
    idx = 0
    cur_pos = 0
    while idx < len(active):
        iovs: list[memoryview] = []
        if cur_pos > 0:
            iovs.append(active[idx][cur_pos:])
            iovs.extend(active[idx + 1 :])
        else:
            iovs.extend(active[idx:])
        n = pwritev_fn(fd, iovs, cur_off)
        if call_counter is not None:
            call_counter[0] += 1
        if n <= 0:
            raise OSError(
                f"Short/zero write during pwritev at offset={cur_off} (wrote {total_written}/{total_expected} bytes)"
            )
        total_written += n
        cur_off += n
        rem = n
        while rem > 0 and idx < len(active):
            avail = len(active[idx]) - cur_pos
            if rem < avail:
                cur_pos += rem
                rem = 0
            else:
                rem -= avail
                idx += 1
                cur_pos = 0
    return total_written


def _tensor_byte_memoryview(buf: Tensor, n_bytes: int) -> memoryview:
    """Zero-copy writable byte memoryview into a contiguous CPU uint8 tensor (pinned or pageable)."""
    if buf.device.type != "cpu" or buf.dtype != torch.uint8 or not buf.is_contiguous():
        raise ValueError("Staging buffer must be a contiguous CPU uint8 tensor")
    if n_bytes < 0 or n_bytes > buf.numel():
        raise ValueError(f"Requested {n_bytes} bytes exceeds staging buffer capacity {buf.numel()}")
    if n_bytes == 0:
        return memoryview(bytearray(0))
    arr_t = ctypes.c_ubyte * n_bytes
    return memoryview(arr_t.from_address(buf.data_ptr())).cast("B")


@dataclass(frozen=True)
class TensorEntryMetaV80:
    name: str
    shard_path: Path
    dtype_str: str
    torch_dtype: torch.dtype
    elem_bytes: int
    shape: tuple[int, ...]
    data_base_offset: int
    start_offset: int
    end_offset: int

    @property
    def nbytes(self) -> int:
        return self.end_offset - self.start_offset

    @property
    def numel(self) -> int:
        return math.prod(self.shape) if len(self.shape) > 0 else 1


def parse_safetensors_header_v80(
    shard_path: Path,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    pread_fn: Callable[[int, int, int], bytes] = os.pread,
) -> tuple[dict[str, TensorEntryMetaV80], dict[str, str], int]:
    """Fail-closed safetensors header parser: unique keys, exact contiguous layout, zero gaps/overlaps."""
    max_hdr = _validate_int(max_header_bytes, "max_header_bytes", min_val=2)
    path = Path(shard_path)
    if not path.is_file():
        raise FileNotFoundError(f"Safetensors shard not found: {path}")
    file_size = path.stat().st_size
    if file_size < 8:
        raise ValueError(f"Safetensors shard truncated (< 8 bytes): {path}")

    fd = os.open(path, os.O_RDONLY)
    try:
        hdr_len_raw = _pread_exact(fd, 8, 0, pread_fn=pread_fn)
        (header_len,) = struct.unpack("<Q", hdr_len_raw)
        if header_len == 0:
            raise ValueError(f"Safetensors header length is 0: {path}")
        if header_len > max_hdr:
            raise ValueError(f"Safetensors header length {header_len} exceeds max_header_bytes={max_hdr}: {path}")
        data_base = 8 + header_len
        if data_base > file_size:
            raise ValueError(f"Safetensors header extends past EOF ({data_base} > {file_size}): {path}")
        hdr_bytes = _pread_exact(fd, header_len, 8, pread_fn=pread_fn)
    finally:
        os.close(fd)

    try:
        hdr_obj = loads_strict_rfc8259(hdr_bytes)
    except Exception as exc:
        raise ValueError(f"Invalid safetensors JSON header in {path}: {exc}") from exc

    if not isinstance(hdr_obj, dict):
        raise ValueError(f"Safetensors header must be JSON object: {path}")

    metadata: dict[str, str] = {}
    if "__metadata__" in hdr_obj:
        raw_meta = hdr_obj.pop("__metadata__")
        if not isinstance(raw_meta, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()
        ):
            raise ValueError(f"Safetensors __metadata__ must be dict[str, str]: {path}")
        metadata = dict(raw_meta)

    data_size = file_size - data_base
    entries: dict[str, TensorEntryMetaV80] = {}
    intervals: list[tuple[int, int, str]] = []

    for name, spec in hdr_obj.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid tensor name in {path}: {name!r}")
        if not isinstance(spec, dict):
            raise ValueError(f"Tensor entry {name!r} must be JSON object in {path}")
        dtype_str = spec.get("dtype")
        if not isinstance(dtype_str, str) or dtype_str not in SAFETENSORS_DTYPE_INFO:
            raise ValueError(f"Unsupported safetensors dtype {dtype_str!r} for {name!r} in {path}")
        torch_dt, elem_b = SAFETENSORS_DTYPE_INFO[dtype_str]

        raw_shape = spec.get("shape")
        if not isinstance(raw_shape, list):
            raise ValueError(f"Tensor {name!r} shape must be list in {path}")
        shape = tuple(_validate_int(dim, f"{name}.shape", min_val=0) for dim in raw_shape)

        raw_off = spec.get("data_offsets")
        if not isinstance(raw_off, list) or len(raw_off) != 2:
            raise ValueError(f"Tensor {name!r} data_offsets must be [start, end] in {path}")
        start_off = _validate_int(raw_off[0], f"{name}.data_offsets[0]", min_val=0)
        end_off = _validate_int(raw_off[1], f"{name}.data_offsets[1]", min_val=start_off)
        if end_off > data_size:
            raise ValueError(f"Tensor {name!r} end offset {end_off} > data_size {data_size} in {path}")
        expected_bytes = (math.prod(shape) if len(shape) > 0 else 1) * elem_b
        if end_off - start_off != expected_bytes:
            raise ValueError(
                f"Tensor {name!r} byte length {end_off - start_off} != expected {expected_bytes} "
                f"(shape={shape}, dtype={dtype_str}) in {path}"
            )
        entries[name] = TensorEntryMetaV80(
            name=name,
            shard_path=path,
            dtype_str=dtype_str,
            torch_dtype=torch_dt,
            elem_bytes=elem_b,
            shape=shape,
            data_base_offset=data_base,
            start_offset=start_off,
            end_offset=end_off,
        )
        intervals.append((start_off, end_off, name))

    intervals.sort(key=lambda t: (t[0], t[1]))
    cursor = 0
    for s_off, e_off, name in intervals:
        if s_off < cursor:
            raise ValueError(f"Overlapping data_offsets for tensor {name!r} ({s_off} < {cursor}) in {path}")
        if s_off > cursor:
            raise ValueError(f"Unindexed gap before tensor {name!r} ({cursor}..{s_off}) in {path}")
        cursor = e_off
    if cursor != data_size:
        raise ValueError(f"Unindexed trailing bytes in {path}: covered={cursor}, data_size={data_size}")

    return entries, metadata, file_size


class HostWeightCacheV80:
    """Strictly byte-capped host-RAM cache with sequential-scan retention (OOC03/OOC05)."""

    def __init__(self, max_bytes: int, *, policy: Literal["sequential_mru", "lru"] = "sequential_mru") -> None:
        self.max_bytes: int = _validate_int(max_bytes, "max_bytes", min_val=0)
        if policy not in ("sequential_mru", "lru"):
            raise ValueError(f"Unsupported cache policy {policy!r}")
        self.policy = policy
        self._store: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._used_bytes: int = 0
        self._frozen: bool = False
        self.hits: int = 0
        self.misses: int = 0
        self.hit_bytes: int = 0
        self.miss_bytes: int = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def freeze(self) -> None:
        """Freeze retained entries before Pass 2+ so repeated sequential scans never thrash."""
        self._frozen = True

    def unfreeze(self) -> None:
        self._frozen = False

    def get(self, key: tuple[Any, ...]) -> bytes | None:
        if self.max_bytes == 0:
            self.misses += 1
            return None
        val = self._store.get(key)
        if val is not None:
            if self.policy == "lru":
                self._store.move_to_end(key)
            self.hits += 1
            self.hit_bytes += len(val)
            return val
        self.misses += 1
        return None

    def put(self, key: tuple[Any, ...], payload: bytes) -> None:
        self.put_from_view(key, memoryview(payload))

    def put_from_view(self, key: tuple[Any, ...], mv: memoryview) -> bool:
        """Evict/check BEFORE materializing bytes so temporary peak never exceeds max_bytes."""
        n = len(mv)
        self.miss_bytes += n
        if self.max_bytes == 0 or n > self.max_bytes or self._frozen:
            return False
        if key in self._store:
            old = self._store.pop(key)
            self._used_bytes -= len(old)
        if self.policy == "sequential_mru":
            if self._used_bytes + n <= self.max_bytes:
                self._store[key] = bytes(mv)
                self._used_bytes += n
                return True
            evict_keys: list[tuple[Any, ...]] = []
            freed = 0
            for ek in sorted(self._store.keys(), key=lambda k: len(self._store[k])):
                evict_keys.append(ek)
                freed += len(self._store[ek])
                if self._used_bytes - freed + n <= self.max_bytes:
                    break
            new_used = self._used_bytes - freed + n
            if new_used <= self.max_bytes and new_used > self._used_bytes:
                for ek in evict_keys:
                    self._used_bytes -= len(self._store.pop(ek))
                self._store[key] = bytes(mv)
                self._used_bytes += n
                return True
            return False
        while self._used_bytes + n > self.max_bytes and self._store:
            self._used_bytes -= len(self._store.popitem(last=False)[1])
        self._store[key] = bytes(mv)
        self._used_bytes += n
        return True

    def clear(self) -> None:
        self._store.clear()
        self._used_bytes = 0
        self._frozen = False
