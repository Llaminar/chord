# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Reusable pinned-host + double-buffered 3-stream GPU (H2D, Compute, D2H) arena manager."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import Tensor

from chord_v80.ooc_streaming.ledger import _is_fake_mode_active, _validate_int
from chord_v80.ooc_streaming.triton_ooc_kernels import CUDAGraphStageCacheV80


class DoubleBufferedGPUStreamerV80:
    """Reusable pinned-host + double-buffered 3-stream GPU (H2D, Compute, D2H) arena manager.

    Enforces independent host-source lifetime (``ev_h2d_done``) and GPU-slot lifetime
    (``ev_compute_in_done`` / ``ev_compute_out_done`` / ``ev_d2h_done``) on exact producer/consumer
    streams, validates integer caps, and tracks concurrent live bytes strictly.
    """

    def __init__(
        self,
        slot_bytes: int,
        device: torch.device,
        *,
        slots: int = 2,
        vram_cap_bytes: int | None = None,
        ram_cap_bytes: int | None = None,
    ) -> None:
        self.slot_bytes = _validate_int(slot_bytes, "slot_bytes", min_val=64)
        self.slots = _validate_int(slots, "slots", min_val=1, max_val=2)
        self.device = device
        self.vram_cap_bytes: int | None = (
            _validate_int(vram_cap_bytes, "vram_cap_bytes", min_val=1) if vram_cap_bytes is not None else None
        )
        self.ram_cap_bytes: int | None = (
            _validate_int(ram_cap_bytes, "ram_cap_bytes", min_val=1) if ram_cap_bytes is not None else None
        )

        self._use_real_cuda_streams: bool = (
            device.type == "cuda" and torch.cuda.is_available() and not _is_fake_mode_active()
        )

        pin_flag = self._use_real_cuda_streams
        self.host_in: list[Tensor] = [
            torch.empty((self.slot_bytes,), dtype=torch.uint8, pin_memory=pin_flag) for _ in range(self.slots)
        ]
        self.host_out: list[Tensor] = [
            torch.empty((self.slot_bytes,), dtype=torch.uint8, pin_memory=pin_flag) for _ in range(self.slots)
        ]
        self.gpu_in: list[Tensor] = [
            torch.empty((self.slot_bytes,), dtype=torch.uint8, device=device) for _ in range(self.slots)
        ]
        self.gpu_out: list[Tensor] = [
            torch.empty((self.slot_bytes,), dtype=torch.uint8, device=device) for _ in range(self.slots)
        ]

        self.arena_gpu_bytes: int = 2 * self.slots * self.slot_bytes
        self.arena_pinned_bytes: int = 2 * self.slots * self.slot_bytes
        self.peak_gpu_bytes: int = self.arena_gpu_bytes
        self.peak_pinned_bytes: int = self.arena_pinned_bytes
        self._check_caps(self.arena_gpu_bytes, self.arena_pinned_bytes)

        self.stream_h2d: Any = None
        self.stream_compute: Any = None
        self.stream_d2h: Any = None
        self.ev_h2d_done: list[Any] = [None] * self.slots
        self.ev_compute_in_done: list[Any] = [None] * self.slots
        self.ev_compute_out_done: list[Any] = [None] * self.slots
        self.ev_d2h_done: list[Any] = [None] * self.slots
        self.graph_cache = CUDAGraphStageCacheV80(device)
        self._host_in_h2d_inflight: list[bool] = [False] * self.slots
        self._gpu_in_compute_recorded: list[bool] = [False] * self.slots
        self._gpu_in_unreleased: list[bool] = [False] * self.slots
        self._pending_writes: list[Callable[[], None] | None] = [None] * self.slots

        if self._use_real_cuda_streams:
            self.stream_h2d = torch.cuda.Stream(device=device)
            self.stream_compute = torch.cuda.Stream(device=device)
            self.stream_d2h = torch.cuda.Stream(device=device)
            for s in range(self.slots):
                self.ev_h2d_done[s] = torch.cuda.Event()
                self.ev_compute_in_done[s] = torch.cuda.Event()
                self.ev_compute_out_done[s] = torch.cuda.Event()
                self.ev_d2h_done[s] = torch.cuda.Event()

    def _check_caps(self, gpu_b: int, pinned_b: int) -> None:
        if gpu_b > self.peak_gpu_bytes:
            self.peak_gpu_bytes = gpu_b
        if pinned_b > self.peak_pinned_bytes:
            self.peak_pinned_bytes = pinned_b
        if self.vram_cap_bytes is not None and gpu_b > self.vram_cap_bytes:
            raise MemoryError(f"GPU arena+live usage {gpu_b} B exceeds vram_cap_bytes={self.vram_cap_bytes} B")
        if self.ram_cap_bytes is not None and pinned_b > self.ram_cap_bytes:
            raise MemoryError(f"Host usage {pinned_b} B exceeds ram_cap_bytes={self.ram_cap_bytes} B")

    def record_live_bytes(self, extra_gpu_bytes: int, extra_host_bytes: int = 0) -> None:
        self._check_caps(
            self.arena_gpu_bytes + max(0, extra_gpu_bytes),
            self.arena_pinned_bytes + max(0, extra_host_bytes),
        )

    def acquire_host_in_slot(self, slot_idx: int) -> Tensor:
        """Wait for any prior async H2D from ``host_in[s]`` before CPU ``preadv`` overwrites it."""
        s = slot_idx % self.slots
        if self._use_real_cuda_streams and self._host_in_h2d_inflight[s]:
            self.ev_h2d_done[s].synchronize()
            self._host_in_h2d_inflight[s] = False
        return self.host_in[s]

    def load_tensor_to_slot(
        self,
        slot_idx: int,
        host_view: Tensor,
    ) -> Tensor:
        """Async H2D copy of a typed view backed by ``host_in[s]`` into ``gpu_in[s]`` with strict events."""
        s = slot_idx % self.slots
        nbytes = host_view.numel() * host_view.element_size()
        if nbytes > self.slot_bytes:
            raise ValueError(f"Tile size {nbytes} B exceeds slot_bytes={self.slot_bytes} B")
        if self._use_real_cuda_streams:
            if self._gpu_in_unreleased[s]:
                self.mark_compute_in_done(s)
            with torch.cuda.stream(self.stream_h2d):
                if self._gpu_in_compute_recorded[s]:
                    self.stream_h2d.wait_event(self.ev_compute_in_done[s])
                if nbytes > 0:
                    self.gpu_in[s][:nbytes].copy_(self.host_in[s][:nbytes], non_blocking=True)
                self.ev_h2d_done[s].record(self.stream_h2d)
            self._host_in_h2d_inflight[s] = True
            self.stream_compute.wait_event(self.ev_h2d_done[s])
            self._gpu_in_unreleased[s] = True
            return self.gpu_in[s][:nbytes].view(host_view.dtype).view(host_view.shape)
        if nbytes > 0:
            self.gpu_in[s][:nbytes].copy_(self.host_in[s][:nbytes])
        return self.gpu_in[s][:nbytes].view(host_view.dtype).view(host_view.shape)

    def mark_compute_in_done(self, slot_idx: int) -> None:
        """Record GPU input-slot consumption completion on ``stream_compute``."""
        s = slot_idx % self.slots
        if self._use_real_cuda_streams:
            self.ev_compute_in_done[s].record(self.stream_compute)
            self._gpu_in_compute_recorded[s] = True
            self._gpu_in_unreleased[s] = False

    @contextlib.contextmanager
    def use_input_slot(self, slot_idx: int, host_view: Tensor) -> Iterator[Tensor]:
        """Safe scoped H2D -> compute_stream view -> guaranteed ``ev_compute_in_done`` record."""
        g_view = self.load_tensor_to_slot(slot_idx, host_view)
        with self.compute_context():
            try:
                yield g_view
            finally:
                self.mark_compute_in_done(slot_idx)

    def synchronize_compute_to_current(self) -> None:
        """Join ``stream_compute`` into caller's current CUDA stream when crossing stream boundaries."""
        if self._use_real_cuda_streams:
            cur = torch.cuda.current_stream(self.device)
            if cur != self.stream_compute:
                cur.wait_stream(self.stream_compute)

    def enqueue_output_write(
        self,
        slot_idx: int,
        gpu_tensor: Tensor,
        write_fn: Callable[[Tensor, int], None],
    ) -> None:
        """Async D2H copy of compiled GPU tensor into ``host_out[s]`` and schedule SSD ``pwritev``."""
        s = slot_idx % self.slots
        t_c = gpu_tensor.contiguous()
        nbytes = t_c.numel() * t_c.element_size()
        if nbytes > self.slot_bytes:
            raise ValueError(f"Output tile {nbytes} B exceeds slot_bytes={self.slot_bytes} B")
        if t_c.is_floating_point() and nbytes > 0 and not _is_fake_mode_active():
            if not bool(torch.isfinite(t_c).all().item()):
                raise ValueError("Non-finite floating-point value detected on device before D2H staging (B10)")
        if self._pending_writes[s] is not None:
            if self._use_real_cuda_streams:
                self.ev_d2h_done[s].synchronize()
            fn = self._pending_writes[s]
            self._pending_writes[s] = None
            if fn is not None:
                fn()

        if self._use_real_cuda_streams:
            cur = torch.cuda.current_stream(self.device)
            if cur != self.stream_compute:
                self.stream_compute.wait_stream(cur)
            with torch.cuda.stream(self.stream_compute):
                if nbytes > 0:
                    self.gpu_out[s][:nbytes].copy_(t_c.reshape(-1).view(torch.uint8))
                self.ev_compute_out_done[s].record(self.stream_compute)
            with torch.cuda.stream(self.stream_d2h):
                self.stream_d2h.wait_event(self.ev_compute_out_done[s])
                if nbytes > 0:
                    self.host_out[s][:nbytes].copy_(self.gpu_out[s][:nbytes], non_blocking=True)
                self.ev_d2h_done[s].record(self.stream_d2h)
            self._pending_writes[s] = lambda _s=s, _nb=nbytes, _fn=write_fn: _fn(self.host_out[_s], _nb)
        else:
            if nbytes > 0:
                self.gpu_out[s][:nbytes].copy_(t_c.reshape(-1).view(torch.uint8))
                self.host_out[s][:nbytes].copy_(self.gpu_out[s][:nbytes])
            write_fn(self.host_out[s], nbytes)

    def drain_outputs(self) -> None:
        """Flush all pending async D2H -> SSD ``pwritev`` writes cleanly."""
        for s in range(self.slots):
            if self._pending_writes[s] is not None:
                if self._use_real_cuda_streams:
                    self.ev_d2h_done[s].synchronize()
                fn = self._pending_writes[s]
                self._pending_writes[s] = None
                if fn is not None:
                    fn()

    @contextlib.contextmanager
    def compute_context(self) -> Iterator[None]:
        if self._use_real_cuda_streams:
            cur = torch.cuda.current_stream(self.device)
            if cur != self.stream_compute:
                self.stream_compute.wait_stream(cur)
            with torch.cuda.stream(self.stream_compute):
                yield
        else:
            yield
