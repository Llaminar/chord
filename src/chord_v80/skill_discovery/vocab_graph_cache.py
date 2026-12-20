# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stream-keyed, nested-capture-guarded, byte-bounded CUDAGraph cache for vocab wrappers (B24)."""

from __future__ import annotations

import os
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor

_MAX_VOCAB_GRAPH_CACHE_BYTES = 128 * 1024 * 1024
_VOCAB_GRAPH_CACHE_V80: OrderedDict[Any, dict[str, Any]] = OrderedDict()
_NEXT_ENTRY_ID_V80 = [0]


def is_fake_mode_active_v80() -> bool:
    """Detect whether PyTorch FakeTensorMode is active without triggering host syncs."""
    try:
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

        return any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())
    except Exception:
        return False


def clear_vocab_cuda_graph_cache_v80() -> None:
    """Clear all retained vocab-wrapper CUDAGraph entries and static workspaces."""
    _VOCAB_GRAPH_CACHE_V80.clear()


def get_vocab_cuda_graph_cache_stats_v80() -> dict[str, int]:
    """Return current cached graph count and retained static workspace byte count."""
    return {
        "n_entries": len(_VOCAB_GRAPH_CACHE_V80),
        "retained_bytes": sum(int(e["nbytes"]) for e in _VOCAB_GRAPH_CACHE_V80.values()),
        "max_cache_bytes": int(_MAX_VOCAB_GRAPH_CACHE_BYTES),
    }


def _can_capture_vocab_graph(dev: torch.device, *, use_cuda_graph: bool) -> bool:
    if not bool(use_cuda_graph) or dev.type != "cuda" or not torch.cuda.is_available():
        return False
    if is_fake_mode_active_v80() or os.environ.get("TRITON_INTERPRET", "0") == "1":
        return False
    if hasattr(torch.cuda, "is_current_stream_capturing") and bool(torch.cuda.is_current_stream_capturing()):
        return False
    return True


def _evict_to_fit(needed_bytes: int, max_cache_bytes: int) -> None:
    cur_bytes = sum(int(e["nbytes"]) for e in _VOCAB_GRAPH_CACHE_V80.values())
    while _VOCAB_GRAPH_CACHE_V80 and (cur_bytes + needed_bytes > max_cache_bytes):
        _, old = _VOCAB_GRAPH_CACHE_V80.popitem(last=False)
        cur_bytes -= int(old["nbytes"])


def _tensor_bytes(tensors: Sequence[Tensor]) -> int:
    return sum(int(t.numel()) * int(t.element_size()) for t in tensors)


def _validate_inputs_match(static_in: Sequence[Tensor], live_in: Sequence[Tensor]) -> None:
    if len(static_in) != len(live_in):
        raise ValueError(f"Graph input count mismatch: {len(live_in)} != {len(static_in)}")
    for idx, (s_t, l_t) in enumerate(zip(static_in, live_in, strict=True)):
        if s_t.shape != l_t.shape or s_t.dtype != l_t.dtype or s_t.device != l_t.device:
            raise ValueError(
                f"Graph input[{idx}] mismatch: expected {(tuple(s_t.shape), s_t.dtype, s_t.device)}, "
                f"got {(tuple(l_t.shape), l_t.dtype, l_t.device)}"
            )


def _evict_key_if_id(gkey: Any, eid: int) -> None:
    cur = _VOCAB_GRAPH_CACHE_V80.get(gkey)
    if cur is not None and int(cur["id"]) == eid:
        _VOCAB_GRAPH_CACHE_V80.pop(gkey, None)


def _pin_wrefs_match(
    wrefs: Sequence[weakref.ReferenceType[Tensor] | None],
    refs: Sequence[Tensor | None],
) -> bool:
    return len(wrefs) == len(refs) and all(
        (wr is None if r is None else (wr is not None and wr() is r))
        for wr, r in zip(wrefs, refs, strict=True)
    )


@torch.no_grad()
def replay_or_capture_vocab_graph_v80(
    tag: str,
    mutable_inputs: Sequence[Tensor],
    pinned_refs: Sequence[Tensor | None],
    build_fn: Callable[..., tuple[Tensor, ...]],
    *,
    extra_key: tuple[Any, ...] = (),
    use_cuda_graph: bool = True,
    max_cache_bytes: int = _MAX_VOCAB_GRAPH_CACHE_BYTES,
) -> tuple[Tensor, ...]:
    """Capture/replay fixed-shape multi-tile vocab loops in 1 stream-keyed CUDAGraph (B24)."""
    if not mutable_inputs:
        raise ValueError("mutable_inputs must be non-empty")
    dev = mutable_inputs[0].device
    if not _can_capture_vocab_graph(dev, use_cuda_graph=use_cuda_graph):
        return build_fn(*mutable_inputs)

    stream_id = int(getattr(torch.cuda.current_stream(dev), "cuda_stream", 0))
    mut_sig = tuple((tuple(t.shape), tuple(t.stride()), t.dtype, str(t.device)) for t in mutable_inputs)
    pin_sig = tuple(
        (
            int(r.data_ptr()),
            int(r.storage_offset()),
            int(r._version),
            tuple(r.shape),
            tuple(r.stride()),
            r.dtype,
            str(r.device),
        )
        if r is not None
        else None
        for r in pinned_refs
    )
    gkey = (str(tag), int(dev.index or 0), stream_id, mut_sig, pin_sig, extra_key)

    entry = _VOCAB_GRAPH_CACHE_V80.get(gkey)
    if entry is not None and not _pin_wrefs_match(entry["pin_wrefs"], pinned_refs):
        _VOCAB_GRAPH_CACHE_V80.pop(gkey, None)
        entry = None

    if entry is None:
        s_in = tuple(t.detach().clone() for t in mutable_inputs)
        warmup_out = build_fn(*s_in)
        est_bytes = _tensor_bytes(s_in) + _tensor_bytes(warmup_out)
        if est_bytes > int(max_cache_bytes):
            return warmup_out
        _evict_to_fit(est_bytes, int(max_cache_bytes))
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            s_out = build_fn(*s_in)
        _NEXT_ENTRY_ID_V80[0] += 1
        eid = int(_NEXT_ENTRY_ID_V80[0])
        pin_wrefs = tuple(weakref.ref(r) if r is not None else None for r in pinned_refs)
        entry = {
            "id": eid, "graph": graph, "inputs": s_in, "outputs": s_out,
            "nbytes": est_bytes, "pin_wrefs": pin_wrefs,
        }
        _VOCAB_GRAPH_CACHE_V80[gkey] = entry
        for r in pinned_refs:
            if r is not None:
                weakref.finalize(r, _evict_key_if_id, gkey, eid)
    else:
        _VOCAB_GRAPH_CACHE_V80.move_to_end(gkey)

    _validate_inputs_match(entry["inputs"], mutable_inputs)
    for s_t, l_t in zip(entry["inputs"], mutable_inputs, strict=True):
        s_t.copy_(l_t)
    entry["graph"].replay()
    return tuple(o.clone() for o in entry["outputs"])
