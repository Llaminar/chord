# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Hardened 4-dtype FakeCUDA purity spy and audit for adaptive dyadic retrieval."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from chord_v80.adaptive_retrieval.config import (
    AdaptiveDyadicConfigV80,
)
from chord_v80.adaptive_retrieval.decode_cache import AdaptiveDyadicDecodeCacheV80
from chord_v80.adaptive_retrieval.prefill import adaptive_dyadic_attention_v80


class _HardenedAdaptiveFakeCudaSpyV80(torch.utils._python_dispatch.TorchDispatchMode):
    """Hardened `#666`/`#786` FakeTensorMode CUDA purity spy inspecting BOTH inputs and outputs."""

    FORBIDDEN_OP_SUBSTRS: tuple[str, ...] = (
        "lift_fresh",
        "_local_scalar_dense",
        "nonzero",
        "bincount",
        "unique",
        "_linalg_check_errors",
        "linalg_svd",
        "linalg_qr",
        "geqrf",
        "orgqr",
        "ormqr",
        "linalg_eigh",
        "_linalg_eigh",
        "linalg_solve",
    )

    def __init__(
        self,
        *,
        expected_device: str = "cuda:0",
        quad_seq_len: int | None = None,
        rem_mask_pages: int | None = None,
    ) -> None:
        super().__init__()
        self.expected_device = torch.device(expected_device)
        self.quad_seq_len = quad_seq_len
        self.rem_mask_pages = rem_mask_pages
        self.op_count: int = 0
        self.violations: list[str] = []

    def _check_tensor(self, t: Tensor, op_name: str, role: str) -> None:
        if t.device != self.expected_device:
            self.violations.append(f"{op_name}({role}): wrong device {t.device} != {self.expected_device}")
        if self.quad_seq_len is not None and t.ndim >= 2:
            if int(t.shape[-1]) == self.quad_seq_len and int(t.shape[-2]) == self.quad_seq_len:
                self.violations.append(
                    f"{op_name}({role}): quadratic attention tensor shape={tuple(t.shape)} (T={self.quad_seq_len})"
                )
        if self.quad_seq_len is not None and self.rem_mask_pages is not None and t.ndim >= 2:
            if int(t.shape[-2]) == self.quad_seq_len and int(t.shape[-1]) == self.rem_mask_pages:
                self.violations.append(
                    f"{op_name}({role}): quadratic remote mask shape={tuple(t.shape)} (T={self.quad_seq_len}, "
                    f"Np={self.rem_mask_pages})"
                )

    def _visit(self, obj: Any, op_name: str, role: str) -> None:
        if isinstance(obj, Tensor):
            self._check_tensor(obj, op_name, role)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                self._visit(item, op_name, role)
        elif isinstance(obj, dict):
            for item in obj.values():
                self._visit(item, op_name, role)

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        self.op_count += 1
        op_name = str(func)
        kw = kwargs or {}
        for bad in self.FORBIDDEN_OP_SUBSTRS:
            if bad in op_name:
                self.violations.append(f"forbidden_op:{op_name}")
                break
        if "aten.index.Tensor" in op_name and len(args) >= 2:
            idx_list = args[1]
            if isinstance(idx_list, (list, tuple)):
                for idx_t in idx_list:
                    if isinstance(idx_t, Tensor) and idx_t.dtype == torch.bool:
                        self.violations.append(f"boolean_mask_index:{op_name}")
        if "device" in kw and kw["device"] is not None:
            d_arg = torch.device(kw["device"])
            if d_arg != self.expected_device:
                self.violations.append(f"{op_name}: factory device {d_arg} != {self.expected_device}")
        self._visit(args, op_name, "in")
        self._visit(kw, op_name, "kw_in")
        out = func(*args, **kw)
        self._visit(out, op_name, "out")
        return out


def _run_hardened_fake_cuda_purity_audit_v80() -> dict[str, Any]:
    """Run hardened 4-dtype (`FP32`/`BF16`/`FP16`/`FP64`) FakeCUDA purity audit across ALL 4 compressed arms."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    cuda0 = torch.device("cuda:0")
    pos_controls: dict[str, bool] = {}

    with FakeTensorMode(allow_non_fake_inputs=False):

        def _probe(name: str, fn: Callable[[], Any], **spy_kw: Any) -> None:
            s = _HardenedAdaptiveFakeCudaSpyV80(expected_device="cuda:0", **spy_kw)
            with s:
                try:
                    fn()
                except Exception:
                    pass
            pos_controls[name] = len(s.violations) > 0

        _probe("lift_fresh_trapped", lambda: torch.tensor([1, 2, 3], device=cuda0))
        _probe("nonzero_trapped", lambda: torch.ones((4,), device=cuda0).nonzero())
        _probe("bool_index_trapped", lambda: (lambda x: x[x > 0])(torch.ones((4,), device=cuda0)))
        _probe(
            "bincount_trapped", lambda: torch.bincount(torch.zeros((4,), dtype=torch.long, device=cuda0), minlength=4)
        )
        _probe("linalg_qr_trapped", lambda: torch.linalg.qr(torch.eye(4, device=cuda0)))
        _probe("linalg_svd_trapped", lambda: torch.linalg.svd(torch.eye(4, device=cuda0)))
        _probe("cpu_factory_trapped", lambda: torch.zeros((4,), device="cpu"))
        _probe("quad_attn_trapped", lambda: torch.zeros((1, 2, 384, 384), device=cuda0), quad_seq_len=384)
        _probe(
            "rem_mask_trapped",
            lambda: torch.zeros((1, 384, 19), device=cuda0),
            quad_seq_len=384,
            rem_mask_pages=19,
        )

    if not all(pos_controls.values()):
        raise AssertionError(f"FakeCUDA spy positive control failed: {pos_controls}")

    t_len = 384
    cfg_adapt = AdaptiveDyadicConfigV80(
        sink_tokens=4,
        window_size=64,
        page_size=16,
        beam_width=2,
        extra_page_budget=4,
        envelope_mode="box_ball_pair",
        rotary_dim=16,
        query_chunk_size=32,
        routing_mode="adaptive_envelope",
    )
    cfg_prune = AdaptiveDyadicConfigV80(
        sink_tokens=4,
        window_size=64,
        page_size=16,
        beam_width=2,
        extra_page_budget=4,
        envelope_mode="box_ball_pair",
        rotary_dim=16,
        rope_layout="interleaved",
        query_chunk_size=32,
        use_safe_threshold_prune=True,
        routing_mode="adaptive_envelope",
    )
    cfg_k1 = AdaptiveDyadicConfigV80(
        sink_tokens=4,
        window_size=64,
        page_size=16,
        beam_width=0,
        extra_page_budget=0,
        rotary_dim=16,
        query_chunk_size=32,
        routing_mode="fixed_dyadic_k1",
    )
    cfg_k9 = AdaptiveDyadicConfigV80(
        sink_tokens=4,
        window_size=64,
        page_size=16,
        beam_width=0,
        extra_page_budget=0,
        rotary_dim=16,
        query_chunk_size=32,
        routing_mode="fixed_dyadic_k9",
        num_dir_inv=4,
        num_dir_full=4,
    )
    cfg_beam = AdaptiveDyadicConfigV80(
        sink_tokens=4,
        window_size=64,
        page_size=16,
        beam_width=2,
        extra_page_budget=0,
        rotary_dim=16,
        query_chunk_size=32,
        routing_mode="beam_mean_k9",
        num_dir_inv=4,
        num_dir_full=4,
    )
    n_pages_cfg = (t_len - cfg_adapt.window_size - cfg_adapt.sink_tokens) // cfg_adapt.page_size  # 19

    per_dtype_ops: dict[str, int] = {}
    total_ops = 0
    for dt_name, dt in (
        ("fp32", torch.float32),
        ("bf16", torch.bfloat16),
        ("fp16", torch.float16),
        ("fp64", torch.float64),
    ):
        with FakeTensorMode(allow_non_fake_inputs=False):
            spy = _HardenedAdaptiveFakeCudaSpyV80(
                expected_device="cuda:0",
                quad_seq_len=t_len,
                rem_mask_pages=n_pages_cfg,
            )
            with spy:
                q = torch.randn((1, t_len, 4, 32), device=cuda0, dtype=dt)
                k = torch.randn((1, t_len, 2, 32), device=cuda0, dtype=dt)
                v = torch.randn((1, t_len, 2, 32), device=cuda0, dtype=dt)
                doc = torch.zeros((1, t_len), device=cuda0, dtype=torch.int64)
                _ = adaptive_dyadic_attention_v80(q, k, v, cfg_adapt, doc_ids=doc)
                _ = adaptive_dyadic_attention_v80(q, k, v, cfg_prune, doc_ids=doc)
                _ = adaptive_dyadic_attention_v80(q, k, v, cfg_k1, doc_ids=doc)
                _ = adaptive_dyadic_attention_v80(q, k, v, cfg_k9, doc_ids=doc)
                _ = adaptive_dyadic_attention_v80(q, k, v, cfg_beam, doc_ids=doc)
                # Adaptive AND Beam incremental decode across carry boundary
                q1 = torch.randn((1, 1, 4, 32), device=cuda0, dtype=dt)
                k1 = torch.randn((1, 1, 2, 32), device=cuda0, dtype=dt)
                v1 = torch.randn((1, 1, 2, 32), device=cuda0, dtype=dt)
                for c_arm in (cfg_adapt, cfg_beam):
                    cache = AdaptiveDyadicDecodeCacheV80(1, t_len + 16, 4, 2, 32, 32, c_arm, device=cuda0, dtype=dt)
                    _ = cache.prefill_init(q, k, v, doc_ids=doc)
                    for _ in range(16):
                        _ = cache.decode_step(q1, k1, v1)

        if spy.violations:
            raise AssertionError(
                f"#666 FakeCUDA purity violation on dtype={dt_name}: {spy.violations[:10]} (total "
                f"{len(spy.violations)})"
            )
        per_dtype_ops[dt_name] = spy.op_count
        total_ops += spy.op_count

    return {
        "positive_controls": pos_controls,
        "positive_controls_passed": f"{sum(pos_controls.values())}/{len(pos_controls)}",
        "per_dtype_ops": per_dtype_ops,
        "total_ops": total_ops,
        "fake_cuda_purity_traps": 0,
        "checked_n_pages_quad_guard": n_pages_cfg,
    }
