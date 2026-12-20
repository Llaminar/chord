# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Reusable 4-dtype ``FakeTensorMode(device="cuda:0")`` GPU-purity spy (#666 / #786)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

FOUR_DTYPES_V80: tuple[tuple[str, torch.dtype], ...] = (
    ("bf16", torch.bfloat16),
    ("fp16", torch.float16),
    ("fp32", torch.float32),
    ("fp64", torch.float64),
)


class HardenedFakeCudaSpyV80(torch.utils._python_dispatch.TorchDispatchMode):
    """Hardened #666/#786 FakeTensorMode CUDA purity spy inspecting both inputs and outputs.

    Traps host-sync/dynamic-shape ops, black-box ``linalg_*`` ops, any CPU/wrong-device tensor on
    inputs or outputs, ``[M, V]`` allocations (``numel >= mv_elem_cap``), quadratic attention
    tensors (``quad_seq_len``), and dense ``[f, f]`` FFN Gram allocations (``forbidden_sq_dims``).
    """

    FORBIDDEN_OP_SUBSTRS: tuple[str, ...] = (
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
        mv_elem_cap: int | None = None,
        quad_seq_len: int | None = None,
        forbidden_sq_dims: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.expected_device = torch.device(expected_device)
        self.mv_elem_cap = mv_elem_cap
        self.quad_seq_len = quad_seq_len
        self.forbidden_sq_dims = frozenset(int(x) for x in forbidden_sq_dims)
        self.op_count: int = 0
        self.violations: list[str] = []

    def _check_tensor(self, t: Tensor, op_name: str, role: str) -> None:
        if t.device != self.expected_device:
            self.violations.append(f"{op_name}({role}): wrong device {t.device} != {self.expected_device}")
        if self.mv_elem_cap is not None and t.numel() >= self.mv_elem_cap:
            self.violations.append(
                f"{op_name}({role}): tensor numel {t.numel()} >= mv_elem_cap {self.mv_elem_cap} shape={tuple(t.shape)}"
            )
        if self.quad_seq_len is not None and t.ndim >= 2:
            if t.shape[-1] == self.quad_seq_len and t.shape[-2] == self.quad_seq_len:
                self.violations.append(
                    f"{op_name}({role}): quadratic attention shape {tuple(t.shape)} (T={self.quad_seq_len})"
                )
        if self.forbidden_sq_dims and t.ndim == 2 and t.shape[0] == t.shape[1] and t.shape[0] in self.forbidden_sq_dims:
            self.violations.append(f"{op_name}({role}): forbidden square [f,f] shape {tuple(t.shape)}")

    def _visit_tree(self, obj: Any, op_name: str, role: str) -> None:
        if isinstance(obj, Tensor):
            self._check_tensor(obj, op_name, role)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                self._visit_tree(item, op_name, role)
        elif isinstance(obj, dict):
            for item in obj.values():
                self._visit_tree(item, op_name, role)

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
        self._visit_tree(args, op_name, "in")
        self._visit_tree(kw, op_name, "kw")
        out = func(*args, **kw)
        self._visit_tree(out, op_name, "out")
        return out


@dataclass(frozen=True)
class FakeCudaPurityReport:
    """Structured report from ``run_fakecuda_purity_audit_v80``."""

    passed: bool
    op_counts: dict[str, int]
    violations: dict[str, list[str]]
    positive_controls: dict[str, bool]


def _run_spy_positive_controls(expected_device: str) -> dict[str, bool]:
    """Verify the spy actually catches forbidden ops, boolean masks, CPU tensors, and shape caps."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    dev = torch.device(expected_device)
    controls: dict[str, bool] = {}
    with FakeTensorMode(allow_non_fake_inputs=False):
        with HardenedFakeCudaSpyV80(expected_device=expected_device) as s1:
            _ = torch.linalg.svd(torch.randn((4, 4), device=dev))
        controls["catches_linalg_svd"] = any("linalg_svd" in v for v in s1.violations)

        with HardenedFakeCudaSpyV80(expected_device=expected_device) as s2:
            x = torch.randn((4,), device=dev)
            try:
                _ = x[x > 0.0]
            except Exception:
                pass
        controls["catches_bool_mask_index"] = any("boolean_mask_index" in v for v in s2.violations)

        with HardenedFakeCudaSpyV80(expected_device=expected_device) as s3:
            _ = torch.zeros((2, 2), device="cpu")
        controls["catches_cpu_factory"] = any("wrong device" in v or "factory device" in v for v in s3.violations)

        with HardenedFakeCudaSpyV80(
            expected_device=expected_device,
            mv_elem_cap=16,
            quad_seq_len=6,
            forbidden_sq_dims=(5,),
        ) as s4:
            _ = torch.zeros((4, 4), device=dev)
            _ = torch.zeros((1, 6, 6), device=dev)
            _ = torch.zeros((5, 5), device=dev)
        controls["catches_mv_cap"] = any("mv_elem_cap" in v for v in s4.violations)
        controls["catches_quad_attn"] = any("quadratic attention" in v for v in s4.violations)
        controls["catches_sq_gram"] = any("forbidden square" in v for v in s4.violations)
    return controls


def run_fakecuda_purity_audit_v80(
    fn: Callable[[torch.device, torch.dtype], Any],
    *,
    dtypes: Sequence[tuple[str, torch.dtype]] = FOUR_DTYPES_V80,
    expected_device: str = "cuda:0",
    mv_elem_cap: int | None = None,
    quad_seq_len: int | None = None,
    forbidden_sq_dims: Sequence[int] = (),
    run_positive_controls: bool = True,
) -> FakeCudaPurityReport:
    """Audit ``fn(device, dtype)`` across ``dtypes`` under ``FakeTensorMode(allow_non_fake_inputs=False)``."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    pos_controls = _run_spy_positive_controls(expected_device) if run_positive_controls else {}
    op_counts: dict[str, int] = {}
    violations: dict[str, list[str]] = {}
    dev = torch.device(expected_device)

    for dt_name, dt in dtypes:
        with FakeTensorMode(allow_non_fake_inputs=False):
            with HardenedFakeCudaSpyV80(
                expected_device=expected_device,
                mv_elem_cap=mv_elem_cap,
                quad_seq_len=quad_seq_len,
                forbidden_sq_dims=forbidden_sq_dims,
            ) as spy:
                fn(dev, dt)
        op_counts[dt_name] = spy.op_count
        violations[dt_name] = list(spy.violations)

    passed = all(pos_controls.values()) and all(len(v) == 0 for v in violations.values()) and all(
        c > 0 for c in op_counts.values()
    )
    return FakeCudaPurityReport(
        passed=passed,
        op_counts=op_counts,
        violations=violations,
        positive_controls=pos_controls,
    )
