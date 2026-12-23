# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Deterministic ``--self-test`` & self-contained 4-dtype FakeCUDA purity audit (0 numerics import)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.hub.hf_unwrap import UnwrappedBackboneV80
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.neural_upscaling.certificates import (
    compute_convex_dual_upper_bound_v80,
    compute_signed_a7_interaction_v80,
    exact_kl_gain_and_certs_v80,
    stratified_cluster_means_device_v80,
)
from chord_v80.neural_upscaling.corpus import (
    compute_equal_problem_stratum_weights_v80,
    compute_equal_stratum_weights_v80,
)
from chord_v80.neural_upscaling.ledger_admission import (
    build_qwen25_7b_reference_table_v80,
    check_l4_memory_admission_v80,
    verify_three_way_budget_match_v80,
)
from chord_v80.neural_upscaling.ledgers import (
    QWEN25_7B_BF16_BYTES,
    QWEN25_7B_SWIGLU_BYTES,
    build_d10_repeated_mlp_ledger_v80,
    build_width_schedule_ledger_v80,
    compute_aligned_width_plan_v80,
)
from chord_v80.neural_upscaling.modules import (
    CanonicalPackedSwiGLUV80,
    PairedNonlinearSwiGLUV80,
    SharedOutputDictionaryV80,
    TemporalLagUpscalerV80,
    build_document_causal_mask_v80,
    verify_c5_algebraic_noncontainment_v80,
    widen_swiglu_exact_v80,
)
from chord_v80.neural_upscaling.solvers import (
    fit_push_through_down_ridge_v80,
    fit_shared_dictionary_c1_v80,
    fit_temporal_lag_c2_v80,
    solve_spd_eigh_f64_v80,
)
from chord_v80.neural_upscaling.stats_and_gates import _stratified_cluster_bootstrap_device_v80
from chord_v80.neural_upscaling.streaming_helpers import (
    _capture_single_layer_mlp_in_v80,
    _eval_suffix_norm_rows_v80,
    _expand_per_seq_to_scored_rows,
    _extract_backbone_hidden_v80,
    _greedy_agreement_tiled_tensor_v80,
    _select_best_step_fraction_v80,
    _select_scored_flat_rows,
)
from chord_v80.neural_upscaling.synthetic_model import MiniQwen2SwiGLUV80
from chord_v80.neural_upscaling.terminal_fisher import fit_terminal_fisher_32atoms_v80
from chord_v80.neural_upscaling.tiled_kl import tiled_kl_and_certs_from_hidden_v80

__all__ = [
    "FOUR_DTYPES_NU_V80",
    "StrictFakeCudaSpyV80",
    "run_fakecuda_neural_upscaling_audit_v80",
    "run_neural_upscaling_self_test_v80",
]

FOUR_DTYPES_NU_V80: tuple[tuple[str, torch.dtype], ...] = (
    ("bf16", torch.bfloat16),
    ("fp16", torch.float16),
    ("fp32", torch.float32),
    ("fp64", torch.float64),
)


def _walk_tensors(obj: Any) -> list[Tensor]:
    found: list[Tensor] = []
    if isinstance(obj, Tensor):
        found.append(obj)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            found.extend(_walk_tensors(x))
    elif isinstance(obj, dict):
        for x in obj.values():
            found.extend(_walk_tensors(x))
    return found


class StrictFakeCudaSpyV80(TorchDispatchMode):
    """Self-contained FakeCUDA dispatch spy trapping syncs, CPU ops, linalg, Cholesky & forbidden shapes."""

    FORBIDDEN_SUBSTRS: tuple[str, ...] = (
        "_local_scalar_dense",
        "nonzero",
        "linalg",
        "cholesky",
        "lift_fresh",
    )

    def __init__(
        self,
        *,
        expected_device: str = "cuda:0",
        mv_elem_cap: int | None = None,
        forbidden_sq_dims: tuple[int, ...] = (),
    ) -> None:
        super().__init__()
        self.expected_device = str(expected_device)
        self.mv_elem_cap = mv_elem_cap
        self.forbidden_sq_dims = set(forbidden_sq_dims)
        self.op_count = 0
        self.violations: list[str] = []

    def _check_tensor(self, op_name: str, role: str, t: Tensor) -> None:
        if str(t.device) != self.expected_device:
            self.violations.append(f"{op_name}({role}): unexpected device {t.device} != {self.expected_device}")
        if self.mv_elem_cap is not None and int(t.numel()) >= self.mv_elem_cap:
            self.violations.append(
                f"{op_name}({role}): tensor numel {int(t.numel())} >= mv_elem_cap "
                f"{self.mv_elem_cap} shape={tuple(t.shape)}"
            )
        if t.ndim == 2 and int(t.shape[0]) == int(t.shape[1]) and int(t.shape[0]) in self.forbidden_sq_dims:
            self.violations.append(f"{op_name}({role}): forbidden square tensor shape={tuple(t.shape)}")

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        _ = types
        kw = {} if kwargs is None else kwargs
        op_name = str(func)
        self.op_count += 1
        for bad in self.FORBIDDEN_SUBSTRS:
            if bad in op_name:
                self.violations.append(f"forbidden_op: {op_name}")
        for t in _walk_tensors(args):
            self._check_tensor(op_name, "in", t)
        for t in _walk_tensors(kw):
            self._check_tensor(op_name, "kw", t)
        out = func(*args, **kw)
        for t in _walk_tensors(out):
            self._check_tensor(op_name, "out", t)
        return out


def run_fakecuda_neural_upscaling_audit_v80() -> dict[str, Any]:
    """Expanded 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA purity audit with effective ``(f, f)`` & ``[M, V]`` traps."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    n_rows = 4
    n_kl = 8
    d_m = 6
    d_base = 3
    n_pairs = 2
    d_kept = d_base + 2 * n_pairs  # 7 (distinct from n_rows=4 and d_m=6 so (7,7) feature Gram trap is exact!)
    v_sz = 64
    v_tile = 16
    p_atoms = 2
    # Cap == [n_kl, v_sz] = 512 (> lm_w 384 and > d_blk 256) so ANY dense [M, V] alloc is trapped!
    mv_cap = n_kl * v_sz

    def _workload(dev: torch.device, dtype: torch.dtype) -> None:
        x = torch.randn((n_rows, d_m), device=dev, dtype=dtype)
        y_res = torch.randn((n_rows, d_m), device=dev, dtype=dtype)
        strata = torch.arange(n_rows, device=dev, dtype=torch.long) % 2
        probs = torch.arange(n_rows, device=dev, dtype=torch.long) // 2
        w_rows = compute_equal_problem_stratum_weights_v80(strata, probs)
        _ = compute_equal_stratum_weights_v80(strata)

        # 1. Canonical packed + C5 paired + Regime A widening + doc causal mask
        base_m = CanonicalPackedSwiGLUV80(d_m, d_base, device=dev, dtype=dtype)
        _ = base_m(x)
        wid = widen_swiglu_exact_v80(base_m, d_kept)
        _ = wid(x)
        c5_m = PairedNonlinearSwiGLUV80(d_m, d_base, n_pairs, pair_mode="paired", device=dev, dtype=dtype)
        act_c5 = c5_m.activations(x)
        _ = c5_m(x)

        # 2. Sample-space push-through ridge via full-spectrum eigh (forbidden (d_kept, d_kept) = (7, 7) trap active!)
        _ = fit_push_through_down_ridge_v80(act_c5, y_res, row_weights=w_rows, feature_tile=3, use_cuda_graph=False)

        # 3. C1 shared cross-layer dictionary + C2 joint causal lag Schur complement + doc mask
        c1_dict = SharedOutputDictionaryV80(d_m, rank=2, n_layers=2, feature_width=3, device=dev, dtype=dtype)
        _ = c1_dict.predict_layer(0, x[:, :3])
        _ = fit_shared_dictionary_c1_v80(
            [x[:, :3], x[:, :3]], [y_res, y_res], rank=2, private_ranks=[1, 1], use_cuda_graph=False
        )
        seq = torch.randn((2, 2, d_m), device=dev, dtype=dtype)
        ds = torch.zeros((2, 2), device=dev, dtype=torch.bool)
        ds[:, 0].fill_(True)
        _ = build_document_causal_mask_v80(ds)
        c2_mod = TemporalLagUpscalerV80(d_m, lag_width=2, current_width=2, device=dev, dtype=dtype)
        _ = c2_mod(seq, doc_starts=ds)
        lag_r = TemporalLagUpscalerV80.build_causal_lag_features(seq, 2, doc_starts=ds).reshape(n_rows, 2)
        _ = fit_temporal_lag_c2_v80(x[:, :2], lag_r, y_res, use_cuda_graph=False)

        # 4. Vocab-tiled terminal Fisher & vocab-tiled KL certificates (zero [M, V] allocation!)
        x_kl = torch.randn((n_kl, d_m), device=dev, dtype=dtype)
        y_kl = torch.randn((n_kl, d_m), device=dev, dtype=dtype)
        s_kl = torch.arange(n_kl, device=dev, dtype=torch.long) % 4
        p_kl = torch.arange(n_kl, device=dev, dtype=torch.long) // 2
        w_kl = compute_equal_problem_stratum_weights_v80(s_kl, p_kl)
        lm_w = torch.randn((v_sz, d_m), device=dev, dtype=dtype)
        rms_w = torch.ones((d_m,), device=dev, dtype=dtype)
        amp = torch.ones((n_kl, p_atoms), device=dev, dtype=torch.float64)
        dirs = torch.eye(d_m, device=dev, dtype=torch.float64)[:, :p_atoms]
        _ = fit_terminal_fisher_32atoms_v80(
            x_kl,
            x_kl + 0.05 * y_kl,
            amp,
            dirs,
            rms_w,
            lm_w,
            row_weights=w_kl,
            vocab_tile=v_tile,
            lambda_grid=(1e-3, 1e-1),
            use_cuda_graph=False,
        )
        kl_t = tiled_kl_and_certs_from_hidden_v80(
            x_kl + 0.05 * y_kl,
            x_kl,
            x_kl + 0.02 * y_kl,
            lm_w,
            norm_h_direct=x_kl + 0.01 * y_kl,
            weights=w_kl,
            vocab_tile=v_tile,
        )
        # 5. Pure-device cluster aggregation, bootstrap, static scored selection, greedy tiled, dual & A7 (R5-06!)
        _ = stratified_cluster_means_device_v80(kl_t["kl_cand_rows"], s_kl, p_kl)
        _ = _stratified_cluster_bootstrap_device_v80(
            kl_t["kl_cand_rows"], s_kl, p_kl, n_boot=16, alpha=0.05, seed=7, chunk_boot=8
        )
        _ = _greedy_agreement_tiled_tensor_v80(x_kl + 0.05 * y_kl, x_kl, lm_w, v_tile, row_chunk=4)
        ans_fk = torch.zeros((2, 2), device=dev, dtype=torch.bool)
        ans_fk[:, 1].fill_(True)
        sc_idx = torch.arange(1, 4, 2, device=dev, dtype=torch.long)
        _ = _select_scored_flat_rows(seq, ans_fk, scored_indices=sc_idx)
        _ = _expand_per_seq_to_scored_rows(torch.arange(2, device=dev, dtype=torch.long), ans_fk, scored_indices=sc_idx)
        # 6. Production backbone extraction, MLP capture, suffix replay & step selection (closes R6-07 & R7-06!)
        m_fk = MiniQwen2SwiGLUV80(vocab_size=16, d_model=d_m, d_ff=8, n_layers=2, n_heads=2, device=dev, dtype=dtype)
        uw_fk = UnwrappedBackboneV80(
            root_model=m_fk,
            text_backbone=m_fk.model,
            decoder_layers=m_fk.model.layers,
            final_norm=m_fk.model.norm,
            embed_tokens=m_fk.model.embed_tokens,
            lm_head=m_fk.lm_head,
            text_config=m_fk.config,
            is_vlm_wrapped=False,
            is_tied_embeddings=False,
        )
        ids_fk = torch.arange(4, device=dev, dtype=torch.long).view(2, 2)
        _ = _extract_backbone_hidden_v80(uw_fk.text_backbone, ids_fk, doc_starts=ds)
        extra_fk: dict[int, tuple[Any, ...]] = {0: (), 1: ()}
        kw_fk: dict[int, dict[str, Any]] = {0: {}, 1: {}}
        _ = _capture_single_layer_mlp_in_v80(uw_fk, 1, seq, extra_fk, kw_fk, ans_fk, scored_indices=sc_idx)
        val_h_fk = _eval_suffix_norm_rows_v80(uw_fk, seq, 1, extra_fk, kw_fk, ans_fk, scored_indices=sc_idx)
        val_b_fk = {"answer_mask": ans_fk, "scored_indices": sc_idx}
        _ = _select_best_step_fraction_v80(
            uw_fk,
            1,
            base_m,
            torch.zeros((d_m, d_base), device=dev, dtype=torch.float64),
            val_b_fk,
            val_h_fk,
            val_h_fk,
            torch.full((2,), 0.5, device=dev, dtype=torch.float64),
            uw_fk.lm_head.weight.detach(),
            vocab_tile=8,
            step_fractions=(0.0, 0.5),
            val_entry={"hidden": seq, "layer_extra_args": extra_fk, "layer_kwargs": kw_fk},
        )
        zt_s = torch.randn((n_rows, 12), device=dev, dtype=dtype)
        zb_s = zt_s + 0.1 * torch.randn((n_rows, 12), device=dev, dtype=dtype)
        zc_s = zt_s + 0.05 * torch.randn((n_rows, 12), device=dev, dtype=dtype)
        des_s = torch.randn((n_rows, 12, 3), device=dev, dtype=dtype)
        _ = compute_convex_dual_upper_bound_v80(zt_s, zb_s, des_s, radius=1.0, weights=w_rows)
        _ = compute_signed_a7_interaction_v80(zt_s, zb_s, zc_s, weights=w_rows)

    per_dtype_ops: dict[str, int] = {}
    strict_viols: list[str] = []
    strict_ops = 0
    for tag, dt in FOUR_DTYPES_NU_V80:
        with (
            FakeTensorMode() as fm,
            StrictFakeCudaSpyV80(expected_device="cuda:0", mv_elem_cap=mv_cap, forbidden_sq_dims=(d_kept,)) as spy,
        ):
            _ = fm
            _workload(torch.device("cuda:0"), dt)
        per_dtype_ops[tag] = int(spy.op_count)
        strict_ops += int(spy.op_count)
        strict_viols.extend(f"[{tag}] {v}" for v in spy.violations)

    return {
        "passed": bool(strict_ops > 0 and len(strict_viols) == 0),
        "dtypes_audited": [tag for tag, _ in FOUR_DTYPES_NU_V80],
        "per_dtype_ops": per_dtype_ops,
        "strict_zero_linalg_ops": int(strict_ops),
        "strict_violations": strict_viols,
        "forbidden_feature_gram_dim": int(d_kept),
    }


@torch.no_grad()
def _verify_c1_strict_separation_witness_v80() -> dict[str, Any]:
    """Verify Astra §6 C1 4-block 72B / 48-FLOP strict separation witness."""
    a_v = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.float64)
    b_v = torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=torch.float64)
    y_blk = torch.stack((a_v, b_v), dim=0)
    x_blk = torch.eye(2, dtype=torch.float64)
    fit = fit_shared_dictionary_c1_v80(
        [x_blk] * 4, [y_blk] * 4, rank=2, private_ranks=[1, 1, 1, 1], lambda_scale=1e-12, use_cuda_graph=False
    )
    shared_resid = float(fit["shared_resid_energy"].item())
    spec_adv = float(fit["spectral_advantage"].item())
    return {
        "passed": bool(fit["ok"].item() and shared_resid <= 1e-10 and spec_adv > 7.5),
        "shared_resid_energy": shared_resid,
        "spectral_advantage": spec_adv,
    }


@torch.no_grad()
def _verify_c2_lag_witness_v80() -> dict[str, Any]:
    """Verify Astra §6 C2 2-bit causal lag witness (innovation > 0 vs duplicate control == 0)."""
    b_cur = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]], dtype=torch.float64)
    s_lag = torch.tensor([[1.0], [1.0], [-1.0], [-1.0]], dtype=torch.float64)
    y_tgt = torch.cat((s_lag, -s_lag), dim=1)
    fit_lag = fit_temporal_lag_c2_v80(b_cur, s_lag, y_tgt, lambda_scale=1e-8, use_cuda_graph=False)
    fit_dup = fit_temporal_lag_c2_v80(b_cur, b_cur, y_tgt, lambda_scale=1e-8, use_cuda_graph=False)
    innov_lag = float(fit_lag["innovation_frac"].item())
    innov_dup = float(fit_dup["innovation_frac"].item())
    return {
        "passed": bool(fit_lag["ok"].item() and innov_lag > 0.99 and abs(innov_dup) <= 1e-8),
        "lag_innovation_frac": innov_lag,
        "duplicate_control_innovation_frac": innov_dup,
    }


@torch.no_grad()
def run_neural_upscaling_self_test_v80(*, output_json: str | Path | None = None) -> dict[str, Any]:
    """Deterministic self-test verifying ledgers, proofs, solvers, certs & 4-dtype FakeCUDA purity."""
    ref_tbl = build_qwen25_7b_reference_table_v80(context_len=4096)
    t0_p = compute_aligned_width_plan_v80(cut_pct=20, eps_pct=0, budget_mode="total")
    t2_p = compute_aligned_width_plan_v80(cut_pct=20, eps_pct=2, budget_mode="total")
    s0_p = compute_aligned_width_plan_v80(cut_pct=20, eps_pct=0, budget_mode="mlp")
    led_t0 = build_width_schedule_ledger_v80(t0_p, context_len=4096)
    led_t2_d = build_width_schedule_ledger_v80(t2_p, context_len=4096, arm_name="T2_direct")
    led_t2_c = build_width_schedule_ledger_v80(t2_p, context_len=4096, arm_name="T2_C5")
    match_t2 = verify_three_way_budget_match_v80(led_t2_c, led_t2_d)
    d10_led = build_d10_repeated_mlp_ledger_v80(led_t0, d_model=3584, repeat_widths=(13888,) * 10)
    l4_adm_ok = check_l4_memory_admission_v80(hold_simultaneous_packed_copy=False)
    l4_adm_bad = check_l4_memory_admission_v80(hold_simultaneous_packed_copy=True)

    ledger_ok = (
        QWEN25_7B_BF16_BYTES == 15_231_233_024
        and QWEN25_7B_SWIGLU_BYTES == 11_406_409_728
        and t0_p.tensor_bytes == 12_184_890_368
        and t0_p.width_sum == 388_768
        and t2_p.tensor_bytes == 12_489_387_008
        and t2_p.increment_bytes == 304_496_640
        and t2_p.increment_width == 14_160
        and s0_p.tensor_bytes == 12_949_744_640
        and ref_tbl["Full"]["ledger"]["h0_stream_bytes"] == 14_376_126_464
        and led_t0.h0_stream_bytes == 11_329_783_808
        and led_t2_d.h0_stream_bytes == 11_634_280_448
        and led_t2_d.matrix_flops == 13_042_892_800
        and d10_led.h0_stream_bytes == 14_316_331_008
        and match_t2.matched
        and l4_adm_ok.admitted
        and (not l4_adm_bad.admitted)
    )

    # Regime A real-arithmetic FP64 check (distinct from finite-precision BF16 replay!)
    gen = torch.Generator(device="cpu").manual_seed(202654)
    p_mod = CanonicalPackedSwiGLUV80(12, 8, dtype=torch.float64)
    for prm in p_mod.parameters():
        prm.copy_(torch.randn(prm.shape, generator=gen, dtype=torch.float64) * 0.2)
    w_mod = widen_swiglu_exact_v80(p_mod, 19)
    x_probe = torch.randn((16, 12), generator=gen, dtype=torch.float64)
    widen_err = float((w_mod(x_probe) - p_mod(x_probe)).abs().max().item())

    c5_witness = verify_c5_algebraic_noncontainment_v80()
    c1_witness = _verify_c1_strict_separation_witness_v80()
    c2_witness = _verify_c2_lag_witness_v80()

    a_m = torch.randn((8, 12), generator=gen, dtype=torch.float64)
    g_spd = a_m @ a_m.transpose(0, 1) + 0.5 * torch.eye(8, dtype=torch.float64)
    rhs_v = torch.randn((8, 3), generator=gen, dtype=torch.float64)
    spd_res = solve_spd_eigh_f64_v80(g_spd, rhs_v, use_cuda_graph=False)

    zt = torch.randn((10, 24), generator=gen, dtype=torch.float64)
    zb = zt + 0.35 * torch.randn((10, 24), generator=gen, dtype=torch.float64)
    zc = zt + 0.12 * torch.randn((10, 24), generator=gen, dtype=torch.float64)
    zd = zt + 0.22 * torch.randn((10, 24), generator=gen, dtype=torch.float64)
    kl_c = exact_kl_gain_and_certs_v80(zt, zb, zc, z_direct=zd)
    des_a = torch.randn((10, 24, 4), generator=gen, dtype=torch.float64) * 0.1
    th_f = torch.tensor([0.5, -0.5, 0.5, 0.5], dtype=torch.float64)
    zc_lin = zb + torch.einsum("mvp,p->mv", des_a, th_f)
    g_lin = float(exact_kl_gain_and_certs_v80(zt, zb, zc_lin)["exact_gain"].item())
    dual_ub = float(compute_convex_dual_upper_bound_v80(zt, zb, des_a, radius=1.0)["upper_bound_gain"].item())
    a7_id = compute_signed_a7_interaction_v80(zt, zd, zc)
    a7_res = float(a7_id["raw_identity_residual"].item())

    fakecuda = run_fakecuda_neural_upscaling_audit_v80()

    checks = {
        "qwen25_7b_exact_ledgers_and_l4_admission": ledger_ok,
        "regime_a_widening_fp64_fiber_preservation": widen_err <= 1e-13,
        "c5_bidirectional_algebraic_noncontainment": bool(c5_witness["passed"]),
        "c1_shared_dict_strict_separation": bool(c1_witness["passed"]),
        "c2_causal_lag_innovation": bool(c2_witness["passed"]),
        "spd_eigh_zero_linalg_solver": bool(spd_res["ok"].item() and float(spd_res["solve_rel_res"].item()) <= 1e-12),
        "finite_kl_bounds_and_rho_cert": bool(kl_c["bounds_valid"].item() and kl_c["rho_cert_valid"].item()),
        "convex_dual_upper_bound": g_lin <= dual_ub + 1e-11,
        "signed_a7_identity_residual_le_1e13": a7_res <= 1e-13,
        "fakecuda_4dtype_zero_linalg_purity": bool(fakecuda["passed"]),
    }
    passed = all(checks.values())
    out: dict[str, Any] = {
        "passed": passed,
        "synthetic_verification_only": True,
        "checks": checks,
        "metrics": {
            "widen_fp64_max_err": widen_err,
            "c5_witness": c5_witness,
            "c1_witness": c1_witness,
            "c2_witness": c2_witness,
            "spd_solve_rel_res": float(spd_res["solve_rel_res"].item()),
            "convex_dual_gap": dual_ub - g_lin,
            "signed_a7_identity_residual": a7_res,
            "l4_admitted_peak_bytes": l4_adm_ok.estimated_peak_bytes,
            "l4_simultaneous_rejected_peak_bytes": l4_adm_bad.estimated_peak_bytes,
        },
        "fakecuda_4dtype_audit": fakecuda,
        "run_provenance": build_run_provenance_v80(
            entrypoint="chord_v80.neural_upscaling.self_test:run_neural_upscaling_self_test_v80",
            source_paths=[
                "src/chord_v80/neural_upscaling",
                "benchmarks/v7_0_transport/neural_upscaling_v80.py",
            ],
            extra={"synthetic_verification_only": True},
        ),
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(out, indent=2) + "\n")
    return out
