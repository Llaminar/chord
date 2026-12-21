# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 1B CLI, fail-closed live-HF gate, 4-dtype FakeCUDA purity audit & --self-test/--smoke."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.numerics.purity_spy import run_fakecuda_purity_audit_v80
from chord_v80.skill_discovery.stage1b.batched_rollout import BatchedStaticRolloutDecoderV80
from chord_v80.skill_discovery.stage1b.config import (
    MAX_SAFE_GRAM_DIM_LIMIT_V80,
    VALID_STAGE1B_REGIMES_V80,
    Stage1BConfigV80,
    verify_triton_byte_gkd_digest_v80,
)
from chord_v80.skill_discovery.stage1b.full_input_adapter import FullInputLoRAAdapterV80
from chord_v80.skill_discovery.stage1b.local_transport import (
    build_dose_matched_transport_and_nulls_v80,
    cholesky_factor_inplace_f64,
    cholesky_solve_factored_f64,
    fit_per_site_alignments_v80,
    fit_sample_normalized_transport_v80,
    verify_source_identity_and_refit_v80,
)
from chord_v80.skill_discovery.stage1b.prose_trust_region import (
    ProseTrustRegionControllerV80,
    compute_exact_prose_trust_losses_v80,
)
from chord_v80.skill_discovery.stage1b.runner import (
    run_stage1b_live_discovery_v80,
    run_stage1b_synthetic_discovery_v80,
)
from chord_v80.skill_discovery.stage1b.syntax_anchor import (
    _RecomputingSyntaxMarginHingeFn,
    chunked_syntax_margin_hinge_loss_v80,
    classify_syntax_token_classes_v80,
    precompute_pristine_syntax_margins_v80,
)
from chord_v80.skill_discovery.stage1b.tangent_observatory import (
    calibrate_relative_branch_rms_dose_v80,
    compute_output_fisher_norm_v80,
    measure_fisher_tangent_and_barrier_v80,
    measure_signed_logprob_agreement_v80,
)
from chord_v80.skill_discovery.stage1b.tiled_token_kd import (
    _RecomputingTiledTokenKDFn,
    compute_token_vs_byte_chain_decomp_v80,
    tiled_token_kd_loss_v80,
)
from chord_v80.skill_discovery.stage1b.train_engine import adamw_step_pure_v80, clip_grad_norm_pure_v80


def run_fakecuda_stage1b_audit_v80() -> dict[str, Any]:
    """Expanded 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA purity audit across all Stage 1B GPU kernels."""
    v_sz = 320
    m_rows = 8
    d_s = 4
    d_t = 6
    r_tile = 4
    v_tile = 64

    class _FakeCtx:
        def __init__(self, needs_grad: tuple[bool, ...]) -> None:
            self.saved_tensors: tuple[torch.Tensor, ...] = ()
            self.needs_input_grad = needs_grad

        def save_for_backward(self, *tensors: torch.Tensor) -> None:
            self.saved_tensors = tensors

    def _workload(dev: torch.device, dtype: torch.dtype) -> None:
        h_s = torch.randn((m_rows, d_s), device=dev, dtype=dtype)
        h_t = torch.randn((m_rows, d_t), device=dev, dtype=dtype)
        w_s = torch.randn((v_sz, d_s), device=dev, dtype=dtype)
        w_t = torch.randn((v_sz, d_t), device=dev, dtype=dtype)
        b_s = torch.randn((v_sz,), device=dev, dtype=dtype)
        tgt = torch.arange(m_rows, device=dev, dtype=torch.int64) % v_sz
        msk = torch.ones((m_rows,), device=dev, dtype=dtype)
        bkt = torch.arange(v_sz, device=dev, dtype=torch.int64) % 256
        cls_id = torch.arange(m_rows, device=dev, dtype=torch.int64) % 5
        lut = torch.arange(v_sz, device=dev, dtype=torch.int64) % 5
        g_one = torch.ones((), device=dev, dtype=torch.float64)

        # 1. Full-input FP32-master LoRA forward + O(r^2 d) spectral + pure GPU grad-norm clip + pure AdamW (B10)
        base_lin = nn.Linear(d_t, d_s, bias=False, device=dev, dtype=dtype)
        ad = FullInputLoRAAdapterV80(base_lin, rank=2, tc_rank_pad=4, seed=7)
        ad(h_t)
        ad.spectral_metrics_f64()
        ad.factor_a.grad = torch.ones_like(ad.factor_a)
        ad.factor_b.grad = torch.ones_like(ad.factor_b)
        clip_grad_norm_pure_v80([ad.factor_a, ad.factor_b], max_norm=1.0)
        adamw_st: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        adamw_step_pure_v80([ad.factor_a, ad.factor_b], adamw_st, 1, lr=1e-3, weight_decay=0.01)
        adamw_step_pure_v80([ad.factor_a, ad.factor_b], adamw_st, 2, lr=1e-3, weight_decay=0.0)

        # 1b. Pure-device batched rollout generation generate_batch_tensors (zero host staging/sync, B10)
        class _FakeRollLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.o_proj = nn.Linear(d_s, d_s, bias=False, device=dev, dtype=dtype)
                self.down_proj = nn.Linear(d_s, d_s, bias=False, device=dev, dtype=dtype)

        class _FakeRollModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(v_sz, d_s, device=dev, dtype=dtype)
                self.layers = nn.ModuleList([_FakeRollLayer()])
                self.lm_head = nn.Linear(d_s, v_sz, bias=False, device=dev, dtype=dtype)

            def forward_hidden(
                self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
            ) -> torch.Tensor:
                _ = attention_mask
                return self.emb(input_ids)

        class _FakeTok:
            eos_token_id = v_sz - 1
            pad_token_id = 0

        roll_dec = BatchedStaticRolloutDecoderV80(
            _FakeRollModel(), _FakeTok(), device=dev, vocab_tile_size=v_tile, use_cuda_graph=False
        )
        p_ids_fk = torch.arange(2 * 4, device=dev, dtype=torch.int64).view(2, 4) % (v_sz - 2)
        p_att_fk = torch.ones((2, 4), device=dev, dtype=torch.int64)
        roll_dec.generate_batch_tensors(p_ids_fk, p_att_fk, max_new_tokens=3)

        # 1c. HF-interface generate_batch_tensors StaticCache + DynamicCache paths (0 _local_scalar_dense traps, B10)
        class _AuditStaticCache:
            def __init__(self, max_cache_len: int) -> None:
                self.k = torch.zeros((2, max_cache_len, d_s), device=dev, dtype=dtype)
                self.seq_t = torch.zeros((), device=dev, dtype=torch.int64)

            def get_seq_length(self) -> torch.Tensor:
                return self.seq_t

        class _FakeHFBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(v_sz, d_s, device=dev, dtype=dtype)
                self.layers = nn.ModuleList([_FakeRollLayer()])

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None,
                cache: Any = None,
                cache_position: torch.Tensor | None = None,
                use_cache: bool = False,
                return_dict: bool = True,
            ) -> Any:
                _ = (attention_mask, position_ids, cache_position, use_cache, return_dict)
                h = self.emb(input_ids)
                if isinstance(cache, _AuditStaticCache):
                    cache.seq_t = cache.seq_t + int(input_ids.shape[1])
                    return type("_Out", (), {"last_hidden_state": h, "cache": cache})()
                return type("_Out", (), {"last_hidden_state": h, "cache": {"k": h}})()

        class _FakeHFStaticModel(nn.Module):
            def __init__(self, with_static: bool) -> None:
                super().__init__()
                self.model = _FakeHFBackbone()
                self.lm_head = nn.Linear(d_s, v_sz, bias=False, device=dev, dtype=dtype)
                if with_static:
                    self.config = type("_Cfg", (), {"num_hidden_layers": 1})()

            def make_static_cache(self, *, max_cache_len: int) -> _AuditStaticCache:
                return _AuditStaticCache(max_cache_len=max_cache_len)

        for use_sc in (True, False):
            hf_dec = BatchedStaticRolloutDecoderV80(
                _FakeHFStaticModel(use_sc), _FakeTok(), device=dev, vocab_tile_size=v_tile, use_cuda_graph=False
            )
            hf_dec.generate_batch_tensors(p_ids_fk, p_att_fk, max_new_tokens=3)

        # 2. Width-agnostic tiled token KD (fwd + recomputing bwd for h_s, w_s, b_s!) + chain decomp
        for obj in ("fwd_kl", "rev_kl", "jsd"):
            tiled_token_kd_loss_v80(
                h_s, h_t, w_s, w_t, b_student=b_s, row_mask=msk, objective=obj, beta=0.9,
                row_tile_size=r_tile, vocab_tile_size=v_tile,
            )
            ctx_kd = _FakeCtx((True, False, True, False, True) + (False,) * 7)
            _RecomputingTiledTokenKDFn.forward(
                ctx_kd, h_s, h_t, w_s, w_t, b_s, None, msk, obj, 0.9, True, r_tile, v_tile
            )
            _RecomputingTiledTokenKDFn.backward(ctx_kd, g_one)
        compute_token_vs_byte_chain_decomp_v80(
            h_s, h_t, w_s, w_t, bkt, row_mask=msk, syntax_class_ids=cls_id,
            direction="rev_kl", row_tile_size=r_tile, vocab_tile_size=v_tile,
        )

        # 3. On-device prose dual controller + LUT syntax class + syntax hinge fwd+bwd (incl. masked -100!)
        ctrl = ProseTrustRegionControllerV80()
        lam_t, mu_t = ctrl.current_duals_tensor(dev)
        p_out = compute_exact_prose_trust_losses_v80(
            h_s, h_s + 0.01, tgt, msk, w_s, ref_nll_scalar=1.0,
            lambda_kl=lam_t, mu_nll=mu_t, row_tile_size=r_tile, vocab_tile_size=v_tile,
        )
        ctrl.update_tensor(p_out["prose_kl"], p_out["prose_nll_delta"])
        classify_syntax_token_classes_v80(tgt, class_lut=lut)
        pre = precompute_pristine_syntax_margins_v80(
            h_s, w_s, msk, row_tile_size=r_tile, vocab_tile_size=v_tile,
        )
        win_m100 = torch.where(
            torch.arange(m_rows, device=dev) == 0, torch.full_like(pre["winner_ids"], -100), pre["winner_ids"]
        )
        chunked_syntax_margin_hinge_loss_v80(
            h_s + 0.01, win_m100, pre["hinge_targets"], pre["structural_mask"], w_s,
            row_tile_size=r_tile, vocab_tile_size=v_tile,
        )
        ctx_syn = _FakeCtx((True,) + (False,) * 7)
        _RecomputingSyntaxMarginHingeFn.forward(
            ctx_syn, h_s + 0.01, win_m100, pre["hinge_targets"], pre["structural_mask"], w_s, None, r_tile, v_tile
        )
        _RecomputingSyntaxMarginHingeFn.backward(ctx_syn, g_one)

        # 4. Output Fisher norm, tangent observatory, per-site align, transport & dose-matched nulls (tensor-pure!)
        compute_output_fisher_norm_v80(h_s, h_s * 0.05, w_s, row_mask=msk, row_tile_size=r_tile, vocab_tile_size=v_tile)
        measure_fisher_tangent_and_barrier_v80(
            lambda: (h_s + ad.alpha * (h_s * 0.05), g_one),
            [ad], w_s, alphas=(0.0, 1.0), row_mask=msk,
            row_tile_size=r_tile, vocab_tile_size=v_tile, return_tensors=True,
        )
        measure_signed_logprob_agreement_v80(msk, msk * 0.5, weights=msk)
        calibrate_relative_branch_rms_dose_v80(h_s, h_s * 0.1, target_dose=0.01, row_mask=msk)
        x_p = torch.randn((m_rows, d_t), device=dev, dtype=dtype)
        fit_per_site_alignments_v80(
            {0: h_t}, {0: h_s}, {0: h_t}, {0: h_s}, [(0, 0)], include_exploratory=False, return_tensors=True,
        )
        fit_r = fit_sample_normalized_transport_v80(
            h_t, h_s, x_p, x_code_diag=h_t, y_code_diag=h_s, rank=2, exact_gram_dim_limit=8, proj_dim_diagnostic=4,
        )
        # Exercise exact dual smaller-Gram (n_eff<=lim<d_in), Gaussian >lim, wide SVD & recursive m>16 Cholesky
        x_w = torch.randn((6, 12), device=dev, dtype=dtype)
        y_w = torch.randn((6, d_s), device=dev, dtype=dtype)
        fit_sample_normalized_transport_v80(
            x_w, y_w, x_w[:2], x_code_diag=x_w[:4], y_code_diag=y_w[:4],
            rank=2, lambda_prose=0.5, rho=1e-2, exact_gram_dim_limit=4, proj_dim_diagnostic=2,
        )
        fit_sample_normalized_transport_v80(
            x_w, y_w, x_w[:2], rank=2, lambda_prose=0.5, rho=1e-2, exact_gram_dim_limit=8, proj_dim_diagnostic=2,
        )
        m_spd = torch.eye(18, device=dev, dtype=torch.float64) * 2.0
        invs_fk, _ = cholesky_factor_inplace_f64(m_spd, block_size=18)
        cholesky_solve_factored_f64(m_spd, invs_fk, torch.ones((18, 2), device=dev, dtype=torch.float64), block_size=18)
        build_dose_matched_transport_and_nulls_v80(
            {(0, "ffn"): fit_r}, {(0, "ffn"): h_s}, {(0, "ffn"): h_t},
            target_dose=0.01, null_seeds=(101,), return_tensors=True,
        )
        verify_source_identity_and_refit_v80(
            h_t, x_p, torch.randn((d_t, 2), device=dev, dtype=torch.float64),
            torch.randn((d_s, 2), device=dev, dtype=torch.float64), rank=2, exact_gram_dim_limit=8,
        )

    report = run_fakecuda_purity_audit_v80(_workload, mv_elem_cap=m_rows * v_sz)
    return asdict(report)


def run_stage1b_self_test_v80(*, output_json: str | Path | None = None) -> dict[str, Any]:
    """Deterministic Stage 1B CI self-test covering both regimes + expanded 4-dtype FakeCUDA audit."""
    pin = verify_triton_byte_gkd_digest_v80()
    fakecuda = run_fakecuda_stage1b_audit_v80()
    rep = run_stage1b_synthetic_discovery_v80(regime="full", device="cpu")
    passed = (
        bool(pin["ok"])
        and bool(fakecuda["passed"])
        and bool(rep["functional_test_locked"])
        and (not bool(rep["functional_test_touched"]))
        and (not bool(rep["diagnosis"]["ready_for_lean_formalization"]))
        and bool(rep["regime1_tangent_transport"] is not None)
        and bool(rep["regime2_behavioral_gkd"] is not None)
    )
    out = {
        "passed": bool(passed),
        "synthetic_verification_only": True,
        "triton_byte_gkd_digest_check": pin,
        "fakecuda_4dtype_audit": fakecuda,
        "discovery_summary": {
            "diagnosis": rep["diagnosis"],
            "arm_passes": {k: v["candidate_passed"] for k, v in rep["arm_gates"].items()},
            "observable_ledger": rep["unified_observable_ledger"],
            "total_wall_sec": rep["total_wall_sec"],
        },
        "provenance": build_run_provenance_v80(
            entrypoint="chord_v80.skill_discovery.stage1b.cli:run_stage1b_self_test_v80",
            source_paths=[
                "src/chord_v80/skill_discovery/stage1b",
                "benchmarks/v7_0_transport/skill_transfer_stage1b_v80.py",
            ],
            extra={"synthetic_verification_only": True, "triton_byte_gkd_sha256": pin["actual_sha256"]},
        ),
    }
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(out, indent=2) + "\n")
    return out


def run_stage1b_smoke_v80(*, regime: str = "full", output_json: str | Path | None = None) -> dict[str, Any]:
    """Fast synthetic Stage 1B smoke test verifying manifest lock & two-regime execution."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rep = run_stage1b_synthetic_discovery_v80(regime=regime, device=dev)
    rep["smoke_passed"] = (
        bool(rep["functional_test_locked"])
        and (not bool(rep["functional_test_touched"]))
        and (not bool(rep["diagnosis"]["ready_for_lean_formalization"]))
        and bool(rep["triton_byte_gkd_digest_check"]["ok"])
    )
    if output_json is not None:
        atomic_write_text(Path(output_json), dumps_strict_rfc8259(rep, indent=2) + "\n")
    return rep


def build_stage1b_arg_parser_v80() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chord v8.0 Stage 1B Two-Regime Cross-Architecture Skill Discovery")
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--self-test", action="store_true", help="Run Stage 1B CI self-test + 4-dtype FakeCUDA audit.")
    mode.add_argument("--smoke", action="store_true", help="Run fast synthetic Stage 1B smoke test.")
    mode.add_argument("--live-hf", action="store_true", help="Run live NVIDIA L4 Stage 1B discovery (fail-closed CPU).")
    parser.add_argument("--stage1b-regime", type=str, choices=VALID_STAGE1B_REGIMES_V80, default="full")
    parser.add_argument("--dev-manifest", type=str, default=None, help="Path to verified dev-only MBPP+WT2 manifest.")
    parser.add_argument("--expected-manifest-sha256", type=str, default=None)
    parser.add_argument("--base-hf", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--recipient-hf", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--d4-hf", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--d7-hf", type=str, default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--max-wall-sec", type=float, default=3600.0)
    parser.add_argument("--max-census-gram-dim", type=int, default=2048)
    parser.add_argument("--exact-gram-dim-limit", type=int, default=MAX_SAFE_GRAM_DIM_LIMIT_V80)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--output-json", type=str, default=None)
    return parser


def main_stage1b_v80(argv: Sequence[str] | None = None) -> int:
    parser = build_stage1b_arg_parser_v80()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = Stage1BConfigV80(
        regime=str(args.stage1b_regime),
        max_wall_sec=float(args.max_wall_sec),
        max_census_gram_dim=int(args.max_census_gram_dim),
        exact_gram_dim_limit=int(args.exact_gram_dim_limit),
        seed=int(args.seed),
    )
    cfg.validate()

    if args.self_test:
        res = run_stage1b_self_test_v80(output_json=args.output_json)
        print(dumps_strict_rfc8259(res["discovery_summary"]))
        return 0 if bool(res["passed"]) else 1

    if args.smoke:
        res = run_stage1b_smoke_v80(regime=cfg.regime, output_json=args.output_json)
        print(dumps_strict_rfc8259({"smoke_passed": res["smoke_passed"], "diagnosis": res["diagnosis"]}))
        return 0 if bool(res["smoke_passed"]) else 1

    if args.live_hf:
        if not args.dev_manifest:
            raise ValueError("--live-hf requires --dev-manifest pointing to a verified dev-only manifest")
        rep = run_stage1b_live_discovery_v80(
            dev_manifest_path=args.dev_manifest,
            expected_manifest_sha256=args.expected_manifest_sha256,
            base_hf=args.base_hf,
            recipient_hf=args.recipient_hf,
            d4_hf=args.d4_hf,
            d7_hf=args.d7_hf,
            cfg=cfg,
            output_json=args.output_json,
        )
        print(dumps_strict_rfc8259({"diagnosis": rep["diagnosis"], "total_wall_sec": rep["total_wall_sec"]}))
        return 0

    parser.print_help()
    return 2
