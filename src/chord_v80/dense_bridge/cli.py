# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Stage 4 Dense Attention Bridge CLI, Lean #48 Theorem-Parity Self-Test, Smoke & Live HF Runner (`B01/B03/B04/B10`)."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import tempfile
import time
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from chord_v80.attention_anatomy.corpus import (
    MiniDenseGqaModelV80,
    _resolve_preload_immutable_revision_v80,
    _resolve_strict_immutable_revision_v80,
    build_multidecoy_sweep_batches_v80,
    load_real_4domain_corpus_v80,
    verify_global_16gram_disjointness_v80,
)
from chord_v80.dense_bridge.adaptive_frontier import select_adaptive_frontier_v80
from chord_v80.dense_bridge.arms import (
    CANONICAL_BRIDGE_ARMS_V80,
    DEFAULT_WIDTH_BUCKET_EDGES_V80,
    compute_bridge_arm_layer_output_v80,
)
from chord_v80.dense_bridge.diagnostics import evaluate_stage4_acceptance_gates_v80
from chord_v80.dense_bridge.minimax_math import (
    build_dyadic_moment_tree_v80,
    build_per_query_cover_v80,
    evaluate_certificate_bounds_v80,
    minimax_alpha_and_gap_v80,
    minimax_fitted_score_v80,
    minimax_slope_v80,
)
from chord_v80.dense_bridge.observatory import run_dense_bridge_ablation_v80
from chord_v80.dense_bridge.triton_bridge_kernels import (
    TRITON_BRIDGE_KERNEL_SRC,
    minimax_dyadic_bridge_attn_v80,
)
from chord_v80.hub.json_strict import atomic_write_text, dumps_strict_rfc8259
from chord_v80.hub.run_provenance import build_run_provenance_v80
from chord_v80.reasoning_anatomy import GPUMonitorThreadV80

__all__ = [
    "DENSE_BRIDGE_SCHEMA_V80",
    "run_fakecuda_4dtype_bridge_audit_v80",
    "run_live_hf_dense_bridge_v80",
    "run_self_test_v80",
    "run_smoke_v80",
]

DENSE_BRIDGE_SCHEMA_V80: str = "chord.v8_0.dense_attention_bridge.v1"


def run_fakecuda_4dtype_bridge_audit_v80() -> dict[str, Any]:
    """Strict 4-dtype (BF16/FP16/FP32/FP64) FakeCUDA dispatch audit: 0 traps, 0 `[B,H,T,T]`, 6/6 positive controls."""
    forbidden_ops = ("linalg", "aten.nonzero", "aten.bincount", "aten.lift_fresh", "aten._local_scalar_dense")

    class _BridgeFakeCudaGuard(TorchDispatchMode):
        def __init__(self, check_t: int | None = None) -> None:
            self.check_t = check_t
            self.op_count = 0
            self.violations: list[str] = []

        def __torch_dispatch__(self, func: Any, types_: Any, args: Any = (), kwargs: Any = None) -> Any:
            kwargs = kwargs or {}
            name = str(func)
            self.op_count += 1
            for bad in forbidden_ops:
                if bad in name:
                    self.violations.append(f"forbidden_op:{name}")
            if "aten._to_copy" in name and kwargs.get("device") is not None and str(kwargs["device"]) == "cpu":
                self.violations.append(f"cpu_transfer:{name}")
            out = func(*args, **(kwargs or {}))
            if self.check_t is not None:
                outs = out if isinstance(out, (tuple, list)) else (out,)
                for o in outs:
                    if (
                        isinstance(o, torch.Tensor)
                        and o.ndim == 4
                        and o.shape[-2] == self.check_t
                        and o.shape[-1] == self.check_t
                    ):
                        self.violations.append(f"quad_shape:{name}:{tuple(o.shape)}")
            return out

    controls_ok: dict[str, bool] = {}
    linalg_mod = importlib.import_module("torch.linalg")
    with FakeTensorMode():
        a_f = torch.empty((4, 4), device="cuda", dtype=torch.float32)
        for ctrl_name, ctrl_fn in (
            ("eigh", lambda: linalg_mod.eigh(a_f)),
            ("nonzero", lambda: torch.nonzero(a_f > 0)),
            ("bincount", lambda: torch.bincount(torch.zeros((4,), device="cuda", dtype=torch.int64))),
            ("item_sync", lambda: a_f[0, 0].item()),
            ("cpu_copy", lambda: a_f.to("cpu")),
            ("cholesky", lambda: linalg_mod.cholesky(a_f)),
        ):
            with _BridgeFakeCudaGuard() as gd_c:
                try:
                    ctrl_fn()
                except Exception:
                    pass
            controls_ok[ctrl_name] = len(gd_c.violations) >= 1

    violations_by_dt: dict[str, list[str]] = {}
    ops_by_dt: dict[str, int] = {}
    for dt_name, dt in (
        ("bf16", torch.bfloat16),
        ("fp16", torch.float16),
        ("fp32", torch.float32),
        ("fp64", torch.float64),
    ):
        viols: list[str] = []
        tot_ops = 0
        for t_s in (8, 48):
            with FakeTensorMode(), torch.device("cuda"):
                qf = torch.empty((1, 2, t_s, 16), device="cuda", dtype=dt)
                kf = torch.empty((1, 1, t_s, 16), device="cuda", dtype=dt)
                vf = torch.empty((1, 1, t_s, 16), device="cuda", dtype=dt)
                with _BridgeFakeCudaGuard(check_t=t_s) as gd:
                    for arm in ("A2", "A4", "A5", "A7", "A9"):
                        _ = compute_bridge_arm_layer_output_v80(
                            arm, qf, kf, vf,
                            layer_idx=0, anchor_layers=(0,), sink_len=2, local_window=8,
                            page_size=8, middle_b_open=2, anchor_b_open=2,
                            num_features_a9=16, use_cuda_graph=False, q_chunk=16,
                        )
                viols.extend(gd.violations)
                tot_ops += gd.op_count
        violations_by_dt[dt_name] = viols
        ops_by_dt[dt_name] = tot_ops

    passed = all(controls_ok.values()) and all(len(v) == 0 for v in violations_by_dt.values())
    return {
        "passed": passed,
        "positive_controls": controls_ok,
        "violations": violations_by_dt,
        "op_counts": ops_by_dt,
    }


@torch.no_grad()
def run_self_test_v80(device: str = "cpu") -> dict[str, Any]:
    """Tight FP64 theorem-parity self-test verifying Lean Module #48 certificates + 4-dtype FakeCUDA purity."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(20260801)

    d_grid = torch.tensor(
        [0.0, 1e-8, 1e-5, 1e-3, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0, 1000.0, 5000.0], device=dev, dtype=torch.float64
    )
    _, gap_v = minimax_alpha_and_gap_v80(d_grid)
    gap_bound_ok = bool((gap_v <= d_grid.square() / 8.0 + 1e-14).all().item())
    d_mod = torch.tensor([0.0, 1e-5, 0.5, 2.0], device=dev, dtype=torch.float64)
    s_mod = minimax_slope_v80(d_mod)
    g_direct = torch.log(s_mod) - 1.0 + 1.0 / s_mod
    _, g_stable = minimax_alpha_and_gap_v80(d_mod)
    gap_formula_err = float((g_direct - g_stable).abs().max().item())

    # Fit certificate & shift invariance on [l, l + D] + extreme L=x=0, D=5000 check (`B13`)
    lo_t = torch.tensor([-100.0, 0.0, 2000.0], device=dev, dtype=torch.float64)
    w_t = torch.tensor([0.0, 1.5, 4.0], device=dev, dtype=torch.float64)
    lam = torch.linspace(0.0, 1.0, 21, device=dev, dtype=torch.float64).unsqueeze(0)
    x_t = lo_t.unsqueeze(1) + w_t.unsqueeze(1) * lam
    fit_v = minimax_fitted_score_v80(lo_t.unsqueeze(1), w_t.unsqueeze(1), x_t)
    _, g_wt = minimax_alpha_and_gap_v80(w_t.unsqueeze(1))
    fit_max_excess = float(((fit_v - x_t).abs() - 0.5 * g_wt).max().item())
    shift_c = 137.25
    fit_shift = minimax_fitted_score_v80((lo_t + shift_c).unsqueeze(1), w_t.unsqueeze(1), x_t + shift_c)
    shift_inv_err = float((fit_shift - (fit_v + shift_c)).abs().max().item())
    fit_5k = float(
        minimax_fitted_score_v80(
            torch.zeros((), device=dev, dtype=torch.float64),
            torch.tensor(5000.0, device=dev, dtype=torch.float64),
            torch.zeros((), device=dev, dtype=torch.float64),
        ).item()
    )
    fit_5k_ok = abs(fit_5k - (-2495.2414034045)) < 1.0e-5

    # Lean `certify` + `momentEq` + `alignedExact` on genuine causal attention (FP64)
    q = (torch.randn((1, 2, 64, 16), generator=g, dtype=torch.float64) * 0.25).to(dev)
    k = (torch.randn((1, 1, 64, 16), generator=g, dtype=torch.float64) * 0.25).to(dev)
    v = torch.randn((1, 1, 64, 16), generator=g, dtype=torch.float64).to(dev)
    scale_f = 1.0 / math.sqrt(16.0)
    ke = k.repeat_interleave(2, dim=1)
    ve = v.repeat_interleave(2, dim=1)
    pos = torch.arange(64, device=dev)
    c_mask = pos[None, :] <= pos[:, None]
    sc = torch.matmul(q, ke.transpose(-1, -2)) * scale_f
    sc_m = torch.where(c_mask[None, None], sc, torch.full_like(sc, -float("inf")))
    lse_dense = torch.logsumexp(sc_m, dim=-1)
    o_dense = torch.matmul(torch.softmax(sc_m, dim=-1), ve)

    tree = build_dyadic_moment_tree_v80(k, v, sink_len=4, page_size=8, acc_dtype=torch.float64)
    cover = build_per_query_cover_v80(q_start=0, q_end=64, local_window=8, tree=tree, device=dev)
    frontier = select_adaptive_frontier_v80(q * scale_f, k, tree, cover, b_open=0)
    b_res = minimax_dyadic_bridge_attn_v80(q, k, v, tree, cover, frontier, use_cross_moment=True, use_cuda_graph=False)

    w_act = torch.where(frontier.closed_valid, frontier.closed_width.clamp_min(0.0), 0.0)
    max_w_row = w_act.amax(dim=-1)
    max_v_norm = torch.sqrt((ve * ve).sum(dim=-1)).amax(dim=-1, keepdim=True).expand(1, 2, 64)
    certs = evaluate_certificate_bounds_v80(max_w_row, max_v_norm)
    lse_err = (b_res["lse_out"] - lse_dense).abs()
    out_err = torch.sqrt(((b_res["o_out"] - o_dense) ** 2).sum(dim=-1))
    cert_lse_ok = bool((lse_err <= certs["eps"] + 1e-11).all().item())
    cert_out_ok = bool((out_err <= certs["out_ub"] + 1e-11).all().item())

    # Lean `alignedExact`: constant keys -> exact (< 1e-13)
    k_al = k[:, :, 0:1, :].expand_as(k).contiguous()
    sc_al = torch.where(
        c_mask[None, None],
        torch.matmul(q, k_al.repeat_interleave(2, dim=1).transpose(-1, -2)) * scale_f,
        torch.full_like(sc, -float("inf")),
    )
    o_al_dense = torch.matmul(torch.softmax(sc_al, dim=-1), ve)
    t_al = build_dyadic_moment_tree_v80(k_al, v, sink_len=4, page_size=8, acc_dtype=torch.float64)
    f_al = select_adaptive_frontier_v80(q * scale_f, k_al, t_al, cover, b_open=0)
    b_al = minimax_dyadic_bridge_attn_v80(q, k_al, v, t_al, cover, f_al, use_cross_moment=True, use_cuda_graph=False)
    aligned_exact_err = float((b_al["o_out"] - o_al_dense).abs().max().item())

    # Lean `wake` (0 FN on sharp remote peak!) & Sterbenz score-5,000 stability
    q_s = torch.zeros((1, 1, 64, 16), device=dev, dtype=torch.float64)
    k_s = torch.zeros((1, 1, 64, 16), device=dev, dtype=torch.float64)
    v_s = torch.ones((1, 1, 64, 16), device=dev, dtype=torch.float64)
    q_s[:, :, :, 0] = 200.0
    k_s[:, :, :, 0] = 100.0
    k_s[:, :, 12, 0] = 100.5
    t_s5 = build_dyadic_moment_tree_v80(k_s, v_s, sink_len=4, page_size=8, acc_dtype=torch.float64)
    c_s5 = build_per_query_cover_v80(q_start=0, q_end=64, local_window=8, tree=t_s5, device=dev)
    f_s5 = select_adaptive_frontier_v80(q_s * scale_f, k_s, t_s5, c_s5, b_open=2, tau_wake=0.20)
    b_s5 = minimax_dyadic_bridge_attn_v80(q_s, k_s, v_s, t_s5, c_s5, f_s5, use_cross_moment=True, use_cuda_graph=False)
    sterbenz_5k_finite = bool(
        torch.isfinite(b_s5["o_out"]).all().item() and torch.isfinite(b_s5["lse_out"]).all().item()
    )
    sterbenz_5k_err = float((b_s5["o_out"] - 1.0).abs().max().item())
    wake_triggered_on_needle = bool(f_s5.alarm_mask[0, 0, 63].item())

    fc_audit = run_fakecuda_4dtype_bridge_audit_v80()
    passed = (
        gap_bound_ok
        and gap_formula_err < 1e-14
        and fit_max_excess <= 1e-13
        and shift_inv_err < 1e-12
        and fit_5k_ok
        and cert_lse_ok
        and cert_out_ok
        and aligned_exact_err < 1e-13
        and sterbenz_5k_finite
        and sterbenz_5k_err < 1e-12
        and wake_triggered_on_needle
        and bool(fc_audit["passed"])
    )
    return {
        "schema_version": DENSE_BRIDGE_SCHEMA_V80, "synthetic_verification_only": True,
        "self_test_passed": passed, "gap_bound_ok": gap_bound_ok, "gap_formula_err": gap_formula_err,
        "fit_max_excess": fit_max_excess, "shift_inv_err": shift_inv_err, "fit_5k_ok": fit_5k_ok,
        "cert_lse_ok": cert_lse_ok, "cert_out_ok": cert_out_ok, "aligned_exact_err": aligned_exact_err,
        "sterbenz_5k_finite": sterbenz_5k_finite, "sterbenz_5k_err": sterbenz_5k_err,
        "wake_triggered_on_needle": wake_triggered_on_needle, "fakecuda_4dtype_audit": fc_audit,
        "triton_bridge_kernel_src_sha256": hashlib.sha256(TRITON_BRIDGE_KERNEL_SRC.encode()).hexdigest(),
    }


@torch.no_grad()
def run_smoke_v80(device: str = "cpu") -> dict[str, Any]:
    """Miniature synthetic 10-arm (`A0`–`A9`) smoke test on `MiniDenseGqaModelV80`."""
    dev = torch.device(device)
    torch.manual_seed(20260801)
    model = MiniDenseGqaModelV80(vocab_size=128, d_model=64, num_heads=4, num_kv_heads=2, n_layers=3).to(dev)
    g_sm = torch.Generator(device="cpu").manual_seed(20260801)
    eval_batches = {
        dom: torch.randint(1, 125, (1, 64), generator=g_sm, dtype=torch.int64).to(dev)
        for dom in ("prose", "code", "math", "multi_decoy_retrieval")
    }
    cal_batches = {
        dom: torch.randint(1, 125, (1, 64), generator=g_sm, dtype=torch.int64).to(dev)
        for dom in ("prose", "code", "math")
    }
    two_hop_t = torch.randint(1, 125, (1, 64), generator=g_sm, dtype=torch.int64).to(dev)
    res = run_dense_bridge_ablation_v80(
        model, eval_batches, cal_batches=cal_batches,
        retrieval_meta={"probe_mode": "competition", "query_pos": 63, "needle_pos": 10},
        two_hop_batch=two_hop_t,
        two_hop_meta={"probe_mode": "two_hop_associative", "query_pos": 63, "needle_pos": 10, "hop2_pos": 24},
        arms=CANONICAL_BRIDGE_ARMS_V80, sink_len=4, local_window=8, page_size=8,
        middle_b_open=2, anchor_b_open=4, num_features_a9=16, chunk_v=32, token_chunk=32, q_chunk=32,
        use_cuda_graph=False,
    )
    return {
        "schema_version": DENSE_BRIDGE_SCHEMA_V80, "synthetic_verification_only": True,
        "smoke_passed": True, "arms_evaluated": sorted(res["arms"].keys()),
        "a0_kl": res["arms"]["A0"]["mean_terminal_kl"], "a4_kl": res["arms"]["A4"]["mean_terminal_kl"],
        "a8_kl": res["arms"]["A8"]["mean_terminal_kl"],
        "sound_alarm_fn_total": res["diagnostics"]["sound_alarm_fn_total"],
        "exact_cell_parity_ok": res["exact_cell_parity_ok"], "acceptance_gates": res["acceptance_gates"],
    }


_WT_H1_RE = re.compile(r"^=\s+[^=].*\s+=$")


def _group_wikitext_articles_v80(rows: Sequence[str]) -> list[str]:
    """Group WikiText rows strictly into whole articles started by level-1 `= Title =` headers (`B10`)."""
    arts: list[list[str]] = []
    for r in rows:
        ln = str(r).strip()
        if not ln:
            continue
        if _WT_H1_RE.match(ln):
            arts.append([ln])
        elif arts:
            arts[-1].append(ln)
    return ["\n".join(a) for a in arts]


def _split_jsonl_cal_eval_docs_v80(corpus_jsonl: Path) -> tuple[Path, Path, list[str]]:
    """Mandatory document-level split of JSONL corpus before packing (`B04/B10`: `>= 2` docs/domain)."""
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for line in corpus_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            by_dom.setdefault(str(rec.get("domain", "")), []).append(rec)
    req_doms = ("prose", "code", "math", "multi_decoy_retrieval")
    short = {d: len(by_dom.get(d, [])) for d in req_doms if len(by_dom.get(d, [])) < 2}
    if short:
        raise ValueError(f"cal_batch_size > 0 requires >= 2 docs/domain for document-level split (`B10`); got {short}")
    tmp_dir = Path(tempfile.mkdtemp(prefix="chord_v80_docsplit_"))
    cal_p, eval_p = tmp_dir / "cal.jsonl", tmp_dir / "eval.jsonl"
    cal_lines, eval_lines, two_hop_docs = [], [], []
    for dom, recs in by_dom.items():
        mid = max(1, len(recs) // 2)
        if dom in ("prose", "code", "math"):
            cal_lines.extend(json.dumps(r) for r in recs[:mid])
            eval_lines.extend(json.dumps(r) for r in recs[mid:])
        else:
            dumped_md = [json.dumps(r) for r in recs[:mid]]
            cal_lines.extend(dumped_md)
            eval_lines.extend(dumped_md)
            two_hop_docs.extend(str(r.get("text", "")) for r in recs[mid:])
    cal_p.write_text("\n".join(cal_lines) + "\n", encoding="utf-8")
    eval_p.write_text("\n".join(eval_lines) + "\n", encoding="utf-8")
    return cal_p, eval_p, two_hop_docs


def _build_hf_doc_disjoint_jsonl_v80() -> tuple[Path, Path, list[str]]:
    """Build mandatory whole-article disjoint `cal`/`eval`/`two_hop` splits from HF datasets (`B10`)."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    wt_raw = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_arts = _group_wikitext_articles_v80([str(r.get("text", "")) for r in wt_raw])
    if len(wt_arts) < 4:
        raise ValueError(f"WikiText requires >= 4 whole articles for document-level split (`B10`); got {len(wt_arts)}")
    wt_mid = len(wt_arts) // 2
    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    dom_docs = (
        ("prose", wt_arts[:wt_mid]),
        ("code", [f"{r.get('text', r.get('prompt', ''))}\n{r.get('code', '')}" for r in mbpp]),
        ("math", [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in gsm]),
        ("multi_decoy_retrieval", wt_arts[wt_mid:]),
    )
    merged_p = Path(tempfile.mkdtemp(prefix="chord_v80_hf_docsplit_")) / "hf_all.jsonl"
    merged_p.write_text(
        "\n".join(json.dumps({"domain": dom, "text": txt}) for dom, docs in dom_docs for txt in docs) + "\n",
        encoding="utf-8",
    )
    return _split_jsonl_cal_eval_docs_v80(merged_p)


def _filter_hf_eval_16gram_clean_v80(
    tok: Any, cal_batches: dict[str, torch.Tensor], eval_jsonl: Path, *,
    seq_len: int, batch_size: int, ngram: int = 16,
) -> Path:
    """Drop HF `eval` docs whose packed intra-row `ngram` hits `cal`/other splits (exact prefix + row bounds)."""
    sl = int(seq_len)
    need_tokens = int(batch_size) * sl
    seen: dict[tuple[int, ...], str] = {}
    for dom_c, t_c in cal_batches.items():
        tag_c = f"cal_{dom_c}"
        for row in t_c.detach().to("cpu", dtype=torch.int64).reshape(-1, int(t_c.shape[-1])).tolist():
            for i in range(max(0, len(row) - ngram + 1)):
                seen[tuple(row[i : i + ngram])] = tag_c
    tails: dict[str, list[int]] = {}
    tok_cnt: dict[str, int] = {}
    kept: list[str] = []
    for raw in eval_jsonl.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        rec = json.loads(raw)
        dom, txt = str(rec.get("domain", "")), str(rec.get("text", ""))
        if dom not in ("prose", "code", "math"):
            kept.append(raw)
            continue
        pos = tok_cnt.get(dom, 0)
        if not txt.strip() or pos >= need_tokens:
            continue
        used = [int(i) for i in tok.encode(txt, add_special_tokens=False)][: need_tokens - pos]
        ngs: list[tuple[int, ...]] = []
        seg_tail, off, u_idx, u_len = tails.get(dom, []), pos % sl, 0, len(used)
        while u_idx < u_len:
            take = min(sl - off, u_len - u_idx)
            seg = seg_tail + used[u_idx : u_idx + take]
            for i in range(max(0, len(seg) - ngram + 1)):
                ngs.append(tuple(seg[i : i + ngram]))
            off += take
            u_idx += take
            if off == sl:
                off, seg_tail = 0, []
            else:
                seg_tail = seg[-(ngram - 1) :]
        tag_e = f"eval_{dom}"
        if any((prev := seen.get(g)) is not None and prev != tag_e for g in ngs):
            continue
        for g in ngs:
            seen[g] = tag_e
        tails[dom], tok_cnt[dom] = seg_tail, pos + u_len
        kept.append(raw)
    out_p = eval_jsonl.parent / "eval_dedup.jsonl"
    out_p.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return out_p


@torch.no_grad()
def run_live_hf_dense_bridge_v80(
    *, model_id: str, model_revision: str | None = None, device: str = "cuda", dtype_str: str = "bfloat16",
    seq_len: int = 4096, eval_batch_size: int = 1, cal_batch_size: int = 1, num_decoys: int = 8,
    arms: Sequence[str] = CANONICAL_BRIDGE_ARMS_V80, sink_len: int = 4, local_windows: Sequence[int] = (64, 256),
    page_size: int = 16, middle_b_open: int = 32, anchor_b_open: int = 64, tau_wake: float = 0.20,
    bucket_edges: tuple[float, ...] = DEFAULT_WIDTH_BUCKET_EDGES_V80, calib_eta: float = 2.0,
    num_features_a9: int = 64, chunk_v: int = 4096, token_chunk: int = 512, q_chunk: int = 128,
    corpus_jsonl: Path | None = None, output_path: Path | None = None, monitor_interval_s: float = 10.0,
) -> dict[str, Any]:
    """CUDA-only fail-closed live HF Stage 4 10-arm Dense Attention Bridge evaluation (`B01/B03/B04/B10`)."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError(f"Live HF dense bridge requires physical CUDA GPU (AGENTS.md Rule 1); got device={device!r}")
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype_str!r}; expected one of {tuple(dtype_map.keys())}")
    dt = dtype_map[dtype_str]
    dev = torch.device(device)
    preload_rev, preload_arg = _resolve_preload_immutable_revision_v80(model_id, model_revision)

    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-untyped]

    tok = AutoTokenizer.from_pretrained(model_id, revision=preload_arg)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=preload_arg, dtype=dt, attn_implementation="sdpa"
    ).to(dev)
    model.eval()
    resolved_rev = _resolve_strict_immutable_revision_v80(model_id, model, preload_rev)

    eval_bs = max(1, int(eval_batch_size))
    cal_bs = max(0, int(cal_batch_size))
    two_hop_docs: list[str] | None = None
    if cal_bs > 0:
        cal_jsonl, eval_jsonl, two_hop_docs = (
            _split_jsonl_cal_eval_docs_v80(corpus_jsonl)
            if corpus_jsonl is not None
            else _build_hf_doc_disjoint_jsonl_v80()
        )
        cal_raw, _, _ = load_real_4domain_corpus_v80(
            tok, seq_len=int(seq_len), batch_size=cal_bs, num_decoys=int(num_decoys),
            device=dev, corpus_jsonl=cal_jsonl,
        )
        cal_batches = {dom: t for dom, t in cal_raw.items() if dom != "multi_decoy_retrieval"}
        if corpus_jsonl is None:
            eval_jsonl = _filter_hf_eval_16gram_clean_v80(
                tok, cal_batches, eval_jsonl, seq_len=int(seq_len), batch_size=eval_bs
            )
        eval_batches, ret_meta, _ = load_real_4domain_corpus_v80(
            tok, seq_len=int(seq_len), batch_size=eval_bs, num_decoys=int(num_decoys),
            decoy_sweep_counts=(int(num_decoys),), device=dev, corpus_jsonl=eval_jsonl,
        )
        split_mode = "document_level_before_packing"
    else:
        eval_src = corpus_jsonl
        if corpus_jsonl is None:
            _, eval_src, two_hop_docs = _build_hf_doc_disjoint_jsonl_v80()
        else:
            recs = [json.loads(ln) for ln in corpus_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            md_r = [r for r in recs if str(r.get("domain", "")) == "multi_decoy_retrieval"]
            if len(md_r) < 2:
                raise ValueError(
                    f"multi_decoy_retrieval requires >= 2 docs for disjoint two_hop split (`B04/B10`); got {len(md_r)}"
                )
            mid_m = len(md_r) // 2
            kept = [r for r in recs if str(r.get("domain", "")) != "multi_decoy_retrieval"] + md_r[:mid_m]
            eval_src = Path(tempfile.mkdtemp(prefix="chord_v80_evalsplit_")) / "eval_only.jsonl"
            eval_src.write_text("\n".join(json.dumps(r) for r in kept) + "\n", encoding="utf-8")
            two_hop_docs = [str(r.get("text", "")) for r in md_r[mid_m:]]
        eval_batches, ret_meta, _ = load_real_4domain_corpus_v80(
            tok, seq_len=int(seq_len), batch_size=eval_bs, num_decoys=int(num_decoys),
            decoy_sweep_counts=(int(num_decoys),), device=dev, corpus_jsonl=eval_src,
        )
        cal_batches, split_mode = {}, "eval_only_no_calibration"

    if "two_hop_associative" not in ret_meta:
        raise RuntimeError("Missing distinct two_hop_associative probe in corpus metadata (`B04` fail-closed)")
    th_dev = eval_batches["multi_decoy_retrieval"].device
    two_hop_raw, two_hop_meta = build_multidecoy_sweep_batches_v80(
        tok, two_hop_docs, seq_len=int(seq_len), decoy_counts=(), batch_size=eval_bs, device=th_dev
    )["two_hop_associative"]
    two_hop_batch = two_hop_raw[:eval_bs]

    disj_map: dict[str, torch.Tensor] = {f"eval_{d}": t for d, t in eval_batches.items()}
    for dom, t in cal_batches.items():
        disj_map[f"cal_{dom}"] = t
    disj_map["eval_two_hop_associative"] = two_hop_batch
    disj = verify_global_16gram_disjointness_v80(disj_map)
    if not disj["disjoint_ok"]:
        raise RuntimeError(f"Calibration/Evaluation corpus 16-gram overlap detected: {disj}")

    st_parity = run_self_test_v80(device="cpu")
    self_test_ok = bool(st_parity["self_test_passed"])

    t_start = time.perf_counter()
    mon_ctx: Any = (
        GPUMonitorThreadV80(
            interval_s=float(monitor_interval_s), low_gpu_util_threshold_pct=20.0, strict_stop_and_fix=True
        )
        if dev.type == "cuda" else nullcontext(None)
    )
    window_reports: dict[str, Any] = {}
    with mon_ctx as mon:
        for w_val in local_windows:
            wi = int(w_val)
            rep_w = run_dense_bridge_ablation_v80(
                model, eval_batches, cal_batches=cal_batches if cal_batches else None,
                retrieval_meta=ret_meta, two_hop_batch=two_hop_batch, two_hop_meta=two_hop_meta,
                arms=arms, sink_len=int(sink_len), local_window=wi, page_size=int(page_size),
                middle_b_open=int(middle_b_open), anchor_b_open=int(anchor_b_open),
                tau_wake=float(tau_wake), bucket_edges=bucket_edges, calib_eta=float(calib_eta),
                num_features_a9=int(num_features_a9), chunk_v=int(chunk_v), token_chunk=int(token_chunk),
                q_chunk=int(q_chunk), monitor=mon, progress_label=f"W={wi}",
            )
            rep_w["exact_cell_parity_ok"] = bool(rep_w["exact_cell_parity_ok"] and self_test_ok)
            rep_w["acceptance_gates"] = evaluate_stage4_acceptance_gates_v80(rep_w)
            window_reports[f"W{wi}"] = rep_w
            if output_path is not None:
                part_payload = {
                    "schema_version": DENSE_BRIDGE_SCHEMA_V80, "partial_checkpoint": True,
                    "completed_windows": list(window_reports.keys()), "model_id": model_id,
                    "model_revision": resolved_rev, "window_reports": window_reports,
                }
                atomic_write_text(Path(f"{output_path}.partial.json"), dumps_strict_rfc8259(part_payload))
        gpu_telemetry: dict[str, Any] = (
            {
                "samples": list(mon.samples), "step_timings": list(mon.step_timings),
                "stop_and_fix_triggered": bool(mon.stop_and_fix_triggered),
                "stop_and_fix_alerts": list(mon.stop_and_fix_alerts),
            }
            if mon is not None else {}
        )

    primary_key = f"W{int(local_windows[0])}"
    pkg_dir = Path(__file__).resolve().parent
    facade_path = pkg_dir.parents[2] / "benchmarks" / "v7_0_transport" / "dense_attention_bridge_v80.py"
    src_paths = sorted(pkg_dir.glob("*.py")) + ([facade_path] if facade_path.is_file() else [])
    prov = build_run_provenance_v80(
        source_paths=src_paths, model_id=model_id, model_revision=resolved_rev,
        dataset_splits=disj["split_hashes"],
        extra={
            "schema_version": DENSE_BRIDGE_SCHEMA_V80, "requested_model_revision": model_revision,
            "resolved_commit_hash": resolved_rev, "seq_len": int(seq_len), "eval_batch_size": eval_bs,
            "cal_batch_size": cal_bs, "cal_eval_split_mode": split_mode,
            "local_windows": [int(w) for w in local_windows], "arms": list(arms),
            "triton_bridge_kernel_src_sha256": st_parity["triton_bridge_kernel_src_sha256"],
        },
    )
    payload: dict[str, Any] = {
        "schema_version": DENSE_BRIDGE_SCHEMA_V80, "synthetic_verification_only": False,
        "model_id": model_id, "model_revision": resolved_rev, "dtype": dtype_str, "seq_len": int(seq_len),
        "eval_batch_size": eval_bs, "cal_batch_size": cal_bs, "cal_eval_split_mode": split_mode,
        "corpus_disjointness": disj, "primary_window": primary_key,
        "primary_report": window_reports[primary_key], "window_reports": window_reports,
        "self_test_parity_ok": self_test_ok, "gpu_telemetry": gpu_telemetry,
        "total_elapsed_s": time.perf_counter() - t_start, "run_provenance": prov,
    }
    if output_path is not None:
        atomic_write_text(Path(output_path), dumps_strict_rfc8259(payload))
    return payload
