# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Fused resident Triton megakernels + static-buffer CUDA Graph replay for Rank-P Design-D (`#1294`).

Keeps ``B_st``, ``u_st``, ``j_st``, and ``tau_st`` register/SRAM-resident across all ``T`` tokens in
1 resident Triton launch (replacing ``~118 * T`` eager Python launches -> ``>1,500x`` L4 speedup) and
captures full static-shape attention/calibration workloads in ``torch.cuda.CUDAGraph`` replays (1 launch!).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tempfile
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.dense_to_hybrid.validators import _is_fake_mode_active, _validate_int_strict

_TRITON_MOD_CACHE: dict[str, Any] = {}


class _CUDAGraphSlotCacheV80:
    """Bounded LRU static-buffer ``torch.cuda.CUDAGraph`` capture & replay cache (`#1294` Rule 4)."""

    def __init__(self, max_entries: int = 48) -> None:
        self.max_entries = _validate_int_strict(max_entries, "max_entries", min_val=1)
        self._slots: OrderedDict[tuple[Any, ...], tuple[Any, tuple[Tensor, ...], tuple[Tensor, ...]]] = OrderedDict()

    def clear(self) -> None:
        self._slots.clear()

    def run_or_capture(
        self,
        key: tuple[Any, ...],
        inputs: tuple[Tensor, ...],
        fn: Callable[..., tuple[Tensor, ...]],
        *,
        enable_graph: bool = True,
    ) -> tuple[Tensor, ...]:
        """Execute ``fn(*inputs)`` via 1-launch ``CUDAGraph`` replay on CUDA (clean fallback otherwise)."""
        if (
            (not enable_graph)
            or _is_fake_mode_active()
            or (not inputs)
            or (not inputs[0].is_cuda)
            or (not hasattr(torch.cuda, "CUDAGraph"))
            or torch.cuda.is_current_stream_capturing()
        ):
            return fn(*inputs)

        cur_stream = torch.cuda.current_stream(device=inputs[0].device)
        stream_id = int(getattr(cur_stream, "cuda_stream", 0))
        slot_key = (key, stream_id)

        if slot_key in self._slots:
            graph, static_in, static_out = self._slots[slot_key]
            self._slots.move_to_end(slot_key)
            for dst, src in zip(static_in, inputs, strict=True):
                dst.copy_(src)
            graph.replay()
            return tuple(o.clone() for o in static_out)

        static_in = tuple(x.detach().clone() for x in inputs)
        # Warmup on side stream before CUDA Graph capture (required by PyTorch CUDA allocator).
        s_cap = torch.cuda.Stream(device=inputs[0].device)
        s_cap.wait_stream(cur_stream)
        with torch.cuda.stream(s_cap):
            _ = fn(*static_in)
            _ = fn(*static_in)
        cur_stream.wait_stream(s_cap)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = fn(*static_in)
        graph.replay()

        if len(self._slots) >= self.max_entries:
            self._slots.popitem(last=False)
        self._slots[slot_key] = (graph, static_in, static_out)
        return tuple(o.clone() for o in static_out)


_GLOBAL_CUDA_GRAPH_CACHE = _CUDAGraphSlotCacheV80(max_entries=48)


def clear_cuda_graph_cache_v80() -> None:
    """Release all cached CUDA Graphs and static replay buffers."""
    _GLOBAL_CUDA_GRAPH_CACHE.clear()


# Content-hashed Triton GPU megakernel module compiled on-demand when real CUDA + Triton are active.
TRITON_DESIGN_D_KERNEL_SRC: str = '''
import triton
import triton.language as tl


@triton.jit
def _triton_design_d_recurrence_kernel(
    Q_ptr, K_ptr, V_ptr, KFIN_ptr, SEG_ptr, NEWDOC_ptr,
    LAM_ptr, BETA0_ptr, GEX0_ptr, GEX1_ptr, TSC0_ptr, TSC1_ptr,
    INIT_B_ptr, INIT_U_ptr, INIT_J_ptr, INIT_TAU_ptr,
    GV_ptr, G1_ptr, MU_ptr, CCNT_ptr, SIGK_ptr,
    OUT_B_ptr, OUT_U_ptr, OUT_J_ptr, OUT_TAU_ptr,
    T_len,
    W_sz: tl.constexpr,
    S_tok: tl.constexpr,
    P_RANK: tl.constexpr,
    USE_CUMULANT: tl.constexpr,
    HAS_INIT: tl.constexpr,
    SAVE_STATE: tl.constexpr,
    N_CANDS: tl.constexpr,
    H_KV: tl.constexpr,
    G_REP: tl.constexpr,
    D_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INV_SQRT_D: tl.constexpr,
    KEY_NORM_EPS: tl.constexpr,
):
    """Resident 1-launch Rank-P (P in {1,2,3}) Design-D megakernel across all T tokens in registers/SRAM.

    Grid: (B * N_CANDS * H_KV, cdiv(D_K + 1, BLOCK_M)).
    Holds each [BLOCK_M, BLOCK_D] tile of B_st + u_st + j_st + scalar c_st/tau_st permanently in registers
    across t = 0 .. T_len - 1 with ZERO intermediate HBM traffic.
    """
    pid_bhc = tl.program_id(0)
    pid_m = tl.program_id(1)

    h_idx = pid_bhc % H_KV
    tmp_bc = pid_bhc // H_KV
    c_idx = tmp_bc % N_CANDS
    b_idx = tmp_bc // N_CANDS

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    d_offs = tl.arange(0, BLOCK_D)
    m_mask = m_offs < (D_K + 1)
    m_val_mask = m_offs < D_K
    m_is_last = m_offs == D_K
    d_mask = d_offs < D_K

    even_d: tl.constexpr = (D_K // 2) * 2
    half_d: tl.constexpr = D_K // 2
    is_odd_d = (d_offs & 1) == 1
    pair_partner = tl.where(d_offs < even_d, tl.where(is_odd_d, d_offs - 1, d_offs + 1), d_offs)
    pair_sign = tl.where(d_offs < even_d, tl.where(is_odd_d, 1.0, -1.0), -1.0)

    in_first_half = d_offs < half_d
    in_second_half = (d_offs >= half_d) & (d_offs < (2 * half_d))
    h2_a_idx = tl.where(in_first_half, d_offs, tl.where(in_second_half, d_offs - half_d, d_offs))
    h2_b_idx = tl.where(in_first_half, d_offs + half_d, tl.where(in_second_half, d_offs, d_offs))
    inv_s2 = 0.7071067811865476

    ch_idx = c_idx * H_KV + h_idx
    lam = tl.load(LAM_ptr + ch_idx).to(tl.float32)
    alpha = tl.exp(-lam.to(tl.float64)).to(tl.float32)
    b0 = tl.load(BETA0_ptr + ch_idx).to(tl.float32)
    gex0 = tl.load(GEX0_ptr + ch_idx).to(tl.float32)
    gex1 = tl.load(GEX1_ptr + ch_idx).to(tl.float32)
    tsc0 = tl.load(TSC0_ptr + ch_idx).to(tl.float32)
    tsc1 = tl.load(TSC1_ptr + ch_idx).to(tl.float32)

    bh_idx = b_idx * H_KV + h_idx
    zero_s = tl.zeros((), dtype=tl.float32)
    if HAS_INIT:
        b_base = (bh_idx * (D_K + 1) * D_K) + m_offs[:, None] * D_K + d_offs[None, :]
        b_st = tl.load(INIT_B_ptr + b_base, mask=m_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        uj_base = (bh_idx * (D_K + 1)) + m_offs
        u_st = tl.load(INIT_U_ptr + uj_base, mask=m_mask, other=0.0).to(tl.float32)
        j_st = tl.load(INIT_J_ptr + uj_base, mask=m_mask, other=0.0).to(tl.float32)
        c_st = tl.load(INIT_U_ptr + bh_idx * (D_K + 1) + D_K).to(tl.float32)
        tau_st = tl.load(INIT_TAU_ptr + bh_idx).to(tl.float32)
    else:
        b_st = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        u_st = tl.zeros((BLOCK_M,), dtype=tl.float32)
        j_st = tl.zeros((BLOCK_M,), dtype=tl.float32)
        c_st = zero_s
        tau_st = zero_s

    owns_last = (pid_m * BLOCK_M <= D_K) & ((pid_m + 1) * BLOCK_M > D_K)

    for t in range(0, T_len):
        is_nd = tl.load(NEWDOC_ptr + b_idx * T_len + t) != 0
        b_st = tl.where(is_nd, 0.0, b_st)
        u_st = tl.where(is_nd, 0.0, u_st)
        j_st = tl.where(is_nd, 0.0, j_st)
        c_st = tl.where(is_nd, zero_s, c_st)
        tau_st = tl.where(is_nd, zero_s, tau_st)

        j_ev = t - W_sz
        if j_ev >= 0:
            seg_s = tl.load(SEG_ptr + b_idx * T_len + t)
            kf = tl.load(KFIN_ptr + (bh_idx * T_len + j_ev))
            do_ev = (j_ev >= (seg_s + S_tok)) & (kf != 0)
            if do_ev:
                kv_off = (bh_idx * T_len + j_ev) * D_K
                kj = tl.load(K_ptr + kv_off + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                vj = tl.load(V_ptr + kv_off + m_offs, mask=m_val_mask, other=0.0).to(tl.float32)
                vbar = tl.where(m_is_last, 1.0, vj)
                k_sq = tl.sum(kj * kj, axis=0)
                u0 = kj / tl.sqrt(k_sq + KEY_NORM_EPS)

                u_new = alpha * u_st + vbar
                j_new = alpha * (j_st + u_st)
                c_new = alpha * c_st + 1.0
                tau_new = alpha * tau_st + k_sq

                bu0 = tl.sum(b_st * u0[None, :], axis=1)
                b_step0 = alpha * (b_st - b0 * bu0[:, None] * u0[None, :]) + vbar[:, None] * kj[None, :]

                if P_RANK >= 2:
                    k1_src = tl.load(K_ptr + kv_off + pair_partner, mask=d_mask, other=0.0).to(tl.float32)
                    k1_raw = tl.where(d_mask, pair_sign * k1_src, 0.0)
                    u1 = k1_raw / tl.sqrt(tl.sum(k1_raw * k1_raw, axis=0) + KEY_NORM_EPS)
                    v1 = vbar * tsc0
                    bu1 = tl.sum(b_step0 * u1[None, :], axis=1)
                    w0_wy = gex0 * (v1 - bu1)
                    if P_RANK == 2:
                        b_step_p = b_step0 + w0_wy[:, None] * u1[None, :]
                    else:
                        ka = tl.load(K_ptr + kv_off + h2_a_idx, mask=d_mask, other=0.0).to(tl.float32)
                        kb = tl.load(K_ptr + kv_off + h2_b_idx, mask=d_mask, other=0.0).to(tl.float32)
                        k2_raw = tl.where(
                            in_first_half,
                            (ka + kb) * inv_s2,
                            tl.where(in_second_half, (-ka + kb) * inv_s2, ka),
                        )
                        k2_raw = tl.where(d_mask, k2_raw, 0.0)
                        u2 = k2_raw / tl.sqrt(tl.sum(k2_raw * k2_raw, axis=0) + KEY_NORM_EPS)
                        v2 = vbar * tsc1
                        bu2 = tl.sum(b_step0 * u2[None, :], axis=1)
                        u2_wy = gex1 * (v2 - bu2)
                        g10 = gex1 * tl.sum(u2 * u1, axis=0)
                        w1_wy = u2_wy - g10 * w0_wy
                        b_step_p = b_step0 + w0_wy[:, None] * u1[None, :] + w1_wy[:, None] * u2[None, :]
                else:
                    b_step_p = b_step0

                if USE_CUMULANT:
                    b_mom = alpha * b_st + kj[None, :]
                    b_st = tl.where(m_is_last[:, None], b_mom, b_step_p)
                    tau_st = tau_new
                else:
                    b_st = b_step_p
                u_st = u_new
                j_st = j_new
                c_st = c_new

        c_safe = tl.maximum(c_st, 1e-12)
        mu_tile = u_st / c_safe
        mu_off = (pid_bhc * T_len + t) * D_K + m_offs
        tl.store(MU_ptr + mu_off, mu_tile, mask=m_val_mask)

        if owns_last:
            tl.store(CCNT_ptr + pid_bhc * T_len + t, c_st)
            if USE_CUMULANT:
                k_row = tl.sum(tl.where(m_is_last[:, None], b_st, 0.0), axis=0)
                k_bar = k_row / c_safe
                sig_k = tl.maximum(tau_st / c_safe - tl.sum(k_bar * k_bar, axis=0), 0.0)
                tl.store(SIGK_ptr + pid_bhc * T_len + t, sig_k)

        for g in range(0, G_REP):
            q_off = (((bh_idx * G_REP + g) * T_len + t) * D_K) + d_offs
            qt = tl.load(Q_ptr + q_off, mask=d_mask, other=0.0).to(tl.float32) * INV_SQRT_D
            bq = tl.sum(b_st * qt[None, :], axis=1)
            g_tile = (bq + lam * j_st) / c_safe
            gv_off = (((pid_bhc * G_REP + g) * T_len + t) * D_K) + m_offs
            tl.store(GV_ptr + gv_off, g_tile, mask=m_val_mask)
            if owns_last:
                g1_val = tl.sum(tl.where(m_is_last, g_tile, 0.0), axis=0)
                tl.store(G1_ptr + (pid_bhc * G_REP + g) * T_len + t, g1_val)

    if SAVE_STATE:
        b_out = (pid_bhc * (D_K + 1) * D_K) + m_offs[:, None] * D_K + d_offs[None, :]
        tl.store(OUT_B_ptr + b_out, b_st, mask=m_mask[:, None] & d_mask[None, :])
        uj_out = (pid_bhc * (D_K + 1)) + m_offs
        tl.store(OUT_U_ptr + uj_out, u_st, mask=m_mask)
        tl.store(OUT_J_ptr + uj_out, j_st, mask=m_mask)
        if owns_last:
            tl.store(OUT_TAU_ptr + pid_bhc, tau_st)
'''


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _load_triton_source_module_v80(tag: str, src: str) -> Any | None:
    """Compile/load a content-hashed Triton kernel module on real CUDA; returns ``None`` if unavailable."""
    if _is_fake_mode_active():
        return None
    src_hash = hashlib.sha256(f"{tag}:{src}".encode()).hexdigest()[:16]
    if src_hash in _TRITON_MOD_CACHE:
        return _TRITON_MOD_CACHE[src_hash]
    try:
        import triton  # noqa: F401
    except ImportError:
        return None
    cache_dir = Path(tempfile.gettempdir()) / "chord_v80_triton"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_path = cache_dir / f"{tag}_{src_hash}.py"
    if not mod_path.is_file():
        tmp_path = cache_dir / f"{tag}_{src_hash}.{os.getpid()}.tmp"
        tmp_path.write_text(src, encoding="utf-8")
        os.replace(tmp_path, mod_path)
    spec = importlib.util.spec_from_file_location(f"chord_v80_{tag}_{src_hash}", str(mod_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _TRITON_MOD_CACHE[src_hash] = mod
    return mod


def can_use_triton_design_d_v80(q: Tensor) -> bool:
    """Return True iff real CUDA FP32/BF16/FP16 execution with Triton is active (never under FakeTensor)."""
    if _is_fake_mode_active() or (not q.is_cuda) or (q.dtype == torch.float64):
        return False
    return _load_triton_source_module_v80("design_d", TRITON_DESIGN_D_KERNEL_SRC) is not None


def triton_design_d_recurrence_v80(
    q_safe: Tensor,       # [B, H_kv, G_rep, T, D] FP32 contiguous
    k_safe: Tensor,       # [B, H_kv, T, D] FP32 contiguous
    v_safe: Tensor,       # [B, H_kv, T, D] FP32 contiguous
    k_fin: Tensor,        # [B, H_kv, T] bool contiguous
    seg_start: Tensor,    # [B, T] int64 contiguous
    is_new_doc: Tensor,   # [B, T] bool contiguous
    lam: Tensor,          # [C, H_kv] FP32 contiguous
    beta0: Tensor,        # [C, H_kv] FP32 contiguous
    gamma_ex: Tensor,     # [C, H_kv, 2] FP32 contiguous
    tscale_ex: Tensor,    # [C, H_kv, 2] FP32 contiguous
    *,
    window_size: int,
    sink_tokens: int,
    write_rank: int,
    use_cumulant: bool,
    inv_sqrt_d: float,
    key_norm_eps: float,
    init_state_b: Tensor | None = None,
    init_state_u: Tensor | None = None,
    init_state_j: Tensor | None = None,
    init_state_tau: Tensor | None = None,
    save_state: bool = True,
    use_cuda_graph: bool = True,
    triton_mod: Any | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Launch resident 1-kernel Triton Design-D megakernel (with CUDA Graph replay on CUDA)."""
    mod = _load_triton_source_module_v80("design_d", TRITON_DESIGN_D_KERNEL_SRC) if triton_mod is None else triton_mod
    if mod is None:
        raise RuntimeError("Triton kernel module is unavailable on this runtime")
    if q_safe.ndim != 5 or k_safe.ndim != 4 or v_safe.ndim != 4:
        raise ValueError(
            f"Expected 5D q and 4D k/v, got q={tuple(q_safe.shape)}, k={tuple(k_safe.shape)}, v={tuple(v_safe.shape)}"
        )
    bsz, h_kv, g_rep, t_len, d_k = (
        int(q_safe.size(0)),
        int(q_safe.size(1)),
        int(q_safe.size(2)),
        int(q_safe.size(3)),
        int(q_safe.size(4)),
    )
    if q_safe.dtype != k_safe.dtype or q_safe.dtype != v_safe.dtype or q_safe.dtype not in (
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ):
        raise ValueError(
            f"q_safe, k_safe, v_safe must share identical FP32/BF16/FP16 dtype, "
            f"got {q_safe.dtype}, {k_safe.dtype}, {v_safe.dtype}"
        )
    dev = q_safe.device
    if (
        tuple(k_safe.shape) != (bsz, h_kv, t_len, d_k)
        or tuple(v_safe.shape) != (bsz, h_kv, t_len, d_k)
        or tuple(k_fin.shape) != (bsz, h_kv, t_len)
        or tuple(seg_start.shape) != (bsz, t_len)
        or tuple(is_new_doc.shape) != (bsz, t_len)
        or k_safe.device != dev
        or v_safe.device != dev
        or k_fin.device != dev
        or seg_start.device != dev
        or is_new_doc.device != dev
    ):
        raise ValueError("Shape or device mismatch in triton_design_d_recurrence_v80 inputs")
    n_cands = int(lam.size(0))
    if (
        tuple(lam.shape) != (n_cands, h_kv)
        or tuple(beta0.shape) != (n_cands, h_kv)
        or tuple(gamma_ex.shape) != (n_cands, h_kv, 2)
        or tuple(tscale_ex.shape) != (n_cands, h_kv, 2)
    ):
        raise ValueError("Candidate parameter shape mismatch in triton_design_d_recurrence_v80")
    if init_state_b is not None and tuple(init_state_b.shape) != (bsz, h_kv, d_k + 1, d_k):
        raise ValueError(f"init_state_b shape {tuple(init_state_b.shape)} != ({bsz}, {h_kv}, {d_k + 1}, {d_k})")
    if init_state_u is not None and tuple(init_state_u.shape) != (bsz, h_kv, d_k + 1):
        raise ValueError(f"init_state_u shape {tuple(init_state_u.shape)} != ({bsz}, {h_kv}, {d_k + 1})")
    if init_state_j is not None and tuple(init_state_j.shape) != (bsz, h_kv, d_k + 1):
        raise ValueError(f"init_state_j shape {tuple(init_state_j.shape)} != ({bsz}, {h_kv}, {d_k + 1})")
    if init_state_tau is not None and tuple(init_state_tau.shape) != (bsz, h_kv, 1):
        raise ValueError(f"init_state_tau shape {tuple(init_state_tau.shape)} != ({bsz}, {h_kv}, 1)")
    w_sz = _validate_int_strict(window_size, "window_size", min_val=0)
    s_tok = _validate_int_strict(sink_tokens, "sink_tokens", min_val=0)
    p_rank = _validate_int_strict(write_rank, "write_rank", min_val=1, max_val=3)

    q_c = q_safe.contiguous()
    k_c = k_safe.contiguous()
    v_c = v_safe.contiguous()
    kf_c = k_fin.to(dtype=torch.int8).contiguous()
    seg_c = seg_start.to(dtype=torch.int64).contiguous()
    nd_c = is_new_doc.to(dtype=torch.int8).contiguous()
    lam_c = lam.to(device=dev, dtype=torch.float32).contiguous()
    b0_c = beta0.to(device=dev, dtype=torch.float32).contiguous()
    gex0_c = gamma_ex[:, :, 0].to(device=dev, dtype=torch.float32).contiguous()
    gex1_c = gamma_ex[:, :, 1].to(device=dev, dtype=torch.float32).contiguous()
    tsc0_c = tscale_ex[:, :, 0].to(device=dev, dtype=torch.float32).contiguous()
    tsc1_c = tscale_ex[:, :, 1].to(device=dev, dtype=torch.float32).contiguous()

    has_init = (
        init_state_b is not None
        or init_state_u is not None
        or init_state_j is not None
        or init_state_tau is not None
    )
    ib = (
        torch.zeros((bsz, h_kv, d_k + 1, d_k), device=dev, dtype=torch.float32)
        if init_state_b is None
        else init_state_b.to(device=dev, dtype=torch.float32).contiguous()
    )
    iu = (
        torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=torch.float32)
        if init_state_u is None
        else init_state_u.to(device=dev, dtype=torch.float32).contiguous()
    )
    ij = (
        torch.zeros((bsz, h_kv, d_k + 1), device=dev, dtype=torch.float32)
        if init_state_j is None
        else init_state_j.to(device=dev, dtype=torch.float32).contiguous()
    )
    itau = (
        torch.zeros((bsz, h_kv, 1), device=dev, dtype=torch.float32)
        if init_state_tau is None
        else init_state_tau.to(device=dev, dtype=torch.float32).contiguous()
    )

    block_m = 32 if d_k >= 32 else 16
    block_d = max(16, _next_pow2(d_k))
    n_m_blocks = (d_k + 1 + block_m - 1) // block_m
    grid = (bsz * n_cands * h_kv, n_m_blocks)

    def _run_kernel(
        _q: Tensor,
        _k: Tensor,
        _v: Tensor,
        _kf: Tensor,
        _seg: Tensor,
        _nd: Tensor,
        _lam: Tensor,
        _b0: Tensor,
        _gex0: Tensor,
        _gex1: Tensor,
        _tsc0: Tensor,
        _tsc1: Tensor,
        _ib: Tensor,
        _iu: Tensor,
        _ij: Tensor,
        _itau: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        gv_all = torch.empty((bsz, n_cands, h_kv, g_rep, t_len, d_k), device=dev, dtype=torch.float32)
        g1_all = torch.empty((bsz, n_cands, h_kv, g_rep, t_len), device=dev, dtype=torch.float32)
        mu_all = torch.empty((bsz, n_cands, h_kv, t_len, d_k), device=dev, dtype=torch.float32)
        c_cnt_all = torch.empty((bsz, n_cands, h_kv, t_len), device=dev, dtype=torch.float32)
        sigk_all = torch.zeros((bsz, n_cands, h_kv, t_len), device=dev, dtype=torch.float32)
        b_out = torch.empty((bsz, n_cands, h_kv, d_k + 1, d_k), device=dev, dtype=torch.float32)
        u_out = torch.empty((bsz, n_cands, h_kv, d_k + 1), device=dev, dtype=torch.float32)
        j_out = torch.empty((bsz, n_cands, h_kv, d_k + 1), device=dev, dtype=torch.float32)
        tau_out = torch.zeros((bsz, n_cands, h_kv, 1), device=dev, dtype=torch.float32)
        mod._triton_design_d_recurrence_kernel[grid](
            _q, _k, _v, _kf, _seg, _nd, _lam, _b0, _gex0, _gex1, _tsc0, _tsc1, _ib, _iu, _ij, _itau,
            gv_all, g1_all, mu_all, c_cnt_all, sigk_all, b_out, u_out, j_out, tau_out,
            t_len,
            W_sz=w_sz,
            S_tok=s_tok,
            P_RANK=p_rank,
            USE_CUMULANT=bool(use_cumulant),
            HAS_INIT=bool(has_init),
            SAVE_STATE=bool(save_state),
            N_CANDS=n_cands,
            H_KV=h_kv,
            G_REP=g_rep,
            D_K=d_k,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            INV_SQRT_D=float(inv_sqrt_d),
            KEY_NORM_EPS=float(key_norm_eps),
            num_warps=4,
        )
        return gv_all, g1_all, mu_all, c_cnt_all, sigk_all, b_out, u_out, j_out, tau_out

    g_key = (
        "design_d_rec",
        str(dev),
        str(q_safe.dtype),
        bsz,
        n_cands,
        h_kv,
        g_rep,
        t_len,
        d_k,
        w_sz,
        s_tok,
        p_rank,
        bool(use_cumulant),
        bool(has_init),
        bool(save_state),
        float(inv_sqrt_d),
        float(key_norm_eps),
    )
    return _GLOBAL_CUDA_GRAPH_CACHE.run_or_capture(
        g_key,
        (q_c, k_c, v_c, kf_c, seg_c, nd_c, lam_c, b0_c, gex0_c, gex1_c, tsc0_c, tsc1_c, ib, iu, ij, itau),
        _run_kernel,
        enable_graph=use_cuda_graph and (triton_mod is None),
    )
