# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Row-chunked, head-anchored, 106-bit compensated TwoSum vocab-tiled exact KL + ``rho_cert`` (0 ``[M, V]``)."""

from __future__ import annotations

import torch
from torch import Tensor

from chord_v80.neural_upscaling.certificates import _finalize_kl_certs_v80
from chord_v80.neural_upscaling.kl_primitives import (
    _EPS_F64,
    _SUB_FLOOR_F64,
    _bregman_kl_term_f64,
    _bregman_psi_term_f64,
    _normalize_weights_f64,
    _same_lse_pairs_f64,
    _sum_3tier_f64,
    _two_diff_f64,
    _twosum_f64,
    _twosum_shifted_diff_f64,
)

__all__ = ["DEFAULT_KL_ROW_CHUNK_V80", "tiled_kl_and_certs_from_hidden_v80"]

DEFAULT_KL_ROW_CHUNK_V80: int = 256
_EXACT_LSE_K: int = 16


def _ts_add_f64(acc: Tensor, comp: Tensor, term: Tensor) -> tuple[Tensor, Tensor]:
    s, e = _twosum_f64(acc, term)
    return s, comp + e


def _acc_exp_3tier_f64(ex: Tensor, st: list[Tensor]) -> None:
    """Accumulate ``exp(z - max)`` block into 3-tier TwoSum state ``[s_hi, c_hi, s_mid, c_mid, s_lo, c_lo]``."""
    b_hi = torch.where(ex >= 2.0**-24, ex, torch.zeros_like(ex)).sum(dim=-1)
    b_mid = torch.where((ex >= 2.0**-48) & (ex < 2.0**-24), ex, torch.zeros_like(ex)).sum(dim=-1)
    b_lo = torch.where(ex < 2.0**-48, ex, torch.zeros_like(ex)).sum(dim=-1)
    st[0], st[1] = _ts_add_f64(st[0], st[1], b_hi)
    st[2], st[3] = _ts_add_f64(st[2], st[3], b_mid)
    st[4], st[5] = _ts_add_f64(st[4], st[5], b_lo)


def _fin_exp_3tier_f64(st: list[Tensor]) -> Tensor:
    s1, e1 = _twosum_f64(st[0] + st[1], st[2] + st[3])
    s2, e2 = _twosum_f64(s1, st[4] + st[5])
    return torch.log((s2 + (e1 + e2)).clamp_min(1e-300))


def _tile_shifted_diff_f64(
    use_raw: Tensor,
    raw_blk: Tensor,
    sb: Tensor,
    eb: Tensor,
    sa: Tensor,
    ea: Tensor,
) -> tuple[Tensor, Tensor]:
    """Combine exact-hidden tiny pre-matmul delta (when head has mul rounding) with 106-bit TwoDiff."""
    shifted, shift_err = _twosum_shifted_diff_f64(sb, eb, sa, ea)
    return torch.where(use_raw.unsqueeze(1), raw_blk, shifted), torch.where(
        use_raw.unsqueeze(1), torch.zeros_like(raw_blk), shift_err
    )


def _mean_log_safe_f64(prob: Tensor, log_prob: Tensor, dz: Tensor) -> Tensor:
    sub_large = (log_prob < -700.0) & (dz.abs() > 1e10)
    log_term = torch.sign(dz) * torch.exp((log_prob + torch.log(dz.abs().clamp_min(1e-300))).clamp_max(700.0))
    return _sum_3tier_f64(torch.where(sub_large, log_term, torch.where(prob > 0.0, prob * dz, torch.zeros_like(dz))))


def _non_pow2_mul_mask_f64(wt: Tensor) -> Tensor:
    """Return 1.0 for every vocab column where ``h @ wt`` can incur FP64 mul/add rounding (0 ONLY for nnz<=1 pow2)."""
    nnz_col = (wt != 0.0).sum(dim=0, keepdim=True)
    w_abs = wt.abs()
    is_pow2 = (wt == 0.0) | (w_abs == torch.exp2(torch.round(torch.log2(w_abs.clamp_min(1e-300)))))
    exact_col = (nnz_col <= 1) & is_pow2.all(dim=0, keepdim=True)
    return (~exact_col).to(dtype=torch.float64)


def _tiled_kl_chunk_rows_v80(
    ht: Tensor,
    hb: Tensor,
    hc: Tensor,
    hd: Tensor | None,
    lm_head_weight: Tensor,
    w_anchor: Tensor,
    v_step: int,
    gamma_d: float,
) -> dict[str, Tensor]:
    """Compute exact per-row KL & propagated projection-error summaries for one ``[r_chunk, d]`` slice (R10-01!)."""
    m_rows, dev = int(ht.shape[0]), ht.device
    v_sz = int(lm_head_weight.shape[0])
    d_bt, e_bt = _two_diff_f64(hb, ht)
    d_ct, e_ct = _two_diff_f64(hc, ht)
    d_cb, e_cb = _two_diff_f64(hc, hb)
    d_dt, e_dt = _two_diff_f64(hd, ht) if hd is not None else (None, None)

    # Pass 1: streaming exact row maxima & shift-free tiny pre-matmul eligibility
    def _fval(v: float) -> Tensor:
        return torch.full((m_rows,), v, device=dev, dtype=torch.float64)

    max_t, max_b, max_c, max_d = (_fval(-float("inf")) for _ in range(4))
    rbt_min, rct_min, rcb_min, rdt_min = (_fval(float("inf")) for _ in range(4))
    rbt_max, rct_max, rcb_max, rdt_max = (_fval(-float("inf")) for _ in range(4))
    has_mul_head = torch.zeros((), device=dev, dtype=torch.bool)
    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        wt = (lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64) - w_anchor).transpose(0, 1)
        has_mul_head = has_mul_head | (_non_pow2_mul_mask_f64(wt) > 0.0).any()
        max_t = torch.maximum(max_t, (ht @ wt).amax(dim=-1))
        max_b = torch.maximum(max_b, (hb @ wt).amax(dim=-1))
        max_c = torch.maximum(max_c, (hc @ wt).amax(dim=-1))
        p_bt, p_ct, p_cb = d_bt @ wt, d_ct @ wt, d_cb @ wt
        rbt_min, rbt_max = torch.minimum(rbt_min, p_bt.amin(dim=-1)), torch.maximum(rbt_max, p_bt.amax(dim=-1))
        rct_min, rct_max = torch.minimum(rct_min, p_ct.amin(dim=-1)), torch.maximum(rct_max, p_ct.amax(dim=-1))
        rcb_min, rcb_max = torch.minimum(rcb_min, p_cb.amin(dim=-1)), torch.maximum(rcb_max, p_cb.amax(dim=-1))
        if hd is not None and d_dt is not None:
            max_d = torch.maximum(max_d, (hd @ wt).amax(dim=-1))
            p_dt = d_dt @ wt
            rdt_min, rdt_max = torch.minimum(rdt_min, p_dt.amin(dim=-1)), torch.maximum(rdt_max, p_dt.amax(dim=-1))

    def _raw_ok(r_min: Tensor, r_max: Tensor, e_diff: Tensor) -> Tensor:
        a_max = torch.maximum(r_min.abs(), r_max.abs())
        span = r_max - r_min
        return (
            has_mul_head
            & (e_diff == 0.0).all(dim=-1)
            & torch.isfinite(a_max)
            & (a_max < 1e-4)
            & (span >= 0.5 * a_max)
            & (a_max > 0.0)
        )

    use_raw_bt = _raw_ok(rbt_min, rbt_max, e_bt)
    use_raw_ct = _raw_ok(rct_min, rct_max, e_ct)
    use_raw_cb = _raw_ok(rcb_min, rcb_max, e_cb)
    use_raw_dt = _raw_ok(rdt_min, rdt_max, e_dt) if e_dt is not None else torch.zeros_like(use_raw_bt)

    # Pass 2: 3-tier TwoSum compensated shifted sum-exp normalizers (zero tail swallowing at vocab_tile=1, R10-01!)
    def _mk_se() -> list[Tensor]:
        return [torch.zeros((m_rows,), device=dev, dtype=torch.float64) for _ in range(6)]

    st_t, st_b, st_c, st_d = _mk_se(), _mk_se(), _mk_se(), _mk_se()
    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        wt = (lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64) - w_anchor).transpose(0, 1)
        _acc_exp_3tier_f64(torch.exp((ht @ wt) - max_t.unsqueeze(1)), st_t)
        _acc_exp_3tier_f64(torch.exp((hb @ wt) - max_b.unsqueeze(1)), st_b)
        _acc_exp_3tier_f64(torch.exp((hc @ wt) - max_c.unsqueeze(1)), st_c)
        if hd is not None:
            _acc_exp_3tier_f64(torch.exp((hd @ wt) - max_d.unsqueeze(1)), st_d)
    lse_t, lse_b, lse_c = _fin_exp_3tier_f64(st_t), _fin_exp_3tier_f64(st_b), _fin_exp_3tier_f64(st_c)
    lse_d = _fin_exp_3tier_f64(st_d)

    # Pass 3: streaming TwoSum expectations, oscillations, dc@argmax, large-KL fallbacks & projection guards
    def _z0() -> Tensor:
        return torch.zeros((m_rows,), device=dev, dtype=torch.float64)

    m_bt, c_bt, m_ct, c_ct, m_cb, c_cb, m_dt, c_dt = (_z0() for _ in range(8))
    abs_bt_p, abs_cb_q, eps_t_bar, eps_b_bar, mm_bt_bar, max_err_z, max_err_bt, dc_at_arg = (_z0() for _ in range(8))
    min_abs_dc = _fval(float("inf"))
    same_h = (ht == hb).all(dim=-1)
    n_diff_bt = torch.zeros((m_rows,), device=dev, dtype=torch.long)
    dt_s, dt_e, db_s, db_e = (
        torch.zeros((m_rows, _EXACT_LSE_K + 1), device=dev, dtype=torch.float64) for _ in range(4)
    )
    shift_fin = torch.ones((), device=dev, dtype=torch.bool)
    bt_min, ct_min, cb_min = (_fval(float("inf")) for _ in range(3))
    bt_max, ct_max, cb_max = (_fval(-float("inf")) for _ in range(3))
    kl_q_gen, kl_c_gen, kl_d_gen, dqc_gen = _z0(), _z0(), _z0(), _z0()
    tail_underflow = torch.zeros((m_rows,), device=dev, dtype=torch.bool)
    proj_uf = torch.zeros((m_rows,), device=dev, dtype=torch.bool)
    ht_abs, hb_abs, hc_abs = ht.abs(), hb.abs(), hc.abs()
    hd_abs = hd.abs() if hd is not None else None
    dbt_abs, dct_abs, dcb_abs = d_bt.abs(), d_ct.abs(), d_cb.abs()
    ddt_abs = d_dt.abs() if d_dt is not None else None

    def _has_proj_uf(h_abs: Tensor, w_nz_b: Tensor, wt_abs_b: Tensor) -> Tensor:
        nz_prod = ((h_abs > 0.0).to(dtype=torch.float64) @ w_nz_b) > 0.0
        return (nz_prod & ((h_abs @ wt_abs_b) < _SUB_FLOOR_F64)).any(dim=-1)

    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        wt = (lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64) - w_anchor).transpose(0, 1)
        wt_abs = wt.abs()
        w_nz = (wt_abs > 0.0).to(dtype=torch.float64)
        proj_uf = (
            proj_uf
            | _has_proj_uf(ht_abs, w_nz, wt_abs)
            | _has_proj_uf(hb_abs, w_nz, wt_abs)
            | _has_proj_uf(hc_abs, w_nz, wt_abs)
            | (use_raw_bt & _has_proj_uf(dbt_abs, w_nz, wt_abs))
            | (use_raw_ct & _has_proj_uf(dct_abs, w_nz, wt_abs))
            | (use_raw_cb & _has_proj_uf(dcb_abs, w_nz, wt_abs))
        )
        mul_mask = _non_pow2_mul_mask_f64(wt)
        err_zt = gamma_d * (ht_abs @ wt_abs) * mul_mask
        err_zb = gamma_d * (hb_abs @ wt_abs) * mul_mask
        err_zc = gamma_d * (hc_abs @ wt_abs) * mul_mask
        mm_bt_raw = gamma_d * (dbt_abs @ wt_abs) * mul_mask
        max_err_bt = torch.maximum(max_err_bt, torch.maximum(err_zt, err_zb).amax(dim=-1))
        max_err_z = torch.maximum(max_err_z, torch.maximum(torch.maximum(err_zt, err_zb), err_zc).amax(dim=-1))
        zt_s, et = _two_diff_f64(ht @ wt, max_t.unsqueeze(1))
        zb_s, eb = _two_diff_f64(hb @ wt, max_b.unsqueeze(1))
        zc_s, ec = _two_diff_f64(hc @ wt, max_c.unsqueeze(1))
        diff_m = (zt_s != zb_s) | (et != eb)
        slot = n_diff_bt.unsqueeze(1) + diff_m.to(dtype=torch.long).cumsum(dim=-1) - 1
        safe_slot = torch.where(diff_m & (slot < _EXACT_LSE_K), slot.clamp(0, _EXACT_LSE_K - 1), _EXACT_LSE_K)
        dt_s, dt_e = dt_s.scatter(1, safe_slot, zt_s), dt_e.scatter(1, safe_slot, et)
        db_s, db_e = db_s.scatter(1, safe_slot, zb_s), db_e.scatter(1, safe_slot, eb)
        n_diff_bt = n_diff_bt + diff_m.to(dtype=torch.long).sum(dim=-1)
        log_p, log_q, log_c = zt_s - lse_t.unsqueeze(1), zb_s - lse_b.unsqueeze(1), zc_s - lse_c.unsqueeze(1)
        p, q, c_prob = torch.exp(log_p), torch.exp(log_q), torch.exp(log_c)
        eps_t_bar = eps_t_bar + (p * err_zt).sum(dim=-1)
        eps_b_bar = eps_b_bar + (q * err_zb).sum(dim=-1)
        mm_bt_bar = mm_bt_bar + (p * mm_bt_raw).sum(dim=-1)
        sub_q_b = ((log_q < -700.0) & (log_c > log_q + 0.5) & (log_c > -710.0)).any(dim=-1)
        tail_underflow = tail_underflow | ((q == 0.0) & (c_prob > 0.0)).any(dim=-1) | sub_q_b
        kl_q_gen = kl_q_gen + _sum_3tier_f64(_bregman_kl_term_f64(p, log_p, log_q))
        kl_c_gen = kl_c_gen + _sum_3tier_f64(_bregman_kl_term_f64(p, log_p, log_c))
        dqc_gen = dqc_gen + _sum_3tier_f64(_bregman_kl_term_f64(q, log_q, log_c))
        dz_bt, _ = _tile_shifted_diff_f64(use_raw_bt, d_bt @ wt, zb_s, eb, zt_s, et)
        dz_ct, _ = _tile_shifted_diff_f64(use_raw_ct, d_ct @ wt, zc_s, ec, zt_s, et)
        dz_cb, _ = _tile_shifted_diff_f64(use_raw_cb, d_cb @ wt, zc_s, ec, zb_s, eb)
        m_bt, c_bt = _ts_add_f64(m_bt, c_bt, _mean_log_safe_f64(p, log_p, dz_bt))
        m_ct, c_ct = _ts_add_f64(m_ct, c_ct, _mean_log_safe_f64(p, log_p, dz_ct))
        m_cb, c_cb = _ts_add_f64(m_cb, c_cb, _mean_log_safe_f64(q, log_q, dz_cb))
        abs_bt_p = abs_bt_p + torch.where(p > 0.0, p * dz_bt.abs(), torch.zeros_like(dz_bt)).sum(dim=-1)
        abs_cb_q = abs_cb_q + torch.where(q > 0.0, q * dz_cb.abs(), torch.zeros_like(dz_cb)).sum(dim=-1)
        bt_min, bt_max = torch.minimum(bt_min, dz_bt.amin(dim=-1)), torch.maximum(bt_max, dz_bt.amax(dim=-1))
        ct_min, ct_max = torch.minimum(ct_min, dz_ct.amin(dim=-1)), torch.maximum(ct_max, dz_ct.amax(dim=-1))
        cb_min, cb_max = torch.minimum(cb_min, dz_cb.amin(dim=-1)), torch.maximum(cb_max, dz_cb.amax(dim=-1))
        blk_min_a, blk_min_i = dz_cb.abs().min(dim=-1)
        upd_min = blk_min_a < min_abs_dc
        min_abs_dc = torch.where(upd_min, blk_min_a, min_abs_dc)
        dc_at_arg = torch.where(upd_min, dz_cb.gather(1, blk_min_i.unsqueeze(1)).squeeze(1), dc_at_arg)
        if hd is not None and hd_abs is not None and d_dt is not None and ddt_abs is not None:
            proj_uf = proj_uf | _has_proj_uf(hd_abs, w_nz, wt_abs) | (use_raw_dt & _has_proj_uf(ddt_abs, w_nz, wt_abs))
            max_err_z = torch.maximum(max_err_z, (gamma_d * (hd_abs @ wt_abs) * mul_mask).amax(dim=-1))
            zd_s, ed = _two_diff_f64(hd @ wt, max_d.unsqueeze(1))
            shift_fin = shift_fin & torch.isfinite(zd_s).all()
            log_d = zd_s - lse_d.unsqueeze(1)
            kl_d_gen = kl_d_gen + _sum_3tier_f64(_bregman_kl_term_f64(p, log_p, log_d))
            dz_dt, _ = _tile_shifted_diff_f64(use_raw_dt, d_dt @ wt, zd_s, ed, zt_s, et)
            m_dt, c_dt = _ts_add_f64(m_dt, c_dt, _mean_log_safe_f64(p, log_p, dz_dt))
    mean_bt_p, mean_ct_p, mean_cb_q, mean_dt_p = m_bt + c_bt, m_ct + c_ct, m_cb + c_cb, m_dt + c_dt

    # Pass 4: per-coordinate compensated TwoSum Bregman KL sums (R10-01!)
    acc_bt, cab_bt, acc_ct, cab_ct, acc_cb, cab_cb, acc_dt, cab_dt = (_z0() for _ in range(8))
    lpt_bt = torch.full((m_rows,), -float("inf"), device=dev, dtype=torch.float64)
    lpt_ct = torch.full((m_rows,), -float("inf"), device=dev, dtype=torch.float64)
    lpt_cb = torch.full((m_rows,), -float("inf"), device=dev, dtype=torch.float64)
    lpt_dt = torch.full((m_rows,), -float("inf"), device=dev, dtype=torch.float64)
    sh_bt = torch.where(use_raw_bt, max_b - max_t, torch.zeros_like(max_b))
    sh_ct = torch.where(use_raw_ct, max_c - max_t, torch.zeros_like(max_c))
    sh_cb = torch.where(use_raw_cb, max_c - max_b, torch.zeros_like(max_c))
    sh_dt = torch.where(use_raw_dt, max_d - max_t, torch.zeros_like(max_d)) if hd is not None else None
    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        wt = (lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64) - w_anchor).transpose(0, 1)
        zt_s, et = _two_diff_f64(ht @ wt, max_t.unsqueeze(1))
        zb_s, eb = _two_diff_f64(hb @ wt, max_b.unsqueeze(1))
        zc_s, ec = _two_diff_f64(hc @ wt, max_c.unsqueeze(1))
        log_p, log_q = zt_s - lse_t.unsqueeze(1), zb_s - lse_b.unsqueeze(1)
        p, q = torch.exp(log_p), torch.exp(log_q)
        dz_bt, _ = _tile_shifted_diff_f64(use_raw_bt, d_bt @ wt, zb_s, eb, zt_s, et)
        dz_ct, _ = _tile_shifted_diff_f64(use_raw_ct, d_ct @ wt, zc_s, ec, zt_s, et)
        dz_cb, _ = _tile_shifted_diff_f64(use_raw_cb, d_cb @ wt, zc_s, ec, zb_s, eb)
        t_bt, t_ct, t_cb = (
            dz_bt - mean_bt_p.unsqueeze(1),
            dz_ct - mean_ct_p.unsqueeze(1),
            dz_cb - mean_cb_q.unsqueeze(1),
        )
        lpt_bt_blk = (zb_s + eb) - (lse_t + mean_bt_p - sh_bt).unsqueeze(1)
        lpt_ct_blk = (zc_s + ec) - (lse_t + mean_ct_p - sh_ct).unsqueeze(1)
        lpt_cb_blk = (zc_s + ec) - (lse_b + mean_cb_q - sh_cb).unsqueeze(1)
        lpt_bt = torch.maximum(lpt_bt, lpt_bt_blk.amax(dim=-1))
        lpt_ct = torch.maximum(lpt_ct, lpt_ct_blk.amax(dim=-1))
        lpt_cb = torch.maximum(lpt_cb, lpt_cb_blk.amax(dim=-1))
        acc_bt, cab_bt = _ts_add_f64(acc_bt, cab_bt, _sum_3tier_f64(_bregman_psi_term_f64(p, log_p, t_bt, lpt_bt_blk)))
        acc_ct, cab_ct = _ts_add_f64(acc_ct, cab_ct, _sum_3tier_f64(_bregman_psi_term_f64(p, log_p, t_ct, lpt_ct_blk)))
        acc_cb, cab_cb = _ts_add_f64(acc_cb, cab_cb, _sum_3tier_f64(_bregman_psi_term_f64(q, log_q, t_cb, lpt_cb_blk)))
        if hd is not None and d_dt is not None and sh_dt is not None:
            zd_s, ed = _two_diff_f64(hd @ wt, max_d.unsqueeze(1))
            dz_dt, _ = _tile_shifted_diff_f64(use_raw_dt, d_dt @ wt, zd_s, ed, zt_s, et)
            t_dt = dz_dt - mean_dt_p.unsqueeze(1)
            lpt_dt_blk = (zd_s + ed) - (lse_t + mean_dt_p - sh_dt).unsqueeze(1)
            lpt_dt = torch.maximum(lpt_dt, lpt_dt_blk.amax(dim=-1))
            acc_dt, cab_dt = _ts_add_f64(
                acc_dt, cab_dt, _sum_3tier_f64(_bregman_psi_term_f64(p, log_p, t_dt, lpt_dt_blk))
            )

    kl_q_rows = torch.where(lpt_bt <= 50.0, torch.log1p((acc_bt + cab_bt).clamp_min(0.0)), kl_q_gen)
    kl_c_rows = torch.where(lpt_ct <= 50.0, torch.log1p((acc_ct + cab_ct).clamp_min(0.0)), kl_c_gen)
    d_q_c_rows = torch.where(lpt_cb <= 50.0, torch.log1p((acc_cb + cab_cb).clamp_min(0.0)), dqc_gen)
    kl_d_rows = (
        torch.where(lpt_dt <= 50.0, torch.log1p((acc_dt + cab_dt).clamp_min(0.0)), kl_d_gen) if hd is not None else None
    )

    # Pass 5: TwoSum linear gain, variance bounds & full absolute projection-error propagation
    lin_s, lin_c, lin_abs_rows, extra_err_gain, extra_err_lq = _z0(), _z0(), _z0(), _z0(), _z0()
    err_lin_rows = _z0()
    any_lin_nz_rows = torch.zeros((m_rows,), device=dev, dtype=torch.bool)
    same_lse_k, _ = _same_lse_pairs_f64(
        dt_s[:, :_EXACT_LSE_K], dt_e[:, :_EXACT_LSE_K], db_s[:, :_EXACT_LSE_K], db_e[:, :_EXACT_LSE_K]
    )
    exact_proj_ok = (max_err_bt == 0.0).unsqueeze(1) & (~proj_uf).unsqueeze(1)
    same_lse_bt = exact_proj_ok & (n_diff_bt <= _EXACT_LSE_K).unsqueeze(1) & same_lse_k
    same_h_col = same_h.unsqueeze(1)
    small_bt = (kl_q_rows <= 0.1).unsqueeze(1)
    var_s, var_c, err_var_q, dq_t_abs, max_err_cb = _z0(), _z0(), _z0(), _z0(), _z0()
    err_c_bt, err_c_cb = (8.0 * _EPS_F64 * abs_bt_p).unsqueeze(1), (8.0 * _EPS_F64 * abs_cb_q).unsqueeze(1)
    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        wt = (lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64) - w_anchor).transpose(0, 1)
        wt_abs = wt.abs()
        mul_mask = _non_pow2_mul_mask_f64(wt)
        err_zt = gamma_d * (ht_abs @ wt_abs) * mul_mask
        err_zb = gamma_d * (hb_abs @ wt_abs) * mul_mask
        err_zc = gamma_d * (hc_abs @ wt_abs) * mul_mask
        zt_s, et = _two_diff_f64(ht @ wt, max_t.unsqueeze(1))
        zb_s, eb = _two_diff_f64(hb @ wt, max_b.unsqueeze(1))
        zc_s, ec = _two_diff_f64(hc @ wt, max_c.unsqueeze(1))
        shift_fin = shift_fin & torch.isfinite(zt_s).all() & torch.isfinite(zb_s).all() & torch.isfinite(zc_s).all()
        log_p, log_q, log_c = zt_s - lse_t.unsqueeze(1), zb_s - lse_b.unsqueeze(1), zc_s - lse_c.unsqueeze(1)
        p, q, c_prob = torch.exp(log_p), torch.exp(log_q), torch.exp(log_c)
        dz_bt, err_bt_c = _tile_shifted_diff_f64(use_raw_bt, d_bt @ wt, zb_s, eb, zt_s, et)
        dz_cb, err_cb_c = _tile_shifted_diff_f64(use_raw_cb, d_cb @ wt, zc_s, ec, zb_s, eb)
        t_bt = dz_bt - mean_bt_p.unsqueeze(1)
        log_ratio_bt = torch.where(
            (kl_q_rows <= 0.1).unsqueeze(1),
            t_bt - kl_q_rows.unsqueeze(1),
            dz_bt - (lse_b - lse_t + sh_bt).unsqueeze(1),
        )
        use_ex_bt = (p > 0.0) & (log_ratio_bt <= 50.0) & ((log_p >= -700.0) | (log_ratio_bt <= 1.0))
        p_minus_q = torch.where(
            use_ex_bt, -p * torch.expm1(torch.where(use_ex_bt, log_ratio_bt, torch.zeros_like(log_ratio_bt))), p - q
        )
        dc_lin = dz_cb - dc_at_arg.unsqueeze(1)
        t_cb = dz_cb - mean_cb_q.unsqueeze(1)
        log_ratio_cb = torch.where(
            (d_q_c_rows <= 0.1).unsqueeze(1),
            t_cb - d_q_c_rows.unsqueeze(1),
            dz_cb - (lse_c - lse_b + sh_cb).unsqueeze(1),
        )
        use_ex_cb = (q > 0.0) & (log_ratio_cb <= 50.0) & ((log_q >= -700.0) | (log_ratio_cb <= 1.0))
        q_minus_c_abs = torch.where(
            use_ex_cb,
            (q * torch.expm1(torch.where(use_ex_cb, log_ratio_cb, torch.zeros_like(log_ratio_cb)))).abs(),
            (q - c_prob).abs(),
        )
        mm_cb_raw = gamma_d * (d_cb.abs() @ wt_abs) * mul_mask
        err_lpt_bt = 4.0 * _EPS_F64 * (zb_s.abs() + eb.abs() + lse_t.abs().unsqueeze(1) + mean_bt_p.abs().unsqueeze(1))
        err_lpt_cb = 4.0 * _EPS_F64 * (zc_s.abs() + ec.abs() + lse_b.abs().unsqueeze(1) + mean_cb_q.abs().unsqueeze(1))
        err_bt_only = torch.where((p == 0.0) & (t_bt > 50.0), err_lpt_bt, err_bt_c) + err_c_bt
        err_cb = (
            torch.where((q == 0.0) & (t_cb > 50.0), err_lpt_cb, err_cb_c)
            + err_c_cb
            + torch.where(use_raw_cb.unsqueeze(1), mm_cb_raw, err_zc + err_zb)
        )
        max_err_cb = torch.maximum(max_err_cb, err_cb.amax(dim=-1))
        delta_p = 1.5 * p * (err_zt + eps_t_bar.unsqueeze(1))
        delta_q = 1.5 * q * (err_zb + eps_b_bar.unsqueeze(1))
        active_pq = (p > 0.0) | (q > 0.0)
        exact_zero_coord = same_h_col | (same_lse_bt & (zt_s == zb_s) & (et == eb))
        p_minus_q = torch.where(exact_zero_coord, torch.zeros_like(p_minus_q), p_minus_q)
        lin_s, lin_c = _ts_add_f64(
            lin_s, lin_c, _sum_3tier_f64(torch.where(p_minus_q != 0.0, p_minus_q * dc_lin, torch.zeros_like(dc_lin)))
        )
        lin_abs_rows = lin_abs_rows + _sum_3tier_f64(
            torch.where(p_minus_q != 0.0, (p_minus_q * dc_lin).abs(), torch.zeros_like(dc_lin))
        )
        mm_bt_raw = gamma_d * (dbt_abs @ wt_abs) * mul_mask
        err_lr_bt = (
            err_bt_c
            + torch.where(use_raw_bt.unsqueeze(1), mm_bt_raw + mm_bt_bar.unsqueeze(1), torch.zeros_like(p))
            + torch.where(
                small_bt,
                8.0 * _EPS_F64 * abs_bt_p.unsqueeze(1) + 16.0 * _EPS_F64 * kl_q_rows.unsqueeze(1),
                16.0 * _EPS_F64 * (lse_t + lse_b).unsqueeze(1),
            )
        )
        err_dp_raw = torch.where(
            use_ex_bt,
            16.0 * _EPS_F64 * p_minus_q.abs() + q * err_lr_bt,
            16.0 * _EPS_F64 * (p + q),
        ) + torch.where(use_raw_bt.unsqueeze(1), p_minus_q.abs() * (err_zt + eps_t_bar.unsqueeze(1)), delta_p + delta_q)
        err_dp_blk = torch.where(exact_zero_coord, torch.zeros_like(p), err_dp_raw)
        err_dc_lin = (
            err_cb_c
            + torch.where(use_raw_cb.unsqueeze(1), mm_cb_raw, err_zc + err_zb)
            + 8.0 * _EPS_F64 * (dz_cb.abs() + dc_at_arg.abs().unsqueeze(1))
        )
        err_lin_rows = err_lin_rows + _sum_3tier_f64(
            torch.where(active_pq, err_dp_blk * dc_lin.abs() + p_minus_q.abs() * err_dc_lin, torch.zeros_like(dc_lin))
        )
        any_lin_nz_rows = any_lin_nz_rows | (
            (~exact_zero_coord) & ((p_minus_q != 0.0) | (err_dp_blk > 0.0)) & (dc_lin != 0.0)
        ).any(dim=-1)
        err_gain_blk = (
            p_minus_q.abs() * err_cb
            + (delta_p + delta_q + q * err_bt_only) * t_cb.abs()
            + 1.5 * (q * t_cb.abs() * err_zb + q_minus_c_abs * err_zc)
            + q * err_cb.square()
        )
        err_lq_blk = p_minus_q.abs() * err_bt_only + 1.5 * (
            p * t_bt.abs() * err_zt + p_minus_q.abs() * err_zb + p * err_zt.square() + (p + q) * err_zb.square()
        )
        extra_err_gain = extra_err_gain + torch.where(
            active_pq | (c_prob > 0.0), err_gain_blk, torch.zeros_like(t_cb)
        ).sum(dim=-1)
        extra_err_lq = extra_err_lq + torch.where(active_pq, err_lq_blk, torch.zeros_like(err_bt_only)).sum(dim=-1)
        var_s, var_c = _ts_add_f64(
            var_s, var_c, _sum_3tier_f64(torch.where(q > 0.0, q * t_cb.square(), torch.zeros_like(t_cb)))
        )
        err_var_q = err_var_q + torch.where(
            q > 0.0,
            delta_q * t_cb.square() + 2.0 * q * t_cb.abs() * err_cb + q * err_cb.square(),
            torch.zeros_like(t_cb),
        ).sum(dim=-1)
        dq_t_abs = dq_t_abs + torch.where(q > 0.0, delta_q * t_cb.abs(), torch.zeros_like(t_cb)).sum(dim=-1)

    lin_rows, var_d_q = lin_s + lin_c, var_s + var_c
    err_var_q = err_var_q + dq_t_abs.square()
    var_d_q_lo = (var_d_q - err_var_q).clamp_min(0.0)
    var_d_q_hi = var_d_q + err_var_q
    osc_bt = (bt_max - bt_min).clamp_min(0.0)
    osc_ct = (ct_max - ct_min).clamp_min(0.0)
    osc_cb = (cb_max - cb_min).clamp_min(0.0)
    osc_cb_hi = osc_cb + 2.0 * max_err_cb
    sub_bt = (osc_bt > 0.0) & (kl_q_rows < _SUB_FLOOR_F64)
    sub_ct = (osc_ct > 0.0) & (kl_c_rows < _SUB_FLOOR_F64)
    sub_cb = (osc_cb > 0.0) & (d_q_c_rows < _SUB_FLOOR_F64)
    sub_var_b = (var_d_q_hi > 0.0) & (var_d_q_hi < _SUB_FLOOR_F64) & (osc_cb_hi > 1.0)
    tail_underflow = tail_underflow | sub_var_b
    sub_f_row = torch.full_like(kl_q_rows, _SUB_FLOOR_F64)
    z_row = torch.zeros_like(kl_q_rows)
    extra_err_gain = (
        extra_err_gain
        + torch.where(sub_bt | sub_ct | sub_cb, sub_f_row, z_row)
        + torch.where(max_err_z > 0.05, max_err_z, z_row)
    )
    extra_err_lq = extra_err_lq + torch.where(sub_bt, sub_f_row, z_row)

    out_c: dict[str, Tensor] = {
        "kl_q_rows": kl_q_rows,
        "kl_c_rows": kl_c_rows,
        "lin_rows": lin_rows,
        "d_q_c_rows": d_q_c_rows,
        "var_d_q": var_d_q_lo,
        "var_d_q_hi": var_d_q_hi,
        "osc_rows": osc_cb_hi,
        "tail_underflow": tail_underflow,
        "proj_ok": ((max_err_z <= 0.05) & (~proj_uf) & shift_fin).all().unsqueeze(0),
        "lin_abs_rows": lin_abs_rows,
        "err_lin_rows": err_lin_rows,
        "any_lin_nz_rows": any_lin_nz_rows,
        "extra_err_gain": extra_err_gain,
        "extra_err_lq": extra_err_lq,
    }
    if kl_d_rows is not None:
        out_c["kl_d_rows"] = kl_d_rows
    return out_c


@torch.no_grad()
def tiled_kl_and_certs_from_hidden_v80(
    norm_h_teacher: Tensor,
    norm_h_base: Tensor,
    norm_h_cand: Tensor,
    lm_head_weight: Tensor,
    *,
    norm_h_direct: Tensor | None = None,
    weights: Tensor | None = None,
    vocab_tile: int = 1024,
    row_chunk: int = DEFAULT_KL_ROW_CHUNK_V80,
    allow_full_vocab_tile: bool = False,
) -> dict[str, Tensor]:
    """Row-chunked, head-anchored, 106-bit TwoSum vocab-tiled exact KL + ``rho_cert`` (bounded tile VRAM!)."""
    if (
        norm_h_teacher.ndim != 2
        or norm_h_base.shape != norm_h_teacher.shape
        or norm_h_cand.shape != norm_h_teacher.shape
    ):
        raise ValueError("norm_h_teacher, norm_h_base, norm_h_cand must have identical [M, d] shape")
    m_rows, d_model = int(norm_h_teacher.shape[0]), int(norm_h_teacher.shape[1])
    v_sz = int(lm_head_weight.shape[0])
    if v_sz <= 0 or d_model <= 0 or tuple(lm_head_weight.shape) != (v_sz, d_model):
        raise ValueError("lm_head_weight [V, d] shape mismatch or empty vocab/hidden dim")
    if isinstance(vocab_tile, bool) or not isinstance(vocab_tile, int) or vocab_tile <= 0:
        raise ValueError(f"vocab_tile must be a positive int, got {vocab_tile!r}")
    if isinstance(row_chunk, bool) or not isinstance(row_chunk, int) or row_chunk <= 0:
        raise ValueError(f"row_chunk must be a positive int, got {row_chunk!r}")
    if v_sz > 1 and vocab_tile >= v_sz and not allow_full_vocab_tile:
        raise ValueError(
            f"vocab_tile ({vocab_tile}) must be strictly < vocab_size ({v_sz}) to prevent [M, V] allocation"
        )
    if norm_h_direct is not None and norm_h_direct.shape != norm_h_teacher.shape:
        raise ValueError("norm_h_direct shape mismatch")

    dev = norm_h_teacher.device
    w, w_ok = _normalize_weights_f64(weights, m_rows, dev)
    v_step = int(vocab_tile)
    r_step = min(m_rows, int(row_chunk))
    gamma_d = 0.55 * float(d_model + 1) * _EPS_F64

    w_min = torch.full((1, d_model), float("inf"), device=dev, dtype=torch.float64)
    w_max = torch.full((1, d_model), -float("inf"), device=dev, dtype=torch.float64)
    head_fin = torch.ones((), device=dev, dtype=torch.bool)
    for v0 in range(0, v_sz, v_step):
        v1 = min(v_sz, v0 + v_step)
        w_blk = lm_head_weight[v0:v1].detach().to(device=dev, dtype=torch.float64)
        head_fin = head_fin & torch.isfinite(w_blk).all()
        w_min = torch.minimum(w_min, w_blk.amin(dim=0, keepdim=True))
        w_max = torch.maximum(w_max, w_blk.amax(dim=0, keepdim=True))
    same_sign = ((w_min > 0.0) & (w_max > 0.0)) | ((w_min < 0.0) & (w_max < 0.0))
    w_mid = 0.5 * w_min + 0.5 * w_max
    span = w_max - w_min
    narrow = same_sign & torch.isfinite(span) & (span <= 0.25 * torch.maximum(w_min.abs(), w_max.abs()))
    w_anchor = torch.where(narrow, w_mid, torch.zeros_like(w_mid))

    # R13-09: Cast hidden states to FP64 strictly per row chunk & write directly into preallocated [M] buffers!
    f_keys = (
        "kl_q_rows",
        "kl_c_rows",
        "lin_rows",
        "d_q_c_rows",
        "var_d_q",
        "var_d_q_hi",
        "osc_rows",
        "lin_abs_rows",
        "err_lin_rows",
        "extra_err_gain",
        "extra_err_lq",
    )
    bufs: dict[str, Tensor] = {k: torch.empty((m_rows,), device=dev, dtype=torch.float64) for k in f_keys}
    tail_uf_all = torch.empty((m_rows,), device=dev, dtype=torch.bool)
    kl_d_rows = torch.empty((m_rows,), device=dev, dtype=torch.float64) if norm_h_direct is not None else None
    in_fin = head_fin
    direct_fin = torch.ones((), device=dev, dtype=torch.bool)
    proj_ok_all = torch.ones((), device=dev, dtype=torch.bool)
    any_lin_nz = torch.zeros((), device=dev, dtype=torch.bool)
    for r0 in range(0, m_rows, r_step):
        r1 = min(m_rows, r0 + r_step)
        ht_c = norm_h_teacher[r0:r1].detach().to(dtype=torch.float64)
        hb_c = norm_h_base[r0:r1].detach().to(device=dev, dtype=torch.float64)
        hc_c = norm_h_cand[r0:r1].detach().to(device=dev, dtype=torch.float64)
        hd_c = norm_h_direct[r0:r1].detach().to(device=dev, dtype=torch.float64) if norm_h_direct is not None else None
        in_fin = in_fin & torch.isfinite(ht_c).all() & torch.isfinite(hb_c).all() & torch.isfinite(hc_c).all()
        if hd_c is not None:
            direct_fin = direct_fin & torch.isfinite(hd_c).all()
        ck = _tiled_kl_chunk_rows_v80(ht_c, hb_c, hc_c, hd_c, lm_head_weight, w_anchor, v_step, gamma_d)
        for k in f_keys:
            bufs[k][r0:r1] = ck[k]
        tail_uf_all[r0:r1] = ck["tail_underflow"]
        if kl_d_rows is not None:
            kl_d_rows[r0:r1] = ck["kl_d_rows"]
        proj_ok_all = proj_ok_all & ck["proj_ok"].all()
        any_lin_nz = any_lin_nz | ((w[r0:r1] > 0.0) & ck["any_lin_nz_rows"]).any()

    return _finalize_kl_certs_v80(
        w,
        w_ok,
        in_fin,
        bufs["kl_q_rows"],
        bufs["kl_c_rows"],
        bufs["lin_rows"],
        bufs["d_q_c_rows"],
        bufs["var_d_q"],
        bufs["osc_rows"],
        tail_uf_all,
        bufs["lin_abs_rows"],
        kl_d_rows,
        direct_fin,
        extra_err_gain_rows=bufs["extra_err_gain"],
        extra_err_lq_rows=bufs["extra_err_lq"],
        var_d_q_hi=bufs["var_d_q_hi"],
        proj_ok=proj_ok_all,
        v_sz=v_sz,
        err_lin_rows=bufs["err_lin_rows"],
        any_lin_nz=any_lin_nz,
    )
