# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Content-hashed independent-fact corpus & exact admissible Chord dyadic retrieval memory."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import torch
from torch import Tensor
from torch._subclasses.fake_tensor import is_fake

from chord_v80.blackbox_recreation.ledgers import compute_fano_fact_bits_lower_bound_v80
from chord_v80.blackbox_recreation.numerics import extract_bool_v80, extract_float_v80, solve_spd_f64_v80

__all__ = [
    "ChordDyadicFactMemoryV80",
    "IndependentFactCorpusV80",
    "build_independent_fact_corpus_v80",
    "run_a7_fair_fact_comparison_arm_v80",
    "verify_fact_corpus_integrity_v80",
]


@dataclass(frozen=True)
class IndependentFactCorpusV80:
    """Content-hashed disjoint train/eval controlled independent-fact dataset (`#2071 §6.5`)."""

    train_keys: Tensor
    train_answers: Tensor
    eval_keys: Tensor
    eval_answers: Tensor
    alphabet_size: int
    key_dim: int
    train_content_sha256: str
    eval_content_sha256: str
    disjoint_verified: bool


def _ordered_pair_digest(keys: Tensor, answers: Tensor, *, alphabet_size: int, key_dim: int) -> str:
    """Hash lossless dtype-preserving ``(key, answer)`` pairs + bound alphabet/key_dim metadata."""
    k_raw_rows = keys.detach().contiguous().to("cpu").tolist()
    a_rows = answers.detach().contiguous().to("cpu").tolist()
    pair_hashes: list[str] = [f"meta:alphabet_size={int(alphabet_size)}:key_dim={int(key_dim)}:n={len(a_rows)}"]
    for idx, (kr, ar) in enumerate(zip(k_raw_rows, a_rows, strict=True)):
        rkh = hashlib.sha256(f"{keys.dtype}:{kr!r}".encode()).hexdigest()
        ph = hashlib.sha256(f"{idx}:{rkh}:{answers.dtype}:{ar!r}".encode()).hexdigest()
        pair_hashes.append(ph)
    return hashlib.sha256("|".join(pair_hashes).encode("utf-8")).hexdigest()


def _directions_disjoint_f64_v80(keys_a: Tensor, keys_b: Tensor, *, same_split: bool) -> bool:
    """Layout-independent scale-invariant direction collision check with explicit FP uncertainty tolerance."""
    if keys_a.ndim != 2 or keys_b.ndim != 2 or int(keys_a.shape[1]) != int(keys_b.shape[1]):
        return False
    n_a, d_k = int(keys_a.shape[0]), int(keys_a.shape[1])
    n_b = int(keys_b.shape[0])
    if n_a == 0 or n_b == 0:
        return True
    ua, nza = _normalize_rows_scale_invariant_f64_v80(keys_a, device=torch.device("cpu"))
    ub, nzb = (ua, nza) if same_split else _normalize_rows_scale_invariant_f64_v80(keys_b, device=torch.device("cpu"))
    eps_a = (
        float(torch.finfo(keys_a.dtype).eps) if keys_a.is_floating_point() else float(torch.finfo(torch.float64).eps)
    )
    eps_b = (
        float(torch.finfo(keys_b.dtype).eps) if keys_b.is_floating_point() else float(torch.finfo(torch.float64).eps)
    )
    tol_sq = (64.0 * (float(d_k) ** 0.5) * max(eps_a, eps_b)) ** 2
    chunk = 128
    for st in range(0, n_a, chunk):
        en = min(n_a, st + chunk)
        u_c = ua[st:en]
        nz_c = nza[st:en]
        diff_sq = (u_c.unsqueeze(1) - ub.unsqueeze(0)).square().sum(dim=-1)
        both_z = (~nz_c.unsqueeze(1)) & (~nzb.unsqueeze(0))
        both_nz = nz_c.unsqueeze(1) & nzb.unsqueeze(0)
        coll = both_z | (both_nz & (diff_sq <= tol_sq))
        if same_split:
            r_idx = torch.arange(st, en, dtype=torch.int64).unsqueeze(1)
            c_idx = torch.arange(n_b, dtype=torch.int64).unsqueeze(0)
            coll = coll & (r_idx != c_idx)
        if bool(coll.any().item()):
            return False
    return True


def verify_fact_corpus_integrity_v80(corpus: IndependentFactCorpusV80) -> dict[str, Any]:
    """Recompute lossless metadata-bound hashes & verify answer ranges, uniqueness & cross-split disjointness."""
    meta_ok = (
        not isinstance(corpus.alphabet_size, bool)
        and isinstance(corpus.alphabet_size, int)
        and corpus.alphabet_size >= 2
        and not isinstance(corpus.key_dim, bool)
        and isinstance(corpus.key_dim, int)
        and corpus.key_dim >= 1
        and corpus.train_keys.ndim == 2
        and corpus.eval_keys.ndim == 2
        and int(corpus.train_keys.shape[1]) == corpus.key_dim
        and int(corpus.eval_keys.shape[1]) == corpus.key_dim
    )
    tr_sha = _ordered_pair_digest(
        corpus.train_keys, corpus.train_answers, alphabet_size=corpus.alphabet_size, key_dim=corpus.key_dim
    )
    ev_sha = _ordered_pair_digest(
        corpus.eval_keys, corpus.eval_answers, alphabet_size=corpus.alphabet_size, key_dim=corpus.key_dim
    )
    answers_dtype_ok = (
        meta_ok
        and corpus.train_answers.ndim == 1
        and corpus.eval_answers.ndim == 1
        and int(corpus.train_answers.shape[0]) == int(corpus.train_keys.shape[0])
        and int(corpus.eval_answers.shape[0]) == int(corpus.eval_keys.shape[0])
        and corpus.train_answers.dtype in (torch.int32, torch.int64)
        and corpus.eval_answers.dtype in (torch.int32, torch.int64)
    )
    answers_range_ok = answers_dtype_ok
    if answers_dtype_ok:
        if int(corpus.train_answers.numel()) > 0:
            tr_lo, tr_hi = int(corpus.train_answers.amin().item()), int(corpus.train_answers.amax().item())
            answers_range_ok = answers_range_ok and (0 <= tr_lo and tr_hi < corpus.alphabet_size)
        if int(corpus.eval_answers.numel()) > 0:
            ev_lo, ev_hi = int(corpus.eval_answers.amin().item()), int(corpus.eval_answers.amax().item())
            answers_range_ok = answers_range_ok and (0 <= ev_lo and ev_hi < corpus.alphabet_size)
    tr_unique = _directions_disjoint_f64_v80(corpus.train_keys, corpus.train_keys, same_split=True)
    ev_unique = _directions_disjoint_f64_v80(corpus.eval_keys, corpus.eval_keys, same_split=True)
    cross_disjoint = _directions_disjoint_f64_v80(corpus.train_keys, corpus.eval_keys, same_split=False)
    return {
        "train_content_sha256": tr_sha,
        "eval_content_sha256": ev_sha,
        "answers_dtype_ok": answers_dtype_ok,
        "answers_range_ok": answers_range_ok,
        "train_unique": tr_unique,
        "eval_unique": ev_unique,
        "cross_disjoint": cross_disjoint,
        "disjoint_verified": tr_unique and ev_unique and cross_disjoint and answers_range_ok,
        "hashes_match_stored": (tr_sha == corpus.train_content_sha256) and (ev_sha == corpus.eval_content_sha256),
    }


def build_independent_fact_corpus_v80(
    *,
    num_train: int = 32,
    num_eval: int = 32,
    alphabet_size: int = 16,
    key_dim: int = 16,
    seed: int = 1337,
    device: torch.device | str = "cpu",
) -> IndependentFactCorpusV80:
    """Generate deterministic independent ``(key, answer)`` facts with verified unique & disjoint keys."""
    for name, val, lo in (
        ("num_train", num_train, 1),
        ("num_eval", num_eval, 1),
        ("alphabet_size", alphabet_size, 2),
        ("key_dim", key_dim, 4),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise ValueError(f"{name} must be int >= {lo}, got {val!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be int, got {seed!r}")

    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = num_train + num_eval
    raw_keys = torch.randn((total, key_dim), generator=gen, dtype=torch.float32)
    raw_keys = raw_keys / raw_keys.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-12)
    answers = torch.randint(0, alphabet_size, (total,), generator=gen, dtype=torch.int64)

    tr_k = raw_keys[:num_train].clone()
    ev_k = raw_keys[num_train:].clone()
    tr_a = answers[:num_train].clone()
    ev_a = answers[num_train:].clone()

    tr_sha = _ordered_pair_digest(tr_k, tr_a, alphabet_size=alphabet_size, key_dim=key_dim)
    ev_sha = _ordered_pair_digest(ev_k, ev_a, alphabet_size=alphabet_size, key_dim=key_dim)
    disjoint = (
        _directions_disjoint_f64_v80(tr_k, tr_k, same_split=True)
        and _directions_disjoint_f64_v80(ev_k, ev_k, same_split=True)
        and _directions_disjoint_f64_v80(tr_k, ev_k, same_split=False)
    )

    return IndependentFactCorpusV80(
        train_keys=tr_k.to(dev),
        train_answers=tr_a.to(dev),
        eval_keys=ev_k.to(dev),
        eval_answers=ev_a.to(dev),
        alphabet_size=alphabet_size,
        key_dim=key_dim,
        train_content_sha256=tr_sha,
        eval_content_sha256=ev_sha,
        disjoint_verified=disjoint,
    )


def _binomial_upper_tail_v80(n_trials: int, k_hits: int, prob: float) -> float:
    """Exact log-space binomial upper tail ``P(Bin(n, p) >= k)`` (overflow-free, zero SciPy)."""
    if k_hits <= 0:
        return 1.0
    if k_hits > n_trials or prob <= 0.0:
        return 0.0
    if prob >= 1.0:
        return 1.0
    log_p = math.log(prob)
    log_q = math.log1p(-prob)
    lg_n = math.lgamma(n_trials + 1)
    log_terms = [
        lg_n - math.lgamma(j + 1) - math.lgamma(n_trials - j + 1) + j * log_p + (n_trials - j) * log_q
        for j in range(k_hits, n_trials + 1)
    ]
    m_lt = max(log_terms)
    return min(1.0, math.exp(m_lt) * sum(math.exp(lt - m_lt) for lt in log_terms))


def _binomial_one_sided_lcb_v80(n_trials: int, k_hits: int, *, alpha: float = 0.01) -> float:
    """Exact Clopper-Pearson one-sided ``(1 - alpha)`` lower confidence bound for ``Bin(n, p)``."""
    if k_hits <= 0:
        return 0.0
    if k_hits >= n_trials:
        return float(alpha ** (1.0 / float(n_trials)))
    lo, hi = 0.0, float(k_hits) / float(n_trials)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binomial_upper_tail_v80(n_trials, k_hits, mid) < alpha:
            lo = mid
        else:
            hi = mid
    return lo


@torch.no_grad()
def _normalize_rows_scale_invariant_f64_v80(x: Tensor, *, device: torch.device | None = None) -> tuple[Tensor, Tensor]:
    """Layout-independent positive-scale-invariant FP64 L2 row normalization & nonzero-row mask."""
    x64 = x.detach().to(device=x.device if device is None else device, dtype=torch.float64).contiguous()
    row_max = x64.abs().amax(dim=-1, keepdim=True)
    nz = row_max > 0.0
    scaled = x64 / torch.where(nz, row_max, torch.ones_like(row_max))
    norm = scaled.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1.0e-300)
    return torch.where(nz, scaled / norm, torch.zeros_like(scaled)), nz.squeeze(-1)


class ChordDyadicFactMemoryV80:
    """Exact admissible Chord dyadic retrieval memory with owned storage & charged payload accounting."""

    def __init__(self, keys: Tensor, answers: Tensor, *, block_size: int = 8) -> None:
        if keys.ndim != 2 or answers.ndim != 1 or int(keys.shape[0]) != int(answers.shape[0]):
            raise ValueError("keys [N, d] and answers [N] must match in N")
        if int(keys.shape[0]) == 0 or int(keys.shape[1]) == 0:
            raise ValueError("keys and answers must be non-empty")
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError(f"block_size must be int >= 1, got {block_size!r}")
        if answers.is_floating_point() or answers.dtype == torch.bool:
            raise ValueError(f"Stored answers must have integer dtype, got {answers.dtype}")
        if not is_fake(keys) and not bool(torch.isfinite(keys).all().item()):
            raise ValueError("Stored memory keys must be finite")

        # Own compact contiguous FP64 unit-norm + exact raw keys (preserve int64/uint64!) & validity mask!
        k_norm, k_nz = _normalize_rows_scale_invariant_f64_v80(keys)
        self.keys = k_norm.contiguous().clone()
        raw_dt = (
            keys.dtype
            if keys.dtype in (torch.uint64, torch.int64)
            else (torch.int64 if not keys.is_floating_point() else torch.float64)
        )
        self.raw_keys = keys.detach().to(raw_dt).contiguous().clone()
        self.key_valid = k_nz.contiguous().clone()
        ans_dt = torch.uint64 if answers.dtype == torch.uint64 else torch.int64
        self.answers = answers.detach().to(ans_dt).contiguous().clone()
        self.num_records = int(self.keys.shape[0])
        self.key_dim = int(self.keys.shape[1])
        self.block_size = min(block_size, self.num_records)

        n_blocks = (self.num_records + self.block_size - 1) // self.block_size
        centroids: list[Tensor] = []
        radii: list[Tensor] = []
        for b_idx in range(n_blocks):
            lo = b_idx * self.block_size
            hi = min(self.num_records, lo + self.block_size)
            blk = self.keys[lo:hi]
            v_m = self.key_valid[lo:hi]
            v_f = v_m.to(torch.float64)
            v_cnt = v_f.sum()
            has_v = v_cnt > 0.0
            ctr = (blk * v_f.unsqueeze(-1)).sum(dim=0) / v_cnt.clamp_min(1.0)
            dists = (blk - ctr.unsqueeze(0)).square().sum(dim=-1).sqrt()
            rad_v = torch.where(v_m, dists, torch.zeros_like(dists)).amax()
            rad = torch.where(has_v, rad_v, torch.full_like(rad_v, -float("inf")))
            centroids.append(ctr)
            radii.append(rad)
        self.block_centroids = torch.stack(centroids, dim=0).contiguous()
        self.block_radii = torch.stack(radii, dim=0).contiguous()

    @property
    def memory_payload_bytes(self) -> int:
        """Exact charged storage payload (unit + raw keys + validity mask + answers + dyadic centroids & radii)."""
        bufs = (self.keys, self.raw_keys, self.key_valid, self.answers, self.block_centroids, self.block_radii)
        return sum(int(t.numel()) * int(t.element_size()) for t in bufs)

    @torch.no_grad()
    def query(
        self,
        query_keys: Tensor,
        *,
        initial_blocks: int = 2,
        min_cosine: float | Fraction = 0.5,
        exact_branch_and_bound: bool = True,
        return_diagnostics: bool = True,
    ) -> dict[str, Any]:
        """Dyadic admissible branch-and-bound retrieval guaranteeing exact nearest neighbor."""
        if query_keys.ndim != 2 or int(query_keys.shape[1]) != self.key_dim or int(query_keys.shape[0]) == 0:
            raise ValueError(f"query_keys must be non-empty [Q, {self.key_dim}], got {tuple(query_keys.shape)}")
        if isinstance(initial_blocks, bool) or not isinstance(initial_blocks, int) or initial_blocks < 1:
            raise ValueError(f"initial_blocks must be int >= 1, got {initial_blocks!r}")
        if isinstance(min_cosine, bool):
            raise ValueError(f"min_cosine must lie in [-1, 1], got {min_cosine!r}")
        if isinstance(min_cosine, Fraction):
            if not (Fraction(-1) <= min_cosine <= Fraction(1)):
                raise ValueError(f"min_cosine must lie in [-1, 1], got {min_cosine!r}")
            thr_exact = min_cosine
        else:
            if not math.isfinite(float(min_cosine)) or not (-1.0 <= float(min_cosine) <= 1.0):
                raise ValueError(f"min_cosine must lie in [-1, 1], got {min_cosine!r}")
            thr_exact = Fraction(float(min_cosine))
        min_cos_f = float(thr_exact)

        if not is_fake(query_keys) and not bool(torch.isfinite(query_keys).all().item()):
            raise ValueError("query_keys must be finite")

        dev = self.keys.device
        q_norm, q_nz = _normalize_rows_scale_invariant_f64_v80(query_keys, device=dev)
        n_q = int(q_norm.shape[0])
        n_blocks = int(self.block_centroids.shape[0])

        # Stage 1: Exact FP64 Cauchy-Schwarz block upper bounds: q . c_b + ||q|| * r_b (-inf for all-zero blocks)
        blk_ub = (q_norm @ self.block_centroids.transpose(0, 1)) + self.block_radii.unsqueeze(0)
        sorted_ub, sorted_blk = torch.sort(blk_ub, dim=-1, descending=True)

        best_sim = torch.full((n_q,), -float("inf"), device=dev, dtype=torch.float64)
        best_idx = torch.zeros((n_q,), device=dev, dtype=torch.int64)
        max_rounds = n_blocks if exact_branch_and_bound else min(initial_blocks, n_blocks)
        blocks_visited = 0

        # Stage 2: Score ONLY candidate valid (nonzero) records; strictly admissible FP64 prune when ub + eps < best!
        cos_tol = 4.0 * float(self.key_dim + 2) * float(torch.finfo(torch.float64).eps)
        tie_band = 2.0 * cos_tol
        prune_margin = max(1.0e-12, tie_band + 1.0e-12)
        visited_ids: list[Tensor] = []
        visited_sims: list[Tensor] = []
        for r_idx in range(max_rounds):
            if exact_branch_and_bound and r_idx >= initial_blocks and not is_fake(best_sim):
                if bool((sorted_ub[:, r_idx] + prune_margin < best_sim).all().item()):
                    break
            blocks_visited += 1
            b_ids = sorted_blk[:, r_idx]  # [Q]
            offsets = torch.arange(self.block_size, device=dev, dtype=torch.int64).unsqueeze(0)  # [1, Bsz]
            rec_ids = b_ids.unsqueeze(1) * self.block_size + offsets  # [Q, Bsz]
            valid_rec = rec_ids < self.num_records
            safe_ids = rec_ids.clamp_max(self.num_records - 1)
            k_blk = self.keys.index_select(0, safe_ids.reshape(-1)).reshape(n_q, self.block_size, self.key_dim)
            kv_blk = self.key_valid.index_select(0, safe_ids.reshape(-1)).reshape(n_q, self.block_size)
            dot_s = torch.einsum("qd,qbd->qb", q_norm, k_blk).clamp(-1.0, 1.0)
            chord_s = (1.0 - 0.5 * (q_norm.unsqueeze(1) - k_blk).square().sum(dim=-1)).clamp(-1.0, 1.0)
            sims = torch.where(dot_s > 0.999, chord_s, dot_s)
            sims = torch.where(valid_rec & kv_blk, sims, torch.full_like(sims, -float("inf")))
            if exact_branch_and_bound and not is_fake(best_sim):
                visited_ids.append(safe_ids)
                visited_sims.append(sims)
            blk_best_sim, blk_best_local = sims.max(dim=-1)
            blk_best_rec = safe_ids.gather(1, blk_best_local.unsqueeze(1)).squeeze(1)
            better = blk_best_sim > best_sim
            best_sim = torch.where(better, blk_best_sim, best_sim)
            best_idx = torch.where(better, blk_best_rec, best_idx)

        # Degenerate zero-norm queries & zero-norm stored keys have undefined cosine and are unconditional misses!
        has_valid_match = q_nz & torch.isfinite(best_sim)
        best_sim = torch.where(has_valid_match, best_sim, torch.zeros_like(best_sim))
        exact_pos_col = torch.zeros((n_q,), device=dev, dtype=torch.bool)
        if exact_branch_and_bound and (not is_fake(best_sim)) and bool(has_valid_match.any().item()) and visited_ids:
            # Pruning-pure tie detection: inspect ONLY visited blocks (pruned blocks are provably < best - tie_band)!
            v_ids_all = torch.cat(visited_ids, dim=1)
            v_sims_all = torch.cat(visited_sims, dim=1)
            near_top = has_valid_match.unsqueeze(1) & (v_sims_all >= (best_sim - tie_band).unsqueeze(1))
            needs_exact = (near_top.sum(dim=-1) > 1) | (has_valid_match & ((best_sim - min_cos_f).abs() <= cos_tol))
            if bool(needs_exact.any().item()):
                thr_s = 1 if thr_exact > 0 else (-1 if thr_exact < 0 else 0)
                thr_key = (thr_s, Fraction(thr_s) * thr_exact * thr_exact)
                q_raw_dt = (
                    query_keys.dtype
                    if query_keys.dtype in (torch.uint64, torch.int64)
                    else (torch.int64 if not query_keys.is_floating_point() else torch.float64)
                )
                q_raw = query_keys.detach().to(device="cpu", dtype=q_raw_dt).contiguous()
                k_raw_all = self.raw_keys.detach().to("cpu")
                b_cpu = best_sim.detach().to("cpu").tolist()
                idx_cpu = best_idx.detach().to("cpu").tolist()
                col_flags = [False] * n_q
                nt_cpu = near_top.detach().to("cpu")
                vid_cpu = v_ids_all.detach().to("cpu")
                for qi, do_ex in enumerate(needs_exact.detach().to("cpu").tolist()):
                    if not do_ex:
                        continue
                    slots = torch.nonzero(nt_cpu[qi], as_tuple=False).reshape(-1).tolist()
                    cands = list(dict.fromkeys([int(vid_cpu[qi, int(s)].item()) for s in slots]))
                    if idx_cpu[qi] not in cands:
                        cands.append(int(idx_cpu[qi]))
                    fq = [Fraction(v) for v in q_raw[qi].tolist()]
                    den_q = sum(v * v for v in fq)
                    best_key: tuple[int, Fraction] | None = None
                    best_c, best_is_col, best_hit = int(idx_cpu[qi]), False, False
                    for ci in cands:
                        fk = [Fraction(v) for v in k_raw_all[ci].tolist()]
                        num = sum(a * b for a, b in zip(fq, fk, strict=True))
                        den_k = sum(b * b for b in fk)
                        sgn = 1 if num > 0 else (-1 if num < 0 else 0)
                        rk = (sgn, Fraction(sgn) * (num * num) / den_k) if den_k > 0 else (-2, Fraction(0))
                        is_col = (sgn > 0) and (num * num == den_q * den_k)
                        is_hit = (
                            (den_k > 0)
                            and (den_q > 0)
                            and ((sgn, Fraction(sgn) * (num * num) / (den_q * den_k)) >= thr_key)
                        )
                        if best_key is None or rk > best_key or (rk == best_key and ci < best_c):
                            best_key, best_c, best_is_col, best_hit = rk, ci, is_col, is_hit
                    idx_cpu[qi] = best_c
                    if best_is_col:
                        col_flags[qi], b_cpu[qi] = True, 1.0
                    elif not best_hit:
                        b_cpu[qi] = min(b_cpu[qi], math.nextafter(min_cos_f, -math.inf))
                    else:
                        b_cpu[qi] = max(b_cpu[qi], min_cos_f)
                exact_pos_col = torch.tensor(col_flags, device=dev, dtype=torch.bool)
                best_sim = torch.tensor(b_cpu, device=dev, dtype=torch.float64)
                best_idx = torch.tensor(idx_cpu, device=dev, dtype=torch.int64)
        hit_mask = has_valid_match & (best_sim >= min_cos_f)
        pred_answers = self.answers.index_select(0, best_idx)
        if not return_diagnostics:
            return {"pred_answers": pred_answers, "best_cosine": best_sim, "hit_mask": hit_mask}
        thr_unc_t = (has_valid_match & (~exact_pos_col) & ((best_sim - min_cos_f).abs() <= cos_tol)).any()
        thr_unc = extract_bool_v80(thr_unc_t, fake_default=False)
        return {
            "pred_answers": pred_answers,
            "best_indices": best_idx,
            "best_cosine": best_sim,
            "hit_mask": hit_mask,
            "hit_rate": extract_float_v80(hit_mask.to(torch.float64).mean(), fake_default=1.0),
            "fallback_rate": extract_float_v80((~hit_mask).to(torch.float64).mean(), fake_default=0.0),
            "blocks_visited": blocks_visited,
            "total_blocks": n_blocks,
            "threshold_uncertain": thr_unc,
            "exact_certified": bool(exact_branch_and_bound) and (not thr_unc),
            "arithmetic_precision": "float64",
            "zero_query_policy": "unconditional_miss",
            "memory_payload_bytes": self.memory_payload_bytes,
        }

    @torch.no_grad()
    def evaluate_fact_retention(
        self,
        query_keys: Tensor,
        gold_answers: Tensor,
        *,
        alphabet_size: int,
        parametric_accuracy: float,
        parametric_bits_received: float,
        fano_alpha: float = 0.01,
    ) -> dict[str, Any]:
        """Compare exact dyadic retrieval retention vs measured parametric accuracy & uncertainty-aware Fano bound."""
        if isinstance(fano_alpha, bool) or not (0.0 < float(fano_alpha) < 0.5):
            raise ValueError(f"fano_alpha must lie in (0, 0.5), got {fano_alpha!r}")
        if isinstance(parametric_accuracy, bool) or not (0.0 <= float(parametric_accuracy) <= 1.0):
            raise ValueError(f"parametric_accuracy must be finite in [0, 1], got {parametric_accuracy!r}")
        if isinstance(parametric_bits_received, bool) or not (0.0 <= float(parametric_bits_received) < math.inf):
            raise ValueError(f"parametric_bits_received must be finite >= 0, got {parametric_bits_received!r}")
        if query_keys.ndim != 2 or gold_answers.ndim != 1 or int(gold_answers.shape[0]) != int(query_keys.shape[0]):
            raise ValueError(f"gold_answers must be 1D matching query_keys rows, got {tuple(gold_answers.shape)}")
        if gold_answers.is_floating_point() or gold_answers.dtype == torch.bool:
            raise ValueError(f"gold_answers must have integer dtype, got {gold_answers.dtype}")
        if not is_fake(gold_answers):
            if not gold_answers.is_signed():
                g_vals = gold_answers.detach().to("cpu").tolist()
                if any(v < 0 or v >= int(alphabet_size) for v in g_vals):
                    raise ValueError(f"gold_answers out of [0, {alphabet_size})")
            else:
                g_lo, g_hi = int(gold_answers.amin().item()), int(gold_answers.amax().item())
                if g_lo < 0 or g_hi >= int(alphabet_size):
                    raise ValueError(f"gold_answers out of [0, {alphabet_size}): [{g_lo}, {g_hi}]")
        res = self.query(query_keys, initial_blocks=2, exact_branch_and_bound=True)
        pred_a = res["pred_answers"]
        if pred_a.dtype == torch.uint64 or gold_answers.dtype == torch.uint64:
            gold_u = gold_answers.to(device=self.keys.device, dtype=torch.uint64)
            is_u = pred_a.dtype == torch.uint64
            eq_mask = (pred_a == gold_u) if is_u else ((pred_a >= 0) & (pred_a.to(torch.uint64) == gold_u))
        else:
            eq_mask = pred_a == gold_answers.to(device=self.keys.device, dtype=torch.int64)
        correct = res["hit_mask"] & eq_mask
        ret_acc = extract_float_v80(correct.to(torch.float64).mean(), fake_default=1.0)
        n_eval = int(gold_answers.shape[0])
        acc_c = max(0.0, min(1.0, float(parametric_accuracy)))
        k_hits = int(round(acc_c * n_eval))
        acc_lcb = _binomial_one_sided_lcb_v80(n_eval, k_hits, alpha=float(fano_alpha))
        null_pval = _binomial_upper_tail_v80(n_eval, k_hits, 1.0 / float(alphabet_size))
        fano_pt = compute_fano_fact_bits_lower_bound_v80(
            num_facts=n_eval, alphabet_size=alphabet_size, target_retention=acc_c
        )
        fano_lcb = compute_fano_fact_bits_lower_bound_v80(
            num_facts=n_eval, alphabet_size=alphabet_size, target_retention=acc_lcb
        )
        respects_fano = float(parametric_bits_received) + 1.0e-6 >= float(fano_lcb["shannon_bits_lower_bound"])
        return {
            "retrieval_accuracy": ret_acc,
            "retrieval_hit_rate": float(res["hit_rate"]),
            "retrieval_fallback_rate": float(res["fallback_rate"]),
            "threshold_uncertain": bool(res["threshold_uncertain"]),
            "exact_certified": bool(res["exact_certified"]),
            "blocks_visited": int(res["blocks_visited"]),
            "total_blocks": int(res["total_blocks"]),
            "memory_payload_bytes": self.memory_payload_bytes,
            "parametric_accuracy": float(parametric_accuracy),
            "parametric_accuracy_lcb": acc_lcb,
            "binomial_null_pvalue": null_pval,
            "fano_alpha": float(fano_alpha),
            "parametric_bits_received": float(parametric_bits_received),
            "fano_bits_lower_bound": float(fano_pt["shannon_bits_lower_bound"]),
            "fano_bits_lcb_lower_bound": float(fano_lcb["shannon_bits_lower_bound"]),
            "parametric_respects_fano": respects_fano,
        }


@torch.no_grad()
def run_a7_fair_fact_comparison_arm_v80(suite: Any) -> dict[str, Any]:
    """A7: Fair comparative independent-fact study (acquired train facts -> parametric vs Chord dyadic memory)."""
    fc: IndependentFactCorpusV80 = suite.fact_corpus
    n_tr = int(fc.train_keys.shape[0])
    a_sz = int(fc.alphabet_size)
    d_k = int(fc.key_dim)
    acquired_bits = float(n_tr) * math.log2(float(a_sz))

    x_tr = fc.train_keys.to(torch.float64)
    y_oh = torch.zeros((n_tr, a_sz), device=x_tr.device, dtype=torch.float64)
    y_oh.scatter_(1, fc.train_answers.unsqueeze(1), 1.0)
    gram_p = x_tr.transpose(0, 1) @ x_tr + 1.0e-2 * torch.eye(d_k, device=x_tr.device, dtype=torch.float64)
    rhs_p = x_tr.transpose(0, 1) @ y_oh
    sol_p = solve_spd_f64_v80(gram_p, rhs_p)
    w_param = sol_p["solution"]

    pred_param_train = (x_tr @ w_param).argmax(dim=-1)
    param_recall_acc = extract_float_v80(
        (pred_param_train == fc.train_answers).to(torch.float64).mean(), fake_default=0.5
    )
    pred_param_eval = (fc.eval_keys.to(torch.float64) @ w_param).argmax(dim=-1)
    param_transfer_acc = extract_float_v80(
        (pred_param_eval == fc.eval_answers).to(torch.float64).mean(), fake_default=0.06
    )

    mem = ChordDyadicFactMemoryV80(fc.train_keys, fc.train_answers, block_size=4)
    recall_eval = mem.evaluate_fact_retention(
        fc.train_keys,
        fc.train_answers,
        alphabet_size=a_sz,
        parametric_accuracy=param_recall_acc,
        parametric_bits_received=acquired_bits,
    )
    transfer_eval = mem.evaluate_fact_retention(
        fc.eval_keys,
        fc.eval_answers,
        alphabet_size=a_sz,
        parametric_accuracy=param_transfer_acc,
        parametric_bits_received=0.0,
    )
    return {
        "parametric_solver_ok": bool(sol_p["ok"]),
        "acquired_train_facts": n_tr,
        "acquired_bits_charged": acquired_bits,
        "memory_payload_bytes": mem.memory_payload_bytes,
        "stored_recall": {
            "retrieval_accuracy": recall_eval["retrieval_accuracy"],
            "parametric_accuracy": param_recall_acc,
            "blocks_visited": recall_eval["blocks_visited"],
            "total_blocks": recall_eval["total_blocks"],
            "parametric_respects_fano": recall_eval["parametric_respects_fano"],
            "fano_bits_lower_bound": recall_eval["fano_bits_lower_bound"],
        },
        "disjoint_transfer": {
            "retrieval_accuracy": transfer_eval["retrieval_accuracy"],
            "retrieval_fallback_rate": transfer_eval["retrieval_fallback_rate"],
            "parametric_accuracy": param_transfer_acc,
            "parametric_accuracy_lcb": transfer_eval["parametric_accuracy_lcb"],
            "binomial_null_pvalue": transfer_eval["binomial_null_pvalue"],
            "parametric_respects_fano": transfer_eval["parametric_respects_fano"],
            "fano_bits_lower_bound": transfer_eval["fano_bits_lower_bound"],
            "fano_bits_lcb_lower_bound": transfer_eval["fano_bits_lcb_lower_bound"],
        },
    }
