# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""BF16-safe miniature causal LMs & sealed, content-disjoint synthetic Stage 1 probe suite."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch._subclasses.fake_tensor import is_fake

from chord_v80.blackbox_recreation.evaluator import HeldOutEvaluatorV80
from chord_v80.blackbox_recreation.fact_retrieval import (
    ChordDyadicFactMemoryV80,
    IndependentFactCorpusV80,
    build_independent_fact_corpus_v80,
    verify_fact_corpus_integrity_v80,
)
from chord_v80.blackbox_recreation.fcd_and_gkd import causal_answer_positions_v80
from chord_v80.blackbox_recreation.ledgers import CommonVocabMappingV80, measure_instantiated_model_ledger_v80
from chord_v80.blackbox_recreation.numerics import extract_bool_v80
from chord_v80.blackbox_recreation.oracle import OracleBudgetV80, SealedTeacherOracleV80
from chord_v80.blackbox_recreation.tiled_vocab import (
    effective_vocab_tile_v80,
    tiled_topk_and_tail_logp_v80,
)

__all__ = [
    "MiniCausalLMV80",
    "SyntheticProbeSuiteV80",
    "build_synthetic_probe_suite_v80",
    "clone_student_from_suite_v80",
    "student_tiled_rollout_v80",
    "verify_probe_suite_integrity_v80",
]


class _MiniCausalBlockV80(nn.Module):
    """Compact strictly-causal residual block (int64/FP32 causal mask -> 0.0 BF16 future leakage!)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.norm1 = nn.RMSNorm(d_model, **kw)
        self.proj_v = nn.Linear(d_model, d_model, bias=False, **kw)
        self.proj_o = nn.Linear(d_model, d_model, bias=False, **kw)
        self.norm2 = nn.RMSNorm(d_model, **kw)
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False, **kw)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False, **kw)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False, **kw)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm1(x)
        v = self.proj_v(h)
        t_len = int(v.shape[1])
        # Integer position difference & FP32 mask prevent BF16 rounding leakage at pos >= 257!
        pos = torch.arange(t_len, device=v.device, dtype=torch.int64)
        diff_i = pos.unsqueeze(1) - pos.unsqueeze(0)
        causal_mask = diff_i >= 0
        decay = torch.exp(-0.35 * diff_i.clamp_min(0).to(torch.float32))
        causal_w = torch.where(causal_mask, decay, torch.zeros_like(decay))
        causal_w = (causal_w / causal_w.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)).to(dtype=v.dtype)
        mixed = torch.einsum("ts,bsd->btd", causal_w, v)
        x = x + self.proj_o(mixed)
        h2 = self.norm2(x)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


class MiniCausalLMV80(nn.Module):
    """Lightweight causal LM exposing ``forward_hidden`` (zero ``[M, V]``) and standard ``forward``."""

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int,
        d_ff: int,
        num_layers: int = 2,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if vocab_size < 8 or d_model < 4 or d_ff < 4 or num_layers < 1:
            raise ValueError("Invalid miniature LM dimensions")
        kw = {"device": device, "dtype": dtype}
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.num_layers = int(num_layers)
        self.embed_tokens = nn.Embedding(vocab_size, d_model, **kw)
        self.layers = nn.ModuleList([_MiniCausalBlockV80(d_model, d_ff, **kw) for _ in range(num_layers)])
        self.final_norm = nn.RMSNorm(d_model, **kw)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False, **kw)

    def forward_hidden(self, input_ids: Tensor) -> Tensor:
        x = self.embed_tokens(input_ids.to(torch.int64))
        for layer in self.layers:
            x = layer(x)
        return self.final_norm(x)

    def forward(self, input_ids: Tensor) -> Tensor:
        return self.lm_head(self.forward_hidden(input_ids))


@dataclass(frozen=True)
class SyntheticProbeSuiteV80:
    """Sealed synthetic Stage 1 probe bundle (no direct teacher module attribute exposed!)."""

    seed: int
    teacher_ledger: dict[str, int]
    make_sealed_oracle: Callable[..., SealedTeacherOracleV80]
    evaluator: HeldOutEvaluatorV80
    student_init_state: dict[str, Tensor]
    student_template_cfg: dict[str, int]
    vocab_map: CommonVocabMappingV80
    train_prompts: Tensor
    eval_prompts: Tensor
    protected_train_prompts: Tensor
    protected_eval_prompts: Tensor
    eval_cluster_ids: Tensor
    fact_corpus: IndependentFactCorpusV80
    split_hashes: dict[str, str]
    splits_disjoint: bool


def _ordered_prompt_hashes(prompts: Tensor) -> tuple[list[str], str]:
    rows = prompts.detach().to("cpu").tolist()
    row_hashes = [hashlib.sha256(repr(r).encode("utf-8")).hexdigest() for r in rows]
    ordered = [hashlib.sha256(f"{idx}:{rh}".encode()).hexdigest() for idx, rh in enumerate(row_hashes)]
    return row_hashes, hashlib.sha256("|".join(ordered).encode("utf-8")).hexdigest()


def _ordered_cluster_hash(cluster_ids: Tensor) -> str:
    """Hash exact dtype + raw values of ``cluster_ids`` (never silently casts fractional floats to int!)."""
    vals = cluster_ids.detach().to("cpu").tolist()
    return hashlib.sha256(f"{cluster_ids.dtype}:{vals!r}".encode()).hexdigest()


def verify_probe_suite_integrity_v80(suite: SyntheticProbeSuiteV80) -> dict[str, Any]:
    """Recompute all prompt/cluster/fact digests and verify strict integer dtypes & cross-split disjointness."""
    tr_rh, tr_sha = _ordered_prompt_hashes(suite.train_prompts)
    ev_rh, ev_sha = _ordered_prompt_hashes(suite.eval_prompts)
    pt_rh, pt_sha = _ordered_prompt_hashes(suite.protected_train_prompts)
    pe_rh, pe_sha = _ordered_prompt_hashes(suite.protected_eval_prompts)
    cluster_dtype_ok = (
        suite.eval_cluster_ids.ndim == 1
        and int(suite.eval_cluster_ids.shape[0]) == int(suite.eval_prompts.shape[0])
        and suite.eval_cluster_ids.dtype in (torch.int32, torch.int64)
    )
    cl_sha = _ordered_cluster_hash(suite.eval_cluster_ids)
    fact_check = verify_fact_corpus_integrity_v80(suite.fact_corpus)

    all_splits = [tr_rh, ev_rh, pt_rh, pe_rh]
    within_unique = all(len(set(s)) == len(s) for s in all_splits)
    sets = [set(s) for s in all_splits]
    cross_disjoint = True
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if sets[i] & sets[j]:
                cross_disjoint = False

    recomputed = {
        "train_prompts": tr_sha,
        "eval_prompts": ev_sha,
        "protected_train_prompts": pt_sha,
        "protected_eval_prompts": pe_sha,
        "eval_cluster_ids": cl_sha,
        "fact_train": fact_check["train_content_sha256"],
        "fact_eval": fact_check["eval_content_sha256"],
    }
    hashes_match = (recomputed == dict(suite.split_hashes)) and bool(fact_check["hashes_match_stored"])
    all_ok = (
        within_unique and cross_disjoint and cluster_dtype_ok and bool(fact_check["disjoint_verified"]) and hashes_match
    )
    return {
        "within_unique": within_unique,
        "cross_disjoint": cross_disjoint,
        "cluster_dtype_ok": cluster_dtype_ok,
        "fact_disjoint": bool(fact_check["disjoint_verified"]),
        "hashes_match_stored": hashes_match,
        "recomputed_hashes": recomputed,
        "integrity_ok": all_ok,
    }


def build_synthetic_probe_suite_v80(
    *,
    teacher_vocab: int = 80,
    student_vocab: int = 64,
    teacher_dim: int = 24,
    student_dim: int = 16,
    prompt_len: int = 6,
    num_train: int = 8,
    num_eval: int = 8,
    num_protected_train: int = 4,
    num_protected_eval: int = 4,
    seed: int = 2026,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SyntheticProbeSuiteV80:
    """Build deterministic asymmetric-vocab miniature Teacher/Student & sealed disjoint prompt splits."""
    if student_vocab < 16 or teacher_vocab < student_vocab:
        raise ValueError(f"Require 16 <= student_vocab <= teacher_vocab, got {student_vocab}, {teacher_vocab}")
    if prompt_len < 2 or num_train < 2 or num_eval < 2 or num_protected_train < 2 or num_protected_eval < 2:
        raise ValueError("Prompt length and split sizes must be >= 2")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be int, got {seed!r}")

    torch.manual_seed(seed)
    dev = torch.device(device)
    teacher = MiniCausalLMV80(
        vocab_size=teacher_vocab, d_model=teacher_dim, d_ff=2 * teacher_dim, num_layers=2, device=dev, dtype=dtype
    ).eval()
    student = MiniCausalLMV80(
        vocab_size=student_vocab, d_model=student_dim, d_ff=2 * student_dim, num_layers=2, device=dev, dtype=dtype
    ).eval()
    teacher_ledger = measure_instantiated_model_ledger_v80(teacher)

    # Reserve 4 non-shared tail rows inside student_vocab too so BOTH teacher & student support OTHER!
    shared_v = min(teacher_vocab, student_vocab) - 4
    vocab_map = CommonVocabMappingV80(
        teacher_vocab_size=teacher_vocab,
        student_vocab_size=student_vocab,
        shared_vocab_size=shared_v,
        eos_token_id=0,
        pad_token_id=1,
    )

    # Guarantee within-split uniqueness and cross-split disjointness via unique (split_id, row_id) prefix!
    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    n_tot = num_train + num_eval + num_protected_train + num_protected_eval
    tail_len = max(0, prompt_len - 2)
    body = torch.randint(6, shared_v, (n_tot, tail_len), generator=gen, dtype=torch.int64)

    def _make_split(split_tag: int, count: int, offset: int) -> Tensor:
        tag_col = torch.full((count, 1), split_tag, dtype=torch.int64)
        idx_col = (torch.arange(count, dtype=torch.int64) % (shared_v - 6) + 6).unsqueeze(1)
        if tail_len == 0:
            return torch.cat([tag_col, idx_col], dim=1)
        return torch.cat([tag_col, idx_col, body[offset : offset + count]], dim=1)

    p_tr = _make_split(2, num_train, 0)
    p_ev = _make_split(3, num_eval, num_train)
    p_pt = _make_split(4, num_protected_train, num_train + num_eval)
    p_pe = _make_split(5, num_protected_eval, num_train + num_eval + num_protected_train)

    tr_rh, sha_tr = _ordered_prompt_hashes(p_tr)
    ev_rh, sha_ev = _ordered_prompt_hashes(p_ev)
    pt_rh, sha_pt = _ordered_prompt_hashes(p_pt)
    pe_rh, sha_pe = _ordered_prompt_hashes(p_pe)

    all_sets = [set(tr_rh), set(ev_rh), set(pt_rh), set(pe_rh)]
    disjoint = all(len(set(r)) == len(r) for r in (tr_rh, ev_rh, pt_rh, pe_rh)) and (
        len(all_sets[0] | all_sets[1] | all_sets[2] | all_sets[3]) == sum(len(s) for s in all_sets)
    )

    eval_clusters = torch.arange(num_eval, dtype=torch.int64) // 2
    sha_clusters = _ordered_cluster_hash(eval_clusters)
    facts = build_independent_fact_corpus_v80(
        num_train=16,
        num_eval=16,
        alphabet_size=16,
        key_dim=student_dim,
        seed=seed + 31,
        device=dev,
    )

    # Seal teacher strictly inside closure factories (zero direct teacher attribute on suite!).
    def _make_sealed_oracle(
        *,
        channel: str,
        top_k: int = 8,
        quant_bits: int = 8,
        temperature: float = 1.0,
        budget: OracleBudgetV80 | None = None,
    ) -> SealedTeacherOracleV80:
        return SealedTeacherOracleV80(
            teacher.forward,
            vocab_map,
            channel=channel,
            top_k=top_k,
            quant_bits=quant_bits,
            temperature=temperature,
            budget=budget,
        )

    evaluator = HeldOutEvaluatorV80(teacher.forward, vocab_map)
    student_state = {k: v.detach().clone() for k, v in student.state_dict().items()}
    return SyntheticProbeSuiteV80(
        seed=seed,
        teacher_ledger=teacher_ledger,
        make_sealed_oracle=_make_sealed_oracle,
        evaluator=evaluator,
        student_init_state=student_state,
        student_template_cfg={
            "vocab_size": student_vocab,
            "d_model": student_dim,
            "d_ff": 2 * student_dim,
            "num_layers": 2,
        },
        vocab_map=vocab_map,
        train_prompts=p_tr.to(dev),
        eval_prompts=p_ev.to(dev),
        protected_train_prompts=p_pt.to(dev),
        protected_eval_prompts=p_pe.to(dev),
        eval_cluster_ids=eval_clusters.to(dev),
        fact_corpus=facts,
        split_hashes={
            "train_prompts": sha_tr,
            "eval_prompts": sha_ev,
            "protected_train_prompts": sha_pt,
            "protected_eval_prompts": sha_pe,
            "eval_cluster_ids": sha_clusters,
            "fact_train": facts.train_content_sha256,
            "fact_eval": facts.eval_content_sha256,
        },
        splits_disjoint=disjoint and facts.disjoint_verified,
    )


def clone_student_from_suite_v80(
    suite: SyntheticProbeSuiteV80,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> MiniCausalLMV80:
    """Instantiate a fresh bit-identical student copy from ``suite.student_init_state``."""
    cfg: dict[str, Any] = suite.student_template_cfg
    stu = MiniCausalLMV80(
        vocab_size=int(cfg["vocab_size"]),
        d_model=int(cfg["d_model"]),
        d_ff=int(cfg["d_ff"]),
        num_layers=int(cfg["num_layers"]),
        device=device,
        dtype=dtype,
    )
    stu.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in suite.student_init_state.items()})
    stu.eval()
    return stu


@torch.no_grad()
def _retrieval_bias_for_hidden_v80(
    h_2d: Tensor,
    mem: ChordDyadicFactMemoryV80,
    shared_vocab_size: int,
    alpha: float,
) -> tuple[Tensor, Tensor]:
    """Query ``ChordDyadicFactMemoryV80`` on ``h_2d [M, d]`` -> ``(target_tok, logit_boost)`` (pure-device modulo)."""
    rq = mem.query(h_2d, initial_blocks=2, min_cosine=-1.0, exact_branch_and_bound=True, return_diagnostics=False)
    ans, v_i = rq["pred_answers"].to(device=h_2d.device), int(shared_vocab_size)
    if ans.dtype == torch.uint64:
        s64 = ans.to(torch.int64)
        lo_rem = torch.bitwise_and(s64, (1 << 63) - 1) % v_i
        hi_rem = (1 << 63) % v_i
        tok = torch.where(
            s64 < 0, torch.where(lo_rem >= v_i - hi_rem, lo_rem - (v_i - hi_rem), lo_rem + hi_rem), lo_rem
        )
    else:
        tok = ans.to(torch.int64) % v_i
    cos_v = rq["best_cosine"].to(device=h_2d.device, dtype=torch.float64).clamp(-1.0, 1.0)
    gate = torch.where(rq["hit_mask"], 0.5 * (1.0 + cos_v), torch.zeros_like(cos_v))
    return tok, float(alpha) * gate


@torch.no_grad()
def student_tiled_rollout_v80(
    student: MiniCausalLMV80,
    prompt_ids: Tensor,
    *,
    max_new_tokens: int,
    greedy: bool = True,
    tile_v: int = 16,
    retrieval_memory: ChordDyadicFactMemoryV80 | None = None,
    retrieval_shared_vocab: int | None = None,
    retrieval_alpha: float = 0.5,
) -> Tensor:
    """Vocab-tiled student rollout with optional causal retrieval bias (zero ``[M, V]`` alloc; eager safety checks)."""
    if prompt_ids.ndim != 2 or int(prompt_ids.shape[0]) == 0 or int(prompt_ids.shape[1]) == 0:
        raise ValueError(f"prompt_ids must be non-empty 2D [B, T], got {tuple(prompt_ids.shape)}")
    if prompt_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"prompt_ids must have int32/int64 dtype, got {prompt_ids.dtype}")
    cur = prompt_ids.to(torch.int64)
    bsz, dev = int(cur.shape[0]), cur.device
    w = student.lm_head.weight.detach().to(torch.float64)
    b_raw = student.lm_head.bias.detach().to(torch.float64) if student.lm_head.bias is not None else None
    b = (b_raw - b_raw.amax()) if b_raw is not None else None
    v_size = int(w.shape[0])
    if not is_fake(cur):
        lo, hi = int(cur.amin().item()), int(cur.amax().item())
        if lo < 0 or hi >= v_size:
            raise ValueError(f"prompt_ids out of [0, {v_size}): [{lo}, {hi}]")
    step = effective_vocab_tile_v80(v_size, tile_v)
    v_ret = v_size if retrieval_shared_vocab is None else int(retrieval_shared_vocab)
    d_mod = int(w.shape[1])
    eps_r = float(torch.finfo(torch.float64).eps)
    gamma_r = 0.5 * eps_r if d_mod <= 1 else float(d_mod + 1) * eps_r
    # Anchor-shift weight rows by w[0:1] BEFORE contracting so common weight offsets cancel exactly!
    w_ref = w[0:1]
    gen: list[Tensor] = []

    for _ in range(max_new_tokens):
        h_last = student.forward_hidden(cur)[:, -1, :].to(torch.float64)
        h_abs = h_last.abs()
        ret_tok, ret_boost = (
            _retrieval_bias_for_hidden_v80(h_last, retrieval_memory, v_ret, retrieval_alpha)
            if retrieval_memory is not None
            else (None, None)
        )
        # Pass 1: exact per-row max logit + Higham contraction (incl. scalar mul) & bias-addition error certification!
        row_max = torch.full((bsz,), -float("inf"), device=dev, dtype=torch.float64)
        row_argmax = torch.zeros((bsz,), device=dev, dtype=torch.int64)
        row_max_err = torch.zeros((bsz,), device=dev, dtype=torch.float64)
        max_err = torch.zeros((bsz,), device=dev, dtype=torch.float64)
        for start in range(0, v_size, step):
            end = min(v_size, start + step)
            w_rel = w[start:end] - w_ref
            w_rel_abs = w_rel.abs()
            dot_c = h_last @ w_rel.transpose(0, 1)
            abs_c = h_abs @ w_rel_abs.transpose(0, 1)
            err_c = gamma_r * abs_c
            ov_c = (h_abs > 0.0).to(torch.float64) @ (w_rel_abs > 0.0).to(torch.float64).transpose(0, 1)
            uf_bnd = float(d_mod) * (2.0**-1000)
            err_c = torch.where(
                (ov_c > 0.0) & (abs_c < 2.0**-1000), torch.maximum(err_c, torch.full_like(err_c, uf_bnd)), err_c
            )
            chunk = dot_c
            if b is not None:
                b_sl = b[start:end].unsqueeze(0)
                chunk = chunk + b_sl
                err_c = err_c + torch.where(b_sl != 0.0, eps_r * (dot_c.abs() + b_sl.abs()), torch.zeros_like(dot_c))
            if ret_tok is not None and ret_boost is not None:
                t_ids = torch.arange(start, end, device=dev, dtype=torch.int64).unsqueeze(0)
                r_add = torch.where(t_ids == ret_tok.unsqueeze(1), ret_boost.unsqueeze(1), 0.0)
                err_c = err_c + torch.where(r_add != 0.0, eps_r * (chunk.abs() + r_add.abs()), torch.zeros_like(chunk))
                chunk = chunk + r_add
            max_err = torch.maximum(max_err, err_c.amax(dim=-1))
            c_max, c_loc = chunk.max(dim=-1)
            c_err = err_c.gather(1, c_loc.unsqueeze(1)).squeeze(1)
            better_p1 = c_max > row_max
            row_max = torch.where(better_p1, c_max, row_max)
            row_argmax = torch.where(better_p1, c_loc + start, row_argmax)
            row_max_err = torch.where(better_p1, c_err, row_max_err)
        if not extract_bool_v80((max_err <= 1.0e-3).all() & torch.isfinite(row_max).all(), fake_default=True):
            raise ValueError("Rollout encountered numerically unresolved logit contraction or bias cancellation")

        # Pass 2: shift-centered logits (chunk - row_max) + greedy winning-margin error certification!
        best_score = torch.full((bsz,), -float("inf"), device=dev, dtype=torch.float64)
        best_tok = torch.zeros((bsz,), device=dev, dtype=torch.int64)
        greedy_margin_ok = torch.ones((bsz,), device=dev, dtype=torch.bool)
        for start in range(0, v_size, step):
            end = min(v_size, start + step)
            w_rel = w[start:end] - w_ref
            dot_c = h_last @ w_rel.transpose(0, 1)
            chunk = dot_c
            if greedy:
                w_rel_abs = w_rel.abs()
                abs_c = h_abs @ w_rel_abs.transpose(0, 1)
                ov_c = (h_abs > 0.0).to(torch.float64) @ (w_rel_abs > 0.0).to(torch.float64).transpose(0, 1)
                err_c: Tensor | None = torch.where(
                    (ov_c > 0.0) & (abs_c < 2.0**-1000),
                    torch.maximum(gamma_r * abs_c, torch.full_like(abs_c, float(d_mod) * (2.0**-1000))),
                    gamma_r * abs_c,
                )
            else:
                err_c = None
            if b is not None:
                b_sl = b[start:end].unsqueeze(0)
                chunk = chunk + b_sl
                if err_c is not None:
                    err_c = err_c + torch.where(
                        b_sl != 0.0, eps_r * (dot_c.abs() + b_sl.abs()), torch.zeros_like(dot_c)
                    )
            if ret_tok is not None and ret_boost is not None:
                t_ids = torch.arange(start, end, device=dev, dtype=torch.int64).unsqueeze(0)
                r_add = torch.where(t_ids == ret_tok.unsqueeze(1), ret_boost.unsqueeze(1), 0.0)
                if err_c is not None:
                    err_c = err_c + torch.where(
                        r_add != 0.0, eps_r * (chunk.abs() + r_add.abs()), torch.zeros_like(chunk)
                    )
                chunk = chunk + r_add
            centered = chunk - row_max.unsqueeze(-1)
            if greedy and err_c is not None:
                t_ids_g = torch.arange(start, end, device=dev, dtype=torch.int64).unsqueeze(0)
                is_win = t_ids_g == row_argmax.unsqueeze(1)
                err_sum = err_c + row_max_err.unsqueeze(1)
                tile_ok = is_win | (err_sum == 0.0) | ((-centered) > err_sum)
                greedy_margin_ok = greedy_margin_ok & tile_ok.all(dim=-1)
            if not greedy:
                u = torch.rand(centered.shape, device=dev, dtype=torch.float64).clamp(1.0e-12, 1.0 - 1.0e-12)
                centered = centered - torch.log(-torch.log(u))
            c_val, c_idx = centered.max(dim=-1)
            better = c_val > best_score
            best_score = torch.where(better, c_val, best_score)
            best_tok = torch.where(better, c_idx + start, best_tok)
        if greedy and not extract_bool_v80(greedy_margin_ok.all(), fake_default=True):
            raise ValueError("Rollout encountered numerically unresolved greedy argmax margin")
        tok = best_tok.unsqueeze(1)
        gen.append(tok)
        cur = torch.cat([cur, tok], dim=1)
    return torch.cat(gen, dim=1)


@torch.no_grad()
def _student_seq_logp_tiled_v80(
    student: MiniCausalLMV80,
    prompts: Tensor,
    gen_ids: Tensor,
    *,
    tile_v: int = 16,
) -> Tensor:
    """Vocab-tiled per-sequence log-probability gathered from the exact LSE contraction (zero ``[M, V]`` alloc)."""
    p_len = int(prompts.shape[1])
    g_len = int(gen_ids.shape[1])
    bsz = int(prompts.shape[0])
    seq = torch.cat([prompts.to(torch.int64), gen_ids.to(torch.int64)], dim=1)
    st, en = causal_answer_positions_v80(p_len, g_len)
    h = student.forward_hidden(seq)[:, st:en, :].reshape(bsz * g_len, student.d_model).to(torch.float64)
    w = student.lm_head.weight.detach().to(torch.float64)
    b_raw = student.lm_head.bias.detach().to(torch.float64) if student.lm_head.bias is not None else None
    b_rel = (b_raw - b_raw.amax()) if b_raw is not None else None
    tgt_flat = gen_ids.to(torch.int64).reshape(-1, 1)
    tiled = tiled_topk_and_tail_logp_v80(h, w, tgt_flat, lm_bias=b_rel, tile_v=tile_v)
    if not extract_bool_v80(tiled["distribution_valid"].all(), fake_default=True):
        raise ValueError("Sequence log-probability encountered numerically unresolved logit contraction/bias error")
    tok_lp = tiled["topk_logp"].squeeze(-1)
    return tok_lp.reshape(bsz, g_len).sum(dim=-1)
