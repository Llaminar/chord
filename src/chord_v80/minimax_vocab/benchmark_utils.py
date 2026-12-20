# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Token stream packing, deployed parameter auditing, 4-tier pooled plan builder, and dataset provenance."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn

from chord_v80.minimax_vocab.config import (
    CANONICAL_DOMAINS_V80,
    QWEN35_0P8B_CAND_A_VOCAB_PARAMS,
    QWEN35_0P8B_HIDDEN_SIZE,
    QWEN35_0P8B_VOCAB_SIZE,
    _check_float,
    _check_int,
)
from chord_v80.minimax_vocab.four_arm_gates import _get_embed_and_head_refs_v80
from chord_v80.minimax_vocab.ledger import StratifiedVocabPlanV80
from chord_v80.minimax_vocab.taxonomy import VocabTaxonomyV80, _compute_taxonomy_sha256_v80
from chord_v80.minimax_vocab.vocab_module import StratifiedMultiSubspaceVocabV80


def _pack_domain_token_streams_with_doc_count_v80(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    seq_len: int = 256,
    target_scored_tokens: int = 16384,
) -> tuple[list[torch.Tensor], int]:
    """Pack token streams into ``[1, <= seq_len]`` batches and return ``(batches, consumed_docs)``."""
    sl = _check_int(seq_len, "seq_len", min_val=2)
    tgt = _check_int(target_scored_tokens, "target_scored_tokens", min_val=1)
    n_full = tgt // (sl - 1)
    rem = tgt % (sl - 1)
    raw_need = n_full * sl + ((rem + 1) if rem > 0 else 0)
    buf: list[int] = []
    consumed_docs = 0
    for txt in texts:
        if not txt or not txt.strip():
            continue
        enc_ids = tokenizer.encode(txt, add_special_tokens=False)
        buf.extend(_check_int(t, "tokenizer.encode token", min_val=0) for t in enc_ids)
        consumed_docs += 1
        if len(buf) >= raw_need:
            break
    batches: list[torch.Tensor] = []
    emitted = 0
    pos = 0
    while pos + sl <= len(buf) and emitted + (sl - 1) <= tgt:
        batches.append(torch.tensor([buf[pos : pos + sl]], dtype=torch.int64))
        pos += sl
        emitted += sl - 1
    if emitted < tgt and (len(buf) - pos) >= 2:
        need_t = min(len(buf) - pos, sl, (tgt - emitted) + 1)
        if need_t >= 2:
            batches.append(torch.tensor([buf[pos : pos + need_t]], dtype=torch.int64))
    return batches, consumed_docs


def _pack_domain_token_streams_v80(
    tokenizer: Any,
    texts: Sequence[str],
    *,
    seq_len: int = 256,
    target_scored_tokens: int = 16384,
) -> list[torch.Tensor]:
    """Pack token streams into ``[1, <= seq_len]`` batches reaching ``target_scored_tokens`` when corpus allows."""
    batches, _ = _pack_domain_token_streams_with_doc_count_v80(
        tokenizer, texts, seq_len=seq_len, target_scored_tokens=target_scored_tokens
    )
    return batches


def _count_scored_tokens_v80(batches: Sequence[torch.Tensor]) -> int:
    """Count exact next-token prediction positions across packed ``[B, T>=2]`` token batches."""
    total = 0
    for b in batches:
        if b.ndim == 2 and int(b.shape[1]) >= 2:
            total += int(b.shape[0]) * (int(b.shape[1]) - 1)
    return total


def _measure_model_param_breakdown_v80(model: nn.Module) -> tuple[int, int, int, bool]:
    """Return ``(total_params, vocab_params, non_vocab_core_params, is_tied)`` from unique model parameters."""
    e_parent, e_attr, h_parent, h_attr = _get_embed_and_head_refs_v80(model)
    emb_mod = getattr(e_parent, e_attr)
    head_mod = getattr(h_parent, h_attr)
    emb_w = getattr(emb_mod, "weight", None)
    head_w = getattr(head_mod, "weight", None)
    head_b = getattr(head_mod, "bias", None)
    vocab_param_ids: set[int] = set()
    vocab_params = 0
    for p in (emb_w, head_w, head_b):
        if isinstance(p, torch.Tensor) and id(p) not in vocab_param_ids:
            vocab_param_ids.add(id(p))
            vocab_params += int(p.numel())
    seen: set[int] = set()
    total_params = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total_params += int(p.numel())
    core_params = max(0, total_params - vocab_params)
    is_tied = (emb_w is not None) and (head_w is not None) and (emb_w is head_w)
    return total_params, vocab_params, core_params, is_tied


@torch.no_grad()
def _audit_deployed_model_params_v80(
    backbone_model: nn.Module,
    deployed_vocab: StratifiedMultiSubspaceVocabV80,
    *,
    row_tile_size: int = 4096,
) -> dict[str, Any]:
    """Single authoritative audit of the deduplicated deployed parameter set (active core + deployed vocab)."""
    e_parent, e_attr, h_parent, h_attr = _get_embed_and_head_refs_v80(backbone_model)
    emb_mod = getattr(e_parent, e_attr)
    head_mod = getattr(h_parent, h_attr)
    replaced_vocab_ids = {
        id(p)
        for p in (
            getattr(emb_mod, "weight", None),
            getattr(head_mod, "weight", None),
            getattr(head_mod, "bias", None),
        )
        if isinstance(p, torch.Tensor)
    }
    seen_ids: set[int] = set()
    deployed_core_tensors: list[torch.Tensor] = []
    for p in backbone_model.parameters():
        pid = id(p)
        if pid in replaced_vocab_ids or pid in seen_ids:
            continue
        seen_ids.add(pid)
        deployed_core_tensors.append(p)

    deployed_vocab_tensors: list[torch.Tensor] = []
    for p in deployed_vocab.parameters():
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        deployed_vocab_tensors.append(p)

    core_params = sum(int(p.numel()) for p in deployed_core_tensors)
    vocab_params = sum(int(p.numel()) for p in deployed_vocab_tensors)
    trainable_core_params = sum(int(p.numel()) for p in deployed_core_tensors if p.requires_grad)
    trainable_vocab_params = sum(int(p.numel()) for p in deployed_vocab_tensors if p.requires_grad)

    core_finite = True
    for p in deployed_core_tensors:
        if not bool(torch.isfinite(p).all().detach().to("cpu").item()):
            core_finite = False
            break
    vocab_finite = bool(
        deployed_vocab.verify_deployed_parameters_finite_device(row_tile_size).detach().to("cpu").item()
    )
    return {
        "core_params": core_params,
        "vocab_params": vocab_params,
        "total_params": core_params + vocab_params,
        "trainable_core_params": trainable_core_params,
        "trainable_vocab_params": trainable_vocab_params,
        "trainable_params": trainable_core_params + trainable_vocab_params,
        "core_parameters_finite": core_finite,
        "vocab_parameters_finite": vocab_finite,
        "deployed_parameters_finite": core_finite and vocab_finite,
    }


def build_four_tier_pooled_plan_and_taxonomy_v80(
    *,
    name: str,
    vocab_size: int,
    hidden_size: int,
    global_freq_order: Sequence[int],
    max_vocab_params: int,
    fixed_core_params: int,
    max_total_params: int,
    base_taxonomy: VocabTaxonomyV80,
    device: torch.device,
) -> tuple[StratifiedVocabPlanV80, VocabTaxonomyV80]:
    """Construct the exact frozen Candidate A shared-basis 4-tier comparator (``MV44``)."""
    v = _check_int(vocab_size, "vocab_size", min_val=1)
    d = _check_int(hidden_size, "hidden_size", min_val=1)
    max_vp = _check_int(max_vocab_params, "max_vocab_params", min_val=1)
    core_p = _check_int(fixed_core_params, "fixed_core_params", min_val=0)
    max_tp = _check_int(max_total_params, "max_total_params", min_val=1)
    if core_p >= max_tp:
        raise ValueError(f"fixed_core_params ({core_p}) >= max_total_params ({max_tp})")
    eff_vp = min(max_vp, max_tp - core_p)
    rank_cap = (v - 1) if v > 1 else 1
    order_list = [
        _check_int(x, f"global_freq_order[{i}]", min_val=0, max_val=v - 1) for i, x in enumerate(global_freq_order)
    ]
    if len(order_list) != v or len(set(order_list)) != v:
        raise ValueError(f"global_freq_order must be a bijective permutation of 0..{v - 1}")

    if v == QWEN35_0P8B_VOCAB_SIZE and d == QWEN35_0P8B_HIDDEN_SIZE and eff_vp >= QWEN35_0P8B_CAND_A_VOCAB_PARAMS:
        t_sizes: tuple[int, ...] = (32_768, 26_944, 40_416, 67_360, 80_832)
        t_heads: tuple[int, ...] = (32_768, 0, 0, 0, 0)
        t_ranks: tuple[int, ...] = (0, 640, 448, 352, 288)
        t_bias = True
        t_scale = True
        t_mean = True
        use_shared = True
    else:
        h0 = min(v, max(1, int(round((32_768.0 / 248_320.0) * v))))
        t_bias = True
        t_scale = True
        t_mean = True
        use_shared = True

        def _overhead(h_try: int, tb: bool, ts: bool, im: bool) -> int:
            rem_t = v - h_try
            return h_try * d + (rem_t if tb else 0) + (rem_t if ts else 0) + (d if im else 0)

        while h0 > 0 and _overhead(h0, t_bias, t_scale, t_mean) > eff_vp:
            h0 -= 1
        if _overhead(h0, t_bias, t_scale, t_mean) > eff_vp:
            t_mean = False
        if _overhead(h0, t_bias, t_scale, t_mean) > eff_vp:
            t_scale = False
        if _overhead(h0, t_bias, t_scale, t_mean) > eff_vp:
            t_bias = False
        if _overhead(h0, t_bias, t_scale, t_mean) > eff_vp:
            raise ValueError(f"Cannot build feasible 4-tier pooled plan within max_vocab_params={eff_vp}")

        rem_tail = v - h0
        if rem_tail >= 4:
            s1 = max(1, (rem_tail * 2) // 16)
            s2 = max(1, (rem_tail * 3) // 16)
            s3 = max(1, (rem_tail * 5) // 16)
            s4 = rem_tail - s1 - s2 - s3
            if s4 < 1:
                s4 = 1
                s3 = max(1, rem_tail - s1 - s2 - s4)
            t_sizes = (h0, s1, s2, s3, s4) if h0 > 0 else (s1, s2, s3, s4)
            t_heads = (h0, 0, 0, 0, 0) if h0 > 0 else (0, 0, 0, 0)
            n_t = len(t_sizes)
            ranks_m = [0] * n_t
            start_idx = 1 if h0 > 0 else 0

            def _cost_shared(rm: Sequence[int]) -> int:
                r_mx = max((rm[i] for i in range(n_t) if t_sizes[i] - t_heads[i] > 0), default=0)
                tot_c = _overhead(h0, t_bias, t_scale, t_mean) + d * r_mx
                for i in range(start_idx, n_t):
                    tot_c += t_sizes[i] * rm[i]
                return tot_c

            step_weights = (20, 14, 11, 9)
            base_step = max(1, min(16, d // 16))
            progressed = True
            while progressed:
                progressed = False
                for off, w_mult in enumerate(step_weights):
                    idx = start_idx + off
                    if idx >= n_t:
                        continue
                    max_ri = min(t_sizes[idx], d, rank_cap)
                    if ranks_m[idx] >= max_ri:
                        continue
                    inc = min(max(1, (base_step * w_mult) // 9), max_ri - ranks_m[idx])
                    while inc > 0:
                        cand_r = list(ranks_m)
                        cand_r[idx] += inc
                        if _cost_shared(cand_r) <= eff_vp:
                            break
                        inc //= 2
                    if inc > 0:
                        ranks_m[idx] += inc
                        progressed = True
            t_ranks = tuple(ranks_m)
        else:
            t_sizes = (v,)
            t_heads = (h0,)
            use_shared = False
            p_rem = max(0, eff_vp - _overhead(h0, t_bias, t_scale, t_mean))
            p_r = min(rem_tail, d, rank_cap, p_rem // max(1, rem_tail + d)) if rem_tail > 0 else 0
            t_ranks = (p_r,)

    n_tiers = len(t_sizes)
    t_names = tuple(f"tier_{i}_pooled_freq" for i in range(n_tiers))
    c_tok_ids: list[torch.Tensor] = []
    cid_vec = torch.zeros((v,), device=device, dtype=torch.int64)
    cursor = 0
    for i, sz in enumerate(t_sizes):
        slice_ids = torch.tensor(order_list[cursor : cursor + sz], device=device, dtype=torch.int64)
        c_tok_ids.append(slice_ids)
        if sz > 0:
            cid_vec.scatter_(0, slice_ids, torch.full((sz,), i, device=device, dtype=torch.int64))
        cursor += sz

    plan = StratifiedVocabPlanV80(
        name=name,
        vocab_size=v,
        hidden_size=d,
        cluster_names=t_names,
        cluster_sizes=t_sizes,
        head_sizes=t_heads,
        tied_ranks=t_ranks,
        residual_ranks=tuple(0 for _ in range(n_tiers)),
        tail_bias=t_bias,
        tail_scale=t_scale,
        input_mean=t_mean,
        shared_tail_basis=use_shared,
        fixed_core_params=core_p,
        max_total_params=max_tp,
    )
    plan.validate()
    if plan.vocab_params > eff_vp:
        raise RuntimeError(f"4-tier pooled plan vocab_params ({plan.vocab_params}) > max_vocab_params ({eff_vp})")
    tax = VocabTaxonomyV80(
        vocab_size=v,
        n_clusters=n_tiers,
        cluster_names=t_names,
        script_names=base_taxonomy.script_names,
        cluster_sizes=t_sizes,
        cluster_id=cid_vec,
        script_id=base_taxonomy.script_id,
        frequency_bin=base_taxonomy.frequency_bin,
        joint_group_id=base_taxonomy.joint_group_id,
        is_special=base_taxonomy.is_special,
        is_byte_fallback=base_taxonomy.is_byte_fallback,
        is_mixed_script=base_taxonomy.is_mixed_script,
        cluster_token_ids=tuple(c_tok_ids),
        taxonomy_sha256=_compute_taxonomy_sha256_v80(v, t_names, c_tok_ids, base_digest=base_taxonomy.taxonomy_sha256),
    )
    return plan, tax


def _build_live_dataset_provenance_v80(
    domain_token_counts: Mapping[str, int],
    domain_doc_counts: Mapping[str, int],
) -> list[dict[str, Any]]:
    """Construct schema-compliant dataset provenance descriptors for live HF runs."""
    ds_map = {
        "prose": ("Salesforce/wikitext", "wikitext-2-raw-v1(train=cal+val/test)"),
        "math": ("openai/gsm8k", "main(train=cal+val/test)"),
        "code": ("google-research-datasets/mbpp", "full(train=cal+val/test)"),
        "json": ("structured_json_corpus", "disjoint_cal_val/test"),
        "multilingual": ("multilingual_multiscript_corpus", "disjoint_cal_val/test"),
    }
    out: list[dict[str, Any]] = []
    for dom in CANONICAL_DOMAINS_V80:
        name, split = ds_map[dom]
        out.append(
            {
                "name": name,
                "split": split,
                "domain": dom,
                "token_count": int(domain_token_counts.get(dom, 0)),
                "n_docs": int(domain_doc_counts.get(dom, 0)),
                "version": None,
                "sha256": None,
            }
        )
    return out


def _split_train_cal_val_docs_v80(docs: Sequence[str], domain_name: str) -> tuple[list[str], list[str]]:
    """Deterministically partition train docs into strictly disjoint calibration (75%) and validation (25%)."""
    n = len(docs)
    if n < 2:
        raise ValueError(f"Domain '{domain_name}' train split has only {n} document(s); need >= 2 for disjoint cal/val")
    split_idx = max(1, min(n - 1, (3 * n) // 4))
    return list(docs[:split_idx]), list(docs[split_idx:])


def _is_four_arm_valid_v80(ev_map: Mapping[str, Mapping[str, Any]]) -> bool:
    """Verify all 5 canonical domains and all 4 arms have verified decomposition and finite metrics."""
    for d_k in CANONICAL_DOMAINS_V80:
        for arm_k in ("TT", "TS", "ST", "SS"):
            sub = ev_map[d_k][arm_k]
            if not (isinstance(sub.get("decomposition_verified"), bool) and sub["decomposition_verified"] is True):
                return False
            for m_k in ("excess_nll", "forward_kl", "teacher_nll", "student_nll"):
                val_m = sub.get(m_k)
                if isinstance(val_m, bool) or not isinstance(val_m, (int, float)) or not math.isfinite(float(val_m)):
                    return False
    return True


def _parse_downstream_callback_v80(
    raw_ds: Mapping[str, Any],
) -> tuple[float | None, float | None, int | None, int | None, int | None, bool | None]:
    """Strictly validate downstream evaluation callback outputs (counts or accuracies + protocol flag)."""
    proto_v = raw_ds.get("downstream_protocol_verified")
    if proto_v is not None and not isinstance(proto_v, bool):
        raise ValueError(f"downstream.downstream_protocol_verified must be bool or None, got {proto_v!r}")
    if any(k in raw_ds for k in ("teacher_correct", "student_correct", "total_examples")):
        if not all(k in raw_ds for k in ("teacher_correct", "student_correct", "total_examples")):
            raise ValueError("downstream_eval_fn must return all of teacher_correct, student_correct, total_examples")
        tot_e = _check_int(raw_ds["total_examples"], "downstream.total_examples", min_val=1)
        t_c = _check_int(raw_ds["teacher_correct"], "downstream.teacher_correct", min_val=0, max_val=tot_e)
        s_c = _check_int(raw_ds["student_correct"], "downstream.student_correct", min_val=0, max_val=tot_e)
        return None, None, t_c, s_c, tot_e, proto_v
    if "teacher_acc" in raw_ds or "student_acc" in raw_ds:
        if not ("teacher_acc" in raw_ds and "student_acc" in raw_ds):
            raise ValueError("downstream_eval_fn must return both teacher_acc and student_acc")
        t_a = _check_float(raw_ds["teacher_acc"], "downstream.teacher_acc", min_val=0.0, max_val=1.0)
        s_a = _check_float(raw_ds["student_acc"], "downstream.student_acc", min_val=0.0, max_val=1.0)
        return t_a, s_a, None, None, None, proto_v
    return None, None, None, None, None, proto_v
