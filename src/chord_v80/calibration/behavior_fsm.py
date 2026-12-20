# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Multi-token behavioral delimiter finite-state recognizer and tiled GPU next-token sampler."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import torch
from torch import Tensor

from chord_v80.calibration.constants import (
    CANONICAL_BEHAVIOR_STATES_V80,
    CANONICAL_BEHAVIOR_TRANSITIONS_V80,
    _build_1d_bool_on_device,
    _build_1d_int64_on_device,
    _canonicalize_device_v80,
    _check_float,
    _check_int,
)


class BehavioralDelimiterFSMV80:
    """Deterministic multi-token delimiter finite-state recognizer (`§4.7.1`, `B09`).

    Compiles multi-token tokenizer delimiter sequences (`<think>`, `</think>`, ```` ``` ````,
    `<tool_call>`, `{`, `[`, etc.) into compact device transition tables with strict prefix-holding
    so multi-token openers never prematurely exit `prompt`, plus nested/malformed delimiter
    detection (`self.last_malformed`, `self.any_malformed`) and ZERO host syncs!
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        delimiter_token_seqs: Mapping[str, Sequence[int]] | None = None,
        device: torch.device,
    ) -> None:
        self.vocab_size = _check_int(vocab_size, "vocab_size", min_val=2)
        self.device = _canonicalize_device_v80(device)
        self.n_states = len(CANONICAL_BEHAVIOR_STATES_V80)
        self.n_transitions = len(CANONICAL_BEHAVIOR_TRANSITIONS_V80)
        self._state_to_idx = {s: i for i, s in enumerate(CANONICAL_BEHAVIOR_STATES_V80)}

        # Map (prev_state, next_state) -> transition index (or -1 if untracked), pure-device 0 lift_fresh!
        trans_flat = torch.full((self.n_states * self.n_states,), -1, device=self.device, dtype=torch.int64)
        for t_idx, (src, dst) in enumerate(CANONICAL_BEHAVIOR_TRANSITIONS_V80):
            pos = self._state_to_idx[src] * self.n_states + self._state_to_idx[dst]
            trans_flat[pos : pos + 1].fill_(t_idx)
        self.transition_lut = trans_flat.reshape(self.n_states, self.n_states)

        # Single-step automatic state advances (e.g. prompt -> answer, reasoning_close -> answer)
        auto_next = list(range(self.n_states))
        auto_next[self._state_to_idx["prompt"]] = self._state_to_idx["answer"]
        auto_next[self._state_to_idx["reasoning_close"]] = self._state_to_idx["answer"]
        auto_next[self._state_to_idx["code_open"]] = self._state_to_idx["code_body"]
        auto_next[self._state_to_idx["code_close"]] = self._state_to_idx["answer"]
        auto_next[self._state_to_idx["tool_open"]] = self._state_to_idx["tool_arguments"]
        auto_next[self._state_to_idx["tool_result"]] = self._state_to_idx["answer"]
        self.auto_next_lut = _build_1d_int64_on_device(auto_next, self.device)
        auto_advancing_states = {s for s, nxt in enumerate(auto_next) if nxt != s}

        # Multi-source delimiter trigger rules (`§4.7.1`, incl. JSON object & JSON array entry!)
        # Each rule: (allowed_src_tuple_or_None_for_any, target_state, seq_tuple, is_structural_delim)
        s2i = self._state_to_idx
        state_map: dict[str, tuple[tuple[int, ...] | None, int, bool]] = {
            "think_open": ((s2i["prompt"],), s2i["reasoning"], True),
            "think_close": ((s2i["reasoning"],), s2i["reasoning_close"], True),
            "code_open": ((s2i["prompt"], s2i["answer"], s2i["reasoning_close"]), s2i["code_open"], True),
            "code_close": ((s2i["code_body"],), s2i["code_close"], True),
            "tool_open": ((s2i["prompt"], s2i["answer"], s2i["reasoning_close"]), s2i["tool_open"], True),
            "tool_close": ((s2i["tool_arguments"],), s2i["tool_close"], True),
            "tool_result": ((s2i["tool_close"],), s2i["tool_result"], True),
            "json_object_open": ((s2i["prompt"], s2i["answer"], s2i["reasoning_close"]), s2i["json_object"], False),
            "json_array_open": ((s2i["prompt"], s2i["answer"], s2i["reasoning_close"]), s2i["json_array"], False),
            "eos": (None, s2i["termination"], False),
        }

        rules: list[tuple[tuple[int, ...] | None, int, tuple[int, ...], bool]] = []
        if delimiter_token_seqs is not None:
            for name, seq in delimiter_token_seqs.items():
                if name in state_map and len(seq) > 0:
                    s_clean = tuple(
                        _check_int(x, f"delimiter[{name}]", min_val=0, max_val=self.vocab_size - 1) for x in seq
                    )
                    srcs, dst_s, is_struct = state_map[name]
                    rules.append((srcs, dst_s, s_clean, is_struct))

        self.max_delim_len = max((len(r[2]) for r in rules), default=1)
        self.n_rules = len(rules)

        # Build strict non-empty prefixes for multi-token rules starting in auto-advancing states (e.g. `prompt`)
        # so multi-token `think_open=[1, 2]` holds in `prompt` on token `1` and fires `prompt -> reasoning` on `2`!
        prefixes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for srcs, _, s_clean, _ in rules:
            if len(s_clean) > 1 and srcs is not None:
                hold_srcs = tuple(s for s in srcs if s in auto_advancing_states)
                if hold_srcs:
                    for p_len in range(1, len(s_clean)):
                        prefixes.append((hold_srcs, s_clean[:p_len]))
        self.n_prefixes = len(prefixes)

        if rules:
            # rule_src_mask: [R, n_states] bool
            r_src_mask = torch.zeros((self.n_rules, self.n_states), device=self.device, dtype=torch.bool)
            r_dst_list: list[int] = []
            r_len_list: list[int] = []
            r_struct_list: list[bool] = []
            r_tok_mat = torch.full((self.n_rules, self.max_delim_len), -1, device=self.device, dtype=torch.int64)
            for ri, (srcs, dst_s, s_clean, is_struct) in enumerate(rules):
                if srcs is None:
                    r_src_mask[ri, :].fill_(True)
                else:
                    for s_val in srcs:
                        r_src_mask[ri, s_val : s_val + 1].fill_(True)
                r_dst_list.append(dst_s)
                r_len_list.append(len(s_clean))
                r_struct_list.append(is_struct)
                off = self.max_delim_len - len(s_clean)
                for k, tok_v in enumerate(s_clean):
                    r_tok_mat[ri, off + k : off + k + 1].fill_(tok_v)
            self.rule_src_mask = r_src_mask
            self.rule_dst = _build_1d_int64_on_device(r_dst_list, self.device)
            self.rule_len = _build_1d_int64_on_device(r_len_list, self.device)
            self.rule_is_structural = _build_1d_bool_on_device(r_struct_list, self.device)
            self.rule_toks = r_tok_mat
        else:
            self.rule_src_mask = torch.empty((0, self.n_states), device=self.device, dtype=torch.bool)
            self.rule_dst = torch.empty((0,), device=self.device, dtype=torch.int64)
            self.rule_len = torch.empty((0,), device=self.device, dtype=torch.int64)
            self.rule_is_structural = torch.empty((0,), device=self.device, dtype=torch.bool)
            self.rule_toks = torch.empty((0, 1), device=self.device, dtype=torch.int64)

        if prefixes:
            p_src_mask = torch.zeros((self.n_prefixes, self.n_states), device=self.device, dtype=torch.bool)
            p_tok_mat = torch.full((self.n_prefixes, self.max_delim_len), -1, device=self.device, dtype=torch.int64)
            for pi, (h_srcs, p_seq) in enumerate(prefixes):
                for s_val in h_srcs:
                    p_src_mask[pi, s_val : s_val + 1].fill_(True)
                off = self.max_delim_len - len(p_seq)
                for k, tok_v in enumerate(p_seq):
                    p_tok_mat[pi, off + k : off + k + 1].fill_(tok_v)
            self.prefix_src_mask = p_src_mask
            self.prefix_toks = p_tok_mat
        else:
            self.prefix_src_mask = torch.empty((0, self.n_states), device=self.device, dtype=torch.bool)
            self.prefix_toks = torch.empty((0, self.max_delim_len), device=self.device, dtype=torch.int64)

        self.last_malformed: Tensor = torch.zeros((1,), device=self.device, dtype=torch.bool)
        self.any_malformed: Tensor = torch.zeros((), device=self.device, dtype=torch.bool)

    def reset_malformed(self) -> None:
        self.any_malformed = torch.zeros((), device=self.device, dtype=torch.bool)

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        *,
        vocab_size: int,
        device: torch.device,
    ) -> BehavioralDelimiterFSMV80:
        """Compile multi-token delimiters using actual tokenizer IDs (`§4.7.1`, no universal ID assumptions!)."""
        delim_strings = {
            "think_open": "<think>",
            "think_close": "</think>",
            "code_open": "```",
            "code_close": "\n```",
            "tool_open": "<tool_call>",
            "tool_close": "</tool_call>",
            "tool_result": "<tool_response>",
            "json_object_open": "{",
            "json_array_open": "[",
        }
        seqs: dict[str, list[int]] = {}
        encode_fn = getattr(tokenizer, "encode", None)
        if callable(encode_fn):
            for k, text in delim_strings.items():
                try:
                    ids = encode_fn(text, add_special_tokens=False)
                except TypeError:
                    ids = encode_fn(text)
                if isinstance(ids, (list, tuple)) and len(ids) > 0:
                    clean = [
                        int(x) for x in ids if isinstance(x, int) and not isinstance(x, bool) and 0 <= x < vocab_size
                    ]
                    if len(clean) == len(ids):
                        seqs[k] = clean
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos_id, int) and not isinstance(eos_id, bool) and 0 <= eos_id < vocab_size:
            seqs["eos"] = [eos_id]
        return cls(vocab_size=vocab_size, delimiter_token_seqs=seqs, device=device)

    @torch.no_grad()
    def step(
        self,
        state: Tensor,  # [B] int64
        recent_ring: Tensor,  # [B, max_delim_len] int64 (most recent token at col -1)
        new_token: Tensor,  # [B] int64
        alive: Tensor,  # [B] bool
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Pure-GPU FSM step returning `(next_state [B], next_ring [B, L], transition_id [B])`.
        Also updates `self.last_malformed [B]` and `self.any_malformed []` when nested or unmatched
        structural delimiters appear (`B09`)."""
        bsz = int(state.shape[0])
        if self.max_delim_len > 1:
            next_ring = torch.cat([recent_ring[:, 1:], new_token.unsqueeze(-1)], dim=-1)
        else:
            next_ring = new_token.unsqueeze(-1)

        st_clamped = state.clamp(0, self.n_states - 1)
        proposed = self.auto_next_lut.index_select(0, st_clamped)

        # Prefix-holding: if `next_ring` matches a strict prefix of a multi-token rule from `state`,
        # hold `proposed = state` instead of auto-advancing out of `prompt` (`B09`)!
        hold_prefix = torch.zeros((bsz,), device=self.device, dtype=torch.bool)
        if self.n_prefixes > 0:
            for p_i in range(self.n_prefixes):
                p_pat = self.prefix_toks[p_i]  # [L]
                p_valid = p_pat >= 0
                p_tok_match = ((~p_valid) | (next_ring == p_pat.unsqueeze(0))).all(dim=-1)
                p_src_match = self.prefix_src_mask[p_i].index_select(0, st_clamped)
                hold_prefix = hold_prefix | (p_src_match & p_tok_match)
        proposed = torch.where(hold_prefix, state, proposed)

        # Full delimiter matching + nested/unmatched structural delimiter detection (`B09`)!
        any_valid_rule = torch.zeros((bsz,), device=self.device, dtype=torch.bool)
        any_struct_tok_match = torch.zeros((bsz,), device=self.device, dtype=torch.bool)
        any_struct_valid_match = torch.zeros((bsz,), device=self.device, dtype=torch.bool)
        if self.n_rules > 0:
            for r_i in range(self.n_rules):
                r_dst_i = self.rule_dst[r_i]
                pat = self.rule_toks[r_i]  # [L]
                valid_pos = pat >= 0
                tok_match = ((~valid_pos) | (next_ring == pat.unsqueeze(0))).all(dim=-1)
                src_match = self.rule_src_mask[r_i].index_select(0, st_clamped)
                fired = src_match & tok_match
                proposed = torch.where(fired, r_dst_i.expand(bsz), proposed)
                any_valid_rule = any_valid_rule | fired
                is_st = self.rule_is_structural[r_i]
                any_struct_tok_match = any_struct_tok_match | (tok_match & is_st)
                any_struct_valid_match = any_struct_valid_match | (fired & is_st)

        # Malformed if a structural delimiter matched tokens on an alive trajectory with NO valid rule,
        # OR if EOS (`termination`) fires while an opened structural region remains unclosed (`B09` hardening)!
        unclosed_struct_states = (
            (st_clamped == self._state_to_idx["reasoning"])
            | (st_clamped == self._state_to_idx["code_open"])
            | (st_clamped == self._state_to_idx["code_body"])
            | (st_clamped == self._state_to_idx["tool_open"])
            | (st_clamped == self._state_to_idx["tool_arguments"])
            | (st_clamped == self._state_to_idx["tool_close"])
        )
        premature_eos = (proposed == self._state_to_idx["termination"]) & unclosed_struct_states
        malformed = alive & ((any_struct_tok_match & (~any_struct_valid_match)) | premature_eos)
        self.last_malformed = malformed
        self.any_malformed = self.any_malformed | malformed.any()

        # Clear ring on delimiter firing so a closed delimiter doesn't re-trigger on next step
        next_ring_out = torch.where(
            (alive & any_valid_rule).unsqueeze(-1),
            torch.full_like(next_ring, -1),
            next_ring,
        )
        next_state = torch.where(alive, proposed, state)
        flat_idx = st_clamped * self.n_states + next_state.clamp(0, self.n_states - 1)
        trans_id = self.transition_lut.reshape(-1).index_select(0, flat_idx)
        trans_id = torch.where(alive, trans_id, torch.full_like(trans_id, -1))
        return next_state, next_ring_out, trans_id


@torch.no_grad()
def sample_next_token_tiled_gpu_v80(
    logits_tile_fn: Callable[[int, int], Tensor],
    *,
    bsz: int,
    vocab_size: int,
    vocab_chunk_size: int,
    mode: Literal["greedy", "sample"] = "sample",
    temperature: float = 1.0,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure-GPU tiled Gumbel-max / greedy next-token selector (`§4.7.2`, ZERO `[B, V]` allocs!).

    Returns `(selected_token_ids [B] int64, selected_log_prob [B] fp64, numerical_ok [] bool)`.
    """
    v_size = _check_int(vocab_size, "vocab_size", min_val=2)
    eff_v = min(_check_int(vocab_chunk_size, "vocab_chunk_size", min_val=1), v_size - 1)
    tau = _check_float(temperature, "temperature", min_val=0.0, strict_min=True)

    # Pass 1: exact tiled logsumexp AND tiled Gumbel-max / greedy argmax
    z_max = torch.full((bsz,), -torch.inf, device=device, dtype=torch.float64)
    z_sum = torch.zeros((bsz,), device=device, dtype=torch.float64)
    best_score = torch.full((bsz,), -torch.inf, device=device, dtype=torch.float64)
    best_id = torch.full((bsz,), v_size, device=device, dtype=torch.int64)
    best_z = torch.zeros((bsz,), device=device, dtype=torch.float64)
    ok = torch.ones((), device=device, dtype=torch.bool)

    for v0 in range(0, v_size, eff_v):
        v1 = min(v0 + eff_v, v_size)
        z_tile = logits_tile_fn(v0, v1).to(device=device, dtype=torch.float64) / tau
        ok = ok & torch.isfinite(z_tile).all()
        z_s = torch.where(torch.isfinite(z_tile), z_tile, torch.zeros_like(z_tile))

        tm = z_s.amax(dim=-1)
        nm = torch.maximum(z_max, tm)
        os_t = torch.where(torch.isfinite(z_max), torch.exp((z_max - nm).clamp_max(0.0)), torch.zeros_like(z_max))
        z_sum = z_sum * os_t + torch.exp(z_s - nm.unsqueeze(-1)).sum(dim=-1)
        z_max = nm

        if mode == "sample":
            if generator is not None:
                u = torch.rand((bsz, v1 - v0), device=device, dtype=torch.float64, generator=generator)
            else:
                u = torch.rand((bsz, v1 - v0), device=device, dtype=torch.float64)
            u_safe = u.clamp(1e-15, 1.0 - 1e-15)
            gumbel = -torch.log(-torch.log(u_safe))
            sc_tile = z_s + gumbel
        else:
            sc_tile = z_s

        t_best_sc = sc_tile.amax(dim=-1)
        gids = torch.arange(v0, v1, device=device, dtype=torch.int64).unsqueeze(0)
        v_fill = torch.full((1, v1 - v0), v_size, device=device, dtype=torch.int64)
        t_gid = torch.where(sc_tile == t_best_sc.unsqueeze(-1), gids, v_fill).amin(dim=-1)
        local_idx = (t_gid - v0).clamp(0, v1 - v0 - 1).unsqueeze(-1)
        t_best_z = z_s.gather(1, local_idx).squeeze(-1)

        better = (t_best_sc > best_score) | ((t_best_sc == best_score) & (t_gid < best_id))
        best_score = torch.where(better, t_best_sc, best_score)
        best_id = torch.where(better, t_gid, best_id)
        best_z = torch.where(better, t_best_z, best_z)

    lse = torch.log(z_sum.clamp_min(1e-300))
    selected_lp = (best_z - z_max) - lse
    best_id_safe = best_id.clamp(0, v_size - 1)
    return best_id_safe, selected_lp, ok
