# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Lossless tiered BF16 PLE N-gram table, prime sieve, I64 hash addressing & Layer-1 PLE injection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from chord_v80.qwen4_moe_transpile.config_and_ledger import PLE_PRIME_OFFSETS_V80, Qwen4OptionCConfigV80

__all__ = (
    "PLEAddressingBuffersV80 Qwen4PLEInjectionV80 TieredLosslessPLETableV80 TieredPLETableV80 "
    "certify_ple_j1_prefetch_v80 compute_ple_ngram_row_ids_v80 quantize_ple_rows_int8_v80 verify_ple_prime_sieve_v80"
).split()


@dataclass(frozen=True)
class PLEAddressingBuffersV80:
    """Checkpoint-loaded I64 PLE addressing buffers (never hard-coded live multipliers!)."""

    layer_multipliers: Tensor  # int64[ngram_size]
    ngram_heads_offsets: Tensor  # int64[num_ple_heads]
    ngram_heads_vocab_sizes: Tensor  # int64[num_ple_heads]
    shard_rows: int
    total_rows: int
    eos_token_id: int | None = None
    from_checkpoint: bool = True

    def __post_init__(self) -> None:
        if self.layer_multipliers.dtype != torch.int64 or self.layer_multipliers.ndim != 1:
            raise ValueError("layer_multipliers must be 1D int64")
        if int(self.layer_multipliers.shape[0]) < 2:
            raise ValueError("layer_multipliers must have at least 2 entries (bigram+)")
        if self.ngram_heads_offsets.dtype != torch.int64 or self.ngram_heads_offsets.ndim != 1:
            raise ValueError("ngram_heads_offsets must be 1D int64")
        if self.ngram_heads_vocab_sizes.dtype != torch.int64 or self.ngram_heads_vocab_sizes.ndim != 1:
            raise ValueError("ngram_heads_vocab_sizes must be 1D int64")
        n_heads = int(self.ngram_heads_offsets.shape[0])
        if n_heads <= 0 or int(self.ngram_heads_vocab_sizes.shape[0]) != n_heads:
            raise ValueError("ngram_heads_offsets and ngram_heads_vocab_sizes must have matching positive length")
        if self.shard_rows <= 0 or self.total_rows <= 0 or self.total_rows % self.shard_rows != 0:
            raise ValueError("total_rows must be a positive multiple of shard_rows")

    @property
    def ngram_size(self) -> int:
        return int(self.layer_multipliers.shape[0])

    @property
    def num_heads(self) -> int:
        return int(self.ngram_heads_offsets.shape[0])

    @classmethod
    def from_checkpoint_state_dict(
        cls, state_dict: dict[str, Tensor], *, shard_rows: int, total_rows: int, eos_token_id: int | None = None
    ) -> PLEAddressingBuffersV80:
        """Load the exact 35 I64 addressing scalars directly from a checkpoint state_dict."""
        found: dict[str, Tensor] = {}
        for suffix in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
            matches = [v for k, v in state_dict.items() if k == suffix or k.endswith(f".{suffix}")]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly 1 checkpoint buffer matching {suffix!r}, found {len(matches)}")
            found[suffix] = matches[0].detach().to(dtype=torch.int64)
        return cls(
            **found, shard_rows=shard_rows, total_rows=total_rows, eos_token_id=eos_token_id, from_checkpoint=True
        )


def verify_ple_prime_sieve_v80(
    base: int = 10_000_000, num_heads: int = 16, alignment: int = 512, num_shards: int = 128
) -> dict[str, Any]:
    """Verify the Lean #60 ``sieve`` / ``primes`` PLE prime table and global alignment."""
    if base < 2 or num_heads <= 0 or alignment <= 0 or num_shards <= 0:
        raise ValueError("base >= 2 and positive num_heads, alignment, num_shards required")
    primes: list[int] = []
    cand = base + (1 if base % 2 == 0 else 0)
    while len(primes) < num_heads:
        if cand == 2 or (cand % 2 == 1 and all(cand % d for d in range(3, math.isqrt(cand) + 1, 2))):
            primes.append(cand)
        cand += 2 if cand > 2 else 1
    offsets, unpadded = [p - base for p in primes], sum(primes)
    aligned = ((unpadded + alignment - 1) // alignment) * alignment
    return {
        "primes": primes,
        "offsets": offsets,
        "unpadded_rows": unpadded,
        "aligned_rows": aligned,
        "padding_rows": aligned - unpadded,
        "divisible_by_shards": (aligned % num_shards) == 0,
        "shard_rows": aligned // num_shards if (aligned % num_shards) == 0 else -1,
        "matches_lean_m60_offsets": tuple(offsets) == PLE_PRIME_OFFSETS_V80,
    }


@torch.no_grad()
def compute_ple_ngram_row_ids_v80(
    input_ids: Tensor,
    buffers: PLEAddressingBuffersV80,
    *,
    pad_token_id: int | None = None,
    prev_token_ids: Tensor | None = None,
) -> dict[str, Tensor]:
    """GPU-native exact signed-I64 XOR hash addressing matching HF ``Qwen4MoeTextNGramEmbedding``.

    Defaults missing history padding to ``buffers.eos_token_id`` (or ``0`` if unset), supports
    incremental cached decode via ``prev_token_ids [B, ngram_size - 1]``, and resets n-gram
    windows across EOS boundaries with zero host syncs (100% ``FakeTensorMode(device="cuda")`` pure).
    """
    if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must be 2D int32/int64 [B, T]")
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if bsz == 0 or seq_len == 0:
        raise ValueError("input_ids must be non-empty")
    dev = input_ids.device
    ids64 = input_ids.to(device=dev, dtype=torch.int64)
    mult = buffers.layer_multipliers.to(device=dev, dtype=torch.int64)
    offs = buffers.ngram_heads_offsets.to(device=dev, dtype=torch.int64)
    vocs = buffers.ngram_heads_vocab_sizes.to(device=dev, dtype=torch.int64)
    n_max, n_heads = int(mult.shape[0]), int(offs.shape[0])
    n_orders = n_max - 1
    if n_heads % n_orders != 0:
        raise ValueError(f"num_heads ({n_heads}) must be divisible by ngram_size - 1 ({n_orders})")
    heads_per_order = n_heads // n_orders

    pad_tok = (
        int(pad_token_id)
        if pad_token_id is not None
        else (int(buffers.eos_token_id) if buffers.eos_token_id is not None else 0)
    )
    if prev_token_ids is None:
        prev_ctx = torch.full((bsz, n_orders), pad_tok, device=dev, dtype=torch.int64)
    else:
        if prev_token_ids.ndim != 2 or int(prev_token_ids.shape[0]) != bsz:
            raise ValueError(f"prev_token_ids must be 2D [B={bsz}, <= {n_orders}]")
        p_len = int(prev_token_ids.shape[1])
        p64 = prev_token_ids.to(device=dev, dtype=torch.int64)
        if p_len < n_orders:
            prev_ctx = torch.cat(
                [torch.full((bsz, n_orders - p_len), pad_tok, device=dev, dtype=torch.int64), p64], dim=1
            )
        else:
            prev_ctx = p64[:, -n_orders:]

    token_history = torch.cat([prev_ctx, ids64], dim=1)  # [B, n_orders + T]
    hist_len = int(token_history.shape[1])
    pos = torch.arange(hist_len, device=dev, dtype=torch.int64)
    if buffers.eos_token_id is not None:
        eos_pos = torch.where(token_history == int(buffers.eos_token_id), pos, torch.full_like(token_history, -1))
        prev_eos_incl = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat([torch.full((bsz, 1), -1, device=dev, dtype=torch.int64), prev_eos_incl[:, :-1]], dim=1)
        pos_in_seg = pos.unsqueeze(0) - (prev_eos + 1)
    else:
        pos_in_seg = pos.unsqueeze(0).expand(bsz, hist_len)

    pad_scalar = torch.full((), pad_tok, device=dev, dtype=torch.int64)
    shifted_toks: list[Tensor] = [token_history]
    for shift in range(1, n_max):
        src_pos = pos - shift
        gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(bsz, hist_len)
        shifted = token_history.gather(1, gather_pos)
        valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
        shifted_toks.append(torch.where(valid, shifted, pad_scalar))

    # H_n(t) = XOR_{a=0}^{n-1} (m_a * x_{t-a}) for n = 2..n_max in exact signed int64.
    per_order_hashes: list[Tensor] = []
    acc_hash = shifted_toks[0] * mult[0]
    for order_idx in range(1, n_max):
        acc_hash = torch.bitwise_xor(acc_hash, shifted_toks[order_idx] * mult[order_idx])
        per_order_hashes.append(acc_hash)

    head_hashes = torch.stack(per_order_hashes, dim=-1).repeat_interleave(heads_per_order, dim=-1)
    head_hashes = head_hashes[:, -seq_len:, :]  # [B, T, H_ple]
    rem = torch.remainder(head_hashes, vocs.view(1, 1, n_heads))
    row_ids = offs.view(1, 1, n_heads) + rem
    shard_ids = torch.div(row_ids, buffers.shard_rows, rounding_mode="floor")
    local_offsets = row_ids - shard_ids * buffers.shard_rows
    return {
        "row_ids": row_ids,
        "shard_ids": shard_ids,
        "local_offsets": local_offsets,
        "next_token_context": token_history[:, -n_orders:],
    }


def certify_ple_j1_prefetch_v80(
    *,
    num_cold_rows: int,
    fixed_overhead_us: float,
    queue_width: int,
    wave_latency_us: float,
    layer0_exec_us: float,
    num_ple_heads: int = 16,
) -> dict[str, Any]:
    """Certify Lean #60 ``ple`` / ``ple_j1_prefetch_iff``: ``k <= 16`` and ``A + ceil(k / Q) * tau <= g_0``."""
    if (
        num_cold_rows < 0
        or queue_width <= 0
        or wave_latency_us <= 0.0
        or layer0_exec_us <= 0.0
        or fixed_overhead_us < 0.0
    ):
        raise ValueError("Invalid negative or zero prefetch timing parameters")
    waves = (num_cold_rows + queue_width - 1) // queue_width
    transfer_us = float(fixed_overhead_us) + float(waves) * float(wave_latency_us)
    fits = transfer_us <= float(layer0_exec_us)
    cap_k = (
        int(queue_width * math.floor((float(layer0_exec_us) - float(fixed_overhead_us)) / float(wave_latency_us)))
        if float(fixed_overhead_us) <= float(layer0_exec_us)
        else -1
    )
    cap_ok = (float(fixed_overhead_us) <= float(layer0_exec_us)) and (num_cold_rows <= cap_k)
    return {
        "cold_rows_bounded": num_cold_rows <= num_ple_heads,
        "num_cold_rows": num_cold_rows,
        "transfer_us": transfer_us,
        "layer0_exec_us": float(layer0_exec_us),
        "stall_us": max(0.0, transfer_us - float(layer0_exec_us)),
        "fits": fits,
        "cap_equivalent": fits == cap_ok,
        "max_hidden_cold_rows": max(0, cap_k),
    }


@torch.no_grad()
def quantize_ple_rows_int8_v80(rows_bf16: Tensor) -> dict[str, Tensor]:
    """Optional scaled-INT8 PLE fallback (`130 B/row = 128 INT8 + 2 B BF16 scale`) with exact L_inf/L_2 bounds."""
    if rows_bf16.ndim != 2 or int(rows_bf16.shape[0]) == 0 or int(rows_bf16.shape[1]) == 0:
        raise ValueError("rows_bf16 must be non-empty 2D [R, d_head]")
    x32 = rows_bf16.to(torch.float32)
    max_abs = x32.abs().amax(dim=-1, keepdim=True)
    # Round BF16 scale conservatively upward (1 + 2^-7 > 1/(1 - 2^-8)) so |x32| <= 127 * scale32 with zero clipping.
    scale = ((max_abs / 127.0).clamp_min(1.0e-12) * (1.0 + 1.0 / 128.0)).to(torch.bfloat16)
    scale32 = scale.to(torch.float32)
    q = torch.round(x32 / scale32).clamp(-127.0, 127.0).to(torch.int8)
    deq_f32 = q.to(torch.float32) * scale32
    deq = deq_f32.to(rows_bf16.dtype)
    err = (deq.to(torch.float32) - x32).abs()
    d_h = int(rows_bf16.shape[1])
    eps_f32 = float(torch.finfo(torch.float32).eps)
    eps_out = float(torch.finfo(rows_bf16.dtype).eps) if rows_bf16.is_floating_point() else 0.0
    linf_bound = 0.5 * scale32.squeeze(-1) * (1.0 + 4.0 * eps_f32) + 0.5 * eps_out * (
        max_abs.squeeze(-1) + 0.5 * scale32.squeeze(-1)
    )
    l2_bound = math.sqrt(float(d_h)) * linf_bound
    return {
        "codes_int8": q,
        "scales_bf16": scale.squeeze(-1),
        "dequant": deq,
        "max_abs_err": err.amax(dim=-1),
        "linf_bound": linf_bound,
        "l2_bound": l2_bound,
    }


class TieredLosslessPLETableV80(nn.Module):
    """Lossless Tier-0 VRAM hot cache + 4B/row directory + non-buffer host Tier-1 BF16 backing store.

    Keeps the `40.96 GB` backing table OUTSIDE ``_buffers`` so recursive ``.to("cuda:0")`` NEVER
    moves Tier-1 onto the 24 GiB L4, and transfers ONLY cold misses (`~is_hit`) across PCIe!
    """

    def __init__(
        self,
        backing_table: Tensor,
        hot_row_ids: Tensor,
        *,
        hot_device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if backing_table.ndim != 2 or int(backing_table.shape[0]) == 0 or int(backing_table.shape[1]) == 0:
            raise ValueError("backing_table must be non-empty 2D [R, d_head]")
        if hot_row_ids.ndim != 1 or hot_row_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("hot_row_ids must be 1D int32/int64")
        n_rows = int(backing_table.shape[0])
        h_dev = torch.device(hot_device) if hot_device is not None else backing_table.device
        hot_idx_h = hot_row_ids.detach().to(device=h_dev, dtype=torch.int64)
        n_hot = int(hot_idx_h.shape[0])
        if n_hot > n_rows:
            raise ValueError(f"hot_row_ids length ({n_hot}) exceeds backing table rows ({n_rows})")
        # Direct 4B/row slot directory (-1 sentinel for cold miss; slot in [0, n_hot) for VRAM hit).
        directory = torch.full((n_rows,), -1, device=h_dev, dtype=torch.int32)
        if n_hot > 0:
            slots = torch.arange(n_hot, device=h_dev, dtype=torch.int32)
            directory.index_copy_(0, hot_idx_h, slots)
            hot_idx_b = hot_idx_h.to(device=backing_table.device)
            hot_rows = backing_table.index_select(0, hot_idx_b).to(device=h_dev)
        else:
            hot_rows = torch.empty((0, int(backing_table.shape[1])), device=h_dev, dtype=backing_table.dtype)
        # Non-buffer host attribute: immune to recursive `.to("cuda")` so 40.96 GB Tier-1 stays on host RAM!
        self._host_backing_table: Tensor = backing_table.detach()
        self.register_buffer("hot_rows", hot_rows, persistent=True)
        self.register_buffer("directory", directory, persistent=True)

    @property
    def backing_table(self) -> Tensor:
        """Read-only reference to the immutable Tier-1 backing table (stays on its original device)."""
        return self._host_backing_table

    @torch.no_grad()
    def prefetch_cold_rows_cpu(self, row_ids_cpu: Tensor, *, target_device: torch.device | str | None = None) -> Tensor:
        """Host-side static-shape PLE prefetch (Lean #60 Layer-0 async DMA): gathers on host & stages on GPU."""
        if row_ids_cpu.dtype not in (torch.int32, torch.int64):
            raise ValueError("row_ids_cpu must be int32/int64")
        orig_shape = row_ids_cpu.shape
        b_dev = self._host_backing_table.device
        d_h = int(self._host_backing_table.shape[1])
        flat_b = row_ids_cpu.reshape(-1).to(device=b_dev, dtype=torch.int64)
        staged = self._host_backing_table.index_select(0, flat_b).reshape(*orig_shape, d_h)
        dst = torch.device(target_device) if target_device is not None else self.hot_rows.device
        return staged.to(device=dst, non_blocking=(dst.type == "cuda"))

    @torch.no_grad()
    def lookup(self, row_ids: Tensor, *, prefetched_cold_rows: Tensor | None = None) -> dict[str, Tensor]:
        """Lossless Tier-0/Tier-1 gather: zero-sync static-shape with async prefetch or resident GPU."""
        if row_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("row_ids must be int32/int64")
        orig_shape = row_ids.shape
        h_dev = self.hot_rows.device
        d_h = int(self._host_backing_table.shape[1])
        flat = row_ids.reshape(-1).to(device=h_dev, dtype=torch.int64)
        slots = self.directory.index_select(0, flat)  # int32[N], -1 on miss
        is_hit = slots >= 0
        safe_slots = slots.clamp_min(0).to(torch.int64)
        if int(self.hot_rows.shape[0]) > 0:
            hot_vals = self.hot_rows.index_select(0, safe_slots)
        else:
            hot_vals = torch.zeros((int(flat.shape[0]), d_h), device=h_dev, dtype=self._host_backing_table.dtype)

        if prefetched_cold_rows is not None:
            expected_shape = (*orig_shape, d_h)
            if tuple(prefetched_cold_rows.shape) != expected_shape:
                raise ValueError(
                    f"prefetched_cold_rows shape {tuple(prefetched_cold_rows.shape)} != expected {expected_shape}"
                )
            if (not prefetched_cold_rows.is_floating_point()) or (
                prefetched_cold_rows.dtype != self._host_backing_table.dtype
            ):
                raise ValueError(
                    f"prefetched_cold_rows dtype {prefetched_cold_rows.dtype} must match backing table dtype "
                    f"{self._host_backing_table.dtype}"
                )
            cold_vals = prefetched_cold_rows.to(device=h_dev).reshape(-1, d_h)
            merged = torch.where(is_hit.unsqueeze(-1), hot_vals, cold_vals)
        elif self._host_backing_table.device == h_dev:
            # Same-device resident fast path (A100 full-GPU): zero host syncs!
            cold_vals = self._host_backing_table.index_select(0, flat)
            merged = torch.where(is_hit.unsqueeze(-1), hot_vals, cold_vals)
        else:
            # Concrete cross-device L4 fallback when caller omitted async prefetch: miss-only gather!
            miss_pos = torch.nonzero(~is_hit, as_tuple=False).squeeze(-1)
            if int(miss_pos.numel()) > 0:
                miss_ids = flat.index_select(0, miss_pos).to(device=self._host_backing_table.device)
                cold_rows = self._host_backing_table.index_select(0, miss_ids).to(device=h_dev)
                merged = hot_vals.clone()
                merged.index_copy_(0, miss_pos, cold_rows)
            else:
                merged = hot_vals
        return {
            "embeddings": merged.reshape(*orig_shape, d_h),
            "is_hit": is_hit.reshape(orig_shape),
            "cold_mask": (~is_hit).reshape(orig_shape),
        }


class Qwen4PLEInjectionV80(nn.Module):
    """Exact Layer-1 PLE injection matching HF ``Qwen4MoeTextPLELayer`` (per-rail 1+w RMSNorm, norm_conv->conv+SiLU)."""

    def __init__(self, cfg: Qwen4OptionCConfigV80, *, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.d_model = cfg.hidden_size
        self.hc_count = cfg.hc_count
        self.hc_dim = cfg.hc_count * cfg.hidden_size
        self.ple_dim = cfg.ple_embed_dim
        self.conv_k = cfg.ple_conv_kernel_size
        self.conv_dil = cfg.ple_conv_dilation
        self.history_len = (self.conv_k - 1) * self.conv_dil
        self.key_proj = nn.Linear(self.ple_dim, self.hc_dim, bias=False, dtype=dtype)
        self.value_proj = nn.Linear(self.ple_dim, self.d_model, bias=False, dtype=dtype)
        self.conv1d = nn.Conv1d(
            self.hc_dim,
            self.hc_dim,
            kernel_size=self.conv_k,
            dilation=self.conv_dil,
            groups=self.hc_dim,
            bias=False,
            dtype=dtype,
        )
        # Zero-centered HF `Qwen4MoeTextRMSNorm` weights: effective scale is `(1.0 + weight)`.
        self.q_norm = nn.Parameter(torch.zeros(self.hc_dim, dtype=dtype))
        self.k_norm = nn.Parameter(torch.zeros(self.hc_dim, dtype=dtype))
        self.out_norm = nn.Parameter(torch.zeros(self.hc_dim, dtype=dtype))
        self.eps = 1.0e-6

    def _rms_norm_per_rail(self, x_4d: Tensor, weight: Tensor) -> Tensor:
        x32 = x_4d.to(torch.float32)
        inv_rms = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + self.eps)
        w32 = (1.0 + weight.to(device=x_4d.device, dtype=torch.float32)).reshape(1, 1, self.hc_count, self.d_model)
        return (x32 * inv_rms * w32).to(x_4d.dtype)

    def _inject_chunk(self, rails_c: Tensor, ple_c: Tensor, cur_hist: Tensor) -> tuple[Tensor, Tensor]:
        bsz, seq_len, n_c, d_m = rails_c.shape
        qn = self._rms_norm_per_rail(rails_c, self.q_norm)
        kn = self._rms_norm_per_rail(self.key_proj(ple_c).reshape(bsz, seq_len, n_c, d_m), self.k_norm)
        score = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(float(d_m))
        gate = score.abs().clamp_min(1.0e-6).sqrt() * score.sign()
        gated_4d = torch.sigmoid(gate) * self.value_proj(ple_c).unsqueeze(2)
        gated_norm_flat = self._rms_norm_per_rail(gated_4d, self.out_norm).reshape(bsz, seq_len, self.hc_dim)
        cat_in = torch.cat([cur_hist, gated_norm_flat], dim=1)
        conv_out = F.silu(self.conv1d(cat_in.transpose(1, 2)).transpose(1, 2))
        next_hist = (cat_in[:, -self.history_len :, :] if self.history_len > 0 else cat_in[:, :0, :]).clone()
        delta = (gated_4d.reshape(bsz, seq_len, self.hc_dim) + conv_out).reshape(bsz, seq_len, n_c, d_m)
        return rails_c + delta, next_hist

    def forward(
        self,
        rails: Tensor,
        ple_embed: Tensor,
        *,
        conv_history: Tensor | None = None,
        token_chunk_size: int = 1024,
    ) -> tuple[Tensor, Tensor]:
        """Inject PLE ``[B, T, d_ple]`` into 4-rail state ``[B, T, C, d]`` (32K chunked + compact conv history)."""
        if rails.ndim != 4 or ple_embed.ndim != 3:
            raise ValueError("Expected rails [B, T, C, d] and ple_embed [B, T, d_ple]")
        if token_chunk_size <= 0:
            raise ValueError("token_chunk_size must be positive")
        bsz, seq_len, n_c, d_m = rails.shape
        if n_c != self.hc_count or d_m != self.d_model or int(ple_embed.shape[2]) != self.ple_dim:
            raise ValueError("Incompatible rails/ple_embed dimensions for Qwen4PLEInjectionV80")
        if conv_history is None:
            cur_hist = torch.zeros((bsz, self.history_len, self.hc_dim), device=rails.device, dtype=rails.dtype)
        else:
            if conv_history.shape != (bsz, self.history_len, self.hc_dim):
                raise ValueError(f"conv_history must have shape {(bsz, self.history_len, self.hc_dim)}")
            cur_hist = conv_history.to(device=rails.device, dtype=rails.dtype)
        if seq_len <= token_chunk_size:
            return self._inject_chunk(rails, ple_embed, cur_hist)
        if not torch.is_grad_enabled():
            out_rails = torch.empty_like(rails)
            for s in range(0, seq_len, token_chunk_size):
                e = min(seq_len, s + token_chunk_size)
                out_rails[:, s:e, :, :], cur_hist = self._inject_chunk(
                    rails[:, s:e, :, :], ple_embed[:, s:e, :], cur_hist
                )
            return out_rails, cur_hist
        chunks: list[Tensor] = []
        for s in range(0, seq_len, token_chunk_size):
            e = min(seq_len, s + token_chunk_size)
            rc, cur_hist = self._inject_chunk(rails[:, s:e, :, :], ple_embed[:, s:e, :], cur_hist)
            chunks.append(rc)
        return torch.cat(chunks, dim=1), cur_hist


class TieredPLETableV80(nn.Module):
    """Unified lossless Tier-0/Tier-1 PLE N-gram module: I64 hashing + tiered gather + Layer-1 injection."""

    def __init__(
        self,
        cfg: Qwen4OptionCConfigV80,
        buffers: PLEAddressingBuffersV80,
        backing_table: Tensor,
        hot_row_ids: Tensor,
        *,
        hot_device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if buffers.num_heads != cfg.num_ple_heads:
            raise ValueError(f"buffers.num_heads ({buffers.num_heads}) != cfg.num_ple_heads ({cfg.num_ple_heads})")
        if int(backing_table.shape[1]) != cfg.ple_head_dim:
            raise ValueError(f"backing_table head dim ({int(backing_table.shape[1])}) != {cfg.ple_head_dim}")
        self.cfg, self.buffers = cfg, buffers
        self.table = TieredLosslessPLETableV80(backing_table, hot_row_ids, hot_device=hot_device)
        self.injection = Qwen4PLEInjectionV80(cfg, dtype=dtype if dtype is not None else backing_table.dtype)
        stat_dev = self.table.hot_rows.device
        self.register_buffer("_hit_count", torch.zeros((), device=stat_dev, dtype=torch.int64), persistent=False)
        self.register_buffer("_total_count", torch.zeros((), device=stat_dev, dtype=torch.int64), persistent=False)

    @torch.no_grad()
    def prefetch_cold_rows_cpu(
        self,
        token_ids_cpu: Tensor,
        *,
        pad_token_id: int | None = None,
        prev_token_ids: Tensor | None = None,
        target_device: torch.device | str | None = None,
    ) -> Tensor:
        """Host-side PLE hashing + static-shape Tier-1 row gather + async H2D staging for Layer-0 prefetch."""
        b_dev, b = self.table.backing_table.device, self.buffers
        buf_b = PLEAddressingBuffersV80(
            b.layer_multipliers.to(device=b_dev),
            b.ngram_heads_offsets.to(device=b_dev),
            b.ngram_heads_vocab_sizes.to(device=b_dev),
            b.shard_rows,
            b.total_rows,
            b.eos_token_id,
            b.from_checkpoint,
        )
        prev_b = prev_token_ids.to(device=b_dev) if prev_token_ids is not None else None
        addr = compute_ple_ngram_row_ids_v80(
            token_ids_cpu.to(device=b_dev), buf_b, pad_token_id=pad_token_id, prev_token_ids=prev_b
        )
        return self.table.prefetch_cold_rows_cpu(addr["row_ids"], target_device=target_device)

    @torch.no_grad()
    def lookup_detailed(
        self,
        token_ids: Tensor,
        *,
        pad_token_id: int | None = None,
        prev_token_ids: Tensor | None = None,
        prefetched_cold_rows: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Hash ``token_ids [B, T]`` -> exact I64 row IDs -> lossless tiered gather -> ``[B, T, d_ple]``."""
        addr = compute_ple_ngram_row_ids_v80(
            token_ids, self.buffers, pad_token_id=pad_token_id, prev_token_ids=prev_token_ids
        )
        gathered = self.table.lookup(addr["row_ids"], prefetched_cold_rows=prefetched_cold_rows)
        emb_4d = gathered["embeddings"]
        bsz, seq_len = int(emb_4d.shape[0]), int(emb_4d.shape[1])
        emb_3d = emb_4d.reshape(bsz, seq_len, self.cfg.ple_embed_dim)
        is_hit = gathered["is_hit"]
        self._hit_count.add_(is_hit.to(device=self._hit_count.device, dtype=torch.int64).sum())
        self._total_count.add_(int(is_hit.numel()))
        return {
            **{k: addr[k] for k in ("row_ids", "shard_ids", "local_offsets", "next_token_context")},
            "embeddings": emb_3d,
            "is_hit": is_hit,
            "cold_mask": gathered["cold_mask"],
        }

    @torch.no_grad()
    def lookup(self, token_ids: Tensor, **kwargs: Any) -> Tensor:
        """Return lossless BF16/exec-dtype PLE embedding ``[B, T, d_ple]`` for ``token_ids [B, T]``."""
        return self.lookup_detailed(token_ids, **kwargs)["embeddings"]

    def ple_injection(
        self, rails: Tensor, ple_embed: Tensor, *, conv_history: Tensor | None = None, token_chunk_size: int = 1024
    ) -> tuple[Tensor, Tensor]:
        """Inject PLE embedding ``[B, T, d_ple]`` into 4-rail state ``[B, T, C, d]`` before Layer 1."""
        return self.injection(rails, ple_embed, conv_history=conv_history, token_chunk_size=token_chunk_size)

    def reset_hit_stats(self) -> None:
        self._hit_count.zero_()
        self._total_count.zero_()

    def hot_hit_stats(self) -> dict[str, Any]:
        hits, total = int(self._hit_count.item()), int(self._total_count.item())
        n_hot, n_total = int(self.table.hot_rows.shape[0]), int(self.table.backing_table.shape[0])
        return {
            "hits": hits,
            "misses": total - hits,
            "total": total,
            "hit_rate": (float(hits) / float(total)) if total > 0 else 0.0,
            "hot_rows": n_hot,
            "total_rows": n_total,
            "hot_coverage_fraction": float(n_hot) / float(max(1, n_total)),
        }

    def verify_ple_prefetch_cert(
        self,
        *,
        num_cold_rows: int,
        fixed_overhead_us: float,
        queue_width: int,
        wave_latency_us: float,
        layer0_exec_us: float,
    ) -> dict[str, Any]:
        return certify_ple_j1_prefetch_v80(
            num_cold_rows=num_cold_rows,
            fixed_overhead_us=fixed_overhead_us,
            queue_width=queue_width,
            wave_latency_us=wave_latency_us,
            layer0_exec_us=layer0_exec_us,
            num_ple_heads=self.buffers.num_heads,
        )
