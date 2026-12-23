# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""HF-exact Qwen4 RoPE, RMSNorm, W8 linear/embedding, chunked MoE & chunked gathered QSA attention."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from chord_v80.qwen4_moe_transpile.config_and_ledger import Qwen4OptionCConfigV80
from chord_v80.qwen4_moe_transpile.moe_merge_and_dual import dequantize_w8_per_row_v80, quantize_w8_per_row_v80
from chord_v80.qwen4_moe_transpile.qsa_dyadic_box import (
    Qwen4QSABoxTreeV80,
    build_qsa_dyadic_box_tree_v80,
    qsa_indexer_score_v80,
    select_qsa_topk_groups_exact_v80,
)

__all__ = [
    "Qwen4QSASparseAttentionV80",
    "Qwen4TeacherMoELayerV80",
    "Qwen4TextRoPEV80",
    "W8EmbeddingV80",
    "W8LinearV80",
    "_is_qsa_layer_type_v80",
    "_qwen4_rms_norm_v80",
]


def _is_qsa_layer_type_v80(layer_type: str) -> bool:
    return layer_type in ("full_attention", "indexed_attention")


def _qwen4_rms_norm_v80(x: Tensor, weight: Tensor, eps: float = 1.0e-6) -> Tensor:
    """Exact HF ``Qwen4MoeTextRMSNorm``: ``(norm(x.float()) * (1 + weight.float())).type_as(x)``."""
    x32 = x.to(torch.float32)
    out = x32 * torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + eps)
    return (out * (1.0 + weight.to(device=x.device, dtype=torch.float32))).to(x.dtype)


def _rotate_half_v80(x: Tensor) -> Tensor:
    half = int(x.shape[-1]) // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_v80(x: Tensor, cos: Tensor, sin: Tensor, *, unsqueeze_dim: int) -> Tensor:
    c = cos.unsqueeze(unsqueeze_dim)
    s = sin.unsqueeze(unsqueeze_dim)
    rdim = int(c.shape[-1])
    x_r, x_n = x[..., :rdim], x[..., rdim:]
    x_rot = (x_r * c) + (_rotate_half_v80(x_r) * s)
    return torch.cat((x_rot, x_n), dim=-1)


class Qwen4TextRoPEV80(nn.Module):
    """Exact HF ``Qwen4MoeTextRotaryEmbedding`` supporting partial rotary factor & arbitrary positions."""

    def __init__(self, cfg: Qwen4OptionCConfigV80) -> None:
        super().__init__()
        theta = float(getattr(cfg, "rope_theta", 10_000_000.0))
        partial = float(getattr(cfg, "partial_rotary_factor", 0.25))
        rdim = max(2, (int(cfg.head_dim * partial) // 2) * 2)
        rdim = min(rdim, cfg.head_dim, cfg.indexer_head_dim)
        self.rotary_dim = rdim
        inv_freq = 1.0 / (theta ** (torch.arange(0, rdim, 2, dtype=torch.float32) / float(rdim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(self, positions: Tensor, *, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        dev = positions.device
        inv = self.inv_freq.to(device=dev, dtype=torch.float32)
        freqs = positions.to(device=dev, dtype=torch.float32).unsqueeze(-1) * inv
        cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).to(dtype)
        sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).to(dtype)
        return cos, sin


class _W8LinearMatmulFnV80(torch.autograd.Function):
    """Autograd-safe frozen-W8 matmul retaining ONLY int8 weights & bf16 scales (0 B dequant retention!)."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, weight_w8: Tensor, weight_scales: Tensor, row_chunk_size: int) -> Tensor:
        ctx.save_for_backward(weight_w8, weight_scales)
        ctx.row_chunk_size = int(row_chunk_size)
        ctx.x_dtype = x.dtype
        out_f = int(weight_w8.shape[0])
        if out_f <= row_chunk_size:
            return F.linear(x, dequantize_w8_per_row_v80(weight_w8, weight_scales, dtype=x.dtype))
        chunks = [
            F.linear(
                x,
                dequantize_w8_per_row_v80(
                    weight_w8[s : s + row_chunk_size],
                    weight_scales[s : s + row_chunk_size],
                    dtype=x.dtype,
                ),
            )
            for s in range(0, out_f, row_chunk_size)
        ]
        return torch.cat(chunks, dim=-1)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None, None]:
        weight_w8, weight_scales = ctx.saved_tensors
        row_chunk_size = int(ctx.row_chunk_size)
        x_dt: torch.dtype = ctx.x_dtype
        out_f = int(weight_w8.shape[0])
        if out_f <= row_chunk_size:
            w_deq = dequantize_w8_per_row_v80(weight_w8, weight_scales, dtype=x_dt)
            return torch.matmul(grad_out.to(x_dt), w_deq).to(grad_out.dtype), None, None, None
        acc_dt = torch.float64 if x_dt == torch.float64 else torch.float32
        grad_x = torch.zeros((*grad_out.shape[:-1], int(weight_w8.shape[1])), device=grad_out.device, dtype=acc_dt)
        for s in range(0, out_f, row_chunk_size):
            e = min(s + row_chunk_size, out_f)
            w_ch = dequantize_w8_per_row_v80(weight_w8[s:e], weight_scales[s:e], dtype=x_dt).to(acc_dt)
            grad_x = grad_x + torch.matmul(grad_out[..., s:e].to(acc_dt), w_ch)
        return grad_x.to(grad_out.dtype), None, None, None


class W8LinearV80(nn.Module):
    """Per-row BF16-scale signed-INT8 linear layer with bounded-scratch chunked forward & backward (Lean #60)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        row_chunk_size: int = 16_384,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if row_chunk_size <= 0:
            raise ValueError(f"row_chunk_size must be positive, got {row_chunk_size}")
        self.in_features, self.out_features = in_features, out_features
        self.row_chunk_size, self.exec_dtype = int(row_chunk_size), dtype
        self.register_buffer("weight_w8", torch.zeros((out_features, in_features), dtype=torch.int8), persistent=True)
        self.register_buffer("weight_scales", torch.ones((out_features,), dtype=torch.bfloat16), persistent=True)

    @classmethod
    @torch.no_grad()
    def from_linear(cls, src: nn.Linear, *, row_chunk_size: int = 16_384) -> W8LinearV80:
        mod = cls(src.in_features, src.out_features, row_chunk_size=row_chunk_size, dtype=src.weight.dtype).to(
            device=src.weight.device
        )
        codes, scales = quantize_w8_per_row_v80(src.weight.detach())
        mod.weight_w8.copy_(codes)
        mod.weight_scales.copy_(scales)
        return mod

    def forward(self, x: Tensor) -> Tensor:
        return _W8LinearMatmulFnV80.apply(x, self.weight_w8, self.weight_scales, self.row_chunk_size)


class W8EmbeddingV80(nn.Module):
    """Per-row BF16-scale signed-INT8 token embedding (Lean #60 exact W8 vocab residency)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, *, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.num_embeddings, self.embedding_dim, self.exec_dtype = num_embeddings, embedding_dim, dtype
        self.register_buffer(
            "weight_w8", torch.zeros((num_embeddings, embedding_dim), dtype=torch.int8), persistent=True
        )
        self.register_buffer("weight_scales", torch.ones((num_embeddings,), dtype=torch.bfloat16), persistent=True)

    @classmethod
    @torch.no_grad()
    def from_embedding(cls, src: nn.Embedding) -> W8EmbeddingV80:
        mod = cls(src.num_embeddings, src.embedding_dim, dtype=src.weight.dtype).to(device=src.weight.device)
        codes, scales = quantize_w8_per_row_v80(src.weight.detach())
        mod.weight_w8.copy_(codes)
        mod.weight_scales.copy_(scales)
        return mod

    def forward(self, input_ids: Tensor) -> Tensor:
        codes = F.embedding(input_ids, self.weight_w8).to(torch.float32)
        scales = F.embedding(input_ids, self.weight_scales.unsqueeze(-1)).to(torch.float32)
        return (codes * scales).to(self.exec_dtype)


class Qwen4TeacherMoELayerV80(nn.Module):
    """Exact BF16 logical-256 MoE teacher layer with bounded-memory token chunking."""

    def __init__(
        self,
        d_model: int,
        num_logical: int,
        intermediate_size: int,
        *,
        top_k: int = 8,
        norm_topk_prob: bool = True,
        token_chunk_size: int = 64,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.d_model, self.num_logical, self.f_dim = d_model, num_logical, intermediate_size
        self.top_k, self.norm_topk_prob = top_k, norm_topk_prob
        self.token_chunk_size = max(1, int(token_chunk_size))
        self.router = nn.Linear(d_model, num_logical, bias=False, dtype=dtype)
        self.shared_gate = nn.Linear(d_model, 1, bias=False, dtype=dtype)
        self.shared_gate_up = nn.Linear(d_model, 2 * intermediate_size, bias=False, dtype=dtype)
        self.shared_down = nn.Linear(intermediate_size, d_model, bias=False, dtype=dtype)
        self.gate_up_proj = nn.Parameter(torch.empty((num_logical, 2 * intermediate_size, d_model), dtype=dtype))
        self.down_proj = nn.Parameter(torch.empty((num_logical, d_model, intermediate_size), dtype=dtype))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if x.ndim != 3 or int(x.shape[2]) != self.d_model:
            raise ValueError(f"Expected x [B, T, {self.d_model}], got {tuple(x.shape)}")
        bsz, seq_len, _ = x.shape
        n_tok = bsz * seq_len
        x2d = x.reshape(n_tok, self.d_model)
        r_probs = F.softmax(self.router(x2d).to(torch.float32), dim=-1)
        top_w, top_ids = torch.topk(r_probs, k=self.top_k, dim=-1, largest=True, sorted=True)
        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        top_w_dt = top_w.to(x.dtype)

        chunks_out: list[Tensor] = []
        for s in range(0, n_tok, self.token_chunk_size):
            e = min(n_tok, s + self.token_chunk_size)
            xc, idc, wc = x2d[s:e], top_ids[s:e], top_w_dt[s:e]
            routed_c = torch.zeros((e - s, self.d_model), device=x.device, dtype=x.dtype)
            for k_i in range(self.top_k):
                e_i = idc[:, k_i]
                gu_i = torch.einsum("nd,nfd->nf", xc, self.gate_up_proj.index_select(0, e_i).to(x.dtype))
                gi, ui = gu_i.chunk(2, dim=-1)
                out_i = torch.einsum("nf,ndf->nd", F.silu(gi) * ui, self.down_proj.index_select(0, e_i).to(x.dtype))
                routed_c = routed_c + wc[:, k_i : k_i + 1] * out_i
            sg, su = self.shared_gate_up(xc).chunk(2, dim=-1)
            s_gate = torch.sigmoid(self.shared_gate(xc).to(torch.float32)).to(x.dtype)
            chunks_out.append(routed_c + s_gate * self.shared_down(F.silu(sg) * su))
        out = torch.cat(chunks_out, dim=0).reshape(bsz, seq_len, self.d_model)
        return out, top_ids.reshape(bsz, seq_len, self.top_k), top_w.reshape(bsz, seq_len, self.top_k)


class Qwen4QSASparseAttentionV80(nn.Module):
    """HF-exact QSA sparse GQA attention: RoPE, compressed key cache, chunked gathered attention & Rule 6 #61."""

    def __init__(
        self,
        cfg: Qwen4OptionCConfigV80,
        *,
        head_budget_schedule: Tensor | None = None,
        max_head_budget: int | None = None,
        q_chunk_size: int = 32,
        quantize_w8_linears: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.d_model, self.n_heads, self.n_kv_heads = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
        self.head_dim, self.compress_ratio = cfg.head_dim, cfg.indexer_compress_ratio
        self.leaf_size, self.q_chunk_size = cfg.qsa_box_leaf_size, max(1, int(q_chunk_size))
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        self.kv_repeat = self.n_heads // self.n_kv_heads
        if quantize_w8_linears:
            self.q_proj: nn.Module = W8LinearV80(self.d_model, 2 * self.n_heads * self.head_dim, dtype=dtype)
            self.k_proj: nn.Module = W8LinearV80(self.d_model, self.n_kv_heads * self.head_dim, dtype=dtype)
            self.v_proj: nn.Module = W8LinearV80(self.d_model, self.n_kv_heads * self.head_dim, dtype=dtype)
            self.o_proj: nn.Module = W8LinearV80(self.n_heads * self.head_dim, self.d_model, dtype=dtype)
        else:
            self.q_proj = nn.Linear(self.d_model, 2 * self.n_heads * self.head_dim, bias=False, dtype=dtype)
            self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False, dtype=dtype)
            self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False, dtype=dtype)
            self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.d_model, bias=False, dtype=dtype)
        self.q_norm = nn.Parameter(torch.zeros(self.head_dim, dtype=dtype))
        self.k_norm = nn.Parameter(torch.zeros(self.head_dim, dtype=dtype))
        self.indexer = Qwen4QSABoxTreeV80(cfg, head_budget_schedule=head_budget_schedule, dtype=dtype)
        self.rope = Qwen4TextRoPEV80(cfg)
        default_cap = max(1, int(self.indexer.topk_groups))
        if max_head_budget is not None:
            self.max_head_budget = max(default_cap, int(max_head_budget))
        elif head_budget_schedule is not None:
            sched_max = int(self.indexer.head_budget_schedule.detach().amax().item())
            self.max_head_budget = max(default_cap, sched_max)
        else:
            self.max_head_budget = default_cap
        self.indexer.register_load_state_dict_post_hook(self._sync_max_head_budget_post_load)
        self.eps = 1.0e-6

    def _sync_max_head_budget_post_load(self, _module: nn.Module, _incompatible_keys: Any) -> None:
        """Keep ``max_head_budget`` synchronized after strict/non-strict ``load_state_dict`` reload."""
        sched = self.indexer.head_budget_schedule
        if sched.numel() > 0:
            min_b = int(sched.detach().amin().item())
            if min_b <= 0:
                raise ValueError(f"Loaded head_budget_schedule must contain positive budgets, got min={min_b}")
            self.max_head_budget = max(1, int(sched.detach().amax().item()))

    @torch.no_grad()
    def set_head_budget_schedule(
        self,
        budgets: Tensor,
        *,
        max_head_budget: int | None = None,
        policy: str = "lean_m61_sensitivity_optimal",
    ) -> None:
        if budgets.ndim != 1 or int(budgets.shape[0]) != self.n_heads:
            raise ValueError(f"Expected 1D head budget schedule of length {self.n_heads}")
        dev = self.indexer.head_budget_schedule.device
        self.indexer.head_budget_schedule.copy_(budgets.detach().to(device=dev, dtype=torch.int32))
        self.indexer.budget_policy = policy
        self.max_head_budget = (
            max(1, int(max_head_budget)) if max_head_budget is not None else max(1, int(budgets.detach().max().item()))
        )

    @torch.no_grad()
    def quantize_projections_w8(self) -> None:
        """Convert Q/K/V/O projections to mixed-W8 per-row BF16-scale while keeping indexer & norms BF16."""
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(self, attr)
            if isinstance(mod, nn.Linear):
                setattr(self, attr, W8LinearV80.from_linear(mod))

    def _update_index_key_cache(
        self,
        k_raw: Tensor,
        kv_cache: dict[str, Any] | None,
    ) -> tuple[Tensor, Tensor]:
        bsz, _, d_idx = k_raw.shape
        dev, dt = k_raw.device, k_raw.dtype
        c = self.compress_ratio
        prev_c = kv_cache.get("c_keys") if kv_cache is not None else None
        prev_tail = kv_cache.get("k_idx_tail") if kv_cache is not None else None
        raw_cat = (
            torch.cat([prev_tail.to(device=dev, dtype=dt), k_raw], dim=1) if isinstance(prev_tail, Tensor) else k_raw
        )
        n_raw = int(raw_cat.shape[1])
        n_new_g = n_raw // c
        past_g = int(prev_c.shape[1]) if isinstance(prev_c, Tensor) else 0
        if n_new_g > 0:
            grps = raw_cat[:, : n_new_g * c, :].reshape(bsz, n_new_g, c, d_idx)
            k_mean = grps.to(torch.float32).mean(dim=2).to(dt)
            k_normed = _qwen4_rms_norm_v80(k_mean, self.indexer.k_layernorm, self.eps)
            grp_starts = (torch.arange(past_g, past_g + n_new_g, device=dev, dtype=torch.int64) * c).unsqueeze(0)
            cos_g, sin_g = self.rope.cos_sin(grp_starts, dtype=dt)
            c_new = _apply_rope_v80(k_normed.unsqueeze(2), cos_g, sin_g, unsqueeze_dim=2).squeeze(2)
            c_keys = torch.cat([prev_c.to(device=dev, dtype=dt), c_new], dim=1) if isinstance(prev_c, Tensor) else c_new
        elif isinstance(prev_c, Tensor):
            c_keys = prev_c.to(device=dev, dtype=dt)
        else:
            c_keys = torch.empty((bsz, 0, d_idx), device=dev, dtype=dt)
        return c_keys, raw_cat[:, n_new_g * c :, :].clone()

    def forward(
        self,
        x: Tensor,
        *,
        kv_cache: dict[str, Any] | None = None,
        use_dyadic_box: bool = True,
        return_head_stats: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        if x.ndim != 3 or int(x.shape[2]) != self.d_model:
            raise ValueError(f"Expected x [B, T, {self.d_model}], got {tuple(x.shape)}")
        bsz, seq_len, _ = x.shape
        dev, dt = x.device, x.dtype
        c = self.compress_ratio
        n_idx_h, d_idx = self.indexer.n_idx_heads, self.indexer.d_idx
        past_t = int(kv_cache["k"].shape[2]) if (kv_cache is not None and "k" in kv_cache) else 0
        q_pos_all = torch.arange(past_t, past_t + seq_len, device=dev, dtype=torch.int64)
        cos_q, sin_q = self.rope.cos_sin(q_pos_all.unsqueeze(0), dtype=dt)

        k_new = _qwen4_rms_norm_v80(
            self.k_proj(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim), self.k_norm, self.eps
        ).transpose(1, 2)
        v_new = self.v_proj(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        k_new = _apply_rope_v80(k_new, cos_q, sin_q, unsqueeze_dim=1)
        if kv_cache is not None and "k" in kv_cache:
            k_all = torch.cat([kv_cache["k"].to(device=dev, dtype=dt), k_new], dim=2)
            v_all = torch.cat([kv_cache["v"].to(device=dev, dtype=dt), v_new], dim=2)
        else:
            k_all, v_all = k_new, v_new
        total_t = int(k_all.shape[2])

        # Compute raw index keys and compress into BF16 group cache (drop k_raw immediately!).
        k_idx_w = self.indexer.index_qk_proj.weight[n_idx_h * d_idx :]
        k_raw = F.linear(x, k_idx_w.to(device=dev, dtype=dt))
        c_keys, k_idx_tail = self._update_index_key_cache(k_raw, kv_cache)
        del k_raw, k_new, v_new
        c_keys_f32 = c_keys.to(torch.float32)
        n_groups = int(c_keys.shape[1])
        tree = (
            build_qsa_dyadic_box_tree_v80(c_keys_f32, leaf_size=self.leaf_size)
            if (use_dyadic_box and n_groups > 0)
            else None
        )

        head_budgets = self.indexer.head_budget_schedule.to(device=dev, dtype=torch.int64)
        max_k = min(n_groups, max(1, self.max_head_budget)) if n_groups > 0 else 0
        k_bt = k_all.transpose(1, 2).reshape(bsz * total_t, self.n_kv_heads, self.head_dim)
        v_bt = v_all.transpose(1, 2).reshape(bsz * total_t, self.n_kv_heads, self.head_dim)
        b_off = (torch.arange(bsz, device=dev, dtype=torch.int64) * total_t).view(bsz, 1, 1)
        g_off = torch.arange(c, device=dev, dtype=torch.int64)
        t_off = torch.arange(max(0, c - 1), device=dev, dtype=torch.int64)
        q_idx_w = self.indexer.index_qk_proj.weight[: n_idx_h * d_idx].to(device=dev, dtype=dt)
        scale = 1.0 / math.sqrt(float(self.head_dim))

        out_chunks: list[Tensor] = []
        pruned_sum = torch.zeros((), device=dev, dtype=torch.float32)
        n_chunks = 0
        j_acc = torch.zeros((self.n_heads,), device=dev, dtype=torch.float32)
        ent_acc = torch.zeros((self.n_heads,), device=dev, dtype=torch.float32)

        for qs in range(0, seq_len, self.q_chunk_size):
            qe = min(seq_len, qs + self.q_chunk_size)
            cq = qe - qs
            x_c = x[:, qs:qe]
            qp = q_pos_all[qs:qe]
            cos_c, sin_c = cos_q[:, qs:qe], sin_q[:, qs:qe]
            q_cnt = qp + 1
            comp_g = q_cnt // c
            tail_idx = comp_g.view(1, cq, 1) * c + t_off.view(1, 1, -1)
            tail_ok = tail_idx < q_cnt.view(1, cq, 1)

            q_raw_c, o_gate_c = self.q_proj(x_c).reshape(bsz, cq, self.n_heads, 2 * self.head_dim).chunk(2, dim=-1)
            q_c_h = _apply_rope_v80(
                _qwen4_rms_norm_v80(q_raw_c, self.q_norm, self.eps).transpose(1, 2), cos_c, sin_c, unsqueeze_dim=1
            )

            if max_k > 0:
                q_idx_c = _qwen4_rms_norm_v80(
                    F.linear(x_c, q_idx_w).reshape(bsz, cq, n_idx_h, d_idx), self.indexer.q_layernorm, self.eps
                )
                q_idx_c = _apply_rope_v80(q_idx_c, cos_c, sin_c, unsqueeze_dim=2).to(torch.float32)
                if use_dyadic_box and tree is not None:
                    sel = select_qsa_topk_groups_exact_v80(
                        q_idx_c, c_keys_f32, tree, topk_groups=max_k, query_positions=qp, compress_ratio=c
                    )
                    sel_g, sel_sc = sel["selected_groups"], sel["selected_scores"]
                    pruned_sum = pruned_sum + sel["pruned_fraction"]
                else:
                    g_ids = torch.arange(n_groups, device=dev, dtype=torch.int64)
                    g_ok = g_ids.view(1, 1, n_groups) < comp_g.view(1, cq, 1)
                    sc = torch.where(g_ok, qsa_indexer_score_v80(q_idx_c, c_keys_f32), float("-inf"))
                    s_val, s_idx = sc.sort(dim=-1, descending=True, stable=True)
                    sel_sc, sel_g = s_val[..., :max_k], s_idx[..., :max_k]
                grp_ok = torch.isfinite(sel_sc)
                grp_tok = (sel_g.unsqueeze(-1) * c + g_off).reshape(bsz, cq, max_k * c)
                rk = torch.arange(max_k, device=dev, dtype=torch.int64).view(1, 1, 1, max_k)
                h_grp_ok = ((rk < head_budgets.view(1, self.n_heads, 1, 1)) & grp_ok.unsqueeze(1)).repeat_interleave(
                    c, dim=-1
                )
                cand_idx = torch.cat([grp_tok, tail_idx.expand(bsz, cq, -1)], dim=-1)
                cand_ok = torch.cat([h_grp_ok, tail_ok.unsqueeze(1).expand(bsz, self.n_heads, cq, -1)], dim=-1)
            else:
                cand_idx = tail_idx.expand(bsz, cq, -1)
                cand_ok = tail_ok.unsqueeze(1).expand(bsz, self.n_heads, cq, -1)

            k_sel = int(cand_idx.shape[-1])
            safe_idx = cand_idx.clamp(0, total_t - 1)
            flat_idx = (safe_idx + b_off).reshape(-1)
            k_g = k_bt.index_select(0, flat_idx).reshape(bsz, cq, k_sel, self.n_kv_heads, self.head_dim)
            v_g = v_bt.index_select(0, flat_idx).reshape(bsz, cq, k_sel, self.n_kv_heads, self.head_dim)

            q_c = q_c_h.reshape(bsz, self.n_kv_heads, self.kv_repeat, cq, self.head_dim)
            logits = torch.einsum("bhgqd,bqkhd->bhgqk", q_c.to(torch.float32), k_g.to(torch.float32)) * scale
            logits = logits.reshape(bsz, self.n_heads, cq, k_sel)
            logits = torch.where(cand_ok, logits, torch.full_like(logits, float("-inf")))
            probs = F.softmax(logits, dim=-1)
            p_grp = probs.to(dt).reshape(bsz, self.n_kv_heads, self.kv_repeat, cq, k_sel)
            ctx_c = torch.einsum("bhgqk,bqkhd->bqhgd", p_grp, v_g).reshape(bsz, cq, self.n_heads, self.head_dim)
            gated_c = (ctx_c * torch.sigmoid(o_gate_c.to(torch.float32)).to(dt)).reshape(
                bsz, cq, self.n_heads * self.head_dim
            )
            out_chunks.append(self.o_proj(gated_c))
            n_chunks += 1
            if return_head_stats:
                j_acc = j_acc + ctx_c.to(torch.float32).square().mean(dim=(0, 3)).sum(dim=0)
                ent_acc = ent_acc + (-(probs * probs.clamp_min(1.0e-12).log()).sum(dim=-1)).mean(dim=0).sum(dim=1)

        out = torch.cat(out_chunks, dim=1)
        next_cache: dict[str, Any] = {
            "k": k_all,
            "v": v_all,
            "c_keys": c_keys,
            "k_idx_tail": k_idx_tail,
            "kv_len": torch.full((), total_t, device=dev, dtype=torch.int64),
            "pruned_fraction": pruned_sum / float(max(1, n_chunks)),
        }
        if return_head_stats:
            next_cache["head_j"] = j_acc / float(seq_len)
            next_cache["head_c"] = torch.exp(ent_acc / float(seq_len)).clamp_min(1.0e-4)
        return out, next_cache
