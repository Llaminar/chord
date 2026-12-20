# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Static-buffer full-decode CUDAGraph decoder, recomputing streamed losses & SkillPack trainer."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.numerics.jacobi import jacobi_svd_f64
from chord_v80.numerics.triton_eigh import replay_or_capture_cuda_graph
from chord_v80.skill_discovery.recomputing_losses import (
    chunked_byte_probs_differentiable_v80,
    chunked_completion_ce_loss_v80,
    chunked_masked_byte_gkd_loss_v80,
)

__all__ = [
    "chunked_byte_probs_differentiable_v80",
    "chunked_completion_ce_loss_v80",
    "chunked_masked_byte_gkd_loss_v80",
]


class SkillPackSiteAdapterV80(nn.Module):
    """Modular low-rank additive SkillPack ``W_base(x) + alpha * ((x @ U_sub) @ A) @ B^T``."""

    def __init__(
        self,
        base_linear: nn.Linear,
        u_sub: Tensor,
        factor_a: Tensor,
        factor_b: Tensor,
        *,
        alpha: float = 1.0,
    ) -> None:
        super().__init__()
        if u_sub.ndim != 2 or factor_a.ndim != 2 or factor_b.ndim != 2:
            raise ValueError("u_sub, factor_a, and factor_b must all be 2D tensors")
        if int(u_sub.shape[0]) != int(base_linear.in_features):
            raise ValueError(f"u_sub rows {u_sub.shape[0]} != in_features {base_linear.in_features}")
        if int(u_sub.shape[1]) != int(factor_a.shape[0]):
            raise ValueError(f"u_sub cols {u_sub.shape[1]} != factor_a rows {factor_a.shape[0]}")
        if int(factor_b.shape[0]) != int(base_linear.out_features):
            raise ValueError(f"factor_b rows {factor_b.shape[0]} != out_features {base_linear.out_features}")
        if int(factor_a.shape[1]) != int(factor_b.shape[1]):
            raise ValueError(f"factor_a rank {factor_a.shape[1]} != factor_b rank {factor_b.shape[1]}")

        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)
        dev = base_linear.weight.device
        dt = base_linear.weight.dtype
        self.register_buffer("u_sub", u_sub.detach().to(device=dev, dtype=dt).clone())
        self.factor_a = nn.Parameter(factor_a.detach().to(device=dev, dtype=dt).clone())
        self.factor_b = nn.Parameter(factor_b.detach().to(device=dev, dtype=dt).clone())
        self.alpha: float = float(alpha)

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base_linear(x)
        if self.alpha == 0.0:
            return base_out
        low = torch.matmul(torch.matmul(x, self.u_sub), self.factor_a)
        return base_out + self.alpha * torch.matmul(low, self.factor_b.transpose(0, 1))

    @torch.no_grad()
    def effective_rank_f64(self) -> Tensor:
        """Compute exact FP64 spectral-entropy effective rank of ``A @ B^T``."""
        m = self.factor_a.to(torch.float64) @ self.factor_b.to(torch.float64).transpose(0, 1)
        _, s_vals, _, _ = jacobi_svd_f64(m, rank=int(self.factor_a.shape[1]))
        s_sq = (s_vals.clamp_min(0.0)) ** 2
        tot = s_sq.sum()
        safe = torch.where(tot > 0.0, tot, torch.ones_like(tot))
        p = s_sq / safe
        ent = (-(torch.where(p > 0.0, p * torch.log(p.clamp_min(1e-300)), torch.zeros_like(p))).sum()).clamp_min(0.0)
        return torch.where(tot > 0.0, torch.exp(ent), torch.zeros_like(ent))


@torch.no_grad()
def chunked_greedy_argmax_step_v80(
    h_last: Tensor,
    lm_weight: Tensor,
    *,
    lm_bias: Tensor | None = None,
    vocab_chunk_size: int = 16384,
) -> Tensor:
    """Single-read tiled Tensor-Core FP64 greedy argmax with smallest-ID tie-breaking (zero ``[B, V]``)."""
    if h_last.ndim != 2 or lm_weight.ndim != 2 or h_last.shape[1] != lm_weight.shape[1]:
        raise ValueError(f"Shape mismatch: h_last {tuple(h_last.shape)} vs lm_weight {tuple(lm_weight.shape)}")
    bsz, v_size = int(h_last.shape[0]), int(lm_weight.shape[0])
    dev = h_last.device
    chunk = max(1, min(int(vocab_chunk_size), max(1, v_size - 1) if v_size > 1 else 1))

    best_val = torch.full((bsz,), float("-inf"), dtype=torch.float64, device=dev)
    best_id = torch.full((bsz,), v_size, dtype=torch.int64, device=dev)
    has_fin = torch.zeros((bsz,), dtype=torch.bool, device=dev)

    for start in range(0, v_size, chunk):
        end = min(v_size, start + chunk)
        z_t = torch.matmul(h_last, lm_weight[start:end].transpose(0, 1)).to(torch.float64)
        if lm_bias is not None:
            z_t = z_t + lm_bias[start:end].to(torch.float64).unsqueeze(0)
        fin = torch.isfinite(z_t)
        z_safe = torch.where(fin, z_t, torch.full_like(z_t, float("-inf")))
        t_max = z_safe.amax(dim=-1)
        t_has_fin = fin.any(dim=-1)
        cols = torch.arange(start, end, dtype=torch.int64, device=dev).unsqueeze(0)
        cand_id = torch.where(fin & (z_safe == t_max.unsqueeze(-1)), cols, torch.full_like(cols, v_size)).amin(dim=-1)
        better = t_has_fin & ((~has_fin) | (t_max > best_val) | ((t_max == best_val) & (cand_id < best_id)))
        best_val = torch.where(better, t_max, best_val)
        best_id = torch.where(better, cand_id, best_id)
        has_fin = has_fin | t_has_fin

    return torch.where(has_fin, best_id, torch.zeros_like(best_id))


class StaticCUDAGraphDecoderV80:
    """Complete stateful single-token ``CUDAGraph`` decoder with cache-safe warmup & in-graph updates (B13/B24)."""

    def __init__(
        self,
        step_hidden_fn: Callable[[Tensor, Tensor], Tensor],
        lm_weight: Tensor,
        *,
        lm_bias: Tensor | None = None,
        vocab_chunk_size: int = 16384,
        use_cuda_graph: bool = True,
        snapshot_state_fn: Callable[[], Any] | None = None,
        restore_state_fn: Callable[[Any], None] | None = None,
    ) -> None:
        self.step_hidden_fn = step_hidden_fn
        self.lm_weight = lm_weight
        self.lm_bias = lm_bias
        self.vocab_chunk_size = int(vocab_chunk_size)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.snapshot_state_fn = snapshot_state_fn
        self.restore_state_fn = restore_state_fn
        self._graph_cache: dict[Any, dict[str, Any]] = {}

    def clear_cache(self) -> None:
        self._graph_cache.clear()

    def _can_capture_decode(self, dev: torch.device) -> bool:
        return (
            self.use_cuda_graph
            and dev.type == "cuda"
            and torch.cuda.is_available()
            and (not torch.cuda.is_current_stream_capturing())
        )

    @torch.no_grad()
    def decode_step(
        self,
        step_ids: Tensor,
        step_pos: Tensor,
        *,
        finished: Tensor,
        eos_id_tensor: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Execute one single-token decode step (stateful snapshot/restore protects warmup if captured)."""
        if step_ids.ndim != 2 or int(step_ids.shape[1]) != 1:
            raise ValueError(f"step_ids must have shape [B, 1], got {tuple(step_ids.shape)}")
        if step_pos.shape != step_ids.shape:
            raise ValueError(f"step_pos shape {tuple(step_pos.shape)} != step_ids shape {tuple(step_ids.shape)}")

        use_eos = eos_id_tensor is not None
        eos_in = eos_id_tensor if eos_id_tensor is not None else torch.full_like(step_ids.squeeze(1), -1)

        def _body(ids_in: Tensor, pos_in: Tensor, fin_in: Tensor, eos_arg: Tensor) -> tuple[Tensor, Tensor]:
            h_last = self.step_hidden_fn(ids_in, pos_in)
            nid = chunked_greedy_argmax_step_v80(
                h_last, self.lm_weight, lm_bias=self.lm_bias, vocab_chunk_size=self.vocab_chunk_size
            )
            if use_eos:
                nid = torch.where(fin_in, eos_arg, nid)
                nfin = fin_in | (nid == eos_arg)
            else:
                nfin = fin_in
            return nid, nfin

        if self._can_capture_decode(step_ids.device):
            key = (
                "static_decode_step_v80",
                tuple(step_ids.shape),
                use_eos,
                str(self.lm_weight.dtype),
                int(self.lm_weight.data_ptr()),
                0 if self.lm_bias is None else int(self.lm_bias.data_ptr()),
                self.vocab_chunk_size,
            )
            has_snap = self.snapshot_state_fn is not None and self.restore_state_fn is not None
            if key not in self._graph_cache and has_snap:
                snap = self.snapshot_state_fn()
                s_ids, s_pos = step_ids.clone(), step_pos.clone()
                s_fin, s_eos = finished.clone(), eos_in.clone()
                _body(s_ids, s_pos, s_fin, s_eos)
                self.restore_state_fn(snap)
                if step_ids.device.type == "cuda":
                    torch.cuda.synchronize(step_ids.device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    s_out_id, s_out_fin = _body(s_ids, s_pos, s_fin, s_eos)
                self.restore_state_fn(snap)
                self._graph_cache[key] = {
                    "graph": g, "inputs": (s_ids, s_pos, s_fin, s_eos), "outputs": (s_out_id, s_out_fin),
                }
            if key in self._graph_cache:
                ent = self._graph_cache[key]
                _validate_and_copy_static_bufs_v80(ent["inputs"], (step_ids, step_pos, finished, eos_in))
                ent["graph"].replay()
                return ent["outputs"][0].clone(), ent["outputs"][1].clone()
            return replay_or_capture_cuda_graph(self._graph_cache, key, _body, (step_ids, step_pos, finished, eos_in))
        return _body(step_ids, step_pos, finished, eos_in)

    @torch.no_grad()
    def generate(
        self,
        prompt_last_ids: Tensor,
        init_pos: Tensor,
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> Tensor:
        """Zero-sync fixed-budget greedy decode capturing full state advance & output scatter (B13/B24)."""
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        dev = prompt_last_ids.device
        bsz = int(prompt_last_ids.shape[0])
        n_steps = int(max_new_tokens)
        use_eos = eos_token_id is not None
        init_ids = prompt_last_ids.view(bsz, 1).to(dtype=torch.int64, device=dev).clone()
        init_pos_2d = init_pos.view(bsz, 1).to(dtype=torch.int64, device=dev).clone()
        eos_t = (
            torch.full((bsz,), int(eos_token_id), dtype=torch.int64, device=dev)
            if eos_token_id is not None
            else torch.full((bsz,), -1, dtype=torch.int64, device=dev)
        )

        if self._can_capture_decode(dev):
            s_ids = init_ids.clone()
            s_pos = init_pos_2d.clone()
            s_fin = torch.zeros((bsz,), dtype=torch.bool, device=dev)
            s_out = torch.zeros((bsz, n_steps), dtype=torch.int64, device=dev)
            s_slot = torch.zeros((1,), dtype=torch.int64, device=dev)

            def _full_step() -> None:
                h_last = self.step_hidden_fn(s_ids, s_pos)
                nid = chunked_greedy_argmax_step_v80(
                    h_last, self.lm_weight, lm_bias=self.lm_bias, vocab_chunk_size=self.vocab_chunk_size
                )
                if use_eos:
                    nid = torch.where(s_fin, eos_t, nid)
                    nfin = s_fin | (nid == eos_t)
                else:
                    nfin = s_fin
                s_out.scatter_(1, s_slot.view(1, 1).expand(bsz, 1).clamp(0, n_steps - 1), nid.unsqueeze(1))
                s_ids.copy_(nid.unsqueeze(1))
                s_pos.add_(1)
                s_fin.copy_(nfin)
                s_slot.add_(1)

            def _reset_local(snap_obj: Any) -> None:
                s_ids.copy_(init_ids)
                s_pos.copy_(init_pos_2d)
                s_fin.zero_()
                s_out.zero_()
                s_slot.zero_()
                if self.restore_state_fn is not None:
                    self.restore_state_fn(snap_obj)

            snap = self.snapshot_state_fn() if self.snapshot_state_fn is not None else None
            _full_step()  # Warmup (cache + buffers restored immediately after!)
            _reset_local(snap)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _full_step()
            _reset_local(snap)
            for _ in range(n_steps):
                graph.replay()
            return s_out

        cur_ids = init_ids
        cur_pos = init_pos_2d
        finished = torch.zeros((bsz,), dtype=torch.bool, device=dev)
        out = torch.empty((bsz, n_steps), dtype=torch.int64, device=dev)
        eos_opt = eos_t if use_eos else None
        for step_idx in range(n_steps):
            next_id, finished = self.decode_step(cur_ids, cur_pos, finished=finished, eos_id_tensor=eos_opt)
            out[:, step_idx] = next_id
            cur_ids.copy_(next_id.unsqueeze(1))
            cur_pos.add_(1)
        return out


def _can_capture_train_graph_v80(lm_weight: Tensor, use_cuda_graph: bool) -> bool:
    return (
        bool(use_cuda_graph)
        and lm_weight.device.type == "cuda"
        and torch.cuda.is_available()
        and (not torch.cuda.is_current_stream_capturing())
    )


def _grad_norm_sq_f64(params: Sequence[nn.Parameter], device: torch.device) -> Tensor:
    acc = torch.zeros((), dtype=torch.float64, device=device)
    for p in params:
        if p.grad is not None:
            acc = acc + (p.grad.detach().to(torch.float64) ** 2).sum()
    return acc


def _validate_and_copy_static_bufs_v80(
    static_bufs: tuple[Tensor, ...],
    src_bufs: tuple[Tensor, ...],
) -> None:
    """Transactionally validate shape/dtype/device of EVERY static buffer BEFORE copying (B14)."""
    if len(static_bufs) != len(src_bufs):
        raise ValueError(f"Static buffer arity mismatch: {len(static_bufs)} != {len(src_bufs)}")
    for idx, (dst, src) in enumerate(zip(static_bufs, src_bufs, strict=True)):
        if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
            raise ValueError(
                f"Static buffer[{idx}] mismatch: dst=({tuple(dst.shape)}, {dst.dtype}, {dst.device}) "
                f"vs src=({tuple(src.shape)}, {src.dtype}, {src.device})"
            )
    for dst, src in zip(static_bufs, src_bufs, strict=True):
        dst.copy_(src)


def train_skillpack_static_steps_v80(
    forward_hidden_fn: Callable[..., Tensor],
    adapters: Sequence[SkillPackSiteAdapterV80],
    lm_weight: Tensor,
    *,
    code_batches: Sequence[tuple[Tensor, ...]],
    prose_batches: Sequence[tuple[Tensor, ...]],
    n_steps: int = 48,
    eval_checkpoints: Sequence[int] = (0, 12, 24, 48),
    lr: float = 2e-4,
    prose_weight: float = 1.0,
    objective: str = "native_ce",
    bucket_map: Tensor | None = None,
    donor_byte_probs_batches: Sequence[Tensor] | None = None,
    gkd_beta: float = 0.5,
    lm_bias: Tensor | None = None,
    vocab_chunk_size: int = 16384,
    use_cuda_graph: bool = True,
    owner_model: nn.Module | None = None,
    poll_stop_fn: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Fixed-schedule static-batch SkillPack trainer with recomputing losses & transactional CUDAGraph."""
    if not adapters:
        raise ValueError("adapters must be non-empty")
    if not code_batches or not prose_batches:
        raise ValueError("code_batches and prose_batches must be non-empty")
    if objective not in ("native_ce", "byte_jsd", "byte_rev_kl", "byte_fwd_kl"):
        raise ValueError(f"Unsupported training objective: {objective!r}")
    if objective != "native_ce" and (bucket_map is None or donor_byte_probs_batches is None):
        raise ValueError(f"objective={objective!r} requires bucket_map and donor_byte_probs_batches")
    if owner_model is not None:
        from chord_v80.skill_discovery.synthetic_models import assert_only_adapters_trainable_v80

        assert_only_adapters_trainable_v80(owner_model, adapters)

    sig_params = inspect.signature(forward_hidden_fn).parameters
    has_attn_kw = "attention_mask" in sig_params
    has_pos_attn = (not has_attn_kw) and (len(sig_params) >= 2)
    params = [p for ad in adapters for p in (ad.factor_a, ad.factor_b)]
    on_real_cuda = _can_capture_train_graph_v80(lm_weight, use_cuda_graph)
    opt = torch.optim.AdamW(
        params, lr=float(lr), weight_decay=0.0, capturable=(on_real_cuda and lm_weight.device.type == "cuda")
    )
    ckpt_set = set(int(c) for c in eval_checkpoints)
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _call_fwd(ids: Tensor, attn: Tensor) -> Tensor:
        if has_attn_kw:
            return forward_hidden_fn(ids, attention_mask=attn)
        return forward_hidden_fn(ids, attn) if has_pos_attn else forward_hidden_fn(ids)

    def _loss_on_tensors(
        c_ids: Tensor,
        c_tgt: Tensor,
        c_msk: Tensor,
        c_attn: Tensor,
        p_ids: Tensor,
        p_ref_h: Tensor,
        p_msk: Tensor,
        p_don: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        h_code = _call_fwd(c_ids, c_attn)
        h_flat = h_code.reshape(-1, int(h_code.shape[-1]))
        msk_flat = c_msk.reshape(-1)
        if objective == "native_ce":
            code_loss = chunked_completion_ce_loss_v80(
                h_flat, c_tgt.reshape(-1), msk_flat, lm_weight, lm_bias=lm_bias, vocab_chunk_size=vocab_chunk_size
            )
        else:
            if bucket_map is None or p_don is None:
                raise RuntimeError("byte-level GKD objective requires bucket_map and donor_byte_probs")
            code_loss = chunked_masked_byte_gkd_loss_v80(
                h_flat, p_don, msk_flat, lm_weight, bucket_map,
                lm_bias=lm_bias, beta=gkd_beta, objective=objective, vocab_chunk_size=vocab_chunk_size,
            )

        h_prose = _call_fwd(p_ids, (p_msk > 0.0).to(dtype=torch.int64))
        pm64 = p_msk.to(device=h_prose.device, dtype=torch.float64).clamp_min(0.0).unsqueeze(-1)
        diff_sq = ((h_prose.to(torch.float64) - p_ref_h.to(torch.float64)) ** 2) * pm64
        pm_sum = pm64.sum() * float(h_prose.shape[-1])
        prose_drift = torch.where(pm_sum > 0.0, diff_sq.sum() / pm_sum.clamp_min(1.0), torch.zeros_like(pm_sum))
        return code_loss + float(prose_weight) * prose_drift, code_loss, prose_drift

    def _batch_tuple(step_idx: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        cb = code_batches[step_idx % len(code_batches)]
        c_ids, c_tgt, c_msk = cb[0], cb[1], cb[2]
        c_attn = cb[3] if len(cb) >= 4 else torch.ones(c_ids.shape, dtype=torch.int64, device=c_ids.device)
        pb = prose_batches[step_idx % len(prose_batches)]
        p_ids, p_ref_h = pb[0], pb[1]
        p_msk = pb[2] if len(pb) >= 3 else torch.ones(p_ids.shape, dtype=torch.float32, device=p_ids.device)
        p_don = (
            donor_byte_probs_batches[step_idx % len(donor_byte_probs_batches)]
            if donor_byte_probs_batches is not None
            else None
        )
        return c_ids, c_tgt, c_msk, c_attn, p_ids, p_ref_h, p_msk, p_don

    def _record_ckpt(step_idx: int, grad_norm: float) -> None:
        with torch.no_grad():
            tot_l, code_l, prose_l = _loss_on_tensors(*_batch_tuple(0))
            eff_ranks = [float(ad.effective_rank_f64().item()) for ad in adapters]
            history.append(
                {
                    "step": int(step_idx),
                    "total_loss": float(tot_l.item()),
                    "code_loss": float(code_l.item()),
                    "prose_hidden_mse": float(prose_l.item()),
                    "grad_norm": float(grad_norm),
                    "mean_effective_rank": sum(eff_ranks) / float(len(eff_ranks)),
                    "elapsed_sec": float(time.perf_counter() - t0),
                }
            )

    if 0 in ckpt_set:
        _record_ckpt(0, 0.0)

    cuda_graph_captured = False
    static_graph: Any = None
    static_bufs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None] | None = None
    static_g_sq: Tensor | None = None

    def _run_step_on_bufs(
        bufs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor | None]
    ) -> Tensor:
        opt.zero_grad(set_to_none=False)
        tot_s, _, _ = _loss_on_tensors(*bufs)
        tot_s.backward()
        g_sq_s = _grad_norm_sq_f64(params, lm_weight.device)
        opt.step()
        return g_sq_s

    for step in range(1, int(n_steps) + 1):
        if poll_stop_fn is not None:
            poll_stop_fn(step)
        b_cur = _batch_tuple(step - 1)
        if on_real_cuda:
            if not cuda_graph_captured:
                static_bufs = (
                    b_cur[0].clone(), b_cur[1].clone(), b_cur[2].clone(), b_cur[3].clone(),
                    b_cur[4].clone(), b_cur[5].clone(), b_cur[6].clone(),
                    None if b_cur[7] is None else b_cur[7].clone(),
                )
                g_sq_w = _run_step_on_bufs(static_bufs)
                if step in ckpt_set:
                    _record_ckpt(step, float(torch.sqrt(g_sq_w.clamp_min(0.0)).item()))
                if int(n_steps) > step:
                    if lm_weight.device.type == "cuda":
                        torch.cuda.synchronize(lm_weight.device)
                    static_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(static_graph):
                        static_g_sq = _run_step_on_bufs(static_bufs)
                    cuda_graph_captured = True
                continue
            if static_bufs is not None and static_graph is not None and static_g_sq is not None:
                dst_t = static_bufs[:7] + ((static_bufs[7],) if static_bufs[7] is not None else ())
                src_t = b_cur[:7] + ((b_cur[7],) if b_cur[7] is not None else ())
                _validate_and_copy_static_bufs_v80(dst_t, src_t)
                static_graph.replay()
                if step in ckpt_set:
                    _record_ckpt(step, float(torch.sqrt(static_g_sq.clamp_min(0.0)).item()))
                continue

        g_sq = float(_run_step_on_bufs(b_cur).item())
        if step in ckpt_set:
            _record_ckpt(step, g_sq**0.5)

    if owner_model is not None:
        from chord_v80.skill_discovery.synthetic_models import assert_only_adapters_trainable_v80

        assert_only_adapters_trainable_v80(owner_model, adapters)

    return {
        "objective": objective,
        "n_steps": int(n_steps),
        "cuda_graph_captured": bool(cuda_graph_captured),
        "wall_sec": float(time.perf_counter() - t0),
        "checkpoints": history,
    }


@torch.no_grad()
def measure_tangent_linearity_and_barrier_v80(
    eval_fn: Callable[[], tuple[Tensor, Tensor]],
    adapters: Sequence[SkillPackSiteAdapterV80],
    *,
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    fd_eps: float = 1e-4,
    denom_eps: float = 1e-12,
) -> dict[str, Any]:
    """Measure tangent-linearity error ``E_tangent(a)`` & barrier ``B`` (BF16-safe ``fd_eps``, N05)."""
    if not adapters:
        raise ValueError("adapters must be non-empty")
    orig_alphas = [float(ad.alpha) for ad in adapters]
    is_low_prec = any(ad.factor_a.dtype in (torch.bfloat16, torch.float16) for ad in adapters)

    def _set_alpha(a_val: float) -> None:
        for ad, orig in zip(adapters, orig_alphas, strict=True):
            ad.alpha = float(a_val) * orig

    try:
        _set_alpha(0.0)
        f0, l0_t = eval_fn()
        f0_64 = f0.detach().to(torch.float64)
        l0 = float(l0_t.detach().to(torch.float64).item())

        # N05: adaptive low-precision step avoids BF16/FP16 ULP underflow (e.g. 1 + 0.125*a)
        eff_eps = float(fd_eps)
        if is_low_prec:
            base_rms = float(torch.sqrt((f0_64 * f0_64).mean().clamp_min(0.0)).item())
            ulp_floor = 2.0 * (2.0**-7) * max(base_rms, 1e-6)
            j_delta = torch.zeros_like(f0_64)
            for cand_eps in (max(float(fd_eps), 1e-2), 0.0625, 0.125, 0.25):
                _set_alpha(cand_eps)
                f_c, _ = eval_fn()
                diff_c = f_c.detach().to(torch.float64) - f0_64
                eff_eps = float(cand_eps)
                j_delta = diff_c / eff_eps
                sig_rms = float(torch.sqrt((diff_c * diff_c).mean().clamp_min(0.0)).item())
                if sig_rms >= ulp_floor:
                    break
        else:
            _set_alpha(eff_eps)
            f_eps, _ = eval_fn()
            j_delta = (f_eps.detach().to(torch.float64) - f0_64) / eff_eps

        _set_alpha(1.0)
        _, l1_t = eval_fn()
        l1 = float(l1_t.detach().to(torch.float64).item())

        points: list[dict[str, float]] = []
        max_barrier = float("-inf")
        max_tan_err = 0.0
        for a_val in alphas:
            a_f = float(a_val)
            _set_alpha(a_f)
            fa, la_t = eval_fn()
            fa_64 = fa.detach().to(torch.float64)
            la = float(la_t.detach().to(torch.float64).item())
            diff = fa_64 - f0_64
            num = float(torch.sqrt(((diff - a_f * j_delta) ** 2).sum().clamp_min(0.0)).item())
            den = float(torch.sqrt((diff * diff).sum().clamp_min(0.0)).item()) + float(denom_eps)
            e_tan = num / den if a_f > 0.0 else 0.0
            barrier_a = la - ((1.0 - a_f) * l0 + a_f * l1)
            max_barrier = max(max_barrier, barrier_a)
            max_tan_err = max(max_tan_err, e_tan)
            points.append({"alpha": a_f, "loss": la, "e_tangent_fd": e_tan, "barrier_at_alpha": barrier_a})
        return {
            "loss_at_0": l0, "loss_at_1": l1, "fd_eps_used": eff_eps,
            "max_tangent_error_fd": max_tan_err, "interpolation_barrier": max_barrier, "points": points,
        }
    finally:
        for ad, orig in zip(adapters, orig_alphas, strict=True):
            ad.alpha = orig
