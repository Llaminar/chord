# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Low-Rank + Sparse Correction Vocabulary module (`E ≈ U V^T + S`, Lean Module #46 `VAS03`)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from chord_v80.vocab_allocation.ledgers import (
    _check_int,
    lrs_csr_bytes_v80,
    lrs_hybrid_bytes_v80,
)
from chord_v80.vocab_allocation.triton_lrs_kernels import (
    _validate_csr_buffers_v80,
    can_use_triton_lrs_v80,
    triton_lrs_embed_lookup_v80,
    triton_lrs_lmhead_tile_v80,
)

_VALID_LRS_MODES = frozenset({"csr", "hybrid", "exact"})


def _storage_dtype_bytes(dt: torch.dtype) -> int:
    if dt in (torch.bfloat16, torch.float16):
        return 2
    if dt == torch.float32:
        return 4
    if dt == torch.float64:
        return 8
    raise ValueError(f"Unsupported LRS floating dtype: {dt}")


def _col_dtype_bytes(dt: torch.dtype) -> int:
    if dt == torch.uint16:
        return 2
    if dt == torch.int32:
        return 4
    if dt == torch.int64:
        return 8
    raise ValueError(f"Unsupported LRS col_idx dtype: {dt}")


def _req_buf(buf: Tensor | None, name: str) -> Tensor:
    if buf is None:
        raise RuntimeError(f"Required LRS buffer `{name}` is missing")
    return buf


class LowRankSparseVocabV80(nn.Module):
    """Deployed Low-Rank + Sparse Correction vocabulary (`VAS03`: CSR, Hybrid, or Exact full).

    Physical hybrid storage registers ONLY ``inv_perm`` (``4V`` bytes — matching Lean ``lrsHybridBytes``
    bit-for-bit with zero duplicate permutation buffer overrun!).
    """

    def __init__(
        self,
        *,
        mode: str,
        vocab_size: int,
        hidden_size: int,
        rank: int,
        k_nnz: int,
        head_exact: int = 0,
        u_mat: Tensor | None = None,
        vt_mat: Tensor | None = None,
        row_ptr: Tensor | None = None,
        col_idx: Tensor | None = None,
        vals: Tensor | None = None,
        head_weight: Tensor | None = None,
        inv_perm: Tensor | None = None,
        exact_weight: Tensor | None = None,
        bias: Tensor | None = None,
        max_row_nnz: int | None = None,
    ) -> None:
        super().__init__()
        if mode not in _VALID_LRS_MODES:
            raise ValueError(f"mode must be one of {sorted(_VALID_LRS_MODES)}, got {mode!r}")
        v_sz = _check_int(vocab_size, "vocab_size", min_val=1)
        d_h = _check_int(hidden_size, "hidden_size", min_val=1)
        r_d = _check_int(rank, "rank", min_val=0, max_val=d_h)
        k_n = _check_int(k_nnz, "k_nnz", min_val=0)
        h_ex = _check_int(head_exact, "head_exact", min_val=0, max_val=v_sz)

        self.mode = mode
        self.vocab_size = v_sz
        self.hidden_size = d_h
        self.rank = r_d
        self.k_nnz = k_n
        self.head_exact = h_ex
        self.tail_size = v_sz if mode == "csr" else (v_sz - h_ex if mode == "hybrid" else 0)
        self.max_row_nnz = (
            min(k_n, d_h) if max_row_nnz is None else _check_int(max_row_nnz, "max_row_nnz", min_val=0, max_val=d_h)
        )

        if mode == "exact":
            if exact_weight is None or tuple(exact_weight.shape) != (v_sz, d_h):
                raise ValueError(f"exact mode requires exact_weight of shape {(v_sz, d_h)}")
            self.register_buffer("exact_weight", exact_weight.detach().contiguous())
            self.register_buffer("u_mat", None)
            self.register_buffer("vt_mat", None)
            self.register_buffer("row_ptr", None)
            self.register_buffer("col_idx", None)
            self.register_buffer("vals", None)
            self.register_buffer("head_weight", None)
            self.register_buffer("inv_perm", None)
        else:
            if u_mat is None or vt_mat is None or row_ptr is None or col_idx is None or vals is None:
                raise ValueError(f"{mode} mode requires u_mat, vt_mat, row_ptr, col_idx, vals")
            if tuple(u_mat.shape) != (self.tail_size, r_d) or tuple(vt_mat.shape) != (r_d, d_h):
                raise ValueError(
                    f"u_mat/vt_mat shape mismatch: got {tuple(u_mat.shape)}/{tuple(vt_mat.shape)}, "
                    f"expected {(self.tail_size, r_d)}/{(r_d, d_h)}"
                )
            if tuple(row_ptr.shape) != (self.tail_size + 1,):
                raise ValueError(f"row_ptr must have shape {(self.tail_size + 1,)}, got {tuple(row_ptr.shape)}")
            if tuple(col_idx.shape) != (k_n,) or tuple(vals.shape) != (k_n,):
                raise ValueError(f"col_idx/vals must have shape {(k_n,)}")
            _validate_csr_buffers_v80(
                row_ptr, col_idx, vals,
                expected_dt=u_mat.dtype, expected_dev=u_mat.device,
                min_row_ptr_len=self.tail_size + 1, d_dim=d_h, exact_row_ptr_len=self.tail_size + 1,
                check_monotonic=True,
            )
            self.register_buffer("exact_weight", None)
            self.register_buffer("u_mat", u_mat.detach().contiguous())
            self.register_buffer("vt_mat", vt_mat.detach().contiguous())
            self.register_buffer("row_ptr", row_ptr.detach().contiguous())
            self.register_buffer("col_idx", col_idx.detach().contiguous())
            self.register_buffer("vals", vals.detach().contiguous())
            if mode == "hybrid":
                if head_weight is None or inv_perm is None:
                    raise ValueError("hybrid mode requires head_weight and inv_perm")
                if tuple(head_weight.shape) != (h_ex, d_h) or tuple(inv_perm.shape) != (v_sz,):
                    raise ValueError("hybrid head_weight/inv_perm shape mismatch")
                self.register_buffer("head_weight", head_weight.detach().contiguous())
                self.register_buffer("inv_perm", inv_perm.detach().to(torch.int32).contiguous())
            else:
                self.register_buffer("head_weight", None)
                self.register_buffer("inv_perm", None)

        if bias is not None:
            if tuple(bias.shape) != (v_sz,):
                raise ValueError(f"bias must have shape {(v_sz,)}, got {tuple(bias.shape)}")
            self.register_buffer("bias", bias.detach().contiguous())
        else:
            self.register_buffer("bias", None)

    def _accum_dtype(self) -> torch.dtype:
        w = self.exact_weight if self.mode == "exact" else self.u_mat
        return torch.float64 if (w is not None and w.dtype == torch.float64) else torch.float32

    def deployed_bytes_exact(self) -> int:
        """Exact physical deployed byte footprint matching Lean Module #46 + optional bias."""
        bias_bytes = 0 if self.bias is None else _storage_dtype_bytes(self.bias.dtype) * self.vocab_size
        if self.mode == "exact":
            ew = _req_buf(self.exact_weight, "exact_weight")
            return _storage_dtype_bytes(ew.dtype) * self.vocab_size * self.hidden_size + bias_bytes
        u = _req_buf(self.u_mat, "u_mat")
        ci = _req_buf(self.col_idx, "col_idx")
        rp = _req_buf(self.row_ptr, "row_ptr")
        vb = _storage_dtype_bytes(u.dtype)
        cb = _col_dtype_bytes(ci.dtype)
        rb = 4 if rp.dtype == torch.int32 else 8
        if self.mode == "csr":
            base = lrs_csr_bytes_v80(
                self.vocab_size, self.hidden_size, self.rank, self.k_nnz,
                val_bytes=vb, col_idx_bytes=cb, row_ptr_bytes=rb,
            )
        else:
            base = lrs_hybrid_bytes_v80(
                self.vocab_size, self.hidden_size, self.head_exact, self.rank, self.k_nnz,
                val_bytes=vb, col_idx_bytes=cb, row_ptr_bytes=rb, perm_bytes=4,
            )
        return base + bias_bytes

    def compute_perm_from_inv_perm(self) -> Tensor:
        """Reconstruct ``perm`` (permuted_pos -> orig_vocab_id) lazily on device without persistent storage."""
        inv_p = _req_buf(self.inv_perm, "inv_perm")
        return torch.argsort(inv_p.to(torch.int64), descending=False, stable=True)

    def _embed_tail_rows(self, tail_ids: Tensor, *, use_cuda_graph: bool = True) -> Tensor:
        """Compute ``U[tail_ids] @ V^T + S_csr[tail_ids]`` for 1D ``tail_ids`` in ``[0, tail_size)``."""
        u = _req_buf(self.u_mat, "u_mat")
        vt = _req_buf(self.vt_mat, "vt_mat")
        rp = _req_buf(self.row_ptr, "row_ptr")
        ci = _req_buf(self.col_idx, "col_idx")
        va = _req_buf(self.vals, "vals")
        if tail_ids.numel() == 0:
            return torch.empty((0, self.hidden_size), device=u.device, dtype=u.dtype)
        if self.rank > 0 and can_use_triton_lrs_v80(u):
            return triton_lrs_embed_lookup_v80(
                tail_ids, u, vt, rp, ci, va, use_cuda_graph=use_cuda_graph, validate_csr=False
            )

        n_tok = int(tail_ids.size(0))
        dev = u.device
        acc_dt = self._accum_dtype()
        out_acc = (
            torch.matmul(u.index_select(0, tail_ids).to(acc_dt), vt.to(acc_dt))
            if self.rank > 0
            else torch.zeros((n_tok, self.hidden_size), device=dev, dtype=acc_dt)
        )
        if self.k_nnz > 0 and self.max_row_nnz > 0:
            r_start = rp.index_select(0, tail_ids).to(torch.int64)
            r_end = rp.index_select(0, tail_ids + 1).to(torch.int64)
            step = 64
            for off0 in range(0, self.max_row_nnz, step):
                w = min(step, self.max_row_nnz - off0)
                offs = torch.arange(off0, off0 + w, device=dev, dtype=torch.int64)
                pos = r_start.unsqueeze(1) + offs.unsqueeze(0)
                valid = pos < r_end.unsqueeze(1)
                safe_pos = torch.where(valid, pos, torch.zeros_like(pos)).reshape(-1)
                cols = ci.index_select(0, safe_pos).to(torch.int64).reshape(n_tok, w)
                v_add = torch.where(
                    valid,
                    va.index_select(0, safe_pos).to(acc_dt).reshape(n_tok, w),
                    torch.zeros((n_tok, w), device=dev, dtype=acc_dt),
                )
                out_acc.scatter_add_(1, cols, v_add)
        return out_acc.to(dtype=u.dtype)

    @torch.no_grad()
    def embed_lookup(self, input_ids: Tensor, *, use_cuda_graph: bool = True) -> Tensor:
        """Pure-GPU embedding lookup supporting arbitrary ``input_ids`` shape ``[*] -> [*, D]``."""
        orig_shape = tuple(input_ids.shape)
        flat_ids = input_ids.reshape(-1).to(dtype=torch.int64)
        if self.mode == "exact":
            ew = _req_buf(self.exact_weight, "exact_weight")
            return ew.index_select(0, flat_ids).reshape(*orig_shape, self.hidden_size)
        if self.mode == "csr":
            return self._embed_tail_rows(flat_ids, use_cuda_graph=use_cuda_graph).reshape(*orig_shape, self.hidden_size)

        hw = _req_buf(self.head_weight, "head_weight")
        inv_p = _req_buf(self.inv_perm, "inv_perm")
        u = _req_buf(self.u_mat, "u_mat")
        p_ids = inv_p.index_select(0, flat_ids).to(torch.int64)
        is_head = p_ids < self.head_exact
        if self.head_exact > 0:
            head_idx = torch.where(is_head, p_ids, torch.zeros_like(p_ids))
            head_out = hw.index_select(0, head_idx)
        else:
            head_out = torch.zeros((int(flat_ids.size(0)), self.hidden_size), device=u.device, dtype=u.dtype)
        if self.tail_size > 0:
            tail_idx = torch.where(is_head, torch.zeros_like(p_ids), p_ids - self.head_exact)
            tail_out = self._embed_tail_rows(tail_idx, use_cuda_graph=use_cuda_graph)
        else:
            tail_out = torch.zeros_like(head_out)
        out = torch.where(is_head.unsqueeze(-1), head_out, tail_out)
        return out.reshape(*orig_shape, self.hidden_size)

    def _lmhead_tail_indexed(self, h_in: Tensor, z_proj: Tensor, tail_rows: Tensor) -> Tensor:
        """Unified ``Z @ U[rows]^T + H @ S[rows]^T`` arithmetic for arbitrary tail row indices (matches tiled path)."""
        u = _req_buf(self.u_mat, "u_mat")
        rp = _req_buf(self.row_ptr, "row_ptr")
        ci = _req_buf(self.col_idx, "col_idx")
        va = _req_buf(self.vals, "vals")
        v_tile = int(tail_rows.size(0))
        m_tok = int(h_in.size(0))
        dev = h_in.device
        acc_dt = self._accum_dtype()
        u_sel = u.index_select(0, tail_rows)
        logits = (
            torch.matmul(z_proj.to(u_sel.dtype), u_sel.t()).to(acc_dt)
            if self.rank > 0
            else torch.zeros((m_tok, v_tile), device=dev, dtype=acc_dt)
        )
        if self.k_nnz > 0 and self.max_row_nnz > 0:
            h_acc = h_in.to(acc_dt)
            r_start = rp.index_select(0, tail_rows).to(torch.int64)
            r_end = rp.index_select(0, tail_rows + 1).to(torch.int64)
            step = 32
            for off0 in range(0, self.max_row_nnz, step):
                w = min(step, self.max_row_nnz - off0)
                offs = torch.arange(off0, off0 + w, device=dev, dtype=torch.int64)
                pos = r_start.unsqueeze(1) + offs.unsqueeze(0)
                valid = pos < r_end.unsqueeze(1)
                safe_pos = torch.where(valid, pos, torch.zeros_like(pos)).reshape(-1)
                cols = ci.index_select(0, safe_pos).to(torch.int64)
                v_w = torch.where(
                    valid,
                    va.index_select(0, safe_pos).to(acc_dt).reshape(v_tile, w),
                    torch.zeros((v_tile, w), device=dev, dtype=acc_dt),
                )
                v_sub = 256
                for sv0 in range(0, v_tile, v_sub):
                    sv1 = min(v_tile, sv0 + v_sub)
                    c_sub = cols[sv0 * w : sv1 * w]
                    h_g = h_acc.index_select(1, c_sub).reshape(m_tok, sv1 - sv0, w)
                    logits[:, sv0:sv1] = logits[:, sv0:sv1] + (h_g * v_w[sv0:sv1].unsqueeze(0)).sum(dim=-1)
        return logits

    def _lmhead_tail_tile(
        self,
        h_in: Tensor,
        z_proj: Tensor,
        t0: int,
        t1: int,
        *,
        h_t_cache: Tensor | None = None,
        use_cuda_graph: bool = True,
    ) -> Tensor:
        """Compute logits ``[M, t1 - t0]`` for contiguous tail rows ``[t0, t1)``."""
        u = _req_buf(self.u_mat, "u_mat")
        rp = _req_buf(self.row_ptr, "row_ptr")
        ci = _req_buf(self.col_idx, "col_idx")
        va = _req_buf(self.vals, "vals")
        u_tile = u[t0:t1]
        if self.rank > 0 and can_use_triton_lrs_v80(u_tile) and h_in.dtype == u_tile.dtype:
            return triton_lrs_lmhead_tile_v80(
                h_in, z_proj, u_tile, rp, ci, va,
                v_row_offset=t0, h_t_cache=h_t_cache, use_cuda_graph=use_cuda_graph, validate_csr=False,
            )
        tile_rows = torch.arange(t0, t1, device=h_in.device, dtype=torch.int64)
        return self._lmhead_tail_indexed(h_in, z_proj, tile_rows)

    @torch.no_grad()
    def precompute_z_proj(self, h_in: Tensor) -> Tensor | None:
        """Precompute ``Z = H @ V`` once per batch before tiling over ``V``."""
        if self.mode == "exact" or self.rank == 0 or self.vt_mat is None:
            return None
        return torch.matmul(h_in.to(self.vt_mat.dtype), self.vt_mat.t()).contiguous()

    @torch.no_grad()
    def precompute_h_t(self, h_in: Tensor) -> Tensor:
        """Pre-transpose ``H_T = H^T`` (``[D, M]`` contiguous) once per batch for coalesced CSR LM-head loads."""
        w = self.exact_weight if self.mode == "exact" else self.u_mat
        dt = h_in.dtype if w is None else w.dtype
        return h_in.to(dt).t().contiguous()

    @torch.no_grad()
    def lm_head_logits_tile(
        self,
        h_in: Tensor,
        v_start: int,
        v_end: int,
        *,
        z_proj_cache: Tensor | None = None,
        h_t_cache: Tensor | None = None,
        use_cuda_graph: bool = True,
    ) -> Tensor:
        """Compute logits ``[M, v_end - v_start]`` in original vocabulary order (FP64 if FP64 weights, else FP32)."""
        v0 = _check_int(v_start, "v_start", min_val=0, max_val=self.vocab_size)
        v1 = _check_int(v_end, "v_end", min_val=v0, max_val=self.vocab_size)
        if h_in.ndim != 2 or int(h_in.size(1)) != self.hidden_size:
            raise ValueError(f"h_in must have shape [M, {self.hidden_size}], got {tuple(h_in.shape)}")
        m_tok = int(h_in.size(0))
        dev = h_in.device
        acc_dt = self._accum_dtype()
        if v1 == v0 or m_tok == 0:
            return torch.empty((m_tok, v1 - v0), device=dev, dtype=acc_dt)

        if self.mode == "exact":
            ew = _req_buf(self.exact_weight, "exact_weight")
            logits = torch.matmul(h_in.to(ew.dtype), ew[v0:v1].t()).to(acc_dt)
        elif self.mode == "csr":
            u = _req_buf(self.u_mat, "u_mat")
            vt = _req_buf(self.vt_mat, "vt_mat")
            h_w = h_in.to(u.dtype)
            z_p = z_proj_cache if z_proj_cache is not None else torch.matmul(h_w, vt.t())
            logits = self._lmhead_tail_tile(h_w, z_p, v0, v1, h_t_cache=h_t_cache, use_cuda_graph=use_cuda_graph)
        else:
            hw = _req_buf(self.head_weight, "head_weight")
            inv_p = _req_buf(self.inv_perm, "inv_perm")
            u = _req_buf(self.u_mat, "u_mat")
            vt = _req_buf(self.vt_mat, "vt_mat")
            h_w = h_in.to(u.dtype)
            p_slice = inv_p[v0:v1].to(torch.int64)
            is_head = p_slice < self.head_exact
            head_idx = torch.where(is_head, p_slice, torch.zeros_like(p_slice))
            head_l = (
                torch.matmul(h_w, hw.index_select(0, head_idx).t()).to(acc_dt)
                if self.head_exact > 0
                else torch.zeros((m_tok, v1 - v0), device=dev, dtype=acc_dt)
            )
            tail_idx = torch.where(is_head, torch.zeros_like(p_slice), p_slice - self.head_exact)
            if self.tail_size > 0:
                z_p = z_proj_cache if z_proj_cache is not None else torch.matmul(h_w, vt.t())
                tail_l = self._lmhead_tail_indexed(h_w, z_p, tail_idx)
            else:
                tail_l = torch.zeros_like(head_l)
            logits = torch.where(is_head.unsqueeze(0), head_l, tail_l)

        if self.bias is not None:
            logits = logits + self.bias[v0:v1].to(acc_dt).unsqueeze(0)
        return logits

    @torch.no_grad()
    def lm_head_logits_permuted_tile(
        self,
        h_in: Tensor,
        p_start: int,
        p_end: int,
        *,
        z_proj_cache: Tensor | None = None,
        h_t_cache: Tensor | None = None,
        perm_cache: Tensor | None = None,
        use_cuda_graph: bool = True,
    ) -> Tensor:
        """Unified contiguous permuted-order LM-head tile (Triton TC+CSR+CUDAGraph for BOTH eval & timing)."""
        if self.mode != "hybrid":
            return self.lm_head_logits_tile(
                h_in, p_start, p_end, z_proj_cache=z_proj_cache, h_t_cache=h_t_cache, use_cuda_graph=use_cuda_graph
            )
        p0 = _check_int(p_start, "p_start", min_val=0, max_val=self.vocab_size)
        p1 = _check_int(p_end, "p_end", min_val=p0, max_val=self.vocab_size)
        m_tok = int(h_in.size(0))
        acc_dt = self._accum_dtype()
        if p1 == p0 or m_tok == 0:
            return torch.empty((m_tok, p1 - p0), device=h_in.device, dtype=acc_dt)
        hw = _req_buf(self.head_weight, "head_weight")
        u = _req_buf(self.u_mat, "u_mat")
        vt = _req_buf(self.vt_mat, "vt_mat")
        h_w = h_in.to(u.dtype)
        parts: list[Tensor] = []
        if p0 < self.head_exact:
            he = min(p1, self.head_exact)
            parts.append(torch.matmul(h_w, hw[p0:he].t()).to(acc_dt))
        if p1 > self.head_exact:
            ts = max(0, p0 - self.head_exact)
            te = p1 - self.head_exact
            z_p = z_proj_cache if z_proj_cache is not None else torch.matmul(h_w, vt.t())
            parts.append(
                self._lmhead_tail_tile(h_w, z_p, ts, te, h_t_cache=h_t_cache, use_cuda_graph=use_cuda_graph)
            )
        out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        if self.bias is not None:
            perm = perm_cache if perm_cache is not None else self.compute_perm_from_inv_perm()
            orig_ids = perm[p0:p1].to(torch.int64)
            out = out + self.bias.index_select(0, orig_ids).to(acc_dt).unsqueeze(0)
        return out
