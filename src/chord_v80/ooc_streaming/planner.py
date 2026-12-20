# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Hardware/model profiles, live Linux resource discovery, and exact finite-grid tile planner."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch

from chord_v80.ooc_streaming.ledger import (
    COLAB_DISK_CAP_BYTES,
    COLAB_RAM_CAP_BYTES,
    CUDA_RUNTIME_OVERHEAD_BYTES,
    GPU_SOLVER_BASE_BYTES,
    HOST_OS_OVERHEAD_BYTES,
    L4_GPU_CAP_BYTES,
    _is_fake_mode_active,
    _validate_bool,
    _validate_float,
    _validate_int,
    arena_bytes,
    cache_aware_reads,
    five_machine_schedule_exact,
    frame_bytes,
    page_align_bytes,
    spill_beats_re_stream,
)


@dataclass(frozen=True)
class HardwareProfileV80:
    vram_cap_bytes: int
    ram_cap_bytes: int
    disk_cap_bytes: int
    ssd_read_bps: float = 3.0e9
    ssd_write_bps: float = 2.0e9
    pcie_h2d_bps: float = 16.0e9
    pcie_d2h_bps: float = 16.0e9
    gpu_bf16_flops: float = 121.0e12
    host_os_overhead_bytes: int = HOST_OS_OVERHEAD_BYTES
    cuda_runtime_overhead_bytes: int = CUDA_RUNTIME_OVERHEAD_BYTES
    gpu_solver_base_bytes: int = GPU_SOLVER_BASE_BYTES

    def validate(self) -> None:
        _validate_int(self.vram_cap_bytes, "vram_cap_bytes", min_val=4096)
        _validate_int(self.ram_cap_bytes, "ram_cap_bytes", min_val=4096)
        _validate_int(self.disk_cap_bytes, "disk_cap_bytes", min_val=4096)
        _validate_float(self.ssd_read_bps, "ssd_read_bps", min_val=0.0, strict_min=True)
        _validate_float(self.ssd_write_bps, "ssd_write_bps", min_val=0.0, strict_min=True)
        _validate_float(self.pcie_h2d_bps, "pcie_h2d_bps", min_val=0.0, strict_min=True)
        _validate_float(self.pcie_d2h_bps, "pcie_d2h_bps", min_val=0.0, strict_min=True)
        _validate_float(self.gpu_bf16_flops, "gpu_bf16_flops", min_val=0.0, strict_min=True)
        _validate_int(self.host_os_overhead_bytes, "host_os_overhead_bytes", min_val=0)
        _validate_int(self.cuda_runtime_overhead_bytes, "cuda_runtime_overhead_bytes", min_val=0)
        _validate_int(self.gpu_solver_base_bytes, "gpu_solver_base_bytes", min_val=0)


@dataclass(frozen=True)
class ModelProfileV80:
    num_layers: int
    hidden_dim: int
    ffn_dim: int
    vocab_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    num_experts: int = 0
    moe_topk: int = 0
    expert_ffn_dim: int = 0
    rails: int = 1
    weight_elem_bytes: int = 2
    act_elem_bytes: int = 2
    out_elem_bytes: int = 0
    total_w_in_bytes: int = 0

    def effective_out_elem_bytes(self) -> int:
        return self.out_elem_bytes if self.out_elem_bytes > 0 else self.weight_elem_bytes

    def max_slot_elem_bytes(self) -> int:
        return max(self.weight_elem_bytes, self.effective_out_elem_bytes())

    def validate(self) -> None:
        _validate_int(self.num_layers, "num_layers", min_val=1)
        _validate_int(self.hidden_dim, "hidden_dim", min_val=1)
        _validate_int(self.ffn_dim, "ffn_dim", min_val=1)
        _validate_int(self.vocab_size, "vocab_size", min_val=2)
        _validate_int(self.num_heads, "num_heads", min_val=1)
        _validate_int(self.num_kv_heads, "num_kv_heads", min_val=1)
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        _validate_int(self.head_dim, "head_dim", min_val=1)
        _validate_int(self.num_experts, "num_experts", min_val=0)
        _validate_int(self.moe_topk, "moe_topk", min_val=0)
        if self.num_experts > 0:
            if self.moe_topk < 1 or self.moe_topk > self.num_experts:
                raise ValueError("moe_topk must satisfy 1 <= moe_topk <= num_experts")
            _validate_int(self.expert_ffn_dim, "expert_ffn_dim", min_val=1)
        _validate_int(self.rails, "rails", min_val=1)
        _validate_int(self.weight_elem_bytes, "weight_elem_bytes", min_val=1)
        _validate_int(self.act_elem_bytes, "act_elem_bytes", min_val=1)
        _validate_int(self.out_elem_bytes, "out_elem_bytes", min_val=0)
        _validate_int(self.total_w_in_bytes, "total_w_in_bytes", min_val=0)

    def mixer_bytes(self, elem_bytes: int | None = None) -> int:
        eb = elem_bytes if elem_bytes is not None else self.max_slot_elem_bytes()
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        w_elems = (
            q_dim * self.hidden_dim
            + 2 * kv_dim * self.hidden_dim
            + self.hidden_dim * q_dim
            + q_dim
            + 2 * kv_dim
            + 2 * self.hidden_dim
        )
        return w_elems * eb

    def expert_bytes(self, elem_bytes: int | None = None) -> int:
        if self.num_experts == 0:
            return 0
        eb = elem_bytes if elem_bytes is not None else self.max_slot_elem_bytes()
        return 3 * self.hidden_dim * self.expert_ffn_dim * eb

    def ffn_tile_bytes(self, f_tile: int, elem_bytes: int | None = None) -> int:
        eb = elem_bytes if elem_bytes is not None else self.max_slot_elem_bytes()
        return 3 * self.hidden_dim * f_tile * eb

    def vocab_tile_bytes(self, c_v: int, elem_bytes: int | None = None) -> int:
        eb = elem_bytes if elem_bytes is not None else self.max_slot_elem_bytes()
        return c_v * self.hidden_dim * eb

    def estimated_w_in_bytes(self) -> int:
        if self.total_w_in_bytes > 0:
            return self.total_w_in_bytes
        per_layer_ffn = (
            self.num_experts * self.expert_bytes() + self.num_experts * self.hidden_dim * self.weight_elem_bytes
            if self.num_experts > 0
            else 3 * self.hidden_dim * self.ffn_dim * self.weight_elem_bytes
        )
        vocab = 2 * self.vocab_size * self.hidden_dim * self.weight_elem_bytes
        return self.num_layers * (self.mixer_bytes() + per_layer_ffn) + vocab


@dataclass(frozen=True)
class TilePlanV80:
    microbatch_m: int
    f_tile: int
    e_tile: int
    c_v: int
    slots: int
    slot_p_bytes: int
    vram_bytes: int
    pinned_ram_bytes: int
    host_res_bytes: int
    host_cache_cap_bytes: int
    activation_spill_needed: bool
    spill_beats_replay: bool
    predicted_makespan_s: float
    predicted_two_pass_ssd_reads: int


def discover_live_hardware_profile_v80(
    *,
    max_vram_bytes: int | None = None,
    max_ram_bytes: int | None = None,
    max_disk_bytes: int | None = None,
    device: torch.device | None = None,
    low_overhead_sim: bool = False,
) -> HardwareProfileV80:
    """Discover real CUDA/RAM/SSD limits on Linux, honoring explicit override caps."""
    low_ovh = _validate_bool(low_overhead_sim, "low_overhead_sim")
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    if max_vram_bytes is not None:
        vram_cap = _validate_int(max_vram_bytes, "max_vram_bytes", min_val=4096)
    elif dev.type == "cuda" and torch.cuda.is_available() and not _is_fake_mode_active():
        free_b, _ = torch.cuda.mem_get_info(dev)
        vram_cap = max(4096, int(free_b * 0.92))
    else:
        vram_cap = L4_GPU_CAP_BYTES

    if max_ram_bytes is not None:
        ram_cap = _validate_int(max_ram_bytes, "max_ram_bytes", min_val=4096)
    else:
        ram_cap = COLAB_RAM_CAP_BYTES
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        ram_cap = max(4096, int(parts[1]) * 1024)
                    break

    if max_disk_bytes is not None:
        disk_cap = _validate_int(max_disk_bytes, "max_disk_bytes", min_val=4096)
    else:
        try:
            st = os.statvfs(".")
            disk_cap = max(4096, int(st.f_bavail * st.f_frsize))
        except OSError:
            disk_cap = COLAB_DISK_CAP_BYTES

    if low_ovh:
        return HardwareProfileV80(
            vram_cap_bytes=vram_cap,
            ram_cap_bytes=ram_cap,
            disk_cap_bytes=disk_cap,
            host_os_overhead_bytes=0,
            cuda_runtime_overhead_bytes=0,
            gpu_solver_base_bytes=0,
        )
    return HardwareProfileV80(
        vram_cap_bytes=vram_cap,
        ram_cap_bytes=ram_cap,
        disk_cap_bytes=disk_cap,
    )


class TileBudgetPlannerV80:
    """Exact finite-grid optimal tile planner (Lean OOC12, OOC13, OOC03, OOC10)."""

    @staticmethod
    def _candidate_powers(limit: int, *, strict_lt: bool = False, min_v: int = 1) -> list[int]:
        upper = limit - 1 if strict_lt else limit
        if upper < min_v:
            raise ValueError(f"Cannot build tile grid: upper={upper} < min_v={min_v}")
        cands: set[int] = set()
        v = min_v
        while v <= upper:
            cands.add(v)
            v *= 2
        cands.add(upper)
        for std in (16, 32, 64, 128, 256, 512, 1024, 2048):
            if min_v <= std <= upper:
                cands.add(std)
        return sorted(cands)

    def plan(
        self,
        model: ModelProfileV80,
        hw: HardwareProfileV80,
        *,
        n_cal: int,
        min_microbatch: int = 1,
        device: torch.device | None = None,
        require_double_buffer: bool = False,
        work_bytes_override: int | None = None,
    ) -> TilePlanV80:
        model.validate()
        hw.validate()
        n_c = _validate_int(n_cal, "n_cal", min_val=1)
        min_m = _validate_int(min_microbatch, "min_microbatch", min_val=1, max_val=n_c)
        req_db = _validate_bool(require_double_buffer, "require_double_buffer")

        m_grid = self._candidate_powers(n_c, strict_lt=False, min_v=min_m)
        f_grid = self._candidate_powers(model.ffn_dim, strict_lt=False, min_v=1)
        e_grid = (
            self._candidate_powers(model.num_experts, strict_lt=False, min_v=1)
            if model.num_experts > 0
            else [1]
        )
        cv_grid = self._candidate_powers(model.vocab_size, strict_lt=True, min_v=1)
        slots_grid = [2] if req_db else [2, 1]

        fr = frame_bytes(n_c, model.hidden_dim, model.rails, model.act_elem_bytes)
        w_in = model.estimated_w_in_bytes()
        dual_solver_work = (
            8 * (12 * n_c * n_c + 4 * n_c * model.hidden_dim + 4 * n_c * model.ffn_dim)
            + 3 * model.ffn_dim * model.hidden_dim * model.max_slot_elem_bytes()
        )
        work_b = (
            max(_validate_int(work_bytes_override, "work_bytes_override", min_val=0), dual_solver_work)
            if work_bytes_override is not None
            else (96 * model.hidden_dim * model.hidden_dim + hw.gpu_solver_base_bytes + dual_solver_work)
        )

        feasible: list[tuple[TilePlanV80, tuple[float, float, float, float, float], int]] = []
        for slots in slots_grid:
            for e_tile in e_grid:
                for f_tile in f_grid:
                    for c_v in cv_grid:
                        raw_slot = max(
                            model.mixer_bytes(),
                            e_tile * model.expert_bytes() if model.num_experts > 0 else 0,
                            model.ffn_tile_bytes(f_tile),
                            model.vocab_tile_bytes(c_v),
                        )
                        p_slot = page_align_bytes(raw_slot)
                        for m in m_grid:
                            m_frame = frame_bytes(m, model.hidden_dim, model.rails, model.act_elem_bytes)
                            live_gpu = max(4 * m_frame, min(4 * fr, 4 * m_frame + 2 * fr))
                            vram_b = arena_bytes(
                                slots, p_slot, p_slot, live_gpu, work_b, hw.cuda_runtime_overhead_bytes
                            )
                            pinned_b = arena_bytes(slots, p_slot, p_slot, 2 * fr, 0, 0)
                            host_res = pinned_b + hw.host_os_overhead_bytes
                            act_spill = False
                            if host_res > hw.ram_cap_bytes:
                                pinned_spill = arena_bytes(slots, p_slot, p_slot, 2 * m_frame, 0, 0)
                                host_res_spill = pinned_spill + hw.host_os_overhead_bytes
                                if host_res_spill > hw.ram_cap_bytes:
                                    continue
                                pinned_b = pinned_spill
                                host_res = host_res_spill
                                act_spill = True
                            if vram_b > hw.vram_cap_bytes:
                                continue

                            cache_cap = max(0, hw.ram_cap_bytes - host_res)
                            two_pass_rd = cache_aware_reads(w_in, 1, cache_cap)
                            extra_groups = max(1, (n_c + m - 1) // m - 1)
                            sp_wins = spill_beats_re_stream(model.num_layers, fr, extra_groups, w_in)

                            n_ffn_tiles = max(1, (model.ffn_dim + f_tile - 1) // f_tile)
                            n_exp_tiles = (
                                max(1, (model.num_experts + e_tile - 1) // e_tile)
                                if model.num_experts > 0
                                else 0
                            )
                            n_v_tiles = max(1, (model.vocab_size + c_v - 1) // c_v)
                            n_tiles = model.num_layers * (1 + n_ffn_tiles + n_exp_tiles) + n_v_tiles

                            tile_w = float(p_slot)
                            tile_flops = float(2 * n_c * (p_slot // max(1, model.max_slot_elem_bytes())))
                            d0 = tile_w / hw.ssd_read_bps
                            d1 = tile_w / hw.pcie_h2d_bps
                            d2 = tile_flops / hw.gpu_bf16_flops
                            d3 = tile_w / hw.pcie_d2h_bps
                            d4 = tile_w / hw.ssd_write_bps

                            plan_stub = TilePlanV80(
                                microbatch_m=m,
                                f_tile=f_tile,
                                e_tile=e_tile,
                                c_v=c_v,
                                slots=slots,
                                slot_p_bytes=p_slot,
                                vram_bytes=vram_b,
                                pinned_ram_bytes=pinned_b,
                                host_res_bytes=host_res,
                                host_cache_cap_bytes=cache_cap,
                                activation_spill_needed=act_spill,
                                spill_beats_replay=sp_wins,
                                predicted_makespan_s=0.0,
                                predicted_two_pass_ssd_reads=two_pass_rd,
                            )
                            feasible.append((plan_stub, (d0, d1, d2, d3, d4), n_tiles))

        if not feasible:
            raise ValueError(
                f"No feasible tile plan exists for VRAM cap={hw.vram_cap_bytes} B, RAM cap={hw.ram_cap_bytes} B"
            )

        best_plan: TilePlanV80 | None = None
        best_key: tuple[float, int, int] | None = None
        k_probe = 4
        for p, d5, nt in feasible:
            if nt <= k_probe:
                mk = five_machine_schedule_exact([d5] * nt, slots=p.slots)
            else:
                mk4 = five_machine_schedule_exact([d5] * k_probe, slots=p.slots)
                mk3 = five_machine_schedule_exact([d5] * (k_probe - 1), slots=p.slots)
                mk = mk4 + float(nt - k_probe) * (mk4 - mk3)
            if p.activation_spill_needed:
                mk += (2.0 * model.num_layers * fr) / min(hw.ssd_read_bps, hw.ssd_write_bps)
            cand_plan = TilePlanV80(
                microbatch_m=p.microbatch_m,
                f_tile=p.f_tile,
                e_tile=p.e_tile,
                c_v=p.c_v,
                slots=p.slots,
                slot_p_bytes=p.slot_p_bytes,
                vram_bytes=p.vram_bytes,
                pinned_ram_bytes=p.pinned_ram_bytes,
                host_res_bytes=p.host_res_bytes,
                host_cache_cap_bytes=p.host_cache_cap_bytes,
                activation_spill_needed=p.activation_spill_needed,
                spill_beats_replay=p.spill_beats_replay,
                predicted_makespan_s=mk,
                predicted_two_pass_ssd_reads=p.predicted_two_pass_ssd_reads,
            )
            key = (mk, cand_plan.vram_bytes, -cand_plan.slots)
            if best_key is None or key < best_key:
                best_key = key
                best_plan = cand_plan

        assert best_plan is not None
        return best_plan
