# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Exact Lean Module #47 Executable ``HubModel`` (``EX01``–``EX12`` + cancellation witnesses).

Implements the exact algebraic forward semantics, ``groups firstNine`` dyadic partition, student-history
``linearPart``, independent ``historyChange`` & ``nonlinear`` remainders, ``outputDefect`` as an explicit
covariance component, and all three concrete Lean weight-level negative-covariance witnesses on GPU/CPU FP64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub.derived_ledger import (
    NVIDIA_L4_PROFILE_V80,
    DeploymentPolicyV80,
    DerivedResourceLedgerV80,
    HardwareProfileV80,
    _normalize_req_key,
    derive_resource_ledger_v80,
    dyadic_closures_v80,
    dyadic_depth_v80,
)
from chord_v80.hub.spec import evaluate_pareto_hub_spec_v80
from chord_v80.hub_compiler.triton_fisher_cov import streamed_fisher_covariance_and_masterhub_cert_v80
from chord_v80.hub_compiler.triton_fisher_src import is_fake_mode_active_v80


def groups_first_nine_v80(seq_len: int) -> list[list[int]]:
    """Exact Lean ``EX01`` partition ``groups firstNine 0 T`` of ``[0, T)`` with cardinality ``cost T``."""
    if seq_len <= 0:
        return []
    sinks = min(4, max(0, seq_len - 256))
    pages = max(0, seq_len - 260) // 16
    cells: list[list[int]] = [[i] for i in range(sinks)]

    def _emit_cut(a: int, d_rem: int, width: int, n_blocks: int) -> None:
        if d_rem == 0 or n_blocks == 0:
            return
        older = max(0, n_blocks - 2) // 2
        keep = n_blocks - 2 * older
        _emit_cut(a, d_rem - 1, width * 2, older)
        base = a + width * 2 * older
        for b in range(keep):
            st = base + width * b
            en = st + width
            for i in range(st, min(st + 9, en)):
                cells.append([i])
            if st + 9 < en:
                cells.append(list(range(st + 9, en)))

    depth = (0 if (seq_len // 16) <= 1 else (seq_len // 16).bit_length() - 1) + 1
    _emit_cut(sinks, depth, 16, pages)
    last = sinks + 16 * pages
    for i in range(last, seq_len):
        cells.append([i])
    return cells


@dataclass(frozen=True)
class LeanDeltaStageV80:
    """Exact Module #47 ``Delta d r`` stage (raw projected keys, explicit ``beta`` & ``decay``)."""

    r_rank: int
    key: tuple[Tensor, ...]  # r_rank matrices [D, D]
    val: tuple[Tensor, ...]  # r_rank matrices [D, D]
    beta: tuple[float, ...]
    decay: float
    query: Tensor  # [D, D]
    out: Tensor  # [D, D]

    def write(self, state: Tensor, x: Tensor) -> Tensor:
        s_cur = float(self.decay) * state
        for r in range(self.r_rank):
            kr = self.key[r] @ x
            vr = self.val[r] @ x
            s_cur = s_cur + float(self.beta[r]) * torch.outer(vr - (s_cur @ kr), kr)
        return s_cur

    def prior(self, stream: Tensor, t: int) -> Tensor:
        d_m = int(stream.shape[-1])
        s = torch.zeros((d_m, d_m), dtype=torch.float64, device=stream.device)
        for i in range(t):
            s = self.write(s, stream[i])
        return s

    def delta_map_matrix(self, stream: Tensor, t: int, x: Tensor) -> Tensor:
        s_t = self.write(self.prior(stream, t), x)
        return self.out @ s_t @ self.query

    def step(self, stream: Tensor, t: int, x: Tensor) -> Tensor:
        return x + self.delta_map_matrix(stream, t, x) @ x

    def linear_part_matrix(self, stream: Tensor, t: int, x: Tensor) -> Tensor:
        d_m = int(x.shape[0])
        return torch.eye(d_m, dtype=torch.float64, device=x.device) + self.delta_map_matrix(stream, t, x)

    def nonlinear(self, stream: Tensor, t: int, x: Tensor, y: Tensor) -> Tensor:
        return (self.delta_map_matrix(stream, t, y) - self.delta_map_matrix(stream, t, x)) @ y


@dataclass(frozen=True)
class LeanReadStageV80:
    """Exact Module #47 ``Read d`` stage (``exactRead`` or ``coarse (groups firstNine 0 (t+1))``)."""

    tree: bool
    query: Tensor  # [D, D]
    key: Tensor  # [D, D]
    val: Tensor  # [D, D]
    out: Tensor  # [D, D]

    def read_map(self, stream: Tensor, t: int, x: Tensor) -> Tensor:
        z = stream[: t + 1].clone()
        z[t] = x
        q = self.query @ x
        ks = z @ self.key.t()  # [t+1, D]
        vs = z @ self.val.t()  # [t+1, D]
        if not self.tree:
            logits = ks @ q
            w = torch.softmax(logits, dim=0)
            return self.out @ (w @ vs)
        cells = groups_first_nine_v80(t + 1)
        dev = x.device
        log_masses: list[Tensor] = []
        v_means: list[Tensor] = []
        for g in cells:
            idx = torch.tensor(g, dtype=torch.long, device=dev)
            k_bar = ks[idx].mean(dim=0)
            v_bar = vs[idx].mean(dim=0)
            log_len = torch.log(torch.tensor(float(len(g)), dtype=torch.float64, device=dev))
            log_masses.append(torch.dot(q, k_bar) + log_len)
            v_means.append(v_bar)
        probs = torch.softmax(torch.stack(log_masses, dim=0), dim=0)
        return self.out @ (probs @ torch.stack(v_means, dim=0))

    def step(self, stream: Tensor, t: int, x: Tensor) -> Tensor:
        return x + self.read_map(stream, t, x)

    def linear_part_matrix(self, stream: Tensor, t: int, x: Tensor) -> Tensor:
        return torch.eye(int(x.shape[0]), dtype=torch.float64, device=x.device)

    def nonlinear(self, stream: Tensor, t: int, x: Tensor, y: Tensor) -> Tensor:
        return self.read_map(stream, t, y) - self.read_map(stream, t, x)


@dataclass(frozen=True)
class LeanFeatureStageV80:
    """Exact Module #47 bilinear gated ``Feature d w`` stage (``EX03``)."""

    up: Tensor  # [W, D]
    gate: Tensor  # [W, D]
    down: Tensor  # [D, W]

    def bil(self, x: Tensor, y: Tensor) -> Tensor:
        return self.down @ ((self.up @ x) * (self.gate @ y))

    def step(self, stream: Tensor, t: int, x: Tensor) -> Tensor:
        return x + self.bil(x, x)

    def linear_part_matrix(self, stream: Tensor, t: int, x: Tensor) -> Tensor:
        d_m = int(x.shape[0])
        u_x = self.up @ x
        g_x = self.gate @ x
        j_bil = self.down @ (u_x.unsqueeze(-1) * self.gate + g_x.unsqueeze(-1) * self.up)
        return torch.eye(d_m, dtype=torch.float64, device=x.device) + j_bil

    def nonlinear(self, stream: Tensor, t: int, x: Tensor, y: Tensor) -> Tensor:
        diff = y - x
        return self.bil(diff, diff)


LeanStageV80 = LeanDeltaStageV80 | LeanReadStageV80 | LeanFeatureStageV80


@dataclass(frozen=True)
class LeanNetV80:
    """Exact Module #47 ``Net d v L`` with structural ``HubSpec`` & readiness check."""

    embed: Tensor  # [V, D]
    stages: tuple[LeanStageV80, ...]
    head: Tensor  # [V, D]
    bias: Tensor  # [V]
    chunk: int = 1
    o6: bool = True

    def to_hub_spec(self) -> dict[str, Any]:
        v_sz, d_m = int(self.head.shape[0]), int(self.head.shape[1])
        ops: list[dict[str, Any]] = []
        nt = 0
        for st in self.stages:
            if isinstance(st, LeanDeltaStageV80):
                ops.append({"kind": "delta", "p": st.r_rank, "heads": 1, "dk": d_m, "dv": d_m})
            elif isinstance(st, LeanReadStageV80):
                nt += 1
                ops.append({"kind": "readKV", "path": "dyadic" if st.tree else "full"})
            else:
                ops.append(
                    {
                        "kind": "feature",
                        "experts": 1,
                        "live": 1,
                        "shared": 0,
                        "latent": d_m,
                        "width": int(st.up.shape[0]),
                        "square": False,
                    }
                )
        return {
            "rails": 1,
            "d": d_m,
            "vocab": v_sz,
            "banks": nt,
            "ops": ops,
            "tables": [],
            "tied": False,
            "head": v_sz,
            "tails": [],
            "draft": 0,
            "chunk": int(self.chunk),
            "o6": bool(self.o6),
        }

    def is_structurally_valid(self) -> bool:
        """Validate exact tensor shapes matching Lean ``Net d v L`` (rejects broadcastable bias/embed, B13)."""
        if self.head.ndim != 2 or self.embed.ndim != 2 or self.bias.ndim != 1:
            return False
        v_sz, d_m = int(self.head.shape[0]), int(self.head.shape[1])
        return tuple(self.embed.shape) == (v_sz, d_m) and tuple(self.bias.shape) == (v_sz,)

    def eval_hidden_streams(self, context_ids: Tensor) -> list[Tensor]:
        """Return ``[s_0, s_1, ..., s_L]`` each of shape ``[T, D]`` matching Lean ``evalHidden``."""
        streams: list[Tensor] = [self.embed[context_ids].to(torch.float64)]
        seq_len = int(context_ids.shape[0])
        for st in self.stages:
            s_prev = streams[-1]
            rows = [st.step(s_prev, t, s_prev[t]) for t in range(seq_len)]
            streams.append(torch.stack(rows, dim=0))
        return streams

    def eval_logits(self, context_ids: Tensor, t: int) -> Tensor:
        h_l = self.eval_hidden_streams(context_ids)[-1][t]
        return self.head.to(torch.float64) @ h_l + self.bias.to(torch.float64)


def verify_ex08_ledger_balances_v80(
    ledger: DerivedResourceLedgerV80,
    spec: dict[str, Any],
    policy: DeploymentPolicyV80,
) -> dict[str, Any]:
    """Verify ALL 4 Module #47 ``EX08``/``DL04`` integer balance identities against ``ledger`` (B13)."""
    t_len = policy.seq_len
    banks = int(spec["banks"])
    row_bytes = policy.batch_size * policy.kv_dim_per_bank * policy.kv_bytes_per_elem
    node_bytes = row_bytes * policy.dyadic_node_groups
    closures = dyadic_closures_v80(dyadic_depth_v80(t_len), t_len - 1)
    d_weights = ledger.resident_weight_bytes - (
        ledger.trainable_params * policy.weight_bytes + ledger.resident_table_bytes
    )
    d_inf = ledger.inference_mem_bytes - (
        ledger.resident_weight_bytes + ledger.recurrent_state_bytes + ledger.kv_cache_bytes + ledger.tile_bytes
    )
    d_train = ledger.train_mem_bytes - (
        ledger.resident_weight_bytes + ledger.trainable_params * policy.weight_bytes
        + ledger.optimizer_state_bytes + ledger.tile_bytes
    )
    d_traffic = ledger.decode_traffic_bytes - (
        ledger.active_weight_bytes + ledger.decode_kv_read_bytes + row_bytes * banks
        + ledger.n_dyadic_attn * node_bytes * closures + 2 * ledger.recurrent_state_bytes
    )
    ok = d_weights == 0 and d_inf == 0 and d_train == 0 and d_traffic == 0
    return {
        "all_zero_delta": ok,
        "deltas": {
            "resident_weight_bytes": d_weights, "inference_mem_bytes": d_inf,
            "train_mem_bytes": d_train, "decode_traffic_bytes": d_traffic,
        },
    }


@torch.no_grad()
def verify_lean_ex03_to_ex08_v80(
    teacher: LeanNetV80,
    student: LeanNetV80,
    context_ids: Tensor,
    t: int,
    *,
    chunk_v: int = 1,
    policy: DeploymentPolicyV80 | None = None,
    hw: HardwareProfileV80 = NVIDIA_L4_PROFILE_V80,
    ledger_override: DerivedResourceLedgerV80 | None = None,
) -> dict[str, Any]:
    """Verify Lean Module #47 ``EX03``–``EX09`` independently (student-history ``J``, separate ``gram``, EX08)."""
    spec_s = student.to_hub_spec()
    eval_s = evaluate_pareto_hub_spec_v80(spec_s)
    if not (bool(eval_s["ready"]) and teacher.is_structurally_valid() and student.is_structurally_valid()):
        raise ValueError("LeanNetV80 failed HubSpec/shape readiness (ready=False, B13)")
    n_stages = len(teacher.stages)
    if len(student.stages) != n_stages:
        raise ValueError("teacher and student must have identical stage count")

    dev = teacher.head.device
    v_sz = int(teacher.head.shape[0])
    d_m = int(teacher.head.shape[1])
    c_v = min(max(1, int(chunk_v)), v_sz - 1)
    fake_mode = is_fake_mode_active_v80()

    # B13: enforce exact workload & KV geometry alignment when policy is provided!
    ex08_ledger_obj: DerivedResourceLedgerV80 | None = None
    ex08_balances: dict[str, Any] | None = None
    if policy is not None:
        ctx_len = int(context_ids.shape[0])
        if ctx_len != policy.seq_len or t != policy.seq_len - 1:
            raise ValueError(
                f"EX08 workload mismatch (B13): expected len(context_ids)==seq_len and t==seq_len-1, "
                f"got len={ctx_len}, t={t}, seq_len={policy.seq_len}"
            )
        if int(spec_s["banks"]) > 0 and policy.kv_dim_per_bank != 2 * d_m:
            raise ValueError(
                f"EX08 KV geometry mismatch (B13): LeanReadStageV80 requires kv_dim_per_bank==2*d_m ({2 * d_m}), "
                f"got {policy.kv_dim_per_bank}"
            )
        expected_ledger = derive_resource_ledger_v80(spec_s, policy=policy, hw=hw, spec_name="lean_student")
        ex08_ledger_obj = expected_ledger if ledger_override is None else ledger_override
        ex08_balances = verify_ex08_ledger_balances_v80(ex08_ledger_obj, spec_s, policy)
        req_ok = bool(ex08_ledger_obj.request_key) and (
            _normalize_req_key(ex08_ledger_obj.request_key) == _normalize_req_key(expected_ledger.request_key)
        )
        fields_ok = all(
            getattr(ex08_ledger_obj, fn) == getattr(expected_ledger, fn)
            for fn in (
                "kv_cache_bytes", "decode_ops", "prefill_ops", "resident_weight_bytes",
                "inference_mem_bytes", "train_mem_bytes", "decode_traffic_bytes", "roofline_ns",
            )
        )
        ex08_balances["request_key_matched"] = req_ok
        ex08_balances["expected_fields_matched"] = fields_ok
        ex08_balances["certified_match"] = bool(ex08_balances["all_zero_delta"] and req_ok and fields_ok)

    ht_streams = teacher.eval_hidden_streams(context_ids)
    hs_streams = student.eval_hidden_streams(context_ids)

    errs = [hs_streams[j][t] - ht_streams[j][t] for j in range(n_stages + 1)]
    jacs: list[Tensor] = []
    defects: list[Tensor] = []
    rems: list[Tensor] = []
    ex04_errs: list[Tensor] = []

    for j in range(n_stages):
        st_t, st_s = teacher.stages[j], student.stages[j]
        ht_j, hs_j = ht_streams[j], hs_streams[j]
        j_mat = st_s.linear_part_matrix(hs_j, t, ht_j[t])
        d_vec = st_s.step(ht_j, t, ht_j[t]) - st_t.step(ht_j, t, ht_j[t])
        hc_vec = st_s.step(hs_j, t, ht_j[t]) - st_s.step(ht_j, t, ht_j[t])
        nl_vec = st_s.nonlinear(hs_j, t, ht_j[t], hs_j[t])
        r_vec = hc_vec + nl_vec
        lhs = errs[j + 1]
        rhs = (j_mat @ errs[j]) + d_vec + r_vec
        ex04_errs.append((lhs - rhs).abs().max())
        jacs.append(j_mat)
        defects.append(d_vec)
        rems.append(r_vec)

    ex04_err_t = torch.stack(ex04_errs).max() if ex04_errs else torch.zeros((), dtype=torch.float64, device=dev)

    # EX05 backward suffix propagators
    p_ops: list[Tensor] = [torch.eye(d_m, dtype=torch.float64, device=dev)] * (n_stages + 1)
    for j in range(n_stages - 1, -1, -1):
        p_ops[j] = p_ops[j + 1] @ jacs[j]

    # EX06 propagated sources (stage-level, matching Lean EX08 gram) vs explicit outputDefect (rho)
    src_h = [p_ops[0] @ errs[0]] + [p_ops[j + 1] @ (defects[j] + rems[j]) for j in range(n_stages)]
    z_t = (teacher.head.to(torch.float64) @ ht_streams[n_stages][t] + teacher.bias.to(torch.float64)).unsqueeze(0)
    z_s = (student.head.to(torch.float64) @ hs_streams[n_stages][t] + student.bias.to(torch.float64)).unsqueeze(0)
    out_def = (
        (student.head.to(torch.float64) - teacher.head.to(torch.float64)) @ hs_streams[n_stages][t]
        + (student.bias.to(torch.float64) - teacher.bias.to(torch.float64))
    ).unsqueeze(0)
    src_logits = [(teacher.head.to(torch.float64) @ sh).unsqueeze(0) for sh in src_h]
    prop_comps = torch.stack(src_logits, dim=1)  # [1, L+1, V] -> Lean EX08 propagated-source Gram
    all_comps = torch.stack([*src_logits, out_def], dim=1)  # [1, L+2, V] -> Augmented Gram including outputDefect

    ex06_err_t = (z_s - (z_t + all_comps.sum(dim=1))).abs().max()
    cert_prop = streamed_fisher_covariance_and_masterhub_cert_v80(
        lambda v0, v1: (z_t[:, v0:v1], prop_comps[:, :, v0:v1], z_s[:, v0:v1]),
        num_tokens=1, num_components=n_stages + 1, vocab_size=v_sz, chunk_v=c_v, device=dev, use_triton=False,
    )
    cert_aug = streamed_fisher_covariance_and_masterhub_cert_v80(
        lambda v0, v1: (z_t[:, v0:v1], all_comps[:, :, v0:v1], z_s[:, v0:v1]),
        num_tokens=1, num_components=n_stages + 2, vocab_size=v_sz, chunk_v=c_v, device=dev, use_triton=False,
    )
    ex08_ok = True if ex08_balances is None else bool(ex08_balances["certified_match"])
    if fake_mode:
        sw_t = (
            (cert_prop["sandwich_holds"] & cert_aug["sandwich_holds"])
            if ex08_ok else torch.zeros_like(cert_prop["sandwich_holds"])
        )
        return {
            "ready": bool(ex08_ok), "ex04_err_t": ex04_err_t, "ex06_err_t": ex06_err_t,
            "propagated_gram_t": cert_prop["sum_cov_weighted"],
            "output_defect_var_t": cert_prop["var_res_tok"][0],
            "augmented_gram_t": cert_aug["sum_cov_weighted"],
            "kl_joint_t": cert_aug["kl_joint_weighted"],
            "sandwich_holds_t": sw_t,
        }

    return {
        "ready": bool(ex08_ok),
        "ex04_recurrence_max_abs_err": float(ex04_err_t.item()),
        "ex06_unroll_max_abs_err": float(ex06_err_t.item()),
        "propagated_gram": float(cert_prop["sum_cov_weighted"].item()),
        "output_defect_var": float(cert_prop["var_res_tok"][0].item()),
        "augmented_gram": float(cert_aug["sum_cov_weighted"].item()),
        "kl_joint": float(cert_aug["kl_joint_weighted"].item()),
        "kl_components": [float(x) for x in cert_aug["kl_comp_weighted"].tolist()],
        "cov_matrix": [[float(x) for x in row] for row in cert_aug["cov_weighted"].tolist()],
        "propagated_cov_matrix": [[float(x) for x in row] for row in cert_prop["cov_weighted"].tolist()],
        "masterhub_lower": float(cert_prop["masterhub_lower_weighted"].item()),
        "masterhub_upper_min": float(cert_prop["masterhub_upper_min_weighted"].item()),
        "sandwich_holds": bool((cert_prop["sandwich_holds"] & cert_aug["sandwich_holds"]).item()) and ex08_ok,
        "ex08_resource_ledger": None if ex08_ledger_obj is None else ex08_ledger_obj.to_dict(),
        "ex08_balances": ex08_balances,
        "z_teacher": [float(x) for x in z_t[0].tolist()],
        "z_student": [float(x) for x in z_s[0].tolist()],
    }


def _build_lean_tiny_net(a: float, b: float, *, device: torch.device, delta_out: float = 1.0) -> LeanNetV80:
    one = torch.ones((1, 1), dtype=torch.float64, device=device)
    d_stage = LeanDeltaStageV80(
        r_rank=1,
        key=(one,),
        val=(one,),
        beta=(1.0,),
        decay=1.0,
        query=one,
        out=torch.tensor([[float(delta_out)]], dtype=torch.float64, device=device),
    )
    r_stage = LeanReadStageV80(tree=False, query=one, key=one, val=one, out=one)
    f_stage = LeanFeatureStageV80(
        up=one,
        gate=one,
        down=torch.tensor([[float(a)]], dtype=torch.float64, device=device),
    )
    embed = torch.ones((2, 1), dtype=torch.float64, device=device)
    head = torch.tensor([[1.0], [-1.0]], dtype=torch.float64, device=device)
    bias = torch.tensor([-20.0 + float(b), 20.0 - float(b)], dtype=torch.float64, device=device)
    return LeanNetV80(embed=embed, stages=(d_stage, r_stage, f_stage), head=head, bias=bias, chunk=1, o6=True)


@torch.no_grad()
def verify_lean_ex12_cancellation_witnesses_v80(device: torch.device | str = "cpu") -> dict[str, Any]:
    """Execute Lean Module #47 ``EX12``, ``partialCancellation``, and ``propagatedGramCancellation``."""
    dev = torch.device(device)
    prompt = torch.zeros((1,), dtype=torch.long, device=dev)

    # 1. EX12: 4 weight configurations tiny(1, 0), tiny(17/16, 0), tiny(1, -1), tiny(17/16, -1)
    u_net = _build_lean_tiny_net(1.0, 0.0, device=dev)
    v_feat = _build_lean_tiny_net(17.0 / 16.0, 0.0, device=dev)
    v_bias = _build_lean_tiny_net(1.0, -1.0, device=dev)
    v_joint = _build_lean_tiny_net(17.0 / 16.0, -1.0, device=dev)

    ex12_joint = verify_lean_ex03_to_ex08_v80(u_net, v_joint, prompt, t=0, chunk_v=1)
    ex12_feat = verify_lean_ex03_to_ex08_v80(u_net, v_feat, prompt, t=0, chunk_v=1)
    ex12_bias = verify_lean_ex03_to_ex08_v80(u_net, v_bias, prompt, t=0, chunk_v=1)
    cov_ex12 = ex12_joint["cov_matrix"]  # index 3 = feature src, index 4 = outputDefect
    ex12_ok = (
        abs(cov_ex12[3][3] - 1.0) < 1e-12
        and abs(cov_ex12[4][4] - 1.0) < 1e-12
        and abs(cov_ex12[3][4] - (-1.0)) < 1e-12
        and ex12_feat["kl_joint"] > 0.0
        and ex12_bias["kl_joint"] > 0.0
        and ex12_joint["kl_joint"] < 1e-14
        and ex12_joint["sandwich_holds"]
    )

    # 2. partialCancellation: tiny(17/16, -1/2) -> Var=(1, 1/4), Cov=-1/2, KL_joint < KL_a + KL_b
    v_part = _build_lean_tiny_net(17.0 / 16.0, -0.5, device=dev)
    v_pb = _build_lean_tiny_net(1.0, -0.5, device=dev)
    part_j = verify_lean_ex03_to_ex08_v80(u_net, v_part, prompt, t=0, chunk_v=1)
    part_b = verify_lean_ex03_to_ex08_v80(u_net, v_pb, prompt, t=0, chunk_v=1)
    cov_p = part_j["cov_matrix"]
    part_ok = (
        abs(cov_p[3][3] - 1.0) < 1e-12
        and abs(cov_p[4][4] - 0.25) < 1e-12
        and abs(cov_p[3][4] - (-0.5)) < 1e-12
        and 0.0 < part_j["kl_joint"] < (ex12_feat["kl_joint"] + part_b["kl_joint"])
    )

    # 3. propagatedGramCancellation: tinyProp(1, 1) vs tinyProp(1/2, 17/9) -> 3 nonzero stages cancel to KL=0!
    u_prop = _build_lean_tiny_net(1.0, 0.0, device=dev, delta_out=1.0)
    v_prop = _build_lean_tiny_net(17.0 / 9.0, 0.0, device=dev, delta_out=0.5)
    prop_j = verify_lean_ex03_to_ex08_v80(u_prop, v_prop, prompt, t=0, chunk_v=1)
    cov_pr = prop_j["cov_matrix"]
    prop_ok = (
        cov_pr[1][1] > 0.0
        and cov_pr[2][2] > 0.0
        and cov_pr[3][3] > 0.0
        and cov_pr[1][3] < 0.0
        and cov_pr[2][3] < 0.0
        and prop_j["kl_joint"] < 1e-14
        and prop_j["sandwich_holds"]
    )

    return {
        "ex12_passed": bool(ex12_ok),
        "ex12_propagated_gram": ex12_joint["propagated_gram"],
        "ex12_output_defect_var": ex12_joint["output_defect_var"],
        "ex12_augmented_gram": ex12_joint["augmented_gram"],
        "ex12_var_feat": cov_ex12[3][3],
        "ex12_var_bias": cov_ex12[4][4],
        "ex12_cov_feat_bias": cov_ex12[3][4],
        "ex12_kl_feat_only": ex12_feat["kl_joint"],
        "ex12_kl_bias_only": ex12_bias["kl_joint"],
        "ex12_kl_joint": ex12_joint["kl_joint"],
        "partial_cancellation_passed": bool(part_ok),
        "partial_cov_feat_bias": cov_p[3][4],
        "partial_kl_joint": part_j["kl_joint"],
        "partial_kl_sum": ex12_feat["kl_joint"] + part_b["kl_joint"],
        "propagated_gram_cancellation_passed": bool(prop_ok),
        "propagated_cov_13": cov_pr[1][3],
        "propagated_cov_23": cov_pr[2][3],
        "propagated_kl_joint": prop_j["kl_joint"],
        "all_lean_witnesses_passed": bool(ex12_ok and part_ok and prop_ok),
    }


__all__ = [
    "LeanDeltaStageV80",
    "LeanFeatureStageV80",
    "LeanNetV80",
    "LeanReadStageV80",
    "LeanStageV80",
    "groups_first_nine_v80",
    "verify_lean_ex03_to_ex08_v80",
    "verify_lean_ex12_cancellation_witnesses_v80",
]
