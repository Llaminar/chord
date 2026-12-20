# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Independent pure-Python evaluator for ``Chord.V80.ParetoHub.HubSpec`` & ablations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from chord_v80.hub.json_strict import (
    validate_bool,
    validate_int,
    validate_int_list,
    validate_mapping,
    validate_nonempty_str,
)

VALID_HUB_PATHS = frozenset({"full", "dsa", "ced", "qsa", "dyadic"})


def _hub_apply_ablation(spec: dict[str, Any], ablation: str | None) -> dict[str, Any]:
    if ablation is None or ablation == "none":
        return spec
    out = dict(spec)
    ops = [dict(op) for op in spec["ops"]]
    if ablation in ("no_retrieval", "ablateNoRetrieval"):
        out["banks"] = 0
        out["ops"] = [op for op in ops if op["kind"] != "readKV"]
    elif ablation in ("dense_attn", "ablateDenseAttn"):
        out["ops"] = [{"kind": "readKV", "path": "full"} if op["kind"] == "readKV" else op for op in ops]
    elif ablation in ("rank1", "ablateRank1"):
        out["ops"] = [{**op, "p": 1} if op["kind"] == "delta" else op for op in ops]
    elif ablation in ("tied_vocab", "ablateTiedVocab"):
        out["tied"] = True
    elif ablation in ("dense_ffn", "ablateDenseFFN"):
        new_ops = []
        for op in ops:
            if op["kind"] == "feature" and op["experts"] != 1:
                new_ops.append(
                    {
                        "kind": "feature",
                        "experts": 1,
                        "live": 1,
                        "shared": 0,
                        "latent": op["latent"],
                        "width": op["experts"] * op["width"],
                        "square": op["square"],
                    }
                )
            else:
                new_ops.append(op)
        out["ops"] = new_ops
    elif ablation in ("adamw", "ablateAdamW"):
        out["o6"] = False
    else:
        raise ValueError(f"Unknown ParetoHub ablation {ablation!r}")
    return out


def _hub_ranks_ok(bound: int, tails: Sequence[Sequence[int]]) -> bool:
    cur = bound
    for pair in tails:
        t_cnt, s_rank = pair[0], pair[1]
        if not (0 < t_cnt and 0 < s_rank <= cur):
            return False
        cur = s_rank
    return True


def _hub_wy_ops(p: int, a: int, b: int) -> int:
    choose_p_2 = (p * (p - 1)) // 2 if p >= 2 else 0
    return a * b + 4 * p * a * b + 2 * p * b + choose_p_2 * (2 * a + 1 + 2 * b) + 2 * a * b


def _parse_ops(raw_ops: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_ops, list):
        raise ValueError("hub_spec.ops must be a list")
    ops: list[dict[str, Any]] = []
    for i, op in enumerate(raw_ops):
        opm = validate_mapping(op, f"hub_spec.ops[{i}]", non_empty=True)
        kind = validate_nonempty_str(opm.get("kind"), f"hub_spec.ops[{i}].kind")
        if kind == "delta":
            ops.append(
                {
                    "kind": "delta",
                    "p": validate_int(opm.get("p"), f"ops[{i}].p", min_val=0),
                    "heads": validate_int(opm.get("heads"), f"ops[{i}].heads", min_val=0),
                    "dk": validate_int(opm.get("dk"), f"ops[{i}].dk", min_val=0),
                    "dv": validate_int(opm.get("dv"), f"ops[{i}].dv", min_val=0),
                }
            )
        elif kind == "readKV":
            path = validate_nonempty_str(opm.get("path"), f"ops[{i}].path")
            if path not in VALID_HUB_PATHS:
                raise ValueError(f"Unknown readKV path {path!r}")
            ops.append({"kind": "readKV", "path": path})
        elif kind == "feature":
            ops.append(
                {
                    "kind": "feature",
                    "experts": validate_int(opm.get("experts"), f"ops[{i}].experts", min_val=0),
                    "live": validate_int(opm.get("live"), f"ops[{i}].live", min_val=0),
                    "shared": validate_int(opm.get("shared"), f"ops[{i}].shared", min_val=0),
                    "latent": validate_int(opm.get("latent"), f"ops[{i}].latent", min_val=0),
                    "width": validate_int(opm.get("width"), f"ops[{i}].width", min_val=0),
                    "square": validate_bool(opm.get("square"), f"ops[{i}].square"),
                }
            )
        else:
            raise ValueError(f"Unknown Op kind {kind!r}")
    return ops


def _parse_tables(raw_tables: Any) -> list[dict[str, int]]:
    if not isinstance(raw_tables, list):
        raise ValueError("hub_spec.tables must be a list")
    tables: list[dict[str, int]] = []
    for i, tb in enumerate(raw_tables):
        tbm = validate_mapping(tb, f"hub_spec.tables[{i}]", non_empty=True)
        tables.append(
            {
                "layer": validate_int(tbm.get("layer"), f"tables[{i}].layer", min_val=0),
                "rows": validate_int(tbm.get("rows"), f"tables[{i}].rows", min_val=0),
                "width": validate_int(tbm.get("width"), f"tables[{i}].width", min_val=0),
                "shards": validate_int(tbm.get("shards"), f"tables[{i}].shards", min_val=0),
                "hot": validate_int(tbm.get("hot"), f"tables[{i}].hot", min_val=0),
            }
        )
    return tables


def evaluate_pareto_hub_spec_v80(
    spec: Mapping[str, Any],
    *,
    ablation: str | None = None,
) -> dict[str, Any]:
    """Independent Python implementation of ``Chord.V80.ParetoHub`` ``HubSpec`` predicates & meters."""
    s_in = validate_mapping(spec, "hub_spec", non_empty=True)
    raw_tails = s_in.get("tails")
    if not isinstance(raw_tails, list):
        raise ValueError("hub_spec.tails must be a list of [count, rank] pairs")
    tails = [
        validate_int_list(pair, f"hub_spec.tails[{i}]", min_val=0, exact_len=2)
        for i, pair in enumerate(raw_tails)
    ]

    eff_ablation = ablation if ablation is not None else s_in.get("ablation")
    if eff_ablation is not None and not isinstance(eff_ablation, str):
        raise ValueError(f"ablation must be str or None, got {type(eff_ablation).__name__}")

    base = {
        "rails": validate_int(s_in.get("rails"), "hub_spec.rails", min_val=0),
        "d": validate_int(s_in.get("d"), "hub_spec.d", min_val=0),
        "vocab": validate_int(s_in.get("vocab"), "hub_spec.vocab", min_val=0),
        "banks": validate_int(s_in.get("banks"), "hub_spec.banks", min_val=0),
        "ops": _parse_ops(s_in.get("ops")),
        "tables": _parse_tables(s_in.get("tables")),
        "tied": validate_bool(s_in.get("tied"), "hub_spec.tied"),
        "head": validate_int(s_in.get("head"), "hub_spec.head", min_val=0),
        "tails": tails,
        "draft": validate_int(s_in.get("draft"), "hub_spec.draft", min_val=0),
        "chunk": validate_int(s_in.get("chunk"), "hub_spec.chunk", min_val=0),
        "o6": validate_bool(s_in.get("o6"), "hub_spec.o6"),
    }
    h = _hub_apply_ablation(base, eff_ablation)

    nr = sum(1 for op in h["ops"] if op["kind"] == "delta")
    nt = sum(1 for op in h["ops"] if op["kind"] == "readKV")
    state_bytes = sum(4 * op["heads"] * op["dk"] * op["dv"] for op in h["ops"] if op["kind"] == "delta")
    table_params = sum(t["rows"] * t["width"] for t in h["tables"])
    ranks_ok = _hub_ranks_ok(h["d"], h["tails"])

    ops_ok = all(
        (
            (op["p"] > 0 and op["heads"] > 0 and op["dk"] > 0 and op["dv"] > 0)
            if op["kind"] == "delta"
            else (
                True
                if op["kind"] == "readKV"
                else (0 < op["live"] <= op["experts"] and op["latent"] > 0 and op["width"] > 0)
            )
        )
        for op in h["ops"]
    )
    tables_ok = all(
        t["layer"] < nr + nt and t["rows"] > 0 and t["width"] > 0 and t["shards"] > 0 and t["hot"] <= t["rows"]
        for t in h["tables"]
    )
    tail_sum = sum(p[0] for p in h["tails"])
    ready = (
        h["rails"] > 0
        and h["d"] > 0
        and (nr + nt) > 0
        and h["banks"] <= nt
        and (nt == 0 or h["banks"] > 0)
        and 0 < h["chunk"] < h["vocab"]
        and (h["head"] + tail_sum == h["vocab"])
        and ranks_ok
        and ops_ok
        and tables_ok
    )

    r0 = h["tails"][0][1] if h["tails"] else 0
    lex = h["head"] * h["d"] + h["d"] * r0 + sum(p[0] * p[1] for p in h["tails"])
    op_cost = 0
    priv_total = 0
    priv_active = 0
    for op in h["ops"]:
        if op["kind"] == "delta":
            op_cost += op["heads"] * _hub_wy_ops(op["p"], op["dk"], op["dv"])
        elif op["kind"] == "feature":
            m_fac = 2 if op["square"] else 3
            router = 0 if op["experts"] == 1 else h["d"] * op["experts"]
            op_cost += 2 * (router + m_fac * op["width"] * (op["live"] * op["latent"] + op["shared"] * h["d"]))
            if op["experts"] != 1:
                priv_total += op["experts"] * m_fac * op["latent"] * op["width"]
                priv_active += op["live"] * m_fac * op["latent"] * op["width"]
    fixed_ops = 2 * lex + op_cost

    return {
        "banks": h["banks"],
        "fixed_ops": fixed_ops,
        "nr": nr,
        "nt": nt,
        "o6": h["o6"],
        "ops_length": len(h["ops"]),
        "private_ff_active": priv_active,
        "private_ff_total": priv_total,
        "ranks_ok": ranks_ok,
        "ready": ready,
        "shape": [nr, nt, state_bytes, table_params],
        "state_bytes": state_bytes,
        "table_params": table_params,
        "tied": h["tied"],
    }
