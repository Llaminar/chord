# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord

"""Leak-free Stage 1B manifest subdivision, complete-history static bucketing & tokenizer verification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from chord_v80.hub.json_strict import dumps_strict_rfc8259
from chord_v80.skill_discovery.byte_align import extract_token_raw_bytes_v80
from chord_v80.skill_discovery.dev_manifest import ALLOWED_SPLIT_KEYS_V80, FORBIDDEN_TEST_SPLIT_KEYS_V80

_TOKENIZER_PARITY_PROBES_V80: tuple[str, ...] = (
    "def add(a, b):\n    return a + b\n",
    "for i in range(10):\n    if i % 2 == 0:\n        res.append(i)\n",
    "assert fn([1, 2, 3]) == (6, {'k': 'v'})\n",
    "The quick brown fox jumps over 42 lazy dogs.\n",
    "x = '€ naïve 日本語'\n",
)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm_text(text: str) -> str:
    return " ".join(text.strip().split()).casefold()


def _connected_cal_groups(cal_rows: Sequence[Mapping[str, Any]], seed: int) -> list[list[dict[str, Any]]]:
    """Group tasks sharing EITHER normalized prompt OR normalized code into atomic duplicate components."""
    n = len(cal_rows)
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    seen_p: dict[str, int] = {}
    seen_c: dict[str, int] = {}
    for i, row in enumerate(cal_rows):
        pk = _norm_text(str(row.get("prompt", row.get("text", ""))))
        ck = " ".join(str(row.get("code", "")).strip().split())
        if pk:
            _union(i, seen_p.setdefault(pk, i))
        if ck:
            _union(i, seen_c.setdefault(ck, i))

    comp: dict[int, list[dict[str, Any]]] = {}
    for i, row in enumerate(cal_rows):
        comp.setdefault(_find(i), []).append(dict(row))
    keyed: list[tuple[str, list[dict[str, Any]]]] = []
    for grp in comp.values():
        g_sorted = sorted(grp, key=lambda r: str(r.get("task_id", "")))
        g_sig = _sha256_str(dumps_strict_rfc8259([
            (_norm_text(str(r.get("prompt", r.get("text", "")))), " ".join(str(r.get("code", "")).strip().split()))
            for r in g_sorted
        ]))
        keyed.append((_sha256_str(f"{seed}:cal:{g_sig}"), g_sorted))
    keyed.sort(key=lambda kv: kv[0])
    return [grp for _, grp in keyed]


def _pack_exact_two_way_groups(
    groups: Sequence[list[Any]], target1: int, target2: int,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Exact joint 2D bitset subset-sum DP partitioning atomic groups into (target1, target2, remainder)."""
    t1, t2 = int(target1), int(target2)
    mask2 = (1 << (t2 + 1)) - 1
    dp: list[int] = [0] * (t1 + 1)
    dp[0] = 1
    history: list[list[int]] = [dp]
    used_len = 0
    for gi, grp in enumerate(groups):
        g_sz = len(grp)
        nxt = list(dp)
        if g_sz > 0:
            if g_sz <= t2:
                for s1 in range(t1 + 1):
                    if dp[s1]:
                        nxt[s1] |= (dp[s1] << g_sz) & mask2
            if g_sz <= t1:
                for s1 in range(t1 - g_sz + 1):
                    if dp[s1]:
                        nxt[s1 + g_sz] |= dp[s1]
        dp = nxt
        history.append(dp)
        used_len = gi + 1
        if (dp[t1] >> t2) & 1:
            break
    if not ((dp[t1] >> t2) & 1):
        sizes = sorted((len(g) for g in groups), reverse=True)
        raise ValueError(
            f"No exact atomic cal_train partition exists for targets=({t1}, {t2}) "
            f"over {len(groups)} duplicate groups (top group sizes={sizes[:8]})"
        )
    c1, c2 = t1, t2
    in1: set[int] = set()
    in2: set[int] = set()
    for gi in range(used_len - 1, -1, -1):
        prev = history[gi]
        if (prev[c1] >> c2) & 1:
            continue
        g_sz = len(groups[gi])
        if c1 >= g_sz and ((prev[c1 - g_sz] >> c2) & 1):
            in1.add(gi)
            c1 -= g_sz
        else:
            in2.add(gi)
            c2 -= g_sz
    return (
        [x for gi, grp in enumerate(groups) if gi in in1 for x in grp],
        [x for gi, grp in enumerate(groups) if gi in in2 for x in grp],
        [x for gi, grp in enumerate(groups) if gi not in in1 and gi not in in2 for x in grp],
    )


def _pack_exact_one_way_groups(groups: Sequence[list[Any]], target: int) -> tuple[list[Any], list[Any]]:
    """Exact 1D bitset subset-sum DP partitioning atomic groups into (target, remainder)."""
    t, mask, dp = int(target), (1 << (int(target) + 1)) - 1, 1
    history: list[int] = [dp]
    used_len = 0
    for gi, grp in enumerate(groups):
        g_sz = len(grp)
        if 0 < g_sz <= t:
            dp |= (dp << g_sz) & mask
        history.append(dp)
        used_len = gi + 1
        if (dp >> t) & 1:
            break
    if not ((dp >> t) & 1):
        sizes = sorted((len(g) for g in groups), reverse=True)
        raise ValueError(
            f"No exact atomic wt2_train partition exists for prose_train={t} "
            f"over {len(groups)} duplicate groups (top group sizes={sizes[:8]})"
        )
    rem, chosen_idx = t, set()
    for gi in range(used_len - 1, -1, -1):
        if (history[gi] >> rem) & 1:
            continue
        chosen_idx.add(gi)
        rem -= len(groups[gi])
    return (
        [x for gi, grp in enumerate(groups) if gi in chosen_idx for x in grp],
        [x for gi, grp in enumerate(groups) if gi not in chosen_idx for x in grp],
    )


def subdivide_stage1b_dev_manifest_v80(
    manifest: Mapping[str, Any], *, seed: int = 20260902,
    source_train_n: int = 128, source_sel_n: int = 16, prose_train_n: int = 192,
) -> dict[str, Any]:
    """Deterministically subdivide authenticated dev manifest with duplicate-group preservation & leak lock."""
    splits = manifest.get("splits")
    if not isinstance(splits, Mapping):
        raise ValueError("Manifest missing 'splits' mapping")
    keys = set(splits.keys())
    forbidden = keys & FORBIDDEN_TEST_SPLIT_KEYS_V80
    if forbidden:
        raise ValueError(f"Forbidden split keys detected in Stage 1B manifest: {sorted(forbidden)}")
    if keys != ALLOWED_SPLIT_KEYS_V80:
        raise ValueError(f"Unexpected split inventory: {sorted(keys)} != {sorted(ALLOWED_SPLIT_KEYS_V80)}")

    # Verify strict cross-split disjointness across all code panels
    code_keys = ("cal_train", "donor_screen_val", "internal_val_sel", "internal_val_diag", "functional_val")
    seen_ids: dict[str, str] = {}
    for sk in code_keys:
        for row in splits[sk]:
            tid = str(row["task_id"])
            if tid in seen_ids:
                raise ValueError(f"Task ID overlap detected: task_id={tid!r} in both {seen_ids[tid]!r} and {sk!r}")
            seen_ids[tid] = sk

    cal_rows, wt2_tr = list(splits["cal_train"]), list(splits["wt2_train"])
    if len(cal_rows) < 3:
        raise ValueError(f"cal_train must have >= 3 tasks for Stage 1B subdivision, got {len(cal_rows)}")
    if len(wt2_tr) < 2:
        raise ValueError(f"wt2_train must have >= 2 docs for Stage 1B subdivision, got {len(wt2_tr)}")

    ordered_groups = _connected_cal_groups(cal_rows, seed=seed)
    n_cal = len(cal_rows)
    eff_src_tr = min(int(source_train_n), max(1, n_cal - 2))
    eff_src_sel = min(int(source_sel_n), max(1, n_cal - eff_src_tr - 1))
    source_train, source_sel, recip_cal = _pack_exact_two_way_groups(ordered_groups, eff_src_tr, eff_src_sel)

    wt2_by_norm: dict[str, list[str]] = {}
    for s in wt2_tr:
        wt2_by_norm.setdefault(_norm_text(str(s)), []).append(str(s))
    wt2_groups = [
        grp for _, grp in sorted(wt2_by_norm.items(), key=lambda kv: _sha256_str(f"{seed}:wt2_grp:{kv[0]}"))
    ]
    prose_train, prose_sel = _pack_exact_one_way_groups(wt2_groups, min(int(prose_train_n), max(1, len(wt2_tr) - 1)))

    sub_splits: dict[str, Any] = {
        "source_train": source_train, "source_sel": source_sel, "recip_cal": recip_cal,
        "cal_all": [dict(r) for r in cal_rows], "prose_train": prose_train, "prose_sel": prose_sel,
        "donor_screen_val": [dict(r) for r in splits["donor_screen_val"]],
        "internal_val_sel": [dict(r) for r in splits["internal_val_sel"]],
        "internal_val_diag": [dict(r) for r in splits["internal_val_diag"]],
        "functional_val": [dict(r) for r in splits["functional_val"]],
        "wt2_val": [str(s) for s in splits["wt2_val"]],
    }
    exposure_ledger = {
        "seed": int(seed), "functional_test_physically_absent": True,
        "counts": {k: len(v) for k, v in sub_splits.items()},
        "split_hashes": {k: _sha256_str(dumps_strict_rfc8259(v)) for k, v in sub_splits.items()},
        "source_train_task_ids": [str(r["task_id"]) for r in source_train],
        "source_sel_task_ids": [str(r["task_id"]) for r in source_sel],
        "recip_cal_task_ids": [str(r["task_id"]) for r in recip_cal],
    }
    return {"splits": sub_splits, "exposure_ledger": exposure_ledger}


def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


def _resolve_tokenizer_json_path_v80(tokenizer: Any, *, revision: str | None = None) -> Path | None:
    """Resolve authenticated on-disk ``tokenizer.json`` path (init_kwargs, local dir, or HF cache)."""
    init_kw = getattr(tokenizer, "init_kwargs", None)
    if isinstance(init_kw, Mapping):
        tf_path = init_kw.get("tokenizer_file")
        if isinstance(tf_path, (str, Path)) and _safe_is_file(Path(tf_path)):
            return Path(tf_path)
    name_or_path = getattr(tokenizer, "name_or_path", None)
    if isinstance(name_or_path, (str, Path)) and str(name_or_path).strip():
        local_tj = Path(name_or_path) / "tokenizer.json"
        if _safe_is_file(local_tj):
            return local_tj
        try:
            from huggingface_hub import try_to_load_from_cache  # type: ignore[import-untyped]

            cached = try_to_load_from_cache(str(name_or_path), "tokenizer.json", revision=revision)
            if isinstance(cached, (str, Path)) and _safe_is_file(Path(cached)):
                return Path(cached)
        except Exception:
            pass
    return None


def _norm_merges_v80(merges: Any) -> list[tuple[str, ...]]:
    return [tuple(x.split(" ")) if isinstance(x, str) else tuple(str(p) for p in x) for x in (merges or [])]


def _strip_trim_offsets_v80(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        is_bl = obj.get("type") == "ByteLevel"
        return {k: _strip_trim_offsets_v80(v) for k, v in obj.items() if not (is_bl and k == "trim_offsets")}
    if isinstance(obj, list):
        return [_strip_trim_offsets_v80(v) for v in obj]
    return obj


def _norm_model_meta_v80(mod: Mapping[str, Any]) -> dict[str, Any]:
    return {
        k: (v or "" if k in ("continuing_subword_prefix", "end_of_word_suffix") else v)
        for k, v in mod.items() if k not in ("vocab", "merges")
    }


def _added_flags_v80(e: Mapping[str, Any]) -> tuple[bool, bool, bool, bool, bool]:
    return (
        bool(e.get("single_word", False)), bool(e.get("lstrip", False)), bool(e.get("rstrip", False)),
        bool(e.get("normalized", False)), bool(e.get("special", False)),
    )


def _verify_tokenizer_matches_file_v80(tokenizer: Any, tj_path: Path, role: str) -> None:
    """Bind live runtime tokenizer state (backend JSON, model params, pre_tokenizer, added_tokens) to disk."""
    bt = getattr(tokenizer, "backend_tokenizer", None)
    if bt is None or not callable(getattr(bt, "to_str", None)):
        raise ValueError(f"{role} tokenizer missing callable backend_tokenizer.to_str() for file binding")
    file_json = json.loads(tj_path.read_bytes().decode("utf-8"))
    bt_json = json.loads(str(bt.to_str()))
    f_mod = file_json.get("model") if isinstance(file_json, Mapping) else None
    if not (isinstance(f_mod, Mapping) and isinstance(f_mod.get("vocab"), Mapping)):
        if bt_json != file_json:
            raise ValueError(f"{role} live backend_tokenizer JSON does not match {tj_path.name}")
        return
    b_mod = bt_json.get("model") if isinstance(bt_json, Mapping) else None
    if not isinstance(b_mod, Mapping) or b_mod.get("vocab") != f_mod["vocab"]:
        raise ValueError(f"{role} live backend model.vocab does not match {tj_path.name}")
    if "merges" in f_mod and _norm_merges_v80(b_mod.get("merges")) != _norm_merges_v80(f_mod["merges"]):
        raise ValueError(f"{role} live backend model.merges does not match {tj_path.name}")
    if _norm_model_meta_v80(b_mod) != _norm_model_meta_v80(f_mod):
        raise ValueError(f"{role} live backend model parameters do not match {tj_path.name}")
    if bt_json.get("normalizer") != file_json.get("normalizer"):
        raise ValueError(f"{role} live backend normalizer does not match {tj_path.name}")
    if file_json.get("pre_tokenizer") is not None and (
        _strip_trim_offsets_v80(bt_json.get("pre_tokenizer"))
        != _strip_trim_offsets_v80(file_json.get("pre_tokenizer"))
    ):
        raise ValueError(f"{role} live backend pre_tokenizer does not match {tj_path.name}")
    if file_json.get("post_processor") is not None and bt_json.get("post_processor") != file_json.get("post_processor"):
        raise ValueError(f"{role} live backend post_processor does not match {tj_path.name}")
    f_dec, b_dec = file_json.get("decoder"), bt_json.get("decoder")
    if isinstance(f_dec, Mapping) and (not isinstance(b_dec, Mapping) or b_dec.get("type") != f_dec.get("type")):
        raise ValueError(f"{role} live backend decoder type does not match {tj_path.name}")
    cfg_path = tj_path.parent / "tokenizer_config.json"
    cfg_json: Mapping[str, Any] = json.loads(cfg_path.read_bytes().decode("utf-8")) if _safe_is_file(cfg_path) else {}
    file_vocab: dict[str, int] = {str(k): int(v) for k, v in f_mod["vocab"].items()}
    file_added_meta: dict[str, tuple[bool, bool, bool, bool, bool]] = {}
    for a in file_json.get("added_tokens") or []:
        if isinstance(a, Mapping) and "content" in a and "id" in a:
            file_vocab[str(a["content"])] = int(a["id"])
            file_added_meta[str(a["content"])] = _added_flags_v80(a)
    for k_id, v_tok in (cfg_json.get("added_tokens_decoder") or {}).items():
        if isinstance(v_tok, Mapping) and "content" in v_tok:
            file_vocab[str(v_tok["content"])] = int(k_id)
            file_added_meta[str(v_tok["content"])] = _added_flags_v80(v_tok)
    if hasattr(tokenizer, "get_vocab") and {str(k): int(v) for k, v in tokenizer.get_vocab().items()} != file_vocab:
        raise ValueError(f"{role} live get_vocab() does not match {tj_path.name}")
    for a in bt_json.get("added_tokens") or []:
        if isinstance(a, Mapping) and "content" in a and "id" in a:
            c_str = str(a["content"])
            if file_vocab.get(c_str) != int(a["id"]):
                raise ValueError(f"{role} live added_tokens entry {c_str!r} does not match {tj_path.name}")
            got_f = _added_flags_v80(a)
            exp_f = file_added_meta.get(c_str)
            if (exp_f is not None and got_f != exp_f) or (exp_f is None and got_f[:4] != (False, False, False, False)):
                raise ValueError(f"{role} live added_tokens flags for {c_str!r} do not match {tj_path.name}")
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        if int(eos_id) not in set(file_vocab.values()):
            raise ValueError(f"{role} eos_token_id={eos_id} not present in {tj_path.name}")
        eos_tok = getattr(tokenizer, "eos_token", None)
        if isinstance(eos_tok, str) and file_vocab.get(eos_tok) != int(eos_id):
            raise ValueError(f"{role} eos_token {eos_tok!r} -> {file_vocab.get(eos_tok)} != eos_token_id={eos_id}")
    for cfg_k, id_attr in (("eos_token", "eos_token_id"), ("bos_token", "bos_token_id"), ("pad_token", "pad_token_id")):
        if cfg_k not in cfg_json:
            continue
        raw_t = cfg_json[cfg_k]
        tok_s = raw_t["content"] if isinstance(raw_t, Mapping) and "content" in raw_t else raw_t
        got_id = getattr(tokenizer, id_attr, None)
        if isinstance(tok_s, str) and tok_s in file_vocab:
            if got_id != file_vocab[tok_s]:
                raise ValueError(f"{role} {id_attr}={got_id} != {cfg_k} id {file_vocab[tok_s]} in config")
        elif tok_s is None and got_id is not None:
            raise ValueError(f"{role} {id_attr}={got_id} != None in tokenizer_config.json")


def compute_tokenizer_digest_v80(tokenizer: Any, *, revision: str | None = None) -> tuple[str, str]:
    """Compute canonical SHA-256 digest of a tokenizer (``tokenizer.json`` file, backend JSON, or vocab+specials)."""
    tj_path = _resolve_tokenizer_json_path_v80(tokenizer, revision=revision)
    if tj_path is not None:
        return hashlib.sha256(tj_path.read_bytes()).hexdigest(), "tokenizer_json_file"
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None and callable(getattr(backend, "to_str", None)):
        return _sha256_str(str(backend.to_str())), "backend_tokenizer_json"
    vocab_part = (
        sorted((str(k), int(v)) for k, v in tokenizer.get_vocab().items()) if hasattr(tokenizer, "get_vocab") else None
    )
    payload = {
        "vocab_size": int(getattr(tokenizer, "vocab_size", -1)), "merges": getattr(tokenizer, "bpe_ranks", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None), "vocab": vocab_part,
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "all_special_ids": [int(x) for x in getattr(tokenizer, "all_special_ids", []) if x is not None],
        "probes": [list(tokenizer.encode(p, add_special_tokens=False)) for p in _TOKENIZER_PARITY_PROBES_V80],
    }
    return _sha256_str(dumps_strict_rfc8259(payload)), "canonical_vocab_specials"


def verify_identical_tokenizers_v80(
    tok_teacher: Any, tok_student: Any, *,
    vocab_size_teacher: int | None = None, vocab_size_student: int | None = None,
    expected_tokenizer_sha256: str | None = None, allow_synthetic_probe_fallback: bool = False,
    teacher_revision: str | None = None, student_revision: str | None = None,
) -> dict[str, Any]:
    """Authenticate exact tokenizer equivalence (file-bound live backend, IDs, specials, full vocab, probes)."""
    vt = int(vocab_size_teacher) if vocab_size_teacher is not None else int(getattr(tok_teacher, "vocab_size", -1))
    vs = int(vocab_size_student) if vocab_size_student is not None else int(getattr(tok_student, "vocab_size", -1))
    if vt < 1 or vt != vs:
        raise ValueError(f"Tokenizer vocab_size mismatch for token KD: teacher={vt} != student={vs}")
    for attr in ("eos_token_id", "bos_token_id", "pad_token_id"):
        if getattr(tok_teacher, attr, None) != getattr(tok_student, attr, None):
            raise ValueError(f"Tokenizer {attr} mismatch for token KD")
    sp_t = [int(x) for x in getattr(tok_teacher, "all_special_ids", []) if x is not None]
    sp_s = [int(x) for x in getattr(tok_student, "all_special_ids", []) if x is not None]
    if sp_t != sp_s:
        raise ValueError(f"Tokenizer all_special_ids mismatch: {sp_t} != {sp_s}")
    if hasattr(tok_teacher, "get_vocab") and hasattr(tok_student, "get_vocab"):
        if tok_teacher.get_vocab() != tok_student.get_vocab():
            raise ValueError("Tokenizer full vocabulary mapping mismatch for token KD")
    for probe in _TOKENIZER_PARITY_PROBES_V80:
        if list(tok_teacher.encode(probe, add_special_tokens=False)) != list(
            tok_student.encode(probe, add_special_tokens=False)
        ):
            raise ValueError(f"Tokenizer encoding mismatch on probe {probe[:24]!r}")
    tj_t = _resolve_tokenizer_json_path_v80(tok_teacher, revision=teacher_revision)
    tj_s = _resolve_tokenizer_json_path_v80(tok_student, revision=student_revision)
    sha_t, src_t = compute_tokenizer_digest_v80(tok_teacher, revision=teacher_revision)
    sha_s, src_s = compute_tokenizer_digest_v80(tok_student, revision=student_revision)
    authentic_sources = ("tokenizer_json_file", "backend_tokenizer_json")
    if (not allow_synthetic_probe_fallback) and (src_t not in authentic_sources or src_s not in authentic_sources):
        raise ValueError(
            "Live token KD requires authentic serialized tokenizer specs "
            f"(tokenizer.json or backend_tokenizer.to_str()), got teacher={src_t!r}, student={src_s!r}"
        )
    bt_t, bt_s = getattr(tok_teacher, "backend_tokenizer", None), getattr(tok_student, "backend_tokenizer", None)
    has_bt_t = bt_t is not None and callable(getattr(bt_t, "to_str", None))
    has_bt_s = bt_s is not None and callable(getattr(bt_s, "to_str", None))
    if (not allow_synthetic_probe_fallback) and (not (has_bt_t and has_bt_s)):
        raise ValueError("Live token KD requires both tokenizers to expose callable backend_tokenizer.to_str()")
    if sha_t != sha_s:
        raise ValueError(f"Tokenizer canonical digest mismatch: teacher={sha_t[:16]} != student={sha_s[:16]}")
    if has_bt_t and has_bt_s and str(bt_t.to_str()) != str(bt_s.to_str()):
        raise ValueError("Tokenizer live backend_tokenizer JSON mismatch for token KD")
    if tj_t is not None and (not allow_synthetic_probe_fallback or has_bt_t):
        _verify_tokenizer_matches_file_v80(tok_teacher, tj_t, "teacher")
    if tj_s is not None and (not allow_synthetic_probe_fallback or has_bt_s):
        _verify_tokenizer_matches_file_v80(tok_student, tj_s, "student")
    pinned_ok = False
    if expected_tokenizer_sha256 is not None:
        exp_clean = str(expected_tokenizer_sha256).strip().lower()
        if sha_s != exp_clean:
            raise ValueError(f"Tokenizer digest {sha_s} ({src_s}) != pinned expected_tokenizer_sha256 {exp_clean}")
        pinned_ok = True
    return {
        "identical": True, "vocab_size": vt, "eos_token_id": getattr(tok_student, "eos_token_id", None),
        "n_probes_verified": len(_TOKENIZER_PARITY_PROBES_V80), "teacher_tokenizer_sha256": sha_t,
        "student_tokenizer_sha256": sha_s, "digest_source": src_s if src_t == src_s else f"{src_t}/{src_s}",
        "pinned_sha256_verified": bool(pinned_ok),
    }


def _round_bucket(length: int, step: int) -> int:
    s = max(1, int(step))
    return max(2, ((max(2, int(length)) + s - 1) // s) * s)


def _lookup_raw_bytes(rb_map: Sequence[bytes | None] | Mapping[int, bytes | None] | None, tid: int) -> bytes | None:
    if rb_map is None:
        return None
    return rb_map.get(tid, None) if isinstance(rb_map, Mapping) else (rb_map[tid] if 0 <= tid < len(rb_map) else None)


def pack_complete_code_buckets_v80(
    pairs: Sequence[tuple[str, str]], tokenizer: Any, *, device: torch.device,
    max_prompt_tokens: int = 384, max_completion_tokens: int = 256, max_scored_positions: int | None = None,
    append_eos: bool = True, bucket_step: int = 32,
    raw_bytes_map: Sequence[bytes | None] | Mapping[int, bytes | None] | None = None,
    fail_on_truncation: bool = False, seed: int = 20260902,
) -> dict[str, Any]:
    """Pack complete prompt+completion histories with explicit EOS, zero silent truncation & static buckets."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    pad_raw, eos_raw = getattr(tokenizer, "pad_token_id", None), getattr(tokenizer, "eos_token_id", None)
    pad_id = int(pad_raw) if pad_raw is not None else (int(eos_raw) if eos_raw is not None else 0)
    eos_id = int(eos_raw) if eos_raw is not None else None
    v_sz = int(getattr(tokenizer, "vocab_size", 0))
    rb_map = raw_bytes_map if raw_bytes_map is not None else (
        extract_token_raw_bytes_v80(tokenizer, v_sz) if v_sz > 0 else {}
    )
    encoded: list[tuple[list[int], list[int], bool]] = []
    truncation_events = eos_events = unmappable_byte_events = 0
    max_raw_len = 2

    for p_txt, c_txt in pairs:
        p_ids = [int(t) for t in tokenizer.encode(p_txt, add_special_tokens=False)]
        c_ids = [int(t) for t in tokenizer.encode(c_txt, add_special_tokens=False)]
        already_eos = bool(eos_id is not None and c_ids and c_ids[-1] == eos_id)
        preserve_eos = bool((append_eos or already_eos) and eos_id is not None and int(max_completion_tokens) >= 1)
        c_body = c_ids[:-1] if (preserve_eos and already_eos) else c_ids
        max_c = max(0, int(max_completion_tokens) - 1) if preserve_eos else int(max_completion_tokens)
        if len(p_ids) > int(max_prompt_tokens) or len(c_body) > max_c:
            truncation_events += 1
            if fail_on_truncation:
                raise ValueError(
                    f"Sequence exceeds Stage 1B complete-history caps: prompt={len(p_ids)}/{max_prompt_tokens}, "
                    f"completion={len(c_body) + int(preserve_eos)}/{max_completion_tokens}"
                )
            p_ids, c_body = p_ids[-int(max_prompt_tokens) :], c_body[:max_c]
        c_ids = (c_body + [int(eos_id)]) if preserve_eos else c_body  # type: ignore[arg-type]
        if not p_ids and not c_ids:
            c_ids = [pad_id]
        survived_eos = bool(eos_id is not None and c_ids and c_ids[-1] == eos_id)
        if survived_eos:
            eos_events += 1
        max_raw_len = max(max_raw_len, len(p_ids) + len(c_ids))
        encoded.append((p_ids, c_ids, survived_eos))

    seq_len = _round_bucket(max_raw_len, bucket_step)
    id_rows, attn_rows, comp_rows, full_rows = [], [], [], []
    scored_tokens = scored_bytes = 0

    for i, (p_ids, c_ids, _has_eos) in enumerate(encoded):
        full = p_ids + c_ids
        l_tot = len(full)
        pad_n = seq_len - l_tot
        id_rows.append(full + [pad_id] * pad_n)
        attn_rows.append([1] * l_tot + [0] * pad_n)
        f_row = [0.0] * seq_len
        c_row = [0.0] * seq_len
        c_start = len(p_ids)
        pos_list = list(range(max(1, c_start), l_tot))
        for pos in pos_list:
            f_row[pos] = 1.0
            scored_tokens += 1
            raw_b = _lookup_raw_bytes(rb_map, full[pos])
            if raw_b is None:
                if eos_id is None or full[pos] != eos_id:
                    unmappable_byte_events += 1
            else:
                scored_bytes += len(raw_b)

        if max_scored_positions is not None and len(pos_list) > int(max_scored_positions):
            k_lim = int(max_scored_positions)
            eos_pos = pos_list[-1]
            interior = pos_list[:-1]
            chosen = sorted(
                interior,
                key=lambda p: _sha256_str(f"{seed}:pos:{i}:{p}"),
            )[: max(0, k_lim - 1)]
            w_int = float(len(interior)) / float(max(1, len(chosen)))
            for p in chosen:
                c_row[p] = w_int
            c_row[eos_pos] = 1.0
        else:
            for pos in pos_list:
                c_row[pos] = 1.0
        comp_rows.append(c_row)
        full_rows.append(f_row)

    return {
        "input_ids": torch.tensor(id_rows, dtype=torch.int64, device=device),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.int64, device=device),
        "completion_mask": torch.tensor(comp_rows, dtype=torch.float32, device=device),
        "full_completion_mask": torch.tensor(full_rows, dtype=torch.float32, device=device),
        "seq_len": int(seq_len), "scored_tokens": int(scored_tokens), "scored_bytes": int(scored_bytes),
        "eos_events": int(eos_events), "truncation_events": int(truncation_events),
        "unmappable_byte_events": int(unmappable_byte_events),
    }


def make_balanced_stage1b_batches_v80(
    pairs: Sequence[tuple[str, str]], tokenizer: Any, *, batch_size: int, device: torch.device,
    seed: int = 20260902, max_prompt_tokens: int = 384, max_completion_tokens: int = 256,
    max_scored_positions: int | None = 32, append_eos: bool = True, bucket_step: int = 32,
    raw_bytes_map: Sequence[bytes | None] | Mapping[int, bytes | None] | None = None,
    fail_on_truncation: bool = False,
) -> tuple[list[tuple[Tensor, Tensor, Tensor, Tensor]], dict[str, int]]:
    """Build deterministic balanced training batches using masked padding (ZERO tail wraparound!)."""
    if not pairs:
        raise ValueError("pairs must be non-empty")
    bsz = max(1, int(batch_size))
    ordered = [pairs[i] for i in sorted(range(len(pairs)), key=lambda idx: _sha256_str(f"{seed}:b:{idx}"))]
    pk_all = pack_complete_code_buckets_v80(
        ordered, tokenizer, device=device, max_prompt_tokens=max_prompt_tokens,
        max_completion_tokens=max_completion_tokens, max_scored_positions=max_scored_positions,
        append_eos=append_eos, bucket_step=bucket_step, raw_bytes_map=raw_bytes_map,
        fail_on_truncation=fail_on_truncation, seed=seed,
    )
    n_tot, seq_len = len(ordered), int(pk_all["seq_len"])
    pad_raw, eos_raw = getattr(tokenizer, "pad_token_id", None), getattr(tokenizer, "eos_token_id", None)
    pad_id = int(pad_raw) if pad_raw is not None else (int(eos_raw) if eos_raw is not None else 0)
    batches: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    for start in range(0, n_tot, bsz):
        end = min(n_tot, start + bsz)
        ids_b, att_b, msk_b = (
            pk_all["input_ids"][start:end], pk_all["attention_mask"][start:end], pk_all["completion_mask"][start:end]
        )
        if end - start < bsz:
            rem = bsz - (end - start)
            ids_b = torch.cat([ids_b, torch.full((rem, seq_len), pad_id, dtype=torch.int64, device=device)], dim=0)
            att_b = torch.cat([att_b, torch.zeros((rem, seq_len), dtype=torch.int64, device=device)], dim=0)
            msk_b = torch.cat([msk_b, torch.zeros((rem, seq_len), dtype=torch.float32, device=device)], dim=0)
        batches.append((
            ids_b[:, :-1].contiguous(), ids_b[:, 1:].contiguous(),
            msk_b[:, 1:].contiguous(), att_b[:, :-1].contiguous(),
        ))
    return batches, {
        "n_examples": int(n_tot), "n_batches": len(batches), "seq_len": int(seq_len),
        "scored_tokens": int(pk_all["scored_tokens"]), "scored_bytes": int(pk_all["scored_bytes"]),
        "eos_events": int(pk_all["eos_events"]), "truncation_events": int(pk_all["truncation_events"]),
        "unmappable_byte_events": int(pk_all["unmappable_byte_events"]),
    }
