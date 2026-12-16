# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Run with python3 -B -Werror test_tasks_local.py, including on a bare CPU."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import random
import re

if __package__:
    from . import tasks as t
else:
    import tasks as t


def check_vocab():
    banks = (t.KEYS, t.VALUES, t.B_POOL, t.FILLERS, t.CODES, t.REC, t.QRY,
             t.ACTIVE, t.PASSIVE, (t.RECEIVED, t.FROM, t.SEP, t.CTX0, t.CTX1,
             t.A, t.B, t.RED, t.BLUE, t.NEG, t.POS, t.OP_COUNT, t.OP_MEAN, t.ENTER,
             t.DISTRACT, t.INNER, t.RESUME, t.RESET, t.COMMIT, t.Q_HOP1, t.Q_HOP2),
             t.COUNTS, (t.EMPTY,), t.MEAN_IDS)
    used = sorted(x for bank in banks for x in bank)
    assert used == list(range(len(used))) and len(used) == 146 < t.VOCAB_SYNTH == 160
    assert t.VOCAB_SYNTH % 32 == 0 and len(t.KEYS) == 32
    assert len(t.REC) == len(t.QRY) == 16
    assert all(len(b) == 8 for b in (t.VALUES, t.B_POOL, t.C_POOL, t.CODES))
    assert t.SPAN == 60 and t.W_SYNTH == 16 and t.L_SYNTH == 4
    assert t.W_PROSE == 64 and t.L_PROSE * (t.W_PROSE - 1) == 378
    for fn in (t.t1, t.t2, t.t3, t.t4, t.t5):
        try:
            fn(123, gap=79)
        except AssertionError:
            continue
        raise AssertionError("short gap accepted")


def bounds(ep, before, query, high=112):
    assert all(type(x) is int and 0 <= x < t.VOCAB_SYNTH for x in ep.ids + (ep.target,))
    assert 60 < 80 <= ep.gap <= high
    assert len(ep.ids) == before + ep.gap + query
    assert set(ep.ids[before:-query]) <= set(t.FILLERS)


def check_lookup():
    seen = [set() for _ in range(4)]
    for seed in range(512):
        m = (16, 24, 32)[seed % 3]
        for oldest, gap, length in ((False, None, None), (True, 96, None),
                                    (True, 96, 384), (True, None, 384)):
            size = 24 if length else m
            e = t.t1(seed, size, gap, oldest, length)
            start = len(e.ids) - 1 - e.gap - 2 * size
            assert start >= 0 and set(e.ids[:start]) <= set(t.FILLERS)
            if length:
                assert len(e.ids) == length
            bounds(e, start + 2 * size, 1, 335 if length else 128)
            if gap is not None:
                assert e.gap == gap
            table = e.ids[start:start+2*size]
            mapping = dict(zip(table[::2], table[1::2]))
            assert len(mapping) == size and mapping.keys() <= set(t.KEYS)
            assert set(mapping.values()) <= set(t.VALUES)
            assert mapping[e.ids[-1]] == e.target and not e.query_pos and not e.targets
            assert not oldest or e.ids[-1] == table[0]
            seen[0].add(e.target)
            if not length and gap is None:
                seen[1].add(e.gap)
        rev, fwd = t.t2(seed), t.t2(seed, reverse=False)
        assert rev.ids[:6] == fwd.ids[32:38] and rev.ids[30:38] == fwd.ids[:8]
        assert rev.ids[6:30] == fwd.ids[8:32] and rev.ids[38:] == fwd.ids[38:]
        assert set(rev.ids[6:30]) <= set(t.FILLERS)
        assert max(rev.t1_pos) < min(rev.t2_pos)
        assert max(fwd.t2_pos) < min(fwd.t1_pos)
        for e in (rev, fwd):
            fork = t.t2_fork(e)
            assert t.t2_fork(fork) == e
            assert {i for i, (a, b) in enumerate(zip(e.ids, fork.ids)) if a != b} == set(e.t1_pos)
            for x in (e, fork):
                bounds(x, 38, 2)
                ids = x.ids
                assert ids[-1] == t.A
                one = {ids[i-2]: ids[i] for i in x.t1_pos}
                two = {ids[i-1]: ids[i] for i in x.t2_pos}
                assert len(one) == len(set(one.values())) == 2
                assert len(two) == len(set(two.values())) == 4
                assert set(one) == {t.CTX0, t.CTX1} and set(one.values()) <= two.keys()
                assert two.keys() <= set(t.B_POOL) and set(two.values()) <= set(t.C_POOL)
                for j, i in enumerate(x.t1_pos):
                    assert ids[i-2:i] == ((t.CTX0, t.CTX1)[j], t.A)
                    assert ids[i] == ids[x.t2_pos[j]-1]
                assert not {t.Q_HOP1, t.Q_HOP2}.intersection(ids)
                assert t.t2_intermediate(x) == one[ids[-2]]
                assert x.target == two[one[ids[-2]]]
                other = (one.keys() - {ids[-2]}).pop()
                assert x.target != x.alt_target == two[one[other]]
        seen[2].add(rev.target)
        seen[3].add(rev.gap)
    assert seen == [set(t.VALUES), set(range(80, 129)), set(t.C_POOL), set(range(80, 113))]
    # Verify multi-query T1 training episodes and mixed-mode T2 training batch parity.
    for m in (4, 8, 16, 24, 32):
        for gap in (0, 8, 96, 128):
            n = min(m, 8)
            ep = t.t1_train(1000 + m * 31 + gap, m, gap, queries=n)
            assert len(ep.ids) == 2 * m + gap + 3*n - 2
            assert ep.query_pos == tuple(2 * m + gap + 3 * r for r in range(n))
            assert len(ep.targets) == n and ep.targets[0] == ep.target
            table = ep.ids[:2 * m]
            mapping = dict(zip(table[::2], table[1::2]))
            qkeys = [ep.ids[p] for p in ep.query_pos]
            assert len(set(qkeys)) == n
            for r, (p, y) in enumerate(zip(ep.query_pos, ep.targets)):
                assert mapping[ep.ids[p]] == y
                if r > 0:
                    assert ep.ids[p - 1] in t.FILLERS
                    assert ep.ids[p - 2] == ep.targets[r - 1]
    for rev_flag in (True, False):
        for between in (0, 12, 24):
            for gap in (0, 10, 96):
                batch = [t.t2(2000 + i, rev_flag, gap=gap, between=between,
                              mode=("hop2", "hop2", "hop2", "hop1", "hop2_only")[i % 5],
                              allow_short=True) for i in range(15)]
                assert len({len(e.ids) for e in batch}) == 1
                assert len(batch[0].ids) == 17 + between + gap
                for e in batch:
                    if e.ids[-3] == t.Q_HOP1:
                        assert e.target in t.B_POOL and e.ids[-1] == t.A
                    elif e.ids[-2] == t.Q_HOP2:
                        assert e.target in t.C_POOL and e.ids[-1] in t.B_POOL
                    else:
                        assert e.target in t.C_POOL and e.ids[-1] == t.A and e.ids[-3] in t.FILLERS


def check_training():
    # Recreate independent, identically seeded training streams for both arms.
    for offset, task in enumerate(("T1", "T2_rev", "T2_fwd", "T3", "T4", "T5")):
        seed = 4099 + offset
        left, right = random.Random(seed), random.Random(seed)
        sizes, gaps = set(), set()
        for step in range(100):
            start = seed*(1 << 32) + 8*step
            batch = t.synthetic_batch(task, start, 8, left)
            assert batch == t.synthetic_batch(task, start, 8, right)
            assert len(batch) == 8 and len({len(e.ids) for e in batch}) == 1
            for e in batch:
                gaps.add(e.gap > t.SPAN)
                assert max(e.ids + (e.target,)) < t.VOCAB_SYNTH
                if task == "T1":
                    m = (e.query_pos[0]-e.gap)//2
                    sizes.add(m)
                    assert len(e.targets) == min(8, m)
                elif task.startswith("T2"):
                    assert not {t.Q_HOP1, t.Q_HOP2}.intersection(e.ids)
                    assert (max(e.t1_pos) < min(e.t2_pos)) == (task == "T2_rev")
                    assert e.ids[-2] in (t.CTX0, t.CTX1) and e.ids[-1] == t.A
                    assert len(e.ids)-max(*e.t1_pos, *e.t2_pos)-3 == e.gap
                    two = {e.ids[i-1]: e.ids[i] for i in e.t2_pos}
                    assert two[t.t2_intermediate(e)] == e.target
                    assert two[t.t2_intermediate(t.t2_fork(e))] == e.alt_target
                elif task == "T3":
                    assert e.pair in t.TRAIN_PAIRS and e.pair not in t.TEST_PAIRS
                    assert set(e.ids[:10]).isdisjoint(e.ids[-5:])
            if task == "T3":
                for x, y in zip(batch[::2], batch[1::2]):
                    assert x.ids[:-5] == y.ids[:-5] and x.target != y.target
        assert gaps == {False, True}
        if task == "T1":
            assert sizes == {4, 8, 16, 24, 32}


def check_roles():
    train, test = set(t.TRAIN_PAIRS), set(t.TEST_PAIRS)
    assert train.isdisjoint(test) and train | test == set(combinations(range(16), 2))
    assert len(test) == 32 and len(train) == 88
    assert len(set(w for pair in t.ROLES for w in pair)) == 32
    assert len(set(w for pair in t.RELATIONS for w in pair)) == 8
    for held, bank, degree in ((False, train, 11), (True, test, 4)):
        assert Counter(i for p in bank for i in p) == {i: degree for i in range(16)}
        for pair, rel, far, seed in product(sorted(bank), range(4), (False, True), range(2)):
            x, y = t.t3_pair(seed, far, held, pair=pair, relation=rel)
            assert x.ids[:-5] == y.ids[:-5] and x.target != y.target
            assert x.ids[-5] == y.ids[-1] and x.ids[-1] == y.ids[-5]
            for e in (x, y):
                if far:
                    bounds(e, 10, 5)
                else:
                    assert len(e.ids) == 15 and e.gap == 0
                assert set(e.ids[:10]).isdisjoint(e.ids[-5:])
                dst, received, noun, prep, src = e.ids[-5:]
                assert (received, noun, prep) == (t.RECEIVED, t.PASSIVE[rel], t.FROM)
                a, b = t.QRY.index(src), t.QRY.index(dst)
                assert tuple(sorted((a, b))) == pair == e.pair
                lookup = {}
                for i in (0, 5):
                    u, verb, v, sep, code = e.ids[i:i+5]
                    assert verb == t.ACTIVE[rel] and sep == t.SEP and code in t.CODES
                    lookup[t.REC.index(u), t.REC.index(v)] = code
                assert lookup[a, b] == e.target != lookup[b, a]


def arithmetic(e):
    bounds(e, 12, 2)
    op, color = e.ids[-2:]
    assert color in (t.RED, t.BLUE) and op in (t.OP_COUNT, t.OP_MEAN)
    assert set(e.ids[:12:2]) <= {t.RED, t.BLUE} and set(e.ids[1:12:2]) <= {t.NEG, t.POS}
    signs = [1 if s == t.POS else -1 for c, s in zip(e.ids[:12:2], e.ids[1:12:2]) if c == color]
    n = len(signs)
    answer = Fraction(sum(signs), n) if n else None
    if op == t.OP_COUNT:
        assert e.target == t.COUNTS[n]
    elif n:
        assert t.MEANS[t.MEAN_IDS.index(e.target)] == answer
    else:
        assert e.target == t.EMPTY
    return n, answer


def check_arithmetic():
    coverage = set()
    for n in range(7):
        for i, signs in enumerate(product((-1, 1), repeat=n)):
            for op in (t.OP_COUNT, t.OP_MEAN):
                e = t.t4(i, signs=signs, op=op)
                count, answer = arithmetic(e)
                assert count == n
                if n:
                    assert answer == Fraction(sum(signs), n)
                    coverage.add(answer)
    assert coverage == set(t.MEANS) == {Fraction(s, n) for n in range(1, 7)
                                       for s in range(-n, n+1, 2)}
    assert len(coverage) == 13
    modes = set()
    for i in range(2048):
        e = t.t4(i)
        modes.add((e.ids[-2], *arithmetic(e)))
        for op in (t.OP_COUNT, t.OP_MEAN):
            x, y = t.t4_duplicates(i, op)
            assert x.ids[12:] == y.ids[12:]
            assert arithmetic(x) == (2, 0) and arithmetic(y) == (4, 0)
    assert len(modes) == 2 * sum(range(1, 8))
    # LCM(1,..,7) cycles give exact conditional balance for all sign totals.
    frequencies = Counter()
    for i in range(420*14):
        e = t.t4_training(i, 96)
        n, q = arithmetic(e)
        frequencies[e.ids[-2], n, q] += 1
        if i % 210 in (0, 8):
            assert (e, t.t4_training(i+1, 96)) == t.t4_duplicates(2*i, e.ids[-2], 96)
    assert frequencies.keys() == modes
    assert all(k == 420//(n+1) for (_, n, _), k in frequencies.items())


def check_forks():
    assert len(t.FORKS) == 7
    for seed in range(256):
        prefix = t.t5(seed, "inner_A").ids[:-2]
        for name, query in t.FORKS.items():
            e = t.t5(seed, name)
            assert e.ids == prefix + query
            bounds(e, 9, 2)
            a, x, b, y, enter, a2, z, distract, d = prefix[:9]
            assert (a, b, enter, a2, distract) == (t.A, t.B, t.ENTER, t.A, t.DISTRACT)
            assert {x, y, z, d} <= set(t.VALUES) and x != z
            assert e.target == dict(inner_A=z, resume_A=x, resume_B=y, reset_A=t.EMPTY,
                                    reset_B=t.EMPTY, commit_A=z, commit_B=y)[name]
            if name.startswith("reset"):
                edit = t.t5(seed, name, changed=True)
                assert edit.target == t.EMPTY and edit.ids[7:] == e.ids[7:]
                for i, delta in ((1, 1), (3, 2), (6, 1)):
                    assert edit.ids[i] == t.VALUES[(t.VALUES.index(e.ids[i])+delta) % 8]


def check_stories():
    pairs = t.build_counterfactual_pairs()
    assert set(pairs) == {"near_far", "mid_far", "deep_far"}
    banned = {v for row in t.ACTIONS for v in row} | set(
        "gift gifts give giveaway giving bring send hand pass lend offer took take got receive".split())
    for level, stories in pairs.items():
        assert len(stories) == len({p.original for p in stories}) == 100
        assert {s for p in stories for s in (p.name_a, p.name_b)} == set(t.NAMES)
        for p in stories:
            a, b = p.name_a, p.name_b
            assert a != b and p.original.count(a) == p.original.count(b) == 1
            assert p.original.replace(a, "#").replace(b, a).replace("#", b) == p.edited
            assert p.original.split(".", 1)[1] == p.edited.split(".", 1)[1]
            assert p.original.split(".", 1)[1].startswith(p.filler + " Later,")
            assert p.original.endswith("pointed right at")
            assert a.lower() not in p.filler.lower() and b.lower() not in p.filler.lower()
            assert set(re.findall("[a-z]+", p.filler.lower())).isdisjoint(banned)
            assert len(re.findall(r"\w+|[^\w\s]", p.filler)) == p.gap
            assert p.gap == t.TIERS[level]
    for near, mid, deep in zip(*pairs.values()):
        base = near.original.replace(near.filler, "")
        assert mid.original.replace(mid.filler, "") == base
        assert deep.original.replace(deep.filler, "") == base


def digest():
    h = sha256()
    for i in range(128):
        for obj in (t.t1(i), t.t2(i), t.t2(i, False), t.t3(i), t.t3_pair(i, False, True),
                    t.t4(i), t.t4_training(i, 96), t.t4_duplicates(i, t.OP_COUNT),
                    t.t5(i), t.t5(i, "reset_A", True)):
            h.update(repr(obj).encode())
    h.update(repr(t.build_counterfactual_pairs()).encode())
    return h.hexdigest()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    state = random.getstate()
    check_vocab()
    check_lookup()
    check_training()
    check_roles()
    check_arithmetic()
    check_forks()
    check_stories()
    fingerprint = digest()
    # Pin the existing evaluation examples, independently of training changes.
    assert fingerprint == "c516a8f9e55e251e58239ecbad25cf677efcabd46fd50273d75fc79d126ef52b"
    assert digest() == fingerprint and random.getstate() == state
    print("PASS T1–T5 (matched streams, multi-query T1, two-hop T2, 16-role T3), 13 means, 100 facts at three gaps")
    print("episode SHA-256", fingerprint)
