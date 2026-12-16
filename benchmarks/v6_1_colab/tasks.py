# Copyright (c) 2026 David Sanftenberg. All rights reserved.
# Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
# SPDX-License-Identifier: AGPL-3.0-or-later
# Source: https://github.com/Llaminar/chord
"""Seed-indexed Phase 1 episodes. No tokenizer, array or model dependencies."""
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations
import random
import re

W_SYNTH, L_SYNTH = 16, 4
W_PROSE, L_PROSE = 64, 6
SPAN = L_SYNTH * (W_SYNTH - 1)
VOCAB_SYNTH = 160

# T1, T2's C and T5 all write the same generic eight-way value type.
KEYS = tuple(range(32))
VALUES = C_POOL = tuple(range(32, 40))
B_POOL = tuple(range(40, 48))
FILLERS = tuple(range(48, 56))
CODES = tuple(range(56, 64))
REC = tuple(range(64, 80))
QRY = tuple(range(80, 96))
ACTIVE = tuple(range(96, 100))
PASSIVE = tuple(range(100, 104))
RECEIVED, FROM = 104, 105
(SEP, CTX0, CTX1, A, B, RED, BLUE, NEG, POS, OP_COUNT, OP_MEAN,
 ENTER, DISTRACT, INNER, RESUME, RESET, COMMIT, Q_HOP1, Q_HOP2) = range(106, 125)
COUNTS = tuple(range(125, 132))
EMPTY = 132
MEANS = tuple(sorted({Fraction(s, c) for c in range(1, 7) for s in range(-c, c+1, 2)}))
MEAN_IDS = tuple(range(133, 146))
assert len(MEANS) == len(MEAN_IDS) == 13
MEAN_ID = dict(zip(MEANS, MEAN_IDS))
MEAN_LABEL = {(c, p): MEAN_ID[Fraction(2*p-c, c)]
              for c in range(1, 7) for p in range(c+1)}
MEAN_LABEL[0, 0] = EMPTY


@dataclass(frozen=True)
class Episode:
    ids: tuple
    target: int
    gap: int
    alt_target: int = None
    t1_pos: tuple = ()  # offsets by context, then distractors in t2_pos
    t2_pos: tuple = ()
    pair: tuple = ()
    query_pos: tuple = ()
    targets: tuple = ()


def _gap(rng, gap, high=112, allow_short=False):
    gap = rng.randint(80, high) if gap is None else gap
    if allow_short:
        assert gap >= 0
    else:
        assert gap >= 80 > SPAN
    return gap


def t1(seed, m=None, gap=None, oldest=False, length=None):
    rng = random.Random(seed)
    m = rng.choice((16, 24, 32)) if m is None else m
    assert m in (16, 24, 32)
    keys = rng.sample(KEYS, m)
    vals = rng.choices(VALUES, k=m)
    table = [t for row in zip(keys, vals) for t in row]
    i = 0 if oldest else rng.randrange(m)
    # A length-only override grows the separation. An explicit gap plus
    # length keeps the gap fixed and extends the prefix before the table.
    if length is not None and gap is None:
        gap = length - len(table) - 1
    gap = _gap(rng, gap, 128)
    prefix = 0 if length is None else length - len(table) - gap - 1
    assert prefix >= 0
    ids = rng.choices(FILLERS, k=prefix) + table + rng.choices(FILLERS, k=gap)
    return Episode(tuple(ids) + (keys[i],), vals[i], gap)


def t1_train(seed, m, gap, queries=4):
    """Multi-query training episode with distinct queried keys and filler separators."""
    rng = random.Random(seed)
    assert m in (4, 8, 16, 24, 32) and gap >= 0 and 1 <= queries <= m
    keys = rng.sample(KEYS, m)
    vals = rng.choices(VALUES, k=m)
    ids = [t for row in zip(keys, vals) for t in row] + rng.choices(FILLERS, k=gap)
    chosen = rng.sample(range(m), queries)
    qpos, targs = [], []
    for r, idx in enumerate(chosen):
        qpos.append(len(ids))
        ids.append(keys[idx])
        targs.append(vals[idx])
        if r + 1 < queries:
            ids.append(vals[idx])
            ids.append(rng.choice(FILLERS))
    return Episode(tuple(ids), targs[0], gap, query_pos=tuple(qpos), targets=tuple(targs))


def t2(seed, reverse=True, gap=None, between=24, mode="hop2", allow_short=False):
    """reverse=True is T2_rev, with A→B first. Training modes can add 1-hop probes."""
    rng = random.Random(seed)
    assert mode in ("hop2", "hop1", "hop2_only") and between >= 0
    bs, cs = rng.sample(B_POOL, 4), rng.sample(C_POOL, 4)
    ctx = (CTX0, CTX1)
    first, second = rng.sample(range(2), 2), rng.sample(range(4), 4)
    one = [t for i in first for t in (ctx[i], A, bs[i])]
    two = [t for i in second for t in (bs[i], cs[i])]
    mid = rng.choices(FILLERS, k=between)
    start1, start2 = (0, 6 + between) if reverse else (8 + between, 0)
    pos1 = tuple(start1 + 3 * first.index(i) + 2 for i in range(2))
    pos2 = tuple(start2 + 2 * second.index(i) + 1 for i in range(4))
    assert (max(pos1) < min(pos2)) if reverse else (max(pos2) < min(pos1))
    j = rng.randrange(2)
    k = rng.randrange(4)
    gap = _gap(rng, gap, allow_short=allow_short)
    ids = (one + mid + two) if reverse else (two + mid + one)
    if mode == "hop1":
        # One fewer filler before 3-token [Q_HOP1, ctx, A] keeps batch length equal to hop2+pad.
        ids += rng.choices(FILLERS, k=gap) + [Q_HOP1, ctx[j], A]
        return Episode(tuple(ids), bs[j], gap, bs[1-j], pos1, pos2)
    # The optional mixed-mode training format reserves one extra filler.
    # Record the actual separation, including that filler, in the episode.
    gap += int(allow_short)
    if mode == "hop2_only":
        ids += rng.choices(FILLERS, k=gap) + [Q_HOP2, bs[k]]
        return Episode(tuple(ids), cs[k], gap, None, pos1, pos2)
    ids += rng.choices(FILLERS, k=gap) + [ctx[j], A]
    return Episode(tuple(ids), cs[j], gap, cs[1-j], pos1, pos2)


def t2_intermediate(ep):
    """Training label for the first lookup, never inserted into the query."""
    ctx, key = ep.ids[-2:]
    assert key == A and ctx in (CTX0, CTX1)
    pos = ep.t1_pos[(CTX0, CTX1).index(ctx)]
    assert ep.ids[pos-2:pos] == (ctx, key)
    return ep.ids[pos]


def t2_fork(ep):
    """Keep the query and all B→C rows fixed. Exchange only Table 1's B tokens."""
    i, j = ep.t1_pos
    ids = list(ep.ids)
    ids[i], ids[j] = ids[j], ids[i]
    return replace(ep, ids=tuple(ids), target=ep.alt_target, alt_target=ep.target,
                   t2_pos=(ep.t2_pos[1], ep.t2_pos[0], *ep.t2_pos[2:]))


ROLES = (("physician", "doctor"), ("mariner", "sailor"), ("attorney", "lawyer"),
         ("chef", "cook"), ("aviator", "pilot"), ("merchant", "trader"),
         ("sculptor", "carver"), ("monarch", "ruler"), ("pedagogue", "teacher"),
         ("artisan", "craftsman"), ("guardian", "warden"), ("herald", "messenger"),
         ("scribe", "clerk"), ("nomad", "wanderer"), ("apothecary", "chemist"),
         ("sentinel", "watchman"))
RELATIONS = (("telephoned", "call"), ("thanked", "gratitude"),
             ("emailed", "message"), ("visited", "visit"))
# 4-regular held-out graph on 16 roles: 32 test pairs, 88 train pairs.
TEST_PAIRS = tuple(sorted({tuple(sorted((i, (i + d) % 16)))
                           for i in range(16) for d in (4, 6)}))
TRAIN_PAIRS = tuple(p for p in combinations(range(16), 2) if p not in TEST_PAIRS)
assert len(TEST_PAIRS) == 32 and len(TRAIN_PAIRS) == 88 and set(TRAIN_PAIRS).isdisjoint(TEST_PAIRS)


def t3_pair(seed, far=True, heldout=False, gap=None, pair=None, relation=None, allow_short=False):
    rng = random.Random(seed)
    bank = TEST_PAIRS if heldout else TRAIN_PAIRS
    a, b = rng.choice(bank) if pair is None else pair
    assert (a, b) in bank
    r = rng.randrange(4) if relation is None else relation
    c, d = rng.sample(CODES, 2)
    rows = [(REC[a], ACTIVE[r], REC[b], SEP, c), (REC[b], ACTIVE[r], REC[a], SEP, d)]
    rng.shuffle(rows)
    gap = _gap(rng, gap, allow_short=allow_short) if far else 0
    prefix = rows[0] + rows[1] + tuple(rng.choices(FILLERS, k=gap))

    def direction(src, dst, code):
        query = (QRY[dst], RECEIVED, PASSIVE[r], FROM, QRY[src])
        assert set(prefix[:10]).isdisjoint(query)
        return Episode(prefix + query, code, gap, pair=(a, b))

    return direction(a, b, c), direction(b, a, d)


def t3(seed, **kwargs):
    return t3_pair(seed, **kwargs)[random.Random(seed ^ 0x375A).randrange(2)]


def t4(seed, count=None, op=None, signs=None, gap=None, allow_short=False):
    """Uniform counts and, conditional on count, uniform positive multiplicities."""
    rng = random.Random(seed)
    color, other = rng.sample((RED, BLUE), 2)
    gap = _gap(rng, gap, allow_short=allow_short)
    filler = rng.choices(FILLERS, k=gap)
    background = rng.choices((NEG, POS), k=6)
    op = rng.choice((OP_COUNT, OP_MEAN)) if op is None else op
    if signs is not None:
        assert count is None or count == len(signs)
        count = len(signs)
        assert set(signs) <= {-1, 1}
        p = signs.count(1)
    else:
        count = rng.randrange(7) if count is None else count
        p = rng.randrange(count+1)
    assert 0 <= count <= 6 and op in (OP_COUNT, OP_MEAN)
    rows = [(color, POS)] * p + [(color, NEG)] * (count-p)
    rows += [(other, s) for s in background[:6-count]]
    rng.shuffle(rows)
    ids = [t for row in rows for t in row] + filler + [op, color]
    target = COUNTS[count] if op == OP_COUNT else MEAN_LABEL[count, p]
    return Episode(tuple(ids), target, gap)


def t4_duplicates(seed, op, gap=None):
    # Same query, filler, and retained background rows in both worlds.
    return tuple(t4(seed, op=op, signs=(-1, 1) * k, gap=gap) for k in (1, 2))


def t4_training(index, gap, allow_short=False):
    """Cycle through every count/op and evenly cover every positive multiplicity."""
    cycle, slot = divmod(index, 14)
    # Keep each (2,4) at an even offset so they share the same batch gap.
    counts = (2, 4, 0, 1, 3, 5, 6, 0, 2, 4, 1, 3, 5, 6)
    n = counts[slot]
    op = OP_COUNT if slot < 7 else OP_MEAN
    p = (cycle + n//2) % (n+1)
    # Every 15th cycle both are balanced. Match color, filler and background.
    anchor = index-1 if n == 4 and cycle % 15 == 0 else index
    return t4(2*anchor, op=op, signs=(-1,)*(n-p) + (1,)*p, gap=gap,
              allow_short=allow_short)


FORKS = {"inner_A": (INNER, A), "resume_A": (RESUME, A), "resume_B": (RESUME, B),
         "reset_A": (RESET, A), "reset_B": (RESET, B), "commit_A": (COMMIT, A),
         "commit_B": (COMMIT, B)}


def t5(seed, fork=None, changed=False, gap=None, allow_short=False):
    rng = random.Random(seed)
    x, z = rng.sample(range(8), 2)
    y, d = rng.randrange(8), rng.randrange(8)
    if changed:
        x, y, z = (x+1) % 8, (y+2) % 8, (z+1) % 8
    assert x != z
    gap = _gap(rng, gap, allow_short=allow_short)
    ids = [A, VALUES[x], B, VALUES[y], ENTER, A, VALUES[z], DISTRACT, VALUES[d]]
    ids += rng.choices(FILLERS, k=gap)
    fork = rng.choice(tuple(FORKS)) if fork is None else fork
    op, key = FORKS[fork]
    # The nine semantic states 0..8 map to the shared value and empty IDs.
    val = 8 if op == RESET else y if key == B else x if op == RESUME else z
    return Episode(tuple(ids) + (op, key), (VALUES + (EMPTY,))[val], gap)


def synthetic_batch(task, start, size, rng):
    """Bucket each independent batch by length. Every training seed is even."""
    seeds = [2*(start + i) for i in range(size)]
    if task == "T1":
        m = rng.choice((4, 8, 16, 24, 32))
        gap = rng.randint(80, 128) if rng.random() < .25 else rng.randint(0, 8)
        return [t1_train(s, m, gap, queries=min(m, 8)) for s in seeds]
    if task == "T3":
        far = rng.random() < .25
        gap = rng.randint(80, 112) if far else 0
        return [e for s in seeds[::2] for e in t3_pair(s, far, gap=gap)][:size]
    gap = rng.randint(80, 112) if rng.random() < .15 else rng.randint(0, 4)
    if task.startswith("T2"):
        between = 24 if rng.random() < .5 else rng.randint(0, 24)
        return [t2(s, task == "T2_rev", gap=gap, between=between, allow_short=True)
                for s in seeds]
    if task == "T4":
        return [t4_training(start+i, gap, allow_short=True) for i in range(size)]
    if task == "T5":
        return [t5(s, tuple(FORKS)[(start+i) % 7], gap=gap, allow_short=True)
                for i, s in enumerate(seeds)]
    raise ValueError(task)


NAMES = ("Lily", "Tom", "Ben", "Mia", "Sam", "Emma", "Max", "Lucy", "Leo", "Anna")
ACTIONS = (("gave", "given"), ("handed", "handed"), ("lent", "lent"),
           ("brought", "brought"), ("sent", "sent"), ("passed", "passed"),
           ("offered", "offered"))
OBJECTS = ("red ball", "blue kite", "shiny key", "wooden boat", "yellow hat",
           "little drum", "green cup", "soft bear")
TIERS = {"near_far": 96, "mid_far": 160, "deep_far": 400}
# Whole sentences, each independently meaningful after the opening walk.
_WALK = " The children went for a walk in the park."
_SCENES = (
    ("A white cloud looked just like a bunny with long ears.",
     "The children lay on the grass and watched the clouds.",
     "One cloud was as big as a house.",
     "The sky was blue and the sun felt warm on their faces.",
     "They tried to count all the little clouds in the sky.",
     "A big fluffy cloud moved slowly over the trees."),
    ("A family of ducks swam in a line across the pond.",
     "Tiny waves made the water sparkle in the sun.",
     "A frog sat on a rock by the water.",
     "The children played a quiet game by the pond.",
     "Two little fish swam in circles near the shore.",
     "A funny duck put its head under the water and wiggled its tail."),
    ("A little bird sang a happy song in a tree.",
     "The children tried to whistle like the birds.",
     "A nest was high up in the old oak tree.",
     "A bird with a red tummy hopped along the path.",
     "Two tiny birds flew up into the blue sky.",
     "The leaves made a soft sound in the wind."),
    ("The path in the park went up a small hill.",
     "They ran up the hill as fast as they could.",
     "The children could see all the way to the little houses.",
     "They laughed and rolled down the hill together.",
     "The grass was soft and cool.",
     "They sat down to rest for a little while."),
    ("There were lots of pretty flowers by the path.",
     "A yellow butterfly flew from flower to flower.",
     "The children looked for bugs under the big leaves.",
     "A tiny red bug with black spots crawled up a stem.",
     "A little bee buzzed around a pink flower.",
     "The flowers smelled sweet in the warm air."),
    ("Near the trees there was a little playground.",
     "The swings went up and down.",
     "The children went down the slide again and again.",
     "They made funny faces at each other and laughed.",
     "Some little kids were playing in the sand.",
     "There was a tall sand castle with a flag on top."),
    ("A little brown dog ran along the path.",
     "The children watched a puppy chase its tail.",
     "A big white dog jumped over a log.",
     "Two dogs played together under a tree.",
     "The children made little paw prints in the dirt with their hands.",
     "A puppy lay down in the shade for a nap."),
    ("The children found a shady spot for a snack.",
     "They sat on a big blanket under a tree.",
     "They ate apple slices and some little cookies.",
     "The apple slices were sweet and crunchy.",
     "They drank some cool water.",
     "A line of ants marched across the grass."),
    ("A squirrel ran up a tall tree.",
     "The children looked for little hats on the acorns.",
     "A brown leaf fell on the path.",
     "They played hide and seek among the trees.",
     "There was a funny hole in the trunk of a tree.",
     "The children heard a little rustle in the bushes."),
)


def _units(text):
    """Offline proxy only. The runner always supplies the trained BPE length."""
    return len(re.findall(r"\w+|[^\w\s]", text))


def _walk(rng, sizes, goal):
    # Subset sum preserves sentence boundaries. The leading space belongs to
    # each sentence, so byte-level pre-tokenization is additive at every join.
    lines = [" " + line for scene in rng.sample(_SCENES, len(_SCENES)) for line in scene]
    remaining = goal - sizes[_WALK]
    reachable = [1]
    for line in lines:
        reachable.append(reachable[-1] | (reachable[-1] << sizes[line]))
    if remaining < 0 or not (reachable[-1] >> remaining) & 1:
        raise ValueError(f"Cannot make an exact {goal}-unit story with this tokenizer")
    selected = []
    for line, before in zip(reversed(lines), reversed(reachable[:-1])):
        n = sizes[line]
        if n <= remaining and (before >> (remaining-n)) & 1:
            if not (before >> remaining) & 1 or rng.randrange(2):
                selected.append(line)
                remaining -= n
    assert remaining == 0
    return _WALK + "".join(reversed(selected))


@dataclass(frozen=True)
class FactPair:
    original: str
    edited: str
    name_a: str
    name_b: str
    filler: str
    gap: int


def build_counterfactual_pairs(seed=4099, measure=None):
    """Return the same 100 facts at each tier. Prompts end BEFORE the name space."""
    measure = measure or _units
    sizes = {" " + line: measure(" " + line) for scene in _SCENES for line in scene}
    sizes[_WALK] = measure(_WALK)
    rng = random.Random(seed)
    out = {tier: [] for tier in TIERS}
    facts = rng.sample([(a, b, verb, obj) for a, b in combinations(NAMES, 2)
                        for verb in ACTIONS for obj in OBJECTS], 100)
    for a, b, (verb, participle), obj in facts:
        if rng.randrange(2):
            a, b = b, a
        original = f"Once upon a time, {a} {verb} the {obj} to {b}."
        edited = f"Once upon a time, {b} {verb} the {obj} to {a}."
        ending = (f" Later, Mom asked who had {participle} the {obj}."
                  " Everyone smiled and pointed right at")
        for tier, goal in TIERS.items():
            filler = _walk(rng, sizes, goal)
            assert measure(filler) == goal
            if tier == "near_far":
                assert goal > W_PROSE
            elif tier == "mid_far":
                assert goal > L_PROSE * (24 - 1)
            else:
                assert goal > L_PROSE * (W_PROSE - 1)
            suffix = filler + ending
            out[tier].append(FactPair(original + suffix, edited + suffix, a, b, filler, goal))
    return out
