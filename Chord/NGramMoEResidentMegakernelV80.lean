-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.DeepSeekAndHealingBoundsV71
import Chord.SuffixPointerV65
import Chord.NGramTrainingBoundsV72
import Chord.ActiveComputeAndMoE
import Chord.NativeMTPKernelV80
import Chord.UniversalParetoHubV80
import Chord.DenseAttentionBridgeV80
import Chord.OutOfCoreStreamingTranspilerV80
import Chord.DeepSeekV41OneShotBoundsV73

/-!
# Chord v8.0 Module #59 — GPU-Resident N-Grams, Sparse MoE, O6 Healing & Five-Family Auto-Gates

Unified formal specification combining:

1. **`Chord.V80.NGramMoEResident`** (`27` core blueprint theorems + `4` strengthenings
   [`validMatchedIff`, `policyEqSelf`, `familyDistinct`, `realizedKLNonRegression`] + `1`
   unified bridge): resident VRAM/cache
   ledgers (`budgets`), three-tier static top-`C` and prefetch-port bounds (`tiers`,
   `overlapBudget`), conditional `85%` bandwidth roofline thresholds (`exactRoof`, `roof`),
   rolling-ring slot injectivity and deferred speculative commit parity (`ringSlots`, `commit`,
   `start`, `batch`, `stableHub`), sharp symmetric signed `int8` → `int32` dot-product safety
   (`dotSafe`, `sharp`), exact V71 Engram gauge transport (`gauge`), all five cross-operator
   N-gram families (`fiber`, `page`, `seed`, `probeBreak`, `survive`, `hybrid`, `matchGain`,
   `matchedWin`, `floorZero`, `knee`), the conservative five-family auto-gate (`conservative`,
   `guardFive`, `witnesses`), and transitive 7-architecture inheritance
   (`sevenNGramMoEResidentHubBridge`).
2. **`Chord.V80.Heal`** (`5` theorems): finite-budget CED encoder/decoder allocation with
   coherent amplification floor (`allocate`), exact `O6` double-buffer VRAM/pinned-RAM
   accounting and `8N < 16N` state cut (`memory`), ready-Hub lifting across `family`
   (`sevenLift`), earliest qualifying drop selection (`firstDrop`), and single-fiber C5
   residual gain composed with logit oscillation and noisy PL contraction (`heal`).
3. **`Chord.Issue2103`** (`7` theorems): robust default-OFF auto-gate equivalence (`gate_iff`),
   interval-bound tightening (`tighten`), exact KL tilt improvement (`forward_kl_iff`), and
   concrete V65/V71 win, harm, quality-veto, and cold-miss counterexamples (`win`, `harm`,
   `veto`, `cold`).
4. **Unified 7-architecture composition (`Chord.V80.NGramMoEResident.sevenUnifiedNGramHealBridge`):**
   composes all three namespaces transitively across every member of
   `DenseAttentionBridge.family`.

## Interpretation contract

* All byte, roofline, and gate results are exact integer/rational/real algebraic statements
  over declared ledger formulas and abstract contracts; no GPU profiling, silicon residency,
  achieved kernel efficiency, or trained-checkpoint accuracy is claimed.
* `Nonempty (HubModel H)` certifies structural realizability in `ExecutableHub` semantics,
  not a compiled CUDA/Triton N-gram or C5 megakernel.
* `Heal.heal` derives the final forward-KL bound conditionally from supplied oscillation,
  PL, and noisy-descent hypotheses; it does not prove that any checkpoint satisfies PL.
-/

namespace Chord.V80.NGramMoEResident
noncomputable section
open Finset Chord Chord.V67 Chord.V70 Chord.V71 Chord.V72
open ParetoHub ExecutableHub DenseAttentionBridge DecodeRegimeOptimization
open PromptSubcircuitAndMTP NativeMTPKernel

/-! ## 1. Resident VRAM, tiering, and conditional roofline ledgers -/

/-- Architectural and memory-budget parameters for a sparse MoE + C5 + hot-Engram plan. -/
structure Plan where
  /-- Hidden dimension `d`. -/
  d : ℕ
  /-- Number of transformer layers `L`. -/
  L : ℕ
  /-- Number of KV head groups per layer. -/
  kv : ℕ
  /-- Vocabulary size. -/
  vocab : ℕ
  /-- Shared FFN width `s`. -/
  s : ℕ
  /-- Width `w` of each routed expert. -/
  w : ℕ
  /-- Number of active routed experts `k`. -/
  k : ℕ
  /-- Number of C5 channel pairs. Each pair occupies two positions in the shared FFN width
  (`2 * pairs ≤ s`). -/
  pairs : ℕ
  /-- Number of Tier-0 hot Engram rows resident in VRAM. -/
  hot : ℕ
  /-- Reserved engineering workspace and auxiliary bytes. -/
  reserve : ℕ
  /-- Nominal device VRAM capacity in decimal bytes. -/
  capB : ℕ

/-- Model A reference plan (7B-class sparse MoE + C5 + hot Engram on a `24 GB` L4 budget). -/
def A : Plan := ⟨3584,28,4,152064,2560,256,8,256,2^25,4000000000,24000000000⟩

/-- Model B reference plan (35B-class sparse MoE + C5 + hot Engram on an `80 GB` A100 budget). -/
def B : Plan := ⟨5120,48,8,151936,4608,576,6,512,2^27,8000000000,80000000000⟩

/-- Effective FFN width `s + e * w` when `e` routed experts are counted. -/
def width (p : Plan) (e : ℕ) := p.s + e*p.w

/-- Three-matrix SwiGLU coefficient count `3 * d * width p e` for `e` experts. -/
def ff (p : Plan) (e : ℕ) := 3*p.d*width p e

/-- Declared per-layer W8 FFN/MoE scan bytes for `e` experts including scales and router/aux metadata. -/
def scan (p : Plan) (e : ℕ) :=
  ff p e + 4*(2*width p e+(1+e)*p.d) + 2*(32*p.d+64*272)

/-- Per-layer W8 attention projection bytes `(2 d + 256 kv) * d`. -/
def att (p : Plan) := (2*p.d+256*p.kv)*p.d

/-- Declared W8 core model bytes (lexicons, norms, and `L` full 64-expert MoE + attention layers). -/
def core (p : Plan) :=
  let d := p.d
  let q := d + 256*p.kv
  2*p.vocab*(d+4) + 2*d + p.L*(att p + 4*(d+q) + 2*(2*d+q) + scan p 64)

/-- Declared single-sequence 32K+5 KV cache and dyadic-tree metadata bytes across `L` layers. -/
def cache (p : Plan) :=
  p.L*(32773*2*p.kv*132 + p.kv*(255*16644 + 4095*1553) + 8*(5*4095+12+2)+1)

/-- Total declared resident bytes: core, single-sequence cache, 4-horizon draft, Engram
projection/scales, Tier-0 hot rows (`160 B`/row), and workspace reserve. -/
def total (p : Plan) :=
  core p + cache p + 3*p.d^2 + 20*p.d + 258*p.d + 48 + 160*p.hot + p.reserve

/-- Exact integer ledger checks for Plans `A` and `B`: total 64-expert widths (`18,944` and
`41,472`), C5 pair fit (`2 * pairs ≤ s`), exact totals (`19,225,299,068 B ≤ 24 GB` and
`72,211,687,008 B ≤ 80 GB`), active sparse scan strictly below dense 64-expert FFN payload,
and a `196 GB` external W8 Engram payload strictly exceeding Plan `B`'s `80 GB` capacity. -/
theorem budgets :
    width A 64 = 18944 ∧ width B 64 = 41472 ∧
    2*A.pairs ≤ A.s ∧ 2*B.pairs ≤ B.s ∧
    total A = 19225299068 ∧ total B = 72211687008 ∧
    total A ≤ A.capB ∧ total B ≤ B.capB ∧
    scan A A.k < ff A 64 ∧ scan B B.k < ff B 64 ∧
    196000000000 > B.capB := by decide

/-- Three-tier memory laws: top-`c` Zipf tail minimality (`ssd_static_topC`), prefetch-port
capacity equivalence (`ssd_prefetch_iff`), and the 5%-step miss-rate crossover
`miss * lag < step / 20 ↔ miss < (step / 20) / lag`. -/
theorem tiers {a : ℝ} (ha : 0 ≤ a) {c m : ℕ} (hc : 0 < c) (hm : c ≤ m)
    (s : Finset ℕ) (hs : s ⊆ range m) (hn : s.card ≤ c) (p : Port)
    (miss lag step : ℚ) (hl : 0 < lag) :
    (∑ i ∈ Ico c m, ((i : ℝ)+1)^(-a)) ≤
      (∑ i ∈ range m \ s, ((i : ℝ)+1)^(-a)) ∧
    (fits p ↔ cap p) ∧
    (miss*lag < step/20 ↔ miss < step/20/lag) :=
  ⟨(ssd_static_topC ha hc hm s hs hn).2.1,
   and_congr_right' (ssd_prefetch_iff p.m _ _ _ _ _ _ p.hQ p.ht p.hg).2.2,
   (lt_div_iff₀ hl).symm⟩

/-- Concrete `Chord.V72.Port` with minimum and available depth `m = j = 1`, fixed overhead
`A = 2000` ticks, `k = 64` transfer items, concurrency `Q = 64`, wave latency `τ = 4096`
ticks, and block duration `g + 1` ticks. -/
def port (g : ℕ) : Port := ⟨1,1,2000,64,64,4096,g+1,by decide,by decide,by omega⟩

/-- Concrete prefetch-port feasibility (`fits (port 97866)` and `fits (port 30854)`) and a
separate conditional exposed-stall witness showing a `1/200` per-cycle cold-event
probability times `80,000` stall ticks stays below `5%` of `97,867` and `30,855` ticks. -/
theorem overlapBudget : fits (port 97866) ∧ fits (port 30854) ∧
    (1/200 : ℚ)*80000 < 97867/20 ∧ (1/200 : ℚ)*80000 < 30855/20 := by
  unfold fits port ssdCeil
  norm_num

/-- **Exact conditional `85%` bandwidth roofline equivalence** with efficiency factor `η`,
primary payload `p`, overhead `o`, bandwidth `b`, and fixed non-overlapped latency `t`. -/
theorem exactRoof {p o b t η : ℚ} (hb : 0 < b) (he : 0 < η)
    (ht : 0 < (p+o)/(b*η)+t) :
    17/20 ≤ p/(((p+o)/(b*η)+t)*b) ↔ 17*(p+o+b*η*t) ≤ 20*η*p := by
  rw [le_div_iff₀ (mul_pos ht hb)]
  field_simp

/-- Simplified `85%` roofline equivalence at unit transfer efficiency (`η = 1`):
`17/20 ≤ p / (p + o + b*t) ↔ 17*(o + b*t) ≤ 3*p`. -/
theorem roof {p o b t : ℚ} (h : 0 < p+o+b*t) :
    17/20 ≤ p/(p+o+b*t) ↔ 17*(o+b*t) ≤ 3*p := by
  rw [le_div_iff₀ h]
  constructor <;> intro he <;> linarith

/-! ## 2. Rolling history ring, deferred dyadic commit, W8A8 safety, and gauge transport -/

/-- Causal 4-token suffix window at length `t`: index `j` reads `x (t - 1 - j)` if `j < t`,
else `none`. -/
def tail4 {α : Type} (x : ℕ → α) (t : ℕ) (j : Fin 4) :=
  if j.val < t then some (x (t-1-j.val)) else none

/-- **Modular ring slot injectivity.** Distinct offsets `i, j < r` map to distinct slots
`(t + i) % r` in a ring of size `r`. -/
theorem ringSlots {r t i j : ℕ} (hi : i < r) (hj : j < r)
    (eq : (t+i)%r = (t+j)%r) : i = j := by
  have e := Nat.ModEq.add_left_cancel (Nat.ModEq.refl t) (show Nat.ModEq r (t+i) (t+j) from eq)
  simpa [Nat.ModEq, Nat.mod_eq_of_lt hi, Nat.mod_eq_of_lt hj] using e

/-- **Deferred speculative commit parity.** Trimming a `(γ + 1)`-row speculative push back to
`a ≤ γ` accepted rows matches serial cache length, dyadic node map, active KV prefix, and any
deterministic function of the committed 4-token suffix window `tail4`. -/
theorem commit {α β F : Type} {S P a γ : ℕ} (f : Builder P α β) (x : ℕ → α)
    (b : Buf α β) (hp : 0 < P) (hb : okAt S f x b) (ha : a ≤ γ)
    (hash : (Fin 4 → Option α) → F) :
    let t := b.len+a
    let z := trim S P (pushTo S f x b (b.len+γ+1)) t
    let y := serial S f x b a
    z.len = y.len ∧ z.node = y.node ∧ (∀ j < t, z.kv j = y.kv j) ∧
      hash (tail4 z.kv t) = hash (tail4 y.kv t) := by
  intro t z y
  have h := crop_serial f x b hp hb (g := γ+1) (m := a) (by omega)
  refine ⟨h.1,h.2.2,h.2.1,congrArg hash ?_⟩
  funext j
  unfold tail4
  split
  · exact congrArg some (h.2.1 _ (by unfold t at *; omega))
  · rfl

/-- Non-vacuity base case: the empty cache satisfies `okAt 4 f x` for every stream and
16-wide builder. -/
theorem start (x : ℕ → ℕ) (f : Builder 16 ℕ ℕ) :
    okAt 4 f x ⟨0,fun _ => 0,fun _ _ => none⟩ := by
  simp [okAt]
  funext l i
  simp [imageAt,countAt,leaves]

/-- **Signed W8A8 `int32` dot-product safety.** Any sum of at most `133,144` products of
integers bounded in absolute value by `127` stays within `[-2147483647, 2147483647]`. -/
theorem dotSafe {n : ℕ} (x y : Fin n → ℤ)
    (hx : ∀ i, |x i| ≤ 127) (hy : ∀ i, |y i| ≤ 127)
    (s : Finset (Fin n)) (h : s.card ≤ 133144) :
    |∑ i ∈ s, x i*y i| ≤ 2147483647 := by
  refine (abs_sum_le_sum_abs _ _).trans ?_
  have e := sum_le_card_nsmul s (fun i => |x i*y i|) 16129 (by
    intro i _
    rw [abs_mul]
    exact mul_le_mul (hx i) (hy i) (abs_nonneg _) (by decide))
  rw [nsmul_eq_mul] at e
  omega

/-- Sharpness of `dotSafe`: `133,144 * 127² ≤ 2³¹ - 1 < 133,145 * 127²`, while allowing
magnitude `128` overflows signed `int32` already at `131,072` terms. -/
theorem sharp : (133144 : ℤ)*127^2 ≤ 2147483647 ∧
    (133145 : ℤ)*127^2 > 2147483647 ∧ (131072 : ℤ)*128^2 > 2147483647 := by decide

/-- Abstract paired C5 channel `(mul (si x₀) (si x₁), mul x₂ x₃)` over an arbitrary carrier `F`. -/
def pair {F : Type} (mul : F → F → F) (si : F → F) (x : Fin 4 → F) :=
  (mul (si (x 0)) (si (x 1)), mul (x 2) (x 3))

/-- **Deferred-row batch parity** for additive shared + routed + paired-C5 + Engram reduction
under an arbitrary non-associative combiner (`deferredRowParity`). -/
theorem batch {α β F : Type} {S P W m g : ℕ} (f : Builder P α β)
    (x : ℕ → α) (b : Buf α β) (hp : 0 < P) (hb : okAt S f x b)
    (hm : m ≤ g) (hg : g ≤ W) (mul : F → F → F) (si : F → F) (op : NonAssocOp F)
    (row : ℕ × (Fin (b.len+m) → α) × (ℕ → ℕ → Option β) →
      F × List F × (Fin 4 → F) × F)
    (down : F × F → F) :
    let run := fun v =>
      let (shared, routed, gu, eng) := row v
      foldLeftTree op shared (routed ++ [down (pair mul si gu), eng])
    run (viewAt S P W (b.len+m) (pushKVOnly x b (b.len+g))) =
      run (viewAt S P W (b.len+m) (serial S f x b m)) := by
  intro run
  exact deferredRowParity f x b hp hb hm hg run

/-- **Exact Engram gauge compatibility** (`V71.engram_gauge`): orthogonal/scaled basis
transport commutes identically with RMS-normalized gated residual injection. -/
theorem gauge {d n : ℕ} (hd : 0 < d) (hn : 0 < n)
    {U : Rect d n} {Q : Rect n n} (hu : U.transpose * U = 1)
    (hq : Q.transpose * Q = 1) {e e' a : ℝ} (he : 0 < e) (ha : 0 < a)
    (hs : a^2 * d * e = n * e') (w : Fin d → ℝ) (K : Rect 1 d)
    (V : Rect d 1) (gate : ℝ → ℝ) (y : Fin n → ℝ) :
    let P := U * Q
    let Y := fun i => a*y i
    let R := a • P.transpose
    let J := Real.sqrt ((d : ℝ)/n) • (K * Matrix.diagonal w * P)
    Y + (R*V).mulVec (fun i => gate (J.mulVec (rmsNorm e' Y) i)) =
      R.mulVec (P.mulVec y + V.mulVec (fun i =>
        gate (K.mulVec (rmsNormGain e w (P.mulVec y)) i))) :=
  engram_gauge hd hn hu hq he ha hs w K V gate y

/-! ## 3. Five cross-operator N-gram families and conservative auto-gate -/

/-- **Family 1 (FFN/MoE residual offload).** Offloading a positive-weight fiber to value `v`
at additive penalty `cost` beats zero iff `W ‖μ - v‖² + cost < W ‖μ‖²` (`ssd_fiber_projection`). -/
theorem fiber {ι : Type} {d : ℕ} (s : Finset ι) (w : ι → ℝ)
    (r : ι → V67.Vec d) (hw : ∀ i ∈ s, 0 ≤ w i)
    (h : 0 < ∑ i ∈ s, w i) (v : V67.Vec d) (cost : ℝ) :
    let W := ∑ i ∈ s, w i
    let μ := W⁻¹ • ∑ i ∈ s, w i • r i
    let loss := fun z : V67.Vec d => ∑ i ∈ s, w i * ‖r i - z‖^2
    loss v + cost < loss 0 ↔ W*‖μ-v‖^2 + cost < W*‖μ‖^2 := by
  intro W μ loss
  have z := ssd_fiber_projection s w r hw h v
  have z1 : loss v = loss μ + W*‖μ-v‖^2 := z.1
  have z2 : loss 0 - loss μ = W*‖μ‖^2 := z.2.2.2
  constructor <;> intro he <;> linarith

open Chord.V73.GroupedPaged.Subquadratic in
/-- **Family 2a (K1 page expansion).** Replacing a cell `u ∈ C` by its atoms preserves the
`Cover` invariant (`expandPage`) and conserves any additive sum over `I`. -/
theorem page {C : Cells} {I u : AdaptiveRetrieval.Cell} {n : ℕ}
    (c : Cover C I n) (hu : u ∈ C) (g : ℕ → ℝ) :
    Cover (AdaptiveRetrieval.replaceCell C u (atoms u)) I (n-1+u.card) ∧
    (∑ j ∈ I \ u, g j) + (∑ j ∈ u, g j) = ∑ j ∈ I, g j :=
  ⟨AdaptiveRetrieval.expandPage c hu, sum_sdiff (c.inside u hu)⟩

/-- **Family 2b (Certified K1 interval seeding).** Intersecting a sound probe enclosure
`[a, b]` with `[l, h]` preserves containment of `visibleDenseRetrieval`, never widens the
interval, and strictly tightens it iff `l < a ∨ b < h`. -/
theorem seed {ι : Type} {d : ℕ} (R : Finset ι) (u : ℝ) (w s : ι → ℝ)
    (v : ι → Fin d → ℝ) (i : Fin d) (l h a b : ℝ)
    (old : visibleDenseRetrieval R u w s v i ∈ Set.Icc l h)
    (probe : visibleDenseRetrieval R u w s v i ∈ Set.Icc a b) :
    visibleDenseRetrieval R u w s v i ∈ Set.Icc (max l a) (min h b) ∧
    min h b - max l a ≤ h-l ∧
    (min h b - max l a < h-l ↔ l < a ∨ b < h) := by
  refine ⟨⟨max_le old.1 probe.1,le_min old.2 probe.2⟩,
    sub_le_sub (min_le_left _ _) (le_max_left _ _), ?_⟩
  simp only [min_def, max_def]
  split_ifs <;> constructor <;> intro hh <;> grind

/-- **Family 2c (Probe break-even).** Seeding at overhead `fee` with positive hit saving
`saved` reduces cost iff `fee / saved < hit`. -/
theorem probeBreak {hit saved fee base : ℚ} (hs : 0 < saved) :
    base + fee - hit*saved < base ↔ fee/saved < hit := by
  rw [div_lt_iff₀ hs]
  constructor <;> intro h <;> linarith

/-- **Family 3a (Tail-sum identity).** For any finite weight function `p : Ω → ℚ` and
integer counts `a i ≤ γ`, `∑ p i * a i = ∑_{j < γ} ∑_{a i > j} p i`. -/
theorem survive {Ω : Type} [Fintype Ω] (p : Ω → ℚ) (a : Ω → ℕ)
    (γ : ℕ) (ha : ∀ i, a i ≤ γ) :
    ∑ i, p i * (a i : ℚ) = ∑ j ∈ range γ, ∑ i, if j < a i then p i else 0 := by
  rw [sum_comm (s := range γ)]
  apply sum_congr rfl
  intro i _
  rw [← sum_filter]
  have he : (range γ).filter (· < a i) = range (a i) := by
    ext j
    simp only [mem_filter, mem_range]
    have := ha i
    omega
  rw [he, sum_const, card_range, nsmul_eq_mul, mul_comm]

/-- **Family 3b (Hybrid prompt/corpus N-gram + MTP).** Stateful speculative decoding preserves
exact target distributions (`stateExact`), and per-token cost `(t + c)/(1 + b)` beats
`t/(1 + a)` iff `c*(1 + a) < t*(b - a)`. -/
theorem hybrid {v : ℕ} {σ : Type} (P : PrefixKernel v) (Q : σ → PrefixKernel v)
    (yes bonus : σ → Fin v → σ) (no : σ → Fin v → Fin v → σ)
    (hp : ∀ k u, ProbVec v (P k u)) (hq : ∀ z k u, ProbVec v (Q z k u))
    (K r : ℕ) (z : σ) (k : ℕ) (u : Fin k → Fin v) (w : List (Fin v))
    {t a b c : ℚ} (ha : 0 < 1+a) (hb : 0 < 1+b) :
    stateTail P Q yes bonus no K r z k u w = targetTail P k u w ∧
    ((t+c)/(1+b) < t/(1+a) ↔ c*(1+a) < t*(b-a)) := by
  refine ⟨stateExact P Q yes bonus no hp hq K r z k u w, ?_⟩
  rw [div_lt_div_iff₀ hb ha]
  constructor <;> intro h <;> linarith

/-- Two-coordinate squared error `(s - a)² + (t - b)²` modeling orthogonal feature subspaces. -/
def loss2 (s t a b : ℚ) := (s-a)^2+(t-b)^2

/-- **Family 4a (Orthogonal-coordinate separation).** Best first-coordinate approximation
beats best second-coordinate approximation iff `t² < s²`, and each attains its minimum. -/
theorem matchGain (s t : ℚ) :
    (loss2 s t s 0 < loss2 s t 0 t ↔ t^2 < s^2) ∧
    (∀ a, loss2 s t s 0 ≤ loss2 s t a 0) ∧
    (∀ b, loss2 s t 0 t ≤ loss2 s t 0 b) := by
  simp [loss2, sq_nonneg]

/-- Matched-budget resource descriptor (stored bytes, ops, traffic, emitted tokens). -/
structure Price where
  /-- Stored bytes. -/
  bytes : ℕ
  /-- Operation count per cycle. -/
  ops : ℕ
  /-- Traffic bytes per cycle. -/
  traffic : ℕ
  /-- Emitted tokens per cycle. -/
  emitted : ℕ

/-- Equal stored bytes and equal cross-products for operations and traffic. When both
emission counts are positive, these equalities characterize equal operations and traffic per
emitted token (note that zero emission counts trivially satisfy the cross-products; see
`validMatched` for the positive-emission specialization). -/
def matched (p q : Price) : Prop :=
  p.bytes = q.bytes ∧ p.ops*q.emitted = q.ops*p.emitted ∧
  p.traffic*q.emitted = q.traffic*p.emitted

/-- **Family 4b (Matched-budget win equivalence).** Under symmetric `matched p q`, first-axis
dominance in `loss2` holds iff `t² < s²`. -/
theorem matchedWin (p q : Price) (s t : ℚ) :
    (matched p q ∧ loss2 s t s 0 < loss2 s t 0 t) ↔
      matched q p ∧ t^2 < s^2 := by
  rw [(matchGain s t).1]
  unfold matched
  aesop

/-- **Family 5a (Two-component zero floor).** For `p ∈ (0, 1)` and nonnegative `m, r`, the
convex combination `p m + (1 - p) r` vanishes iff both components vanish. -/
theorem floorZero {p m r : ℚ} (hp : 0 < p) (h : p < 1)
    (hm : 0 ≤ m) (hr : 0 ≤ r) :
    p*m+(1-p)*r = 0 ↔ m = 0 ∧ r = 0 := by
  have hq : 0 < 1-p := by linarith
  rw [add_eq_zero_iff_of_nonneg (mul_nonneg hp.le hm) (mul_nonneg hq.le hr)]
  simp [hp.ne',hq.ne']

/-- **Family 5b (Strict 80%-to-95% knee relief).** Lowering the irreducible floor from `y` to
`x < y < 1/20` strictly decreases `((1/5 - ·)/(1/20 - ·))²`. -/
theorem knee {x y : ℚ} (h : x < y) (hy : y < 1/20) :
    ((1/5-x)/(1/20-x))^2 < ((1/5-y)/(1/20-y))^2 := by
  have a : 0 < 1/20-x := by linarith
  have b : 0 < 1/20-y := by linarith
  rw [sq_lt_sq₀ (div_nonneg (by linarith) a.le) (div_nonneg (by linarith) b.le),
    div_lt_div_iff₀ a b]
  linarith

/-- Measured or certified candidate delta for the unified fail-closed auto-gate. -/
structure Delta where
  /-- Traffic/byte delta (negative improves). -/
  bytes : ℚ
  /-- Wall-clock/latency delta (negative improves). -/
  time : ℚ
  /-- KL divergence delta (nonpositive preserves quality). -/
  kl : ℚ
  /-- Logical launch count for this admission contract, including a CUDA Graph replay counted
  as one logical execution. Literal kernel-node launches are accounted for separately. -/
  launches : ℕ
  /-- Batch-invariance flag. -/
  invariant : Bool

/-- Abstract fail-closed descriptor gate: strictly lowers bytes or time, has nonpositive
declared KL delta, uses `1` or `2` logical launches, and reports `invariant = true`.
External capacity, protected-quality, and evidence-validity requirements are checked
separately outside this five-field descriptor. -/
def enable (x : Delta) : Prop :=
  (x.bytes < 0 ∨ x.time < 0) ∧ x.kl ≤ 0 ∧ 1 ≤ x.launches ∧ x.launches ≤ 2 ∧ x.invariant

/-- Decidability of the admission predicate `enable`. -/
instance instDecidableEnable (x : Delta) : Decidable (enable x) := by
  unfold enable; infer_instance

/-- Default-OFF descriptor policy. Selects the candidate branch when `enable x` holds and
otherwise returns the baseline `⟨0, 0, 0, 1, true⟩`. A disabled input can already equal the
baseline, so `policy x = x ↔ enable x ∨ x = ⟨0, 0, 0, 1, true⟩` (see `policyEqSelf`). -/
def policy (x : Delta) : Delta := if enable x then x else ⟨0,0,0,1,true⟩

/-- **Conservativity of admission.** Any candidate dominating an admitted candidate `y` on
bytes, time, and KL with the same launch count and invariance flag is also admitted. -/
theorem conservative {x y : Delta} (h : enable y)
    (b : x.bytes ≤ y.bytes) (t : x.time ≤ y.time) (k : x.kl ≤ y.kl)
    (l : x.launches = y.launches) (i : x.invariant = y.invariant) : enable x :=
  ⟨h.1.imp (lt_of_le_of_lt b) (lt_of_le_of_lt t),k.trans h.2.1,
    by rw [l,i]; exact h.2.2⟩

/-- **Five-family fail-closed descriptor guard.** For every family `i : Fin 5`, the gated
`policy` guarantees a nonpositive declared KL delta, at most `2` logical launches, returned
flag `invariant = true`, and strict resource improvement whenever `enable (x i)` holds.
External capacity, protected-quality, and realized-KL soundness bounds remain separate
obligations. -/
theorem guardFive (x : Fin 5 → Delta) (i : Fin 5) :
    let y := policy (x i)
    y.kl ≤ 0 ∧ y.launches ≤ 2 ∧ y.invariant ∧
      (enable (x i) → y.bytes < 0 ∨ y.time < 0) := by
  intro y
  unfold y policy
  split
  · rename_i h
    exact ⟨h.2.1,h.2.2.2.1,h.2.2.2.2,fun _ => h.1⟩
  · rename_i h
    simp [h]

/-- Non-vacuity witnesses: one admitted delta, two rejected deltas (no resource gain;
positive declared KL delta), matched positive-resource prices emitting one and two tokens
per cycle, and both directions of `loss2` separation. -/
theorem witnesses :
    enable ⟨-100,0,0,1,true⟩ ∧ ¬enable ⟨0,1,0,1,true⟩ ∧
    ¬enable ⟨-1,-1,1,1,true⟩ ∧
    matched ⟨128,16,64,1⟩ ⟨128,32,128,2⟩ ∧
    loss2 2 1 2 0 < loss2 2 1 0 1 ∧ loss2 1 2 0 2 < loss2 1 2 1 0 := by
  norm_num [enable,matched,loss2]

/-! ## 4. Deterministic 4-token paired-channel contract and seven-architecture bridge -/

/-- Deterministic per-coordinate shared + routed + paired-C5 + Engram reduction driven by a
4-token causal suffix window. -/
def finish {H : HubSpec} {F : Type} (op : NonAssocOp F) (mul : F → F → F)
    (si : F → F) (down : F × F → F)
    (read : (Fin 4 → Option (Fin H.vocab)) → Fin H.d → F × List F × (Fin 4 → F) × F)
    (u : Fin 4 → Option (Fin H.vocab)) (i : Fin H.d) :=
  let (a, r, x, e) := read u i
  foldLeftTree op a (r ++ [down (pair mul si x), e])

/-- Deferred-push 4-token suffix stability contract for a hub specification `H`. -/
def stable (H : HubSpec) : Prop :=
  ∀ {β F : Type} {S P a γ : ℕ} (f : Builder P (Fin H.vocab) β)
    (x : ℕ → Fin H.vocab) (b : Buf (Fin H.vocab) β),
    0 < P → okAt S f x b → a ≤ γ →
    ∀ (op : NonAssocOp F) (mul : F → F → F) (si : F → F) (down : F × F → F)
      (read : (Fin 4 → Option (Fin H.vocab)) → Fin H.d → F × List F × (Fin 4 → F) × F),
    let t := b.len+a
    let run := finish (H := H) op mul si down read
    run (tail4 (pushTo S f x b (b.len+γ+1)).kv t) = run (tail4 (serial S f x b a).kv t)

/-- Every hub specification satisfies the deterministic 4-token suffix stability contract. -/
theorem stableHub (H : HubSpec) : stable H := by
  intro β F S P a γ f x b hp hb ha op mul si down read t run
  exact (commit f x b hp hb ha run).2.2.2

/-- **Seven-architecture resident N-gram + MoE hub bridge.** Every member of
`DenseAttentionBridge.family` is ready, `Certified`, structurally inhabited (`HubModel H`),
satisfies `stable H`, inherits Module #50 `OptimizedPlan` certification through Module #52
`sevenNative` (with `planLaw`), obeys symmetric W8 `int32` dot safety over its actual width
`H.d`, and guarantees a nonpositive declared KL delta under the five-family fail-closed
`policy` (realized model-quality guarantees additionally require a sound bound relating the
declared delta to actual forward-KL change). -/
theorem sevenNGramMoEResidentHubBridge :
    ∀ H ∈ family, ready H = true ∧ Certified H ∧ Nonempty (HubModel H) ∧ stable H ∧
      (∃ R : OptimizedPlan H, PlanCertified H R ∧ planLaw H R) ∧
      (∀ x y : Fin H.d → ℤ, (∀ i, |x i| ≤ 127) → (∀ i, |y i| ≤ 127) →
        |∑ i, x i*y i| ≤ 2147483647) ∧
      (∀ f : HubModel H → Fin 5 → Delta, ∀ M i, (policy (f M i)).kl ≤ 0) := by
  intro H h
  have a := sevenNative H h
  have b := sevenBridge H h
  refine ⟨a.1,b.1,b.2,stableHub H,a.2.2.2.2.2.2,?_,fun f M i => (guardFive (f M) i).1⟩
  intro x y hx hy
  apply dotSafe x y hx hy
  rw [card_univ, Fintype.card_fin]
  simp only [family, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> decide

end
end Chord.V80.NGramMoEResident

/-! ## 5. O6 selective healing, CED allocation, and out-of-core memory accounting -/

namespace Chord.V80.Heal
noncomputable section
open Finset Chord.V67 Chord.V70 Chord.V71 Chord.V73 Chord.V73.DeepSeekV41
open ParetoHub DenseAttentionBridge OutOfCoreStreaming ExecutableHub

/-- **Finite-budget CED encoder/decoder allocation.** Any nonempty feasible subset of `A`
within budget `35,000,000,000` attains a minimizer of the combined bank-plus-decoder squared
norm, and its bank term obeys the `m² * a` coherent amplification floor
(`ced_coherent_amplification_floor`). -/
theorem allocate {D m : ℕ} (A : Finset ((Fin 20 → ℕ) × (Fin 20 → ℕ))) (cost : (Fin 20 → ℕ) × (Fin 20 → ℕ) → ℕ)
    (ok : ∃ x ∈ A, cost x ≤ 35000000000)
    (bank : (Fin 20 → ℕ) → Fin m → Vec D) (dec : Fin 20 → ℕ → Vec D) :
    let E := fun x : (Fin 20 → ℕ) × (Fin 20 → ℕ) => ‖(∑ i, bank x.1 i) + ∑ j, dec j (x.2 j)‖ ^ 2
    ∃ x ∈ A, cost x ≤ 35000000000 ∧ (∀ y ∈ A, cost y ≤ 35000000000 → E x ≤ E y) ∧
      ∀ a : ℝ, (∀ i j, a ≤ inner ℝ (bank x.1 i) (bank x.1 j)) → (m:ℝ)^2*a ≤ ‖∑ i, bank x.1 i‖^2 := by
  intro E
  obtain ⟨z,hz,h⟩ := ok
  obtain ⟨x,hx,least⟩ := exists_min_image (A.filter fun y => cost y ≤ 35000000000) E
    ⟨z,mem_filter.mpr ⟨hz,h⟩⟩
  exact ⟨x,(mem_filter.mp hx).1,(mem_filter.mp hx).2,fun y hy b => least y (mem_filter.mpr ⟨hy,b⟩),
    fun a c => (ced_coherent_amplification_floor _ a c).1⟩

/-- **Out-of-core streaming & O6 optimizer memory accounting.** Exact expansion of `vram`
under the conservative decimal `22,000,000,000 B` GPU limit and `pinned` under host
`ramCap = 56,908,316,672 B` (`OOC35.2.1`), together with the strict `8 N < 16 N` ATG-vs-Adam
training-state byte cut against the FP32-master-inclusive mixed-precision AdamW baseline
(`trainingLedger`) for every `N > 0`. -/
theorem memory (p d r N gpu host : ℕ) (hn : 0 < N) :
    (vram p d r + gpu < 22000000000 ∧ pinned p d r + GiB + host ≤ ramCap ↔
      4*p + 4*frame d r + 96*d*d + 6*GiB + gpu < 22000000000 ∧
      4*p + 2*frame d r + GiB + host ≤ 56908316672) ∧
    2*N + 2*N + atgStateBytes N = 8*N ∧ 2*N + 2*N + adamStateBytes N + 4*N = 16*N ∧
    8*N < 16*N := by
  refine ⟨?_, (trainingLedger N).2.2.1, (trainingLedger N).2.2.2, by omega⟩
  rw [OOC35.2.1]
  unfold vram pinned arena
  omega

/-- Single paired C5 nonlinear channel `(SiLU(g) SiLU(h)) • x + (u v) • y` in `Vec d`. -/
def c5 {d : ℕ} (x y : Vec d) (g h u v : ℝ) :=
  (silu g * silu h) • x + (u*v) • y

/-- **Seven-architecture ready-Hub lifter.** Any property `P` proved for every ready
`HubSpec` lifts across all 7 members of `DenseAttentionBridge.family` together with
`ready H = true` and `ExecutableCertificate H`. -/
theorem sevenLift (P : HubSpec → Prop) (h : ∀ H, ready H = true → P H) :
    ∀ H ∈ family, ready H = true ∧ ExecutableCertificate H ∧ P H := by
  intro H mem
  have ok := List.all_eq_true.mp readyLedger H mem
  exact ⟨ok, sevenExecutableBridge H mem, h H ok⟩

/-- **Earliest qualifying drop.** Whenever a finite index set `S` contains a drop of at least
`δ > 0`, it contains a minimum index `i ∈ S` where `v (i + 1) < v i`, `δ ≤ v i - v (i + 1)`,
and every earlier `j ∈ S` drops by strictly less than `δ`. -/
theorem firstDrop (S : Finset ℕ) (v : ℕ → ℝ) (δ : ℝ) (hd : 0 < δ)
    (h : ∃ i ∈ S, δ ≤ v i - v (i+1)) :
    ∃ i ∈ S, v (i+1) < v i ∧ δ ≤ v i - v (i+1) ∧ ∀ j ∈ S, j < i → v j - v (j+1) < δ := by
  obtain ⟨k,hk,e⟩ := h
  obtain ⟨i,hi,l⟩ := exists_min_image (S.filter fun j => δ ≤ v j - v (j+1)) id
    ⟨k, mem_filter.mpr ⟨hk,e⟩⟩
  obtain ⟨a,b⟩ := mem_filter.mp hi
  exact ⟨i,a,sub_pos.mp (hd.trans_le b),b,fun j hj lt => lt_of_not_ge fun p =>
    lt.not_ge (l j (mem_filter.mpr ⟨hj,p⟩))⟩

/-- **Single-fiber C5 residual gain + noisy O6 PL healing envelope.** For any ready hub `H`,
combining the weighted C5 residual fiber identity (`ssd_fiber_projection`), Hoeffding
logit-oscillation sandwich (`fisher_hoeffding_sandwich`), and `T` steps of noisy descent
under the supplied PL and alignment witnesses yields a geometrically contracted upper
envelope around the supplied noise floor `P`. Certifying strict realized KL improvement
`F T < F 0` additionally requires checking that this envelope lies strictly below `F 0`. -/
theorem heal {H : HubSpec} (ok : ready H = true) {ι : Type} (S : Finset ι)
    (w β : ι → ℝ) (hw : ∀ i ∈ S, 0 ≤ w i) (hW : 0 < ∑ i ∈ S, w i)
    (ffn : ι → Vec H.d) (x y : Vec H.d) (g h up v : ι → ℝ)
    (z : ι → Fin H.vocab → ℝ) (u : ℕ → ι → Fin H.vocab → ℝ)
    (G V s e : ℕ → ℝ) (T : ℕ) (L C a μ b : ℝ)
    (ha : 0 < a) (hc : C*a ≤ 1) (hm : 0 < μ) (hq : 0 ≤ 1 - 2*(a/4)*μ) :
    let hv : 0 < H.vocab := lt_trans zero_lt_one (dimensions ok).2.2.1
    let r := fun i => ffn i - c5 x y (g i) (h i) (up i) (v i)
    let W := ∑ i ∈ S, w i
    let m := W⁻¹ • ∑ i ∈ S, w i • r i
    let F := fun t => ∑ i ∈ S, w i * klSoftmax (z i) (z i + u t i)
    let P := b / (2*(a/4)*μ)
    (∀ i ∈ S, osc hv (u 0 i) ≤ L * ‖r i - m‖ + |β i|) →
    (∀ t < T, 2*μ*F t ≤ (G t)^2) →
    (∀ t < T, 0 ≤ G t ∧ 0 ≤ V t ∧ G t ≤ V t + e t ∧ V t - e t ≤ s t ∧
      F (t+1) - F t ≤ -(a*V t)*s t + C/2*(a*V t)^2 ∧ 5*a/2*(e t)^2 ≤ b) →
    F T ≤ P + (1-2*(a/4)*μ)^T *
      (L^2/8 * ((∑ i ∈ S, w i * ‖r i‖^2) - W * ‖m‖^2) +
        (∑ i ∈ S, w i * (2*L*‖r i - m‖*|β i| + |β i|^2)/8) - P) := by
  intro hv r W m F P h0 pl step
  have hs (t : ℕ) (ht : t < T) : F (t+1) - F t ≤ -(a/4)*(G t)^2 + b := by
    obtain ⟨hg,hv',hd,hs,hu,hb⟩ := step t ht
    rw [← neg_div]
    exact (noisy_descent ha.le hc hg hv' hd hs hu).trans (add_le_add le_rfl hb)
  have q := pl_strict_contraction_steady_state F (fun t => (G t)^2) T (by positivity) hm hq pl hs
  refine q.2.2.1.trans (add_le_add le_rfl (mul_le_mul_of_nonneg_left (sub_le_sub ?_ le_rfl) (pow_nonneg hq T)))
  have f := (ssd_fiber_projection S w r hw hW 0).2.2.2
  simp only [sub_zero] at f
  change _ - _ = W * ‖m‖ ^ 2 at f
  rw [← f, sub_sub_cancel, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun i hi => ?_
  have k := (fisher_hoeffding_sandwich hv (z i) (u 0 i)).2.trans (min_le_right _ _)
  have j := pow_le_pow_left₀ (osc_nonneg hv _) (h0 i hi) 2
  refine (mul_le_mul_of_nonneg_left (k.trans (div_le_div_of_nonneg_right j (by norm_num))) (hw i hi)).trans ?_
  exact le_of_eq (by ring)

end
end Chord.V80.Heal

/-! ## 6. Cross-operator N-gram auto-gate equivalences and V65/V71 harm witnesses -/

namespace Chord.Issue2103
noncomputable section
open Chord.V71 Chord.V72

/-- Robust default-OFF cross-operator auto-gate predicate: positive denominators `s, t`,
valid quality interval `lo ≤ hi`, strict throughput gain `x * t < y * s`, and worst-case
quality regret bound `R ≤ ε + lo`. -/
def gate (x y s t R lo hi ε : ℝ) : Prop :=
  0 < s ∧ 0 < t ∧ lo ≤ hi ∧ x*t < y*s ∧ R ≤ ε + lo

/-- **Robust auto-gate equivalence.** Under `s > 0`, `t > 0`, `lo ≤ hi`, `gate` holds iff
candidate throughput `y / t` strictly beats `x / s` and `R - g ≤ ε` for every `g ∈ [lo, hi]`
(`iso_sandwich`). -/
theorem gate_iff {x y s t R lo hi ε : ℝ}
    (hs : 0 < s) (ht : 0 < t) (h : lo ≤ hi) :
    gate x y s t R lo hi ε ↔
    x/s < y/t ∧ ∀ g, lo ≤ g → g ≤ hi → R - g ≤ ε := by
  rw [div_lt_div_iff₀ hs ht, (iso_sandwich (G := lo) le_rfl h).1]
  simp [gate, hs, ht, h]

/-- **Sound interval intersection.** Intersecting two enclosures `[l, u]` and `[a, b]` of `z`
preserves containment of `z` inside `[max l a, min u b] ⊆ [l, u]`. -/
theorem tighten {l u a b z : ℝ}
    (p : l ≤ z ∧ z ≤ u) (q : a ≤ z ∧ z ≤ b) :
    l ≤ max l a ∧ max l a ≤ z ∧ z ≤ min u b ∧ min u b ≤ u :=
  ⟨le_max_left _ _, max_le p.1 q.1, le_min p.2 q.2, min_le_left _ _⟩

/-- Synthetic one-slot binary draft emission indicator over a `SharedForwardInput 16 2`:
emits `2` tokens when `forward65 p 12 < forward65 p 10`, else `1`. -/
def emit (p : SharedForwardInput 16 2) : ℝ :=
  if forward65 p 12 < forward65 p 10 then 2 else 1

/-- **Positive V65 drafting witness.** An `ImplementationDerived` V65 input exists where the
synthetic one-slot binary draft admits `gate` with `1/2 < emit p / 3` (`2/3 > 1/2`). -/
theorem win : ∃ p : SharedForwardInput 16 2, ImplementationDerived p ∧
    gate 1 (emit p) 2 3 0 0 0 0 ∧ (1 : ℝ)/2 < emit p/3 := by
  obtain ⟨p, hp, _, _, _, _, _, _, H⟩ :=
    v64_v65_eviction_forward_separation
  refine ⟨p, hp, ?_⟩
  have h : forward65 p 12 < forward65 p 10 := H 12 (by decide)
  norm_num [gate, emit, h]

/-- **Harmful V65 drafting counterexample.** An `ImplementationDerived` V65 input exists
where the same draft fails `gate` with `emit p / 3 < 1/2` (`1/3 < 1/2`). -/
theorem harm : ∃ p : SharedForwardInput 16 2, ImplementationDerived p ∧
    ¬ gate 1 (emit p) 2 3 0 0 0 0 ∧ emit p/3 < (1 : ℝ)/2 := by
  obtain ⟨p, hp, _, _, _, _, H⟩ := v65_defeated_counterexamples.1
  refine ⟨p, hp, ?_⟩
  have h : ¬ forward65 p 12 < forward65 p 10 := not_lt.mpr H.le
  norm_num [gate, emit, h]

/-- **Quality-veto counterexample.** Even with strict throughput gain (`1/2 < 2/3`), a
worst-case regret `R = 1 > 0 + 0` forces `¬ gate`. -/
theorem veto : (1 : ℝ)/2 < 2/3 ∧ ¬ gate 1 2 2 3 1 0 1 0 := by
  norm_num [gate]

/-- **Cold-miss latency counterexample.** With `ssdCeil 48 8 = 6`, cold-fetch latency
`2 + 6*2 = 14 > 10` exceeds the `13`-tick baseline so `gate` rejects it. -/
theorem cold : 10 < 2 + ssdCeil 48 8 * 2 ∧
    ¬ gate 1 1 13 (max 10 (2 + ssdCeil 48 8 * 2) : ℕ) 0 0 0 0 := by
  norm_num [gate, ssdCeil]

open Chord.V67 Chord.V70 in
/-- **Exact forward-KL tilt improvement iff** (`DeepSeekV41.kl_tilt_identity`): adding logit
perturbation `u` to student logits `s` strictly lowers forward KL to target `z` iff
`KL(p_s ‖ p_{s+u}) < ∑ (p_z - p_s) · u`. -/
theorem forward_kl_iff {V : ℕ} (hv : 0 < V) (z s u : Fin V → ℝ) :
    klSoftmax z (s + u) < klSoftmax z s ↔
    klSoftmax s (s + u) < ∑ i, (softmaxVec z i - softmaxVec s i) * u i := by
  rw [Chord.V73.DeepSeekV41.kl_tilt_identity hv z s u,
      sub_lt_iff_lt_add, add_lt_add_iff_left]

end
end Chord.Issue2103

/-! ## 7. Unified seven-architecture bridge composing all three namespaces -/

namespace Chord.V80.NGramMoEResident
noncomputable section
open Finset Chord Chord.V67 Chord.V70 Chord.V71 Chord.V72
open ParetoHub ExecutableHub DenseAttentionBridge DecodeRegimeOptimization
open PromptSubcircuitAndMTP NativeMTPKernel OutOfCoreStreaming

/-- **Unified seven-architecture N-gram + MoE + O6 Healing + Auto-Gate bridge.** For every
member of `DenseAttentionBridge.family`, composes:
1. All guarantees of `sevenNGramMoEResidentHubBridge` (readiness, `Certified`, `HubModel`,
   4-token suffix stability, Module #50 `OptimizedPlan` certification inherited through
   Module #52 `sevenNative` with `planLaw`, `H.d`-wide W8 `int32` dot safety, and a
   nonpositive declared KL delta under the 5-family fail-closed `policy`; realized quality
   additionally requires a sound bound relating the declared delta to actual forward-KL
   change),
2. `ExecutableCertificate H` (via `Heal.sevenLift`),
3. Exact `O6` `8N < 16N` training-state byte cut for all `N > 0` (`Heal.memory`),
4. Exact forward-KL tilt improvement characterization at the architecture's actual positive
   vocabulary `H.vocab` (`Issue2103.forward_kl_iff`), and
5. The concrete V65/V71 win, harm, quality-veto, and cold-miss auto-gate witnesses. -/
theorem sevenUnifiedNGramHealBridge :
    ∀ H ∈ family,
      ready H = true ∧ Certified H ∧ ExecutableCertificate H ∧ Nonempty (HubModel H) ∧
      stable H ∧ (∃ R : OptimizedPlan H, PlanCertified H R ∧ planLaw H R) ∧
      (∀ x y : Fin H.d → ℤ, (∀ i, |x i| ≤ 127) → (∀ i, |y i| ≤ 127) →
        |∑ i, x i*y i| ≤ 2147483647) ∧
      (∀ f : HubModel H → Fin 5 → Delta, ∀ M i, (policy (f M i)).kl ≤ 0) ∧
      (∀ N : ℕ, 0 < N →
        2*N + 2*N + atgStateBytes N = 8*N ∧ 2*N + 2*N + adamStateBytes N + 4*N = 16*N ∧
        8*N < 16*N) ∧
      (∀ z s u : Fin H.vocab → ℝ,
        klSoftmax z (s + u) < klSoftmax z s ↔
        klSoftmax s (s + u) < ∑ i, (softmaxVec z i - softmaxVec s i) * u i) ∧
      (∃ p : SharedForwardInput 16 2, ImplementationDerived p ∧
        Issue2103.gate 1 (Issue2103.emit p) 2 3 0 0 0 0 ∧ (1 : ℝ)/2 < Issue2103.emit p/3) ∧
      (∃ p : SharedForwardInput 16 2, ImplementationDerived p ∧
        ¬ Issue2103.gate 1 (Issue2103.emit p) 2 3 0 0 0 0 ∧ Issue2103.emit p/3 < (1 : ℝ)/2) ∧
      ((1 : ℝ)/2 < 2/3 ∧ ¬ Issue2103.gate 1 2 2 3 1 0 1 0) ∧
      (10 < 2 + ssdCeil 48 8 * 2 ∧
        ¬ Issue2103.gate 1 1 13 (max 10 (2 + ssdCeil 48 8 * 2) : ℕ) 0 0 0 0) := by
  intro H hh
  obtain ⟨ok, cert, inh, stab, plan, dotb, guard⟩ := sevenNGramMoEResidentHubBridge H hh
  obtain ⟨_, ex, _⟩ := Heal.sevenLift (fun _ => True) (fun _ _ => trivial) H hh
  have hv : 0 < H.vocab := lt_trans zero_lt_one (dimensions ok).2.2.1
  exact ⟨ok, cert, ex, inh, stab, plan, dotb, guard,
    fun N hN => (Heal.memory 0 0 0 N 0 0 hN).2,
    fun z s u => Issue2103.forward_kl_iff hv z s u,
    Issue2103.win, Issue2103.harm, Issue2103.veto, Issue2103.cold⟩


/-- Positive-emission matched-budget predicate: excludes zero-denominator `Price` degeneracy. -/
def validMatched (p q : Price) : Prop :=
  0 < p.emitted ∧ 0 < q.emitted ∧ matched p q

/-- **Positive-emission resource equivalence.** For positive emission counts, `validMatched`
is equivalent to equal stored bytes together with equal rational operations and traffic per
emitted token. -/
theorem validMatchedIff (p q : Price) :
    validMatched p q ↔
      0 < p.emitted ∧ 0 < q.emitted ∧ p.bytes = q.bytes ∧
      (p.ops : ℚ) / p.emitted = (q.ops : ℚ) / q.emitted ∧
      (p.traffic : ℚ) / p.emitted = (q.traffic : ℚ) / q.emitted := by
  unfold validMatched matched
  constructor
  · rintro ⟨hp, hq, hb, ho, ht⟩
    have hpq : (0 : ℚ) < p.emitted := Nat.cast_pos.mpr hp
    have hqq : (0 : ℚ) < q.emitted := Nat.cast_pos.mpr hq
    refine ⟨hp, hq, hb, (div_eq_div_iff hpq.ne' hqq.ne').mpr (by exact_mod_cast ho),
      (div_eq_div_iff hpq.ne' hqq.ne').mpr (by exact_mod_cast ht)⟩
  · rintro ⟨hp, hq, hb, ho, ht⟩
    have hpq : (0 : ℚ) < p.emitted := Nat.cast_pos.mpr hp
    have hqq : (0 : ℚ) < q.emitted := Nat.cast_pos.mpr hq
    refine ⟨hp, hq, hb, ?_, ?_⟩
    · exact_mod_cast (div_eq_div_iff hpq.ne' hqq.ne').mp ho
    · exact_mod_cast (div_eq_div_iff hpq.ne' hqq.ne').mp ht

/-- **Exact `policy` fixed-point and launch-range characterization.** `policy x = x` holds iff
either `enable x` holds or `x` already equals the baseline `⟨0, 0, 0, 1, true⟩`, and the
returned logical launch count always lies in `[1, 2]`. -/
theorem policyEqSelf (x : Delta) :
    (policy x = x ↔ enable x ∨ x = ⟨0,0,0,1,true⟩) ∧
    1 ≤ (policy x).launches ∧ (policy x).launches ≤ 2 := by
  unfold policy
  split
  · rename_i h
    exact ⟨⟨fun _ => Or.inl h, fun _ => rfl⟩, h.2.2.1, h.2.2.2.1⟩
  · rename_i h
    exact ⟨⟨fun e => Or.inr e.symm, fun o => o.elim (fun he => False.elim (h he)) Eq.symm⟩,
      by decide, by decide⟩

/-- **Persistent seven-architecture distinctness.** `DenseAttentionBridge.family` has exact
cardinality `7` with pairwise distinct records. -/
theorem familyDistinct : family.length = 7 ∧ family.Nodup := by
  refine ⟨rfl, List.Nodup.of_map (fun H : HubSpec => (H.d, H.banks, H.head)) ?_⟩
  decide

/-- **Realized-KL non-regression transfer.** Whenever a candidate's declared KL delta
soundly upper-bounds the realized forward-KL change `realizedKL - baseKL` (or falls back to
baseline with zero realized change), the gated `policy` guarantees `realizedKL ≤ baseKL`. -/
theorem realizedKLNonRegression (x : Delta) (baseKL candKL : ℚ)
    (hsound : enable x → candKL - baseKL ≤ x.kl) :
    (if enable x then candKL else baseKL) ≤ baseKL := by
  split
  · rename_i h
    linarith [hsound h, h.2.1]
  · exact le_rfl

end
end Chord.V80.NGramMoEResident
