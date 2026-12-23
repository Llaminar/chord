-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.UniversalParetoHubV80
import Chord.NativeMTPKernelV80

/-!
# Chord v8.0 Module #58 — DLSS-Style Acceleration of Reasoning-Trace Distillation

Exact end-to-end accounting for accelerating teacher → student reasoning-trace distillation
with DLSS-style mechanisms: neural upscaling of the student, zero-backprop warmup, selective
super-resolution routed by forking-critical-decision (FCD) detection, rollout frame
generation via native MTP speculative decoding, survival-gated private verification,
indirect (active-query) teacher acceleration, and optimal staged curricula.

## Main results

* **End-to-end speedup.** `threePhase` (exact three-phase speedup and its break-even),
  `amdahl` (compression ceiling `1/(1-c)`), `warmup`, `wallAndGPU`, `frozen95`.
* **Selective super-resolution.** `confusion`, `crossover` (necessary and sufficient strict
  three-way crossover), `noFreeWake`, `noFreeWakeEq`, `routingWitness`, `prefixKL`,
  `additive`, `survival`, `isolated` / `privateWitness` (public state independent of private
  work).
* **Rollout frame generation.** `emissionLink`, `gatedExact` (exact speculative distribution
  preservation), `frame`, `splitWake`, `batchSplitWake`, `fixedBatchWitness`, `deferred`,
  `publishEq`, `publishFlush` (abstract dyadic-cache continuation validity without replay),
  `pooled`.
* **Teacher acceleration and staging.** `indirectO3`, `rolloutWallClockDominance`,
  `wallClockFeasibility`, `finiteSwitch`, `optimalSwitch`, `optimalSwitchBothEndpoints`,
  `stageBudget`, `acquisitionWitness`, `switchWitness`.
* **Physical witnesses and seven-architecture bridge.** `qwenWitness`, `qwenScanThreshold`,
  `sidecar`, `sevenPrices`, and `sevenDLSSDistillSpeedup`, inherited from
  `NativeMTPKernel.sevenNative` across every member of `DenseAttentionBridge.family`.

## Interpretation contract

* Probability-named parameters (`p, u, v, a, b, c, d, h`) and costs (`b, g, w, ...`) are
  modeled over `ℝ` with explicit positivity/range hypotheses where required; operational
  interpretation applies on valid probability domains (`[0, 1]`) and nonnegative prices.
* Necessity in `crossover` assumes the declared additive loss expression is exact rather
  than an upper bound.
* `sevenDLSSDistillSpeedup` establishes a conditional partial-byte crossover (head readout,
  recurrent state and W8 sidecar only, excluding backbone, KV traffic, tails and routing)
  at an externally supplied `0.9` four-draft acceptance scenario (`E = 4.0951`); the
  imported `planLaw` distribution invariance is independent of those assumed rates.
* Cache publication theorems (`deferred`, `publishEq`, `publishFlush`) apply to the
  abstract dyadic KV cache (retained input rows); they do not cover recurrent-state
  rollback or measured execution latency.

All speed statements are exact algebraic identities or thresholds over declared costs and
byte ledgers; no measured silicon throughput or model quality is claimed.
-/


namespace Chord.V80.DLSSDistillation
open Finset ParetoHub ExecutableHub DenseAttentionBridge
open DecodeRegimeOptimization PromptSubcircuitAndMTP NativeMTPKernel

noncomputable section

/-- Per-phase wall-clock (or GPU-hour) bill of one distillation run: teacher acquisition, student rollout and student training. -/
structure Bill where
  /-- Teacher-acquisition phase cost. -/
  teacher : ℝ
  /-- Student rollout (generation) phase cost. -/
  rollout : ℝ
  /-- Student training (forward/backward/optimizer) phase cost. -/
  train : ℝ

/-- Total baseline cost of the three phases. -/
def total (b : Bill) := b.teacher + b.rollout + b.train

/-- Accelerated cost: each phase scaled by its residual ratio in `r`, plus a fixed overhead `x`. -/
def price (b r : Bill) (x : ℝ) :=
  b.teacher*r.teacher + b.rollout*r.rollout + b.train*r.train + x

/-- **Exact three-phase speedup.** The end-to-end speedup is the reciprocal of the cost-share-weighted residual ratios plus normalized overhead, and it exceeds one iff the overhead is below the total phase savings. -/
theorem threePhase (b r : Bill) (x : ℝ) (hb : 0 < total b)
    (hp : 0 < price b r x) :
    total b / price b r x =
      1 / (b.teacher/total b*r.teacher + b.rollout/total b*r.rollout +
        b.train/total b*r.train + x/total b) ∧
    (1 < total b / price b r x ↔ x < b.teacher*(1-r.teacher) +
      b.rollout*(1-r.rollout) + b.train*(1-r.train)) := by
  constructor
  · have e : b.teacher/total b*r.teacher + b.rollout/total b*r.rollout +
        b.train/total b*r.train + x/total b = price b r x / total b := by
      unfold price
      field_simp
    rw [e, one_div, inv_div]
  · rw [lt_div_iff₀ hp]
    unfold total price
    constructor <;> intro h <;> linarith

/-- **Amdahl ceiling for compression.** Compressing a fraction `c` of the work caps the speedup at `1/(1-c)`, strictly below the cap iff the residual overhead is positive. -/
theorem amdahl (t c x : ℝ) (ht : 0 < t) (hc : c < 1) (hx : 0 ≤ x) :
    t / (t*(1-c)+x) ≤ 1/(1-c) ∧
    (t / (t*(1-c)+x) < 1/(1-c) ↔ 0 < x) := by
  have h := sub_pos.mpr hc
  have p : 0 < t*(1-c)+x := by positivity
  rw [div_le_div_iff₀ p h, div_lt_div_iff₀ p h]
  simp [hx]

/-- **Zero-backprop warmup crossover.** A closed-form fit replacing `n` backward passes pays off iff fit plus extra cost is below the saved backward work. -/
theorem warmup (n f b fit extra : ℝ) :
    n*f + fit + extra < n*(f+b) ↔ fit + extra < n*b := by
  rw [mul_add, add_assoc, add_lt_add_iff_left]

/-- Concrete wall-clock (`240/79`) and GPU-hour (`255/53`) three-phase speedup witnesses. -/
theorem wallAndGPU :
    total ⟨30,40,10⟩ / price ⟨30,40,10⟩ ⟨1/10,1/3,4/5⟩ 2 = 240/79 ∧
    total ⟨240,80,20⟩ / price ⟨240,80,20⟩ ⟨1/10,1/3,4/5⟩ 4 = 255/53 := by
  norm_num [total, price]

open Chord.V67 Chord.V73.UnifiedRep in
/-- **Protected frozen-feature feasibility.** Given a solution `d` of the projected normal
equations `(AP)ᵀ(y - APd) = 0`, a protected (nullspace-constrained) linear skill fit
recovering at least `95%` of target squared energy exists iff the minimum protected squared
prediction residual `‖y‖² - dᵀ(AP)ᵀy` is at most `‖y‖² / 20`. -/
theorem frozen95 {m n k : ℕ} (A : Rect m n) (B : Rect k n) (P : Rect n n)
    (y : RVec m) (d : RVec n) (h0 : B * P = 0)
    (fixP : ∀ v, B.mulVec v = 0 → P.mulVec v = v)
    (hd : (A * P).transpose.mulVec (y - (A * P).mulVec d) = 0) :
    (∃ v, B.mulVec v = 0 ∧ skillCost A y v ≤ normSq y / 20) ↔
      normSq y - dotProduct d ((A * P).transpose.mulVec y) ≤ normSq y / 20 := by
  obtain ⟨h,r,s⟩ := protectedProjectionMinimum A B P y d h0 fixP hd
  constructor
  · rintro ⟨v,hv,hc⟩
    exact (h.2 ⟨v,hv,rfl⟩).trans hc
  · exact fun he => ⟨_,r,s.le.trans he⟩

/-- Probability that the FCD router wakes the expensive path: true positives `p(1-v)` plus false positives `(1-p)u`. -/
def wake (p u v : ℝ) := p*(1-v)+(1-p)*u
/-- Expected per-token compute charge of selective super-resolution: base `b`, gate `g`, and wake cost `w` times the wake probability. -/
def charge (p u v b g w : ℝ) := b+g+w*wake p u v
/-- Expected per-token KL exposure from misrouting: missed positives `p v d` plus false-positive perturbations `(1-p) u e`. -/
def risk (p u v d e : ℝ) := p*v*d+(1-p)*u*e

/-- **Exact confusion-matrix accounting.** Averaging the per-cell charges over the routing confusion matrix equals `charge`. -/
theorem confusion (p u v b g w : ℝ) :
    p*((1-v)*(b+g+w)+v*(b+g)) +
    (1-p)*(u*(b+g+w)+(1-u)*(b+g)) = charge p u v b g w := by
  unfold charge wake
  ring

/-- **Strict three-way crossover.** The selective architecture beats both baselines on cost and on horizon-`H` KL exposure iff the gate cost and the accumulated misrouting risk are below the explicit slacks. -/
theorem crossover (H : ℕ) (p u v b g w l d e x y s t : ℝ) :
    let C := charge p u v b g w
    let L := l + H*risk p u v d e
    (C < x ∧ C < y ∧ L < s ∧ L < t) ↔
      g < min x y - b - w*wake p u v ∧
      H*risk p u v d e < min s t - l := by
  dsimp only [charge]
  rw [lt_sub_iff_add_lt, lt_sub_iff_add_lt, lt_sub_iff_add_lt,
    lt_min_iff, lt_min_iff]
  constructor
  · rintro ⟨a,h,c,k⟩
    exact ⟨⟨by linarith, by linarith⟩, by linarith, by linarith⟩
  · rintro ⟨⟨a,h⟩,c,k⟩
    exact ⟨by linarith, by linarith, by linarith, by linarith⟩

/-- **No free wake.** Under valid rates and nonnegative gate and wake costs, the selective charge is never below the base cost. -/
theorem noFreeWake (p u v b g w : ℝ) (hp : p ∈ Set.Icc (0 : ℝ) 1)
    (hu : 0 ≤ u) (hv : v ≤ 1) (hg : 0 ≤ g) (hw : 0 ≤ w) :
    b ≤ charge p u v b g w := by
  have h := mul_nonneg hw (add_nonneg (mul_nonneg hp.1 (sub_nonneg.mpr hv))
    (mul_nonneg (sub_nonneg.mpr hp.2) hu))
  unfold charge wake
  linarith

/-- Concrete positive and negative routing witnesses: a `10%` miss rate wins both budgets, while a `90%` miss rate violates the KL budget despite lower cost. -/
theorem routingWitness :
    let C := fun v => charge (1/20) (1/100) v 70 1 40
    let L := fun v => 1/1000 + 4096*risk (1/20) (1/100) v (1/10000) (1/100000)
    C (1/10) < 80 ∧ C (1/10) < 100 ∧ L (1/10) < 1/100 ∧
    L (1/10) < 1/200 ∧ 1/100 < L (9/10) ∧ C (9/10) < C (1/10) := by
  norm_num [charge, wake, risk]

open Chord.V73.OneShotQwen35 Chord.V73.UnifiedRep in
/-- **Prefix (coarse-graining) KL chain rule** via `MinimaxVocab.MV49`: the KL lost by merging cells equals the mass-weighted conditional within-cell KL. -/
theorem prefixKL {n m : ℕ} (f : Fin n → Fin m) (hf : Function.Surjective f)
    (p q : RVec n) (hp : prob p) (hq : prob q) :
    divg p q - divg (mass f p) (mass f q) =
      ∑ j, mass f p j * condCellKL f p q j :=
  sub_eq_iff_eq_add'.mpr (MinimaxVocab.MV49 f hf p q hp hq).1

/-- **Additive KL exposure.** Per-token increments bounded by `a + risk` accumulate to at most `H (a + risk)` over a horizon of `H` tokens. -/
theorem additive (H : ℕ) (K : ℕ → ℝ) (a p u v d e : ℝ)
    (zero : K 0 = 0)
    (step : ∀ i < H, K (i+1)-K i ≤ a + risk p u v d e) :
    K H ≤ H*(a + risk p u v d e) := by
  induction H with
  | zero => simp [zero]
  | succ n ih =>
    rw [Nat.cast_succ, add_mul, one_mul]
    linarith [ih (fun i hi => step i (by omega)), step n (by omega)]

/-- **Trajectory survival.** A constant per-token hazard `h` gives survival `(1-h)^N` after `N` tokens. -/
theorem survival (N : ℕ) (s : ℕ → ℝ) (h : ℝ) (init : s 0 = 1)
    (step : ∀ i < N, s (i+1) = s i * (1-h)) :
    s N = (1-h)^N := by
  induction N with
  | zero => simpa using init
  | succ n ih => rw [step n (by omega), ih (fun i hi => step i (by omega)), pow_succ]

/-- Public/private split run: the public state evolves only through `put`, while private work outputs are recorded per token. -/
noncomputable def run {S I X : Type} (put : S → I → S) (work : S → I → X)
    (s : S) : List I → S × List X
  | [] => (s, [])
  | i :: u =>
    let r := run put work (put s i) u
    (r.1, work s i :: r.2)

/-- **Exact public-state isolation.** The public state of `run` does not depend on the private work function. -/
theorem isolated {S I X : Type} (put : S → I → S) (a b : S → I → X)
    (s : S) (u : List I) :
    (run put a s u).1 = (run put b s u).1 := by
  induction u generalizing s with
  | nil => rfl
  | cons i u ih => exact ih (put s i)

/-- Non-vacuity of `isolated`: different private work functions give different private outputs with the same public state. -/
theorem privateWitness :
    run Nat.add Nat.add 1 [2,3] = (6,[3,6]) ∧
    run Nat.add Nat.mul 1 [2,3] = (6,[2,9]) := by decide

/-- Expected emitted tokens per speculative cycle with four drafts and per-position acceptance rates `a, b, c, d`. -/
def emit4 (a b c d : ℝ) := 1+a+a*b+a*b*c+a*b*c*d

/-- `emit4` coincides with the repository's `emitted 4` acceptance-product formula. -/
theorem emissionLink (p : ℕ → ℝ) :
    emitted 4 p = emit4 (p 0) (p 1) (p 2) (p 3) := by
  norm_num [emitted, Finset.sum_range_succ, Finset.prod_range_succ, emit4]
  ring

/-- **Exact speculative distribution preservation** for gated four-draft rollout frame generation on any filtered target. -/
theorem gatedExact {σ : Type} {v : ℕ} (c : Rule) (E : Domain v)
    (Z : PrefixKernel v) (Q : σ → PrefixKernel v)
    (yes bonus : σ → Fin v → σ) (no : σ → Fin v → Fin v → σ)
    (hE : ∀ k u, (E k u).Nonempty) (hq : ∀ s k u, ProbVec v (Q s k u))
    (s : σ) (k : ℕ) (u : Fin k → Fin v) (w : List (Fin v)) :
    stateTail (filtered c E Z) Q yes bonus no 4 4 s k u w =
      targetTail (filtered c E Z) k u w :=
  filtered_stateExact c E Z Q yes bonus no hE hq 4 4 s k u w

/-- **Rejection-weighted emission.** The expected emitted count equals `emit4`, and frame generation beats serial decoding iff verification cost is below the emitted serial cost minus draft and auxiliary costs. -/
theorem frame (a b c d serialCost draftCost verifyCost aux : ℝ)
    (hc : 0 < draftCost+verifyCost+aux) :
    let E := emit4 a b c d
    (1-a)+2*a*(1-b)+3*a*b*(1-c)+4*a*b*c*(1-d)+5*a*b*c*d = E ∧
    (1 < E*serialCost/(draftCost+verifyCost+aux) ↔
      verifyCost < E*serialCost-draftCost-aux) := by
  refine ⟨by unfold emit4; ring, ?_⟩
  rw [lt_div_iff₀ hc]
  constructor <;> intro h <;> linarith

/-- **Split private verification crossover.** Gating the late verification by survival `a b` pays off iff its fee is below the saved late work. -/
theorem splitWake (a b first late fee : ℝ) :
    first+a*b*late+fee < first+late ↔ fee < (1-a*b)*late := by
  constructor <;> intro h <;> linarith

/-- Fixed-batch witness: at conditional acceptance `0.9`, `emit4` is `4.0951`. For eight
independent rows, the probability `(1 - 0.9²)^8` that no row survives both early proposals
(permitting the shared late kernel to be skipped) is below `1%`, whereas the single-row
skip probability `1 - 0.9² = 0.19` exceeds `1%`. -/
theorem fixedBatchWitness :
    emit4 (9/10) (9/10) (9/10) (9/10) = 40951/10000 ∧
    (1-(9/10 : ℝ)^2)^8 < 1/100 ∧ (1/100 : ℝ) < 1-(9/10)^2 := by
  norm_num [emit4]

/-- **Deferred dyadic construction.** On the abstract dyadic KV cache (Module #52), KV-only
pushes reproduce the serial cache views for up to five retained input rows, and trimming an
eagerly constructed tree matches the serial node map. -/
theorem deferred {α β : Type} (f : Builder 16 α β) (x : ℕ → α)
    (b : Buf α β) (hb : okAt 4 f x b) (m : ℕ) (hm : m ≤ 5) :
    viewAt 4 16 256 (b.len+m) (pushKVOnly x b (b.len+5)) =
      viewAt 4 16 256 (b.len+m) (serial 4 f x b m) ∧
    (trim 4 16 (pushTo 4 f x b (b.len+5)) (b.len+m)).node =
      (serial 4 f x b m).node :=
  ⟨deferredRowParity f x b (by decide) hb hm (by decide) id,
    (crop_serial f x b (by decide) hb hm).2.2⟩

section Publish
variable {α β : Type} {S P : ℕ}

/-- Publish exactly `m` retained input rows out of `g` speculative ones on the abstract
dyadic KV cache: keep KV rows and build only the newly completed dyadic nodes. -/
def publishAccepted (S : ℕ) (f : Builder P α β) (x : ℕ → α) (b : Buf α β) (g m : ℕ) : Buf α β :=
  let z := pushKVOnly x b (b.len + g)
  ⟨b.len + m, z.kv, fun l i =>
    if countAt S P b.len l ≤ i ∧ i < countAt S P (b.len + m) l
    then some (buildAt S f z.kv l i) else b.node l i⟩

/-- Acceptance-only publication equals trimming the fully pushed speculative cache to the accepted length. -/
theorem publishEq (f : Builder P α β) (x : ℕ → α) (b : Buf α β)
    (hb : okAt S f x b) {m g : ℕ} (hm : m ≤ g) :
    publishAccepted S f x b g m = trim S P (pushTo S f x b (b.len + g)) (b.len + m) := by
  have hmono (l : ℕ) : countAt S P (b.len + m) l ≤ countAt S P (b.len + g) l :=
    Nat.div_le_div_right (Nat.div_le_div_right (Nat.sub_le_sub_right (by omega) S))
  unfold publishAccepted trim
  dsimp only [pushKVOnly, pushTo]
  congr 1
  funext l i
  by_cases hi : i < countAt S P (b.len + m) l
  · simp only [hi, and_true, lt_of_lt_of_le hi (hmono l), not_le.mpr hi, ite_false]
  · by_cases hj : i < countAt S P (b.len + g) l
    · have h0 : countAt S P b.len l ≤ countAt S P (b.len + m) l :=
        Nat.div_le_div_right (Nat.div_le_div_right (Nat.sub_le_sub_right (by omega) S))
      simp only [hi, hj, not_lt.mp hi, and_false, ite_false, and_self, ite_true]
      rw [hb.2, imageAt, ite_eq_right (by omega)]
    · simp only [hi, hj, and_false, ite_false]

/-- Acceptance-only publication is a valid abstract dyadic KV cache (`okAt`) for any
continuation agreeing on the `m` retained input rows, and remains valid after the next push
(no dyadic-tree replay is needed on rejection rollback). -/
theorem publishFlush (f : Builder P α β) (x y : ℕ → α) (b : Buf α β)
    (hp : 0 < P) (hb : okAt S f x b) {m g : ℕ} (hm : m ≤ g)
    (hagree : ∀ j < b.len + m, x j = y j) :
    let c := publishAccepted S f x b g m
    okAt S f y c ∧ okAt S f y (pushTo S f y c (b.len + m + 1)) := by
  have he := crop_exact f x b hp hb (t := b.len + m) (u := b.len + g) (by omega) (by omega)
  have ht := push_ok f x b hp hb (u := b.len + m) (by omega)
  have hy : okAt S f y (publishAccepted S f x b g m) := by
    rw [publishEq f x b hb hm]
    refine ⟨fun j hj => (he.2.1 j hj).trans ((ht.1 j hj).trans (hagree j hj)), ?_⟩
    refine (he.2.2.trans ht.2).trans ?_
    funext l i
    dsimp only [pushTo, trim, imageAt]
    by_cases hi : i < countAt S P (b.len + m) l
    · rw [ite_eq_left hi, ite_eq_left hi]
      congr 1
      unfold buildAt
      congr 1
      funext j
      have h := end_le hp hi
      rw [Nat.add_mul, one_mul] at h
      exact hagree _ (by omega)
    · rw [ite_eq_right hi, ite_eq_right hi]
  exact ⟨hy, push_ok f y _ hp hy (Nat.le_succ _)⟩

end Publish

open Chord.V73.GroupedPaged.Subquadratic in
/-- **Physical pooling charge.** The pooled cell reads of simultaneous verification are bounded by shared plus per-draft cells (`poolCharge`). -/
theorem pooled {B : ℕ} (F E : Fin B → Fin 5 → Cells) (G : Fin B → Cells)
    (w : Fin B → ℕ) (h : ∀ i j, F i j ⊆ G i ∪ E i j) :
    ∑ i, w i * (physPool (F i)).card ≤
      ∑ i, w i * ((G i).card + ∑ j, (E i j).card) :=
  poolCharge F E G w h

/-- **Indirect teacher-token crossover** (cleared-denominator form of the `O3` acquisition comparison). -/
theorem indirectO3 (q k r h d₁ d₃ : ℝ) (a : 0 < d₁) (b : 0 < d₃) :
    r * (q + h/d₃) ≤ k/d₁^2 ↔
      r * (q*d₃+h)*d₁^2 ≤ k*d₃ := by
  rw [le_div_iff₀ (by positivity : 0 < d₁^2)]
  field_simp

/-- **Rollout wall-clock dominance.** Accelerated rollout plus residual and overhead beats the baseline iff the cleared inequality holds. -/
theorem rolloutWallClockDominance (n s t q r v : ℝ) (hs : 0 < s) (ht : 0 < t) :
    n/s + r/t + v < q/t ↔ n*t + v*s*t < (q-r)*s := by
  field_simp
  constructor <;> intro h <;> linarith

/-- **General finite optimal switch.** A finite nonempty schedule set has a cost minimizer, and some schedule beats the monolithic budget iff the minimizer does. -/
theorem finiteSwitch (T : Finset ℕ) (ne : T.Nonempty) (early late fee : ℕ → ℝ)
    (mono : ℝ) :
    ∃ k ∈ T, (∀ t ∈ T, early k + late k + fee k ≤ early t + late t + fee t) ∧
      ((∃ t ∈ T, early t + late t + fee t < mono) ↔
        fee k < mono - early k - late k) := by
  obtain ⟨k,hk,h⟩ := exists_min_image T (fun t => early t + late t + fee t) ne
  refine ⟨k,hk,h,?_⟩
  constructor
  · rintro ⟨t,ht,lt⟩
    linarith [(h t ht : early k + late k + fee k ≤ early t + late t + fee t)]
  · intro lt
    exact ⟨k,hk,by linarith⟩

/-- Quadratic staged-curriculum cost model with switch time `t`. -/
def course (A a b fee t : ℝ) := A + fee - a*t + b*t^2/2

/-- **Closed-form switching law.** The unique minimizer of `course` is `a/b`, and staging beats budget `M` iff the fee is below `M - A + a²/(2b)`. -/
theorem optimalSwitch (A a b fee N M : ℝ) (hb : 0 < b)
    (lo : 0 < a/b) (hi : a/b < N) :
    let k := a/b
    k ∈ Set.Ioo (0 : ℝ) N ∧
    (∀ t : ℝ, t ≠ k → course A a b fee k < course A a b fee t) ∧
    (course A a b fee k < M ↔ fee < M-A + a^2/(2*b)) := by
  refine ⟨⟨lo,hi⟩, ?_, ?_⟩
  · intro t ht
    have h := mul_pos hb (sq_pos_of_ne_zero (sub_ne_zero.mpr ht))
    unfold course
    linarith [show b*(a/b) = a by field_simp,
      show b*(a/b)*t = a*t by field_simp,
      show b*(a/b)^2 = a*(a/b) by field_simp]
  · unfold course
    field_simp
    constructor <;> intro h <;> linarith

/-- W8 bytes of a four-head native MTP sidecar on even hidden width `d` (`4096`-token head)
including FP32 scales (`3 d² + 4096 d + 4(5d + 4096)`). -/
def w8 (d : ℕ) := 3*d*d + 4096*d + 4*(5*d+4096)
/-- Partial per-step serial byte ledger of a hub: W8 head readout plus one recurrent state
read and write (excludes backbone, KV traffic and routing). -/
def scan (H : HubSpec) := (H.d+4)*H.head + 2*state H
/-- Partial per-cycle speculative byte ledger: one shared head scan, one recurrent read,
five recurrent writes and the W8 draft sidecar (excludes backbone, KV traffic and routing). -/
def cycle (H : HubSpec) := scan H + 4*state H + w8 H.d

/-- Constructed `10×` and `30×` acquisition witnesses for the conditional passive-quadratic
and active-linear models of §10.5 (`30M = 10·3M = 30·1M`, distinct from §10.6). -/
theorem acquisitionWitness :
    (12000/(1/50 : ℝ)^2 = 10*(500000+100000/(1/25))) ∧
    (12000/(1/50 : ℝ)^2 = 30*(500000+20000/(1/25))) := by norm_num

/-- **Exact break-even budget** of the staged curriculum against a monolithic per-unit cost. -/
theorem stageBudget (F fee a b k m v N : ℝ) (hm : 0 < m-v) :
    course (F+v*N) a b fee k < m*N ↔
      (F+fee-a*k+b*k^2/2)/(m-v) < N := by
  rw [div_lt_iff₀ hm]
  unfold course
  constructor <;> intro h <;> linarith

/-- Concrete switch witness: staging at `t = 30` with fee `15` costs `375`, beating both
the monolithic cost `450` and the fee-free cheap-only endpoint `t = 45` (`course 450 6 (1/5) 0 45 = 382.5`). -/
theorem switchWitness :
    course 450 6 (1/5) 15 30 = 375 ∧
    course 450 6 (1/5) 15 30 < 450 ∧
    course 450 6 (1/5) 15 30 < course 450 6 (1/5) 0 45 := by
  norm_num [course]

/-- Physical Qwen2.5-7B 32K W8 witness (§8.5–§8.6): the `3584`-wide sidecar costs `53,303,296 B`; at `E = 4.0951` the Chord verify cycle plus one extra M80 draft scan still beats serial decoding (`7,662,450,140 B`), four extra scans do not, and the Chord-minus-dense verifier gap is `1,913,720,648 B`. -/
theorem qwenWitness :
    w8 3584 = 53303296 ∧
    10000*(10013315292 + 5552822020) < 40951*7662450140 ∧
    40951*7662450140 < 10000*(10013315292 + 4*5552822020) ∧
    10013315292 - 8099594644 = (1913720648 : ℕ) := by decide

/-- For every family member the sidecar price is the native MTP `cost` plus scales, the draft count differs from four, and the head has at least `4096` rows. -/
theorem sidecar (H : HubSpec) (hh : H ∈ family) :
    H.draft ≠ 4 ∧ 4096 ≤ H.head ∧
    w8 H.d = NativeMTPKernel.cost H.d H.d (H.d/2) 4 4096 1 1 0 +
      4*(5*H.d+4096) := by
  simp only [family, List.mem_cons, List.not_mem_nil, or_false] at hh
  rcases hh with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

/-- Exact sidecar, scan and cycle bytes of all seven `DenseAttentionBridge.family` architectures. -/
theorem sevenPrices :
    family.map (fun H => (w8 H.d, scan H, cycle H)) =
    [(7376896,293021696,375896064), (30214144,737355776,968896512),
     (6112768,136742400,142855168), (40972288,856686592,998322176),
     (99733504,662430720,762164224), (30214144,863184896,1346383872),
     (30214144,310509568,793708544)] := by decide

/-- **Seven-architecture DLSS distillation speedup.** Every member of
`DenseAttentionBridge.family` is ready, executable-certified, and carries a certified
optimized plan (`sevenNative`). Independently of `planLaw`, under the externally supplied
four-draft `0.9`-acceptance scenario (`E = 4.0951`) its partial-byte speculative `cycle`
beats serial `scan` with an exact integer slack law for arbitrary extra serial/cycle bytes
`x, y`. -/
theorem sevenDLSSDistillSpeedup (H : HubSpec) (hh : H ∈ family) :
    ready H = true ∧ ExecutableCertificate H ∧ 4096 ≤ H.vocab ∧
    (∃ R : OptimizedPlan H, PlanCertified H R ∧ planLaw H R) ∧
    0 < scan H ∧ 0 < w8 H.d ∧ 10000*cycle H < 40951*scan H ∧
    ∀ x y : ℕ, 10000*(cycle H+y) < 40951*(scan H+x) ↔
      10000*y < 40951*x + (40951*scan H-10000*cycle H) := by
  obtain ⟨ok,ex,_,_,_,hv,R,cert,law⟩ := sevenNative H hh
  have all := show family.all (fun G => decide
    (0 < scan G ∧ 0 < w8 G.d ∧ 10000*cycle G < 40951*scan G)) = true by decide
  obtain ⟨s,d,c⟩ := of_decide_eq_true (List.all_eq_true.mp all H hh)
  refine ⟨ok,ex,hv,⟨R,cert,law⟩,s,d,c,?_⟩
  intro x y
  omega

/-- **Tight no-free-wake characterization.** Under `noFreeWake`'s hypotheses, selective
super-resolution matches the base cost iff gate cost is zero and either wake cost or wake
probability vanishes. -/
theorem noFreeWakeEq (p u v b g w : ℝ) (hp : p ∈ Set.Icc (0 : ℝ) 1)
    (hu : 0 ≤ u) (hv : v ≤ 1) (hg : 0 ≤ g) (hw : 0 ≤ w) :
    charge p u v b g w = b ↔ g = 0 ∧ (w = 0 ∨ wake p u v = 0) := by
  have hwake : 0 ≤ wake p u v :=
    add_nonneg (mul_nonneg hp.1 (sub_nonneg.mpr hv)) (mul_nonneg (sub_nonneg.mpr hp.2) hu)
  have hprod : 0 ≤ w * wake p u v := mul_nonneg hw hwake
  unfold charge
  constructor
  · intro h
    have hg0 : g = 0 := by linarith
    have hp0 : w * wake p u v = 0 := by linarith
    exact ⟨hg0, mul_eq_zero.mp hp0⟩
  · rintro ⟨rfl, h | h⟩ <;> simp [h]

/-- **Fixed-batch split verification crossover.** With `B` independent rows sharing a late
block of cost `late` (each row surviving both early proposals with probability `a * b`),
gating the late block by survival beats eager execution iff `fee < (1 - a * b)^B * late`. -/
theorem batchSplitWake (a b first late fee : ℝ) (B : ℕ) :
    first + (1 - (1 - a * b) ^ B) * late + fee < first + late ↔
      fee < (1 - a * b) ^ B * late := by
  constructor <;> intro h <;> linarith

/-- **Complete wall-clock feasibility characterization.** With nonnegative student tokens `n`
and positive rates `s, t`, accelerated rollout beats baseline iff `q - r - v*t > 0` and the
student throughput strictly exceeds `n*t / (q - r - v*t)`. -/
theorem wallClockFeasibility (n s t q r v : ℝ) (hn : 0 ≤ n) (hs : 0 < s) (ht : 0 < t) :
    n / s + r / t + v < q / t ↔
      0 < q - r - v * t ∧ n * t / (q - r - v * t) < s := by
  constructor
  · intro h
    have h1 := (rolloutWallClockDominance n s t q r v hs ht).mp h
    have h2 : 0 < (q - r - v * t) * s := by nlinarith
    have h3 : 0 < q - r - v * t := by nlinarith
    refine ⟨h3, (div_lt_iff₀ h3).mpr ?_⟩
    linarith
  · rintro ⟨h3, h4⟩
    have h5 : n * t < s * (q - r - v * t) := (div_lt_iff₀ h3).mp h4
    exact (rolloutWallClockDominance n s t q r v hs ht).mpr (by linarith)

/-- **Exact Qwen integer scan threshold.** Under the §8.6 Qwen2.5-7B 32K W8 primary-byte
model at `E = 4.0951`, adding `k` extra M80 scans beats serial decoding iff `k ≤ 3`. -/
theorem qwenScanThreshold (k : ℕ) :
    10000 * (10013315292 + k * 5552822020) < 40951 * 7662450140 ↔ k ≤ 3 := by
  omega

/-- **Simultaneous dominance over both fee-free endpoints (§11.7).** Staging at the interior
optimum `k = a / b` strictly beats both the monolithic endpoint `t = 0` (`A`) and the
fee-free cheap-only endpoint `t = N` (`course A a b 0 N`) iff
`fee < min (a² / (2b)) (b (N - a/b)² / 2)`. -/
theorem optimalSwitchBothEndpoints (A a b fee N : ℝ) (hb : 0 < b)
    (lo : 0 < a / b) (hi : a / b < N) :
    let k := a / b
    (course A a b fee k < A ∧ course A a b fee k < course A a b 0 N) ↔
      fee < min (a ^ 2 / (2 * b)) (b * (N - a / b) ^ 2 / 2) := by
  dsimp only
  have h1 : course A a b fee (a / b) < A ↔ fee < a ^ 2 / (2 * b) := by
    have h := (optimalSwitch A a b fee N A hb lo hi).2.2
    simpa using h
  have h2 : course A a b fee (a / b) < course A a b 0 N ↔ fee < b * (N - a / b) ^ 2 / 2 := by
    unfold course
    have heq : a * (a / b) = 2 * (a ^ 2 / (2 * b)) := by ring
    have hsq : b * (N - a / b) ^ 2 / 2 =
        b * N ^ 2 / 2 - a * N + a ^ 2 / (2 * b) := by
      field_simp
      ring
    have hk : b * (a / b) ^ 2 / 2 = a ^ 2 / (2 * b) := by
      field_simp
    rw [hsq, hk, heq]
    constructor <;> intro h <;> linarith
  rw [h1, h2, lt_min_iff]

end
end Chord.V80.DLSSDistillation
