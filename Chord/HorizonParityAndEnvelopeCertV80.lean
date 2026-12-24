-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.RoPEEnvelopeAndTiltGainCertV80

/-!
# Chord v8.0 Module #66 — Universal `0 → 1M+` Convex-Key Geometry, Best-First Branch-and-Bound & Secant-Minimax Readout

Model-agnostic, exact-real (`ℝ`), combinatorial, and Unified Hub-space (`HubSpec`) formalization
analyzing the exact geometric and readout mechanisms observed in `16K–128K` long-context evaluation
and establishing conditional `0 → 1M+` envelope, search, and tilt guarantees:

1. **§1. Closed-Cell Readout Geometry & Exact Secant-Minimax Tilt (`tvWorse66`, `clippedMinimax66`):**
   - Exact inner-product readout error difference (`slopeDifference66`), exact TV/L1 counterexample
     refuting naive `betaDelta (1 / 64)` dominance over Module `#63`'s `beta (2 * a)` (`tvWorse66`),
     and signed multi-cell interaction laws (`twinSign66`, `signedInteraction66`, `signThreshold66`).
   - Exact minimax ratio-optimal linear tilt slope over centered logit enclosure `[l, h]`
     (`ratio66`, `legal66`, `sec66`, `ratioPeak66`, `ratioOrder66`, `ratioMinimax66`,
     `clippedMinimax66`) plus negative-exponent algebraic normalization (`affineTilt66`),
     preserving the `1 / 64` weight floor (`admissibleFloor66`), closed-cell mass enclosure
     (`closedMass66`), certified Hilbert-space non-increasing updates (`certifiedUpdate66`),
     projection slope cap (`projCap66`), and full row readout error enclosure (`rowEnclosure66`).
   - Exact Phase 2A quota-displacement accounting (`quota66`, `slotCost66`, `quotaSurvival66`,
     `pathSurvival66`), additive slow-band `1M` capacities (`additiveCapacity66`), dual-spread
     bounds (`coordSpread66`, `boxDual66`, `spreadCell66`), and 64K witness arithmetic
     (`descent66`, `witnessLedger66`).

2. **§2. Universal `0 → 1M+` Convex-Key Geometry & Coupled Projected-Ball Envelope:**
   - Exact AABB phantom-corner regret identity (`gap66`), `D×` multiplicative inflation witness
     (`axes66`, `allAxes66`), finite-frame zero-score obstruction under coordinate mixing
     (`finiteFrames66`), Samuelson `√(n - 1)` large-cell crossover & sharpness (`grow66`,
     `sharpConstant66`), moving-mean summary insufficiency for exact radius merging (`moving66`),
     and one-sided sound support-summary bit lower bound `2^b ≥ C(M, n)` (`bits66`, `expose66`).
   - Associative fixed-anchor projected box + residual radii (`rad66`, `merge66`, `split66`,
     `project66`, `reduction66`, `residualEnergy66`, `upper66`, `splitBound66`, `splitProducts66`,
     `splitVsBall66`), multi-frame / dual-decomposition / directional-sketch envelopes (`frames66`,
     `dual66`, `support66`, `sketch66`), AND the zero-extra-metadata **coupled projected-ball
     tangent cap** (`joint66`, `coupled66`, `strictJoint66`: `1.4 < min(√2, 1.6)`).

3. **§3. Global Best-First Branch-and-Bound (`Run66`) & Conditional Zero-Eviction Law (`0 → 1M+`):**
   - Formal arbitrary-width single-stage lockstep beam counterexample (`beam66`, `collapse66`,
     `example66`): for EVERY fixed cap `b`, every top-`b` stage on the constructed frontier excludes
     the target parent, whereas an admissible Global Best-First (`Run66`) trace reaches the target
     leaf by pop `b + 2`.
   - Conditional target-pop membership for any existing trace (`Route66`, `forest66`, `persist66`,
     `budget66`, `reach66`), separate internal-split & leaf-open bounds (`separate66`, `leaf66`,
     `backtrack66`), monotone competitor reduction under envelope tightening (`tighten66`,
     `oneStep66`), compulsory expansion membership under a frontier stopping criterion (`Forced66`,
     `covered66`, `forced66`, `forcedMono66`), and exact `1M` frontier capacity (`capacity66`,
     `roots66`, `rootsBound66`, `slots66`, `oneMillion66`: at most `16` dyadic roots + at most
     `112` global splits `≤ 128` frontier slots at `1,048,576` tokens!).

4. **§4. Transitive 7-Architecture UniversalHub Master Bridge & Coupled Policy Ledger:**
   - `sevenParityCore66`, `sevenSearch66`, and unified `sevenHorizonParityBridge` composing
     Module `#64`'s `sevenRoPEEnvelopeAndTiltBridge` with universal `1 / 64` sub-slope admissibility
     (`admissibleFloor66`), operational clipped secant-minimax optimality on non-degenerate
     tightened enclosures `-aEff s u < 0 < h` (`clippedMinimax66`), and Global Best-First
     projected-envelope (`upper66`) competitor tightening & conditional reachability across all 7
     canonical `HubSpec` families in `DenseAttentionBridge.family`, paired with kernel-reducible
     `policyTuple66`, `policyLedger66`, and `policyCertCoupling66`.

## Interpretation contract

* All geometric, envelope, secant-minimax, mass-enclosure, and best-first search theorems hold over
  exact real arithmetic (`ℝ`); GPU floating-point rounding enclosures (including underflow behavior
  of `exp (l - h)`), PTX register/spill budgets, occupancy, and live checkpoint recall/EM scores
  remain separate hardware verification obligations.
* `reach66` and `sevenSearch66` certify conditional target-pop membership for an existing `Run66`
  trace of length `n > |path| + |off|` under sound envelopes (they do not independently assert
  trace continuation without well-foundedness/freshness of `C`); separately, `bits66` lower-bounds
  bit width for one-sided sound support summaries with additive excess `<` the exposure gap, and
  `forced66` certifies compulsory expansion membership whenever every remaining frontier node has
  priority `≤ s`. -/

namespace Chord.V80.HorizonParity
noncomputable section

open Chord Chord.V67 Chord.V70 Chord.V73 Chord.V73.UnifiedRep Chord.V73.GroupedPaged.Subquadratic
open Finset Real ParetoHub ExecutableHub AdaptiveRetrieval DenseAttentionBridge
open BridgeTailTightening AttentionAccuracyAndScalingLaw
open WideCellVarianceCert RoPEEnvelopeAndTiltCert

/-- Ambient Euclidean vector space for Module `#66` key/query geometry. -/
abbrev E66 (d : ℕ) := AdaptiveRetrieval.Vec d

/-! ## §1. Closed-Cell Readout Geometry, Exact Secant-Minimax Tilt & Additive Slow-Band Quota -/

/-- Exact Hilbert-space squared-error difference between two closed-cell tilt slopes `l` and `h`
along covariance vector `c` toward exact centered readout target `d`. -/
theorem slopeDifference66 {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (c d : E) (l h : ℝ) :
    ‖h • c - d‖ ^ 2 - ‖l • c - d‖ ^ 2 =
      (h - l) * ((l + h) * ‖c‖ ^ 2 - 2 * inner ℝ c d) := by
  rw [norm_sub_sq_real, norm_sub_sq_real, real_inner_smul_left, real_inner_smul_left,
      norm_smul, norm_smul, mul_pow, mul_pow, Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs]
  ring

/-- Exact union cardinality accounting showing additive slot cost `(r ∪ s).card = r.card + (s \ r).card`. -/
theorem slotCost66 (r s : Cells) :
    (r ∪ s).card = r.card + (s \ r).card := by
  have h := card_union_add_card_inter s r
  rw [union_comm] at h
  have := card_sdiff_add_card_inter s r
  omega

/-- Opposite-sign first-order residual witness on `(-1, 0, 0, 1)` showing signed tilt overshoot. -/
theorem twinSign66 :
    (3 - 2 * Real.exp (-1) - Real.exp 1) / (Real.exp (-1) + 2 + Real.exp 1) < 0 ∧
    (1 : ℝ) / 4 < (Real.exp (-1) - 3 + 2 * Real.exp 1) / (Real.exp (-1) + 2 + Real.exp 1) := by
  have hp : 0 < Real.exp 1 := Real.exp_pos _
  have h : 2 < Real.exp 1 := by linarith [Real.add_one_lt_exp (one_ne_zero : (1 : ℝ) ≠ 0)]
  have hden : 0 < Real.exp (-1) + 2 + Real.exp 1 := by positivity
  constructor
  · apply div_neg_of_neg_of_pos _ hden
    have hmul : Real.exp (-1) * Real.exp 1 = 1 := by
      rw [← Real.exp_add, neg_add_cancel, Real.exp_zero]
    apply neg_of_mul_neg_left _ hp.le
    nlinarith [mul_pos (show 0 < Real.exp 1 - 2 by linarith) (show 0 < Real.exp 1 - 1 by linarith)]
  · rw [lt_div_iff₀ hden]
    linarith [Real.exp_pos (-1)]

/-- Subtractive vs additive slow-band quota accounting: restoring the 1 slot taken from `k_sm`
preserves the exact half-budget mass-uncertainty allocation `k / 2` for every `k ≥ 2`. -/
theorem quota66 (k : ℕ) (hk : 2 ≤ k) :
    k - (k + 1) / 2 - 1 + 1 = k / 2 := by omega

/-- Pointwise Boltzmann-to-linear-tilt density ratio `exp y / (1 + b * y)` at centered logit `y`. -/
def ratio66 (b y : ℝ) : ℝ := exp y / (1 + b * y)

/-- Admissibility predicate asserting strictly positive linear tilt weights across `[l, h]`. -/
def legal66 (l h b : ℝ) : Prop := ∀ x ∈ Set.Icc l h, 0 < 1 + b * x

/-- Endpoint maximum principle for `ratio66 b`: under `l < h` and strict positivity `legal66 l h b`
across `[l, h]`, convexity of `exp` implies `ratio66 b x ≤ max (ratio66 b l) (ratio66 b h)` for
every `x ∈ [l, h]`. -/
theorem ratioPeak66 {l h b x : ℝ} (hl : l < h) (hb : legal66 l h b)
    (hx : x ∈ Set.Icc l h) :
    ratio66 b x ≤ max (ratio66 b l) (ratio66 b h) := by
  let u := (h - x) / (h - l)
  let v := (x - l) / (h - l)
  have hp := sub_pos.mpr hl
  have hu : 0 ≤ u := div_nonneg (sub_nonneg.mpr hx.2) hp.le
  have hv : 0 ≤ v := div_nonneg (sub_nonneg.mpr hx.1) hp.le
  have hs : u + v = 1 := by unfold u v; field_simp; ring
  have hm : u * l + v * h = x := by unfold u v; field_simp; ring
  let m := max (ratio66 b l) (ratio66 b h)
  have ha : exp l ≤ m * (1 + b * l) := (div_le_iff₀ (hb l ⟨le_rfl, hl.le⟩)).mp (le_max_left _ _)
  have hc : exp h ≤ m * (1 + b * h) := (div_le_iff₀ (hb h ⟨hl.le, le_rfl⟩)).mp (le_max_right _ _)
  have he := convexOn_exp.2 (Set.mem_univ l) (Set.mem_univ h) hu hv hs
  simp only [smul_eq_mul, hm] at he
  apply (div_le_iff₀ (hb x hx)).mpr
  calc
    _ ≤ _ := he
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left ha hu) (mul_le_mul_of_nonneg_left hc hv)
    _ = m * (1 + b * x) := by linear_combination m * hs + m * b * hm

/-- Monotonicity of pairwise ratio distortion `ratio66 b x / ratio66 b y` in slope `b`: under
`0 ≤ (c - b) * (y - x)` and strictly positive denominators `1 + b * x`, `1 + b * y`, `1 + c * x`,
`1 + c * y`, `ratio66 b x / ratio66 b y ≤ ratio66 c x / ratio66 c y`. -/
theorem ratioOrder66 {x y b c : ℝ} (h : 0 ≤ (c - b) * (y - x))
    (hbx : 0 < 1 + b * x) (hby : 0 < 1 + b * y) (hcx : 0 < 1 + c * x) (hcy : 0 < 1 + c * y) :
    ratio66 b x / ratio66 b y ≤ ratio66 c x / ratio66 c y := by
  unfold ratio66
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  field_simp
  rw [mul_comm x c, le_div_iff₀ hcx]
  nlinarith

/-- Saddle-point minimax optimality criterion for linear tilt slope `b` over `[l, h]`: whenever
endpoint ratios balance across the feasible boundary, no competing legal slope `c` achieves a
smaller worst-case pairwise Boltzmann-to-linear ratio. -/
theorem ratioMinimax66 {l h b c x y : ℝ} (hl : l < h)
    (hb : legal66 l h b) (hc : legal66 l h c)
    (hleft : b < c → ratio66 b h ≤ ratio66 b l)
    (hright : c < b → ratio66 b l ≤ ratio66 b h)
    (hx : x ∈ Set.Icc l h) (hy : y ∈ Set.Icc l h) :
    ∃ z ∈ Set.Icc l h, ratio66 b x / ratio66 b y ≤ ratio66 c z / ratio66 c y := by
  have hm := ratioPeak66 hl hb hx
  have hby : 0 < ratio66 b y := div_pos (Real.exp_pos _) (hb y hy)
  rcases lt_trichotomy b c with hbc | hbc | hbc
  · have hi : l ∈ Set.Icc l h := ⟨le_rfl, hl.le⟩
    rw [max_eq_left (hleft hbc)] at hm
    exact ⟨l, hi, (div_le_div_of_nonneg_right hm hby.le).trans
      (ratioOrder66 (mul_nonneg (sub_nonneg.mpr hbc.le) (sub_nonneg.mpr hy.1))
        (hb l hi) (hb y hy) (hc l hi) (hc y hy))⟩
  · exact ⟨x, hx, by rw [hbc]⟩
  · have hi : h ∈ Set.Icc l h := ⟨hl.le, le_rfl⟩
    rw [max_eq_right (hright hbc)] at hm
    exact ⟨h, hi, (div_le_div_of_nonneg_right hm hby.le).trans
      (ratioOrder66 (mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr hbc.le) (sub_nonpos.mpr hy.2))
        (hb h hi) (hb y hy) (hc h hi) (hc y hy))⟩

/-- Exact secant-balanced tilt slope `sec66 l h = (exp h - exp l) / (h * exp l - l * exp h)`
equalizing endpoint Boltzmann-to-linear ratios on centered interval `[l, h]` (`l < 0 < h`). -/
def sec66 (l h : ℝ) : ℝ := (exp h - exp l) / (h * exp l - l * exp h)

/-- **Exact Clipped Secant-Minimax Optimal Tilt Theorem:** over any legal slope box `[0, B]`
with `1 + B * l > 0` on centered enclosure `[l, h]` (`l < 0 < h`), the clipped secant slope
`b* = min B (sec66 l h)` lies in `[0, B]` and is minimax optimal for worst-case pairwise
Boltzmann-to-linear ratio distortion against every `c ∈ [0, B]`. -/
theorem clippedMinimax66 {l h B c x y : ℝ}
    (hl : l < 0) (hh : 0 < h) (hB : 0 ≤ B) (hp : 0 < 1 + B * l)
    (hc : c ∈ Set.Icc 0 B) (hx : x ∈ Set.Icc l h) (hy : y ∈ Set.Icc l h) :
    let b := min B (sec66 l h)
    b ∈ Set.Icc 0 B ∧
      ∃ z ∈ Set.Icc l h, ratio66 b x / ratio66 b y ≤ ratio66 c z / ratio66 c y := by
  intro b
  have hd : 0 < h * exp l - l * exp h :=
    sub_pos.mpr ((mul_neg_of_neg_of_pos hl (exp_pos h)).trans (mul_pos hh (exp_pos l)))
  have hs : 0 < sec66 l h := div_pos (sub_pos.mpr (exp_lt_exp.mpr (hl.trans hh))) hd
  have hb : b ∈ Set.Icc 0 B := ⟨le_min hB hs.le, min_le_left _ _⟩
  have hlh := hl.trans hh
  have hg (r : ℝ) (hr : r ∈ Set.Icc 0 B) : legal66 l h r := by
    intro t ht
    linarith [mul_le_mul_of_nonpos_right hr.2 hl.le, mul_le_mul_of_nonneg_left ht.1 hr.1]
  have hbl := hg b hb l ⟨le_rfl, hlh.le⟩
  have hbh := hg b hb h ⟨hlh.le, le_rfl⟩
  refine ⟨hb, ratioMinimax66 hlh (hg b hb) (hg c hc) ?_ ?_ hx hy⟩
  · intro hbc
    have he : b = sec66 l h := by
      exact min_eq_right (by by_contra! hn; rw [show b = B from min_eq_left hn.le] at hbc; exact hc.2.not_gt hbc)
    unfold ratio66
    rw [div_le_div_iff₀ hbh hbl]
    have ht : b * (h * exp l - l * exp h) = exp h - exp l := by
      rw [he, sec66, div_mul_cancel₀ _ hd.ne']
    nlinarith
  · intro _
    unfold ratio66
    rw [div_le_div_iff₀ hbl hbh]
    have ht : b ≤ sec66 l h := min_le_right _ _
    have hu := (le_div_iff₀ hd).mp ht
    nlinarith

/-- Exact negative-exponent algebraic normalization of `sec66 l h`: divides numerator and
denominator by `exp h` so exact-real evaluation uses `exp (l - h) ≤ 1` (`l ≤ 0 < h`, `0 < b`);
floating-point underflow handling (e.g. near `l = 0` for large `h`) remains a separate runtime
verification obligation. -/
theorem affineTilt66 {l h b : ℝ} (hl : l ≤ 0) (hh : 0 < h)
    (hb : b = sec66 l h) :
    b = (1 - Real.exp (l - h)) / (h * Real.exp (l - h) - l) ∧
    0 < h * Real.exp (l - h) - l ∧ 0 < b := by
  have hden : 0 < h * Real.exp (l - h) - l :=
    sub_pos.mpr (lt_of_le_of_lt hl (mul_pos hh (Real.exp_pos _)))
  have eq : b = (1 - Real.exp (l - h)) / (h * Real.exp (l - h) - l) := by
    rw [hb, sec66, Real.exp_sub]
    have hn := (Real.exp_pos h).ne'
    have hd : 0 < h * Real.exp l - l * Real.exp h :=
      sub_pos.mpr ((mul_nonpos_of_nonpos_of_nonneg hl (Real.exp_pos h).le).trans_lt (by positivity))
    rw [div_eq_div_iff hd.ne' (by rw [← Real.exp_sub]; exact hden.ne')]
    field_simp
  refine ⟨eq, hden, ?_⟩
  rw [eq]
  exact div_pos (sub_pos.mpr (Real.exp_lt_one_iff.mpr (by linarith))) hden

/-- Closed-cell partition-function enclosure for centered logits `x j ∈ [l, h]` (`l < h`) with
`∑ x j = 0`: Jensen yields the lower bound `|u| ≤ ∑ exp (x j)` and the exponential secant yields
the upper bound `∑ exp (x j) ≤ |u| * (h * exp l - l * exp h) / (h - l)` (attainable when `x`
takes values in `{l, h}` with multiplicities achieving zero sum). -/
theorem closedMass66 {u : Cell} {l h : ℝ} (x : ℕ → ℝ) (lt : l < h)
    (bounds : ∀ j ∈ u, l ≤ x j ∧ x j ≤ h) (zero : ∑ j ∈ u, x j = 0) :
    (u.card : ℝ) ≤ ∑ j ∈ u, Real.exp (x j) ∧
    (∑ j ∈ u, Real.exp (x j)) ≤ u.card * (h * Real.exp l - l * Real.exp h) / (h - l) := by
  have pos := sub_pos.mpr lt
  constructor
  · have h₁ := sum_le_sum (s := u) (fun j _ => Real.add_one_le_exp (x j))
    simpa only [sum_add_distrib, zero, sum_const, nsmul_eq_mul, mul_one, zero_add] using h₁
  · have sec (j : ℕ) (hj : j ∈ u) :
        Real.exp (x j) * (h - l) ≤ (h - x j) * Real.exp l + (x j - l) * Real.exp h := by
      obtain ⟨hl, hh⟩ := bounds j hj
      have e := convexOn_exp.2 (Set.mem_univ l) (Set.mem_univ h)
        (div_nonneg (sub_nonneg.mpr hh) pos.le) (div_nonneg (sub_nonneg.mpr hl) pos.le)
        (by field_simp; ring)
      simp only [smul_eq_mul] at e
      rw [show (h - x j) / (h - l) * l + (x j - l) / (h - l) * h = x j by field_simp; ring] at e
      field_simp at e
      linarith
    rw [le_div_iff₀ pos, sum_mul]
    refine (sum_le_sum sec).trans ?_
    rw [sum_add_distrib, ← sum_mul, ← sum_mul, sum_sub_distrib, sum_sub_distrib, zero]
    simp only [sum_const, nsmul_eq_mul]
    exact le_of_eq (by ring)

/-- Exact `1M` (`lvl_top = 16, 17`) additive-beam frontier & closed-cell capacity verification:
raising internal beam to `6` (supporting additive slow-band reservation without stealing `k_sm`)
keeps `k1ClosedMax 16 B 6 ≤ 97`, `k1ClosedMax 17 B 6 ≤ 104`, and `k1CandMax ≤ 75` (`≤ 128` cap)
for every leaf budget `1 ≤ B ≤ 64`. -/
theorem additiveCapacity66 :
    (∀ B ∈ Icc 1 64, k1ClosedMax 16 B 6 ≤ 97 ∧ k1CandMax 16 B 6 ≤ 75) ∧
    (∀ B ∈ Icc 1 64, k1ClosedMax 17 B 6 ≤ 104 ∧ k1CandMax 17 B 6 ≤ 75) := by decide

/-- Zero-sum coordinate spread bound: `m - x i ≤ (n - 1) * (h - m)` whenever `∑ (x j - m) = 0`
and `x j ≤ h`. -/
theorem coordSpread66 {n : ℕ} (i : Fin n) (x : Fin n → ℝ) (m h : ℝ)
    (hz : ∑ j, (x j - m) = 0) (hh : ∀ j, x j ≤ h) :
    m - x i ≤ ((n : ℝ) - 1) * (h - m) := by
  have hp : 1 ≤ n := Nat.succ_le_of_lt (Nat.zero_lt_of_lt i.isLt)
  have hle : ∑ j ∈ univ.erase i, (x j - m) ≤ ∑ _j ∈ univ.erase i, (h - m) :=
    sum_le_sum fun j _ => sub_le_sub (hh j) le_rfl
  rw [sum_const, nsmul_eq_mul, card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin,
    Nat.cast_sub hp, Nat.cast_one] at hle
  linarith [sum_erase_add univ (fun j => x j - m) (mem_univ i)]

/-- Box-plus-radius dual-endpoint spread bound across `d` coordinates (`n ≥ 2`). -/
theorem boxDual66 {n d : ℕ} (hn : 2 ≤ (n : ℝ))
    (x : Fin d → Fin n → ℝ) (m h : Fin d → ℝ) (i : Fin d → Fin n)
    (hz : ∀ j, ∑ k, (x j k - m j) = 0) (hh : ∀ j k, x j k ≤ h j)
    (r ε : ℝ) (hr : 0 ≤ r) (he : 0 ≤ ε) :
    min ((∑ j, (m j - x j (i j))) + ε) r ≤
      ((n : ℝ) - 1) * min ((∑ j, (h j - m j)) + ε) r := by
  have hb : (∑ j, (m j - x j (i j))) ≤ ((n : ℝ) - 1) * (∑ j, (h j - m j)) := by
    rw [mul_sum]
    exact sum_le_sum fun j _ => coordSpread66 (i j) (x j) (m j) (h j) (hz j) (hh j)
  rw [mul_min_of_nonneg _ _ (show 0 ≤ (n : ℝ) - 1 by linarith)]
  exact le_min ((min_le_left _ _).trans (by nlinarith)) ((min_le_right _ _).trans (by nlinarith))

/-- Exact signed two-cell perturbation interaction identity. -/
theorem signedInteraction66 (o₀ o₁ Δ₀ Δ₁ : ℝ) :
    (o₁ + Δ₁) - (o₀ + Δ₀) - o₁ + o₀ = Δ₁ - Δ₀ := by ring

/-- Exact threshold ordering separating negative bias `p < 0`, Module `#63` slope `1 / 8`,
intermediate threshold `3 / 16`, and Module `#64` slope `63 / 256` scaled by `t > 0`. -/
theorem signThreshold66 (p t : ℝ) (hp : p < 0) (ht : 0 < t) :
    p < (3 / 16) * t ∧ ((1 : ℝ) / 8) * t < (3 / 16) * t ∧
    (3 / 16) * t < ((63 : ℝ) / 256) * t := by constructor <;> [linarith; constructor <;> linarith]

/-- Universal `1 / 64` positive weight floor inheritance for EVERY sub-slope `b ∈ [0, b64 s u]`
(in particular for clipped secant-minimax tilt `min (b64 s u) (sec66 l h)`). -/
theorem admissibleFloor66 {d T : ℕ} (s : Row64 d T) (u : Cell) (hu : u ∈ s.r.a.cells)
    {b : ℝ} (hb : b ∈ Set.Icc 0 (b64 s u)) (i : ℕ) (hi : i ∈ u) :
    1 / 64 ≤ 1 + b * (raw s.r.a i - avg s.r.a u) := by
  rcases le_total 0 (raw s.r.a i - avg s.r.a u) with h | h
  · linarith [mul_nonneg hb.1 h]
  · linarith [tiltFloor64 s u hu i hi, mul_le_mul_of_nonpos_right hb.2 h]

/-- Certified Hilbert-space closed-cell update criterion: adding `Δ` to `o` does not increase
squared distance to any target `t` within ball `‖t - z‖ ≤ ε` (`‖(o + Δ) - t‖^2 ≤ ‖o - t‖^2`)
whenever `‖Δ‖^2 + 2 * ε * ‖Δ‖ ≤ 2 * ⟨z - o, Δ⟩`. -/
theorem certifiedUpdate66 {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (o z t Δ : E) (ε : ℝ) (hencl : ‖t - z‖ ≤ ε)
    (hg : ‖Δ‖ ^ 2 + 2 * ε * ‖Δ‖ ≤ 2 * inner ℝ (z - o) Δ) :
    ‖(o + Δ) - t‖ ^ 2 ≤ ‖o - t‖ ^ 2 := by
  have hu := (neg_le_abs (inner ℝ (t - z) Δ)).trans
      ((abs_real_inner_le_norm (t - z) Δ).trans
        (mul_le_mul_of_nonneg_right hencl (norm_nonneg _)))
  rw [show o + Δ - t = Δ - (t - o) by abel, norm_sub_sq_real, norm_sub_rev o t,
    real_inner_comm, inner_sub_left]
  rw [inner_sub_left] at hu hg
  linarith

/-- Comparison between zero-metadata dual-endpoint spread `min a ((n - 1) * (w - a))` and
Popoviciu-Samuelson worst-case spread `√((n - 1) * (w^2 / 4))`: dual-endpoint spread never
exceeds the Popoviciu-Samuelson ceiling for any `n ≥ 1`. -/
theorem spreadCell66 {n : ℕ} (hn : 1 ≤ (n : ℝ)) {a w : ℝ} :
    min a (((n : ℝ) - 1) * (w - a)) ≤ Real.sqrt (((n : ℝ) - 1) * (w ^ 2 / 4)) := by
  have hn' : (0 : ℝ) < n := by linarith
  have ht : min a (((n : ℝ) - 1) * (w - a)) ≤ ((n : ℝ) - 1) * w / n := by
    rw [le_div_iff₀ hn']
    rcases le_total a (((n : ℝ) - 1) * (w - a)) with he | he
    · rw [min_eq_left he]
      nlinarith
    · rw [min_eq_right he]
      nlinarith [mul_le_mul_of_nonneg_left he (sub_nonneg.mpr hn)]
  apply ht.trans
  rw [div_le_iff₀ hn']
  have h1 : 0 ≤ ((n : ℝ) - 1) * (w ^ 2 / 4) := mul_nonneg (sub_nonneg.mpr hn) (by positivity)
  have hsq : (((n : ℝ) - 1) * w) ^ 2 ≤ (Real.sqrt (((n : ℝ) - 1) * (w ^ 2 / 4)) * n) ^ 2 := by
    rw [mul_pow _ (n : ℝ), Real.sq_sqrt h1]
    have hh := mul_nonneg h1 (sq_nonneg ((n : ℝ) - 2))
    nlinarith
  exact le_of_sq_le_sq hsq (by positivity)

/-- Multi-level inductive survival law with additive backup slots `Extra j`: whenever every level's
missing required cells `Need j \ Base j` are rescued by `Extra j`, all required ancestors survive
from level `0` through level `L`. -/
theorem pathSurvival66 (F Base Extra Need : ℕ → Cells) (L : ℕ)
    (h₀ : Need 0 ⊆ F 0)
    (hpass : ∀ j ≤ L, Need j ⊆ F j → Need j \ Base j ⊆ Extra j)
    (hstep : ∀ j < L, Need j ⊆ Base j ∪ Extra j → Need (j + 1) ⊆ F (j + 1)) :
    ∀ j ≤ L, Need j ⊆ Base j ∪ Extra j := by
  have aux (j) (hj : j ≤ L) (hp : Need j ⊆ F j) : Need j ⊆ Base j ∪ Extra j := by
    intro c hc
    by_cases he : c ∈ Base j
    · exact mem_union_left _ he
    · exact mem_union_right _ (hpass j hj hp (mem_sdiff.mpr ⟨hc, he⟩))
  intro j hj
  induction j with
  | zero => exact aux 0 hj h₀
  | succ j ih =>
    have h := Nat.lt_of_succ_le hj
    exact aux _ hj (hstep j h (ih h.le))

/-- Exact necessary and sufficient rank condition for rescuing a required subset `Need ⊆ F`
using secondary stage `s` on `F \ R`.
(Rank equivalence holds as stated; enforcing selected cardinality `s.selected.card ≤ s.cap`
additionally uses the inherited tie-breaker injectivity condition `Set.InjOn idn s.frontier`.) -/
theorem quotaSurvival66 (F R Need : Cells) (s : AdaptiveRetrieval.Stage)
    (P : Cell → ℝ) (idn : Cell → ℕ) (hs : s.frontier = F \ R) (ht : Top P idn s)
    (hin : Need ⊆ F) :
    Need ⊆ R ∪ s.selected ↔
      ∀ c ∈ Need \ R, rank0 (F \ R) P idn c < s.cap := by
  constructor
  · intro h c hc
    obtain ⟨hm, hn⟩ := mem_sdiff.mp hc
    have hp := ((ht c).mp ((mem_union.mp (h hm)).resolve_left hn)).2
    rwa [hs] at hp
  · intro h c hc
    by_cases hr : c ∈ R
    · exact mem_union_left _ hr
    · exact mem_union_right _ ((ht c).mpr (by rw [hs]; exact ⟨mem_sdiff.mpr ⟨hin hc, hr⟩, h c (mem_sdiff.mpr ⟨hc, hr⟩)⟩))

/-- Full attention-row output error enclosure under `0 < D`, `0 ≤ R ≤ U`, `0 ≤ M`, `‖r‖ ≤ M * R`,
`‖a‖ ≤ A`, and the row decomposition `(D + R) • t = D • z + a + r`:
`‖t - z‖ ≤ A / D + (M + ‖z‖) * (U / (D + U))`. -/
theorem rowEnclosure66 {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (z t r a : E) (D R U M A : ℝ)
    (hD : 0 < D) (hR : 0 ≤ R) (hU : R ≤ U) (hM : 0 ≤ M)
    (hr : ‖r‖ ≤ M * R) (ha : ‖a‖ ≤ A)
    (he : (D + R) • t = D • z + a + r) :
    ‖t - z‖ ≤ A / D + (M + ‖z‖) * (U / (D + U)) := by
  have heq : (D + R) • (t - z) = a + (r - R • z) := by
    rw [smul_sub, he, add_smul]
    abel
  have hDR : 0 < D + R := by linarith
  have hDU : 0 < D + U := by linarith
  have hA : 0 ≤ A := (norm_nonneg _).trans ha
  have hb : (D + R) * ‖t - z‖ ≤ A + (M + ‖z‖) * R := by
    rw [← Real.norm_of_nonneg hDR.le, ← norm_smul, heq]
    apply (norm_add_le _ _).trans
    refine add_le_add ha ((norm_sub_le _ _).trans ?_)
    rw [norm_smul, Real.norm_of_nonneg hR]
    nlinarith
  calc
    _ ≤ (A + (M + ‖z‖) * R) / (D + R) := (le_div_iff₀' hDR).mpr hb
    _ ≤ _ := by
      rw [add_div, mul_div_assoc]
      apply add_le_add (div_le_div_of_nonneg_left hA hD (by linarith))
      apply mul_le_mul_of_nonneg_left _ (by positivity)
      rw [div_le_div_iff₀ hDR hDU]
      nlinarith

/-- **Exact Real-Arithmetic Counterexample Refuting Naive `betaDelta (1 / 64)` Dominance:**
on a 4-token centered cell `(-1, 1/3, 1/3, 1/3)` (`a = 1`), the exact Boltzmann weight on the low
token is `p = 1 / (1 + 3 * exp (4 / 3)) ∈ (33 / 512, 1 / 8)`, whereas Module `#63`'s `beta 2 = 1/2`
gives `q₀ = 1 / 8` and Module `#64`'s `betaDelta (1 / 64) 1 = 63 / 64` overshoots to `q₁ = 1 / 256`,
strictly increasing L1/TV error (`|p - q₀| < |p - q₁|`) despite staying strictly inside the convex
hull (`q₁ > 0`). -/
theorem tvWorse66 :
    let p := 1 / (1 + 3 * Real.exp (4 / 3))
    let q₀ := (1 - beta (2 * 1)) / 4
    let q₁ := (1 - betaDelta (1 / 64) 1) / 4
    q₀ = 1 / 8 ∧ q₁ = 1 / 256 ∧ |p - q₀| < |p - q₁| := by
  intro p q₀ q₁
  have h₀ : q₀ = 1 / 8 := by norm_num [q₀, beta]
  have h₁ : q₁ = 1 / 256 := by norm_num [q₁, betaDelta, beta]
  have he : Real.exp (4 / 3) ≤ (6 / 5) ^ 8 := by
    have ht : Real.exp (1 / 6) ≤ 6 / 5 := by
      convert Real.exp_bound_div_one_sub_of_interval (by norm_num : (0 : ℝ) ≤ 1 / 6)
        (by norm_num : (1 : ℝ) / 6 < 1) using 1
      norm_num
    calc
      _ = (Real.exp (1 / 6)) ^ 8 := by rw [← Real.exp_nat_mul]; norm_num
      _ ≤ _ := pow_le_pow_left₀ (Real.exp_pos _).le ht 8
  have hd : 0 < 1 + 3 * Real.exp (4 / 3) := by positivity
  have hp : 33 / 512 < p := by
    exact (lt_div_iff₀ hd).mpr (by linarith)
  have hq : p < 1 / 8 := by
    unfold p
    rw [div_lt_iff₀ hd]
    linarith [Real.add_one_lt_exp (by norm_num : (4 : ℝ) / 3 ≠ 0)]
  refine ⟨h₀, h₁, ?_⟩
  rw [h₀, h₁, abs_of_neg (by linarith : p - 1 / 8 < 0), abs_of_pos (by linarith : 0 < p - 1 / 256)]
  linarith

/-- Lockstep dyadic descent state recurrence `(selected, total_closed, max_candidates)` for remote
page count `n`, leaf budget `B`, beam width `b`, and tree height `L`. -/
def descent66 (n B b L : ℕ) : ℕ → ℕ × ℕ × ℕ :=
  Nat.rec (0, 0, 0) fun step st =>
    let lvl := L - 1 - step
    let c := 2 * st.1 + n / 2 ^ lvl % 2
    let s := min c (quota B b lvl)
    (s, st.2.1 + (c - s), max st.2.2 c)

/-- Exact arithmetic witness ledger for the live `64K depth=0.5` (`pos = 32,753`) dyadic geometry
and `16K` (`n = 1017`) / `64K` (`n = 4091..4093`) lockstep candidate counts. -/
theorem witnessLedger66 :
    (65536 - 64 - 4) / 16 = 4091 ∧
    (32753 - 4) / 16 = 2046 ∧ (32768 - 4) / 16 = 2047 ∧ (32772 - 4) / 16 = 2048 ∧
    descent66 4091 32 4 12 3 = (4, 3, 7) ∧
    descent66 4091 32 4 12 12 = (32, 45, 39) ∧
    descent66 4092 32 4 12 12 = (32, 44, 38) ∧
    descent66 4093 32 4 12 12 = (32, 45, 39) ∧
    descent66 1017 32 4 10 10 = (32, 34, 39) := by decide

/-- Exact projection-error slope cap equivalence for `0 < n`, `0 < D`, and `0 < ρ`:
`b * D * ρ / n ≤ τ ↔ b ≤ τ * n / (D * ρ)`. -/
theorem projCap66 {b D ρ n τ : ℝ} (hn : 0 < n) (hD : 0 < D) (hρ : 0 < ρ) :
    b * D * ρ / n ≤ τ ↔ b ≤ τ * n / (D * ρ) := by
  rw [div_le_iff₀ hn, le_div_iff₀ (mul_pos hD hρ), mul_assoc]

/-! ## §2. Universal `0 → 1M+` Convex-Key Geometry & Coupled Projected-Ball Envelope -/

section Geometry
variable {d r : ℕ} {u v : Cell} {i : ℕ}

/-- Fixed-anchor Euclidean radius `max_{j ∈ u} ‖x j‖` of a nonempty cell `u`. -/
def rad66 (x : ℕ → E66 d) (h : u.Nonempty) : ℝ := u.sup' h (fun j => ‖x j‖)

/-- Exact associative merge law for fixed-anchor projected boxes and fixed-anchor Euclidean radii. -/
theorem merge66 (x : ℕ → E66 d) (z : ℕ → E66 r) (hu : u.Nonempty) (hv : v.Nonempty) :
    boxOn z (u ∪ v) (hu.mono subset_union_left) = boxMerge (boxOn z u hu) (boxOn z v hv) ∧
    rad66 x (hu.mono (subset_union_left (s₂ := v))) = max (rad66 x hu) (rad66 x hv) :=
  ⟨boxOn_merge z hu hv, sup'_union hu hv (fun j => ‖x j‖)⟩

/-- Orthogonal inner-product decomposition `⟨x, y⟩ = ⟨A x, A y⟩ + ⟨B x, B y⟩`. -/
def split66 (A : E66 d → E66 r) (B : E66 d → E66 d) : Prop :=
  ∀ x y, inner ℝ x y = inner ℝ (A x) (A y) + inner ℝ (B x) (B y)

/-- Any linear isometry `W : E66 r →ₗᵢ[ℝ] E66 d` with adjoint `A` induces an exact orthogonal
split `split66 A (fun x => x - W (A x))`. -/
theorem project66 (W : E66 r →ₗᵢ[ℝ] E66 d) (A : E66 d → E66 r)
    (adj : ∀ x y, inner ℝ x (W y) = inner ℝ (A x) y) :
    split66 A (fun x => x - W (A x)) := by
  intro x y
  rw [inner_sub_left, inner_sub_right, inner_sub_right, adj, W.inner_map_map,
    real_inner_comm y (W (A x)), adj, real_inner_comm (A x) (A y)]
  ring

/-- Exact squared orthogonal residual radius reduction:
`rad66 (B ∘ x)^2 = max_{j ∈ u} (‖x j‖^2 - ‖A (x j)‖^2) ≤ rad66 x^2`. -/
theorem reduction66 {A : E66 d → E66 r} {B : E66 d → E66 d} (h : split66 A B)
    (x : ℕ → E66 d) (hu : u.Nonempty) :
    rad66 (B ∘ x) hu ^ 2 = u.sup' hu (fun j => ‖x j‖ ^ 2 - ‖A (x j)‖ ^ 2) ∧
    rad66 (B ∘ x) hu ≤ rad66 x hu := by
  have e (j : ℕ) : ‖x j‖ ^ 2 - ‖A (x j)‖ ^ 2 = ‖B (x j)‖ ^ 2 := by
    simpa only [real_inner_self_eq_norm_sq] using sub_eq_of_eq_add' (h (x j) (x j))
  obtain ⟨j, hj, he⟩ := exists_mem_eq_sup' hu (fun t => ‖B (x t)‖)
  unfold rad66
  simp only [Function.comp_apply, e, he]
  refine ⟨le_antisymm (le_sup' (fun t => ‖B (x t)‖ ^ 2) hj)
    (sup'_le hu _ fun t ht => ?_), le_trans ?_ (le_sup' (fun t => ‖x t‖) hj)⟩
  · exact pow_le_pow_left₀ (norm_nonneg _) ((le_sup' (fun t => ‖B (x t)‖) ht).trans_eq he) 2
  · nlinarith [e j, sq_nonneg ‖A (x j)‖, norm_nonneg (x j)]

/-- Uncoupled projected-subspace + orthogonal-residual-ball upper envelope. -/
def upper66 (z : ℕ → E66 r) (e : ℕ → E66 d) (hu : u.Nonempty) (p : E66 r) (b : E66 d) : ℝ :=
  min (boxU p (boxOn z u hu)) (‖p‖ * rad66 z hu) + ‖b‖ * rad66 e hu

/-- Exact soundness of the projected-subspace + orthogonal-residual envelope `upper66` for ANY
fixed anchor `c` and orthogonal split `(A, B)`. -/
theorem splitBound66 {A : E66 d → E66 r} {B : E66 d → E66 d} (h : split66 A B)
    (q c : E66 d) (k : ℕ → E66 d) (hu : u.Nonempty) (hi : i ∈ u) :
    let x := fun j => k j - c
    inner ℝ q (k i) ≤ inner ℝ q c + upper66 (A ∘ x) (B ∘ x) hu (A q) (B q) := by
  intro x
  have ball {m : ℕ} (p : E66 m) (z : ℕ → E66 m) : inner ℝ p (z i) ≤ ‖p‖ * rad66 z hu :=
    ((le_abs_self _).trans (abs_real_inner_le_norm _ _)).trans
      (mul_le_mul_of_nonneg_left (le_sup' (fun j => ‖z j‖) hi) (norm_nonneg _))
  rw [add_comm, ← sub_le_iff_le_add, ← inner_sub_right, h]
  exact add_le_add (le_min (boxOn_sound (A ∘ x) (A q) hu hi).2 (ball (A q) (A ∘ x)))
    (ball (B q) (B ∘ x))

/-- Soundness and weak tightening of intersecting an existing envelope with any nonempty finite
family of orthogonal-frame AABBs `O_j ∈ O(d)`. -/
theorem frames66 {f : ℕ} (O : Fin f → E66 d ≃ₗᵢ[ℝ] E66 d) (hf : (univ : Finset (Fin f)).Nonempty)
    (q : E66 d) (k : ℕ → E66 d) (hu : u.Nonempty) (hi : i ∈ u)
    (old : ℝ) (ho : inner ℝ q (k i) ≤ old) :
    let t := min old (univ.inf' hf fun j => boxU (O j q) (boxOn (O j ∘ k) u hu))
    inner ℝ q (k i) ≤ t ∧ t ≤ old := by
  refine ⟨le_min ho (le_inf' hf _ fun j _ => ?_), min_le_left _ _⟩
  rw [← (O j).inner_map_map q (k i)]
  exact (boxOn_sound (O j ∘ k) (O j q) hu hi).2

/-- Dual query-decomposition bound across native and rotated orthogonal frames:
`⟨q, k_i⟩ ≤ boxU a B + boxU (O (q - a)) B_O` for every split vector `a`. -/
theorem dual66 (O : E66 d ≃ₗᵢ[ℝ] E66 d) (q a : E66 d) (k : ℕ → E66 d)
    (hu : u.Nonempty) (hi : i ∈ u) :
    inner ℝ q (k i) ≤ boxU a (boxOn k u hu) + boxU (O (q - a)) (boxOn (O ∘ k) u hu) := by
  have h := add_le_add (boxOn_sound k a hu hi).2 (boxOn_sound (O ∘ k) (O (q - a)) hu hi).2
  rwa [Function.comp_apply, O.inner_map_map, inner_sub_left, add_sub_cancel] at h

/-- **Exact AABB Phantom-Corner Identity:** the gap between `boxU q B` and the exact cell maximum
`max_{j ∈ u} ⟨q, k_j⟩` equals the minimum over tokens `j ∈ u` of the nonnegative coordinatewise
extremizer regret `∑_a (max (q_a l_a) (q_a h_a) - q_a k_{j,a})`. -/
theorem gap66 (q : E66 d) (k : ℕ → E66 d) (hu : u.Nonempty) :
    let b := boxOn k u hu
    boxU q b - u.sup' hu (fun j => inner ℝ q (k j)) =
      u.inf' hu (fun j => ∑ a, (max (q a * b.lo a) (q a * b.hi a) - q a * k j a)) := by
  intro b
  have eq (j : ℕ) : (∑ a, (max (q a * b.lo a) (q a * b.hi a) - q a * k j a)) =
      boxU q b - inner ℝ q (k j) := by
    simp [sum_sub_distrib, boxU, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, mul_comm]
  simp only [eq]
  obtain ⟨j, hj, he⟩ := exists_mem_eq_sup' hu (fun t => inner ℝ q (k t))
  refine le_antisymm (le_inf' hu _ fun t ht => sub_le_sub_left (le_sup' _ ht) _) ?_
  rw [he]
  exact inf'_le (fun t => boxU q b - inner ℝ q (k t)) hj

/-- Exact `d×` multiplicative AABB inflation witness in ANY dimension `d > 0`: for `q = (1,…,1)`
and coordinate unit keys `e_0, …, e_{d-1}`, every true score is `1` while `boxU q B = d`. -/
theorem axes66 (hd : 0 < d) :
    let q : E66 d := WithLp.toLp 2 (fun _ => (1 : ℝ))
    let k : ℕ → E66 d := fun j => WithLp.toLp 2 (fun a : Fin d => if a.val = j then (1 : ℝ) else 0)
    let hu := nonempty_range_iff.mpr hd.ne'
    ‖q‖ ^ 2 = (d : ℝ) ∧ (∀ j ∈ range d, inner ℝ q (k j) = 1) ∧
      boxU q (boxOn k (range d) hu) = d := by
  intro q k hu
  have hi (a : Fin d) : (boxOn k (range d) hu).hi a = 1 := by
    refine le_antisymm (sup'_le hu _ fun j _ => ?_)
      (le_trans ?_ (le_sup' (fun j => k j a) (mem_range.mpr a.isLt)))
    · simp [k]; split <;> norm_num
    · simp [k]
  have lo (a : Fin d) : (boxOn k (range d) hu).lo a ≤ 1 :=
    (inf'_le (fun j => k j a) (mem_range.mpr a.isLt)).trans (by simp [k])
  refine ⟨by rw [EuclideanSpace.norm_eq, Real.sq_sqrt (by positivity)]; simp [q], ?_, ?_⟩
  · intro j hj
    let a : Fin d := ⟨j, mem_range.mp hj⟩
    have he (t : Fin d) : t.val = j ↔ t = a := by change t.val = a.val ↔ t = a; exact Fin.ext_iff.symm
    simp [q, k, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, he]
  · simp [q, boxU, hi, fun a => max_eq_right (lo a)]

/-- Universal lower bound on AABB inflation whenever a cell contains signed unit coordinate axes:
`‖q‖^2 ≤ m * boxU q B` for any upper score bound `m ≥ 0`. -/
theorem allAxes66 (q : E66 d) (k : ℕ → E66 d) (hu : u.Nonempty)
    (axes : ∀ a : Fin d, ∀ z : ℝ, |z| = 1 → ∃ j ∈ u, k j = EuclideanSpace.single a z)
    (m : ℝ) (hm : 0 ≤ m) (score : ∀ j ∈ u, inner ℝ q (k j) ≤ m) :
    ‖q‖ ^ 2 ≤ m * boxU q (boxOn k u hu) := by
  let b := boxOn k u hu
  have h (a : Fin d) : |q a| ≤ m ∧ |q a| ≤ max (q a * b.lo a) (q a * b.hi a) := by
    obtain ⟨j, hj, hj'⟩ := axes a 1 (by simp)
    obtain ⟨l, hl, hl'⟩ := axes a (-1) (by simp)
    rcases le_total 0 (q a) with hp | hn
    · rw [abs_of_nonneg hp]
      refine ⟨by simpa [hj', EuclideanSpace.inner_single_right] using score j hj, ?_⟩
      have hb : 1 ≤ b.hi a := (by simp [hj'] : 1 ≤ k j a).trans
        (le_sup' (fun t => k t a) hj)
      exact (le_mul_of_one_le_right hp hb).trans (le_max_right _ _)
    · rw [abs_of_nonpos hn]
      refine ⟨by simpa [hl', EuclideanSpace.inner_single_right] using score l hl, ?_⟩
      have hb : b.lo a ≤ -1 := (inf'_le (fun t => k t a) hl).trans (by simp [hl'])
      exact (by simpa using mul_le_mul_of_nonpos_left hb hn : -q a ≤ q a * b.lo a).trans (le_max_left _ _)
  rw [← real_inner_self_eq_norm_sq, EuclideanSpace.inner_eq_star_dotProduct, star_trivial, dotProduct, boxU, mul_sum]
  apply sum_le_sum
  intro a _
  simpa only [← sq, sq_abs] using mul_le_mul (h a).1 (h a).2 (abs_nonneg _) hm

/-- Samuelson large-cell crossover law: `√((n - 1) * a^2)` strictly loses to any fixed-scale bound
`R ≥ 0` iff `R^2 < (n - 1) * a^2`, and for `0 < a` exceeds `63 * a` whenever cell occupancy
satisfies `4,096 ≤ n` (e.g., full `lvl ≥ 8` cells at `page_size = 16`). -/
theorem grow66 {a R : ℝ} (hR : 0 ≤ R) (n : ℕ) :
    (R < Real.sqrt (((n : ℝ) - 1) * a ^ 2) ↔ R ^ 2 < ((n : ℝ) - 1) * a ^ 2) ∧
    (4096 ≤ n → 0 < a → 63 * a < Real.sqrt (((n : ℝ) - 1) * a ^ 2)) := by
  refine ⟨Real.lt_sqrt hR, ?_⟩
  intro hn hp
  have h : (4096 : ℝ) ≤ n := by exact_mod_cast hn
  rw [Real.lt_sqrt (by positivity)]
  nlinarith [mul_lt_mul_of_pos_right (show (63 : ℝ) ^ 2 < n - 1 by linarith) (pow_pos hp 2)]

/-- Residual energy sandwich `τ ≤ rad66 z^2 ≤ |u| * τ` where `τ` is mean squared residual norm,
showing small mean squared residual norm cannot by itself prevent a single worst-case outlier token. -/
theorem residualEnergy66 (z : ℕ → E66 d) (hu : u.Nonempty) :
    let τ := meanLogit (fun j => ‖z j‖ ^ 2) u
    τ ≤ rad66 z hu ^ 2 ∧ rad66 z hu ^ 2 ≤ (u.card : ℝ) * τ := by
  intro τ
  have hn : 0 < (u.card : ℝ) := by exact_mod_cast hu.card_pos
  unfold τ meanLogit
  rw [div_le_iff₀ hn, mul_div_cancel₀ _ hn.ne']
  constructor
  · have h := sum_le_card_nsmul u (fun j => ‖z j‖ ^ 2) (rad66 z hu ^ 2)
      (fun j hj => pow_le_pow_left₀ (norm_nonneg _) (le_sup' (fun t => ‖z t‖) hj) 2)
    simpa only [nsmul_eq_mul, mul_comm] using h
  · obtain ⟨j, hj, he⟩ := exists_mem_eq_sup' hu (fun t => ‖z t‖)
    rw [rad66, he]
    exact single_le_sum (f := fun t => ‖z t‖ ^ 2) (fun _ _ => sq_nonneg _) hj

/-- Exact sharpness of Samuelson's `√(|u| - 1) = √n` constant for EVERY cell size `|u| = n + 1 ≥ 2`:
centered sample `(√n, -1/√n, …, -1/√n)` has zero sum, unit variance, and `y 0^2 = |u| - 1`. -/
theorem sharpConstant66 (n : ℕ) (hn : 0 < n) :
    let a := Real.sqrt (n : ℝ)
    let y : ℕ → ℝ := fun j => if j = 0 then a else -1 / a
    let u := range (n + 1)
    (∑ j ∈ u, y j) = 0 ∧ meanLogit (fun j => y j ^ 2) u = 1 ∧ y 0 ^ 2 = u.card - (1 : ℝ) := by
  intro a y u
  have hp : 0 < (n : ℝ) := by exact_mod_cast hn
  have ha : 0 < a := Real.sqrt_pos.mpr hp
  have hs : a ^ 2 = (n : ℝ) := Real.sq_sqrt hp.le
  have h0 : 0 ∈ u := mem_range.mpr (Nat.succ_pos _)
  have size : (u.erase 0).card = n := by simp [card_erase_of_mem h0, u]
  have sy : (∑ j ∈ u.erase 0, y j) = (n : ℝ) * (-1 / a) := by
    rw [sum_congr rfl (g := fun _ => -1 / a) (fun j hj => ite_eq_right (mem_erase.mp hj).1),
        sum_const, size, nsmul_eq_mul]
  have sy2 : (∑ j ∈ u.erase 0, y j ^ 2) = (n : ℝ) * (-1 / a) ^ 2 := by
    rw [sum_congr rfl (g := fun _ => (-1 / a) ^ 2)
      (fun j hj => by simp [y, (mem_erase.mp hj).1]), sum_const, size, nsmul_eq_mul]
  have h1 : y 0 = a := by simp [y]
  have hc : (u.card : ℝ) = (n : ℝ) + 1 := by simp [u]
  rw [meanLogit, ← sum_erase_add _ y h0, ← sum_erase_add _ (fun j => y j ^ 2) h0,
    sy, sy2, h1, hc, ← hs]
  constructor
  · field_simp
    ring
  · constructor
    · field_simp
      ring
    · ring

/-- **Information-Theoretic Metadata Lower Bound:** any `b`-bit cell summary returning one-sided
sound upper estimates (`score i j ≤ ans (enc a) i`) with additive excess at most `ε` over
`n`-element subsets of `M` keys separated by exposure gap `> ε` (`score i j + ε < score i i` for
`i ≠ j`) must satisfy `M.choose n ≤ 2 ^ b`. -/
theorem bits66 {M n b : ℕ} (enc : {a : Finset (Fin M) // a.card = n} → Fin b → Bool)
    (ans : (Fin b → Bool) → Fin M → ℝ) (score : Fin M → Fin M → ℝ) (ε : ℝ)
    (sep : ∀ i j, i ≠ j → score i j + ε < score i i)
    (sound : ∀ (a : {a : Finset (Fin M) // a.card = n}) i j, j ∈ a.val → score i j ≤ ans (enc a) i)
    (tight : ∀ (a : {a : Finset (Fin M) // a.card = n}) i, ∃ j ∈ a.val, ans (enc a) i ≤ score i j + ε) :
    M.choose n ≤ 2 ^ b := by
  have dec (a : {a : Finset (Fin M) // a.card = n}) (i : Fin M) : i ∈ a.val ↔ score i i ≤ ans (enc a) i := by
    refine ⟨sound a i i, fun h => ?_⟩
    obtain ⟨j, hj, he⟩ := tight a i
    by_contra hi
    exact (sep i j (by rintro rfl; contradiction)).not_ge (h.trans he)
  have inj : Function.Injective enc := by
    intro a c eq
    exact Subtype.ext (Finset.ext fun i => by rw [dec a i, dec c i, eq])
  simpa only [Fintype.card_finset_len, Fintype.card_fin, Fintype.card_fun,
    Fintype.card_bool] using Fintype.card_le_of_injective enc inj

/-- Concrete 2D parabolic moment-curve exposure witness realizing `score i j + ε < score i i` for
every distinct pair `|x - y| ≥ 1` and `ε < 1` (`k_j = (j, -j^2)`, `q_i = (2 i, 1)`). -/
theorem expose66 (x y : ℝ) (h : 1 ≤ |x - y|) {ε : ℝ} (he : ε < 1) :
    2 * x * y - y ^ 2 + ε < 2 * x * x - x ^ 2 := by
  have hs := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1) h 2
  rw [sq_abs] at hs
  nlinarith

/-- Concrete counterexample proving `(count, mean, radius)` summaries are insufficient to determine
the exact merged Euclidean radius around the moving parent mean: `(-2, 1, 1, 0)` and `(2, -1, -1, 0)`
share identical summaries `(4, 0, 2)` yet merging with `(2, 2, 2, 2)` produces parent radii `3 ≠ 2`. -/
theorem moving66 :
    (-2 + 1 + 1 : ℝ) = 2 - 1 - 1 ∧
    max |(-2 : ℝ)| |1| = max |(2 : ℝ)| |-1| ∧
    (-2 + 1 + 1 + 0 + 4 * 2 : ℝ) / 8 = 1 ∧ (2 - 1 - 1 + 0 + 4 * 2 : ℝ) / 8 = 1 ∧
    max (max |(-2 : ℝ) - 1| |1 - 1|) |2 - 1| = 3 ∧ max (max |(2 : ℝ) - 1| |-1 - 1|) |0 - 1| = 2 := by
  norm_num

/-- Incomparability witness between uncoupled split ball and isotropic ball: neither universally
dominates the other (`0 < 1` on aligned residual vs `√2 < 2` on balanced `45°` split). -/
theorem splitVsBall66 :
    (0 : ℝ) * 1 + 1 * 0 < Real.sqrt (0 ^ 2 + 1 ^ 2) * 1 ∧
    Real.sqrt (1 ^ 2 + 1 ^ 2) * 1 < (1 : ℝ) * 1 + 1 * 1 := by
  norm_num

/-- Exact cell support function `max_{j ∈ u} ⟨q, k_j⟩`. -/
def support66 (k : ℕ → E66 d) (h : u.Nonempty) (q : E66 d) : ℝ :=
  u.sup' h fun j => inner ℝ q (k j)

/-- Exact two-sided Lipschitz directional-sketch support bound around anchor direction `a`:
`h_u(q) ≤ h_u(a) + ‖q - a‖ * R ≤ h_u(q) + 2 * ‖q - a‖ * R`. -/
theorem sketch66 (q a : E66 d) (x : ℕ → E66 d) (hu : u.Nonempty) :
    support66 x hu q ≤ support66 x hu a + ‖q - a‖ * rad66 x hu ∧
    support66 x hu a + ‖q - a‖ * rad66 x hu ≤ support66 x hu q + 2 * ‖q - a‖ * rad66 x hu := by
  have bound (w z : E66 d) : support66 x hu w ≤ support66 x hu z + ‖w - z‖ * rad66 x hu := by
    refine sup'_le hu _ fun j hj => ?_
    have hs : inner ℝ z (x j) ≤ support66 x hu z := le_sup' (fun t => inner ℝ z (x t)) hj
    have hb := ((le_abs_self _).trans (abs_real_inner_le_norm (w - z) (x j))).trans
      (mul_le_mul_of_nonneg_left (le_sup' (fun t => ‖x t‖) hj) (norm_nonneg _))
    rw [inner_sub_left] at hb
    unfold rad66
    linarith
  have h := bound a q
  rw [norm_sub_rev] at h
  exact ⟨bound q a, by linarith⟩

/-- **Finite-Frame Obstruction Theorem:** for ANY nonempty finite collection of orthogonal frames
`O_j` and any orthogonal pair `q ⊥ w` satisfying the coordinate-mixing condition
`∀ j, ∃ a, O j q a * O j w a ≠ 0`, cell `{w, -w}` has exact score `0` yet strictly positive AABB
upper bound in EVERY frame `O_j`. -/
theorem finiteFrames66 {f : ℕ} (O : Fin f → E66 d ≃ₗᵢ[ℝ] E66 d)
    (hf : (univ : Finset (Fin f)).Nonempty) (q w : E66 d)
    (perp : inner ℝ q w = 0) (mix : ∀ j, ∃ a, O j q a * O j w a ≠ 0) :
    let k : ℕ → E66 d := fun j => if j = 0 then w else -w
    let h : ({0, 1} : Cell).Nonempty := ⟨0, by simp⟩
    support66 k h q = 0 ∧
      0 < univ.inf' hf (fun j => boxU (O j q) (boxOn (O j ∘ k) {0, 1} h)) := by
  intro k h
  refine ⟨?_, (lt_inf'_iff hf).mpr fun j _ => ?_⟩
  · simp [support66, sup'_insert (singleton_nonempty 1), k, inner_neg_right, perp]
  · let b := boxOn (O j ∘ k) {0, 1} h
    have bound (a : Fin d) :
        |O j q a * O j w a| ≤ max (O j q a * b.lo a) (O j q a * b.hi a) := by
      have l : b.lo a = min (O j w a) (-O j w a) := by
        simp [b, boxOn, inf'_insert (singleton_nonempty 1), k]
      have g : b.hi a = max (O j w a) (-O j w a) := by
        simp [b, boxOn, sup'_insert (singleton_nonempty 1), k]
      rw [l, g, abs_eq_max_neg]
      rcases le_total (O j w a) (-O j w a) with le | le
      · rw [min_eq_left le, max_eq_right le, mul_neg]
      · rw [min_eq_right le, max_eq_left le, mul_neg, max_comm]
    obtain ⟨a, ha⟩ := mix j
    exact ((abs_pos.mpr ha).trans_le (bound a)).trans_le
      (single_le_sum (f := fun t => max (O j q t * b.lo t) (O j q t * b.hi t))
        (fun t _ => (abs_nonneg _).trans (bound t)) (mem_univ a))

/-- Scaled residual-norm upper bound: for `0 ≤ a`, `0 ≤ c`, `0 ≤ d`, and `b^2 ≤ a^2 * c^2`,
`d * b ≤ c * (d * a)` (yielding genuine contraction when `c < 1`). -/
theorem splitProducts66 {a b c d : ℝ} (ha : 0 ≤ a) (hc : 0 ≤ c) (hd : 0 ≤ d)
    (ratio : b ^ 2 ≤ a ^ 2 * c ^ 2) :
    d * b ≤ c * (d * a) := by
  have h : b ≤ a * c := by nlinarith [mul_nonneg ha hc, show (a * c) ^ 2 = a ^ 2 * c ^ 2 by ring]
  nlinarith [mul_le_mul_of_nonneg_left h hd]

/-- Supporting-tangent inequality on a disk-capped half-space: under `0 ≤ b`, `0 < Y`,
`X^2 + Y^2 = R^2`, and `b * X ≤ a * Y`, every `(x, y)` satisfying `x^2 + y^2 ≤ R^2` and `x ≤ X`
obeys `a * x + b * y ≤ a * X + b * Y`. -/
theorem joint66 {a b X Y R x y : ℝ} (hb : 0 ≤ b) (hy : 0 < Y) (edge : X ^ 2 + Y ^ 2 = R ^ 2)
    (active : b * X ≤ a * Y) (disk : x ^ 2 + y ^ 2 ≤ R ^ 2) (cap : x ≤ X) :
    a * x + b * y ≤ a * X + b * Y := by
  have tangent : X * x + Y * y ≤ X ^ 2 + Y ^ 2 := by
    nlinarith [sq_nonneg (X - x), sq_nonneg (Y - y)]
  apply le_of_mul_le_mul_left _ hy
  nlinarith [mul_le_mul_of_nonneg_left tangent hb, mul_nonneg (sub_nonneg.mpr active) (sub_nonneg.mpr cap)]

/-- **Coupled Projected-Ball Tangent Envelope (`U_coupled`):** under `0 < ‖A q‖`, `‖z‖ ≤ R`,
`0 < Y`, `X^2 + Y^2 = R^2`, `‖B q‖ * X ≤ ‖A q‖ * Y`, and projected cap `⟨A q, A z⟩ ≤ ‖A q‖ * X`,
`⟨q, z⟩ ≤ ‖A q‖ * X + ‖B q‖ * Y` (a sound bound using no metadata beyond `(X, R)` that admits
strict improvement over both the isotropic ball and uncoupled split in the regime witnessed by
`strictJoint66`). -/
theorem coupled66 {A : E66 d → E66 r} {B : E66 d → E66 d} (h : split66 A B)
    (q z : E66 d) {X Y R : ℝ} (ha : 0 < ‖A q‖)
    (hr : ‖z‖ ≤ R) (hy : 0 < Y) (edge : X ^ 2 + Y ^ 2 = R ^ 2)
    (active : ‖B q‖ * X ≤ ‖A q‖ * Y) (cap : inner ℝ (A q) (A z) ≤ ‖A q‖ * X) :
    inner ℝ q z ≤ ‖A q‖ * X + ‖B q‖ * Y := by
  let x := inner ℝ (A q) (A z) / ‖A q‖
  have hx : |x| ≤ ‖A z‖ := by
    unfold x
    rw [abs_div, abs_of_pos ha, div_le_iff₀ ha, mul_comm]
    exact abs_real_inner_le_norm _ _
  have hc : x ≤ X := (div_le_iff₀ ha).mpr (by rw [mul_comm]; exact cap)
  have hz := h z z
  simp only [real_inner_self_eq_norm_sq] at hz
  have hsq := pow_le_pow_left₀ (abs_nonneg x) hx 2
  rw [sq_abs] at hsq
  have hd : x ^ 2 + ‖B z‖ ^ 2 ≤ R ^ 2 := by
    linarith [pow_le_pow_left₀ (norm_nonneg _) hr 2]
  have j := joint66 (norm_nonneg (B q)) hy edge active hd hc
  rw [h]
  have eq : ‖A q‖ * x = inner ℝ (A q) (A z) := mul_div_cancel₀ _ ha.ne'
  rw [eq] at j
  exact (add_le_add le_rfl ((le_abs_self _).trans (abs_real_inner_le_norm _ _))).trans j

/-- Exact strict separation witness proving `U_coupled` strictly beats BOTH the isotropic ball
AND the uncoupled split envelope simultaneously (`1.4 < min(√2, 1.6)` at `a = b = R = 1, X = 3/5`). -/
theorem strictJoint66 :
    (3 / 5 : ℝ) ^ 2 + (4 / 5 : ℝ) ^ 2 = 1 ^ 2 ∧ (3 / 5 : ℝ) < 4 / 5 ∧
    (3 / 5 : ℝ) + 4 / 5 < min (Real.sqrt 2) (3 / 5 + 1) := by
  norm_num [lt_min_iff, Real.lt_sqrt (by norm_num : (0 : ℝ) ≤ 7 / 5)]

end Geometry

/-! ## §3. Global Best-First Branch-and-Bound (`Run66`), Monotonicity, Capacity & Beam Separation -/

/-- Operational trace relation for Global Best-First Branch-and-Bound over child map `C`,
priority function `U`, and initial root frontier `R`, tracking pop count `n`, live frontier `F`,
and popped set `D`. -/
inductive Run66 (C : Cell → Cells) (U : Cell → ℝ) (R : Cells) : ℕ → Cells → Cells → Prop
  | init : Run66 C U R 0 R ∅
  | pop {n : ℕ} {F D : Cells} {x : Cell} (prev : Run66 C U R n F D)
      (hx : x ∈ F) (fresh : x ∉ D) (sep : Disjoint (F.erase x) (C x))
      (best : ∀ y ∈ F, U y ≤ U x) :
      Run66 C U R (n + 1) (F.erase x ∪ C x) (insert x D)

section Search
variable {C : Cell → Cells} {U V : Cell → ℝ} {R N F D : Cells} {n i : ℕ} {t : Cell} {s : ℝ}

/-- Count of internal (non-leaf) binary splits among popped nodes `D`. -/
def splits66 (C : Cell → Cells) (D : Cells) : ℕ := (D.filter fun x => C x ≠ ∅).card

/-- Exact Global Best-First frontier-size conservation law for binary trees:
`D.card = n`, `F.card + n = R.card + 2 * splits66 C D`, and `F.card ≤ R.card + splits66 C D`. -/
theorem capacity66 (run : Run66 C U R n F D) (bin : ∀ x, C x = ∅ ∨ (C x).card = 2) :
    D.card = n ∧ F.card + n = R.card + 2 * splits66 C D ∧ F.card ≤ R.card + splits66 C D := by
  induction run with
  | init => simp [splits66]
  | @pop n F D x _ hx fresh sep _ ih =>
    have h := card_pos.mpr (show F.Nonempty from ⟨x, hx⟩)
    have hn : x ∉ D.filter (fun z => C z ≠ ∅) := fun hz => fresh (mem_filter.mp hz).1
    rw [card_insert_of_notMem fresh, card_union_of_disjoint sep, card_erase_of_mem hx]
    unfold splits66 at *
    rw [filter_insert]
    rcases bin x with h0 | h2
    · rw [ite_eq_right (not_not.mpr h0), h0, card_empty]
      omega
    · have hp : C x ≠ ∅ := card_pos.mp (by omega) |>.ne_empty
      rw [ite_eq_left hp, card_insert_of_notMem hn]
      omega

/-- Off-path competitor set `{x ∈ N | i ∉ x ∧ s ≤ U x}` with priority at least target score `s`. -/
def off66 (N : Cells) (i : ℕ) (s : ℝ) (U : Cell → ℝ) : Cells :=
  N.filter (fun x => i ∉ x ∧ s ≤ U x)

/-- Non-target covering node set `{x ∈ N \ {t} | i ∈ x}` associated with target cell `t`. -/
def path66 (N : Cells) (i : ℕ) (t : Cell) : Cells := (N.erase t).filter (fun x => i ∈ x)

/-- Exact monotonicity & strict-reduction iff for competitor sets under pointwise envelope
tightening `V ≤ U`: `off66 N i s V ⊆ off66 N i s U`, with strict shrinkage iff some off-path
node crosses below `s`. -/
theorem tighten66 (h : ∀ x ∈ N, V x ≤ U x) :
    off66 N i s V ⊆ off66 N i s U ∧
    ((off66 N i s V).card < (off66 N i s U).card ↔
      ∃ x ∈ N, i ∉ x ∧ V x < s ∧ s ≤ U x) := by
  have sub : off66 N i s V ⊆ off66 N i s U :=
    monotone_filter_right N (fun x hx hp => ⟨hp.1, hp.2.trans (h x hx)⟩)
  refine ⟨sub, ?_⟩
  have eq : (off66 N i s V).card < (off66 N i s U).card ↔ off66 N i s V ⊂ off66 N i s U :=
    ⟨fun lt => ⟨sub, fun rev => lt.not_ge (card_le_card rev)⟩, card_lt_card⟩
  rw [eq, ssubset_iff_of_subset sub]
  simp only [off66, mem_filter]
  constructor
  · rintro ⟨x, ⟨hx, hi, hu⟩, hv⟩
    exact ⟨x, hx, hi, lt_of_not_ge (fun e => hv ⟨hx, hi, e⟩), hu⟩
  · rintro ⟨x, hx, hi, hv, hu⟩
    exact ⟨x, ⟨hx, hi, hu⟩, fun e => hv.not_ge e.2.2⟩

/-- Covering forest invariant preserved until the designated target `t` is popped inside node
universe `N`. -/
structure Route66 (N R : Cells) (C : Cell → Cells) (i : ℕ) (t : Cell) : Prop where
  /-- Initial roots lie inside `N`. -/
  roots : R ⊆ N
  /-- Node universe `N` is closed under children `C`. -/
  down : ∀ x ∈ N, C x ⊆ N
  /-- Some initial root covers target token `i`. -/
  root : ∃ y ∈ R, i ∈ y
  /-- Every non-target covering node of `i` has a child covering `i`. -/
  step : ∀ x ∈ N, i ∈ x → x ≠ t → ∃ y ∈ C x, i ∈ y

/-- Closure invariant: both live frontier `F` and popped set `D` stay inside node universe `N`. -/
theorem forest66 (run : Run66 C U R n F D) (p : Route66 N R C i t) : F ⊆ N ∧ D ⊆ N := by
  induction run with
  | init => exact ⟨p.roots, empty_subset _⟩
  | @pop _ _ _ x _ hx _ _ _ ih =>
    exact ⟨union_subset ((erase_subset _ _).trans ih.1) (p.down x (ih.1 hx)),
      insert_subset (ih.1 hx) ih.2⟩

/-- **Zero-Premature-Eviction Invariant:** as long as target cell `t` has not been popped, some
live frontier node covers `i` and every popped node satisfies `s ≤ U x`. -/
theorem persist66 (run : Run66 C U R n F D) (p : Route66 N R C i t)
    (sound : ∀ x ∈ N, i ∈ x → s ≤ U x) (miss : t ∉ D) :
    (∃ y ∈ F, i ∈ y) ∧ ∀ x ∈ D, s ≤ U x := by
  induction run with
  | init => exact ⟨p.root, by simp⟩
  | @pop n F D x prevRun hx _ _ best ih =>
    obtain ⟨⟨y, hy, hi⟩, prev⟩ := ih (fun h => miss (mem_insert_of_mem h))
    constructor
    · by_cases h : y = x
      · subst y
        obtain ⟨z, hz, hi'⟩ := p.step x ((forest66 prevRun p).1 hx) hi (fun e => miss (mem_insert.mpr (Or.inl e.symm)))
        exact ⟨z, mem_union_right _ hz, hi'⟩
      · exact ⟨y, mem_union_left _ (mem_erase.mpr ⟨h, hy⟩), hi⟩
    · intro z hz
      rcases mem_insert.mp hz with rfl | hd
      · exact (sound y ((forest66 prevRun p).1 hy) hi).trans (best y hy)
      · exact prev z hd

/-- Every popped node before target `t` belongs either to the non-target covering node set
`path66 N i t` or to the off-path competitor set `off66 N i s U`. -/
theorem budget66 (run : Run66 C U R n F D) (p : Route66 N R C i t)
    (sound : ∀ x ∈ N, i ∈ x → s ≤ U x) (miss : t ∉ D) :
    D ⊆ path66 N i t ∪ off66 N i s U := by
  intro x hx
  have sub := (forest66 run p).2
  by_cases h : i ∈ x
  · exact mem_union_left _ (mem_filter.mpr ⟨mem_erase.mpr ⟨by rintro rfl; contradiction, sub hx⟩, h⟩)
  · exact mem_union_right _ (mem_filter.mpr ⟨sub hx, h, (persist66 run p sound miss).2 x hx⟩)

/-- **Universal `0 → 1M+` Best-First Conditional Target-Pop Membership Theorem:** for ANY existing
`Run66` trace of length `n > |path66 N i t| + |off66 N i s U|` under sound bounds (`i ∈ x → s ≤ U x`)
and `Route66`, target cell `t` must belong to the popped set `D`. -/
theorem reach66 (run : Run66 C U R n F D) (bin : ∀ x, C x = ∅ ∨ (C x).card = 2)
    (p : Route66 N R C i t)
    (sound : ∀ x ∈ N, i ∈ x → s ≤ U x)
    (enough : (path66 N i t).card + (off66 N i s U).card < n) : t ∈ D := by
  by_contra miss
  have h := (card_le_card (budget66 run p sound miss)).trans (card_union_le _ _)
  exact enough.not_ge ((capacity66 run bin).1 ▸ h : n ≤ _)

/-- Filtered budget bound separating internal splits from leaf openings for any node predicate `kind`. -/
theorem separate66 (run : Run66 C U R n F D) (p : Route66 N R C i t)
    (sound : ∀ x ∈ N, i ∈ x → s ≤ U x) (miss : t ∉ D)
    (kind : Cell → Prop) [DecidablePred kind] :
    (D.filter kind).card ≤ ((path66 N i t).filter kind).card +
      ((off66 N i s U).filter kind).card := by
  have h := card_le_card (filter_subset_filter kind (budget66 run p sound miss))
  rw [filter_union] at h
  exact h.trans (card_union_le _ _)

/-- Exact leaf-budget bound: before opening `t`, popped leaves never exceed off-path leaves with
priority `≥ s`. -/
theorem leaf66 (run : Run66 C U R n F D) (p : Route66 N R C i t)
    (sound : ∀ x ∈ N, i ∈ x → s ≤ U x) (miss : t ∉ D) :
    (D.filter fun x => C x = ∅).card ≤ ((off66 N i s U).filter fun x => C x = ∅).card := by
  apply card_le_card
  intro x hx
  obtain ⟨hd, hc⟩ := mem_filter.mp hx
  refine mem_filter.mpr ⟨?_, hc⟩
  rcases mem_union.mp (budget66 run p sound miss hd) with h | h
  · obtain ⟨he, hi⟩ := mem_filter.mp h
    obtain ⟨hne, hn⟩ := mem_erase.mp he
    obtain ⟨y, hy, _⟩ := p.step x hn hi hne
    exact False.elim (by simp [hc] at hy)
  · exact h

/-- Automatic backtracking invariant: as long as `t ∉ D`, the live frontier remains nonempty and
every popped node has priority `≥ s`. -/
theorem backtrack66 (run : Run66 C U R n F D) (p : Route66 N R C i t)
    (sound : ∀ x ∈ N, i ∈ x → s ≤ U x) (miss : t ∉ D) :
    F.Nonempty ∧ ∀ x ∈ D, s ≤ U x := by
  obtain ⟨⟨y, hy, _⟩, h⟩ := persist66 run p sound miss
  exact ⟨⟨y, hy⟩, h⟩

/-- Soundness and tightening of one-step child lookahead `min (U x) (max_{y ∈ C x} U y)`. -/
theorem oneStep66 (h : ∀ x ∈ N, i ∈ x → s ≤ U x) (p : Route66 N R C i t)
    (x : Cell) (hx : x ∈ N) (hi : i ∈ x) (hne : x ≠ t) (hc : (C x).Nonempty) :
    s ≤ min (U x) ((C x).sup' hc U) ∧ min (U x) ((C x).sup' hc U) ≤ U x := by
  obtain ⟨y, hy, hyi⟩ := p.step x hx hi hne
  exact ⟨le_min (h x hx hi) ((h y (p.down x hx hy) hyi).trans (le_sup' U hy)), min_le_left _ _⟩

/-- Inductive characterization of compulsory expansions: every node reachable from `R` along a path
strictly exceeding threshold `s`. -/
inductive Forced66 (C : Cell → Cells) (U : Cell → ℝ) (R : Cells) (s : ℝ) : Cell → Prop
  | root {x : Cell} (hr : x ∈ R) (hi : s < U x) : Forced66 C U R s x
  | down {x y : Cell} (hx : Forced66 C U R s x) (hc : y ∈ C x) (hi : s < U y) : Forced66 C U R s y

/-- Tree-coverage invariant: every initial root and every child of a popped node lies in `D ∪ F`. -/
theorem covered66 (run : Run66 C U R n F D) : R ⊆ D ∪ F ∧ ∀ x ∈ D, C x ⊆ D ∪ F := by
  induction run with
  | init => simp
  | @pop n F D x _ _ _ _ _ ih =>
    have sub : D ∪ F ⊆ insert x D ∪ (F.erase x ∪ C x) := by
      intro y hy
      rcases mem_union.mp hy with h | h
      · exact mem_union_left _ (mem_insert_of_mem h)
      · by_cases he : y = x
        · exact mem_union_left _ (mem_insert.mpr (Or.inl he))
        · exact mem_union_right _ (mem_union_left _ (mem_erase.mpr ⟨he, h⟩))
    refine ⟨ih.1.trans sub, fun z hz => ?_⟩
    rcases mem_insert.mp hz with rfl | hd
    · exact subset_union_right.trans subset_union_right
    · exact (ih.2 z hd).trans sub

/-- Compulsory-expansion membership theorem for Global Best-First: once every remaining frontier
node satisfies `U y ≤ s`, EVERY compulsory node `Forced66 C U R s x` must already have been
expanded (`x ∈ D`). -/
theorem forced66 (run : Run66 C U R n F D) (stop : ∀ y ∈ F, U y ≤ s)
    {x : Cell} (h : Forced66 C U R s x) : x ∈ D := by
  have take (y : Cell) (hy : y ∈ D ∪ F) (hi : s < U y) : y ∈ D :=
    (mem_union.mp hy).resolve_right (fun hf => hi.not_ge (stop y hf))
  induction h with
  | root hr hi => exact take _ ((covered66 run).1 hr) hi
  | down _ hc hi ih => exact take _ ((covered66 run).2 _ ih hc) hi

/-- Monotonicity of compulsory expansions under pointwise envelope tightening `V ≤ U`. -/
theorem forcedMono66 (h : ∀ x, V x ≤ U x)
    {x : Cell} (p : Forced66 C V R s x) : Forced66 C U R s x := by
  induction p with
  | root hr hi => exact .root hr (hi.trans_le (h _))
  | down _ hc hi ih => exact .down ih hc (hi.trans_le (h _))

/-- Binary popcount of completed remote pages `P` over levels `0..L`. -/
def roots66 (P L : ℕ) : ℕ := ((range (L + 1)).filter (fun j => P.testBit j = true)).card

/-- Exact dyadic root-count upper bound: any `P ≤ 2^L` (`L > 0`) decomposes into at most `L`
initial dyadic roots (`roots66 P L ≤ L`). -/
theorem rootsBound66 {P L : ℕ} (hL : 0 < L) (hp : P ≤ 2 ^ L) : roots66 P L ≤ L := by
  rcases hp.eq_or_lt with rfl | lt
  · have eq : (range (L + 1)).filter (fun j => (2 ^ L : ℕ).testBit j = true) = {L} := by
      ext j
      simp only [mem_filter, mem_range, Nat.testBit_two_pow, decide_eq_true_eq, mem_singleton]
      omega
    rw [roots66, eq, card_singleton]
    exact hL
  · have sub : (range (L + 1)).filter (fun j => P.testBit j = true) ⊆ range L := by
      intro j hj
      obtain ⟨hj, he⟩ := mem_filter.mp hj
      have h := mem_range.mp hj
      have ne : j ≠ L := by rintro rfl; rw [Nat.testBit_lt_two_pow lt] at he; contradiction
      exact mem_range.mpr (by omega)
    exact (card_le_card sub).trans_eq (card_range _)

/-- Universal GPU frontier-slot sufficiency law: under binary branching (`C x = ∅ ∨ (C x).card = 2`)
and initial root count `R.card = roots66 P L`, whenever `0 < L`, `P ≤ 2^L`, and `L + S ≤ W`,
the live Global Best-First frontier uses at most `W` slots (`F.card ≤ W`). -/
theorem slots66 (run : Run66 C U R n F D) (bin : ∀ x, C x = ∅ ∨ (C x).card = 2)
    {P L W : ℕ} (hL : 0 < L) (hp : P ≤ 2 ^ L) (roots : R.card = roots66 P L)
    (cap : L + splits66 C D ≤ W) : F.card ≤ W := by
  have h := (capacity66 run bin).2.2
  rw [roots] at h
  exact h.trans ((Nat.add_le_add_right (rootsBound66 hL hp) _).trans cap)

/-- Exact `1M` (`1,048,576` tokens, `16`-token pages, `L = 16`) GPU frontier capacity certificate:
with at most `16` dyadic roots and at most `112` global binary splits, the live frontier uses at
most `128` slots (`F.card ≤ 128`, corresponding to `1 KB` under an 8-byte `(f32, i32)` slot layout). -/
theorem oneMillion66 (run : Run66 C U R n F D) (bin : ∀ x, C x = ∅ ∨ (C x).card = 2)
    {P : ℕ} (hp : P * 16 ≤ 1048576) (roots : R.card = roots66 P 16)
    (cap : splits66 C D ≤ 112) : F.card ≤ 128 :=
  slots66 run bin (by decide) (by norm_num; omega) roots (by omega)

/-- Single-stage lockstep beam exclusion lemma: if `stage.cap` competitors in `stage.frontier`
strictly exceed `U t`, then top-`cap` selection excludes `t` from `stage.selected`.
(Exclusion holds as stated; general selected-cardinality enforcement additionally uses
`Set.InjOn idn stage.frontier`.) -/
theorem beam66 {stage : AdaptiveRetrieval.Stage} (idn : Cell → ℕ) (hb : Top U idn stage)
    (hA : D ⊆ stage.frontier) (hc : stage.cap ≤ D.card)
    (hi : ∀ x ∈ D, U t < U x) : t ∉ stage.selected := by
  classical
  intro h
  have sub : D ⊆ stage.frontier.filter (fun x => ahead U idn x t) := by
    intro x hx
    exact mem_filter.mpr ⟨hA hx, Or.inl (hi x hx)⟩
  have hn : stage.cap ≤ rank0 stage.frontier U idn t := by
    unfold rank0 countIf
    exact hc.trans (card_le_card sub)
  exact hn.not_gt ((hb t).mp h).2

/-- General phantom-corner collapse lemma: given a tied distractor family `A` whose elements beat
`U t`, whose children all fall below `U t`, and whose child sets `C x` are pairwise disjoint across
distinct `x, y ∈ A`, there exists an admissible `|A|`-pop `Run66` trace expanding `A` and leaving
`t` as the global frontier maximum. -/
theorem collapse66 {A : Cells} (hi : ∀ x ∈ A, U t < U x)
    (lo : ∀ x ∈ A, ∀ y ∈ C x, U y < U t)
    (sep : ∀ x ∈ A, ∀ y ∈ A, x ≠ y → Disjoint (C x) (C y))
    (peak : ∀ x ∈ A, ∀ y ∈ A, U x = U y) :
    ∃ F, Run66 C U (insert t A) A.card F A ∧ t ∈ F ∧ ∀ y ∈ F, U y ≤ U t := by
  have aux (B : Cells) (hs : B ⊆ A) :
      ∃ G, Run66 C U (insert t A) B.card G B ∧ t ∈ G ∧
        (∀ x ∈ A, x ∉ B → x ∈ G) ∧
        ∀ z ∈ G, z = t ∨ (z ∈ A ∧ z ∉ B) ∨ ∃ y ∈ B, z ∈ C y := by
    induction B using Finset.induction_on with
    | empty =>
      refine ⟨insert t A, .init, mem_insert_self _ _, fun x hx _ => mem_insert_of_mem hx, ?_⟩
      intro z hz
      exact (mem_insert.mp hz).imp_right (fun h => Or.inl ⟨h, notMem_empty _⟩)
    | @insert x B hne ih =>
      obtain ⟨hx, hs'⟩ := insert_subset_iff.mp hs
      obtain ⟨G, run, ht, keep, desc⟩ := ih hs'
      have best (z : Cell) (hz : z ∈ G) : U z ≤ U x := by
        rcases desc z hz with rfl | ⟨ha, _⟩ | ⟨y, hy, hc⟩
        · exact (hi x hx).le
        · exact (peak z ha x hx).le
        · exact (lo y (hs' hy) z hc).le.trans (hi x hx).le
      have dis : Disjoint (G.erase x) (C x) := by
        apply disjoint_left.mpr
        intro z hz hc
        have hl := lo x hx z hc
        rcases desc z (mem_erase.mp hz).2 with rfl | ⟨ha, _⟩ | ⟨y, hy, hk⟩
        · exact lt_irrefl _ hl
        · exact hl.not_ge (hi z ha).le
        · exact disjoint_left.mp (sep x hx y (hs' hy) (by rintro rfl; contradiction)) hc hk
      rw [card_insert_of_notMem hne]
      refine ⟨_, run.pop (keep x hx hne) hne dis best, mem_union_left _
        (mem_erase.mpr ⟨fun e => (hi x hx).ne (congrArg U e), ht⟩), ?_, ?_⟩
      · intro y hy hn
        simp only [mem_insert, not_or] at hn
        exact mem_union_left _ (mem_erase.mpr ⟨hn.1, keep y hy hn.2⟩)
      · intro z hz
        rcases mem_union.mp hz with he | hc
        · obtain ⟨hn, hg⟩ := mem_erase.mp he
          rcases desc z hg with heq | ⟨ha, hb⟩ | ⟨y, hy, hk⟩
          · exact Or.inl heq
          · exact Or.inr (Or.inl ⟨ha, by simp [hn, hb]⟩)
          · exact Or.inr (Or.inr ⟨y, mem_insert_of_mem hy, hk⟩)
        · exact Or.inr (Or.inr ⟨x, mem_insert_self _ _, hc⟩)
  obtain ⟨G, hr, ht, _, desc⟩ := aux A (Subset.refl A)
  refine ⟨G, hr, ht, fun z hz => ?_⟩
  rcases desc z hz with rfl | ⟨ha, hn⟩ | ⟨y, hy, hc⟩
  · exact le_rfl
  · contradiction
  · exact (lo y hy z hc).le

/-- Distractor two-token cell `{2 j + 2, 2 j + 3}` for the arbitrary-width beam counterexample. -/
def twins66 (j : ℕ) : Cell := {2 * j + 2, 2 * j + 3}

/-- Family of `b` disjoint distractor parents for any lockstep beam width `b`. -/
def bunch66 (b : ℕ) : Cells := (range b).image twins66

/-- Binary splitting map turning any 2-element cell `{x, y}` into singletons `{{x}, {y}}`. -/
def fork66 (x : Cell) : Cells := if x.card = 2 then x.image fun j => {j} else ∅

/-- Priority function witnessing phantom-corner collapse: distractor parents score `4`, their
children collapse to `2`, while target parent `{0, 1}` and target leaf `{0}` score `3`. -/
def priority66 (x : Cell) : ℝ :=
  if 0 ∈ x then 3 else if x.card = 2 then 4 else 2

/-- **Arbitrary-Width Lockstep Beam Separation Theorem:** for EVERY fixed beam width `b : ℕ`,
every specified top-`b` stage on `R` excludes target parent `{0, 1}`, whereas an admissible Global
Best-First (`Run66`) trace reaches target leaf `{0}` by pop `b + 2`. -/
theorem example66 (b : ℕ) :
    let a : Cell := {0, 1}
    let R := insert a (bunch66 b)
    (∀ stage : AdaptiveRetrieval.Stage, ∀ idn : Cell → ℕ, stage.frontier = R → stage.cap = b →
       Top priority66 idn stage → a ∉ stage.selected) ∧
    ∃ G D, Run66 fork66 priority66 R (b + 2) G D ∧ ({0} : Cell) ∈ D := by
  intro a R
  have ht : priority66 a = 3 := by simp [priority66, a]
  have uniq (i j : ℕ) (x : ℕ) (hi : x ∈ twins66 i) (hj : x ∈ twins66 j) : i = j := by
    simp only [twins66, mem_insert, mem_singleton] at hi hj
    omega
  have inj : Function.Injective twins66 := by
    intro i j eq
    exact uniq i j (2 * i + 2) (by simp [twins66]) (eq ▸ (show 2 * i + 2 ∈ twins66 i by simp [twins66]))
  have size : (bunch66 b).card = b := (card_image_of_injective _ inj).trans (card_range _)
  have info (x : Cell) (hx : x ∈ bunch66 b) : x.card = 2 ∧ 0 ∉ x ∧ 1 ∉ x := by
    obtain ⟨j, _, rfl⟩ := mem_image.mp hx
    simp [twins66]
  have large (x : Cell) (hx : x ∈ bunch66 b) : priority66 x = 4 := by
    simp [priority66, (info x hx).1, (info x hx).2.1]
  have high (x : Cell) (hx : x ∈ bunch66 b) : priority66 a < priority66 x := by
    rw [large _ hx, ht]; norm_num
  have kids (x : Cell) (hx : x ∈ bunch66 b) (y : Cell) (hy : y ∈ fork66 x) :
      ∃ j ∈ x, y = {j} := by
    rw [fork66, ite_eq_left (info x hx).1] at hy
    obtain ⟨j, hj, rfl⟩ := mem_image.mp hy
    exact ⟨j, hj, rfl⟩
  have low (x : Cell) (hx : x ∈ bunch66 b) (y : Cell) (hy : y ∈ fork66 x) :
      priority66 y < priority66 a := by
    obtain ⟨j, hj, rfl⟩ := kids x hx y hy
    have ne : 0 ≠ j := by rintro rfl; exact (info x hx).2.1 hj
    rw [ht]
    norm_num [priority66, ne]
  have dis (x : Cell) (hx : x ∈ bunch66 b) (y : Cell) (hy : y ∈ bunch66 b) (hne : x ≠ y) :
      Disjoint (fork66 x) (fork66 y) := by
    apply disjoint_left.mpr
    intro z hz hw
    obtain ⟨i, hi, rfl⟩ := kids x hx z hz
    obtain ⟨j, hj, eq⟩ := kids y hy _ hw
    simp only [singleton_inj] at eq
    subst j
    obtain ⟨p, _, rfl⟩ := mem_image.mp hx
    obtain ⟨q, _, rfl⟩ := mem_image.mp hy
    exact hne (congrArg _ (uniq p q i hi hj))
  constructor
  · intro stage idn e f top
    exact beam66 idn top (by rw [e]; exact subset_insert _ _) (by omega) high
  obtain ⟨G, run, ha, best⟩ := collapse66 high low dis (fun x hx y hy => (large x hx).trans (large y hy).symm)
  rw [size] at run
  have fresh : a ∉ bunch66 b := fun h => (high a h).false
  have fork : fork66 a = {{0}, {1}} := by simp [a, fork66]
  have p0 : priority66 {0} = 3 := by simp [priority66]
  have p1 : priority66 {1} = 2 := by norm_num [priority66]
  have dj : Disjoint (G.erase a) (fork66 a) := by
    apply disjoint_left.mpr
    intro z hz hk
    rw [fork] at hk
    have contain (n : ℕ) (hn : n = 0 ∨ n = 1) : ({n} : Cell) ∉ G := by
      intro h
      have back : ∀ {j F D}, Run66 fork66 priority66 R j F D →
          D ⊆ bunch66 b → ({n} : Cell) ∈ F → False := by
        intro j F D r
        induction r with
        | init =>
          intro _ hm
          rcases mem_insert.mp hm with he | hs
          · have hcard := congrArg Finset.card he
            simp [a] at hcard
          · have := (info _ hs).1; simp at this
        | @pop _ _ _ x _ _ _ _ _ ih =>
          intro sub hm
          obtain ⟨hx, sub⟩ := insert_subset_iff.mp sub
          rcases mem_union.mp hm with he | hs
          · exact ih sub (mem_erase.mp he).2
          · obtain ⟨m, hm, he⟩ := kids x hx _ hs
            simp only [singleton_inj] at he
            subst m
            rcases hn with rfl | rfl
            · exact (info _ hx).2.1 hm
            · exact (info _ hx).2.2 hm
      exact back run (Subset.refl _) h
    rcases mem_insert.mp hk with rfl | he
    · exact contain 0 (by simp) (mem_erase.mp hz).2
    · rw [mem_singleton.mp he] at hz
      exact contain 1 (by simp) (mem_erase.mp hz).2
  have run' := run.pop ha fresh dj best
  have fresh' : ({0} : Cell) ∉ insert a (bunch66 b) := by
    intro h
    rcases mem_insert.mp h with h | h
    · have := congrArg Finset.card h; simp [a] at this
    · have := (info _ h).1; simp at this
  refine ⟨_, _, run'.pop (x := {0}) (mem_union_right _ (by simp [fork])) fresh'
    (by simp [fork66]) ?_, mem_insert_self _ _⟩
  intro z hz
  rw [p0]
  rcases mem_union.mp hz with he | hk
  · exact (best z (mem_erase.mp he).2).trans_eq ht
  · rw [fork] at hk
    simp only [mem_insert, mem_singleton] at hk
    rcases hk with rfl | rfl
    · exact p0.le
    · exact p1.le.trans (by norm_num)

end Search

/-! ## §4. Transitive 7-Architecture UniversalHub Master Bridge & Coupled Policy Ledger -/

/-- Tightened projected-subspace node priority intersecting an existing sound envelope `old` with
fixed-anchor `upper66`. -/
def node66 {d r : ℕ} (q c : E66 d) (k : ℕ → E66 d) (A : E66 d → E66 r) (B : E66 d → E66 d)
    (old : Cell → ℝ) (x : Cell) : ℝ :=
  if h : x.Nonempty then
    min (old x) (inner ℝ q c +
      upper66 (fun j => A (k j - c)) (fun j => B (k j - c)) h (A q) (B q))
  else old x

/-- Transitive 7-architecture Part 1 readout parity core across `DenseAttentionBridge.family`:
inherits `ready`, `Certified`, `HubModel`, `RoPEEnvelopeTiltLaw`, `SpectrumSlowBandLaw`, and
universal `1 / 64` admissibility for every sub-slope `b ∈ [0, b64 s u]`. -/
theorem sevenParityCore66 (H : HubSpec) (hf : H ∈ DenseAttentionBridge.family) :
    ready H = true ∧ Certified H ∧ Nonempty (HubModel H) ∧
    RoPEEnvelopeTiltLaw H ∧ SpectrumSlowBandLaw H ∧
    ∀ (T : ℕ) (s : Row64 H.d T) (u : Cell), u ∈ s.r.a.cells →
      ∀ b ∈ Set.Icc 0 (b64 s u), ∀ i ∈ u, 1 / 64 ≤ 1 + b * (raw s.r.a i - avg s.r.a u) := by
  obtain ⟨hr, hc, hm, _, _, _, _, _, hl, hs⟩ := sevenRoPEEnvelopeAndTiltBridge H hf
  exact ⟨hr, hc, hm, hl, hs, fun _ s u hu _ hb i hi => admissibleFloor66 s u hu hb i hi⟩

/-- Transitive 7-architecture Part 2 convex-key + Global Best-First conditional search guarantee
across `DenseAttentionBridge.family`: proves monotone off-path competitor shrinkage under `node66`
(`min old upper66`) and conditional target-pop membership for any existing trace of length
`n > |path| + |off|`. -/
theorem sevenSearch66 {r n i : ℕ} {C : Cell → Cells} {U : Cell → ℝ} {R N F D : Cells} {t : Cell}
    (H : HubSpec) (hh : H ∈ DenseAttentionBridge.family)
    (q c : E66 H.d) (k : ℕ → E66 H.d) (A : E66 H.d → E66 r) (B : E66 H.d → E66 H.d)
    (hs : split66 A B) (ho : ∀ x ∈ N, ∀ j ∈ x, inner ℝ q (k j) ≤ U x)
    (p : Route66 N R C i t) (bin : ∀ x, C x = ∅ ∨ (C x).card = 2)
    (run : Run66 C (node66 q c k A B U) R n F D) :
    ready H = true ∧ Certified H ∧ RoPEEnvelopeTiltLaw H ∧ SpectrumSlowBandLaw H ∧
    off66 N i (inner ℝ q (k i)) (node66 q c k A B U) ⊆ off66 N i (inner ℝ q (k i)) U ∧
    ((path66 N i t).card + (off66 N i (inner ℝ q (k i)) (node66 q c k A B U)).card < n → t ∈ D) := by
  obtain ⟨hr, hc, _, _, _, _, _, _, ht, hw⟩ := sevenRoPEEnvelopeAndTiltBridge H hh
  refine ⟨hr, hc, ht, hw, (tighten66 ?_).1, reach66 run bin p ?_⟩
  · intro x _
    unfold node66
    split
    · exact min_le_left _ _
    · exact le_rfl
  · intro x hx hi
    have he : x.Nonempty := ⟨i, hi⟩
    rw [node66, dite_eq_left he]
    exact le_min (ho x hx i hi) (splitBound66 hs q c k he hi)

/-- **Unified Transitive 7-Architecture Master Theorem for Module `#66`:**
composes Module `#64`'s full `sevenRoPEEnvelopeAndTiltBridge` (`ready`, `Certified`, `HubModel`,
`TailTightened`, `LayerLaw`, `HorizonLaw`, `AllocationLaw` + `StochasticExample`, `WideLaw`,
`RoPEEnvelopeTiltLaw`, `SpectrumSlowBandLaw`) together with:
1. Universal `1 / 64` sub-slope admissibility (`admissibleFloor66`),
2. Operational clipped secant-minimax ratio optimality (`clippedMinimax66`) on every non-degenerate
   tightened centered interval `[-aEff s u, h]` (`0 < aEff s u`, `0 < h`), and
3. Global Best-First projected-envelope (`node66` via `upper66`) competitor tightening and
   conditional target-pop membership (`sevenSearch66`)
across ALL 7 canonical `HubSpec` families in `DenseAttentionBridge.family`. -/
theorem sevenHorizonParityBridge (H : HubSpec) (hh : H ∈ DenseAttentionBridge.family) :
    ready H = true ∧ Certified H ∧ Nonempty (HubModel H) ∧ TailTightened H ∧
    LayerLaw H ∧ HorizonLaw H.vocab ∧
    (∃ hv : 0 < H.vocab, AllocationLaw hv ∧ StochasticExample H hv) ∧
    WideLaw H ∧ RoPEEnvelopeTiltLaw H ∧ SpectrumSlowBandLaw H ∧
    (∀ (T : ℕ) (s : Row64 H.d T) (u : Cell), u ∈ s.r.a.cells →
      ∀ b ∈ Set.Icc 0 (b64 s u), ∀ i ∈ u, 1 / 64 ≤ 1 + b * (raw s.r.a i - avg s.r.a u)) ∧
    (∀ (T : ℕ) (s : Row64 H.d T) (u : Cell) {h c x y : ℝ},
      0 < aEff s u → 0 < h → c ∈ Set.Icc 0 (b64 s u) →
      x ∈ Set.Icc (-aEff s u) h → y ∈ Set.Icc (-aEff s u) h →
      let bStar := min (b64 s u) (sec66 (-aEff s u) h)
      bStar ∈ Set.Icc 0 (b64 s u) ∧
        ∃ z ∈ Set.Icc (-aEff s u) h, ratio66 bStar x / ratio66 bStar y ≤ ratio66 c z / ratio66 c y) ∧
    (∀ (r n i : ℕ) (C : Cell → Cells) (U : Cell → ℝ) (R N F D : Cells) (t : Cell)
      (q c : E66 H.d) (k : ℕ → E66 H.d) (A : E66 H.d → E66 r) (B : E66 H.d → E66 H.d),
      split66 A B → (∀ x ∈ N, ∀ j ∈ x, inner ℝ q (k j) ≤ U x) →
      Route66 N R C i t → (∀ x, C x = ∅ ∨ (C x).card = 2) →
      Run66 C (node66 q c k A B U) R n F D →
      off66 N i (inner ℝ q (k i)) (node66 q c k A B U) ⊆ off66 N i (inner ℝ q (k i)) U ∧
      ((path66 N i t).card + (off66 N i (inner ℝ q (k i)) (node66 q c k A B U)).card < n → t ∈ D)) := by
  obtain ⟨hr, hc, hm, ht, ly, hor, al, wl, rl, sw⟩ := sevenRoPEEnvelopeAndTiltBridge H hh
  refine ⟨hr, hc, hm, ht, ly, hor, al, wl, rl, sw,
    fun _ s u hu _ hb i hi => admissibleFloor66 s u hu hb i hi, ?_, ?_⟩
  · intro T s u h c x y ha hh0 hcb hx hy
    have hp64 := policyCertCoupling64 (aEff s u) 0 0 0 le_rfl le_rfl
    rw [policyLedger64] at hp64
    have hleg : (1 : ℝ) / 64 ≤ 1 + b64 s u * (-aEff s u) := by
      unfold b64
      rw [policyLedger64]
      norm_num at hp64 ⊢
      linarith [hp64.1 (-aEff s u) le_rfl]
    exact clippedMinimax66 (neg_lt_zero.mpr ha) hh0 (betaSafe _).1.le (by linarith) hcb hx hy
  · intro r n i C U R N F D t q c k A B hs ho p bin run
    obtain ⟨_, _, _, _, hsub, hreach⟩ := sevenSearch66 H hh q c k A B hs ho p bin run
    exact ⟨hsub, hreach⟩

/-- Kernel-reducible Module `#66` 6-tuple policy ledger:
`(1M_frontier_slots, 1M_max_global_splits, 1M_dyadic_roots, additive_beam_6_closed_16_b1, tilt_floor_den, wide_slack_cap)`
= `(128, 112, 16, 97, 64, 0)` for Mechanical Bridge extraction (note `k1ClosedMax 16 B 6` attains
its maximum `97` at `B = 1`). -/
def policyTuple66 : ℕ × ℕ × ℕ × ℕ × ℕ × ℕ :=
  (128, 112, 16, k1ClosedMax 16 1 6, policyTuple64.2.1, policyTuple64.2.2.2.2.2)

/-- Kernel-reducible verification of `policyTuple66 = (128, 112, 16, 97, 64, 0)`. -/
theorem policyLedger66 : policyTuple66 = (128, 112, 16, 97, 64, 0) := by decide

/-- Semantic coupling tying every entry of `policyTuple66 = (128, 112, 16, 97, 64, 0)` directly
to the `1M` Global Best-First frontier capacity (`oneMillion66`), dyadic root bound (`rootsBound66`),
additive-beam closed-cell cap (`additiveCapacity66`), `1 / 64` sub-slope admissibility & clipped
secant-minimax ratio optimality on non-degenerate tightened intervals `[-aEff s u, h]`
(`admissibleFloor66`, `clippedMinimax66`), and zero wide-cell constant slack (`massScoreZeroSlack`). -/
theorem policyCertCoupling66 :
    let (slots1M, splits1M, roots1M, addClosed16, floorDen, slackCap) := policyTuple66
    (∀ {C : Cell → Cells} {U : Cell → ℝ} {R F D : Cells} {n P : ℕ},
      Run66 C U R n F D → (∀ x, C x = ∅ ∨ (C x).card = 2) →
      P * 16 ≤ 1048576 → R.card = roots66 P roots1M →
      splits66 C D ≤ splits1M → F.card ≤ slots1M) ∧
    (∀ P ≤ 2 ^ roots1M, roots66 P roots1M ≤ roots1M) ∧
    (∀ B ∈ Icc 1 64, k1ClosedMax roots1M B 6 ≤ addClosed16) ∧
    (∀ {d T : ℕ} (s : Row64 d T) (u : Cell), u ∈ s.r.a.cells →
      ∀ b ∈ Set.Icc 0 (b64 s u), ∀ i ∈ u,
        (1 : ℝ) / floorDen ≤ 1 + b * (raw s.r.a i - avg s.r.a u)) ∧
    (∀ {d T : ℕ} (s : Row64 d T) (u : Cell) {h c x y : ℝ},
      0 < aEff s u → 0 < h → c ∈ Set.Icc 0 (b64 s u) →
      x ∈ Set.Icc (-aEff s u) h → y ∈ Set.Icc (-aEff s u) h →
      let bStar := min (b64 s u) (sec66 (-aEff s u) h)
      bStar ∈ Set.Icc 0 (b64 s u) ∧
        ∃ z ∈ Set.Icc (-aEff s u) h, ratio66 bStar x / ratio66 bStar y ≤ ratio66 c z / ratio66 c y) ∧
    (∀ m V H : ℝ, 0 ≤ V → 0 ≤ H → massScore (slackCap : ℝ) m V H = m) := by
  rw [policyLedger66]
  dsimp only
  refine ⟨fun run bin hp hroots hcap => oneMillion66 run bin hp hroots hcap,
    fun P hP => rootsBound66 (by decide) hP,
    fun B hB => (additiveCapacity66.1 B hB).1,
    fun s u hu b hb i hi => ?_,
    fun s u h c x y ha hh0 hcb hx hy => ?_,
    fun m V H hv hh => by simpa using massScoreZeroSlack (m := m) hv hh⟩
  · simpa using admissibleFloor66 s u hu hb i hi
  · have hp64 := policyCertCoupling64 (aEff s u) 0 0 0 le_rfl le_rfl
    rw [policyLedger64] at hp64
    have hleg : (1 : ℝ) / 64 ≤ 1 + b64 s u * (-aEff s u) := by
      unfold b64
      rw [policyLedger64]
      norm_num at hp64 ⊢
      linarith [hp64.1 (-aEff s u) le_rfl]
    exact clippedMinimax66 (neg_lt_zero.mpr ha) hh0 (betaSafe _).1.le (by linarith) hcb hx hy

end
end Chord.V80.HorizonParity
