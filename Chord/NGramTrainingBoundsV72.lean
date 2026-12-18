-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.DeepSeekAndHealingBoundsV71

/-!
# Chord v7.2 — Training-Time N-Grams: VRAM, Compute, Generalization & ATG Optimizations

This standalone module formalizes exact-real mathematical contracts for training-time
external n-gram tables in Chord v7.2 (`trustLevel = 0`, zero unproved placeholders,
standard logical foundations only):

1. **§1 Training VRAM, Optimizer State, Two-Way Overlap & Iso-Loss Bounds:**
   - Exact optimizer-state accounting (`state_split`) comparing AdamW (`8N`), ordinary
     one-moment O6 (`4N`), and zero-moment closed-form external table tiers.
   - Unique touched rows per microbatch (`row_bound`), two-way forward/backward legal
     zero-stall overlap biconditional (`Port`, `fits`, `cap`, `two_way`), and exact
     dirty write-back buffer prefix safety (`queue_safe`).
   - Sharp necessary and sufficient iso-loss gain-interval tests (`iso_sandwich`).
2. **§2 Generalization, Empirical-Bayes Shrinkage, Dropout, Starvation & Cross-Fitting:**
   - Exact weighted vector ridge square completion (`fiber_ridge`).
   - Finite weighted zero-mean estimation-risk identity (`risk`, `held_out`; algebraic for
     `∑ w_i = 1, ∑ w_i • e_i = 0`, yielding MSE under nonnegative probability weights).
   - Exact oracle linear shrinkage square completion (`risk_square`) and strict risk
     dominance over both `a = 0` and `a = 1` with exact overfitting break-even count
     (`risk_strict`).
   - Exact squared-loss regularization identities for both unscaled and inverted n-gram
     dropout (`dropout`), joint dropout-and-ridge profiled square completion (`Mode`,
     `gain`, `keep`, `cost`, `profile`), and sharp backbone-protection bounds plus the
     zero-protection starvation obstruction (`backbone`).
   - Exact leave-one-out self-inclusion residual scaling identity (`loo`).
3. **§3 Novel Provable ATG Training-Time Optimizations:**
   - Orthogonal hierarchical ANOVA shrinkage and telescoping energy split (`anova_step`,
     `anova_chain`).
   - Under the stated isotropic second-moment hypothesis and a fixed column-orthonormal
     basis, exact projected and unprojected second moments `r * σ2` and `d * σ2`, with
     quotient `r / d` when `0 < d` and `σ2 ≠ 0` (`lowrank_variance_projection`). Under
     nonnegative normalized probability weights and zero-mean noise, these moments are
     variances. Spectral selection optimality (`pca_cut`), and variance-priced scalar mode
     selection (`risk_aware_basis_selection`).
   - Jointly optimal ridge shrinkage under a minimum backbone curvature constraint
     `1 - a ≥ γ` with exact statistical risk price and minimum dropout rate
     (`protected_shrinkage_opt`).
   - Zero-optimizer-state closed-form Gauss-Seidel refresh non-increase (`prof`, `clean`,
     `refresh`), deterministic deployment energy bound (`deploy_le`), certified
     gain-exceeds-cost selective refresh interval (`selective_refresh_bounds`), and
     optimal quadratic control-variate identity (`control`).
4. **§4 Asynchronous Staleness, O6 Descent & End-to-End Logit Composition:**
   - Bounded-lag vector staleness drift (`stale_window`), smooth delayed-descent scalar
     absorption (`lag_absorb`), positive-mass conversion to pointwise residual error
     (`mass_bound`), V71 noisy O6 descent with error envelope (`polar_step`), and
     first-order stale residual drift correction (`drift_correction`), giving compensated
     residual error at most `a * (H / 2 * D²)` under the stated remainder and nonnegative
     shrinkage hypotheses. This bound alone does not guarantee realized improvement over
     the uncompensated stale row.
   - Profiled training run abstraction (`Run`, `err`, `initGap`, `env`, `radius`) yielding
     non-convex average and best-iterate certificates with persistent noise/lag ceiling term
     (`average`), strict-contraction PL upper envelope and terminal deployed energy bound
     (`trained`), and end-to-end master composition (`master`) feeding into
     `Chord.V71.healed_ssd_paged_master_logits` and `Chord.V71.logitOutcome`.
-/

namespace Chord.V72

open Finset Chord.V67 Chord.V70 Chord.V71

noncomputable section

/-! ## 1. Training VRAM, Optimizer State, Two-Way Overlap & Iso-Loss Bounds -/

/-- Exact optimizer-moment byte comparison between AdamW (`8 B/param`), ordinary one-moment
O6 (`4 B/param` on GPU backbone `N`), and adding external table parameters `D` or `M`
relative to the `atgStateBytes N` baseline when the external tier allocates zero persistent
optimizer moment bytes (separate from accumulators, counts, or checkpoint storage). -/
theorem state_split (N D M : ℕ) :
    adamStateBytes (N + D) = atgStateBytes N + 4 * N + 8 * D ∧
    atgStateBytes (N + M) = atgStateBytes N + 4 * M := by
  unfold adamStateBytes atgStateBytes
  constructor <;> ring

/-- Exact unique touched-row cardinality bounds per `(B, L)` microbatch: at most `B * L`
distinct n-gram rows are accessed, and at least one row when `0 < B` and `0 < L`. -/
theorem row_bound {ι : Type*} {B L : ℕ} (key : Fin B × Fin L → ι) :
    open scoped Classical in
    (univ.image key).card ≤ B * L ∧
    (0 < B → 0 < L → 0 < (univ.image key).card) := by
  classical
  refine ⟨card_image_le.trans (by simp), fun hb hl => card_pos.mpr ?_⟩
  exact ⟨_, mem_image_of_mem key (mem_univ (⟨0, hb⟩, ⟨0, hl⟩))⟩

/-- Timing and concurrency contract for one asynchronous transfer port (forward prefetch or
backward sparse gradient scatter). -/
structure Port where
  /-- Minimum legal overlap depth in blocks. -/
  m : ℕ
  /-- Available overlap depth in blocks. -/
  j : ℕ
  /-- Fixed transfer overhead in ticks. -/
  A : ℕ
  /-- Number of cold pages or transfer items. -/
  k : ℕ
  /-- Concurrency (items per wave), strictly positive. -/
  Q : ℕ
  /-- Wave service latency in ticks, strictly positive. -/
  τ : ℕ
  /-- Compute duration per block in ticks, strictly positive. -/
  g : ℕ
  /-- Positivity of transfer concurrency `Q`. -/
  hQ : 0 < Q
  /-- Positivity of wave latency `τ`. -/
  ht : 0 < τ
  /-- Positivity of per-block compute duration `g`. -/
  hg : 0 < g

/-- Legal zero-stall execution predicate for one transfer port: depth satisfies `m ≤ j` and
total transfer time `A + ⌈k / Q⌉ * τ` does not exceed the compute window `j * g`. -/
def fits (s : Port) : Prop :=
  s.m ≤ s.j ∧ max (s.j * s.g) (s.A + ssdCeil s.k s.Q * s.τ) = s.j * s.g

/-- Equivalent capacity predicate for one transfer port: legal depth `m ≤ j`, fixed overhead
`A ≤ j * g`, and item count within the wave budget `⌊(j * g - A) / τ⌋ * Q`. -/
def cap (s : Port) : Prop :=
  s.m ≤ s.j ∧ s.A ≤ s.j * s.g ∧ s.k ≤ ((s.j * s.g - s.A) / s.τ) * s.Q

/-- Exact two-way zero-stall training overlap biconditional combining independent or
appropriately reserved forward prefetch `f`, backward sparse scatter `b` (no shared-bus
contention model), and host-RAM dirty-buffer occupancy `dirty ≤ limit`. -/
theorem two_way (f b : Port) (dirty limit : ℕ) :
    (fits f ∧ fits b ∧ dirty ≤ limit) ↔
    (cap f ∧ cap b ∧ dirty ≤ limit) := by
  have h (s : Port) : fits s ↔ cap s :=
    and_congr_right'
      (ssd_prefetch_iff s.m _ _ _ _ _ _ s.hQ s.ht s.hg).2.2
  rw [h f, h b]

/-- Exact dirty write-back buffer prefix-safety equivalence across `T` steps: maintaining
`d t + a t ≤ C` at every step `t < T` holds iff cumulative arrivals plus initial occupancy
never exceed `C` plus cumulative prior flushes `∑_{i < t} s i`. With `dirty t = d t + a t`,
the recurrence and cumulative prefix bound discharge the occupancy component of `master.hio`. -/
theorem queue_safe (d a s : ℕ → ℕ) (T C : ℕ)
    (h : ∀ t < T, d (t + 1) + s t = d t + a t) :
    (∀ t < T, d t + a t ≤ C) ↔
    ∀ t < T, d 0 + ∑ i ∈ range (t + 1), a i ≤ C + ∑ i ∈ range t, s i := by
  have e (t : ℕ) (ht : t ≤ T) :
      d t + ∑ i ∈ range t, s i = d 0 + ∑ i ∈ range t, a i := by
    induction t with
    | zero => simp
    | succ i ih =>
      rw [sum_range_succ, sum_range_succ]
      specialize ih (by omega)
      specialize h i (by omega)
      omega
  refine forall_congr' fun t => forall_congr' fun ht => ?_
  rw [sum_range_succ]
  have := e t (by omega)
  omega

/-- Sharp necessary and sufficient iso-loss gain-interval tests: given a certified residual
gain `G ∈ [lo, hi]`, meeting loss target `R - g ≤ ε` across the entire interval holds iff
`R ≤ ε + lo`, while feasibility for at least one `g ∈ [lo, hi]` holds iff `R ≤ ε + hi`. -/
theorem iso_sandwich {R G lo hi ε : ℝ} (hl : lo ≤ G) (hh : G ≤ hi) :
    ((∀ g, lo ≤ g → g ≤ hi → R - g ≤ ε) ↔ R ≤ ε + lo) ∧
    ((∃ g, lo ≤ g ∧ g ≤ hi ∧ R - g ≤ ε) ↔ R ≤ ε + hi) := by
  have h := hl.trans hh
  constructor
  · exact ⟨fun e => by linarith [e lo le_rfl h], fun _ _ _ _ => by linarith⟩
  · constructor
    · rintro ⟨g, _, hg, he⟩
      linarith
    · exact fun _ => ⟨hi, h, le_rfl, by linarith⟩

/-! ## 2. Generalization, Empirical-Bayes Shrinkage, Dropout, Starvation & Cross-Fitting -/

/-- Exact weighted vector ridge square completion on a nonempty key fiber `S`: for ridge
penalty `l ≥ 0` and total positive weight `W > 0`, the unique minimizer of
`loss v + l * ‖v‖²` is the shrunk fiber mean `(W / (W + l)) • m`. -/
theorem fiber_ridge {ι : Type*} {d : ℕ} (S : Finset ι)
    (w : ι → ℝ) (r : ι → Vec d) (hw : ∀ i ∈ S, 0 ≤ w i)
    (hW : 0 < ∑ i ∈ S, w i) (l : ℝ) (hl : 0 ≤ l) (v : Vec d) :
    let W := ∑ i ∈ S, w i
    let m := W⁻¹ • ∑ i ∈ S, w i • r i
    let a := W / (W + l)
    let loss := fun z : Vec d => ∑ i ∈ S, w i * ‖r i - z‖ ^ 2
    loss v + l * ‖v‖ ^ 2 =
      loss m + l * a * ‖m‖ ^ 2 + (W + l) * ‖a • m - v‖ ^ 2 := by
  intro W m a loss
  have e : loss v = loss m + W * ‖m - v‖ ^ 2 :=
    (ssd_fiber_projection S w r hw hW v).1
  have hp : 0 < W + l := add_pos_of_pos_of_nonneg hW hl
  clear_value m
  rw [e, norm_sub_sq_real, norm_sub_sq_real, real_inner_smul_left,
      norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  unfold a
  field_simp
  ring

/-- Linear-shrinkage held-out risk functional `S * (1 - a)² + V * a²` combining bias energy
`S` and estimation-noise second moment `V`. -/
def risk (S V a : ℝ) : ℝ := S * (1 - a) ^ 2 + V * a ^ 2

/-- Finite weighted zero-mean estimation-risk identity: whenever `∑ w_i = 1` and
`∑ w_i • e_i = 0`, shrinking noisy estimates `m + e_i` by `a` incurs exact weighted squared
error `risk ‖m‖² (∑ w_i ‖e_i‖²) a` (holding algebraically for any such weights, and giving
exact held-out MSE under nonnegative probability weights `w_i ≥ 0`). -/
theorem held_out {ι : Type*} [Fintype ι] {d : ℕ}
    (w : ι → ℝ) (m : Vec d) (e : ι → Vec d) (a : ℝ)
    (hw : ∑ i, w i = 1) (hz : ∑ i, w i • e i = 0) :
    ∑ i, w i * ‖m - a • (m + e i)‖ ^ 2 =
      risk (‖m‖ ^ 2) (∑ i, w i * ‖e i‖ ^ 2) a := by
  have hc := congrArg (fun y => inner ℝ m y) hz
  simp only [inner_sum, real_inner_smul_right, inner_zero_right] at hc
  have f (i : ι) : w i * ‖m - a • (m + e i)‖ ^ 2 =
      w i * (‖m‖ ^ 2 * (1 - a) ^ 2) + w i * ‖e i‖ ^ 2 * a ^ 2 -
      w i * inner ℝ m (e i) * (2 * a * (1 - a)) := by
    rw [norm_sub_sq_real, real_inner_smul_right, inner_add_right,
      real_inner_self_eq_norm_sq, norm_smul, Real.norm_eq_abs, mul_pow,
      sq_abs, norm_add_sq_real]
    ring
  simp only [f, sum_sub_distrib, sum_add_distrib, ← sum_mul, hw, hc,
    one_mul, zero_mul, sub_zero, risk]

/-- Exact oracle linear shrinkage square completion for `0 < S + V`, proving the unique
global minimizer `a* = S / (S + V)` with optimal risk `S * V / (S + V)`. -/
theorem risk_square (S V a : ℝ) (h : 0 < S + V) :
    risk S V a = S * V / (S + V) + (S + V) * (a - S / (S + V)) ^ 2 := by
  unfold risk
  field_simp
  ring

/-- Strict dominance of exact oracle linear shrinkage `a* = n / (n + v / S)` (not an
estimated empirical gain) over BOTH no table (`a = 0`) and the unshrunk empirical mean
(`a = 1`) for `S, v, n > 0`, together with the exact overfitting break-even threshold
`risk S (v / n) 1 < risk S (v / n) 0 ↔ v < n * S`. -/
theorem risk_strict {S v n : ℝ} (hs : 0 < S) (hv : 0 < v) (hn : 0 < n) :
    let V := v / n
    let a := S / (S + V)
    a = n / (n + v / S) ∧ risk S V a < risk S V 0 ∧
    risk S V a < risk S V 1 ∧ (risk S V 1 < risk S V 0 ↔ v < n * S) := by
  intro V a
  have hV : 0 < V := by unfold V; positivity
  have h : 0 < S + V := by positivity
  have e : risk S V a = S * V / (S + V) := by
    rw [risk_square _ _ _ h]
    simp [a]
  rw [e]
  simp only [risk, sub_zero, one_pow, zero_pow (by decide : 2 ≠ 0),
    mul_zero, add_zero, sub_self, zero_add, mul_one]
  refine ⟨?_, (div_lt_iff₀ h).mpr ?_, (div_lt_iff₀ h).mpr ?_, ?_⟩
  · unfold a V
    field_simp
  · nlinarith
  · nlinarith
  · rw [show V = v / n from rfl, div_lt_iff₀ hn, mul_comm S]

/-- Exact algebraic squared-loss identities for both ordinary unscaled n-gram dropout
(`(x - q z)² + p q z²`) and inverted n-gram dropout (`(x - z)² + (p / q) z²`), where
`q = 1 - p > 0` (interpreting `p ∈ [0, 1)` as a Bernoulli drop probability gives the
expected squared-loss identities). -/
theorem dropout (p x z : ℝ) (hp : p < 1) :
    let q := 1 - p
    p * x ^ 2 + q * (x - z) ^ 2 = (x - q * z) ^ 2 + p * q * z ^ 2 ∧
    p * x ^ 2 + q * (x - z / q) ^ 2 = (x - z) ^ 2 + p / q * z ^ 2 := by
  intro q
  have h : 0 < 1 - p := by linarith
  unfold q
  constructor
  · ring
  · field_simp
    ring

/-- Per-mode training parameters for one orthogonal residual coordinate: positive effective
mass `n > 0`, ridge penalty `l ≥ 0`, and n-gram dropout rate `p ∈ [0, 1)`. -/
structure Mode where
  /-- Positive effective mode mass or sample count. -/
  n : ℝ
  /-- Nonnegative ridge regularization parameter. -/
  l : ℝ
  /-- N-gram dropout probability in `[0, 1)`. -/
  p : ℝ
  /-- Positivity of effective mode mass `n`. -/
  hn : 0 < n
  /-- Nonnegativity of ridge penalty `l`. -/
  hl : 0 ≤ l
  /-- Nonnegativity of dropout probability `p`. -/
  hp : 0 ≤ p
  /-- Strict upper bound `p < 1` so the keep probability `1 - p` is positive. -/
  hu : p < 1

/-- Unmasked ridge shrinkage factor `n / (n + l)` for one residual mode. -/
def gain (u : Mode) : ℝ := u.n / (u.n + u.l)

/-- Deployed effective mode gain `(1 - p) * (n / (n + l))` combining dropout and ridge. -/
def keep (u : Mode) : ℝ := (1 - u.p) * gain u

/-- Expected one-mode training objective combining unscaled dropout `p` and ridge `l / n`. -/
def cost (u : Mode) (x z : ℝ) : ℝ :=
  u.p * x ^ 2 + (1 - u.p) * ((x - z) ^ 2 + u.l / u.n * z ^ 2)

/-- Exact joint dropout-and-ridge square completion for a single residual mode, proving that
`z* = gain u * x` uniquely minimizes `cost u x z` with profiled residual value
`(1 - keep u) * x²`. -/
theorem profile (u : Mode) (x z : ℝ) :
    cost u x z = (1 - keep u) * x ^ 2 +
      (1 - u.p) * (1 + u.l / u.n) * (z - gain u * x) ^ 2 := by
  have hn := u.hn
  have h := add_pos_of_pos_of_nonneg hn u.hl
  unfold cost keep gain
  field_simp
  ring

/-- Sharp backbone-protection bounds and zero-protection starvation obstruction in residual
coordinates: the retained curvature fraction `1 - keep u` lies in `[p, 1]`, the squared
residual gradient in residual coordinates satisfies `(x - keep u * x)² ≥ (p * x)²` (not
an unconditional bound on arbitrary neural parameter gradients), and when `p = 0` and
`l = 0` an unrestricted table completely annihilates the residual `x - keep u * x = 0`. -/
theorem backbone (u : Mode) (x : ℝ) :
    u.p ≤ 1 - keep u ∧ 1 - keep u ≤ 1 ∧
    (u.p * x) ^ 2 ≤ (x - keep u * x) ^ 2 ∧
    (u.p = 0 → u.l = 0 → x - keep u * x = 0) := by
  have hn := u.hn
  have h := add_pos_of_pos_of_nonneg hn u.hl
  have hq : 0 ≤ 1 - u.p := by linarith [u.hu]
  have ha : gain u ≤ 1 := (div_le_one h).mpr (by linarith [u.hl])
  have hb : u.p ≤ 1 - keep u := by
    unfold keep
    linarith [mul_le_mul_of_nonneg_left ha hq]
  refine ⟨hb, sub_le_self _ (mul_nonneg hq (div_nonneg hn.le h.le)), ?_, ?_⟩
  · rw [← one_sub_mul, mul_pow, mul_pow]
    exact mul_le_mul_of_nonneg_right
      (pow_le_pow_left₀ u.hp hb _) (sq_nonneg _)
  · intro hp hl
    simp [keep, gain, hp, hl, hn.ne']

/-- Exact leave-one-out self-inclusion residual identity: including sample `x` in an empirical
mean of size `n > 1` contracts the apparent training residual by `(n - 1) / n` relative to
the leave-one-out mean `m`. -/
theorem loo (x m : ℝ) {n : ℝ} (hn : 1 < n) :
    x - (x + (n - 1) * m) / n = ((n - 1) / n) * (x - m) := by
  have : 0 < n := by linarith
  field_simp
  ring

/-! ## 3. Novel Provable ATG Training-Time Optimizations -/

/-- Single orthogonal hierarchical ANOVA shrinkage step: whenever the innovation `x - y` is
orthogonal to the coarser projection `y`, shrinking `y` by `a` obeys the exact Pythagorean
decomposition `‖x - a • y‖² = ‖x - y‖² + (1 - a)² ‖y‖²` and `‖x‖² = ‖x - y‖² + ‖y‖²`. -/
theorem anova_step {d : ℕ} (x y : Vec d) (a : ℝ)
    (h : inner ℝ (x - y) y = 0) :
    ‖x - a • y‖ ^ 2 = ‖x - y‖ ^ 2 + (1 - a) ^ 2 * ‖y‖ ^ 2 ∧
    ‖x‖ ^ 2 = ‖x - y‖ ^ 2 + ‖y‖ ^ 2 := by
  rw [inner_sub_left, real_inner_self_eq_norm_sq] at h
  rw [norm_sub_sq_real, norm_sub_sq_real, real_inner_smul_right,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, sub_eq_zero.mp h]
  constructor <;> ring

/-- Exact telescoping Pythagorean energy decomposition across an `m`-level hierarchy
satisfying step-wise orthogonality `inner (x (i + 1) - x i) (x i) = 0` for all `i < m`
(in nested conditional-expectation hierarchies, this holds automatically with pairwise
orthogonal innovations). -/
theorem anova_chain {d : ℕ} (x : ℕ → Vec d) (m : ℕ)
    (h : ∀ i < m, inner ℝ (x (i + 1) - x i) (x i) = 0) :
    ‖x m‖ ^ 2 = ‖x 0‖ ^ 2 + ∑ i ∈ range m, ‖x (i + 1) - x i‖ ^ 2 := by
  have e := sum_range_sub (fun i => ‖x i‖ ^ 2) m
  have r : (∑ i ∈ range m, ‖x (i + 1) - x i‖ ^ 2) = ‖x m‖ ^ 2 - ‖x 0‖ ^ 2 := by
    refine Eq.trans (sum_congr rfl ?_) e
    intro i hi
    linarith [(anova_step _ _ 0 (h i (mem_range.mp hi))).2]
  linarith

/-- Exact projected and unprojected second moments `r * σ2` and `d * σ2` under a fixed
column-orthonormal basis `U : Rect d r` (`Uᵀ U = 1`) and the stated isotropic second-moment
hypothesis `∑ ω, w ω * e_{ω j} * e_{ω l} = δ_{j l} * σ2`. Their ratio is exactly `r / d`
when `0 < d` and `σ2 ≠ 0`. Under nonnegative normalized probability weights and zero-mean
noise, these moments are variances. -/
theorem lowrank_variance_projection {Ω : Type*} [Fintype Ω] {d r : ℕ}
    (U : Rect d r) (hU : U.transpose * U = 1)
    (w : Ω → ℝ) (e : Ω → Vec d) (σ2 : ℝ)
    (hiso : ∀ j l : Fin d,
      ∑ ω, w ω * (e ω).ofLp j * (e ω).ofLp l = if j = l then σ2 else 0) :
    (∑ ω, w ω * normSq (U.transpose.mulVec (e ω).ofLp)) = (r : ℝ) * σ2 ∧
    (∑ ω, w ω * normSq (e ω).ofLp) = (d : ℝ) * σ2 ∧
    (0 < d → σ2 ≠ 0 →
      (∑ ω, w ω * normSq (U.transpose.mulVec (e ω).ofLp)) /
        (∑ ω, w ω * normSq (e ω).ofLp) = (r : ℝ) / (d : ℝ)) := by
  have hunproj : (∑ ω, w ω * normSq (e ω).ofLp) = (d : ℝ) * σ2 := by
    unfold normSq
    simp_rw [mul_sum]
    rw [sum_comm]
    have hdiag (j : Fin d) : ∑ ω, w ω * (e ω).ofLp j ^ 2 = σ2 := by
      have h := hiso j j
      simp only [ite_true] at h
      simpa only [sq, mul_assoc] using h
    simp [hdiag]
  have hproj : (∑ ω, w ω * normSq (U.transpose.mulVec (e ω).ofLp)) = (r : ℝ) * σ2 := by
    have hexp (ω : Ω) :
        w ω * normSq (U.transpose.mulVec (e ω).ofLp) =
          ∑ c : Fin r, ∑ j : Fin d, ∑ l : Fin d,
            U j c * U l c * (w ω * (e ω).ofLp j * (e ω).ofLp l) := by
      unfold normSq
      rw [mul_sum]
      refine sum_congr rfl fun c _ => ?_
      change w ω * (∑ j : Fin d, U j c * (e ω).ofLp j) ^ 2 = _
      rw [sq, sum_mul_sum, mul_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [mul_sum]
      refine sum_congr rfl fun l _ => ?_
      ring
    simp_rw [hexp]
    rw [sum_comm]
    have hcoord (c : Fin r) :
        (∑ ω : Ω, ∑ j : Fin d, ∑ l : Fin d,
          U j c * U l c * (w ω * (e ω).ofLp j * (e ω).ofLp l)) = σ2 := by
      rw [sum_comm]
      have hmid (j : Fin d) :
          (∑ ω : Ω, ∑ l : Fin d,
            U j c * U l c * (w ω * (e ω).ofLp j * (e ω).ofLp l)) = U j c * U j c * σ2 := by
        rw [sum_comm]
        have hinner (l : Fin d) :
            (∑ ω : Ω, U j c * U l c * (w ω * (e ω).ofLp j * (e ω).ofLp l)) =
              if j = l then U j c * U j c * σ2 else 0 := by
          rw [← mul_sum, hiso j l]
          split_ifs with hjl
          · subst hjl
            rfl
          · ring
        simp [hinner]
      simp_rw [hmid, ← sum_mul]
      have horth : ∑ j : Fin d, U j c * U j c = 1 := by
        have hcc := congrFun (congrFun hU c) c
        simpa [Matrix.mul_apply, Matrix.transpose_apply] using hcc
      rw [horth, one_mul]
    simp [hcoord]
  refine ⟨hproj, hunproj, fun hd hσ => ?_⟩
  rw [hproj, hunproj]
  have hd0 : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  field_simp

/-- Exact threshold-duality optimality inequality for spectral or risk-weighted mode
selection over fractional allocations `0 ≤ w i ≤ 1` of equal total rank `∑ w i = ∑ a i`. -/
theorem pca_cut {ι : Type*} [Fintype ι] (s w a : ι → ℝ) (c : ℝ)
    (h : ∀ i, 0 ≤ w i ∧ w i ≤ 1)
    (ht : ∀ i, (a i = 1 ∧ c ≤ s i) ∨ (a i = 0 ∧ s i ≤ c))
    (hm : ∑ i, w i = ∑ i, a i) :
    ∑ i, s i * w i ≤ ∑ i, s i * a i := by
  have e : ∑ i, (s i - c) * w i ≤ ∑ i, (s i - c) * a i := by
    refine sum_le_sum fun i _ => ?_
    rcases ht i with ⟨ha, hs⟩ | ⟨ha, hs⟩
    · rw [ha]
      exact mul_le_mul_of_nonneg_left (h i).2 (sub_nonneg.mpr hs)
    · rw [ha, mul_zero]
      exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hs) (h i).1
  simp only [sub_mul, sum_sub_distrib, ← mul_sum, hm] at e
  linarith

/-- Variance-priced scalar mode selection: under optimal per-mode oracle linear shrinkage
`a_i* = S_i / (S_i + V_i)`, each retained mode reduces `risk` by exactly
`S_i² / (S_i + V_i)` (not raw signal energy `S_i`); hence a top-threshold selection on
`S_i² / (S_i + V_i)` maximizes total scalar mode risk reduction over all equal-rank
fractional allocations `0 ≤ w i ≤ 1` (the full matrix eigenbasis construction is outside
this scalar selection theorem). -/
theorem risk_aware_basis_selection {ι : Type*} [Fintype ι]
    (S V w a : ι → ℝ) (c : ℝ)
    (hSV : ∀ i, 0 < S i + V i)
    (hw : ∀ i, 0 ≤ w i ∧ w i ≤ 1)
    (ht : ∀ i, (a i = 1 ∧ c ≤ S i ^ 2 / (S i + V i)) ∨
               (a i = 0 ∧ S i ^ 2 / (S i + V i) ≤ c))
    (hm : ∑ i, w i = ∑ i, a i) :
    (∀ i, risk (S i) (V i) 0 - risk (S i) (V i) (S i / (S i + V i)) =
      S i ^ 2 / (S i + V i)) ∧
    ∑ i, (risk (S i) (V i) 0 - risk (S i) (V i) (S i / (S i + V i))) * w i ≤
      ∑ i, (risk (S i) (V i) 0 - risk (S i) (V i) (S i / (S i + V i))) * a i := by
  have hgain (i : ι) :
      risk (S i) (V i) 0 - risk (S i) (V i) (S i / (S i + V i)) =
        S i ^ 2 / (S i + V i) := by
    have hpos := hSV i
    unfold risk
    field_simp
    ring
  refine ⟨hgain, ?_⟩
  simp_rw [hgain]
  exact pca_cut (fun i => S i ^ 2 / (S i + V i)) w a c hw ht hm

/-- Jointly optimal ridge shrinkage and explicit backbone protection: minimizing held-out
risk `risk S V a` subject to backbone curvature fraction `1 - a ≥ γ` (`a ≤ 1 - γ`, `γ ≤ 1`)
is solved by `a_star = min (S / (S + V)) (1 - γ)`, with exact statistical risk price
`(S + V) * (max 0 (S / (S + V) - (1 - γ)))²` and exact minimum scalar dropout threshold
`p_min = max 0 (1 - (1 - γ) / a0) ∈ [0, 1]` for any `a0 > 0` (note that `Mode` requires
strict `p < 1`, whereas `γ = 1` attains the boundary `p_min = 1`). -/
theorem protected_shrinkage_opt {S V γ : ℝ} (hS : 0 ≤ S) (hV : 0 ≤ V)
    (hSV : 0 < S + V) (hγ1 : γ ≤ 1) :
    let a_opt := S / (S + V)
    let a_star := min a_opt (1 - γ)
    0 ≤ a_opt ∧ a_opt ≤ 1 ∧ 0 ≤ a_star ∧ a_star ≤ 1 - γ ∧
    (∀ a, a ≤ 1 - γ → risk S V a_star ≤ risk S V a) ∧
    risk S V a_star - risk S V a_opt = (S + V) * (max 0 (a_opt - (1 - γ))) ^ 2 ∧
    ∀ a0 : ℝ, 0 < a0 →
      let p_min := max 0 (1 - (1 - γ) / a0)
      0 ≤ p_min ∧ p_min ≤ 1 ∧ γ ≤ 1 - (1 - p_min) * a0 ∧
      ∀ p : ℝ, 0 ≤ p → p < p_min → 1 - (1 - p) * a0 < γ := by
  intro a_opt a_star
  have ha_opt_nn : 0 ≤ a_opt := div_nonneg hS hSV.le
  have ha_opt_le1 : a_opt ≤ 1 := (div_le_one hSV).mpr (by linarith)
  have h1mγ : 0 ≤ 1 - γ := sub_nonneg.mpr hγ1
  have ha_star_nn : 0 ≤ a_star := le_min ha_opt_nn h1mγ
  have ha_star_le : a_star ≤ 1 - γ := min_le_right _ _
  have hopt : ∀ a, a ≤ 1 - γ → risk S V a_star ≤ risk S V a := by
    intro a ha
    rw [risk_square S V a_star hSV, risk_square S V a hSV]
    apply add_le_add_right
    apply mul_le_mul_of_nonneg_left _ hSV.le
    by_cases hle : a_opt ≤ 1 - γ
    · have hEq : a_star = a_opt := min_eq_left hle
      rw [hEq, sub_self, zero_pow (by decide : 2 ≠ 0)]
      exact sq_nonneg _
    · have hEq : a_star = 1 - γ := min_eq_right (le_of_not_ge hle)
      rw [hEq]
      have h1 : 0 ≤ a_opt - (1 - γ) := by linarith
      have h2 : a_opt - (1 - γ) ≤ a_opt - a := by linarith
      have hsq : (a_opt - (1 - γ)) ^ 2 ≤ (a_opt - a) ^ 2 :=
        pow_le_pow_left₀ h1 h2 2
      have he1 : (1 - γ - a_opt) ^ 2 = (a_opt - (1 - γ)) ^ 2 := by ring
      have he2 : (a - a_opt) ^ 2 = (a_opt - a) ^ 2 := by ring
      linarith
  have hprice : risk S V a_star - risk S V a_opt =
      (S + V) * (max 0 (a_opt - (1 - γ))) ^ 2 := by
    rw [risk_square S V a_star hSV, risk_square S V a_opt hSV]
    have hzero : a_opt - a_opt = 0 := sub_self _
    rw [hzero, zero_pow (by decide : 2 ≠ 0), mul_zero, add_zero, add_sub_cancel_left]
    congr 1
    by_cases hle : a_opt ≤ 1 - γ
    · have h1 : a_star = a_opt := min_eq_left hle
      have h2 : max 0 (a_opt - (1 - γ)) = 0 := max_eq_left (by linarith)
      rw [h1, h2, sub_self]
    · have h1 : a_star = 1 - γ := min_eq_right (le_of_not_ge hle)
      have h2 : max 0 (a_opt - (1 - γ)) = a_opt - (1 - γ) := max_eq_right (by linarith)
      rw [h1, h2]
      ring
  refine ⟨ha_opt_nn, ha_opt_le1, ha_star_nn, ha_star_le, hopt, hprice, fun a0 ha0 => ?_⟩
  intro p_min
  have hdiv_nn : 0 ≤ (1 - γ) / a0 := div_nonneg h1mγ ha0.le
  have hp_le1 : p_min ≤ 1 := max_le zero_le_one (by linarith)
  have hprot : γ ≤ 1 - (1 - p_min) * a0 := by
    have h1 : 1 - (1 - γ) / a0 ≤ p_min := le_max_right _ _
    have h2 : 1 - p_min ≤ (1 - γ) / a0 := by linarith
    have h3 : (1 - p_min) * a0 ≤ 1 - γ := (le_div_iff₀ ha0).mp h2
    linarith
  refine ⟨le_max_left _ _, hp_le1, hprot, fun p hp0 hp_lt => ?_⟩
  have hlt : p < 1 - (1 - γ) / a0 := by
    rcases lt_max_iff.mp hp_lt with h0 | h1
    · linarith
    · exact h1
  have h2 : (1 - γ) / a0 < 1 - p := by linarith
  have h3 : 1 - γ < (1 - p) * a0 := (div_lt_iff₀ ha0).mp h2
  linarith

variable {h : ℕ}

/-- Profiled dropout-and-ridge regularized training objective across `h` orthogonal modes
plus unmodeled contextual tail energy `r`. -/
def prof (u : Fin h → Mode) (x : Fin h → ℝ) (r : ℝ) : ℝ :=
  r + ∑ i, (1 - keep (u i)) * (x i) ^ 2

/-- Deterministic deployed squared reconstruction error across `h` orthogonal modes plus
unmodeled contextual tail energy `r`. -/
def clean (u : Fin h → Mode) (x : Fin h → ℝ) (r : ℝ) : ℝ :=
  r + ∑ i, (x i - keep (u i) * x i) ^ 2

/-- Zero-optimizer-state closed-form Gauss-Seidel table refresh non-increase: setting each
mode to `gain (u i) * x i` attains `prof u x r`, never increases the objective relative to
any prior table `z`, and preserves alternating block-coordinate monotonicity against `old`. -/
theorem refresh (u : Fin h → Mode) (x z : Fin h → ℝ) (r old : ℝ)
    (hs : r + ∑ i, cost (u i) (x i) (z i) ≤ old) :
    (r + ∑ i, cost (u i) (x i) (gain (u i) * x i)) = prof u x r ∧
    prof u x r ≤ r + ∑ i, cost (u i) (x i) (z i) ∧
    prof u x r ≤ old := by
  have hb : prof u x r ≤ r + ∑ i, cost (u i) (x i) (z i) := by
    refine add_le_add le_rfl (sum_le_sum fun i _ => ?_)
    rw [profile]
    have hp := sub_nonneg.mpr (u i).hu.le
    have hl := div_nonneg (u i).hl (u i).hn.le
    exact le_add_of_nonneg_right (by positivity)
  refine ⟨?_, hb, hb.trans hs⟩
  simp [profile, prof]

/-- Deterministic deployed squared reconstruction energy `clean u x r` never exceeds the
profiled dropout-and-ridge training objective `prof u x r`. -/
theorem deploy_le (u : Fin h → Mode) (x : Fin h → ℝ) (r : ℝ) :
    clean u x r ≤ prof u x r := by
  refine add_le_add le_rfl (sum_le_sum fun i _ => ?_)
  obtain ⟨hl, hu, _⟩ := backbone (u i) (x i)
  rw [← one_sub_mul, mul_pow]
  exact mul_le_mul_of_nonneg_right
    (show (1 - keep (u i)) ^ 2 ≤ 1 - keep (u i) by
      nlinarith [((u i).hp.trans hl)]) (sq_nonneg _)

/-- Certified gain-exceeds-resource-cost selective refresh interval: when an approximate
refresh target `v_hat` satisfies `‖v_star - v_hat‖ ≤ δ` and `W_l ≥ 0` (modeling `W_k + λ_k`),
the exact refresh gain `G = W_l * ‖v - v_star‖²` lies in
`[W_l * (max 0 (‖v - v_hat‖ - δ))², W_l * (‖v - v_hat‖ + δ)²]`, certifying sound refresh
(`thresh < lo → thresh < G`) and skip (`hi ≤ thresh → G ≤ thresh`) rules. -/
theorem selective_refresh_bounds {d : ℕ} (v v_star v_hat : Vec d)
    {W_l δ : ℝ} (hW : 0 ≤ W_l) (hδ : ‖v_star - v_hat‖ ≤ δ) :
    let lo := W_l * (max 0 (‖v - v_hat‖ - δ)) ^ 2
    let hi := W_l * (‖v - v_hat‖ + δ) ^ 2
    let G := W_l * ‖v - v_star‖ ^ 2
    lo ≤ G ∧ G ≤ hi ∧
    (∀ thresh : ℝ, thresh < lo → thresh < G) ∧
    (∀ thresh : ℝ, hi ≤ thresh → G ≤ thresh) := by
  intro lo hi G
  have hlow_norm : max 0 (‖v - v_hat‖ - δ) ≤ ‖v - v_star‖ := by
    refine max_le (norm_nonneg _) ?_
    have htri : ‖v - v_hat‖ ≤ ‖v - v_star‖ + ‖v_star - v_hat‖ := by
      simpa [sub_add_sub_cancel] using norm_add_le (v - v_star) (v_star - v_hat)
    linarith
  have hhigh_norm : ‖v - v_star‖ ≤ ‖v - v_hat‖ + δ := by
    have htri : ‖v - v_star‖ ≤ ‖v - v_hat‖ + ‖v_hat - v_star‖ := by
      simpa [sub_add_sub_cancel] using norm_add_le (v - v_hat) (v_hat - v_star)
    rw [norm_sub_rev v_hat v_star] at htri
    linarith
  have hlo : lo ≤ G := mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (le_max_left _ _) hlow_norm 2) hW
  have hhi : G ≤ hi := mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (norm_nonneg _) hhigh_norm 2) hW
  exact ⟨hlo, hhi, fun _ h => h.trans_le hlo, fun _ h => hhi.trans h⟩

/-- Exact quadratic control-variate completion: for `D > 0`, `t* = C / D` uniquely
minimizes `V - 2 * t * C + D * t²` with exact reduction `C² / D` (yielding variance
reduction when `V, D` are variances and `C` is their covariance under a probability measure). -/
theorem control (V C D t : ℝ) (hD : 0 < D) :
    V - 2 * t * C + D * t ^ 2 = V - C ^ 2 / D + D * (t - C / D) ^ 2 ∧
    V - C ^ 2 / D ≤ V - 2 * t * C + D * t ^ 2 := by
  have e : V - 2 * t * C + D * t ^ 2 = V - C ^ 2 / D + D * (t - C / D) ^ 2 := by
    field_simp
    ring
  exact ⟨e, e.symm ▸ le_add_of_nonneg_right (mul_nonneg hD.le (sq_nonneg _))⟩

/-! ## 4. Asynchronous Staleness, O6 Descent & End-to-End Logit Composition -/

/-- Bounded-lag vector staleness drift bound: `k` steps of per-step drift at most `ρ`
accumulate at most `k * ρ` Euclidean displacement. -/
theorem stale_window {d : ℕ} (x : ℕ → Vec d) (s k : ℕ) (ρ : ℝ)
    (hs : ∀ i < k, ‖x (s + i + 1) - x (s + i)‖ ≤ ρ) :
    ‖x (s + k) - x s‖ ≤ k * ρ := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Nat.cast_succ, add_mul, one_mul, ← Nat.add_assoc,
      ← sub_add_sub_cancel (x (s + k + 1)) (x (s + k)) (x s), add_comm (_ * ρ)]
    exact (norm_add_le _ _).trans
      (add_le_add (hs k (by omega)) (ih fun i hi => hs i (by omega)))

/-- Smooth delayed-gradient scalar absorption lemma: when step size `a > 0` and lag `t`
satisfy `L * a + (L * a * t)² ≤ 1`, the staleness perturbation `E ≤ (L * a * t)² * H`
is absorbed by the negative quadratic descent term, preserving `F ≤ -(a / 2) * G`. -/
theorem lag_absorb {F G H E L a t : ℝ}
    (ha : 0 < a) (hh : 0 ≤ H) (hc : L * a + (L * a * t) ^ 2 ≤ 1)
    (he : E ≤ (L * a * t) ^ 2 * H)
    (hd : F ≤ -(a / 2) * G - a / 2 * (1 - L * a) * H + a / 2 * E) :
    F ≤ -(a / 2) * G := by
  have e := he.trans (mul_le_mul_of_nonneg_right
    (show (L * a * t) ^ 2 ≤ 1 - L * a by linarith) hh)
  linarith [mul_le_mul_of_nonneg_left e ha.le]

/-- Positive-mass conversion from a weighted squared-error bound `w * e² ≤ D` (`w > 0`)
to a pointwise residual norm bound `e ≤ √(D / w)`. -/
theorem mass_bound {e w D : ℝ} (hw : 0 < w) (he : w * e ^ 2 ≤ D) :
    e ≤ Real.sqrt (D / w) :=
  Real.le_sqrt_of_sq_le ((le_div_iff₀ hw).mpr (by linarith))

/-- Specialization of `Chord.V71.noisy_descent` lifting a squared gradient-error envelope
`e² ≤ E` directly into `f' - f ≤ -(a / 4) * g² + (5 * a / 2) * E`. -/
theorem polar_step {f f' g v e s L a E : ℝ} (ha : 0 < a)
    (hc : L * a ≤ 1) (hg : 0 ≤ g) (hv : 0 ≤ v) (he : e ^ 2 ≤ E)
    (h1 : g ≤ v + e) (h2 : v - e ≤ s)
    (hd : f' - f ≤ -(a * v) * s + L / 2 * (a * v) ^ 2) :
    f' - f ≤ -(a / 4) * g ^ 2 + 5 * a / 2 * E := by
  linarith [noisy_descent ha.le hc hg hv h1 h2 hd,
    mul_le_mul_of_nonneg_left he (show 0 ≤ 5 * a / 2 by positivity)]

/-- First-order stale residual drift-correction scaling. Given a quadratic Taylor remainder
`‖fresh - old - linear‖ ≤ (H / 2) * D²` and shrinkage factor `a ≥ 0`, the compensated row
has residual error at most `a * (H / 2 * D²)`. This upper bound alone does not guarantee
realized improvement over the uncompensated stale row. -/
theorem drift_correction {d : ℕ} (old fresh linear : Vec d)
    {a H D : ℝ} (ha : 0 ≤ a)
    (hr : ‖fresh - old - linear‖ ≤ H / 2 * D ^ 2) :
    ‖a • fresh - (a • old + a • linear)‖ ≤ a * (H / 2 * D ^ 2) := by
  rw [← smul_add, ← smul_sub, ← sub_sub, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg ha]
  exact mul_le_mul_of_nonneg_left hr ha

/-- Abstract `T`-step training trajectory over `h` profiled orthogonal n-gram modes
satisfying O6-compatible descent with combined stochastic noise and bounded-lag drift.
Note that `start` and `finish` bridge `F` and `prof` only at endpoints `0` and `T`
(intermediate `F t` need not equal `prof u (x t) (r t) - J`). -/
structure Run (h T : ℕ) where
  /-- Per-mode dropout and ridge parameters. -/
  u : Fin h → Mode
  /-- Mode residual coordinates across steps `0..T`. -/
  x : ℕ → Fin h → ℝ
  /-- Unmodeled contextual tail energy across steps `0..T`. -/
  r : ℕ → ℝ
  /-- Reported nonnegative excess objective sequence across steps `0..T`. -/
  F : ℕ → ℝ
  /-- Reported nonnegative progress/gradient-measure sequence across steps `0..T-1`. -/
  G : ℕ → ℝ
  /-- Reference objective offset `J` bridging `F` and `prof`. -/
  J : ℝ
  /-- Positive effective step size `a > 0`. -/
  a : ℝ
  /-- Nonnegative stochastic gradient noise envelope. -/
  noise : ℝ
  /-- Nonnegative per-step stale drift rate. -/
  rate : ℝ
  /-- Bounded asynchronous update lag in steps. -/
  lag : ℕ
  /-- Positivity of effective step size `a`. -/
  ha : 0 < a
  /-- Nonnegativity of `noise`. -/
  hn : 0 ≤ noise
  /-- Nonnegativity of `rate`. -/
  hr : 0 ≤ rate
  /-- Positivity of horizon `T`. -/
  hT : 0 < T
  /-- Nonnegativity of contextual tail energy `r t`. -/
  htail : ∀ t ≤ T, 0 ≤ r t
  /-- Nonnegativity of reported excess objective `F t`. -/
  hF : ∀ t ≤ T, 0 ≤ F t
  /-- Nonnegativity of progress measure `G t`. -/
  hG : ∀ t < T, 0 ≤ G t
  /-- Initial bridge from reported excess gap to profiled mode objective. -/
  start : F 0 + J ≤ prof u (x 0) (r 0)
  /-- Terminal bridge from profiled mode objective to reported excess gap. -/
  finish : prof u (x T) (r T) ≤ F T + J
  /-- Per-step O6-compatible noisy delayed descent inequality. -/
  step : ∀ t < T,
    F (t + 1) - F t ≤ -(a / 4) * G t + 5 * a / 2 * (noise + rate * lag) ^ 2

variable {T : ℕ}

/-- Combined squared gradient-noise plus bounded-lag staleness envelope `(noise + rate * lag)²`. -/
def err (z : Run h T) : ℝ := (z.noise + z.rate * z.lag) ^ 2

/-- Initial profiled excess gap `prof z.u (z.x 0) (z.r 0) - z.J`. -/
def initGap (z : Run h T) : ℝ := prof z.u (z.x 0) (z.r 0) - z.J

/-- Horizon-`T` PL upper-envelope expression `b + (1 - 2 * (z.a / 4) * μ)^T * (initGap z - b)`
with `b = 5 * err z / μ`. Under the hypotheses of `trained` (including `μ > 0`,
`0 ≤ 1 - 2 * (z.a / 4) * μ < 1`, and PL progress `2 * μ * z.F t ≤ z.G t`), `env z μ` bounds
`z.F T`, and `5 * err z / μ` is the limiting certificate (neither a standalone finite-horizon
bound nor an irreducible lower floor). -/
def env (z : Run h T) (μ : ℝ) : ℝ :=
  let b := 5 * err z / μ
  b + (1 - 2 * (z.a / 4) * μ) ^ T * (initGap z - b)

/-- Non-convex average and best-iterate progress certificates for a `Run`: proves both the
telescoping average and a best-iterate upper bound `initGap z / ((z.a / 4) * T) + 10 * err z`,
where `10 * err z` is the persistent noise-plus-lag ceiling term in the upper bound (not an
irreducible lower bound). -/
theorem average (z : Run h T) :
    (∑ i ∈ range T, z.G i) / (T : ℝ) ≤
      initGap z / (z.a / 4 * T) + 10 * err z ∧
    ∃ i < T, z.G i ≤ initGap z / (z.a / 4 * T) + 10 * err z := by
  have ha := z.ha
  have ht := z.hT
  have e := nonconvex_telescoping_average z.F z.G T ht (z.hF T le_rfl)
    (show 0 < z.a / 4 by positivity) z.step
  have f : z.F 0 / (z.a / 4 * T) + 5 * z.a / 2 * err z / (z.a / 4) ≤
      initGap z / (z.a / 4 * T) + 10 * err z := by
    apply add_le_add
    · exact div_le_div_of_nonneg_right
        (by unfold initGap; linarith [z.start]) (by positivity)
    · apply le_of_eq
      field_simp
      ring
  obtain ⟨i, hi, hi'⟩ := e.2.2.1
  exact ⟨e.2.1.trans f, i, hi, hi'.trans f⟩

/-- Strict-contraction PL upper envelope and terminal deployed energy bound for a `Run`:
under `μ > 0`, `0 ≤ 1 - 2 * (z.a / 4) * μ`, and PL progress `2 * μ * F t ≤ G t`, proves
strict contraction `< 1`, `F T ≤ env z μ`, and `clean z.u (z.x T) (z.r T) ≤ env z μ + z.J`. -/
theorem trained (z : Run h T) {μ : ℝ} (hm : 0 < μ)
    (hq : 0 ≤ 1 - 2 * (z.a / 4) * μ)
    (hp : ∀ t < T, 2 * μ * z.F t ≤ z.G t) :
    1 - 2 * (z.a / 4) * μ < 1 ∧ z.F T ≤ env z μ ∧
    clean z.u (z.x T) (z.r T) ≤ env z μ + z.J := by
  have ha := z.ha
  have e := pl_strict_contraction_steady_state z.F z.G T
    (show 0 < z.a / 4 by positivity) hm hq hp z.step
  have r : 5 * z.a / 2 * (z.noise + z.rate * z.lag) ^ 2 / (2 * (z.a / 4) * μ) =
      5 * err z / μ := by
    unfold err
    field_simp
    ring
  have f : z.F T ≤ env z μ := by
    apply e.2.2.1.trans
    rw [r]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left
      (sub_le_sub_right (by unfold initGap; linarith [z.start]) _)
      (pow_nonneg hq _))
  exact ⟨e.2.1, f, (deploy_le _ _ _).trans
    (z.finish.trans (add_le_add f le_rfl))⟩

/-- Composed per-layer offloading-plus-staleness residual radius converting terminal deployed
energy `env z μ + z.J` via positive calibration mass `w i > 0` plus bounded lag `z.lag * ρ i`. -/
def radius (z : Run h T) (μ : ℝ) (w ρ : ℕ → ℝ) (i : ℕ) : ℝ :=
  Real.sqrt ((env z μ + z.J) / w i) + z.lag * ρ i

/-- Master Chord v7.2 compositional theorem linking two-way zero-stall training I/O overlap,
strict-contraction PL and non-convex training bounds over profiled orthogonal n-gram modes,
positive-mass pointwise conversion, bounded asynchronous staleness, and
`Chord.V71.healed_ssd_paged_master_logits` into full `Chord.V71.logitOutcome` (conditional
on the supplied `Run`, calibration, lag, layer-recurrence, and shared fusion/head/query
witnesses). -/
theorem master {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {V dH dK dV dF r m n : ℕ} (hV : 0 < V)
    (z : Run h T) {μ : ℝ} (hμ : 0 < μ)
    (hq : 0 ≤ 1 - 2 * (z.a / 4) * μ)
    (hpl : ∀ t < T, 2 * μ * z.F t ≤ z.G t)
    (f g : ℕ → Port) (dirty : ℕ → ℕ) (limit : ℕ)
    (hio : ∀ t < T, cap (f t) ∧ cap (g t) ∧ dirty t ≤ limit)
    (w δ ρ : ℕ → ℝ) (hw : ∀ i, 0 < w i) (hr : ∀ i, 0 ≤ ρ i)
    (hcal : ∀ i, w i * (δ i) ^ 2 ≤ clean z.u (z.x T) (z.r T))
    (Y : ℕ → ℕ → Vec dH) (s k₀ : ℕ → ℕ) (hk : ∀ i, k₀ i ≤ z.lag)
    (hy : ∀ i j, j < k₀ i → ‖Y i (s i + j + 1) - Y i (s i + j)‖ ≤ ρ i)
    (depth : ℕ) (X : ℕ → ℕ → Rect m n) (step : ℕ → ℕ → ℝ)
    (e L b quant coll K : ℕ → ℝ)
    (hstep : ∀ i t, t < T → opNormRect (X i (t + 1) - X i t) ≤ step i t)
    (hL : ∀ i, 0 ≤ L i) (hK : ∀ i, 0 ≤ K i)
    (hrec : ∀ i, e (i + 1) ≤ L i * e i +
      (ssdBudget b quant coll
        (fun j => δ j + ‖Y j (s j + k₀ j) - Y j (s j)‖) i +
        K i * opNormRect (X i T - X i 0)))
    (x y : Fin dH → ℝ)
    (hx : Real.sqrt (normSq (vecSub x y)) ≤ e depth)
    {R : Finset ι} {S O D : Finset P}
    {p : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {A : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M : ℝ} (q : Fin dK → ℝ)
    (hp : PagePartition R S p ω k v)
    (ho : O ⊆ S) (hd : D ⊆ S \ O)
    (hu : 0 < u) (ht : 0 ≤ τ) (hm : 0 ≤ M)
    (hv : ∀ i ∈ R, Real.sqrt (normSq (v i)) ≤ M)
    (he : ∀ c ∈ (S \ D) \ O,
      opNormRect (pageCovRect (p c) ω k v - B c * (A c).transpose) ≤ η c)
    (Wh : Rect dF dH) (Wr : Rect dF dV) (bi : Fin dF → ℝ)
    (Wo : Rect dH dF) (W : Rect V dH) (bo : Fin V → ℝ)
    (σ : ℝ → ℝ) (c : Fin dF → ℝ) (hc : ∀ j, 0 ≤ c j)
    (hs : let a := transportBudget L
            (fun i => ssdBudget b quant coll (radius z μ w ρ) i +
              K i * ∑ t ∈ range T, step i t) (e 0) depth
          let d := mixedCost S O D p η ω k u τ M q
          let ry := secantLowRankPagedRetrieval (S \ D) O p B A ω k v u τ q
          ∀ j z, |z - fusionPreAct Wh Wr bi y ry j| ≤
            Real.sqrt (normSq (fun i => Wh j i)) * a +
            Real.sqrt (normSq (fun i => Wr j i)) * d →
            |σ z - σ (fusionPreAct Wh Wr bi y ry j)| ≤
              c j * |z - fusionPreAct Wh Wr bi y ry j|) :
    let a := transportBudget L
      (fun i => ssdBudget b quant coll (radius z μ w ρ) i +
        K i * ∑ t ∈ range T, step i t) (e 0) depth
    let d := mixedCost S O D p η ω k u τ M q
    let rx := visibleDenseRetrieval R u ω (fun i => τ * vecDot q (k i)) v
    let ry := secantLowRankPagedRetrieval (S \ D) O p B A ω k v u τ q
    (∀ t < T, fits (f t) ∧ fits (g t) ∧ dirty t ≤ limit) ∧
    1 - 2 * (z.a / 4) * μ < 1 ∧ z.F T ≤ env z μ ∧
    (∑ i ∈ range T, z.G i) / (T : ℝ) ≤
      initGap z / (z.a / 4 * T) + 10 * err z ∧
    logitOutcome hV (lmLogits W bo (fusionHidden Wh Wr bi Wo σ x rx))
      (lmLogits W bo (fusionHidden Wh Wr bi Wo σ y ry))
      (pairCost Wh Wr Wo W c a d) := by
  obtain ⟨hlt, hF, hc'⟩ := trained z hμ hq hpl
  refine ⟨fun t ht' => (two_way _ _ _ _).mpr (hio t ht'),
    hlt, hF, (average z).1, ?_⟩
  refine healed_ssd_paged_master_logits hV T depth X step e L b quant coll
    (radius z μ w ρ) K hstep hL hK ?_ x y hx q hp ho hd hu ht hm hv he
    Wh Wr bi Wo W bo σ c hc hs
  intro i
  have hn := mass_bound (hw i) ((hcal i).trans hc')
  have hs' := (stale_window (Y i) (s i) (k₀ i) (ρ i) (hy i)).trans
    (mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (hk i)) (hr i))
  apply (hrec i).trans
  unfold ssdBudget radius
  exact add_le_add le_rfl (add_le_add (add_le_add le_rfl
    (add_le_add le_rfl (add_le_add hn hs'))) le_rfl)

end

end Chord.V72
