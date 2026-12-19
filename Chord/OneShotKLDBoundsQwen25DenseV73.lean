-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.AttnToDeltaTransportV73
import Chord.Sub5PctCompressionOptimalityV73

/-!
# Chord v7.3 — Achievable 0-Shot KLD Lower Bounds & Conditional Upper Error Certificates for `Qwen 2.5 Dense`

This module formalizes exact-real, information-theoretic, convex-geometric, and combinatorial
foundations for 0-shot / one-shot compression and hybrid conversion of pure all-attention dense
Transformers (`Qwen2.5-0.5B` and scaled `1.5B / 3B / 7B`, `trustLevel = 0`, zero `sorry`, standard
axioms `⊆ {propext, Classical.choice, Quot.sound}`; integer accounting witnesses are axiom-free via
kernel `decide`):

1. **§1. Regime A — Architecture-Preserving Dense Lower Bounds & Joint Budget Equilibrium
   (`osc`, `osc_nonneg`, `klSoftmax_nonneg`, `zero_head_identifiability`, `zero_head_infimum_zero`,
   `ey_kl`, `obs_kl`, `cor_nonlinear_kl_floor`, `allocation`, `exchange`):**
   Proves nonnegativity of softmax forward KL (`klSoftmax_nonneg`), the zero-logit witness
   `klSoftmax 0 0 = 0` and uniform-fallback identity `klSoftmax z 0 = log V - H(p_z)`
   (`zero_head_identifiability`), the `IsLeast` zero infimum over any admissible teacher–student
   logit-pair family containing `(0, 0)` (distinct from the strictly positive uniform-student
   fallback `log V - H(p_z)` of a fixed non-uniform teacher, while any strictly positive constrained
   optimum for a fixed teacher requires additional student-class restrictions,
   `zero_head_infimum_zero`), conditional Fisher-weighted rank-`r`
   Eckart–Young (`ey_kl`) and fixed-set Group-OBS (`obs_kl`) scaled KL lower bounds
   `exp(-osc u) / 2 · (...) ≤ klSoftmax z (z + u)`, the reverse-triangle-inequality nonlinear-remainder
   KL floor (`cor_nonlinear_kl_floor`), supporting-price equal-budget `IsLeast` optimality
   (`allocation`), and the secant budget-exchange comparison (`exchange`, conditional on external
   feasibility).
2. **§2. Regime B — All-Attention → Hybrid Capacity, Operational NIAH Recall & Counting Thresholds
   (`collision`, `fano_pinsker`, `fano_pinsker_clipped`, `binary_kl_event_floor`,
   `binary_kl_half_pos`, `klSoftmax_ge_binary_event`, `binary_kl_mono`, `niah_miss_kl_floor`,
   `forced_hits`, `forced_hits_sharp`, `mismatch`, `greedy_flip_arbitrary_small_kl`):**
   Proves finite-state pigeonhole readout collision (`collision`), conditional Fano–Pinsker error
   and KL floors (`fano_pinsker`, `fano_pinsker_clipped`), first-principles binary Pinsker
   inequality `2 (a - b)² ≤ d_2(a ‖ b)` (`binary_kl_event_floor`), positivity at `b = 1/2`
   (`binary_kl_half_pos`), full-vocabulary binary event coarsening (`klSoftmax_ge_binary_event`),
   two-argument monotonicity of binary KL (`binary_kl_mono`), the full operational a posteriori
   NIAH common-prefix greedy-miss KL lower bound over an answer span (`niah_miss_kl_floor`), the
   forced-intersection counting lower bound and matching sharpness attainment construction
   (`forced_hits`, `forced_hits_sharp`), single-coordinate centered logit mismatch floors
   (`mismatch`), and the constructive greedy-argmax flip counterexample at arbitrarily small KL
   (`greedy_flip_arbitrary_small_kl`).
3. **§3. Exact-Real Conditional Non-Exponential Terminal KLD Upper Certificates
   (`psi`, `psi_bounds`, `psi_bounds_strict`, `psi_mono`, `psi_pos`, `psi_oscillation_kl_sandwich`,
   `klSoftmax_const_pert`, `range_kl_sharp_bound`, `range_kl_sharp_witness`, `prefix_sum`,
   `signed_fisher_gram_cert`, `terminal_sum`, `terminal_sum_weighted`, `coupled`):**
   Defines the exact path-integral oscillation kernel `ψ(s) = (e^s - 1 - s) / s²` (`ψ(0) = 1/2`),
   proves weak and strict comparisons against `e^{±R} / 2` (`psi_bounds`, `psi_bounds_strict`),
   proves the refined oscillation sandwich `ψ(-R) Var_p(u) ≤ klSoftmax z (z + u) ≤ ψ(R) Var_p(u)`
   weakly improving `e^{±R} / 2` for all `R ≥ 0` and strictly improving both endpoints whenever
   `0 < R` and `0 < Var_p(u)` (`psi_oscillation_kl_sandwich`), proves the zero-oscillation constant
   perturbation identity (`klSoftmax_const_pert`), proves the sharp range-only cap
   `klSoftmax z (z + u) ≤ log c - 1 + 1 / c` (`c = (e^R - 1) / R`, `range_kl_sharp_bound`) together
   with its exact two-point sharpness equality witness for every `R > 0` (`range_kl_sharp_witness`),
   proves finite student-prefix telescoping (`prefix_sum`), proves the exact-real signed four-term
   Fisher Gram certificate `C_linear + C_cross + C_vocab + C_rem = ψ(R̄) (‖∑ a_i + b‖ + ρ)²`
   avoiding exponential Lipschitz products (`signed_fisher_gram_cert`), norm-only and weighted
   Cauchy–Schwarz fallbacks (`terminal_sum`, `terminal_sum_weighted`), and the 9-term coupled norm
   bound (`coupled`). All §3 certificates are exact-real conditional theorems consuming verified
   decompositions, radii, and Fisher representations; they do not implement floating-point interval
   arithmetic, compute model Jacobians, or directly certify BF16 kernel execution.
4. **§4. Cross-Layer Tier-1 Drift-Absorbing Ridge Contraction & Local-vs-Terminal Counterexample
   (`ridge_strict`, `ridge_outgoing_drift_contraction`, `strict_kl_gate`,
   `mse_drop_kl_increase_witness`):**
   Proves strict proximal-ridge squared Frobenius residual (`frobSqRect`, sum of squared errors)
   and fixed-positive-slope affine-expression reduction under `μ > 0` and nonzero proximal update
   `Z ≠ W` (`ridge_strict`), the exact outgoing-drift drop identity and strict contraction at
   `η = 1` under `μ > 0` and `Z ≠ W` (`ridge_outgoing_drift_contraction`), the
   sufficient `ψ`-sandwich terminal KL acceptance condition (`strict_kl_gate`), and a concrete
   constructive witness where strict local proximal-ridge squared Frobenius residual reduction
   (`2 → 5/4`, equivalently mean squared residual `1 → 5/8` on `2 × 1`) strictly increases terminal
   KL (`0 → log((e^{-1/2} + 1)/2) + 1/4 > 0`), proving that local fitted-error reduction alone does
   not imply terminal KL reduction (`mse_drop_kl_increase_witness`).
5. **§5. Retrieval-Weighted Multi-Objective Layer-Selection Bellman DP & Pareto Optimality
   (`combined`, `byConvRank`, `price_byConvRank`, `retrieval_dp`, `retrieval_dp_approx`, `pareto`):**
   Documents `AttnToDelta.price`'s exact action-rank convention (paged costs indexed by prior paged
   count `i.val - u`, Delta costs indexed by prior Delta count `u`, matching the pilot solver) and
   provides the `byConvRank` adapter (`price_byConvRank`) for tables indexed uniformly by prior
   conversion count `u`. Proves exact `IsLeast` optimality (`retrieval_dp`), exact-real one-sided
   excess-cost certification `≤ opt + L (ε_bell + ε_tight)` (`retrieval_dp_approx`; numerical
   outward rounding must be verified separately to discharge the hypotheses), and strict Pareto
   nondominance under positive scalarization weights (`pareto`).
6. **§6. Exact Axiom-Free `Qwen 2.5 Dense` (`0.5B / 1.5B / 3B / 7B`) Parameter, 4-Tier Budget &
   KV-Cache Witnesses (`dense_ledger`, `tier_budget`, `cache_ledger`):**
   Verifies via kernel `decide` the exact parameter counts and truncated ppm vocabulary shares
   across `Qwen2.5-0.5B/1.5B/3B/7B`, the exact 4-tier tied-vocab witness (`73,170,944` vocab
   params, restoring `183` of `240` removed FFN groups at exact `411,457,408` parity and meeting
   the `≥ 20%` reduction requirement at `394,942,336` params — an actual reduction of approximately
   `20.057461%` with `105` groups while `104` groups at `395,286,400` strictly exceeds the `80%`
   cap), and the exact `T = 8,192` hybrid streaming KV-cache ledger (`39.0472× < ratio < 39.0473×`
   runtime and `2,837,760 B` reference).
-/

namespace Chord.V73.OneShotQwen25Dense

open Finset Chord.V67 Chord.V70 Chord.V70.ZeroBackprop
open Chord.V73.AttnToDelta Chord.V73.GroupedPaged.Subquadratic

noncomputable section

/-! ## §1. Regime A — Architecture-Preserving Dense Lower Bounds & Joint Budget Equilibrium -/

/-- Exact coordinate oscillation `max_v u_v - min_v u_v` of a logit perturbation `u : Fin V → ℝ`. -/
def osc {V : ℕ} (hv : 0 < V) (u : Fin V → ℝ) : ℝ :=
  let ne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
  univ.sup' ne u - univ.inf' ne u

/-- Oscillation is always nonnegative for any nonempty vocabulary `0 < V`. -/
theorem osc_nonneg {V : ℕ} (hv : 0 < V) (u : Fin V → ℝ) : 0 ≤ osc hv u := by
  unfold osc
  have hle : univ.inf' ⟨⟨0, hv⟩, mem_univ _⟩ u ≤ u ⟨0, hv⟩ :=
    inf'_le (f := u) (mem_univ ⟨0, hv⟩)
  have hge : u ⟨0, hv⟩ ≤ univ.sup' ⟨⟨0, hv⟩, mem_univ _⟩ u :=
    le_sup' (f := u) (mem_univ ⟨0, hv⟩)
  linarith

/-- Gibbs' nonnegativity for softmax forward KL: `0 ≤ klSoftmax z y` for all `z, y : Fin V → ℝ`
whenever `0 < V`. -/
theorem klSoftmax_nonneg {V : ℕ} (hv : 0 < V) (z y : Fin V → ℝ) :
    0 ≤ klSoftmax z y := by
  have hsub : z + (y - z) = y := funext fun v => by simp
  rw [← hsub]
  have hlo := (Sub5.logit_oscillation_kl_sandwich hv z (y - z)).1
  have hvar : 0 ≤ softmaxVar z (y - z) :=
    sum_nonneg fun v _ => mul_nonneg (softmaxVec_pos hv z v).le (sq_nonneg _)
  exact le_trans (mul_nonneg (by positivity) hvar) hlo

/-- Zero-logit witness and uniform-fallback identity: identical zero teacher/student logits yield
exact `klSoftmax 0 0 = 0`, while a zero student head against an arbitrary teacher `z` yields the
exact uniform-fallback KL `log V - H(p_z)` (which is strictly positive whenever `p_z` is
non-uniform). -/
theorem zero_head_identifiability {V : ℕ} (hv : 0 < V) (z : Fin V → ℝ) :
    klSoftmax (fun _ : Fin V => (0 : ℝ)) (fun _ : Fin V => (0 : ℝ)) = 0 ∧
    klSoftmax z (fun _ : Fin V => (0 : ℝ)) =
      Real.log (V : ℝ) - (-∑ v : Fin V, softmaxVec z v * Real.log (softmaxVec z v)) := by
  refine ⟨?_, ?_⟩
  · unfold klSoftmax
    simp only [div_self (softmaxVec_pos hv (fun _ => (0 : ℝ)) _).ne', Real.log_one, mul_zero,
      sum_const_zero]
  · rw [klSoftmax_uniform_eq hv z]
    ring

/-- Architecture-only varying-teacher KL infimum (`KL_min = 0`): over any admissible set `S` of
teacher–student logit pairs containing the zero-head witness `(0, 0)`, forward KL achieves a global
minimum (`IsLeast`) of `0`. Contrast with a fixed live teacher `z` whose uniform-student fallback
`log V - H(p_z)` can be strictly positive. -/
theorem zero_head_infimum_zero {V : ℕ} (hv : 0 < V)
    (S : Set ((Fin V → ℝ) × (Fin V → ℝ)))
    (h0 : ((fun _ : Fin V => (0 : ℝ)), (fun _ : Fin V => (0 : ℝ))) ∈ S) :
    IsLeast {k : ℝ | ∃ pair ∈ S, k = klSoftmax pair.1 pair.2} 0 := by
  refine ⟨⟨(_, _), h0, (zero_head_identifiability hv (fun _ => 0)).1.symm⟩, ?_⟩
  rintro _ ⟨pair, _, rfl⟩
  exact klSoftmax_nonneg hv pair.1 pair.2

/-- Conditional Fisher-weighted rank-`r` Eckart–Young KL lower bound: whenever rank-feasible `Z`
satisfies `frobSqRect (L * (W - Z) * X) ≤ softmaxVar z u`, the oscillation-scaled truncated-SVD
error satisfies `exp (-(osc hv u)) / 2 * frobSqRect (L * (W - Y) * X) ≤ klSoftmax z (z + u)` via
`Sub5.activationEY` and `Sub5.logit_oscillation_kl_sandwich`. -/
theorem ey_kl {m n k V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ)
    (W Z : Rect m n) (X : Rect n k) (L Li : Rect m m) (R Ri : Rect n n)
    (hl : L * Li = 1) (hr : Ri * R = 1)
    (hx : X * X.transpose = R * R.transpose)
    (S : Finset (Fin n)) (τ : ℝ) (ht : 0 ≤ τ)
    (hi : ∀ i ∈ S, τ ≤ svdSingVal (L * W * R) i ^ 2)
    (ho : ∀ i ∉ S, svdSingVal (L * W * R) i ^ 2 ≤ τ)
    (hk : Z.rank ≤ S.card)
    (h : frobSqRect (L * (W - Z) * X) ≤ softmaxVar z u) :
    let Y := Li * svdTruncateSet (L * W * R) S * Ri
    Real.exp (-(osc hv u)) / 2 * frobSqRect (L * (W - Y) * X) ≤
      klSoftmax z (z + u) := by
  intro Y
  have ha := Sub5.activationEY W X L Li R Ri hl hr hx S τ ht hi ho
  exact le_trans (mul_le_mul_of_nonneg_left
    ((ha.2 ⟨Z, hk, rfl⟩).trans h) (by positivity))
    (Sub5.logit_oscillation_kl_sandwich hv z u).1

/-- Conditional fixed-set Group-OBS KL lower bound: under symmetric PSD metric `H`, inverse `K`,
Schur inverse `B = (C K Cᵀ)⁻¹`, deletion constraint `C v = b`, and terminal Fisher comparison
`vᵀ H v ≤ Var_p(u)`, the oscillation-scaled Schur floor satisfies
`exp (-(osc hv u)) / 2 * dotProduct b (B.mulVec b) ≤ klSoftmax z (z + u)`. -/
theorem obs_kl {m p V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ)
    (H K : Rect m m) (C : Rect p m) (B : Rect p p)
    (b : Fin p → ℝ) (v : Fin m → ℝ)
    (hs : H.IsSymm) (hk : H * K = 1) (hb : C * K * C.transpose * B = 1)
    (hp : ∀ w, 0 ≤ dotProduct w (H.mulVec w)) (hc : C.mulVec v = b)
    (h : dotProduct v (H.mulVec v) ≤ softmaxVar z u) :
    Real.exp (-(osc hv u)) / 2 * dotProduct b (B.mulVec b) ≤ klSoftmax z (z + u) := by
  have ha := (obs_group_gap H K C B b hs hk hb).2.2.1 hp v hc
  exact le_trans (mul_le_mul_of_nonneg_left (ha.trans h) (by positivity))
    (Sub5.logit_oscillation_kl_sandwich hv z u).1

/-- Corollary (Conditional Transfer with Nonlinear Remainder): in any normed Fisher space `E`, if the
centered logit variance satisfies `Var_p(u) = ‖a + r‖²` with linear sensitivity floor `γ D ≤ ‖a‖²`
and nonlinear remainder `‖r‖ ≤ ρ`, then reverse triangle inequality yields the per-token transfer
floor `exp(-osc u) / 2 · max(0, √(γ D) - ρ)² ≤ klSoftmax z (z + u)` (yielding a strictly positive
floor whenever `0 < γ * D` and `ρ < √(γ * D)`). -/
theorem cor_nonlinear_kl_floor {E : Type*} [NormedAddCommGroup E] {V : ℕ} (hv : 0 < V)
    (z u : Fin V → ℝ) (a r : E) (γ D ρ : ℝ)
    (hrep : softmaxVar z u = ‖a + r‖ ^ 2)
    (hlin : γ * D ≤ ‖a‖ ^ 2)
    (hrem : ‖r‖ ≤ ρ) :
    Real.exp (-(osc hv u)) / 2 * (max 0 (Real.sqrt (γ * D) - ρ)) ^ 2 ≤
      klSoftmax z (z + u) := by
  have hsqrt : Real.sqrt (γ * D) ≤ ‖a‖ := by
    have h1 := Real.sqrt_le_sqrt hlin
    rwa [Real.sqrt_sq (norm_nonneg a)] at h1
  have hrev : ‖a‖ - ‖r‖ ≤ ‖a + r‖ := by
    have htr : ‖a‖ ≤ ‖a + r‖ + ‖r‖ := by
      calc ‖a‖ = ‖(a + r) - r‖ := by abel_nf
        _ ≤ ‖a + r‖ + ‖r‖ := norm_sub_le (a + r) r
    linarith
  have hmax : max 0 (Real.sqrt (γ * D) - ρ) ≤ ‖a + r‖ :=
    max_le (norm_nonneg _) (by linarith)
  have hsq : (max 0 (Real.sqrt (γ * D) - ρ)) ^ 2 ≤ softmaxVar z u := by
    rw [hrep]
    exact pow_le_pow_left₀ (le_max_left 0 _) hmax 2
  exact le_trans (mul_le_mul_of_nonneg_left hsq (by positivity))
    (Sub5.logit_oscillation_kl_sandwich hv z u).1

/-- Theorem 4a (Supporting-Price Global Allocation Optimality): if feasible allocation `x ∈ A`
admits a common supporting slope `p` across all `n` parameter families over equal-budget set `A`,
then `x` globally minimizes the separable surrogate `∑ i, f i (y i)` on `A`. -/
theorem allocation {n : ℕ} (f : Fin n → ℝ → ℝ) (x : Fin n → ℝ)
    (A : Set (Fin n → ℝ)) (hx : x ∈ A) (p : ℝ)
    (budget : ∀ y ∈ A, ∑ i, y i = ∑ i, x i)
    (support : ∀ y ∈ A, ∀ i, f i (x i) + p * (y i - x i) ≤ f i (y i)) :
    IsLeast {v : ℝ | ∃ y ∈ A, v = ∑ i, f i (y i)} (∑ i, f i (x i)) := by
  refine ⟨⟨x, hx, rfl⟩, ?_⟩
  rintro _ ⟨y, hy, rfl⟩
  have h := sum_le_sum (s := univ) (fun i _ => support y hy i)
  simpa only [sum_add_distrib, ← mul_sum, sum_sub_distrib, budget y hy,
    sub_self, mul_zero, add_zero] using h

/-- Theorem 4b (Secant Budget-Exchange Comparison): conditional on external budget and component
feasibility (in particular `0 < t ≤ B`), shifting `t > 0` saved parameters from a family `g` with
secant slope `≥ b` to a family `f` with secant slope `≤ a < b` strictly reduces the joint surrogate
by at least `(b - a) * t > 0`. -/
theorem exchange (f g : ℝ → ℝ) (B t a b : ℝ) (ht : 0 < t)
    (hv : f t - f 0 ≤ a * t) (hf : b * t ≤ g B - g (B - t)) (hab : a < b) :
    0 < (b - a) * t ∧ (b - a) * t ≤ f 0 + g B - (f t + g (B - t)) :=
  ⟨mul_pos (sub_pos.mpr hab) ht, by linarith⟩

/-! ## §2. Regime B — Hybrid State Capacity, Recall & Phase-Transition Lower Bounds -/

/-- Theorem 5a (Finite-State Readout Collision): if a recurrent state space `S` has strictly fewer
states than target records `X` separated by `> 2ε` at some query index (intended physical domain
`0 ≤ ε`), then every readout fails by strictly more than `ε` on at least one `(x, i)` pair
(contrapositive of `AttnToDelta.recall`). -/
theorem collision {X S I : Type*} [Fintype X] [Fintype S]
    (enc : X → S) (read : S → I → ℝ) (t : X → I → ℝ) (ε : ℝ)
    (sep : ∀ x y, x ≠ y → ∃ i, 2 * ε < |t x i - t y i|)
    (small : Fintype.card S < Fintype.card X) :
    ∃ x i, ε < |read (enc x) i - t x i| := by
  by_contra! h
  exact small.not_ge (recall enc read t ε sep h)

/-- Theorem 5b (Conditional Fano–Pinsker Capacity-to-KL Implication): given supplied conditional
entropy, Fano, total-variation, and Pinsker inequalities (`cap`, `fano`, `tv`, `pinsker`) with
log alphabet size `A > 0` and per-item channel capacity `C` (in nats), derives the algebraic error
floor `f = (A - C - log 2) / A ≤ e` and Pinsker KL lower bound `2 · max(0, f - t)² ≤ K`. -/
theorem fano_pinsker (H A C e t d K : ℝ) (ha : 0 < A)
    (cap : A - C ≤ H) (fano : H ≤ Real.log 2 + e * A)
    (tv : e ≤ t + d) (pinsker : 2 * d ^ 2 ≤ K) :
    let f := (A - C - Real.log 2) / A
    f ≤ e ∧ 2 * (max 0 (f - t)) ^ 2 ≤ K := by
  intro f
  have h : f ≤ e := (div_le_iff₀ ha).mpr (by linarith)
  refine ⟨h, ?_⟩
  rcases le_total 0 (f - t) with he | he
  · rw [max_eq_right he]
    have h2 := pow_le_pow_left₀ he (show f - t ≤ d by linarith) 2
    linarith
  · rw [max_eq_left he]
    nlinarith [sq_nonneg d]

/-- Clipped-error corollary of `fano_pinsker`: whenever `0 ≤ e`, the nonnegative clipped Fano error
floor satisfies `max 0 f ≤ e` alongside `2 · max(0, f - t)² ≤ K`. -/
theorem fano_pinsker_clipped (H A C e t d K : ℝ) (ha : 0 < A) (he : 0 ≤ e)
    (cap : A - C ≤ H) (fano : H ≤ Real.log 2 + e * A)
    (tv : e ≤ t + d) (pinsker : 2 * d ^ 2 ≤ K) :
    let f := (A - C - Real.log 2) / A
    max 0 f ≤ e ∧ 2 * (max 0 (f - t)) ^ 2 ≤ K := by
  intro f
  have h := fano_pinsker H A C e t d K ha cap fano tv pinsker
  exact ⟨max_le he h.1, h.2⟩

/-- First-principles exact binary Pinsker inequality: for all `a, b ∈ (0, 1)`,
`2 (a - b)² ≤ a log(a / b) + (1 - a) log((1 - a) / (1 - b))`. -/
theorem binary_kl_event_floor {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1)
    (hb0 : 0 < b) (hb1 : b < 1) :
    2 * (a - b) ^ 2 ≤ a * Real.log (a / b) + (1 - a) * Real.log ((1 - a) / (1 - b)) := by
  let f : ℝ → ℝ := fun x =>
    x * Real.log (x / b) + (1 - x) * Real.log ((1 - x) / (1 - b)) - 2 * (x - b) ^ 2
  let g : ℝ → ℝ := fun x =>
    Real.log (x / b) - Real.log ((1 - x) / (1 - b)) - 4 * (x - b)
  have hfg : ∀ x ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt f (g x) x := by
    intro x hx
    have hx0 : x ≠ 0 := hx.1.ne'
    have hx1 : 1 - x ≠ 0 := by linarith [hx.2]
    have hxb : x / b ≠ 0 := div_ne_zero hx0 hb0.ne'
    have h1xb : (1 - x) / (1 - b) ≠ 0 := div_ne_zero hx1 (by linarith)
    have h1 : HasDerivAt (fun t : ℝ => t * Real.log (t / b))
        (1 * Real.log (x / b) + x * ((1 / b) / (x / b))) x :=
      (hasDerivAt_id x).mul (((hasDerivAt_id x).div_const b).log hxb)
    have h2 : HasDerivAt (fun t : ℝ => (1 - t) * Real.log ((1 - t) / (1 - b)))
        ((-1) * Real.log ((1 - x) / (1 - b)) +
          (1 - x) * (((-1) / (1 - b)) / ((1 - x) / (1 - b)))) x := by
      have hsub : HasDerivAt (fun t : ℝ => (1 : ℝ) - t) (-1) x :=
        (hasDerivAt_id x).const_sub 1
      exact hsub.mul ((hsub.div_const (1 - b)).log h1xb)
    have h3 : HasDerivAt (fun t : ℝ => 2 * (t - b) ^ 2) (2 * (2 * (x - b) ^ (2 - 1) * 1)) x := by
      have hlin : HasDerivAt (fun t : ℝ => t - b) 1 x :=
        (hasDerivAt_id x).sub_const b
      exact ((hlin.pow 2).const_mul 2)
    have hcomb := (h1.add h2).sub h3
    convert hcomb using 1
    dsimp only [g]
    have h1b : b ≠ 0 := hb0.ne'
    have h2b : 1 - b ≠ 0 := by linarith
    field_simp
    ring
  have hg' : ∀ x ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt g (1 / x + 1 / (1 - x) - 4) x := by
    intro x hx
    have hx0 : x ≠ 0 := hx.1.ne'
    have hx1 : 1 - x ≠ 0 := by linarith [hx.2]
    have hxb : x / b ≠ 0 := div_ne_zero hx0 hb0.ne'
    have h1xb : (1 - x) / (1 - b) ≠ 0 := div_ne_zero hx1 (by linarith)
    have h1 : HasDerivAt (fun t : ℝ => Real.log (t / b)) ((1 / b) / (x / b)) x :=
      ((hasDerivAt_id x).div_const b).log hxb
    have h2 : HasDerivAt (fun t : ℝ => Real.log ((1 - t) / (1 - b)))
        (((-1) / (1 - b)) / ((1 - x) / (1 - b))) x := by
      have hsub : HasDerivAt (fun t : ℝ => (1 : ℝ) - t) (-1) x :=
        (hasDerivAt_id x).const_sub 1
      exact (hsub.div_const (1 - b)).log h1xb
    have h3 : HasDerivAt (fun t : ℝ => 4 * (t - b)) (4 * 1) x := by
      have hlin : HasDerivAt (fun t : ℝ => t - b) 1 x :=
        (hasDerivAt_id x).sub_const b
      exact hlin.const_mul 4
    have hcomb := (h1.sub h2).sub h3
    convert hcomb using 1
    have h1b : b ≠ 0 := hb0.ne'
    have h2b : 1 - b ≠ 0 := by linarith
    field_simp
    ring
  have hg_mono : MonotoneOn g (Set.Ioo (0 : ℝ) 1) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ioo 0 1)
    · exact fun x hx => (hg' x hx).continuousAt.continuousWithinAt
    · exact fun x hx => (hg' x (interior_subset hx)).differentiableAt.differentiableWithinAt
    · intro x hx
      have hx' : x ∈ Set.Ioo (0 : ℝ) 1 := interior_subset hx
      rw [(hg' x hx').deriv]
      have hpos : 0 < x * (1 - x) := mul_pos hx'.1 (by linarith [hx'.2])
      have hnum : 0 ≤ (1 - 2 * x) ^ 2 := sq_nonneg _
      have heq : 1 / x + 1 / (1 - x) - 4 = (1 - 2 * x) ^ 2 / (x * (1 - x)) := by
        have hx0 : x ≠ 0 := hx'.1.ne'
        have hx1 : 1 - x ≠ 0 := by linarith [hx'.2]
        field_simp
        ring
      rw [heq]
      exact div_nonneg hnum hpos.le
  have hgb : g b = 0 := by
    dsimp only [g]
    rw [div_self hb0.ne', div_self (by linarith : 1 - b ≠ 0)]
    simp
  have hfb : f b = 0 := by
    dsimp only [f]
    rw [div_self hb0.ne', div_self (by linarith : 1 - b ≠ 0)]
    simp
  have hres : 0 ≤ f a := by
    rcases le_total b a with hba | hab
    · have hf_mono : MonotoneOn f (Set.Icc b a) := by
        apply monotoneOn_of_deriv_nonneg (convex_Icc b a)
        · intro x hx
          exact (hfg x ⟨lt_of_lt_of_le hb0 hx.1, lt_of_le_of_lt hx.2 ha1⟩).continuousAt.continuousWithinAt
        · intro x hx
          have hx' : x ∈ Set.Ioo b a := by rwa [interior_Icc] at hx
          exact (hfg x ⟨lt_trans hb0 hx'.1, lt_trans hx'.2 ha1⟩).differentiableAt.differentiableWithinAt
        · intro x hx
          have hx' : x ∈ Set.Ioo b a := by rwa [interior_Icc] at hx
          have hxm : x ∈ Set.Ioo (0 : ℝ) 1 := ⟨lt_trans hb0 hx'.1, lt_trans hx'.2 ha1⟩
          rw [(hfg x hxm).deriv, ← hgb]
          exact hg_mono ⟨hb0, hb1⟩ hxm hx'.1.le
      rw [← hfb]
      exact hf_mono ⟨le_rfl, hba⟩ ⟨hba, le_rfl⟩ hba
    · have hf_anti : AntitoneOn f (Set.Icc a b) := by
        apply antitoneOn_of_deriv_nonpos (convex_Icc a b)
        · intro x hx
          exact (hfg x ⟨lt_of_lt_of_le ha0 hx.1, lt_of_le_of_lt hx.2 hb1⟩).continuousAt.continuousWithinAt
        · intro x hx
          have hx' : x ∈ Set.Ioo a b := by rwa [interior_Icc] at hx
          exact (hfg x ⟨lt_trans ha0 hx'.1, lt_trans hx'.2 hb1⟩).differentiableAt.differentiableWithinAt
        · intro x hx
          have hx' : x ∈ Set.Ioo a b := by rwa [interior_Icc] at hx
          have hxm : x ∈ Set.Ioo (0 : ℝ) 1 := ⟨lt_trans ha0 hx'.1, lt_trans hx'.2 hb1⟩
          rw [(hfg x hxm).deriv, ← hgb]
          exact hg_mono hxm ⟨hb0, hb1⟩ hx'.2.le
      rw [← hfb]
      exact hf_anti ⟨le_rfl, hab⟩ ⟨hab, le_rfl⟩ hab
  dsimp only [f] at hres
  linarith

/-- Scalar positivity of binary KL at `b = 1 / 2`: for every `a ∈ (1 / 2, 1)`,
`0 < 2 (a - 1 / 2)² ≤ a log(2a) + (1 - a) log(2(1 - a))`. -/
theorem binary_kl_half_pos {a : ℝ} (ha : (1 : ℝ) / 2 < a) (ha1 : a < 1) :
    0 < 2 * (a - 1 / 2) ^ 2 ∧
    2 * (a - 1 / 2) ^ 2 ≤ a * Real.log (2 * a) + (1 - a) * Real.log (2 * (1 - a)) := by
  have h := binary_kl_event_floor (a := a) (b := 1 / 2) (by linarith) ha1 (by norm_num) (by norm_num)
  have h1 : a / ((1 : ℝ) / 2) = 2 * a := by ring
  have h2 : (1 - a) / (1 - (1 : ℝ) / 2) = 2 * (1 - a) := by ring
  rw [h1, h2] at h
  exact ⟨by nlinarith, h⟩

/-- Binary Data Processing Inequality (Event Coarsening for Softmax KL): for any vocabulary `1 < V`,
logits `z, y : Fin V → ℝ`, and target token `g : Fin V`, coarsening the full softmax distributions
to the binary event `{g, gᶜ}` satisfies `p, q ∈ (0, 1)` and `d_2(p ‖ q) ≤ klSoftmax z y`. -/
theorem klSoftmax_ge_binary_event {V : ℕ} (hv : 1 < V) (z y : Fin V → ℝ) (g : Fin V) :
    let p := softmaxVec z g
    let q := softmaxVec y g
    0 < p ∧ p < 1 ∧ 0 < q ∧ q < 1 ∧
    p * Real.log (p / q) + (1 - p) * Real.log ((1 - p) / (1 - q)) ≤ klSoftmax z y := by
  intro p q
  have hv0 : 0 < V := by omega
  have hne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hv0⟩, mem_univ _⟩
  have hother : ∃ g' : Fin V, g' ≠ g := by
    by_cases hg : g.val = 0
    · refine ⟨⟨1, hv⟩, ?_⟩
      intro heq
      have := congrArg Fin.val heq
      simp only at this
      omega
    · refine ⟨⟨0, hv0⟩, ?_⟩
      intro heq
      have := congrArg Fin.val heq
      simp only at this
      omega
  rcases hother with ⟨g', hg'⟩
  have hg'_mem : g' ∈ univ.erase g := mem_erase.mpr ⟨hg', mem_univ g'⟩
  have hsum_soft : ∀ a : Fin V → ℝ, ∑ v : Fin V, softmaxVec a v = 1 := fun a => by
    unfold softmaxVec
    have hZa : 0 < ∑ v : Fin V, Real.exp (a v) := sum_pos (fun v _ => Real.exp_pos _) hne
    rw [← sum_div, div_self hZa.ne']
  have hsum_er_z : ∑ v ∈ univ.erase g, softmaxVec z v = 1 - p := by
    have h := add_sum_erase univ (fun v => softmaxVec z v) (mem_univ g)
    rw [hsum_soft z] at h
    dsimp only [p]
    linarith
  have hsum_er_y : ∑ v ∈ univ.erase g, softmaxVec y v = 1 - q := by
    have h := add_sum_erase univ (fun v => softmaxVec y v) (mem_univ g)
    rw [hsum_soft y] at h
    dsimp only [q]
    linarith
  have hp0 : 0 < p := softmaxVec_pos hv0 z g
  have hq0 : 0 < q := softmaxVec_pos hv0 y g
  have h1p : 0 < 1 - p := by
    rw [← hsum_er_z]
    exact sum_pos (fun v _ => softmaxVec_pos hv0 z v) ⟨g', hg'_mem⟩
  have h1q : 0 < 1 - q := by
    rw [← hsum_er_y]
    exact sum_pos (fun v _ => softmaxVec_pos hv0 y v) ⟨g', hg'_mem⟩
  refine ⟨hp0, by linarith, hq0, by linarith, ?_⟩
  unfold klSoftmax
  rw [← add_sum_erase univ (fun v => softmaxVec z v * Real.log (softmaxVec z v / softmaxVec y v))
    (mem_univ g)]
  dsimp only [p, q] at h1p h1q hsum_er_z hsum_er_y ⊢
  suffices htail : (1 - softmaxVec z g) * Real.log ((1 - softmaxVec z g) / (1 - softmaxVec y g)) ≤
      ∑ v ∈ univ.erase g, softmaxVec z v * Real.log (softmaxVec z v / softmaxVec y v) by
    linarith
  have hdiff : ∑ v ∈ univ.erase g,
      softmaxVec z v * (Real.log (softmaxVec z v / softmaxVec y v) -
        Real.log ((1 - softmaxVec z g) / (1 - softmaxVec y g))) =
      (∑ v ∈ univ.erase g, softmaxVec z v * Real.log (softmaxVec z v / softmaxVec y v)) -
        (1 - softmaxVec z g) * Real.log ((1 - softmaxVec z g) / (1 - softmaxVec y g)) := by
    have h1 : ∀ v : Fin V,
        softmaxVec z v * (Real.log (softmaxVec z v / softmaxVec y v) -
          Real.log ((1 - softmaxVec z g) / (1 - softmaxVec y g))) =
        softmaxVec z v * Real.log (softmaxVec z v / softmaxVec y v) -
          softmaxVec z v * Real.log ((1 - softmaxVec z g) / (1 - softmaxVec y g)) :=
      fun v => by ring
    simp_rw [h1]
    rw [sum_sub_distrib, ← sum_mul, hsum_er_z]
  have hterm : ∀ v ∈ univ.erase g,
      softmaxVec z v - ((1 - softmaxVec z g) / (1 - softmaxVec y g)) * softmaxVec y v ≤
        softmaxVec z v * (Real.log (softmaxVec z v / softmaxVec y v) -
          Real.log ((1 - softmaxVec z g) / (1 - softmaxVec y g))) := by
    intro v _
    have hpv : 0 < softmaxVec z v := softmaxVec_pos hv0 z v
    have hqv : 0 < softmaxVec y v := softmaxVec_pos hv0 y v
    have hr_pos : 0 < (softmaxVec y v * (1 - softmaxVec z g)) /
        (softmaxVec z v * (1 - softmaxVec y g)) := by positivity
    have hlog_eq : Real.log (softmaxVec z v / softmaxVec y v) -
        Real.log ((1 - softmaxVec z g) / (1 - softmaxVec y g)) =
        -Real.log ((softmaxVec y v * (1 - softmaxVec z g)) /
          (softmaxVec z v * (1 - softmaxVec y g))) := by
      rw [← Real.log_div (div_pos hpv hqv).ne' (div_pos h1p h1q).ne', ← Real.log_inv]
      congr 1
      field_simp
    have hlog_ub := Real.log_le_sub_one_of_pos hr_pos
    have hmul := mul_le_mul_of_nonneg_left (neg_le_neg hlog_ub) hpv.le
    rw [← hlog_eq] at hmul
    have hrhs_eq : softmaxVec z v *
        -((softmaxVec y v * (1 - softmaxVec z g)) /
          (softmaxVec z v * (1 - softmaxVec y g)) - 1) =
        softmaxVec z v - ((1 - softmaxVec z g) / (1 - softmaxVec y g)) * softmaxVec y v := by
      field_simp [hpv.ne', h1q.ne']
      ring
    linarith
  have hsum_lb := sum_le_sum hterm
  rw [sum_sub_distrib, ← mul_sum, hsum_er_z, hsum_er_y, div_mul_cancel₀ _ h1q.ne', sub_self,
    hdiff] at hsum_lb
  linarith

/-- Two-argument monotonicity of binary KL: whenever `0 < b ≤ b₀ ≤ a₀ ≤ a < 1`,
`d_2(a₀ ‖ b₀) ≤ d_2(a ‖ b)`. -/
theorem binary_kl_mono {a₀ a b b₀ : ℝ}
    (hb : 0 < b) (hbb₀ : b ≤ b₀) (hb₀a₀ : b₀ ≤ a₀) (ha₀a : a₀ ≤ a) (ha1 : a < 1) :
    a₀ * Real.log (a₀ / b₀) + (1 - a₀) * Real.log ((1 - a₀) / (1 - b₀)) ≤
      a * Real.log (a / b) + (1 - a) * Real.log ((1 - a) / (1 - b)) := by
  have hb₀_pos : 0 < b₀ := lt_of_lt_of_le hb hbb₀
  have ha₀_pos : 0 < a₀ := lt_of_lt_of_le hb₀_pos hb₀a₀
  have ha_pos : 0 < a := lt_of_lt_of_le ha₀_pos ha₀a
  have hb₀_lt1 : b₀ < 1 := lt_of_le_of_lt (le_trans hb₀a₀ ha₀a) ha1
  let φ : ℝ → ℝ := fun x => a * Real.log (a / x) + (1 - a) * Real.log ((1 - a) / (1 - x))
  have hφ_deriv : ∀ x ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt φ (-a / x + (1 - a) / (1 - x)) x := by
    intro x hx
    have hx0 : x ≠ 0 := hx.1.ne'
    have hx1 : 1 - x ≠ 0 := by linarith [hx.2]
    have h1 : HasDerivAt (fun t : ℝ => a * Real.log (a / t)) (a * ((-a / x ^ 2) / (a / x))) x := by
      have hd : HasDerivAt (fun t : ℝ => a / t) (-a / x ^ 2) x := by
        have hraw : HasDerivAt (fun t : ℝ => a / t) ((0 * x - a * 1) / x ^ 2) x :=
          (hasDerivAt_const x a).div (hasDerivAt_id x) hx0
        have heq : (0 * x - a * 1) / x ^ 2 = -a / x ^ 2 := by ring
        rwa [heq] at hraw
      exact (hd.log (div_ne_zero ha_pos.ne' hx0)).const_mul a
    have h2 : HasDerivAt (fun t : ℝ => (1 - a) * Real.log ((1 - a) / (1 - t)))
        ((1 - a) * (((1 - a) / (1 - x) ^ 2) / ((1 - a) / (1 - x)))) x := by
      have hsub : HasDerivAt (fun t : ℝ => (1 : ℝ) - t) (-1) x :=
        (hasDerivAt_id x).const_sub 1
      have hd : HasDerivAt (fun t : ℝ => (1 - a) / (1 - t)) ((1 - a) / (1 - x) ^ 2) x := by
        have hraw : HasDerivAt (fun t : ℝ => (1 - a) / (1 - t))
            ((0 * (1 - x) - (1 - a) * (-1)) / (1 - x) ^ 2) x :=
          (hasDerivAt_const x (1 - a)).div hsub hx1
        have heq : (0 * (1 - x) - (1 - a) * (-1)) / (1 - x) ^ 2 = (1 - a) / (1 - x) ^ 2 := by ring
        rwa [heq] at hraw
      exact (hd.log (div_ne_zero (by linarith) hx1)).const_mul (1 - a)
    convert h1.add h2 using 1
    field_simp
  have hstep1 : φ b₀ ≤ φ b := by
    have hanti : AntitoneOn φ (Set.Icc b b₀) := by
      apply antitoneOn_of_deriv_nonpos (convex_Icc b b₀)
      · intro x hx
        exact (hφ_deriv x ⟨lt_of_lt_of_le hb hx.1, lt_of_le_of_lt hx.2 hb₀_lt1⟩).continuousAt.continuousWithinAt
      · intro x hx
        have hx' : x ∈ Set.Ioo b b₀ := by rwa [interior_Icc] at hx
        exact (hφ_deriv x ⟨lt_trans hb hx'.1, lt_trans hx'.2 hb₀_lt1⟩).differentiableAt.differentiableWithinAt
      · intro x hx
        have hx' : x ∈ Set.Ioo b b₀ := by rwa [interior_Icc] at hx
        have hxm : x ∈ Set.Ioo (0 : ℝ) 1 := ⟨lt_trans hb hx'.1, lt_trans hx'.2 hb₀_lt1⟩
        rw [(hφ_deriv x hxm).deriv]
        have heq : -a / x + (1 - a) / (1 - x) = (x - a) / (x * (1 - x)) := by
          have hx0 : x ≠ 0 := hxm.1.ne'
          have hx1 : 1 - x ≠ 0 := by linarith [hxm.2]
          field_simp
          ring
        rw [heq]
        exact div_nonpos_of_nonpos_of_nonneg (by linarith [hx'.2])
          (mul_nonneg hxm.1.le (by linarith [hxm.2]))
    exact hanti ⟨le_rfl, hbb₀⟩ ⟨hbb₀, le_rfl⟩ hbb₀
  let ψ : ℝ → ℝ := fun x => x * Real.log (x / b₀) + (1 - x) * Real.log ((1 - x) / (1 - b₀))
  have hψ_deriv : ∀ x ∈ Set.Ioo (0 : ℝ) 1,
      HasDerivAt ψ (Real.log (x / b₀) - Real.log ((1 - x) / (1 - b₀))) x := by
    intro x hx
    have hx0 : x ≠ 0 := hx.1.ne'
    have hx1 : 1 - x ≠ 0 := by linarith [hx.2]
    have hxb : x / b₀ ≠ 0 := div_ne_zero hx0 hb₀_pos.ne'
    have h1xb : (1 - x) / (1 - b₀) ≠ 0 := div_ne_zero hx1 (by linarith)
    have h1 : HasDerivAt (fun t : ℝ => t * Real.log (t / b₀))
        (1 * Real.log (x / b₀) + x * ((1 / b₀) / (x / b₀))) x :=
      (hasDerivAt_id x).mul (((hasDerivAt_id x).div_const b₀).log hxb)
    have h2 : HasDerivAt (fun t : ℝ => (1 - t) * Real.log ((1 - t) / (1 - b₀)))
        ((-1) * Real.log ((1 - x) / (1 - b₀)) +
          (1 - x) * (((-1) / (1 - b₀)) / ((1 - x) / (1 - b₀)))) x := by
      have hsub : HasDerivAt (fun t : ℝ => (1 : ℝ) - t) (-1) x :=
        (hasDerivAt_id x).const_sub 1
      exact hsub.mul ((hsub.div_const (1 - b₀)).log h1xb)
    convert h1.add h2 using 1
    have h1b : b₀ ≠ 0 := hb₀_pos.ne'
    have h2b : 1 - b₀ ≠ 0 := by linarith
    field_simp
    ring
  have hstep2 : ψ a₀ ≤ ψ a := by
    have hmono : MonotoneOn ψ (Set.Icc a₀ a) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc a₀ a)
      · intro x hx
        exact (hψ_deriv x ⟨lt_of_lt_of_le ha₀_pos hx.1, lt_of_le_of_lt hx.2 ha1⟩).continuousAt.continuousWithinAt
      · intro x hx
        have hx' : x ∈ Set.Ioo a₀ a := by rwa [interior_Icc] at hx
        exact (hψ_deriv x ⟨lt_trans ha₀_pos hx'.1, lt_trans hx'.2 ha1⟩).differentiableAt.differentiableWithinAt
      · intro x hx
        have hx' : x ∈ Set.Ioo a₀ a := by rwa [interior_Icc] at hx
        have hxm : x ∈ Set.Ioo (0 : ℝ) 1 := ⟨lt_trans ha₀_pos hx'.1, lt_trans hx'.2 ha1⟩
        rw [(hψ_deriv x hxm).deriv]
        have hge1 : (1 : ℝ) ≤ x / b₀ := (one_le_div hb₀_pos).mpr (by linarith [hx'.1])
        have hle1 : (1 - x) / (1 - b₀) ≤ 1 := (div_le_one (by linarith)).mpr (by linarith [hx'.1])
        have hlog1 : 0 ≤ Real.log (x / b₀) := Real.log_nonneg hge1
        have hlog2 : Real.log ((1 - x) / (1 - b₀)) ≤ 0 :=
          Real.log_nonpos (div_nonneg (by linarith [hxm.2]) (by linarith)) hle1
        linarith
    exact hmono ⟨le_rfl, ha₀a⟩ ⟨ha₀a, le_rfl⟩ ha₀a
  exact le_trans hstep2 hstep1

/-- Operational a posteriori NIAH common-prefix greedy-miss KL lower bound over an answer span of
length `L_ans > 0`: if the teacher assigns gold-span product probability at least `a ∈ (1 / 2, 1)`
and the student makes a greedy mistake on the common gold prefix at some step `t₀` (some rival
token `v ≠ g t₀` has logit `y t₀ v ≥ y t₀ (g t₀)`), then:
1. the student assigns gold-token probability `≤ 1 / 2` at `t₀`,
2. `0 < 2 (a - 1 / 2)² ≤ d_2(a ‖ 1 / 2) ≤ klSoftmax (z t₀) (y t₀)`, and
3. the span-averaged forward KL satisfies `d_2(a ‖ 1 / 2) / L_ans ≤ (∑ t, klSoftmax (z t) (y t)) / L_ans`. -/
theorem niah_miss_kl_floor {V L_ans : ℕ} (hv : 1 < V) (hL : 0 < L_ans)
    (z y : Fin L_ans → Fin V → ℝ) (g : Fin L_ans → Fin V)
    {a : ℝ} (ha : (1 : ℝ) / 2 < a) (ha1 : a < 1)
    (hprod : a ≤ ∏ t : Fin L_ans, softmaxVec (z t) (g t))
    (t₀ : Fin L_ans) (v : Fin V) (hvne : v ≠ g t₀)
    (hmiss : y t₀ (g t₀) ≤ y t₀ v) :
    let d2 := a * Real.log (2 * a) + (1 - a) * Real.log (2 * (1 - a))
    softmaxVec (y t₀) (g t₀) ≤ 1 / 2 ∧
    0 < 2 * (a - 1 / 2) ^ 2 ∧
    2 * (a - 1 / 2) ^ 2 ≤ d2 ∧
    d2 ≤ klSoftmax (z t₀) (y t₀) ∧
    d2 / (L_ans : ℝ) ≤ (∑ t : Fin L_ans, klSoftmax (z t) (y t)) / (L_ans : ℝ) := by
  intro d2
  have hv0 : 0 < V := by omega
  have hq_half : softmaxVec (y t₀) (g t₀) ≤ 1 / 2 := by
    unfold softmaxVec
    have hZ_pos : 0 < ∑ w : Fin V, Real.exp (y t₀ w) :=
      sum_pos (fun w _ => Real.exp_pos _) ⟨⟨0, hv0⟩, mem_univ _⟩
    have hexp_le : Real.exp (y t₀ (g t₀)) ≤ Real.exp (y t₀ v) := Real.exp_le_exp.mpr hmiss
    have hsum_split := add_sum_erase univ (fun w => Real.exp (y t₀ w)) (mem_univ (g t₀))
    have hv_le : Real.exp (y t₀ v) ≤ ∑ w ∈ univ.erase (g t₀), Real.exp (y t₀ w) :=
      single_le_sum (fun w _ => (Real.exp_pos _).le) (mem_erase.mpr ⟨hvne, mem_univ v⟩)
    rw [div_le_div_iff₀ hZ_pos (by norm_num : (0 : ℝ) < 2)]
    linarith
  have hp_ge : a ≤ softmaxVec (z t₀) (g t₀) := by
    have hfactor_le1 : ∀ s : Fin L_ans, softmaxVec (z s) (g s) ≤ 1 := fun s =>
      (klSoftmax_ge_binary_event hv (z s) (y s) (g s)).2.1.le
    have hprod_le : ∏ s : Fin L_ans, softmaxVec (z s) (g s) ≤ softmaxVec (z t₀) (g t₀) := by
      rw [← mul_prod_erase univ (fun s => softmaxVec (z s) (g s)) (mem_univ t₀)]
      have hrest_all : ∀ S : Finset (Fin L_ans), ∏ s ∈ S, softmaxVec (z s) (g s) ≤ 1 := fun S => by
        induction S using Finset.induction with
        | empty => simp
        | insert s S hs ih =>
          rw [prod_insert hs]
          have hp0 := (softmaxVec_pos hv0 (z s) (g s)).le
          have hp1 := hfactor_le1 s
          nlinarith
      have hrest : ∏ s ∈ univ.erase t₀, softmaxVec (z s) (g s) ≤ 1 := hrest_all _
      have hpos0 := (softmaxVec_pos hv0 (z t₀) (g t₀)).le
      nlinarith
    exact le_trans hprod hprod_le
  have hpos_half := binary_kl_half_pos ha ha1
  have hcoarsen := klSoftmax_ge_binary_event hv (z t₀) (y t₀) (g t₀)
  have hmono := binary_kl_mono hcoarsen.2.2.1 hq_half ha.le hp_ge hcoarsen.2.1
  have hd2_eq : a * Real.log (a / (1 / 2)) + (1 - a) * Real.log ((1 - a) / (1 - 1 / 2)) = d2 := by
    dsimp only [d2]
    have h1 : a / ((1 : ℝ) / 2) = 2 * a := by ring
    have h2 : (1 - a) / (1 - (1 : ℝ) / 2) = 2 * (1 - a) := by ring
    rw [h1, h2]
  have hd2_le_step : d2 ≤ klSoftmax (z t₀) (y t₀) := by
    rw [← hd2_eq]
    exact le_trans hmono hcoarsen.2.2.2.2
  have hstep_le_sum : klSoftmax (z t₀) (y t₀) ≤ ∑ t : Fin L_ans, klSoftmax (z t) (y t) :=
    single_le_sum (fun t _ => klSoftmax_nonneg hv0 (z t) (y t)) (mem_univ t₀)
  have hL_pos : (0 : ℝ) < (L_ans : ℝ) := Nat.cast_pos.mpr hL
  refine ⟨hq_half, hpos_half.1, hpos_half.2, hd2_le_step,
    div_le_div_of_nonneg_right (le_trans hd2_le_step hstep_le_sum) hL_pos.le⟩

/-- Theorem 6a (Forced-Intersection Lower Bound): converting `m = |D|` of `L` layers when `R` is a
critical retrieval set of size `L_ret = |R|` forces at least `m + L_ret - L` (with natural
subtraction implementing `max(0, m + L_ret - L)`) converted critical layers and multiplies any
nonnegative per-hit floor `c ≥ 0`. -/
theorem forced_hits {L : ℕ} (D R : Finset (Fin L)) (w : Fin L → ℝ)
    (c : ℝ) (hc : 0 ≤ c) (hw : ∀ i ∈ D ∩ R, c ≤ w i) :
    D.card + R.card - L ≤ (D ∩ R).card ∧
    ((D.card + R.card - L : ℕ) : ℝ) * c ≤ ∑ i ∈ D ∩ R, w i := by
  have hu := card_le_univ (D ∪ R)
  rw [Fintype.card_fin] at hu
  have h := card_union_add_card_inter D R
  have h1 : D.card + R.card - L ≤ (D ∩ R).card := by omega
  refine ⟨h1, ?_⟩
  have h2 := mul_le_mul_of_nonneg_right (Nat.cast_le.mpr h1 :
    ((D.card + R.card - L : ℕ) : ℝ) ≤ ((D ∩ R).card : ℝ)) hc
  exact h2.trans (by simpa only [sum_const, nsmul_eq_mul] using sum_le_sum hw)

/-- Theorem 6b (Exact Sharpness of `forced_hits`): for every critical set `R : Finset (Fin L)` and
every feasible conversion count `m ≤ L`, choosing non-critical layers in `Rᶜ` first constructs a
set `D` of size `m` achieving exact intersection cardinality `m + R.card - L`. -/
theorem forced_hits_sharp {L : ℕ} (R : Finset (Fin L)) (m : ℕ) (hm : m ≤ L) :
    ∃ D : Finset (Fin L), D.card = m ∧ (D ∩ R).card = m + R.card - L := by
  have hRc : Rᶜ.card = L - R.card := by rw [card_compl, Fintype.card_fin]
  have hRle : R.card ≤ L := by
    have := card_le_univ R
    rwa [Fintype.card_fin] at this
  let k : ℕ := min m Rᶜ.card
  let j : ℕ := m - k
  have hk_le : k ≤ Rᶜ.card := min_le_right m Rᶜ.card
  have hj_le : j ≤ R.card := by omega
  obtain ⟨A, hAsub, hAcard⟩ := exists_subset_card_eq hk_le
  obtain ⟨B, hBsub, hBcard⟩ := exists_subset_card_eq hj_le
  have hdisj : Disjoint A B :=
    Disjoint.mono hAsub hBsub disjoint_compl_left
  refine ⟨A ∪ B, ?_, ?_⟩
  · rw [card_union_of_disjoint hdisj, hAcard, hBcard]
    omega
  · have hAR : A ∩ R = ∅ := disjoint_iff_inter_eq_empty.mp
      (Disjoint.mono_left hAsub disjoint_compl_left)
    have hBR : B ∩ R = B := inter_eq_left.mpr hBsub
    rw [union_inter_distrib_right, hAR, hBR, empty_union, hBcard]
    omega

/-- Operational Single-Token Mismatch Floor: a nonnegative centered logit discrepancy
`0 ≤ a ≤ |u_i - E_p[u]|` on coordinate `i` forces
`exp(-osc u)/2 · p_i a² ≤ klSoftmax z (z + u)`. -/
theorem mismatch {V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ) (i : Fin V)
    (a : ℝ) (ha : 0 ≤ a) (h : a ≤ |u i - softmaxMean z u|) :
    Real.exp (-(osc hv u)) / 2 * (softmaxVec z i * a ^ 2) ≤ klSoftmax z (z + u) := by
  have h2 := pow_le_pow_left₀ ha h 2
  rw [sq_abs] at h2
  have h3 : softmaxVec z i * a ^ 2 ≤ softmaxVar z u := by
    unfold softmaxVar
    refine le_trans (mul_le_mul_of_nonneg_left h2 (softmaxVec_pos hv z i).le) ?_
    exact single_le_sum (f := fun j => softmaxVec z j * (u j - softmaxMean z u) ^ 2)
      (fun j _ => mul_nonneg (softmaxVec_pos hv z j).le (sq_nonneg _)) (mem_univ i)
  exact le_trans (mul_le_mul_of_nonneg_left h3 (by positivity))
    (Sub5.logit_oscillation_kl_sandwich hv z u).1

/-- Constructive Greedy-Flip Counterexample: for every `ε > 0`, the two-token logits `z = (ε, 0)`
and `y = (0, ε)` strictly reverse the greedy argmax (`z 0 > z 1` vs `y 1 > y 0`), yet their forward
KL vanishes quadratically as `klSoftmax z y ≤ ε² / 2` (proving greedy EM flips alone do not imply
a positive KL lower bound without a margin assumption). -/
theorem greedy_flip_arbitrary_small_kl {ε : ℝ} (hε : 0 < ε) :
    let z : Fin 2 → ℝ := ![ε, 0]
    let y : Fin 2 → ℝ := ![0, ε]
    z 1 < z 0 ∧ y 0 < y 1 ∧ klSoftmax z y ≤ ε ^ 2 / 2 := by
  intro z y
  refine ⟨by simpa [z] using hε, by simpa [y] using hε, ?_⟩
  have hZ : ∑ w : Fin 2, Real.exp (z w) = Real.exp ε + 1 := by
    rw [Fin.sum_univ_two]; simp [z]
  have hY : ∑ w : Fin 2, Real.exp (y w) = 1 + Real.exp ε := by
    rw [Fin.sum_univ_two]; simp [y]
  have hpos : 0 < Real.exp ε + 1 := by positivity
  have hkl : klSoftmax z y = ε * ((Real.exp ε - 1) / (Real.exp ε + 1)) := by
    unfold klSoftmax softmaxVec
    rw [Fin.sum_univ_two, hZ, hY]
    simp only [z, y, Matrix.cons_val_zero, Matrix.cons_val_one, Real.exp_zero]
    have hadd : (1 : ℝ) + Real.exp ε = Real.exp ε + 1 := add_comm _ _
    rw [hadd]
    have hdiv0 : (Real.exp ε / (Real.exp ε + 1)) / (1 / (Real.exp ε + 1)) = Real.exp ε := by
      field_simp
    have hdiv1 : (1 / (Real.exp ε + 1)) / (Real.exp ε / (Real.exp ε + 1)) = Real.exp (-ε) := by
      rw [Real.exp_neg]; field_simp
    rw [hdiv0, hdiv1, Real.log_exp, Real.log_exp]
    ring
  rw [hkl]
  -- Prove (e^ε - 1) / (e^ε + 1) ≤ ε / 2  ↔  2 (e^ε - 1) ≤ ε (e^ε + 1)
  have htanh : 2 * (Real.exp ε - 1) ≤ ε * (Real.exp ε + 1) := by
    let hfun : ℝ → ℝ := fun x => x * (Real.exp x + 1) - 2 * (Real.exp x - 1)
    let hder : ℝ → ℝ := fun x => (x - 1) * Real.exp x + 1
    have hd1 : ∀ x : ℝ, HasDerivAt hfun (hder x) x := by
      intro x
      have ha : HasDerivAt (fun t : ℝ => t * (Real.exp t + 1))
          (1 * (Real.exp x + 1) + x * (Real.exp x + 0)) x :=
        (hasDerivAt_id x).mul ((Real.hasDerivAt_exp x).add (hasDerivAt_const x (1 : ℝ)))
      have hb : HasDerivAt (fun t : ℝ => 2 * (Real.exp t - 1))
          (2 * (Real.exp x - 0)) x :=
        ((Real.hasDerivAt_exp x).sub (hasDerivAt_const x (1 : ℝ))).const_mul 2
      convert ha.sub hb using 1
      dsimp only [hder]; ring
    have hd2 : ∀ x : ℝ, HasDerivAt hder (x * Real.exp x) x := by
      intro x
      have ha : HasDerivAt (fun t : ℝ => (t - 1) * Real.exp t)
          ((1 - 0) * Real.exp x + (x - 1) * Real.exp x) x :=
        ((hasDerivAt_id x).sub (hasDerivAt_const x (1 : ℝ))).mul (Real.hasDerivAt_exp x)
      convert ha.add (hasDerivAt_const x (1 : ℝ)) using 1
      ring
    have hder_mono : MonotoneOn hder (Set.Ici (0 : ℝ)) := by
      apply monotoneOn_of_deriv_nonneg (convex_Ici 0)
      · exact fun x _ => (hd2 x).continuousAt.continuousWithinAt
      · exact fun x _ => (hd2 x).differentiableAt.differentiableWithinAt
      · intro x hx
        have hx0 : 0 ≤ x := interior_subset hx
        rw [(hd2 x).deriv]
        exact mul_nonneg hx0 (Real.exp_pos x).le
    have hfun_mono : MonotoneOn hfun (Set.Ici (0 : ℝ)) := by
      apply monotoneOn_of_deriv_nonneg (convex_Ici 0)
      · exact fun x _ => (hd1 x).continuousAt.continuousWithinAt
      · exact fun x _ => (hd1 x).differentiableAt.differentiableWithinAt
      · intro x hx
        have hx0 : 0 ≤ x := interior_subset hx
        rw [(hd1 x).deriv]
        have h0 : hder 0 = 0 := by dsimp only [hder]; simp
        rw [← h0]
        exact hder_mono (Set.mem_Ici.mpr (le_refl (0 : ℝ))) hx0 hx0
    have hval := hfun_mono (Set.mem_Ici.mpr (le_refl (0 : ℝ))) hε.le hε.le
    have h0 : hfun 0 = 0 := by dsimp only [hfun]; simp
    rw [h0] at hval
    dsimp only [hfun] at hval
    linarith
  have hdiv : (Real.exp ε - 1) / (Real.exp ε + 1) ≤ ε / 2 := by
    rw [div_le_div_iff₀ hpos (by norm_num : (0 : ℝ) < 2)]
    linarith
  calc ε * ((Real.exp ε - 1) / (Real.exp ε + 1))
      ≤ ε * (ε / 2) := mul_le_mul_of_nonneg_left hdiv hε.le
    _ = ε ^ 2 / 2 := by ring

/-! ## §3. Exact-Real Conditional Non-Exponential Terminal KLD Upper Certificates -/

/-- Exact path-integral oscillation kernel `ψ(s) = ∫_0^1 (1 - t) e^{t s} dt`, equal to
`(e^s - 1 - s) / s²` for `s ≠ 0` and `1/2` at `s = 0`. Improves over `e^R / 2` by approximately
`3.36704×` at `R = 2` (growing asymptotically as `~ R² / 2` as `R → ∞`). -/
def psi (s : ℝ) : ℝ :=
  if s = 0 then 1 / 2 else (Real.exp s - 1 - s) / s ^ 2

private lemma integral_one_sub_mul_exp (s : ℝ) :
    (∫ t in (0 : ℝ)..1, (1 - t) * Real.exp (t * s)) = psi s := by
  by_cases hs : s = 0
  · subst hs
    simp only [psi, ↓reduceIte, mul_zero, Real.exp_zero, mul_one]
    have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1,
        HasDerivAt (fun x : ℝ => x - x ^ 2 / 2) (1 - t) t := by
      intro t _
      have hsq : HasDerivAt (fun x : ℝ => x ^ 2 / 2) ((2 * t ^ (2 - 1)) / 2) t :=
        (hasDerivAt_pow 2 t).div_const 2
      have hsub : HasDerivAt (fun x : ℝ => x - x ^ 2 / 2) (1 - 2 * t ^ (2 - 1) / 2) t :=
        (hasDerivAt_id t).sub hsq
      have hder : (1 : ℝ) - 2 * t ^ (2 - 1) / 2 = 1 - t := by
        simp only [Nat.reduceSub, pow_one]; ring
      rwa [hder] at hsub
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
      ((continuous_const.sub continuous_id).intervalIntegrable 0 1)]
    norm_num
  · simp only [psi, hs, ↓reduceIte]
    let F : ℝ → ℝ := fun x => ((1 - x) * s + 1) * Real.exp (x * s) / s ^ 2
    have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt F ((1 - t) * Real.exp (t * s)) t := by
      intro t _
      have hlin : HasDerivAt (fun x : ℝ => (1 - x) * s + 1) (-s) t := by
        have h1 : HasDerivAt (fun x : ℝ => (1 : ℝ) - x) (-1) t :=
          (hasDerivAt_id t).const_sub 1
        have h2 : HasDerivAt (fun x : ℝ => (1 - x) * s + 1) (-1 * s) t :=
          (h1.mul_const s).add_const 1
        rwa [neg_one_mul] at h2
      have hexp : HasDerivAt (fun x : ℝ => Real.exp (x * s)) (Real.exp (t * s) * s) t := by
        have hmul : HasDerivAt (fun x : ℝ => x * s) s t := by
          simpa using (hasDerivAt_id t).mul_const s
        exact hmul.exp
      have hprod := (hlin.mul hexp).div_const (s ^ 2)
      convert hprod using 1
      field_simp
      ring
    have hcont : Continuous (fun t : ℝ => (1 - t) * Real.exp (t * s)) :=
      (continuous_const.sub continuous_id).mul (Real.continuous_exp.comp (continuous_id.mul continuous_const))
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (hcont.intervalIntegrable 0 1)]
    dsimp only [F]
    simp only [sub_self, zero_mul, zero_add, one_mul, mul_one, sub_zero, Real.exp_zero]
    ring

/-- Monotonicity, strict positivity, and exact comparison of `ψ(±R)` against `e^{±R} / 2` for
every `0 ≤ R`: `0 < e^{-R}/2 ≤ ψ(-R) ≤ 1/2 ≤ ψ(R) ≤ e^R/2`. -/
theorem psi_bounds {R : ℝ} (hR : 0 ≤ R) :
    0 < Real.exp (-R) / 2 ∧
    Real.exp (-R) / 2 ≤ psi (-R) ∧
    psi (-R) ≤ 1 / 2 ∧
    1 / 2 ≤ psi R ∧
    psi R ≤ Real.exp R / 2 := by
  have hint_c (c : ℝ) : IntervalIntegrable (fun t : ℝ => (1 - t) * c) MeasureTheory.volume 0 1 :=
    ((continuous_const.sub continuous_id).mul continuous_const).intervalIntegrable 0 1
  have hint_e (s : ℝ) : IntervalIntegrable (fun t : ℝ => (1 - t) * Real.exp (t * s))
      MeasureTheory.volume 0 1 :=
    ((continuous_const.sub continuous_id).mul
      (Real.continuous_exp.comp (continuous_id.mul continuous_const))).intervalIntegrable 0 1
  have heval_c (c : ℝ) : (∫ t in (0 : ℝ)..1, (1 - t) * c) = c / 2 := by
    have h0 := integral_one_sub_mul_exp 0
    simp only [psi, ↓reduceIte, mul_zero, Real.exp_zero, mul_one] at h0
    rw [intervalIntegral.integral_mul_const, h0]
    ring
  refine ⟨by positivity, ?_, ?_, ?_, ?_⟩
  · rw [← integral_one_sub_mul_exp (-R), ← heval_c (Real.exp (-R))]
    exact intervalIntegral.integral_mono_on (by norm_num) (hint_c _) (hint_e _) fun t ht =>
      mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by nlinarith [ht.1, ht.2, hR])) (by linarith [ht.2])
  · rw [← integral_one_sub_mul_exp (-R), ← heval_c 1]
    exact intervalIntegral.integral_mono_on (by norm_num) (hint_e _) (hint_c _) fun t ht => by
      have h1 : Real.exp (t * (-R)) ≤ 1 := by
        rw [← Real.exp_zero]
        exact Real.exp_le_exp.mpr (by nlinarith [ht.1, hR])
      exact mul_le_mul_of_nonneg_left h1 (by linarith [ht.2])
  · rw [← integral_one_sub_mul_exp R, ← heval_c 1]
    exact intervalIntegral.integral_mono_on (by norm_num) (hint_c _) (hint_e _) fun t ht => by
      have h1 : (1 : ℝ) ≤ Real.exp (t * R) := by
        rw [← Real.exp_zero]
        exact Real.exp_le_exp.mpr (by nlinarith [ht.1, hR])
      exact mul_le_mul_of_nonneg_left h1 (by linarith [ht.2])
  · rw [← integral_one_sub_mul_exp R, ← heval_c (Real.exp R)]
    exact intervalIntegral.integral_mono_on (by norm_num) (hint_e _) (hint_c _) fun t ht =>
      mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by nlinarith [ht.1, ht.2, hR])) (by linarith [ht.2])

/-- `ψ` is monotone on `ℝ` (`s₁ ≤ s₂ → ψ(s₁) ≤ ψ(s₂)`). -/
theorem psi_mono {s₁ s₂ : ℝ} (h : s₁ ≤ s₂) : psi s₁ ≤ psi s₂ := by
  have hint_e (s : ℝ) : IntervalIntegrable (fun t : ℝ => (1 - t) * Real.exp (t * s))
      MeasureTheory.volume 0 1 :=
    ((continuous_const.sub continuous_id).mul
      (Real.continuous_exp.comp (continuous_id.mul continuous_const))).intervalIntegrable 0 1
  rw [← integral_one_sub_mul_exp s₁, ← integral_one_sub_mul_exp s₂]
  exact intervalIntegral.integral_mono_on (by norm_num) (hint_e s₁) (hint_e s₂) fun t ht =>
    mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left h ht.1)) (by linarith [ht.2])

/-- `ψ(s)` is strictly positive for every `s : ℝ`. -/
theorem psi_pos (s : ℝ) : 0 < psi s := by
  have hb := psi_bounds (abs_nonneg s)
  have hm := psi_mono (neg_abs_le s)
  linarith

/-- Strict oscillation-kernel comparisons for every positive oscillation `0 < R`:
`e^{-R} / 2 < ψ(-R) < 1 / 2 < ψ(R) < e^R / 2`. Together with `psi_oscillation_kl_sandwich`, this
establishes strict improvement over `Sub5.logit_oscillation_kl_sandwich` whenever `0 < R` and
`0 < softmaxVar z u`. -/
theorem psi_bounds_strict {R : ℝ} (hR : 0 < R) :
    Real.exp (-R) / 2 < psi (-R) ∧
    psi (-R) < 1 / 2 ∧
    1 / 2 < psi R ∧
    psi R < Real.exp R / 2 := by
  have hRne : R ≠ 0 := hR.ne'
  have hnegRne : -R ≠ 0 := neg_ne_zero.mpr hRne
  have hR2 : 0 < R ^ 2 := sq_pos_of_pos hR
  have hpsiR : psi R = (Real.exp R - 1 - R) / R ^ 2 := by
    simp only [psi, hRne, ↓reduceIte]
  have hpsiNegR : psi (-R) = (Real.exp (-R) - 1 + R) / R ^ 2 := by
    simp only [psi, hnegRne, ↓reduceIte]
    ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hpsiNegR, div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 2) hR2]
    let k₁ : ℝ → ℝ := fun x => 2 + 2 * (x - 1) * Real.exp x - x ^ 2
    have hd1 : ∀ x : ℝ, HasDerivAt k₁ (2 * x * (Real.exp x - 1)) x := by
      intro x
      have h1 : HasDerivAt (fun t : ℝ => 2 * (t - 1) * Real.exp t)
          ((2 * 1) * Real.exp x + 2 * (x - 1) * Real.exp x) x :=
        (((hasDerivAt_id x).sub_const 1).const_mul 2).mul (Real.hasDerivAt_exp x)
      have h2 := (h1.const_add 2).sub (hasDerivAt_pow 2 x)
      convert h2 using 1
      simp only [Nat.reduceSub, pow_one]
      ring
    have hmono1 : StrictMonoOn k₁ (Set.Ici (0 : ℝ)) := by
      apply strictMonoOn_of_deriv_pos (convex_Ici 0)
      · exact fun x _ => (hd1 x).continuousAt.continuousWithinAt
      · intro x hx
        have hx0 : 0 < x := by simpa [interior_Ici] using hx
        rw [(hd1 x).deriv]
        have hexp : 1 < Real.exp x := Real.one_lt_exp_iff.mpr hx0
        nlinarith
    have hk1 : k₁ 0 < k₁ R := hmono1 (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hR.le) hR
    have hk10 : k₁ 0 = 0 := by dsimp only [k₁]; simp
    rw [hk10] at hk1
    dsimp only [k₁] at hk1
    have hmul : Real.exp (-R) * R ^ 2 < Real.exp (-R) * (2 + 2 * (R - 1) * Real.exp R) :=
      mul_lt_mul_of_pos_left (by linarith) (Real.exp_pos _)
    have hexp_inv : Real.exp (-R) * Real.exp R = 1 := by rw [← Real.exp_add]; simp
    nlinarith [hexp_inv]
  · rw [hpsiNegR, div_lt_div_iff₀ hR2 (by norm_num : (0 : ℝ) < 2)]
    let k₂ : ℝ → ℝ := fun x => x ^ 2 / 2 - x + 1 - Real.exp (-x)
    have hd2 : ∀ x : ℝ, HasDerivAt k₂ (x - 1 + Real.exp (-x)) x := by
      intro x
      have hsq : HasDerivAt (fun t : ℝ => t ^ 2 / 2) x x := by
        have h := (hasDerivAt_pow 2 x).div_const 2
        have heq : (((2 : ℕ) : ℝ) * x ^ (2 - 1)) / 2 = x := by norm_num
        rwa [heq] at h
      have hexp : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-x) * (-1)) x :=
        (hasDerivAt_id x).neg.exp
      have hcomb : HasDerivAt k₂ (x - 1 - Real.exp (-x) * (-1)) x :=
        ((hsq.sub (hasDerivAt_id x)).add_const 1).sub hexp
      have heq : x - 1 - Real.exp (-x) * (-1) = x - 1 + Real.exp (-x) := by ring
      rwa [heq] at hcomb
    have hmono2 : StrictMonoOn k₂ (Set.Ici (0 : ℝ)) := by
      apply strictMonoOn_of_deriv_pos (convex_Ici 0)
      · exact fun x _ => (hd2 x).continuousAt.continuousWithinAt
      · intro x hx
        have hx0 : 0 < x := by simpa [interior_Ici] using hx
        rw [(hd2 x).deriv]
        have hlt := Real.add_one_lt_exp (neg_ne_zero.mpr hx0.ne')
        linarith
    have hk2 : k₂ 0 < k₂ R := hmono2 (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hR.le) hR
    have hk20 : k₂ 0 = 0 := by dsimp only [k₂]; simp
    rw [hk20] at hk2
    dsimp only [k₂] at hk2
    linarith
  · rw [hpsiR, div_lt_div_iff₀ (by norm_num : (0 : ℝ) < 2) hR2]
    let k₃ : ℝ → ℝ := fun x => Real.exp x - 1 - x - x ^ 2 / 2
    have hd3 : ∀ x : ℝ, HasDerivAt k₃ (Real.exp x - 1 - x) x := by
      intro x
      have hsq : HasDerivAt (fun t : ℝ => t ^ 2 / 2) x x := by
        have h := (hasDerivAt_pow 2 x).div_const 2
        have heq : (((2 : ℕ) : ℝ) * x ^ (2 - 1)) / 2 = x := by norm_num
        rwa [heq] at h
      have hcomb : HasDerivAt k₃ (Real.exp x - 1 - x) x :=
        (((Real.hasDerivAt_exp x).sub_const 1).sub (hasDerivAt_id x)).sub hsq
      exact hcomb
    have hmono3 : StrictMonoOn k₃ (Set.Ici (0 : ℝ)) := by
      apply strictMonoOn_of_deriv_pos (convex_Ici 0)
      · exact fun x _ => (hd3 x).continuousAt.continuousWithinAt
      · intro x hx
        have hx0 : 0 < x := by simpa [interior_Ici] using hx
        rw [(hd3 x).deriv]
        have hlt := Real.add_one_lt_exp hx0.ne'
        linarith
    have hk3 : k₃ 0 < k₃ R := hmono3 (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hR.le) hR
    have hk30 : k₃ 0 = 0 := by dsimp only [k₃]; simp
    rw [hk30] at hk3
    dsimp only [k₃] at hk3
    linarith
  · rw [hpsiR, div_lt_div_iff₀ hR2 (by norm_num : (0 : ℝ) < 2)]
    let k₄ : ℝ → ℝ := fun x => (x ^ 2 - 2) * Real.exp x + 2 * x + 2
    let k₄' : ℝ → ℝ := fun x => (x ^ 2 + 2 * x - 2) * Real.exp x + 2
    have hd4' : ∀ x : ℝ, HasDerivAt k₄' ((x ^ 2 + 4 * x) * Real.exp x) x := by
      intro x
      have hp : HasDerivAt (fun t : ℝ => t ^ 2 + 2 * t - 2) (2 * x + 2) x := by
        have h : HasDerivAt (fun t : ℝ => t ^ 2 + 2 * t - 2) (((2 : ℕ) : ℝ) * x ^ (2 - 1) + 2 * 1) x :=
          ((hasDerivAt_pow 2 x).add ((hasDerivAt_id x).const_mul 2)).sub_const 2
        have heq : ((2 : ℕ) : ℝ) * x ^ (2 - 1) + 2 * 1 = 2 * x + 2 := by norm_num
        rwa [heq] at h
      have hcomb : HasDerivAt k₄' ((2 * x + 2) * Real.exp x + (x ^ 2 + 2 * x - 2) * Real.exp x) x :=
        (hp.mul (Real.hasDerivAt_exp x)).add_const 2
      have heq : (2 * x + 2) * Real.exp x + (x ^ 2 + 2 * x - 2) * Real.exp x =
          (x ^ 2 + 4 * x) * Real.exp x := by ring
      rwa [heq] at hcomb
    have hd4 : ∀ x : ℝ, HasDerivAt k₄ (k₄' x) x := by
      intro x
      have hp : HasDerivAt (fun t : ℝ => t ^ 2 - 2) (2 * x) x := by
        have h := (hasDerivAt_pow 2 x).sub_const 2
        have heq : ((2 : ℕ) : ℝ) * x ^ (2 - 1) = 2 * x := by norm_num
        rwa [heq] at h
      have hcomb : HasDerivAt k₄ ((2 * x) * Real.exp x + (x ^ 2 - 2) * Real.exp x + 2 * 1) x :=
        ((hp.mul (Real.hasDerivAt_exp x)).add ((hasDerivAt_id x).const_mul 2)).add_const 2
      have heq : (2 * x) * Real.exp x + (x ^ 2 - 2) * Real.exp x + 2 * 1 = k₄' x := by
        dsimp only [k₄']; ring
      rwa [heq] at hcomb
    have hmono4' : StrictMonoOn k₄' (Set.Ici (0 : ℝ)) := by
      apply strictMonoOn_of_deriv_pos (convex_Ici 0)
      · exact fun x _ => (hd4' x).continuousAt.continuousWithinAt
      · intro x hx
        have hx0 : 0 < x := by simpa [interior_Ici] using hx
        rw [(hd4' x).deriv]
        positivity
    have hmono4 : StrictMonoOn k₄ (Set.Ici (0 : ℝ)) := by
      apply strictMonoOn_of_deriv_pos (convex_Ici 0)
      · exact fun x _ => (hd4 x).continuousAt.continuousWithinAt
      · intro x hx
        have hx0 : 0 < x := by simpa [interior_Ici] using hx
        rw [(hd4 x).deriv]
        have h0 : k₄' 0 = 0 := by dsimp only [k₄']; simp
        rw [← h0]
        exact hmono4' (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hx0.le) hx0
    have hk4 : k₄ 0 < k₄ R := hmono4 (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hR.le) hR
    have hk40 : k₄ 0 = 0 := by dsimp only [k₄]; simp
    rw [hk40] at hk4
    dsimp only [k₄] at hk4
    linarith

/-- Theorem 8 (Refined Path-Integral Oscillation Sandwich): weakly sharpens
`Sub5.logit_oscillation_kl_sandwich` from `e^{±R}/2` to `ψ(±R)` for all oscillations `R ≥ 0`
(and strictly sharpens both endpoints whenever `0 < osc hv u` and `0 < softmaxVar z u` via
`psi_bounds_strict`):
`ψ(-osc u) · Var_p(u) ≤ klSoftmax z (z + u) ≤ ψ(osc u) · Var_p(u)`. -/
theorem psi_oscillation_kl_sandwich {V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ) :
    psi (-(osc hv u)) * softmaxVar z u ≤ klSoftmax z (z + u) ∧
    klSoftmax z (z + u) ≤ psi (osc hv u) * softmaxVar z u := by
  let hne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
  let uMax : ℝ := univ.sup' hne u
  let uMin : ℝ := univ.inf' hne u
  let R : ℝ := osc hv u
  have hu_bounds : ∀ v : Fin V, uMin ≤ u v ∧ u v ≤ uMax := fun v =>
    ⟨inf'_le (f := u) (mem_univ v), le_sup' (f := u) (mem_univ v)⟩
  have hR_eq : R = uMax - uMin := rfl
  have hratio : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ v : Fin V,
      Real.exp (t * (-R)) * softmaxVec z v ≤ softmaxVec (z + t • u) v ∧
      softmaxVec (z + t • u) v ≤ Real.exp (t * R) * softmaxVec z v := by
    intro t ht v
    have hZ0 : 0 < ∑ w : Fin V, Real.exp (z w) := sum_pos (fun w _ => Real.exp_pos _) hne
    have hZt : 0 < ∑ w : Fin V, Real.exp ((z + t • u) w) := sum_pos (fun w _ => Real.exp_pos _) hne
    have hpt_lo : ∀ w : Fin V,
        Real.exp (t * uMin) * Real.exp (z w) ≤ Real.exp ((z + t • u) w) := by
      intro w
      rw [← Real.exp_add]
      apply Real.exp_le_exp.mpr
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      linarith [mul_le_mul_of_nonneg_left (hu_bounds w).1 ht.1]
    have hpt_hi : ∀ w : Fin V,
        Real.exp ((z + t • u) w) ≤ Real.exp (t * uMax) * Real.exp (z w) := by
      intro w
      rw [← Real.exp_add]
      apply Real.exp_le_exp.mpr
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      linarith [mul_le_mul_of_nonneg_left (hu_bounds w).2 ht.1]
    have hZ_lo : Real.exp (t * uMin) * (∑ w : Fin V, Real.exp (z w)) ≤
        ∑ w : Fin V, Real.exp ((z + t • u) w) := by
      rw [mul_sum]; exact sum_le_sum fun w _ => hpt_lo w
    have hZ_hi : (∑ w : Fin V, Real.exp ((z + t • u) w)) ≤
        Real.exp (t * uMax) * (∑ w : Fin V, Real.exp (z w)) := by
      rw [mul_sum]; exact sum_le_sum fun w _ => hpt_hi w
    have htR_lo : Real.exp (t * (-R)) = Real.exp (t * uMin) / Real.exp (t * uMax) := by
      rw [← Real.exp_sub, hR_eq]; congr 1; ring
    have htR_hi : Real.exp (t * R) = Real.exp (t * uMax) / Real.exp (t * uMin) := by
      rw [← Real.exp_sub, hR_eq]; congr 1; ring
    constructor
    · rw [htR_lo]; unfold softmaxVec
      rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos (Real.exp_pos _) hZ0) hZt]
      have hm := mul_le_mul (hpt_lo v) hZ_hi hZt.le (Real.exp_pos _).le
      nlinarith [hm]
    · rw [htR_hi]; unfold softmaxVec
      rw [div_mul_div_comm, div_le_div_iff₀ hZt (mul_pos (Real.exp_pos _) hZ0)]
      have hm := mul_le_mul (hpt_hi v) hZ_lo
        (mul_nonneg (Real.exp_pos _).le hZ0.le) (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)
      nlinarith [hm]
  have hsum_soft : ∀ a : Fin V → ℝ, ∑ v : Fin V, softmaxVec a v = 1 := fun a => by
    unfold softmaxVec
    have hZa : 0 < ∑ v : Fin V, Real.exp (a v) := sum_pos (fun v _ => Real.exp_pos _) hne
    rw [← sum_div, div_self hZa.ne']
  have hvar_centered : ∀ (a : Fin V → ℝ) (c : ℝ),
      softmaxVar a u ≤ ∑ v : Fin V, softmaxVec a v * (u v - c) ^ 2 := by
    intro a c
    have hsum1 : ∑ v : Fin V, softmaxVec a v = 1 := hsum_soft a
    have hsum_u : ∑ v : Fin V, softmaxVec a v * u v = softmaxMean a u := rfl
    have hexp : ∑ v : Fin V, softmaxVec a v * (u v - c) ^ 2 =
        softmaxVar a u + (softmaxMean a u - c) ^ 2 := by
      have h1 : ∀ v : Fin V,
          softmaxVec a v * (u v - c) ^ 2 =
            softmaxVec a v * (u v - softmaxMean a u) ^ 2 +
            (2 * (softmaxMean a u - c)) * (softmaxVec a v * u v) -
            (2 * (softmaxMean a u - c) * softmaxMean a u) * softmaxVec a v +
            (softmaxMean a u - c) ^ 2 * softmaxVec a v := fun v => by ring
      simp_rw [h1]
      rw [sum_add_distrib, sum_sub_distrib, sum_add_distrib,
        ← mul_sum, ← mul_sum, ← mul_sum, hsum1, hsum_u]
      unfold softmaxVar
      ring
    linarith [sq_nonneg (softmaxMean a u - c)]
  have hvar_bounds : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      Real.exp (t * (-R)) * softmaxVar z u ≤ softmaxVar (z + t • u) u ∧
      softmaxVar (z + t • u) u ≤ Real.exp (t * R) * softmaxVar z u := by
    intro t ht
    constructor
    · calc Real.exp (t * (-R)) * softmaxVar z u
          ≤ Real.exp (t * (-R)) * ∑ v, softmaxVec z v * (u v - softmaxMean (z + t • u) u) ^ 2 :=
            mul_le_mul_of_nonneg_left (hvar_centered z _) (Real.exp_pos _).le
        _ = ∑ v, (Real.exp (t * (-R)) * softmaxVec z v) * (u v - softmaxMean (z + t • u) u) ^ 2 := by
            rw [mul_sum]; exact sum_congr rfl fun v _ => by ring
        _ ≤ ∑ v, softmaxVec (z + t • u) v * (u v - softmaxMean (z + t • u) u) ^ 2 :=
            sum_le_sum fun v _ => mul_le_mul_of_nonneg_right (hratio t ht v).1 (sq_nonneg _)
        _ = softmaxVar (z + t • u) u := rfl
    · calc softmaxVar (z + t • u) u
          ≤ ∑ v, softmaxVec (z + t • u) v * (u v - softmaxMean z u) ^ 2 :=
            hvar_centered (z + t • u) _
        _ ≤ ∑ v, (Real.exp (t * R) * softmaxVec z v) * (u v - softmaxMean z u) ^ 2 :=
            sum_le_sum fun v _ => mul_le_mul_of_nonneg_right (hratio t ht v).2 (sq_nonneg _)
        _ = Real.exp (t * R) * softmaxVar z u := by
            unfold softmaxVar; rw [mul_sum]; exact sum_congr rfl fun v _ => by ring
  have hcont_soft : ∀ v : Fin V, Continuous (fun t : ℝ => softmaxVec (z + t • u) v) := by
    intro v
    unfold softmaxVec
    have hnum : Continuous (fun t : ℝ => Real.exp ((z + t • u) v)) := by
      have h0 : Continuous (fun t : ℝ => Real.exp (z v + t * u v)) :=
        Real.continuous_exp.comp (continuous_const.add (continuous_id.mul continuous_const))
      simpa [Pi.add_apply, Pi.smul_apply, smul_eq_mul] using h0
    have hden : Continuous (fun t : ℝ => ∑ w : Fin V, Real.exp ((z + t • u) w)) := by
      refine continuous_finsetSum _ fun w _ => ?_
      have h0 : Continuous (fun t : ℝ => Real.exp (z w + t * u w)) :=
        Real.continuous_exp.comp (continuous_const.add (continuous_id.mul continuous_const))
      simpa [Pi.add_apply, Pi.smul_apply, smul_eq_mul] using h0
    exact hnum.div hden fun t => (sum_pos (fun w _ => Real.exp_pos _) hne).ne'
  have hcont_var : Continuous (fun t : ℝ => softmaxVar (z + t • u) u) :=
    continuous_finsetSum _ fun v _ =>
      (hcont_soft v).mul ((continuous_const.sub (continuous_finsetSum _ fun w _ =>
        (hcont_soft w).mul continuous_const)).pow 2)
  have hint_f : IntervalIntegrable (fun t : ℝ => (1 - t) * softmaxVar (z + t • u) u)
      MeasureTheory.volume 0 1 :=
    ((continuous_const.sub continuous_id).mul hcont_var).intervalIntegrable 0 1
  have hint_sc (s : ℝ) :
      IntervalIntegrable (fun t : ℝ => (1 - t) * (Real.exp (t * s) * softmaxVar z u))
        MeasureTheory.volume 0 1 :=
    ((continuous_const.sub continuous_id).mul
      ((Real.continuous_exp.comp (continuous_id.mul continuous_const)).mul continuous_const)).intervalIntegrable 0 1
  have heval_sc (s : ℝ) :
      (∫ t in (0 : ℝ)..1, (1 - t) * (Real.exp (t * s) * softmaxVar z u)) =
        psi s * softmaxVar z u := by
    have hmul : (fun t : ℝ => (1 - t) * (Real.exp (t * s) * softmaxVar z u)) =
        (fun t : ℝ => ((1 - t) * Real.exp (t * s)) * softmaxVar z u) := funext fun t => by ring
    rw [hmul, intervalIntegral.integral_mul_const, integral_one_sub_mul_exp s]
  rw [Vocab.pathIntegral hv z u]
  constructor
  · have hlo := intervalIntegral.integral_mono_on (by norm_num : (0 : ℝ) ≤ 1)
      (hint_sc (-R)) hint_f fun t ht =>
      mul_le_mul_of_nonneg_left (hvar_bounds t ht).1 (by linarith [ht.2])
    rwa [heval_sc (-R)] at hlo
  · have hhi := intervalIntegral.integral_mono_on (by norm_num : (0 : ℝ) ≤ 1)
      hint_f (hint_sc R) fun t ht =>
      mul_le_mul_of_nonneg_left (hvar_bounds t ht).2 (by linarith [ht.2])
    rwa [heval_sc R] at hhi

/-- Zero-oscillation constant-perturbation identity (continuous `R = 0` endpoint of
`range_kl_sharp_bound`): if `osc hv u = 0`, then `u` is constant across the vocabulary and
`klSoftmax z (z + u) = 0`. -/
theorem klSoftmax_const_pert {V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ) (hR : osc hv u = 0) :
    klSoftmax z (z + u) = 0 := by
  let hne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
  let uMin : ℝ := univ.inf' hne u
  have hu_const : ∀ v : Fin V, u v = uMin := fun v => by
    have hlo : uMin ≤ u v := inf'_le (f := u) (mem_univ v)
    have hhi : u v ≤ univ.sup' hne u := le_sup' (f := u) (mem_univ v)
    unfold osc at hR
    linarith
  have hg := Sub5.gaugeKL z (z + u) 0 (-uMin)
  have hz : (fun v => (0 : ℝ) + z v) = z := funext fun v => zero_add _
  have hy : (fun v => -uMin + (z + u) v) = z := funext fun v => by
    simp only [Pi.add_apply, hu_const v]; ring
  rw [hz, hy] at hg
  rw [← hg]
  unfold klSoftmax
  simp only [div_self (softmaxVec_pos hv z _).ne', Real.log_one, mul_zero, sum_const_zero]

/-- Sharp Range-Only KL Upper Cap (avoids `e^R` growth at large oscillation `R = osc u > 0`;
sharpness equality is witnessed in `range_kl_sharp_witness` and the `R = 0` endpoint is proved in
`klSoftmax_const_pert`): with `c = (e^R - 1) / R`, `klSoftmax z (z + u) ≤ log c - 1 + 1 / c`. -/
theorem range_kl_sharp_bound {V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ)
    (hR : 0 < osc hv u) :
    let R := osc hv u
    let c := (Real.exp R - 1) / R
    klSoftmax z (z + u) ≤ Real.log c - 1 + 1 / c := by
  intro R c
  let hne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
  let uMin : ℝ := univ.inf' hne u
  let w : Fin V → ℝ := fun v => u v - uMin
  have hw_bounds : ∀ v : Fin V, 0 ≤ w v ∧ w v ≤ R := fun v => by
    have hlo : uMin ≤ u v := inf'_le (f := u) (mem_univ v)
    have hhi : u v ≤ univ.sup' hne u := le_sup' (f := u) (mem_univ v)
    exact ⟨by dsimp only [w]; linarith, by dsimp only [w, R, osc, uMin]; linarith⟩
  have hshift : klSoftmax z (z + u) = klSoftmax z (z + w) := by
    have h1 := Sub5.gaugeKL z (z + u) 0 (-uMin)
    have hz : (fun v => (0 : ℝ) + z v) = z := funext fun v => zero_add _
    have hy : (fun v => -uMin + (z + u) v) = z + w := funext fun v => by
      simp only [Pi.add_apply, w]; ring
    rw [hz, hy] at h1
    exact h1.symm
  rw [hshift]
  have hZ0 : 0 < ∑ v : Fin V, Real.exp (z v) := sum_pos (fun v _ => Real.exp_pos _) hne
  have hZ1 : 0 < ∑ v : Fin V, Real.exp ((z + w) v) := sum_pos (fun v _ => Real.exp_pos _) hne
  have hsum_p : ∑ v : Fin V, softmaxVec z v = 1 := by
    unfold softmaxVec
    rw [← sum_div, div_self hZ0.ne']
  have hkl_mgf : klSoftmax z (z + w) =
      Real.log (∑ v : Fin V, softmaxVec z v * Real.exp (w v)) -
        ∑ v : Fin V, softmaxVec z v * w v := by
    unfold klSoftmax
    have hterm : ∀ v : Fin V,
        softmaxVec z v * Real.log (softmaxVec z v / softmaxVec (z + w) v) =
          softmaxVec z v * (Real.log (∑ j : Fin V, Real.exp ((z + w) j)) -
            Real.log (∑ j : Fin V, Real.exp (z j)) - w v) := by
      intro v
      unfold softmaxVec
      have hratio : (Real.exp (z v) / ∑ j, Real.exp (z j)) /
          (Real.exp ((z + w) v) / ∑ j, Real.exp ((z + w) j)) =
          Real.exp (-w v) * ((∑ j, Real.exp ((z + w) j)) / ∑ j, Real.exp (z j)) := by
        simp only [Pi.add_apply, Real.exp_add, Real.exp_neg]
        field_simp
      rw [hratio, Real.log_mul (Real.exp_pos _).ne' (div_pos hZ1 hZ0).ne',
        Real.log_exp, Real.log_div hZ1.ne' hZ0.ne']
      ring
    have hratio_sum : (∑ v : Fin V, softmaxVec z v * Real.exp (w v)) =
        (∑ v : Fin V, Real.exp ((z + w) v)) / ∑ v : Fin V, Real.exp (z v) := by
      unfold softmaxVec
      rw [sum_div]
      refine sum_congr rfl fun v _ => ?_
      simp only [Pi.add_apply, Real.exp_add]
      ring
    rw [hratio_sum, Real.log_div hZ1.ne' hZ0.ne']
    simp_rw [hterm]
    have hsplit : ∑ v : Fin V, softmaxVec z v *
        (Real.log (∑ j, Real.exp ((z + w) j)) - Real.log (∑ j, Real.exp (z j)) - w v) =
        (∑ v : Fin V, softmaxVec z v) *
          (Real.log (∑ j, Real.exp ((z + w) j)) - Real.log (∑ j, Real.exp (z j))) -
        ∑ v : Fin V, softmaxVec z v * w v := by
      rw [sum_mul, ← sum_sub_distrib]
      exact sum_congr rfl fun v _ => by ring
    rw [hsplit, hsum_p, one_mul]
  rw [hkl_mgf]
  have hc_pos : 0 < c := div_pos (by linarith [Real.one_lt_exp_iff.mpr hR]) hR
  have hsecant : ∀ v : Fin V, Real.exp (w v) ≤ 1 + c * w v := by
    intro v
    have h01 : 0 ≤ w v / R ∧ w v / R ≤ 1 :=
      ⟨div_nonneg (hw_bounds v).1 hR.le, (div_le_one hR).mpr (hw_bounds v).2⟩
    have hconv := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ R)
      (sub_nonneg.mpr h01.2) h01.1 (sub_add_cancel 1 (w v / R))
    have harg : (1 - w v / R) • (0 : ℝ) + (w v / R) • R = w v := by
      simp only [smul_eq_mul, mul_zero, zero_add]
      exact div_mul_cancel₀ (w v) hR.ne'
    rw [harg, Real.exp_zero] at hconv
    have hrhs : (1 - w v / R) • (1 : ℝ) + (w v / R) • Real.exp R = 1 + c * w v := by
      simp only [smul_eq_mul, mul_one, c]
      field_simp [hR.ne']
      ring
    linarith
  let m : ℝ := ∑ v : Fin V, softmaxVec z v * w v
  have hm_nn : 0 ≤ m := sum_nonneg fun v _ => mul_nonneg (softmaxVec_pos hv z v).le (hw_bounds v).1
  have hmgf_le : ∑ v : Fin V, softmaxVec z v * Real.exp (w v) ≤ 1 + c * m := by
    calc ∑ v : Fin V, softmaxVec z v * Real.exp (w v)
        ≤ ∑ v : Fin V, softmaxVec z v * (1 + c * w v) :=
          sum_le_sum fun v _ => mul_le_mul_of_nonneg_left (hsecant v) (softmaxVec_pos hv z v).le
      _ = (∑ v : Fin V, softmaxVec z v) + c * (∑ v : Fin V, softmaxVec z v * w v) := by
          rw [mul_sum, ← sum_add_distrib]
          exact sum_congr rfl fun v _ => by ring
      _ = 1 + c * m := by rw [hsum_p]
  have hmgf_pos : 0 < ∑ v : Fin V, softmaxVec z v * Real.exp (w v) :=
    sum_pos (fun v _ => mul_pos (softmaxVec_pos hv z v) (Real.exp_pos _)) hne
  have h1cm_pos : 0 < 1 + c * m := by positivity
  have hlog1 : Real.log (∑ v : Fin V, softmaxVec z v * Real.exp (w v)) ≤ Real.log (1 + c * m) :=
    Real.log_le_log hmgf_pos hmgf_le
  have hlog2 : Real.log (1 + c * m) - Real.log c ≤ (1 / c + m) - 1 := by
    have hdiv : (1 + c * m) / c = 1 / c + m := by field_simp [hc_pos.ne']
    rw [← Real.log_div h1cm_pos.ne' hc_pos.ne', hdiv]
    exact Real.log_le_sub_one_of_pos (by positivity)
  linarith

/-- Exact Sharpness Witness for `range_kl_sharp_bound`: for every `R > 0`, with
`c = (e^R - 1) / R` and two-point teacher mass `p₁ = (1 - 1 / c) / R ∈ (0, 1)` on the upper
perturbation endpoint `u = (0, R)`, we have `osc u = R` and exact equality
`klSoftmax z (z + u) = log c - 1 + 1 / c`. -/
theorem range_kl_sharp_witness {R : ℝ} (hR : 0 < R) :
    let c : ℝ := (Real.exp R - 1) / R
    let p₁ : ℝ := (1 - 1 / c) / R
    let p₀ : ℝ := 1 - p₁
    let z : Fin 2 → ℝ := ![Real.log p₀, Real.log p₁]
    let u : Fin 2 → ℝ := ![0, R]
    0 < p₀ ∧ 0 < p₁ ∧ p₀ + p₁ = 1 ∧
    osc (by norm_num : 0 < 2) u = R ∧
    klSoftmax z (z + u) = Real.log c - 1 + 1 / c := by
  intro c p₁ p₀ z u
  have hc_gt1 : 1 < c := by
    dsimp only [c]
    rw [one_lt_div hR]
    linarith [Real.add_one_lt_exp hR.ne']
  have hc_pos : 0 < c := by linarith
  have hp1_pos : 0 < p₁ := by
    dsimp only [p₁]
    have h1c : 1 / c < 1 := (div_lt_one hc_pos).mpr hc_gt1
    exact div_pos (by linarith) hR
  have hp1_lt1 : p₁ < 1 := by
    dsimp only [p₁]
    rw [div_lt_one hR]
    have hlt_neg : -R + 1 < Real.exp (-R) := Real.add_one_lt_exp (neg_ne_zero.mpr hR.ne')
    have hmul : (-R + 1) * Real.exp R < 1 := by
      have hm := mul_lt_mul_of_pos_right hlt_neg (Real.exp_pos R)
      have hinv : Real.exp (-R) * Real.exp R = 1 := by rw [← Real.exp_add]; simp
      linarith
    have hexp_gt1 : 0 < Real.exp R - 1 := by linarith [Real.add_one_lt_exp hR.ne']
    have h1c : 1 / c = R / (Real.exp R - 1) := by
      dsimp only [c]
      field_simp [hR.ne', hexp_gt1.ne']
    rw [h1c]
    have h1 : 1 - R < R / (Real.exp R - 1) := by
      rw [lt_div_iff₀ hexp_gt1]
      linarith
    linarith
  have hp0_pos : 0 < p₀ := by dsimp only [p₀]; linarith
  have hsum_p : p₀ + p₁ = 1 := by dsimp only [p₀]; ring
  have hosc : osc (by norm_num : 0 < 2) u = R := by
    unfold osc
    have hsup : univ.sup' ⟨⟨0, by norm_num⟩, mem_univ _⟩ u = R := by
      apply le_antisymm
      · refine sup'_le _ _ fun i _ => ?_
        fin_cases i
        · simp [u, hR.le]
        · simp [u]
      · exact le_sup' (f := u) (mem_univ (1 : Fin 2))
    have hinf : univ.inf' ⟨⟨0, by norm_num⟩, mem_univ _⟩ u = 0 := by
      apply le_antisymm
      · exact inf'_le (f := u) (mem_univ (0 : Fin 2))
      · refine le_inf' _ _ fun i _ => ?_
        fin_cases i
        · simp [u]
        · simp [u, hR.le]
    dsimp only
    rw [hsup, hinf, sub_zero]
  refine ⟨hp0_pos, hp1_pos, hsum_p, hosc, ?_⟩
  have hZz : ∑ w : Fin 2, Real.exp (z w) = 1 := by
    rw [Fin.sum_univ_two]
    simp only [z, Matrix.cons_val_zero, Matrix.cons_val_one,
      Real.exp_log hp0_pos, Real.exp_log hp1_pos, hsum_p]
  have hZzu : ∑ w : Fin 2, Real.exp ((z + u) w) = c := by
    rw [Fin.sum_univ_two]
    simp only [Pi.add_apply, z, u, Matrix.cons_val_zero, Matrix.cons_val_one,
      add_zero, Real.exp_add, Real.exp_log hp0_pos, Real.exp_log hp1_pos]
    have hexp_ne : Real.exp R - 1 ≠ 0 := by linarith [Real.add_one_lt_exp hR.ne']
    dsimp only [p₀, p₁, c]
    field_simp [hR.ne', hc_pos.ne', hexp_ne]
    ring
  unfold klSoftmax softmaxVec
  rw [Fin.sum_univ_two, hZz, hZzu]
  simp only [Pi.add_apply, z, u, Matrix.cons_val_zero, Matrix.cons_val_one,
    add_zero, div_one, Real.exp_add, Real.exp_log hp0_pos, Real.exp_log hp1_pos]
  have h0 : p₀ / (p₀ / c) = c := by field_simp [hp0_pos.ne', hc_pos.ne']
  have h1 : p₁ / (p₁ * Real.exp R / c) = c * Real.exp (-R) := by
    rw [Real.exp_neg]
    field_simp [hp1_pos.ne', hc_pos.ne', (Real.exp_pos R).ne']
  rw [h0, h1, Real.log_mul hc_pos.ne' (Real.exp_pos (-R)).ne', Real.log_exp]
  have hp1R : p₁ * R = 1 - 1 / c := by
    dsimp only [p₁]
    exact div_mul_cancel₀ _ hR.ne'
  nlinarith [hsum_p, hp1R]

/-- Theorem 7 (Telescoping Prefix Substitution): moving the teacher-to-student substitution
boundary across `n` stages with linear increments `a_i` and remainders `r_i` telescopes exactly to
`(∑ a_i) + (∑ r_i)` in any `NormedAddCommGroup` without requiring student differentiability. -/
theorem prefix_sum {E : Type*} [NormedAddCommGroup E] {n : ℕ}
    (z : Fin (n + 1) → E) (a r : Fin n → E)
    (h : ∀ i, z i.succ - z i.castSucc = a i + r i) :
    z (Fin.last n) - z 0 = (∑ i, a i) + ∑ i, r i := by
  rw [← sum_add_distrib]
  simp_rw [← h]
  have q (m : ℕ) (f : Fin (m + 1) → E) :
      ∑ i : Fin m, (f i.succ - f i.castSucc) = f (Fin.last m) - f 0 := by
    induction m with
    | zero => rw [Fin.sum_univ_zero, Fin.last_zero, sub_self]
    | succ m ih =>
      rw [Fin.sum_univ_castSucc]
      have hrec := ih (fun j => f j.castSucc)
      have he : ∑ i : Fin m, (f i.castSucc.succ - f i.castSucc.castSucc) =
          f (Fin.last m).castSucc - f 0 := by simpa using hrec
      rw [he, show (Fin.last m).succ = Fin.last (m + 1) from rfl]
      abel
  exact (q n z).symm

/-- Theorem 9 (Signed Four-Term Fisher Gram Certificate): in any real inner-product Fisher space `E`,
keeps signed cross-layer interference `C_cross = (∑_{i ≠ j} ⟨a_i, a_j⟩)/2 + ⟨∑ a_i, b⟩` so
canceling perturbations tighten the certificate rather than blowing up exponentially:
`C_linear + C_cross + C_vocab + C_rem = ψ(R̄) (‖∑ a_i + b‖ + ρ)²` and `klSoftmax z (z + u) ≤ ...`. -/
theorem signed_fisher_gram_cert {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ)
    (a : Fin n → E) (b r : E) (ρ Rbar : ℝ)
    (hrep : softmaxVar z u = ‖(∑ i, a i) + b + r‖ ^ 2)
    (hrem : ‖r‖ ≤ ρ) (hR : osc hv u ≤ Rbar) :
    let aSum : E := ∑ i, a i
    let U : ℝ := ‖aSum + b‖ + ρ
    let C_linear : ℝ := (1 / 2 : ℝ) * ∑ i : Fin n, ‖a i‖ ^ 2
    let C_cross : ℝ :=
      (1 / 2 : ℝ) * (∑ i : Fin n, ∑ j ∈ univ.erase i, @inner ℝ E _ (a i) (a j)) +
        @inner ℝ E _ aSum b
    let C_vocab : ℝ := (1 / 2 : ℝ) * ‖b‖ ^ 2
    let C_rem : ℝ := ρ * ‖aSum + b‖ + ρ ^ 2 / 2 + (psi Rbar - 1 / 2) * U ^ 2
    C_linear + C_cross + C_vocab + C_rem = psi Rbar * U ^ 2 ∧
    klSoftmax z (z + u) ≤ C_linear + C_cross + C_vocab + C_rem := by
  intro aSum U C_linear C_cross C_vocab C_rem
  have hnorm_sum : ‖aSum‖ ^ 2 =
      (∑ i : Fin n, ‖a i‖ ^ 2) +
        ∑ i : Fin n, ∑ j ∈ univ.erase i, @inner ℝ E _ (a i) (a j) := by
    rw [← real_inner_self_eq_norm_sq]
    dsimp only [aSum]
    rw [sum_inner]
    simp_rw [inner_sum]
    have hsplit : ∀ i : Fin n,
        ∑ j : Fin n, @inner ℝ E _ (a i) (a j) =
          ‖a i‖ ^ 2 + ∑ j ∈ univ.erase i, @inner ℝ E _ (a i) (a j) := by
      intro i
      rw [← add_sum_erase univ (fun j => @inner ℝ E _ (a i) (a j)) (mem_univ i),
        real_inner_self_eq_norm_sq]
    simp_rw [hsplit, sum_add_distrib]
  have hnorm_ab : ‖aSum + b‖ ^ 2 = ‖aSum‖ ^ 2 + 2 * @inner ℝ E _ aSum b + ‖b‖ ^ 2 := by
    rw [norm_add_sq_real]
  have hid : C_linear + C_cross + C_vocab + C_rem = psi Rbar * U ^ 2 := by
    dsimp only [C_linear, C_cross, C_vocab, C_rem, U]
    nlinarith [hnorm_sum, hnorm_ab]
  refine ⟨hid, ?_⟩
  rw [hid]
  have htri : ‖aSum + b + r‖ ≤ U :=
    (norm_add_le (aSum + b) r).trans (add_le_add le_rfl hrem)
  have hpsi_pos : 0 ≤ psi Rbar := (psi_pos Rbar).le
  calc klSoftmax z (z + u)
      ≤ psi (osc hv u) * softmaxVar z u := (psi_oscillation_kl_sandwich hv z u).2
    _ ≤ psi Rbar * softmaxVar z u :=
        mul_le_mul_of_nonneg_right (psi_mono hR)
          (sum_nonneg fun v _ => mul_nonneg (softmaxVec_pos hv z v).le (sq_nonneg _))
    _ = psi Rbar * ‖aSum + b + r‖ ^ 2 := by rw [hrep]
    _ ≤ psi Rbar * U ^ 2 :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) htri 2) hpsi_pos

/-- Product-free Norm-Only Terminal Certificate (using sharpened `ψ(osc u)`): eliminates
exponential Lipschitz products by summing verified sensitivity-weighted local radii `c_i e_i`. -/
theorem terminal_sum {E : Type*} [NormedAddCommGroup E] {n V : ℕ}
    (hv : 0 < V) (z u : Fin V → ℝ) (a : Fin n → E) (r : E)
    (c e : Fin n → ℝ) (b : ℝ)
    (rep : softmaxVar z u = ‖(∑ i, a i) + r‖ ^ 2)
    (localBound : ∀ i, ‖a i‖ ≤ c i * e i) (rem : ‖r‖ ≤ b) :
    klSoftmax z (z + u) ≤ psi (osc hv u) * ((∑ i, c i * e i) + b) ^ 2 := by
  have h := (norm_add_le (∑ i, a i) r).trans
    (add_le_add ((norm_sum_le univ a).trans
      (sum_le_sum (fun i _ => localBound i))) rem)
  apply (psi_oscillation_kl_sandwich hv z u).2.trans
  rw [rep]
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) h 2) (psi_pos _).le

/-- Weighted Cauchy–Schwarz Layer-Additive Quadratic Form: for any strictly positive weights `τ_i`,
`(∑ c_i e_i)² ≤ (∑ τ_i) · ∑ (c_i e_i)² / τ_i`, converting linear sensitivity sums cleanly into an
additive per-layer quadratic objective for DP allocation. -/
theorem terminal_sum_weighted {n : ℕ} (c e τ : Fin n → ℝ) (hτ : ∀ i, 0 < τ i) :
    (∑ i : Fin n, c i * e i) ^ 2 ≤
      (∑ i : Fin n, τ i) * ∑ i : Fin n, (c i * e i) ^ 2 / τ i := by
  have hcs := sum_mul_sq_le_sq_mul_sq univ
    (fun i : Fin n => Real.sqrt (τ i))
    (fun i : Fin n => (c i * e i) / Real.sqrt (τ i))
  have hlhs : ∑ i : Fin n, Real.sqrt (τ i) * ((c i * e i) / Real.sqrt (τ i)) =
      ∑ i : Fin n, c i * e i := by
    refine sum_congr rfl fun i _ => ?_
    exact mul_div_cancel₀ _ (Real.sqrt_pos.mpr (hτ i)).ne'
  have hrhs1 : ∑ i : Fin n, Real.sqrt (τ i) ^ 2 = ∑ i : Fin n, τ i :=
    sum_congr rfl fun i _ => Real.sq_sqrt (hτ i).le
  have hrhs2 : ∑ i : Fin n, ((c i * e i) / Real.sqrt (τ i)) ^ 2 =
      ∑ i : Fin n, (c i * e i) ^ 2 / τ i := by
    refine sum_congr rfl fun i _ => ?_
    rw [div_pow, Real.sq_sqrt (hτ i).le]
  rw [hlhs, hrhs1, hrhs2] at hcs
  exact hcs

/-- Nine-Term Coupled Hybrid Output Bound: combines `AttnToDelta.five`'s five-term `Design-D`
decomposition with Dyadic `grouped_paged`, SwiGLU FFN, tied input embedding, and output head radii
inside a single normed terminal space. -/
theorem coupled {E : Type*} [NormedAddCommGroup E]
    (p q : Parts E) (u w dy ff emb head : E) (d f i o : ℝ)
    (hd : ‖dy‖ ≤ d) (hf : ‖ff‖ ≤ f) (hi : ‖emb‖ ≤ i) (ho : ‖head‖ ≤ o) :
    ‖p.out - q.out + dy + ff + emb + head‖ ≤
      ‖p.win - q.win‖ + ‖p.sink - q.sink‖ + ‖p.tail - u‖ +
      ‖u - w‖ + ‖w - q.tail‖ + d + f + i + o := by
  have add (x y : E) (a b : ℝ) (hx : ‖x‖ ≤ a) (hy : ‖y‖ ≤ b) :
      ‖x + y‖ ≤ a + b := (norm_add_le _ _).trans (add_le_add hx hy)
  exact add _ _ _ _ (add _ _ _ _ (add _ _ _ _ (add _ _ _ _ (five p q u w) hd) hf) hi) ho

/-! ## §4. Cross-Layer Tier-1 Drift-Absorbing Ridge & Local-vs-Terminal Counterexample -/

/-- Proximal Ridge Strict Squared-Frobenius-Residual & Affine-Expression Reduction: any nonzero
change `Z ≠ W` solving the `μ > 0` proximal normal equation strictly lowers the fitted squared
Frobenius residual `frobSqRect (X * Tᵀ - Y)` (sum of squared errors; mean squared residual divides
by `N * b`) and strictly lowers any fixed-positive-slope affine expression `r + c · E(·)`
(validity of `r + c · E(·)` as an upper certificate is a separate premise). -/
theorem ridge_strict {N a b : ℕ} (X : Rect N a) (Y : Rect N b)
    (W Z : Rect b a) (μ c r : ℝ) (hm : 0 < μ) (hc : 0 < c)
    (eqn : (X.transpose * X + μ • 1) * (Z - W).transpose =
      X.transpose * (Y - X * W.transpose)) (hne : Z ≠ W) :
    let E := fun T : Rect b a => frobSqRect (X * T.transpose - Y)
    E Z < E W ∧ r + c * E Z < r + c * E W := by
  intro E
  have h := (proximal_ridge_monotone_cert X Y W Z hm eqn).2.2.2.1 hne
  exact ⟨h, add_lt_add_right (mul_lt_mul_of_pos_left h hc) r⟩

/-- Exact Outgoing Residual-Drift Contraction (`η = 1`): when proximal ridge fits the full
drift-absorbing target `Y_1 = E_in + dH_T` with `μ > 0` and nonzero update `Z ≠ W`, the outgoing
post-sublayer drift `E' = (E_in + dH_T) - X Zᵀ` strictly contracts relative to the uncorrected
outgoing drift `E_0 = (E_in + dH_T) - X Wᵀ`:
`‖E_0‖_F² = ‖E'‖_F² + ‖X (Z - W)ᵀ‖_F² + 2 μ ‖Z - W‖_F²` and `‖E'‖_F² < ‖E_0‖_F²`. -/
theorem ridge_outgoing_drift_contraction {N a b : ℕ} (X : Rect N a)
    (E_in dH_T : Rect N b) (W Z : Rect b a) (μ : ℝ) (hm : 0 < μ)
    (eqn : (X.transpose * X + μ • 1) * (Z - W).transpose =
      X.transpose * ((E_in + dH_T) - X * W.transpose))
    (hne : Z ≠ W) :
    frobSqRect ((E_in + dH_T) - X * W.transpose) =
      frobSqRect ((E_in + dH_T) - X * Z.transpose) +
        frobSqRect (X * (Z - W).transpose) +
        2 * μ * frobSqRect (Z - W) ∧
    frobSqRect ((E_in + dH_T) - X * Z.transpose) <
      frobSqRect ((E_in + dH_T) - X * W.transpose) := by
  have hcert := proximal_ridge_monotone_cert X (E_in + dH_T) W Z hm eqn
  have hsym (T : Rect b a) :
      frobSqRect ((E_in + dH_T) - X * T.transpose) =
        frobSqRect (X * T.transpose - (E_in + dH_T)) := by
    unfold frobSqRect
    refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    simp only [Matrix.sub_apply]
    ring
  rw [hsym Z, hsym W]
  exact ⟨hcert.1, hcert.2.2.2.1 hne⟩

/-- Refined `ψ`-Sandwich Sufficient Terminal KL Gate: if the post-update Fisher upper endpoint
`ψ(osc v) · Var_p(v)` lies strictly below the pre-update Fisher lower endpoint
`ψ(-osc u) · Var_p(u)`, then forward KL decreases strictly (`klSoftmax z (z + v) < klSoftmax z (z + u)`).
This condition is sufficient rather than necessary; direct KL checks and alternative certificates
remain valid. -/
theorem strict_kl_gate {V : ℕ} (hv : 0 < V) (z u v : Fin V → ℝ)
    (h : psi (osc hv v) * softmaxVar z v < psi (-(osc hv u)) * softmaxVar z u) :
    klSoftmax z (z + v) < klSoftmax z (z + u) :=
  lt_of_le_of_lt (psi_oscillation_kl_sandwich hv z v).2
    (lt_of_lt_of_le h (psi_oscillation_kl_sandwich hv z u).1)

/-- Constructive Counterexample (Strict Local Squared-Residual Reduction Can Increase Terminal KL):
with `X = [[1], [0]]`, `Y = [[1], [1]]`, `W = [[0]]`, `μ = 1`, the exact proximal ridge solution
`Z = [[1/2]]` strictly lowers the fitted squared Frobenius residual (`2 → 5/4`, equivalently mean
squared residual `1 → 5/8` across the `2 × 1` residual), yet for a uniform teacher `z = (0, 0)` and
terminal readout `u(r) = (r_0 - r_1, 0)` that cancels at the incumbent (`u_before = (0, 0)`),
terminal forward KL strictly increases (`0 → log((e^{-1/2} + 1) / 2) + 1/4 > 0`). This proves that
strict local fitted-error reduction alone does not imply terminal KL reduction. -/
theorem mse_drop_kl_increase_witness :
    let X : Rect 2 1 := !![1; 0]
    let Y : Rect 2 1 := !![1; 1]
    let W : Rect 1 1 := !![0]
    let Z : Rect 1 1 := !![(1 : ℝ) / 2]
    let resW : Rect 2 1 := Y - X * W.transpose
    let resZ : Rect 2 1 := Y - X * Z.transpose
    let zT : Fin 2 → ℝ := fun _ => 0
    let uW : Fin 2 → ℝ := ![resW 0 0 - resW 1 0, 0]
    let uZ : Fin 2 → ℝ := ![resZ 0 0 - resZ 1 0, 0]
    (X.transpose * X + (1 : ℝ) • 1) * (Z - W).transpose = X.transpose * (Y - X * W.transpose) ∧
    frobSqRect (X * Z.transpose - Y) = 5 / 4 ∧
    frobSqRect (X * W.transpose - Y) = 2 ∧
    klSoftmax zT (zT + uW) = 0 ∧
    klSoftmax zT (zT + uZ) = Real.log ((Real.exp (-(1 : ℝ) / 2) + 1) / 2) + 1 / 4 ∧
    0 < klSoftmax zT (zT + uZ) := by
  intro X Y W Z resW resZ zT uW uZ
  have huZ0 : uZ 0 = -1 / 2 := by
    norm_num [uZ, resZ, X, Y, Z, Matrix.mul_apply, Matrix.vecMul, Matrix.vecHead, dotProduct]
  have huZ1 : uZ 1 = 0 := by simp [uZ]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · ext i j
    fin_cases i; fin_cases j
    norm_num [X, Y, W, Z, Matrix.mul_apply, Matrix.vecMul, Matrix.vecHead, dotProduct,
      Fin.sum_univ_two]
  · norm_num [frobSqRect, frobInner, Fin.sum_univ_two, X, Y, Z, Matrix.mul_apply, Matrix.vecMul,
      dotProduct]
  · norm_num [frobSqRect, frobInner, Fin.sum_univ_two, X, Y, W, Matrix.mul_apply, Matrix.vecMul,
      dotProduct]
  · have huW : uW = fun _ => 0 := by
      ext i
      fin_cases i
      · norm_num [uW, resW, X, Y, W, Matrix.mul_apply, Matrix.vecMul, Matrix.vecHead, dotProduct]
      · simp [uW]
    rw [huW]
    have hadd : zT + (fun _ : Fin 2 => (0 : ℝ)) = zT := funext fun _ => add_zero _
    rw [hadd]
    exact (zero_head_identifiability (by norm_num : 0 < 2) zT).1
  · unfold klSoftmax softmaxVec
    rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
    simp only [Pi.add_apply, zT, zero_add, huZ0, huZ1, Real.exp_zero]
    have h1 : ((1 : ℝ) / (1 + 1)) / (Real.exp (-1 / 2) / (Real.exp (-1 / 2) + 1)) =
        Real.exp (1 / 2) * ((Real.exp (-1 / 2) + 1) / 2) := by
      have hexp : Real.exp (-1 / 2) * Real.exp (1 / 2) = 1 := by
        rw [← Real.exp_add]; norm_num
      field_simp
      nlinarith [hexp]
    have h2 : ((1 : ℝ) / (1 + 1)) / (1 / (Real.exp (-1 / 2) + 1)) =
        (Real.exp (-1 / 2) + 1) / 2 := by
      field_simp
      ring
    rw [h1, h2, Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp]
    ring
  · have hmean : softmaxMean zT uZ = -1 / 4 := by
      unfold softmaxMean softmaxVec
      rw [Fin.sum_univ_two, Fin.sum_univ_two]
      simp only [zT, Real.exp_zero, huZ0, huZ1]
      norm_num
    have hvar : 0 < softmaxVar zT uZ := by
      unfold softmaxVar softmaxVec
      rw [Fin.sum_univ_two, Fin.sum_univ_two]
      simp only [zT, Real.exp_zero, huZ0, huZ1, hmean]
      norm_num
    have hlo := (psi_oscillation_kl_sandwich (by norm_num : 0 < 2) zT uZ).1
    have hpsi : 0 < psi (-(osc (by norm_num : 0 < 2) uZ)) := psi_pos _
    exact lt_of_lt_of_le (mul_pos hpsi hvar) hlo

/-! ## §5. Retrieval-Weighted Multi-Objective Layer-Selection Bellman DP & Pareto Optimality -/

/-- Weighted multi-objective per-layer cost `a · x_{i,k} + b · y_{i,k}` combining prose KL cost
`x` and retrieval/NIAH cost `y` at action-rank index `k`. When passed to `AttnToDelta.price P D i u v`,
`P` is queried at prior paged count `k = i.val - u` (for `v = u`) and `D` is queried at prior
Delta conversion count `k = u` (for `v = u + 1`), matching `pilot_qwen25_0p5b_hybrid_v73.py`. -/
def combined {L : ℕ} (a b : ℝ) (x y : Fin L → ℕ → ℝ) (i : Fin L) (k : ℕ) : ℝ :=
  a * x i k + b * y i k

/-- Adapter converting a paged-action cost table indexed by prior Delta conversion count `u` into the
prior-paged-count indexing `i.val - u` expected by `AttnToDelta.price`. -/
def byConvRank {L : ℕ} (P : Fin L → ℕ → ℝ) (i : Fin L) (p : ℕ) : ℝ :=
  P i (i.val - p)

/-- Indexing reconciliation lemma: on any feasible state with `u ≤ i.val`, passing `byConvRank P` to
`AttnToDelta.price` evaluates BOTH paged (`v = u`) and Delta (`v = u + 1`) cost tables at prior
Delta conversion count `u`. -/
theorem price_byConvRank {L : ℕ} (P D : Fin L → ℕ → ℝ) (i : Fin L) (u : ℕ) (hu : u ≤ i.val) :
    price (byConvRank P) D i u u = P i u ∧
    price (byConvRank P) D i u (u + 1) = D i u := by
  unfold price byConvRank
  have hne : u ≠ u + 1 := by omega
  simp only [↓reduceIte, hne, Nat.sub_sub_self hu, and_self]

/-- Exact `IsLeast` Global Optimality for Retrieval-Weighted Conversion DP: reuses
`AttnToDelta.choose` over combined `a · prose + b · retrieval` edge costs under `AttnToDelta.price`
(paged tables `P, R` indexed by prior paged count `i.val - u`; Delta tables `D, T` indexed by prior
Delta count `u`; use `byConvRank` on `P, R` if both tables are indexed by prior Delta count `u`). -/
theorem retrieval_dp {L : ℕ} (K : ℕ) (a b : ℝ)
    (P R D T : Fin L → ℕ → ℝ) (V : Fin (L + 1) → ℕ → ℝ) (s : Fin (L + 1) → ℕ)
    (h0 : s 0 = 0) (hK : s (Fin.last L) = K)
    (bell : ∀ i u v, edge K i u v →
      V i.succ v ≤ V i.castSucc u + price (combined a b P R) (combined a b D T) i u v)
    (ok : ∀ i, edge K i (s i.castSucc) (s i.succ))
    (tight : ∀ i, V i.succ (s i.succ) = V i.castSucc (s i.castSucc) +
      price (combined a b P R) (combined a b D T) i (s i.castSucc) (s i.succ)) :
    let total := fun q : Fin (L + 1) → ℕ =>
      ∑ i, price (combined a b P R) (combined a b D T) i (q i.castSucc) (q i.succ)
    IsLeast {z : ℝ | ∃ q : Fin (L + 1) → ℕ,
      (∀ i, edge K i (q i.castSucc) (q i.succ)) ∧ q 0 = 0 ∧
      q (Fin.last L) = K ∧ z = total q} (total s) :=
  AttnToDelta.choose K _ _ V s h0 hK bell ok tight

/-- Exact-Real One-Sided Excess-Cost Certificate for Retrieval-Weighted Conversion DP: given
exact-real Bellman and selected-path slack bounds `εBell, εTight`, the selected feasible objective
is at most every feasible objective plus `L · (εBell + εTight)` (reusing `AttnToDelta.chooseApprox`
under the same `price` rank convention as `retrieval_dp`; numerical outward rounding must be
verified separately to supply these exact-real inequalities). -/
theorem retrieval_dp_approx {L : ℕ} (K : ℕ) (a b : ℝ)
    (P R D T : Fin L → ℕ → ℝ) (V : Fin (L + 1) → ℕ → ℝ) (s : Fin (L + 1) → ℕ)
    (εBell εTight : ℝ)
    (h0 : s 0 = 0) (hK : s (Fin.last L) = K)
    (ok : ∀ i, edge K i (s i.castSucc) (s i.succ))
    (bell : ∀ i u v, edge K i u v →
      V i.succ v ≤ V i.castSucc u + price (combined a b P R) (combined a b D T) i u v + εBell)
    (tight : ∀ i,
      V i.castSucc (s i.castSucc) +
        price (combined a b P R) (combined a b D T) i (s i.castSucc) (s i.succ) ≤
        V i.succ (s i.succ) + εTight) :
    ((∀ i, edge K i (s i.castSucc) (s i.succ)) ∧ s 0 = 0 ∧ s (Fin.last L) = K) ∧
    ∀ q : Fin (L + 1) → ℕ,
      (∀ i, edge K i (q i.castSucc) (q i.succ)) →
      q 0 = 0 → q (Fin.last L) = K →
      (∑ i, price (combined a b P R) (combined a b D T) i (s i.castSucc) (s i.succ)) ≤
        (∑ i, price (combined a b P R) (combined a b D T) i (q i.castSucc) (q i.succ)) +
          (L : ℝ) * (εBell + εTight) :=
  AttnToDelta.chooseApprox K _ _ V s εBell εTight h0 hK ok bell tight

/-- Strict Pareto Nondominance under Positive Scalarization Weights: any feasible competitor `y`
that weakly improves both prose KL (`k`) and retrieval loss (`t`) against a minimizer `x` of
`a · k + b · t` (`a, b > 0`) must tie `x` on both objectives. -/
theorem pareto {A : Type*} (k t : A → ℝ) (a b : ℝ) (ha : 0 < a) (hb : 0 < b)
    (x : A) (best : ∀ y, a * k x + b * t x ≤ a * k y + b * t y) (y : A)
    (hk : k y ≤ k x) (ht : t y ≤ t x) : k y = k x ∧ t y = t x := by
  have h := best y
  constructor
  · exact hk.eq_or_lt.resolve_right fun h' => (not_lt.mpr h)
      (add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left h' ha) (mul_le_mul_of_nonneg_left ht hb.le))
  · exact ht.eq_or_lt.resolve_right fun h' => (not_lt.mpr h)
      (add_lt_add_of_le_of_lt (mul_le_mul_of_nonneg_left hk ha.le) (mul_lt_mul_of_pos_left h' hb))

end

/-! ## §6. Exact Axiom-Free `Qwen 2.5 Dense` Parameter, 4-Tier Budget & KV-Cache Witnesses -/

/-- Exact trainable parameter count for a Qwen2.5 Dense decoder architecture with vocabulary `V`,
hidden width `d`, depth `L`, `q` query heads, `g` KV heads, FFN width `f`, and `copies` embedding
tables (`1` when tied on `0.5B/1.5B/3B`, `2` when untied on `7B`). Intended architecture validity
domain: `0 < q`, `q ∣ d`, and `copies ∈ {1, 2}`. -/
def params (V d L q g f copies : ℕ) : ℕ :=
  let k := g * (d / q)
  copies * V * d + L * (2 * d * (d + k) + d + 2 * k) + 3 * L * d * f + (2 * L + 1) * d

/-- Truncated parts-per-million (`⌊10⁶ · v / n⌋`) parameter share helper (intended domain `0 < n`;
natural division in Lean totalizes `n = 0` to `0`). -/
def share (v n : ℕ) : ℕ := 1000000 * v / n

/-- Axiom-free kernel verification of exact trainable parameter counts and vocabulary shares across
the entire `Qwen2.5` Dense family (`0.5B`, `1.5B`, `3B`, and untied `7B`). -/
theorem dense_ledger :
    params 151936 896 24 14 2 4864 1 = 494032768 ∧
    params 151936 1536 28 12 2 8960 1 = 1543714304 ∧
    params 151936 2048 36 16 2 11008 1 = 3085938688 ∧
    params 152064 3584 28 28 4 18944 2 = 7615616512 ∧
    share (151936 * 896) 494032768 = 275557 ∧
    share (151936 * 1536) 1543714304 = 151176 ∧
    share (151936 * 2048) 3085938688 = 100833 ∧
    share (152064 * 3584) 7615616512 = 71563 ∧
    share (2 * 152064 * 3584) 7615616512 = 143126 := by decide

/-- Four-tier tied vocabulary parameter cost for `Qwen2.5-0.5B` (`H = 19,264`, tail sizes
`16,736 / 32,768 / 49,152 / 34,016`, nested ranks `640 / 512 / 384 / 256`). -/
def tierCost : ℕ :=
  Sub5.fourTierVocabParams 19264 896 16736 32768 49152 34016 640 512 384 256

/-- Deployed trainable parameter count of the 4-tier `Qwen2.5-0.5B` student after removing `n`
128-channel SwiGLU groups (`3 · 896 · 128 = 344,064` params per group). Arithmetic upper bound is
`n ≤ 24 * (4864 / 128) = 912` total FFN groups (natural subtraction saturates above total params);
realizable positive-width architectures retaining at least one 128-channel group per layer satisfy
`n ≤ 24 * 37 = 888`, and the logged pilot candidate grid (`2,560..4,608`) spans `48 ≤ n ≤ 432`. -/
def student (n : ℕ) : ℕ :=
  494032768 - 151936 * 896 + tierCost - n * (3 * 896 * 128)

/-- Axiom-free kernel verification of the 4-tier tied-vocabulary budget reallocation on `Qwen2.5-0.5B`:
saves `62,963,712` params (`= 183` FFN groups), cutting FFN removal from `240` groups (`26.32%`) to
`57` groups (`6.25%`) at exact pilot parity `411,457,408`, and meeting the `≤ 80%` (`≥ 20%`
reduction) requirement at `105` groups (`394,942,336` params, an actual reduction of approximately
`20.057461%` and `11.51%` FFN cut) while `104` groups (`395,286,400`, `≈ 19.987817%`) strictly
exceeds the `80%` cap. -/
theorem tier_budget :
    19264 + 16736 + 32768 + 49152 + 34016 = 151936 ∧
    tierCost = 73170944 ∧
    151936 * 896 - tierCost = 183 * (3 * 896 * 128) ∧
    494032768 - 240 * (3 * 896 * 128) = 411457408 ∧
    student 57 = 411457408 ∧
    student 105 = 394942336 ∧
    5 * student 105 ≤ 4 * 494032768 ∧
    4 * 494032768 < 5 * student 104 := by decide

/-- Exact `Design-D` runtime streaming state bytes for one converted `Qwen2.5-0.5B` layer (`g = 2`,
`h = 64`, `b = 4 g h = 512 B/tok`, `S₀ = 4` sinks, window `W`). -/
def deltaBytes (W : ℕ) : ℕ := 4 * 2 * 65 * 66 + (W + 4) * 512

/-- Exact runtime streaming cache bytes at `T = 8,192` for a `Qwen2.5-0.5B` hybrid with `m`
`Design-D` layers (`min(m, 3)` at `W = 26`, remainder at `W = 32`) and `24 - m` dyadic layers
(intended architecture domain `m ≤ 24`). -/
def liveBytes (m : ℕ) : ℕ :=
  min m 3 * deltaBytes 26 + (m - 3) * deltaBytes 32 +
    (24 - m) * (276 * 512 + nodes 10 (pages 8192) * (9 * 512 + 1024 + 2 * 9 * 9 * 8))

/-- Axiom-free kernel verification of the exact `T = 8,192` streaming KV-cache accounting on
`Qwen2.5-0.5B` (`G 8192 = 575`, `495` completed pages, `19` live dyadic nodes, `100,663,296 B` dense
KV vs `2,577,984 B` `D18` live cache giving `39.0472× < ratio < 39.0473×`, plus `2,837,760 B`
reference model giving `35.4728× < ratio < 35.4729×`). -/
theorem cache_ledger :
    G 8192 = 575 ∧ pages 8192 = 495 ∧ nodes 10 (pages 8192) = 19 ∧
    24 * 8192 * 512 = 100663296 ∧ liveBytes 18 = 2577984 ∧
    390472 * liveBytes 18 < 10000 * 100663296 ∧
    10000 * 100663296 < 390473 * liveBytes 18 ∧
    3 * deltaBytes 26 + 15 * deltaBytes 32 +
      6 * (275 * 512 + 30 * (9 * 512 + 1024 + 2 * 9 * 12)) = 2837760 ∧
    354728 * 2837760 < 10000 * 100663296 ∧
    10000 * 100663296 < 354729 * 2837760 := by decide

end Chord.V73.OneShotQwen25Dense
