-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.SubquadraticGroupedPagedV73
import Chord.DeepSeekAndHealingBoundsV71
import Chord.ZeroBackpropAlignmentV70

/-!
# Chord v7.3 — Pure All-Attention to Hybrid (`GatedDeltaNet` + Dyadic `grouped_paged`) Transport

This module formalizes the exact-real mathematical foundations for compiling a pure all-attention
Transformer (e.g., `Qwen2.5-0.5B`) into a Chord v7.3 hybrid (`GatedDeltaNet` + subquadratic dyadic
`grouped_paged` attention) at zero gradient steps (`trustLevel = 0`, zero `sorry`, standard axioms
only):

1. **Five-Term Softmax-to-Delta Decomposition & Retrieval Floor (`five`, `softDelta`, `recall`):**
   Splits the discrepancy between exact causal softmax attention (`mix s v`) and a local-window +
   document-sink + remote-Delta hybrid into five explicit error terms (`E_local + E_sink + E_tail +
   E_kernel + E_overwrite`), and proves the finite-state pigeonhole cardinality lower bound
   (`Fintype.card X ≤ Fintype.card S`) separating high-capacity retrieval layers from smooth
   exponential-decay layers.
2. **Closed-Unit-Ball Householder Delta Stability & Rescaled Overwrite Algebra
   (`normalizedKey_normSq_le_one`, `householder_ball_contraction`, `householder_ball_perturb_bound`,
   `ballStep`, `stable`, `deltaStep_rescaled_key_cancel`, `valueLinear_delta`,
   `deltaRun_overwrite_decompose`, `deltaRun_noOverwrite_orthogonal`, `deltaMoment_noOverwrite`,
   `deltaRun_constant_value_factor`, `deltaRun_constant_value_readout`):**
   Proves `‖k / √(‖k‖² + ε)‖² ≤ 1` (`< 1` for `ε > 0`), strengthens `Chord.HouseholderDelta` from
   the unit sphere `‖k‖² = 1` to the closed unit ball `‖k‖² ≤ 1` (contraction + perturbation bound
   `‖(I - β u uᵀ) x - x‖² ≤ min(4, (β ‖u‖²)²) ‖x‖²`), proves uniform BIBO stability
   `frobSq ≤ 3V / (1 - r²)` with `resonanceAmp < 3`, proves exact key-normalization scale
   cancellation in the rescaled state `B = S / β`, exact `V`-linearity of `deltaRun`, exact
   algebraic separation of linear write moments from cumulative Householder overwrites (with exact
   no-overwrite unnormalized moment recovery), and exact constant-value row proportionality and
   readout invariance under arbitrary Householder overwrites.
3. **Exponential-Decay Moment Scans & Second-Order Exponential-Tilt Softmax Certificates
   (`momentScan_exact`, `ageMomentScan_exact`, `expTilt_factorization`, `expTilt_affine_exact`,
   `decay_calibration_convex`, `tilt_logmass_bounds`, `tilt_mean_remainder`,
   `tilt_remote_output_cert`):**
   Proves exact closed-form unrolling of both zeroth (`U_n`) and first age-weighted (`J_n`)
   geometric moment scans, exact exponential-tilt factorization of remote softmax and zero-error
   recovery in the affine-in-age regime, global convexity and moment-matching stationarity of lag
   decay calibration, exact log-mass bounds `0 ≤ log Z_R - (log C + E_p[x]) ≤ ω² / 8`, exact
   normed-space mean remainder `‖r_R - r_lin‖ ≤ M ω² / 4`, and the full remote fusion error
   certificate `0 ≤ ρ - ρ_lin ≤ ω² / 32` and `‖y - y_lin‖ ≤ M ω² / 16 + ρ_lin M ω² / 4`.
4. **Exact & Outward-Rounded Bellman Layer Selection, Pareto Frontier & Conditional Hybrid
   Dominance (`choose`, `chooseApprox`, `frontier`, `conditional_hybrid_strict`):**
   Proves exact `IsLeast` global optimality for `K`-of-`L` layer conversion via `width_bellman`,
   quantitative outward-rounded Bellman slack certification `≤ opt + L (ε_bell + ε_tight)`,
   monotone Pareto resource frontiers, and strict conditional dominance of a mixed hybrid over both
   homogeneous all-Delta and all-paged baselines.
5. **End-to-End Logit/KL/Top-1, `O6` Healing & Dyadic `grouped_paged` Bridge
   (`logits`, `heal`, `plan`):**
   Composes unrolled Lipschitz transport drift into KL and top-1 preservation, pairs `O6` operator
   displacement lower bounds with noisy PL steady-state contraction envelopes, and bridges retained
   retrieval layers into `Chord.V73.GroupedPaged.Subquadratic`.
-/

namespace Chord.V73.AttnToDelta
open Chord Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V71
noncomputable section

/-! ## §1. Five-Term Softmax-to-Delta Decomposition & Retrieval Floor -/

/-- Three-way additive decomposition of a hybrid attention layer output into local window (`win`),
protected document sinks (`sink`), and remote tail (`tail`). -/
structure Parts (E : Type*) where
  /-- Exact local sliding-window contribution. -/
  win : E
  /-- Exact leading document-sink contribution. -/
  sink : E
  /-- Remote tail contribution (dense, dyadic, or recurrent DeltaNet). -/
  tail : E

/-- Combined layer output `win + sink + tail` of a three-part decomposition. -/
def Parts.out {E : Type*} [Add E] (p : Parts E) :=
  p.win + p.sink + p.tail

/-- Abstract five-term triangle inequality splitting `‖p.out - q.out‖` across local window,
sinks, and three intermediate remote-tail approximations (`u`, `w`). -/
theorem five {E : Type*} [NormedAddCommGroup E]
    (p q : Parts E) (u w : E) :
    ‖p.out - q.out‖ ≤ ‖p.win - q.win‖ + ‖p.sink - q.sink‖ +
      ‖p.tail - u‖ + ‖u - w‖ + ‖w - q.tail‖ := by
  have add (x y z : E) (b : ℝ) (h : ‖x‖ ≤ b) :
      ‖x + (y - z)‖ ≤ b + ‖y - z‖ :=
    (norm_add_le _ _).trans (add_le_add h le_rfl)
  unfold Parts.out
  rw [show p.win + p.sink + p.tail - (q.win + q.sink + q.tail) =
    p.win - q.win + (p.sink - q.sink) + (p.tail - u) +
      (u - w) + (w - q.tail) by abel]
  exact add _ _ _ _ (add _ _ _ _ (add _ _ _ _ (norm_add_le _ _)))

open Chord.V73.GroupedPaged in
/-- Five-term softmax-to-Delta decomposition instantiated on exact causal softmax mixture
`mix s v` split by disjoint boolean masks (`win`, `sink \ win`, and remote tail `¬win ∧ ¬sink`). -/
theorem softDelta {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] {n : ℕ}
    (s : Fin n → ℝ) (v : Fin n → E)
    (win sink : Fin n → Bool)
    (q : Parts E) (u w : E) :
    let L := ∑ i, if win i then softmaxVec s i • v i else 0
    let A := ∑ i, if win i then (0 : E)
      else if sink i then softmaxVec s i • v i else 0
    let R := ∑ i, if win i then (0 : E)
      else if sink i then 0 else softmaxVec s i • v i
    ‖mix s v - q.out‖ ≤ ‖L - q.win‖ + ‖A - q.sink‖ +
      ‖R - u‖ + ‖u - w‖ + ‖w - q.tail‖ := by
  intro L A R
  have he : mix s v = (Parts.mk L A R).out := by
    unfold mix Parts.out
    dsimp only
    unfold L A R
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    cases win i <;> cases sink i <;> simp
  rw [he]
  exact five ⟨L, A, R⟩ q u w

/-- Finite-state pigeonhole retrieval lower bound: any encoder/readout achieving entrywise error
`≤ ε` on a `2ε`-separated target family `X` requires `Fintype.card X ≤ Fintype.card S`. -/
theorem recall {X S I : Type*} [Fintype X] [Fintype S]
    (enc : X → S) (read : S → I → ℝ)
    (target : X → I → ℝ) (ε : ℝ)
    (sep : ∀ x y, x ≠ y → ∃ i, 2 * ε < |target x i - target y i|)
    (ok : ∀ x i, |read (enc x) i - target x i| ≤ ε) :
    Fintype.card X ≤ Fintype.card S := by
  apply Fintype.card_le_of_injective enc
  intro x y h
  by_contra hne
  obtain ⟨i, hi⟩ := sep x y hne
  have hx := abs_le.mp (ok x i)
  rw [h] at hx
  have hy := abs_le.mp (ok y i)
  exact hi.not_ge (abs_le.mpr ⟨by linarith, by linarith⟩)

/-! ## §2. Closed-Unit-Ball Householder Delta Stability & Rescaled Overwrite Algebra -/

/-- Epsilon-regularized key normalization `k / √(‖k‖² + ε)` always lies in the closed unit ball
(`normSq ≤ 1`) for `ε ≥ 0`, and strictly inside the open unit ball (`normSq < 1`) for `ε > 0`. -/
theorem normalizedKey_normSq_le_one {d : ℕ} (k : Fin d → ℝ) {ε : ℝ} (hε : 0 ≤ ε) :
    normSq (fun j => k j / Real.sqrt (normSq k + ε)) ≤ 1 ∧
    (0 < ε → normSq (fun j => k j / Real.sqrt (normSq k + ε)) < 1) := by
  have hk_nn : 0 ≤ normSq k := normSq_nonneg k
  have hden_nn : 0 ≤ normSq k + ε := add_nonneg hk_nn hε
  have hsum : normSq (fun j => k j / Real.sqrt (normSq k + ε)) =
      normSq k / (normSq k + ε) := by
    change (∑ j : Fin d, (k j / Real.sqrt (normSq k + ε)) ^ 2) =
      (∑ j : Fin d, k j ^ 2) / (normSq k + ε)
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [div_pow, Real.sq_sqrt hden_nn]
  rw [hsum]
  constructor
  · rcases eq_or_lt_of_le hden_nn with h0 | hpos
    · rw [← h0, div_zero]; norm_num
    · exact (div_le_one hpos).mpr (by linarith)
  · intro hε_pos
    exact (div_lt_one (by linarith)).mpr (by linarith)

/-- Spectral contraction of `householderMap` on the closed unit ball `normSq k ≤ 1` for
`0 ≤ β ≤ 2`: `‖a(I - β k kᵀ) x‖² ≤ a² ‖x‖²`. -/
theorem householder_ball_contraction {d : ℕ} {a β : ℝ} {k x : Fin d → ℝ}
    (hk : normSq k ≤ 1) (hβ0 : 0 ≤ β) (hβ2 : β ≤ 2) :
    normSq (householderMap a β k x) ≤ a ^ 2 * normSq x := by
  set c : ℝ := dot x k
  have hc : c = ∑ j : Fin d, x j * k j := rfl
  have hexp :
      normSq (householderMap a β k x) =
        a ^ 2 * (normSq x - 2 * β * c * (∑ j : Fin d, x j * k j) + (β * c) ^ 2 * normSq k) := by
    unfold normSq householderMap
    change ∑ j : Fin d, (a * (x j - β * c * k j)) ^ 2 = _
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib,
        Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [hexp, ← hc]
  have hball : (β * c) ^ 2 * normSq k ≤ (β * c) ^ 2 * 1 :=
    mul_le_mul_of_nonneg_left hk (sq_nonneg _)
  have hterm : 0 ≤ β * (2 - β) * c ^ 2 := by
    have h2 : 0 ≤ 2 - β := by linarith
    positivity
  have hinner : normSq x - 2 * β * c * c + (β * c) ^ 2 * normSq k ≤ normSq x := by
    nlinarith
  exact mul_le_mul_of_nonneg_left hinner (sq_nonneg a)

/-- Single-step closed-unit-ball Householder perturbation bound (`‖(I - β u uᵀ) x - x‖²`):
equals `β² ⟨x, u⟩² ‖u‖²` and is bounded by `min 4 ((β * ‖u‖²)²) * ‖x‖²` for `‖u‖² ≤ 1` and
`0 ≤ β ≤ 2`. -/
theorem householder_ball_perturb_bound {d : ℕ} {β : ℝ} {u x : Fin d → ℝ}
    (hu : normSq u ≤ 1) (hβ0 : 0 ≤ β) (hβ2 : β ≤ 2) :
    normSq (fun j => householderMap 1 β u x j - x j) = β ^ 2 * (dot x u) ^ 2 * normSq u ∧
    normSq (fun j => householderMap 1 β u x j - x j) ≤
      min 4 ((β * normSq u) ^ 2) * normSq x := by
  have hexact : normSq (fun j => householderMap 1 β u x j - x j) =
      β ^ 2 * (dot x u) ^ 2 * normSq u := by
    unfold normSq householderMap
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have hcs : (dot x u) ^ 2 ≤ normSq x * normSq u := by
    unfold dot normSq
    simpa using Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin d)) x u
  have hsmall : normSq (fun j => householderMap 1 β u x j - x j) ≤
      (β * normSq u) ^ 2 * normSq x := by
    rw [hexact]
    have hmul := mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hcs (sq_nonneg β)) (normSq_nonneg u)
    linarith
  have hcap : normSq (fun j => householderMap 1 β u x j - x j) ≤ 4 * normSq x := by
    have hβu : (β * normSq u) ^ 2 ≤ 4 := by
      have h1 : 0 ≤ β * normSq u := mul_nonneg hβ0 (normSq_nonneg u)
      have h2 : β * normSq u ≤ 2 := by nlinarith [normSq_nonneg u]
      nlinarith
    exact hsmall.trans (mul_le_mul_of_nonneg_right hβu (normSq_nonneg x))
  refine ⟨hexact, ?_⟩
  rcases le_total (4 : ℝ) ((β * normSq u) ^ 2) with hle | hle
  · rw [min_eq_left hle]; exact hcap
  · rw [min_eq_right hle]; exact hsmall

/-- Single-step Frobenius energy bound for `deltaStep` on the closed unit ball `normSq k ≤ 1`
(generalizing `HouseholderDelta` from `‖k‖² = 1` to deployed `k / √(‖k‖² + ε)` keys) under
`0 ≤ b ≤ 3/2`. -/
theorem ballStep {m d : ℕ} (S : Fin m → Fin d → ℝ)
    (v : Fin m → ℝ) (k : Fin d → ℝ) (a b : ℝ)
    (hk : normSq k ≤ 1) (hb : 0 ≤ b) (hc : b ≤ 3/2) :
    frobSq (deltaStep a b k v S) ≤ a^2 * frobSq S + 3 * normSq v := by
  unfold frobSq normSq
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  let s := matVec S k i
  let z := b * v i - a * b * s
  have eq : (∑ j, deltaStep a b k v S i j ^ 2) =
      a^2 * normSq (S i) + 2*a*z*s + z^2 * normSq k := by
    unfold normSq
    rw [show s = ∑ j, S i j * k j from rfl,
        Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
        ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    unfold deltaStep z s
    ring
  rw [eq]
  have h2 : b < 2 := by linarith
  have hm := (beta_multiplier_mono hc (by norm_num)).trans_eq
    safe_beta_cap_multiplier.1
  have hp : 0 ≤ b / (2-b) := div_nonneg hb (by linarith)
  have hu := mul_le_mul_of_nonneg_left hk (sq_nonneg z)
  have hs := delta_sos_identity (a := a) (s := s) (v := v i) h2
  have hn := mul_nonneg hp (sq_nonneg (a*(2-b)*s - (1-b)*v i))
  change _ ≤ a^2 * normSq (S i) + 3 * v i ^ 2
  unfold z at hu ⊢
  linarith [mul_le_mul_of_nonneg_right hm (sq_nonneg (v i))]

/-- Uniform closed-unit-ball BIBO stability and resonance bound for `deltaRun`: for decay
`0 ≤ a t ≤ r < 1`, step `0 ≤ b t ≤ 3/2`, `normSq (k t) ≤ 1`, and `normSq (v t) ≤ V`, every step
satisfies `resonanceAmp < 3` and `frobSq (deltaRun a b k v n) ≤ 3V / (1 - r²)`. -/
theorem stable {m d : ℕ} (a b : ℕ → ℝ)
    (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ)
    (r V : ℝ) (hr : r < 1) (hv : 0 ≤ V)
    (ha : ∀ t, 0 ≤ a t ∧ a t ≤ r)
    (hb : ∀ t, 0 ≤ b t ∧ b t ≤ 3/2)
    (hk : ∀ t, normSq (k t) ≤ 1)
    (hV : ∀ t, normSq (v t) ≤ V) (n : ℕ) :
    resonanceAmp (a n) (b n) < 3 ∧
    frobSq (deltaRun a b k v n) ≤ 3*V / (1-r^2) := by
  refine ⟨resonance_witnesses_and_safe_cap.2.2 (ha n).1
    ((ha n).2.trans_lt hr) (hb n).1 (hb n).2, ?_⟩
  have hd : 0 < 1-r^2 := by nlinarith [(ha 0).1, (ha 0).2]
  induction n with
  | zero =>
    have h : 0 ≤ 3*V / (1-r^2) := by positivity
    simpa [deltaRun, frobSq] using h
  | succ n ih =>
    rw [deltaRun]
    apply (ballStep _ _ _ _ _ (hk n) (hb n).1 (hb n).2).trans
    have h := mul_le_mul (pow_le_pow_left₀ (ha n).1 (ha n).2 2)
      ih (frobSq_nonneg _) (sq_nonneg r)
    linarith [div_mul_cancel₀ (3*V) hd.ne', hV n]

/-- Exact key-normalization scale cancellation in the rescaled Delta state `B = S / β`:
injecting scaled values `D * v` with normalized keys `u = K / D` (`D ≠ 0, β ≠ 0`) produces the
exact unnormalized cross-moment update `B' = a B (I - β u uᵀ) + v Kᵀ`. -/
theorem deltaStep_rescaled_key_cancel {m d : ℕ} (S : Fin m → Fin d → ℝ)
    (v : Fin m → ℝ) (K : Fin d → ℝ) (a β D : ℝ) (hβ : β ≠ 0) (hD : D ≠ 0)
    (i : Fin m) (j : Fin d) :
    let u : Fin d → ℝ := fun l => K l / D
    let B : Fin m → Fin d → ℝ := fun r l => S r l / β
    deltaStep a β u (fun r => D * v r) S i j / β =
      a * (B i j - β * matVec B u i * u j) + v i * K j := by
  intro u B
  have hmv : matVec S u i = β * matVec B u i := by
    unfold matVec
    dsimp only [B]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    field_simp [hβ]
  unfold deltaStep
  rw [hmv]
  dsimp only [B, u]
  field_simp [hβ, hD]

/-- Exact linearity of `deltaRun` in the value stream `v` for fixed decay `a`, write step `b`,
and keys `k` (enabling exact closed-form shared-KV `W_V` proximal ridge in Design D). -/
theorem valueLinear_delta {m d : ℕ} (a b : ℕ → ℝ) (k : ℕ → Fin d → ℝ)
    (v w : ℕ → Fin m → ℝ) (c : ℝ) (n : ℕ) :
    deltaRun a b k (fun t i => c * v t i + w t i) n =
      fun i j => c * deltaRun a b k v n i j + deltaRun a b k w n i j := by
  induction n with
  | zero =>
    ext i j
    simp [deltaRun]
  | succ n ih =>
    ext i j
    simp only [deltaRun, deltaStep, ih, matVec]
    have hm : (∑ l, (c * deltaRun a b k v n i l + deltaRun a b k w n i l) * k n l) =
        c * (∑ l, deltaRun a b k v n i l * k n l) + ∑ l, deltaRun a b k w n i l * k n l := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [hm]
    ring

/-- Exact overwrite decomposition of constant-decay `deltaRun`: the recurrent state equals the
exact geometric-decay linear write moment sum minus the cumulative discounted Householder
overwrite sum. -/
theorem deltaRun_overwrite_decompose {m d : ℕ} (a : ℝ) (b : ℕ → ℝ)
    (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (n : ℕ) (i : Fin m) (j : Fin d) :
    deltaRun (fun _ => a) b k v n i j =
      (∑ t ∈ Finset.range n, a ^ (n - 1 - t) * (b t * v t i * k t j)) -
      (∑ t ∈ Finset.range n,
        a ^ (n - 1 - t) *
          (a * b t * matVec (deltaRun (fun _ => a) b k v t) (k t) i * k t j)) := by
  induction n with
  | zero => simp [deltaRun]
  | succ n ih =>
    simp only [deltaRun, deltaStep]
    rw [ih, Finset.sum_range_succ, Finset.sum_range_succ]
    simp only [Nat.add_sub_cancel, Nat.sub_self, pow_zero, one_mul]
    have hpow1 : a * (∑ t ∈ Finset.range n, a ^ (n - 1 - t) * (b t * v t i * k t j)) =
        ∑ t ∈ Finset.range n, a ^ (n - t) * (b t * v t i * k t j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun t ht => ?_
      have ht' : t < n := Finset.mem_range.mp ht
      rw [← mul_assoc, ← pow_succ']
      congr 2
      omega
    have hpow2 : a * (∑ t ∈ Finset.range n,
          a ^ (n - 1 - t) *
            (a * b t * matVec (deltaRun (fun _ => a) b k v t) (k t) i * k t j)) =
        ∑ t ∈ Finset.range n,
          a ^ (n - t) *
            (a * b t * matVec (deltaRun (fun _ => a) b k v t) (k t) i * k t j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun t ht => ?_
      have ht' : t < n := Finset.mem_range.mp ht
      rw [← mul_assoc, ← pow_succ']
      congr 2
      omega
    linarith [hpow1, hpow2]

/-- No-overwrite specialization: whenever every incoming key `k t` is orthogonal to row `i` of the
prior state `S_t`, `deltaRun` reproduces the exact geometric-decay outer-product moment sum. -/
theorem deltaRun_noOverwrite_orthogonal {m d : ℕ} (a : ℝ) (b : ℕ → ℝ)
    (k : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (n : ℕ) (i : Fin m) (j : Fin d)
    (horth : ∀ t < n, matVec (deltaRun (fun _ => a) b k v t) (k t) i = 0) :
    deltaRun (fun _ => a) b k v n i j =
      ∑ t ∈ Finset.range n, a ^ (n - 1 - t) * (b t * v t i * k t j) := by
  rw [deltaRun_overwrite_decompose]
  have hzero : (∑ t ∈ Finset.range n,
      a ^ (n - 1 - t) *
        (a * b t * matVec (deltaRun (fun _ => a) b k v t) (k t) i * k t j)) = 0 := by
    refine Finset.sum_eq_zero fun t ht => ?_
    rw [horth t (Finset.mem_range.mp ht)]
    ring
  rw [hzero, sub_zero]

/-- Rescaled no-overwrite moment identity: under constant decay `a`, constant nonzero write
`β ≠ 0`, normalized keys `u t = K t / D t` (`D t ≠ 0`), and scaled values `D t * v t`, dividing
`deltaRun` by `β` cancels both `β` and every normalization scale `D t` to recover the exact
unnormalized geometric cross-moment `∑_{t < n} a^(n - 1 - t) * (v t i * K t j)` whenever the
Householder overwrite projections vanish. -/
theorem deltaMoment_noOverwrite {m d : ℕ} (a β : ℝ) (hβ : β ≠ 0)
    (D : ℕ → ℝ) (K : ℕ → Fin d → ℝ) (v : ℕ → Fin m → ℝ) (n : ℕ)
    (hD : ∀ t < n, D t ≠ 0) (i : Fin m) (j : Fin d)
    (horth : ∀ t < n,
      matVec (deltaRun (fun _ => a) (fun _ => β) (fun r l => K r l / D r)
        (fun r s => D r * v r s) t) (fun l => K t l / D t) i = 0) :
    deltaRun (fun _ => a) (fun _ => β) (fun r l => K r l / D r)
      (fun r s => D r * v r s) n i j / β =
      ∑ t ∈ Finset.range n, a ^ (n - 1 - t) * (v t i * K t j) := by
  rw [deltaRun_noOverwrite_orthogonal a (fun _ => β) (fun r l => K r l / D r)
    (fun r s => D r * v r s) n i j horth, Finset.sum_div]
  refine Finset.sum_congr rfl fun t ht => ?_
  have hDt : D t ≠ 0 := hD t (Finset.mem_range.mp ht)
  field_simp [hβ, hDt]

/-- Constant-value overwrite invariance for `deltaRun`: if every token writes `c i * w t`, then
row `i` of `deltaRun` equals `c i` times the scalar (`Fin 1`) run on `w`, even under arbitrary
Householder overwrites. -/
theorem deltaRun_constant_value_factor {m d : ℕ} (a b : ℕ → ℝ) (k : ℕ → Fin d → ℝ)
    (c : Fin m → ℝ) (w : ℕ → ℝ) (n : ℕ) :
    deltaRun a b k (fun t r => c r * w t) n =
      fun i j => c i * deltaRun a b k (fun t (_ : Fin 1) => w t) n 0 j := by
  induction n with
  | zero =>
    ext i j
    simp [deltaRun]
  | succ n ih =>
    ext i j
    simp only [deltaRun, deltaStep, ih, matVec]
    have hm : (∑ l, (c i * deltaRun a b k (fun t (_ : Fin 1) => w t) n 0 l) * k n l) =
        c i * ∑ l, deltaRun a b k (fun t (_ : Fin 1) => w t) n 0 l * k n l := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [hm]
    ring

/-- Exact query-readout invariance for constant-value streams under arbitrary Householder
overwrites: for any query `q` and slope `τ`, `matVec S q i = c i * matVec S1 q 0`, dividing by a
nonzero augmented `1`-channel recovers `c i` identically, and the Design-D centered moment
estimator `c i + τ * (matVec S q i - c i * matVec S1 q 0)` equals `c i` identically. -/
theorem deltaRun_constant_value_readout {m d : ℕ} (a b : ℕ → ℝ) (k : ℕ → Fin d → ℝ)
    (c : Fin m → ℝ) (w : ℕ → ℝ) (n : ℕ) (q : Fin d → ℝ) (i : Fin m) (τ : ℝ) :
    let S := deltaRun a b k (fun t r => c r * w t) n
    let S1 := deltaRun a b k (fun t (_ : Fin 1) => w t) n
    matVec S q i = c i * matVec S1 q 0 ∧
    (matVec S1 q 0 ≠ 0 → matVec S q i / matVec S1 q 0 = c i) ∧
    c i + τ * (matVec S q i - c i * matVec S1 q 0) = c i := by
  intro S S1
  have hmv : matVec S q i = c i * matVec S1 q 0 := by
    unfold matVec
    dsimp only [S, S1]
    rw [deltaRun_constant_value_factor, Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring
  refine ⟨hmv, ?_, ?_⟩
  · intro hne
    rw [hmv, mul_div_cancel_right₀ _ hne]
  · rw [hmv]; ring

/-! ## §3. Exponential-Decay Moment Scans & Exponential-Tilt Softmax Certificates -/

/-- Exponential-decay zeroth moment accumulator `U_{n+1} = a • U_n + x_n` initialized at `0`. -/
def momentScan {E : Type*} [AddCommMonoid E] [Module ℝ E] (a : ℝ) (x : ℕ → E) : ℕ → E
  | 0 => 0
  | n + 1 => a • momentScan a x n + x n

/-- Exact closed-form unroll `momentScan a x n = ∑_{j < n} a^(n - 1 - j) • x j`. -/
theorem momentScan_exact {E : Type*} [AddCommMonoid E] [Module ℝ E] (a : ℝ) (x : ℕ → E) (n : ℕ) :
    momentScan a x n = ∑ j ∈ Finset.range n, a ^ (n - 1 - j) • x j := by
  induction n with
  | zero => simp [momentScan]
  | succ n ih =>
    rw [momentScan, ih, Finset.smul_sum, Finset.sum_range_succ]
    simp only [Nat.add_sub_cancel, Nat.sub_self, pow_zero, one_smul]
    congr 1
    refine Finset.sum_congr rfl fun j hj => ?_
    have hj' : j < n := Finset.mem_range.mp hj
    rw [smul_smul, ← pow_succ']
    congr 2
    omega

/-- Exponential-decay age-weighted first moment accumulator `J_{n+1} = a • (J_n + U_n)`
initialized at `0`. -/
def ageMomentScan {E : Type*} [AddCommMonoid E] [Module ℝ E] (a : ℝ) (x : ℕ → E) : ℕ → E
  | 0 => 0
  | n + 1 => a • (ageMomentScan a x n + momentScan a x n)

/-- Exact closed-form unroll `ageMomentScan a x n = ∑_{j < n} ((n - 1 - j : ℕ) : ℝ) • a^(n - 1 - j) • x j`. -/
theorem ageMomentScan_exact {E : Type*} [AddCommMonoid E] [Module ℝ E]
    (a : ℝ) (x : ℕ → E) (n : ℕ) :
    ageMomentScan a x n =
      ∑ j ∈ Finset.range n, (((n - 1 - j : ℕ) : ℝ) * a ^ (n - 1 - j)) • x j := by
  induction n with
  | zero => simp [ageMomentScan]
  | succ n ih =>
    rw [ageMomentScan, ih, momentScan_exact, smul_add, Finset.smul_sum, Finset.smul_sum,
      ← Finset.sum_add_distrib, Finset.sum_range_succ]
    simp only [Nat.add_sub_cancel, Nat.sub_self, Nat.cast_zero, zero_mul, zero_smul, add_zero]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hj' : j < n := Finset.mem_range.mp hj
    rw [smul_smul, smul_smul, ← add_smul]
    congr 1
    have hsub : n - j = (n - 1 - j) + 1 := by omega
    rw [hsub, Nat.cast_add, Nat.cast_one, pow_succ']
    ring

open Chord.V73.GroupedPaged in
/-- Exact exponential-tilt factorization of remote softmax (`0 < n`): writing residual logits
`x j = s j + λ * age j` relative to the geometric prior `p = softmaxVec (-λ * age)` with mass
`C = ∑ exp (-λ * age)` factorizes the remote partition function `Z_R = C * E_p[e^x]`, remote
attention weights `softmaxVec s j = p_j e^{x_j} / E_p[e^x]`, and remote value mixture `mix s v`. -/
theorem expTilt_factorization {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {n : ℕ}
    (hn : 0 < n) (s age : Fin n → ℝ) (lam : ℝ) (v : Fin n → E) :
    let q : Fin n → ℝ := fun j => -lam * age j
    let x : Fin n → ℝ := fun j => s j + lam * age j
    let C : ℝ := ∑ j : Fin n, Real.exp (q j)
    let p : Fin n → ℝ := softmaxVec q
    let Zx : ℝ := ∑ j : Fin n, p j * Real.exp (x j)
    0 < C ∧
    0 < Zx ∧
    (∑ j : Fin n, Real.exp (s j)) = C * Zx ∧
    (∀ j : Fin n, softmaxVec s j = p j * Real.exp (x j) / Zx) ∧
    mix s v = Zx⁻¹ • ∑ j : Fin n, (p j * Real.exp (x j)) • v j := by
  intro q x C p Zx
  have hC_pos : 0 < C := by
    let j0 : Fin n := ⟨0, hn⟩
    exact Finset.sum_pos' (fun j _ => le_of_lt (Real.exp_pos _))
      ⟨j0, Finset.mem_univ j0, Real.exp_pos _⟩
  have hZx_pos : 0 < Zx := by
    let j0 : Fin n := ⟨0, hn⟩
    exact Finset.sum_pos'
      (fun j _ => mul_nonneg (le_of_lt (softmaxVec_pos hn q j)) (le_of_lt (Real.exp_pos _)))
      ⟨j0, Finset.mem_univ j0, mul_pos (softmaxVec_pos hn q j0) (Real.exp_pos _)⟩
  have hexp_split : ∀ j : Fin n, Real.exp (s j) = C * (p j * Real.exp (x j)) := by
    intro j
    have hpj : p j = Real.exp (q j) / C := rfl
    rw [hpj]
    have hs : s j = q j + x j := by dsimp only [q, x]; ring
    rw [hs, Real.exp_add]
    field_simp [hC_pos.ne']
  have hZ : (∑ j : Fin n, Real.exp (s j)) = C * Zx := by
    dsimp only [Zx]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => hexp_split j
  have hsoft : ∀ j : Fin n, softmaxVec s j = p j * Real.exp (x j) / Zx := by
    intro j
    unfold softmaxVec
    rw [hZ, hexp_split j]
    field_simp [hC_pos.ne', hZx_pos.ne']
  have hmix : mix s v = Zx⁻¹ • ∑ j : Fin n, (p j * Real.exp (x j)) • v j := by
    unfold mix
    rw [Finset.smul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hsoft j, smul_smul, div_eq_inv_mul, mul_comm Zx⁻¹]
  exact ⟨hC_pos, hZx_pos, hZ, hsoft, hmix⟩

open Chord.V73.GroupedPaged in
/-- Exact zero-error affine-in-age regime (`0 < n`): whenever teacher remote logits are affine in
age (`s j = c - λ * age j`), the geometric prior reproduces remote attention weights, value
mixture, and log-partition mass with zero error. -/
theorem expTilt_affine_exact {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {n : ℕ}
    (hn : 0 < n) (s age : Fin n → ℝ) (lam c : ℝ) (v : Fin n → E)
    (haff : ∀ j : Fin n, s j = c - lam * age j) :
    let q : Fin n → ℝ := fun j => -lam * age j
    let C : ℝ := ∑ j : Fin n, Real.exp (q j)
    let p : Fin n → ℝ := softmaxVec q
    (∀ j : Fin n, softmaxVec s j = p j) ∧
    mix s v = ∑ j : Fin n, p j • v j ∧
    Real.log (∑ j : Fin n, Real.exp (s j)) = Real.log C + c := by
  intro q C p
  obtain ⟨hC_pos, _, hZ, hsoft, _⟩ := expTilt_factorization hn s age lam v
  have hx : ∀ j : Fin n, s j + lam * age j = c := fun j => by linarith [haff j]
  have hZx : (∑ j : Fin n, p j * Real.exp (s j + lam * age j)) = Real.exp c := by
    calc (∑ j : Fin n, p j * Real.exp (s j + lam * age j))
        = ∑ j : Fin n, p j * Real.exp c := Finset.sum_congr rfl fun j _ => by rw [hx j]
      _ = (∑ j : Fin n, p j) * Real.exp c := by rw [← Finset.sum_mul]
      _ = Real.exp c := by rw [sum_softmaxVec_eq_one hn q, one_mul]
  have hsoft_eq : ∀ j : Fin n, softmaxVec s j = p j := by
    intro j
    have hj := hsoft j
    dsimp only at hj
    change softmaxVec s j = p j * Real.exp (s j + lam * age j) /
      (∑ i : Fin n, p i * Real.exp (s i + lam * age i)) at hj
    rw [hj, hZx, hx j, mul_div_cancel_right₀ _ (Real.exp_pos c).ne']
  have hmix_eq : mix s v = ∑ j : Fin n, p j • v j := by
    unfold mix
    exact Finset.sum_congr rfl fun j _ => by rw [hsoft_eq j]
  have hlog_eq : Real.log (∑ j : Fin n, Real.exp (s j)) = Real.log C + c := by
    rw [hZ, hZx, Real.log_mul hC_pos.ne' (Real.exp_pos c).ne', Real.log_exp]
  exact ⟨hsoft_eq, hmix_eq, hlog_eq⟩

/-- Global convexity and moment-matching stationarity of geometric lag-decay calibration (`0 < n`):
minimizing forward KL `J(λ) = D_KL(softmax(s) ‖ softmax(-λ * age))` over `λ ∈ ℝ` has first
derivative `E_{p_T}[age] - E_{p_λ}[age]`, second derivative `Var_{p_λ}(age) ≥ 0`, is globally
convex, and attains its global minimum iff `E_{p_{λ*}}[age] = E_{p_T}[age]`. -/
theorem decay_calibration_convex {n : ℕ} (hn : 0 < n) (s age : Fin n → ℝ) :
    let J : ℝ → ℝ := fun lam => klSoftmax s (fun j => -lam * age j)
    let J' : ℝ → ℝ := fun lam => softmaxMean s age - softmaxMean (fun j => -lam * age j) age
    let J'' : ℝ → ℝ := fun lam => softmaxVar (fun j => -lam * age j) age
    (∀ lam, HasDerivAt J (J' lam) lam) ∧
    (∀ lam, HasDerivAt J' (J'' lam) lam) ∧
    (∀ lam, 0 ≤ J'' lam) ∧
    ConvexOn ℝ Set.univ J ∧
    (∀ lamStar, softmaxMean (fun j => -lamStar * age j) age = softmaxMean s age ↔
      ∀ lam, J lamStar ≤ J lam) := by
  intro J J' J''
  have hconv := forward_kl_temp_convex hn s (fun j => -age j) (fun _ => 0)
  have hsc : ∀ lam : ℝ, scaledLogits (fun j => -age j) (fun _ => 0) lam =
      fun j => -lam * age j := by
    intro lam; funext j; unfold scaledLogits; ring
  have hmean_neg : ∀ z : Fin n → ℝ, softmaxMean z (fun j => -age j) = -softmaxMean z age := by
    intro z; unfold softmaxMean; simp_rw [mul_neg, Finset.sum_neg_distrib]
  have hvar_neg : ∀ z : Fin n → ℝ, softmaxVar z (fun j => -age j) = softmaxVar z age := by
    intro z
    unfold softmaxVar
    rw [hmean_neg z]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have hJ_eq : (fun lam => klSoftmax s (scaledLogits (fun j => -age j) (fun _ => 0) lam)) = J := by
    funext lam; dsimp only [J]; rw [hsc lam]
  have hJ'_eq : (fun lam =>
      softmaxMean (scaledLogits (fun j => -age j) (fun _ => 0) lam) (fun j => -age j) -
        softmaxMean s (fun j => -age j)) = J' := by
    funext lam; dsimp only [J']; rw [hsc lam, hmean_neg, hmean_neg]; ring
  have hJ''_eq : (fun lam =>
      softmaxVar (scaledLogits (fun j => -age j) (fun _ => 0) lam) (fun j => -age j)) = J'' := by
    funext lam; dsimp only [J'']; rw [hsc lam, hvar_neg]
  obtain ⟨hd1, hd2, hnn, _, hcvx, _, hopt⟩ := hconv
  rw [hJ_eq, hJ'_eq] at hd1
  rw [hJ'_eq, hJ''_eq] at hd2
  rw [hJ''_eq] at hnn
  rw [hJ_eq] at hcvx
  refine ⟨hd1, hd2, hnn, hcvx, ?_⟩
  intro lamStar
  have hst := hopt lamStar
  rw [hsc lamStar, hmean_neg, hmean_neg] at hst
  have hJ_all : (∀ lam, klSoftmax s (scaledLogits (fun j => -age j) (fun _ => 0) lamStar) ≤
      klSoftmax s (scaledLogits (fun j => -age j) (fun _ => 0) lam)) ↔
      (∀ lam, J lamStar ≤ J lam) := by
    constructor <;> intro h lam <;> simpa only [J, hsc] using h lam
  rw [hJ_all] at hst
  simpa [neg_inj] using hst

private theorem klSoftmax_nonneg_aux {n : ℕ} (hn : 0 < n) (zT zS : Fin n → ℝ) :
    0 ≤ klSoftmax zT zS := by
  unfold klSoftmax
  have hterm : ∀ j : Fin n,
      softmaxVec zT j - softmaxVec zS j ≤
        softmaxVec zT j * Real.log (softmaxVec zT j / softmaxVec zS j) := by
    intro j
    have hp : 0 < softmaxVec zT j := softmaxVec_pos hn zT j
    have hq : 0 < softmaxVec zS j := softmaxVec_pos hn zS j
    have hlog := Real.log_le_sub_one_of_pos (div_pos hq hp)
    have hinv : Real.log (softmaxVec zS j / softmaxVec zT j) =
        -Real.log (softmaxVec zT j / softmaxVec zS j) := by
      rw [Real.log_div hq.ne' hp.ne', Real.log_div hp.ne' hq.ne']
      ring
    rw [hinv] at hlog
    have hmul := mul_le_mul_of_nonneg_left hlog hp.le
    have hcancel : softmaxVec zT j * (softmaxVec zS j / softmaxVec zT j - 1) =
        softmaxVec zS j - softmaxVec zT j := by
      field_simp [hp.ne']
    linarith [hcancel]
  have hsum := Finset.sum_le_sum (s := Finset.univ) fun j _ => hterm j
  rw [Finset.sum_sub_distrib, sum_softmaxVec_eq_one hn zT, sum_softmaxVec_eq_one hn zS, sub_self] at hsum
  exact hsum

/-- Exact exponential-tilt log-partition bounds (`0 < n`): the remote log-mass discrepancy
`log Z_R - (log C + E_p[x])` equals `klSoftmax q s` and satisfies
`0 ≤ log Z_R - (log C + E_p[x]) ≤ ω² / 8`, where `ω = max_j x_j - min_j x_j` is the residual-logit
oscillation. -/
theorem tilt_logmass_bounds {n : ℕ} (hn : 0 < n) (s age : Fin n → ℝ) (lam : ℝ) :
    let q : Fin n → ℝ := fun j => -lam * age j
    let x : Fin n → ℝ := fun j => s j + lam * age j
    let hne : (Finset.univ : Finset (Fin n)).Nonempty := ⟨⟨0, hn⟩, Finset.mem_univ _⟩
    let ω : ℝ := Finset.univ.sup' hne x - Finset.univ.inf' hne x
    let C : ℝ := ∑ j : Fin n, Real.exp (q j)
    let p : Fin n → ℝ := softmaxVec q
    let Z : ℝ := ∑ j : Fin n, Real.exp (s j)
    let μx : ℝ := ∑ j : Fin n, p j * x j
    Real.log Z - (Real.log C + μx) = klSoftmax q s ∧
    0 ≤ Real.log Z - (Real.log C + μx) ∧
    Real.log Z - (Real.log C + μx) ≤ ω ^ 2 / 8 := by
  intro q x hne ω C p Z μx
  obtain ⟨hC_pos, hZx_pos, hZ, _, _⟩ := expTilt_factorization hn s age lam (fun _ => (0 : ℝ))
  have hdiff : ∀ j : Fin n, s j - q j = x j := fun j => by dsimp only [q, x]; ring
  obtain ⟨_, _, _, _, hkl_eq, hkl_ub, _⟩ := logit_oscillation_ce_tv_kl_cert hn q s
  have hlogZ : Real.log Z - (Real.log C + μx) = klSoftmax q s := by
    have hlog_prod : Real.log Z = Real.log C + Real.log (∑ j : Fin n, p j * Real.exp (x j)) := by
      dsimp only [Z]
      rw [hZ, Real.log_mul hC_pos.ne' hZx_pos.ne']
    rw [hlog_prod, hkl_eq]
    have h1 : (∑ j : Fin n, p j * Real.exp (s j - q j)) = ∑ j : Fin n, p j * Real.exp (x j) :=
      Finset.sum_congr rfl fun j _ => by rw [hdiff j]
    have h2 : (∑ j : Fin n, p j * (s j - q j)) = μx :=
      Finset.sum_congr rfl fun j _ => by rw [hdiff j]
    dsimp only [p] at h1 h2 ⊢
    rw [h1, h2]
    ring
  have hω_eq : Finset.univ.sup' hne (fun j => s j - q j) -
      Finset.univ.inf' hne (fun j => s j - q j) = ω := by
    have hfun : (fun j : Fin n => s j - q j) = x := funext hdiff
    simp only [hfun, ω]
  rw [hω_eq] at hkl_ub
  refine ⟨hlogZ, ?_, ?_⟩
  · rw [hlogZ]; exact klSoftmax_nonneg_aux hn q s
  · rw [hlogZ]; exact hkl_ub

private theorem popoviciu_var_le {n : ℕ} (p x : Fin n → ℝ) (a b : ℝ)
    (hp_nn : ∀ j, 0 ≤ p j) (hp_sum : ∑ j, p j = 1)
    (hx : ∀ j, a ≤ x j ∧ x j ≤ b) :
    ∑ j, p j * (x j - ∑ i, p i * x i) ^ 2 ≤ (b - a) ^ 2 / 4 := by
  let μ : ℝ := ∑ i, p i * x i
  let m : ℝ := (a + b) / 2
  have hshift :
      (∑ j, p j * (x j - m) ^ 2) = (∑ j, p j * (x j - μ) ^ 2) + (μ - m) ^ 2 := by
    have hexp : ∀ j : Fin n,
        p j * (x j - m) ^ 2 =
          p j * (x j - μ) ^ 2 + 2 * (μ - m) * (p j * (x j - μ)) + p j * (μ - m) ^ 2 :=
      fun j => by ring
    simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hp_sum, one_mul]
    have hcent : ∑ j : Fin n, p j * (x j - μ) = 0 := by
      have hsub : ∀ j : Fin n, p j * (x j - μ) = p j * x j - p j * μ := fun j => by ring
      simp_rw [hsub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]
      dsimp only [μ]; ring
    rw [hcent]; ring
  have hpt : ∀ j : Fin n, (x j - m) ^ 2 ≤ (b - a) ^ 2 / 4 := by
    intro j
    have habs : |x j - m| ≤ (b - a) / 2 := by
      dsimp only [m]; rw [abs_le]; constructor <;> linarith [(hx j).1, (hx j).2]
    have hsq := pow_le_pow_left₀ (abs_nonneg _) habs 2
    rw [sq_abs] at hsq
    linarith
  have hsum_le : ∑ j, p j * (x j - m) ^ 2 ≤ (b - a) ^ 2 / 4 := by
    calc ∑ j, p j * (x j - m) ^ 2
        ≤ ∑ j, p j * ((b - a) ^ 2 / 4) :=
          Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hpt j) (hp_nn j)
      _ = (∑ j, p j) * ((b - a) ^ 2 / 4) := by rw [← Finset.sum_mul]
      _ = (b - a) ^ 2 / 4 := by rw [hp_sum, one_mul]
  linarith [hshift, hsum_le, sq_nonneg (μ - m)]

open Chord.V73.GroupedPaged in
/-- Second-order exponential-tilt mean remainder bound (`0 < n`) in any real normed space `E`:
for prior logits `q`, residual logits `x` with oscillation `ω = max x - min x`, and values `v`
bounded by `‖v j‖ ≤ M`, the exact tilted mean `r_R = mix (q + x) v` and its first-order covariance
approximation `r_lin = μ_v + Cov_p(v, x)` satisfy `‖r_R - r_lin‖ ≤ M * ω² / 4`. -/
theorem tilt_mean_remainder {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} (hn : 0 < n) (q x : Fin n → ℝ) (v : Fin n → E) (M : ℝ)
    (hv : ∀ j : Fin n, ‖v j‖ ≤ M) :
    let hne : (Finset.univ : Finset (Fin n)).Nonempty := ⟨⟨0, hn⟩, Finset.mem_univ _⟩
    let ω : ℝ := Finset.univ.sup' hne x - Finset.univ.inf' hne x
    let p : Fin n → ℝ := softmaxVec q
    let μv : E := ∑ j : Fin n, p j • v j
    let μx : ℝ := ∑ j : Fin n, p j * x j
    let rLin : E := μv + ∑ j : Fin n, (p j * (x j - μx)) • v j
    ‖mix (fun j => q j + x j) v - rLin‖ ≤ M * ω ^ 2 / 4 := by
  intro hne ω p μv μx rLin
  have hM_nn : 0 ≤ M := (norm_nonneg (v ⟨0, hn⟩)).trans (hv ⟨0, hn⟩)
  let xMax : ℝ := Finset.univ.sup' hne x
  let xMin : ℝ := Finset.univ.inf' hne x
  have hx_bounds : ∀ j : Fin n, xMin ≤ x j ∧ x j ≤ xMax := fun j =>
    ⟨Finset.inf'_le (f := x) (Finset.mem_univ j), Finset.le_sup' (f := x) (Finset.mem_univ j)⟩
  let Z : ℝ → ℝ := fun u => ∑ j : Fin n, Real.exp (q j + u * x j)
  let Z' : ℝ → ℝ := fun u => ∑ j : Fin n, x j * Real.exp (q j + u * x j)
  let pu : ℝ → Fin n → ℝ := fun u j => Real.exp (q j + u * x j) / Z u
  let mx : ℝ → ℝ := fun u => ∑ j : Fin n, pu u j * x j
  let vx : ℝ → ℝ := fun u => ∑ j : Fin n, pu u j * (x j - mx u) ^ 2
  let f : ℝ → E := fun u => ∑ j : Fin n, pu u j • v j
  let f' : ℝ → E := fun u => ∑ j : Fin n, (pu u j * (x j - mx u)) • v j
  let f'' : ℝ → E := fun u => ∑ j : Fin n, (pu u j * ((x j - mx u) ^ 2 - vx u)) • v j
  let g : ℝ → E := fun u => f u + (1 - u) • f' u
  have hZ_pos : ∀ u : ℝ, 0 < Z u := fun u => by
    let j0 : Fin n := ⟨0, hn⟩
    exact Finset.sum_pos' (fun j _ => le_of_lt (Real.exp_pos _))
      ⟨j0, Finset.mem_univ j0, Real.exp_pos _⟩
  have hpu_pos : ∀ u j, 0 < pu u j := fun u j => div_pos (Real.exp_pos _) (hZ_pos u)
  have hpu_sum : ∀ u, ∑ j : Fin n, pu u j = 1 := fun u => by
    dsimp only [pu]
    rw [← Finset.sum_div, div_self (hZ_pos u).ne']
  have hmx_eq : ∀ u, mx u = Z' u / Z u := fun u => by
    dsimp only [mx, pu, Z']
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have hexp_deriv : ∀ (j : Fin n) (u : ℝ),
      HasDerivAt (fun t => Real.exp (q j + t * x j)) (x j * Real.exp (q j + u * x j)) u := by
    intro j u
    have hlin : HasDerivAt (fun t => q j + t * x j) (0 + 1 * x j) u :=
      (hasDerivAt_const u (q j)).add ((hasDerivAt_id u).mul_const (x j))
    have hex := hlin.exp
    have heq : Real.exp (q j + u * x j) * (0 + 1 * x j) = x j * Real.exp (q j + u * x j) := by
      ring
    rwa [heq] at hex
  have hZ_deriv : ∀ u : ℝ, HasDerivAt Z (Z' u) u := fun u =>
    HasDerivAt.fun_sum fun j _ => hexp_deriv j u
  have hpu_deriv : ∀ (j : Fin n) (u : ℝ),
      HasDerivAt (fun t => pu t j) (pu u j * (x j - mx u)) u := by
    intro j u
    have hdiv := (hexp_deriv j u).div (hZ_deriv u) (hZ_pos u).ne'
    have heq : (x j * Real.exp (q j + u * x j) * Z u - Real.exp (q j + u * x j) * Z' u) /
        Z u ^ 2 = pu u j * (x j - mx u) := by
      rw [hmx_eq u]
      dsimp only [pu]
      have hZn : Z u ≠ 0 := (hZ_pos u).ne'
      field_simp [hZn]
    rwa [heq] at hdiv
  have hmx_deriv : ∀ u : ℝ, HasDerivAt mx (vx u) u := by
    intro u
    have hsum : HasDerivAt mx (∑ j : Fin n, pu u j * (x j - mx u) * x j) u :=
      HasDerivAt.fun_sum fun j _ => (hpu_deriv j u).mul_const (x j)
    have hveq : (∑ j : Fin n, pu u j * (x j - mx u) * x j) = vx u := by
      have hzero : ∑ j : Fin n, pu u j * (x j - mx u) * mx u = 0 := by
        rw [← Finset.sum_mul]
        have hc : ∑ j : Fin n, pu u j * (x j - mx u) = 0 := by
          have hs : ∀ j, pu u j * (x j - mx u) = pu u j * x j - pu u j * mx u := fun j => by ring
          simp_rw [hs, Finset.sum_sub_distrib, ← Finset.sum_mul, hpu_sum u, one_mul]
          dsimp only [mx]; ring
        rw [hc, zero_mul]
      dsimp only [vx]
      have hdiff : ∑ j : Fin n, pu u j * (x j - mx u) ^ 2 =
          (∑ j : Fin n, pu u j * (x j - mx u) * x j) -
          (∑ j : Fin n, pu u j * (x j - mx u) * mx u) := by
        rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun j _ => by ring
      linarith [hdiff, hzero]
    rwa [hveq] at hsum
  have hf_deriv : ∀ u : ℝ, HasDerivAt f (f' u) u := fun u =>
    HasDerivAt.fun_sum fun j _ => (hpu_deriv j u).smul_const (v j)
  have hf'_deriv : ∀ u : ℝ, HasDerivAt f' (f'' u) u := by
    intro u
    refine HasDerivAt.fun_sum fun j _ => ?_
    have hsub : HasDerivAt (fun t => x j - mx t) (-vx u) u := (hmx_deriv u).const_sub (x j)
    have hmul := (hpu_deriv j u).mul hsub
    have heq : pu u j * (x j - mx u) * (x j - mx u) + pu u j * (-vx u) =
        pu u j * ((x j - mx u) ^ 2 - vx u) := by ring
    rw [heq] at hmul
    exact hmul.smul_const (v j)
  have hg_deriv : ∀ u : ℝ, HasDerivAt g ((1 - u) • f'' u) u := by
    intro u
    have h1u : HasDerivAt (fun t : ℝ => 1 - t) (-1 : ℝ) u := (hasDerivAt_id u).const_sub (1 : ℝ)
    have hprod := h1u.smul (hf'_deriv u)
    have hadd := (hf_deriv u).add hprod
    have heq : f' u + ((1 - u) • f'' u + (-1 : ℝ) • f' u) = (1 - u) • f'' u := by
      rw [neg_one_smul]
      abel
    rw [heq] at hadd
    exact hadd
  have hf''_bound : ∀ u : ℝ, ‖f'' u‖ ≤ M * ω ^ 2 / 2 := by
    intro u
    have hf_norm : ‖f u‖ ≤ M := by
      calc ‖f u‖ ≤ ∑ j : Fin n, ‖pu u j • v j‖ := norm_sum_le _ _
        _ = ∑ j : Fin n, pu u j * ‖v j‖ := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [norm_smul, Real.norm_eq_abs, abs_of_pos (hpu_pos u j)]
        _ ≤ ∑ j : Fin n, pu u j * M :=
            Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hv j) (hpu_pos u j).le
        _ = (∑ j : Fin n, pu u j) * M := by rw [← Finset.sum_mul]
        _ = M := by rw [hpu_sum u, one_mul]
    have hrewrite : f'' u = ∑ j : Fin n, (pu u j * (x j - mx u) ^ 2) • (v j - f u) := by
      have h1 : ∑ j : Fin n, (pu u j * (x j - mx u) ^ 2) • (v j - f u) =
          (∑ j : Fin n, (pu u j * (x j - mx u) ^ 2) • v j) -
            (∑ j : Fin n, (pu u j * (x j - mx u) ^ 2) • f u) := by
        simp_rw [smul_sub, Finset.sum_sub_distrib]
      have h2 : ∑ j : Fin n, (pu u j * (x j - mx u) ^ 2) • f u =
          ∑ j : Fin n, (pu u j * vx u) • v j := by
        rw [← Finset.sum_smul]
        change vx u • (∑ j : Fin n, pu u j • v j) = _
        rw [Finset.smul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [smul_smul, mul_comm]
      rw [h1, h2, ← Finset.sum_sub_distrib]
      dsimp only [f'']
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [← sub_smul]
      congr 1
      ring
    have hvx_le : vx u ≤ ω ^ 2 / 4 :=
      popoviciu_var_le (pu u) x xMin xMax (fun j => (hpu_pos u j).le) (hpu_sum u) hx_bounds
    have hnorm_le : ‖f'' u‖ ≤ 2 * M * vx u := by
      rw [hrewrite]
      calc ‖∑ j : Fin n, (pu u j * (x j - mx u) ^ 2) • (v j - f u)‖
          ≤ ∑ j : Fin n, ‖(pu u j * (x j - mx u) ^ 2) • (v j - f u)‖ := norm_sum_le _ _
        _ = ∑ j : Fin n, (pu u j * (x j - mx u) ^ 2) * ‖v j - f u‖ := by
            refine Finset.sum_congr rfl fun j _ => ?_
            have hnn : 0 ≤ pu u j * (x j - mx u) ^ 2 :=
              mul_nonneg (hpu_pos u j).le (sq_nonneg _)
            rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hnn]
        _ ≤ ∑ j : Fin n, (pu u j * (x j - mx u) ^ 2) * (2 * M) := by
            refine Finset.sum_le_sum fun j _ => ?_
            have hnn : 0 ≤ pu u j * (x j - mx u) ^ 2 :=
              mul_nonneg (hpu_pos u j).le (sq_nonneg _)
            have hsub_le : ‖v j - f u‖ ≤ 2 * M := by
              calc ‖v j - f u‖ ≤ ‖v j‖ + ‖f u‖ := norm_sub_le _ _
                _ ≤ M + M := add_le_add (hv j) hf_norm
                _ = 2 * M := by ring
            exact mul_le_mul_of_nonneg_left hsub_le hnn
        _ = (∑ j : Fin n, pu u j * (x j - mx u) ^ 2) * (2 * M) := by rw [← Finset.sum_mul]
        _ = 2 * M * vx u := by dsimp only [vx]; ring
    nlinarith [hnorm_le, hvx_le, hM_nn]
  -- Reparameterize `u(s) = 1 - √(1 - 2s)` on `[0, t] ⊂ [0, 1/2)` to absorb the `(1 - u)` factor
  let K : ℝ := M * ω ^ 2 / 2
  have hK_nn : 0 ≤ K := by positivity
  let φ : ℝ → ℝ := fun s => 1 - Real.sqrt (1 - 2 * s)
  have hstep_t : ∀ t : ℝ, 0 ≤ t → t < 1 / 2 → ‖g (φ t) - g 0‖ ≤ K / 2 := by
    intro t ht0 ht1
    have hcomp : ∀ s ∈ Set.Icc (0 : ℝ) t,
        HasDerivWithinAt (g ∘ φ) (f'' (φ s)) (Set.Icc 0 t) s := by
      intro s hs
      have hpos : 0 < 1 - 2 * s := by linarith [hs.2, ht1]
      have hsq_pos : 0 < Real.sqrt (1 - 2 * s) := Real.sqrt_pos.mpr hpos
      have hlin : HasDerivAt (fun r : ℝ => 1 - 2 * r) (-2 : ℝ) s := by
        simpa [mul_one] using ((hasDerivAt_id s).const_mul (2 : ℝ)).const_sub (1 : ℝ)
      have hsqrt : HasDerivAt (fun r : ℝ => Real.sqrt (1 - 2 * r))
          (1 / (2 * Real.sqrt (1 - 2 * s)) * (-2)) s :=
        (Real.hasDerivAt_sqrt hpos.ne').comp s hlin
      have hφ : HasDerivAt φ ((Real.sqrt (1 - 2 * s))⁻¹) s := by
        have hsub := hsqrt.const_sub (1 : ℝ)
        have heq : -(1 / (2 * Real.sqrt (1 - 2 * s)) * (-2)) = (Real.sqrt (1 - 2 * s))⁻¹ := by
          field_simp [hsq_pos.ne']
        rw [heq] at hsub
        exact hsub
      have hchain := (hg_deriv (φ s)).scomp s hφ
      have h1φ : 1 - φ s = Real.sqrt (1 - 2 * s) := by dsimp only [φ]; ring
      have heq : (Real.sqrt (1 - 2 * s))⁻¹ • ((1 - φ s) • f'' (φ s)) = f'' (φ s) := by
        rw [h1φ, smul_smul, inv_mul_cancel₀ hsq_pos.ne', one_smul]
      rw [heq] at hchain
      exact hchain.hasDerivWithinAt
    have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le hcomp
      (fun s _ => hf''_bound (φ s)) (convex_Icc 0 t)
      ⟨le_rfl, ht0⟩ ⟨ht0, le_rfl⟩
    have hφ0 : φ 0 = 0 := by dsimp only [φ]; norm_num
    rw [Function.comp_apply, Function.comp_apply, hφ0, sub_zero, Real.norm_eq_abs,
      abs_of_nonneg ht0] at hmvt
    have hKt : K * t ≤ K * (1 / 2) := mul_le_mul_of_nonneg_left ht1.le hK_nn
    dsimp only [K] at hKt ⊢
    linarith
  -- Pass `t → (1/2)⁻` using continuity of `g` at `1`
  have hg_bound : ‖g 1 - g 0‖ ≤ K / 2 := by
    refine le_of_forall_pos_le_add fun ε hε => ?_
    obtain ⟨δ, hδ_pos, hδ⟩ := Metric.continuousAt_iff.mp (hg_deriv 1).continuousAt ε hε
    let η : ℝ := min (1 / 2) (δ / 2)
    have hη_pos : 0 < η := lt_min (by norm_num) (by linarith)
    have hη_half : η ≤ 1 / 2 := min_le_left _ _
    have hη_lt_δ : η < δ := (min_le_right _ _).trans_lt (by linarith)
    let t : ℝ := (1 - η ^ 2) / 2
    have ht0 : 0 ≤ t := by dsimp only [t]; nlinarith [hη_pos, hη_half]
    have ht1 : t < 1 / 2 := by dsimp only [t]; nlinarith [hη_pos]
    have hφt : φ t = 1 - η := by
      dsimp only [φ, t]
      have h1 : 1 - 2 * ((1 - η ^ 2) / 2) = η ^ 2 := by ring
      rw [h1, Real.sqrt_sq hη_pos.le]
    have hdist : dist (φ t) 1 < δ := by
      rw [hφt, Real.dist_eq]
      have hsub : 1 - η - 1 = -η := by ring
      rw [hsub, abs_neg, abs_of_pos hη_pos]
      exact hη_lt_δ
    have hclose : ‖g 1 - g (φ t)‖ < ε := by
      have hc := hδ hdist
      rw [dist_eq_norm, norm_sub_rev] at hc
      exact hc
    have htri : ‖g 1 - g 0‖ ≤ ‖g 1 - g (φ t)‖ + ‖g (φ t) - g 0‖ := by
      calc ‖g 1 - g 0‖ = ‖(g 1 - g (φ t)) + (g (φ t) - g 0)‖ := by abel_nf
        _ ≤ ‖g 1 - g (φ t)‖ + ‖g (φ t) - g 0‖ := norm_add_le _ _
    linarith [htri, hclose, hstep_t t ht0 ht1]
  -- Identify `g 1 = mix (q + x) v` and `g 0 = rLin`
  have hg1 : g 1 = mix (fun j => q j + x j) v := by
    dsimp only [g, f, pu, Z]
    simp only [sub_self, zero_smul, add_zero, one_mul]
    unfold mix softmaxVec
    rfl
  have hg0 : g 0 = rLin := by
    have hpu0 : pu 0 = p := by
      funext j
      dsimp only [pu, Z, p]
      unfold softmaxVec
      simp
    dsimp only [g, f, f', mx, rLin, μv, μx]
    simp only [sub_zero, one_smul, hpu0]
  rw [hg1, hg0] at hg_bound
  dsimp only [K] at hg_bound
  linarith

private theorem sigmoid_sub_bounds {a b : ℝ} (hab : a ≤ b) :
    let σ : ℝ → ℝ := fun z => (1 + Real.exp (-z))⁻¹
    0 ≤ σ b - σ a ∧ σ b - σ a ≤ (b - a) / 4 := by
  intro σ
  rcases eq_or_lt_of_le hab with rfl | hlt
  · simp
  · have hden_pos : ∀ z : ℝ, 0 < 1 + Real.exp (-z) := fun z => by linarith [Real.exp_pos (-z)]
    have hσ_deriv : ∀ z : ℝ, HasDerivAt σ (σ z * (1 - σ z)) z := by
      intro z
      have hneg : HasDerivAt (fun t : ℝ => -t) (-1 : ℝ) z := (hasDerivAt_id z).neg
      have hexp : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-z) * (-1)) z := hneg.exp
      have hden : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (0 + Real.exp (-z) * (-1)) z :=
        (hasDerivAt_const z (1 : ℝ)).add hexp
      have hinv := hden.inv (hden_pos z).ne'
      have heq : -(0 + Real.exp (-z) * (-1)) / (1 + Real.exp (-z)) ^ 2 = σ z * (1 - σ z) := by
        dsimp only [σ]
        field_simp [(hden_pos z).ne']
        ring
      rwa [heq] at hinv
    have hcont : ContinuousOn σ (Set.Icc a b) :=
      fun z _ => (hσ_deriv z).continuousAt.continuousWithinAt
    obtain ⟨c, _, hc⟩ := exists_hasDerivAt_eq_slope σ (fun z => σ z * (1 - σ z)) hlt
      hcont (fun z _ => hσ_deriv z)
    have hσc_pos : 0 < σ c := inv_pos.mpr (hden_pos c)
    have hσc_lt : σ c < 1 := by
      dsimp only [σ]
      rw [inv_lt_one_iff₀]
      right
      linarith [Real.exp_pos (-c)]
    have hslope_nn : 0 ≤ σ c * (1 - σ c) := by nlinarith
    have hslope_le : σ c * (1 - σ c) ≤ 1 / 4 := by
      nlinarith [sq_nonneg (σ c - 1 / 2)]
    have hba : 0 < b - a := sub_pos.mpr hlt
    have hdiff : σ b - σ a = σ c * (1 - σ c) * (b - a) := by
      rw [hc, div_mul_cancel₀ _ hba.ne']
    rw [hdiff]
    exact ⟨mul_nonneg hslope_nn hba.le, by nlinarith⟩

open Chord.V73.GroupedPaged in
/-- Complete second-order Design-D remote fusion certificate (`0 < n`) in any real normed space `E`:
fusing a local+sink branch `(y_loc, l_loc)` with the exponential-tilt remote branch `(r_R, log Z_R)`
vs its first-order moment realization `(r_lin, l_lin)` via `ρ = σ(log Z_R - l_loc)` and
`ρ_lin = σ(l_lin - l_loc)` satisfies `0 ≤ ρ - ρ_lin ≤ ω² / 32` and
`‖y - y_lin‖ ≤ M * ω² / 16 + ρ_lin * (M * ω² / 4)`. -/
theorem tilt_remote_output_cert {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : ℕ} (hn : 0 < n) (s age : Fin n → ℝ) (lam lLoc : ℝ)
    (v : Fin n → E) (yLoc : E) (M : ℝ)
    (hv : ∀ j : Fin n, ‖v j‖ ≤ M) (hyLoc : ‖yLoc‖ ≤ M) :
    let q : Fin n → ℝ := fun j => -lam * age j
    let x : Fin n → ℝ := fun j => s j + lam * age j
    let hne : (Finset.univ : Finset (Fin n)).Nonempty := ⟨⟨0, hn⟩, Finset.mem_univ _⟩
    let ω : ℝ := Finset.univ.sup' hne x - Finset.univ.inf' hne x
    let C : ℝ := ∑ j : Fin n, Real.exp (q j)
    let p : Fin n → ℝ := softmaxVec q
    let Z : ℝ := ∑ j : Fin n, Real.exp (s j)
    let μx : ℝ := ∑ j : Fin n, p j * x j
    let μv : E := ∑ j : Fin n, p j • v j
    let rLin : E := μv + ∑ j : Fin n, (p j * (x j - μx)) • v j
    let rR : E := mix s v
    let σ : ℝ → ℝ := fun z => (1 + Real.exp (-z))⁻¹
    let ρ : ℝ := σ (Real.log Z - lLoc)
    let ρLin : ℝ := σ (Real.log C + μx - lLoc)
    let y : E := (1 - ρ) • yLoc + ρ • rR
    let yLin : E := (1 - ρLin) • yLoc + ρLin • rLin
    0 ≤ ρ - ρLin ∧
    ρ - ρLin ≤ ω ^ 2 / 32 ∧
    ‖y - yLin‖ ≤ M * ω ^ 2 / 16 + ρLin * (M * ω ^ 2 / 4) := by
  intro q x hne ω C p Z μx μv rLin rR σ ρ ρLin y yLin
  have hM_nn : 0 ≤ M := (norm_nonneg yLoc).trans hyLoc
  obtain ⟨_, hlog_nn, hlog_ub⟩ := tilt_logmass_bounds hn s age lam
  have hρ_bounds := sigmoid_sub_bounds (a := Real.log C + μx - lLoc) (b := Real.log Z - lLoc)
    (by linarith)
  have hρ_nn : 0 ≤ ρ - ρLin := hρ_bounds.1
  have hρ_ub : ρ - ρLin ≤ ω ^ 2 / 32 := by
    have h1 := hρ_bounds.2
    linarith
  have hmean := tilt_mean_remainder hn q x v M hv
  have hs_eq : (fun j : Fin n => q j + x j) = s := by
    funext j; dsimp only [q, x]; ring
  rw [hs_eq] at hmean
  have hrR_norm : ‖rR‖ ≤ M := by
    dsimp only [rR]
    unfold mix
    calc ‖∑ j : Fin n, softmaxVec s j • v j‖
        ≤ ∑ j : Fin n, ‖softmaxVec s j • v j‖ := norm_sum_le _ _
      _ = ∑ j : Fin n, softmaxVec s j * ‖v j‖ := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos (softmaxVec_pos hn s j)]
      _ ≤ ∑ j : Fin n, softmaxVec s j * M :=
          Finset.sum_le_sum fun j _ =>
            mul_le_mul_of_nonneg_left (hv j) (softmaxVec_pos hn s j).le
      _ = (∑ j : Fin n, softmaxVec s j) * M := by rw [← Finset.sum_mul]
      _ = M := by rw [sum_softmaxVec_eq_one hn s, one_mul]
  have hρLin_pos : 0 < ρLin := inv_pos.mpr (by linarith [Real.exp_pos (-(Real.log C + μx - lLoc))])
  have hsplit : y - yLin = (ρ - ρLin) • (rR - yLoc) + ρLin • (rR - rLin) := by
    dsimp only [y, yLin]
    simp only [sub_smul, smul_sub, one_smul]
    abel
  have hdiff_norm : ‖rR - yLoc‖ ≤ 2 * M := by
    calc ‖rR - yLoc‖ ≤ ‖rR‖ + ‖yLoc‖ := norm_sub_le _ _
      _ ≤ M + M := add_le_add hrR_norm hyLoc
      _ = 2 * M := by ring
  have hy_bound : ‖y - yLin‖ ≤ M * ω ^ 2 / 16 + ρLin * (M * ω ^ 2 / 4) := by
    rw [hsplit]
    calc ‖(ρ - ρLin) • (rR - yLoc) + ρLin • (rR - rLin)‖
        ≤ ‖(ρ - ρLin) • (rR - yLoc)‖ + ‖ρLin • (rR - rLin)‖ := norm_add_le _ _
      _ = (ρ - ρLin) * ‖rR - yLoc‖ + ρLin * ‖rR - rLin‖ := by
          rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
            abs_of_nonneg hρ_nn, abs_of_pos hρLin_pos]
      _ ≤ (ω ^ 2 / 32) * (2 * M) + ρLin * (M * ω ^ 2 / 4) := by
          apply add_le_add
          · exact mul_le_mul hρ_ub hdiff_norm (norm_nonneg _) (by positivity)
          · exact mul_le_mul_of_nonneg_left hmean hρLin_pos.le
      _ = M * ω ^ 2 / 16 + ρLin * (M * ω ^ 2 / 4) := by ring
  exact ⟨hρ_nn, hρ_ub, hy_bound⟩

/-! ## §4. Bellman Layer Selection, Pareto Frontier & Conditional Hybrid Strict Dominance -/

/-- Feasible DP transition edge at layer `i` converting at most `K` total layers to DeltaNet:
`u` prior Delta layers transitions to `v = u` (keep paged) or `v = u + 1` (convert to Delta). -/
def edge {L : ℕ} (K : ℕ) (i : Fin L) (u v : ℕ) : Prop :=
  u ≤ i.val ∧ v ≤ K ∧ (v = u ∨ v = u+1)

/-- Per-layer conversion cost: `p i (i - u)` when keeping layer `i` paged (`u = v`), or `d i u`
when converting layer `i` to DeltaNet (`v = u + 1`). -/
def price {L : ℕ} (p d : Fin L → ℕ → ℝ)
    (i : Fin L) (u v : ℕ) : ℝ :=
  if u = v then p i (i.val-u) else d i u

/-- Global `IsLeast` Bellman DP optimality for selecting exactly `K` of `L` layers to convert
from attention to DeltaNet (specializing `Chord.V73.width_bellman`). -/
theorem choose {L : ℕ} (K : ℕ) (p d : Fin L → ℕ → ℝ)
    (V : Fin (L+1) → ℕ → ℝ) (s : Fin (L+1) → ℕ)
    (h0 : s 0 = 0) (hK : s (Fin.last L) = K)
    (bell : ∀ i u v, edge K i u v →
      V i.succ v ≤ V i.castSucc u + price p d i u v)
    (ok : ∀ i, edge K i (s i.castSucc) (s i.succ))
    (tight : ∀ i, V i.succ (s i.succ) =
      V i.castSucc (s i.castSucc) +
        price p d i (s i.castSucc) (s i.succ)) :
    IsLeast {z : ℝ | ∃ q : Fin (L+1) → ℕ,
      (∀ i, edge K i (q i.castSucc) (q i.succ)) ∧
      q 0 = 0 ∧ q (Fin.last L) = K ∧
      z = ∑ i, price p d i (q i.castSucc) (q i.succ)}
      (∑ i, price p d i (s i.castSucc) (s i.succ)) := by
  simpa only [h0, hK] using
    (width_bellman (price p d) (edge K) V s bell ok tight).2.2.2

private theorem fin_telescope {L : ℕ} (f : Fin (L + 1) → ℝ) :
    ∑ i : Fin L, (f i.succ - f i.castSucc) = f (Fin.last L) - f 0 := by
  induction L with
  | zero => rw [Fin.sum_univ_zero, Fin.last_zero, sub_self]
  | succ L ih =>
    rw [Fin.sum_univ_castSucc]
    have hrec := ih (fun j => f j.castSucc)
    have hstep : ∑ i : Fin L, (f i.castSucc.succ - f i.castSucc.castSucc) =
        f (Fin.last L).castSucc - f 0 := by
      simpa using hrec
    rw [hstep]
    have hlast : (Fin.last L).succ = Fin.last (L + 1) := rfl
    rw [hlast]
    ring

/-- Quantitative outward-rounded Bellman DP optimality certificate: if the DP table `V` satisfies
each transition inequality up to `εBell` and a feasible path `s` is tight up to `εTight`, then `s`
is feasible and within `L * (εBell + εTight)` of the global optimum over all feasible `K`-of-`L`
paths. -/
theorem chooseApprox {L : ℕ} (K : ℕ) (p d : Fin L → ℕ → ℝ)
    (V : Fin (L + 1) → ℕ → ℝ) (s : Fin (L + 1) → ℕ) (εBell εTight : ℝ)
    (h0 : s 0 = 0) (hK : s (Fin.last L) = K)
    (ok : ∀ i, edge K i (s i.castSucc) (s i.succ))
    (bell : ∀ i u v, edge K i u v →
      V i.succ v ≤ V i.castSucc u + price p d i u v + εBell)
    (tight : ∀ i,
      V i.castSucc (s i.castSucc) + price p d i (s i.castSucc) (s i.succ) ≤
        V i.succ (s i.succ) + εTight) :
    ((∀ i, edge K i (s i.castSucc) (s i.succ)) ∧ s 0 = 0 ∧ s (Fin.last L) = K) ∧
    ∀ q : Fin (L + 1) → ℕ,
      (∀ i, edge K i (q i.castSucc) (q i.succ)) →
      q 0 = 0 → q (Fin.last L) = K →
      (∑ i : Fin L, price p d i (s i.castSucc) (s i.succ)) ≤
        (∑ i : Fin L, price p d i (q i.castSucc) (q i.succ)) + (L : ℝ) * (εBell + εTight) := by
  refine ⟨⟨ok, h0, hK⟩, ?_⟩
  intro q hq_edge hq0 hqK
  have hlow : V (Fin.last L) K - V 0 0 ≤
      (∑ i : Fin L, price p d i (q i.castSucc) (q i.succ)) + (L : ℝ) * εBell := by
    have hstep : ∀ i : Fin L,
        V i.succ (q i.succ) - V i.castSucc (q i.castSucc) ≤
          price p d i (q i.castSucc) (q i.succ) + εBell := fun i => by
      linarith [bell i (q i.castSucc) (q i.succ) (hq_edge i)]
    have hsum := Finset.sum_le_sum (s := Finset.univ) fun i _ => hstep i
    rw [fin_telescope (fun j => V j (q j)), hq0, hqK, Finset.sum_add_distrib, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
    exact hsum
  have hup : (∑ i : Fin L, price p d i (s i.castSucc) (s i.succ)) ≤
      V (Fin.last L) K - V 0 0 + (L : ℝ) * εTight := by
    have hstep : ∀ i : Fin L,
        price p d i (s i.castSucc) (s i.succ) ≤
          (V i.succ (s i.succ) - V i.castSucc (s i.castSucc)) + εTight := fun i => by
      linarith [tight i]
    have hsum := Finset.sum_le_sum (s := Finset.univ) fun i _ => hstep i
    rw [Finset.sum_add_distrib, fin_telescope (fun j => V j (s j)), h0, hK, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
    exact hsum
  linarith

/-- Monotone Pareto resource frontier: relaxing resource cap `A ≤ B` cannot increase optimal
conversion distortion. -/
theorem frontier {X : Type*} {c b : X → ℝ}
    {A B u v : ℝ} (h : A ≤ B)
    (hu : IsLeast {z | ∃ x, b x ≤ A ∧ z = c x} u)
    (hv : IsLeast {z | ∃ x, b x ≤ B ∧ z = c x} v) :
    v ≤ u := by
  obtain ⟨x, hx, he⟩ := hu.1
  exact hv.2 ⟨x, hx.trans h, he⟩

/-- Conditional strict optimality of a mixed hybrid allocation: if each layer's resource-priced
objective strictly favors its assigned mode in `useDelta`, then `useDelta` is the unique strict
global minimizer over all `2^L` assignments and strictly improves both homogeneous baselines
(all-Delta and all-paged) whenever both modes are represented. -/
theorem conditional_hybrid_strict {L : ℕ} (d p bD bP : Fin L → ℝ) (lam : ℝ)
    (useDelta : Fin L → Bool)
    (hpref : ∀ i : Fin L,
      if useDelta i then d i + lam * bD i < p i + lam * bP i
      else p i + lam * bP i < d i + lam * bD i) :
    let obj : (Fin L → Bool) → ℝ := fun m =>
      ∑ i : Fin L, if m i then d i + lam * bD i else p i + lam * bP i
    (∀ m : Fin L → Bool, obj useDelta ≤ obj m) ∧
    (∀ m : Fin L → Bool, m ≠ useDelta → obj useDelta < obj m) ∧
    ((∃ i, useDelta i = true) → (∃ j, useDelta j = false) →
      obj useDelta < obj (fun _ => true) ∧ obj useDelta < obj (fun _ => false)) := by
  intro obj
  have hle_pt : ∀ (m : Fin L → Bool) (i : Fin L),
      (if useDelta i then d i + lam * bD i else p i + lam * bP i) ≤
        (if m i then d i + lam * bD i else p i + lam * bP i) := by
    intro m i
    have hi := hpref i
    cases hu : useDelta i <;> cases hm : m i
    · simp
    · simp only [hu, Bool.false_eq_true, ↓reduceIte] at hi
      simp [hi.le]
    · simp only [hu, ↓reduceIte] at hi
      simp [hi.le]
    · simp
  have hlt_pt : ∀ (m : Fin L → Bool) (i : Fin L), m i ≠ useDelta i →
      (if useDelta i then d i + lam * bD i else p i + lam * bP i) <
        (if m i then d i + lam * bD i else p i + lam * bP i) := by
    intro m i hne
    have hi := hpref i
    cases hu : useDelta i <;> cases hm : m i
    · exact absurd (hm.trans hu.symm) hne
    · simp only [hu, Bool.false_eq_true, ↓reduceIte] at hi
      simp [hi]
    · simp only [hu, ↓reduceIte] at hi
      simp [hi]
    · exact absurd (hm.trans hu.symm) hne
  have hstrict : ∀ m : Fin L → Bool, m ≠ useDelta → obj useDelta < obj m := by
    intro m hne
    obtain ⟨i, hi⟩ := Function.ne_iff.mp hne
    exact Finset.sum_lt_sum (fun j _ => hle_pt m j) ⟨i, Finset.mem_univ i, hlt_pt m i hi⟩
  refine ⟨fun m => Finset.sum_le_sum fun i _ => hle_pt m i, hstrict, ?_⟩
  intro ⟨i, hi⟩ ⟨j, hj⟩
  constructor
  · exact hstrict (fun _ => true) (fun heq => by
      have := congrFun heq j; simp [hj] at this)
  · exact hstrict (fun _ => false) (fun heq => by
      have := congrFun heq i; simp [hi] at this)

/-! ## §5. End-to-End Logit/KL/Top-1, `O6` Healing & Dyadic `grouped_paged` Bridge -/

/-- End-to-end logit KL and strict top-1 preservation certificate under an `n`-layer unrolled
Lipschitz transport drift recursion (`transportBudget_unroll_and_ATG_drift`). -/
theorem logits {V : ℕ} (hv : 0 < V)
    (t s : Fin V → ℝ) (i : Fin V)
    (e l b : ℕ → ℝ) (e0 A C : ℝ) (n : ℕ)
    (hl : ∀ j, 0 ≤ l j) (h0 : e 0 ≤ e0)
    (hs : ∀ j, e (j+1) ≤ l j * e j + b j) (ha : 0 ≤ A)
    (hz : ∀ j, |s j - t j| ≤ A * e n + C) :
    let B := A * transportBudget l b e0 n + C
    klSoftmax t s ≤ B^2/2 ∧
      ∀ j, 2*B < t i - t j → s j < s i := by
  intro B
  have h := transportBudget_unroll_and_ATG_drift.1
    e l b e0 hl h0 hs n
  have hB : ∀ j, |s j - t j| ≤ B :=
    fun j => (hz j).trans
      (add_le_add_left (mul_le_mul_of_nonneg_left h ha) C)
  obtain ⟨hd, hu, _, _, _, hkl, _⟩ :=
    logit_oscillation_ce_tv_kl_cert hv t s
  constructor
  · have hsq := pow_le_pow_left₀ hd (hu hB) 2
    linarith
  · intro j hm
    linarith [(abs_le.mp (hB j)).2, (abs_le.mp (hB i)).1]

/-- Post-conversion `O6` healing lower and upper certificates: minimum step lower bound
`D / r ≤ T` from operator-norm displacement plus noisy PL contraction steady-state bound. -/
theorem heal {m n : ℕ} (X : ℕ → Rect m n)
    (η F G : ℕ → ℝ)
    (T : ℕ) (r D a μ b : ℝ) (hr : 0 < r)
    (step : ∀ t < T, opNormRect (X (t+1) - X t) ≤ η t)
    (cap : ∀ t < T, η t ≤ r)
    (move : D ≤ opNormRect (X T - X 0))
    (ha : 0 < a) (hm : 0 < μ) (hq : 0 ≤ 1 - 2*a*μ)
    (pl : ∀ t < T, 2*μ*F t ≤ G t)
    (dec : ∀ t < T, F (t+1) - F t ≤ -a * G t + b) :
    D/r ≤ (T : ℝ) ∧
    F T ≤ b/(2*a*μ) + (1-2*a*μ)^T * (F 0 - b/(2*a*μ)) :=
  ⟨(o6_min_steps_from_displacement X η T hr step cap move).2,
   (pl_strict_contraction_steady_state F G T ha hm hq pl dec).2.2.1⟩

open Chord.V73.GroupedPaged.Subquadratic in
/-- Bridge to the retained subquadratic dyadic `grouped_paged` retrieval layers: exact disjoint
`Cover` of `Icc s t` together with the unit-normalized `buildCost = 24` prefill charge bound
`charged T ≤ T * (G T + 3)` from `Chord.SubquadraticGroupedPagedV73` (where `G T = O(log T)`). -/
theorem plan {p : Policy} (hp : Nine p) {s t T : ℕ}
    (h : s ≤ t) (ht : t < T) :
    Cover (groups p s (t+1-s)) (Finset.Icc s t)
      (cost (t+1-s)) ∧
    charged T ≤ T * (G T + 3) :=
  ⟨(at_query hp h ht).1, charge_bound T⟩

end
end Chord.V73.AttnToDelta
