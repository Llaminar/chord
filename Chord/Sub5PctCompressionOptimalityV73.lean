-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.VocabCompressionOptimalityV73

/-!
# Chord v7.3 — Sub-5% Relative Perplexity at 20% Zero-Backprop Dense Compression

This module formalizes the exact-real, spectral, convex, and combinatorial foundations for pushing
zero-backpropagation `≥ 20%` dense parameter compression toward `< 5%` relative perplexity increase
(`PPL_S / PPL_T = exp(D) < 1.05 ↔ D < log(21/20) ≈ 0.04879`, `trustLevel = 0`, zero `sorry`,
standard Lean axioms `⊆ {propext, Classical.choice, Quot.sound}`; `conv_recovery_and_candidates_exact`
is axiom-free via kernel `decide`):

1. **§1 Excess-NLL vs Forward-KL Decomposition, Nonnegative Class Partition & Fisher Sandwich
   (`nll_kl_decomposition`, `tokenBregman`, `kl_class_partition_nonneg`,
   `logit_oscillation_kl_sandwich`):**
   Proves the algebraic excess-NLL vs forward-KL identity and `< 5%` threshold equivalence
   `exp(D) < 1.05 ↔ D < log(21/20)` for any real `D`, proves exact nonnegative per-token Bregman /
   generalized-KL class additivity `∑_C K_C = K` for strictly positive normalized distributions
   (`∀ v, 0 < p v`, `∀ v, 0 < q v`, `∑ p = 1`, `∑ q = 1`), and proves the exact finite-perturbation
   Fisher sandwich (`0 < V`)
   `exp(-R)/2 * Var_p(u) ≤ klSoftmax z (z + u) ≤ exp(R)/2 * Var_p(u)` for logit oscillation `R`.
2. **§2 Softmax Logit-Centering Gauge & Exact Matrix Pythagorean Energy Decomposition
   (`gauge`, `gaugeKL`, `energy`, `matrix_gauge_energy`):**
   Proves exact invariance of `softmaxVec` and `klSoftmax` under uniform logit shifts, scalar
   weighted Pythagorean decomposition around a `p`-weighted mean (`∑ p_i x_i = (∑ p_i) a`), and
   exact weighted-trace Pythagorean identity under `p`-weighted mean centering `E_c = E - 1_V μᵀ`
   (`∀ l, ∑_v p_v E_{vl} = (∑_v p_v) μ_l`; guaranteed nonincreasing when `0 ≤ ∑ p_v` and strictly
   reducing weighted energy whenever `0 < ∑ p_v` and `0 < ‖Rᵀ μ‖²`, while clarifying that centering
   preserves softmax identically without guaranteeing rank/KL drop on tied embeddings).
3. **§3 Single-Row Restoration Gain, Closed-Form Marginal Logit Bias, MM Majorizer & Radial Scale
   (`singleRow_kl_restoration_gain`, `mmBound`, `marginal_bias_kl_drop`,
   `tail_marginal_bias_kl_drop`, `strictGain`, `radial_ls_vs_norm_scale`):**
   Proves (`0 < V`) the exact signed single-row KL change `p_v a - log(1 + q_v (e^a - 1))`, the
   separable exponential MM majorizer `mmBound` (for `0 ≤ w_i`, `∑_j q_{ij} = 1`,
   `0 < ∑_j q_{ij} exp(u_{ij})`), the closed-form full-vocab marginal logit bias KL bound
   `K(s + b) ≤ K(s) - D_KL(P ‖ Q)` (for `0 < V`, `0 ≤ w_i`, `∑ w_i = 1`; giving strict fitted-KL
   reduction `K(s + b) < K(s)` whenever `P ≠ Q`, while equality in the quantitative upper bound
   `K(s + b) = K(s) - D_KL(P ‖ Q)` can be attained), the head-preserving tail-only bound
   `K(s + b_tail) ≤ K(s) - D_coarse` (`0 < V`, `0 ≤ w_i`, `∑ w_i = 1`, `H.Nonempty`) with
   head-collapsed divergence `D_coarse = P_H log(P_H / Q_H) + ∑_{v ∈ Hᶜ} P_v log(P_v / Q_v)`
   (giving `0 < D_coarse` and strict fitted-KL reduction `K(s + b_tail) < K(s)` whenever
   `P_H ≠ Q_H` or some tail marginal `v ∉ H` differs, while equality in the quantitative bound
   `K(s + b_tail) = K(s) - D_coarse` can be attained and head-internal-only differences with
   `P_H = Q_H` yield `D_coarse = 0` and unchanged fitted KL), strict regularized affine `(b_v, s_v)`
   fitted-KL improvement `K(g) + ρ ‖g‖² ≤ K(0)` and `K(g) < K(0)` under `0 < V`, `0 ≤ w_i`, positive
   regularization `0 < ρ`, nonzero calibration `0 < ‖g‖²`, and exact stationarity, and the sharp
   distinction between least-squares radial scale `s_LS` and norm-preserving scale `s_norm`
   (proving `s_LS = 1 < s_norm` strictly degrades an `H`-orthogonal projection whenever BOTH
   projected energy `0 < ‖ê‖_H²` and residual energy `0 < ‖e - ê‖_H²` are strictly positive).
4. **§4 Multi-Family KKT Optimality & Exact-Spend Bellman DP Certificates
   (`priceOpt`, `exactBudget`, `exactBudgetApprox`):**
   Proves non-differentiable supporting-price global `IsLeast` optimality across arbitrary families
   for any primal-feasible allocation (`∀ i, a_i ∈ X_i` and `∑ a_i ≤ B`) satisfying a common
   nonnegative supporting-price inequality (`0 ≤ t` and `∀ i, ∀ x ∈ X_i, f_i(a_i) + t a_i ≤ f_i(x) + t x`)
   and complementary slackness `t ∑ a_i = t B` (covering boundary dense preservation), exact-spend
   integer Bellman DP `IsLeast` optimality (`spend m a N = B`, `hbell`, `htight`), and conditional
   pairwise outward-rounded exact-spend certification `loss D a N ≤ loss D x N + N (εBell + εTight)`
   (under `spend m a N = B` and approximate potential bounds `hbell`, `htight`).
5. **§5 Shared-Input Activation-Weighted Mixer SVD & Semi-Tied Residual Decoupling
   (`gram`, `activationEY`, `cross`, `shared_input_concat_crossover`, `strictPatch`):**
   Proves the exact Frobenius-to-Gram trace identity (`gram`), exact activation-weighted rank-`r`
   Eckart–Young optimality `frobSqRect (L * (W - Z) * X)` when `L * Li = 1`, `Ri * R = 1`,
   `X Xᵀ = R Rᵀ`, and `S` is a threshold-separated (`0 ≤ τ`) top-singular-value mode set (allowing
   ties), dense crossover `cross` and strict crossover relaxation (`0 < m2`, `0 < n`) via
   concatenated shared-input stacks `W_Δ = [W_qkv; W_z]` and `W_A = [W_Q; W_K; W_V]`, and that
   whenever `L * Li = 1` and `Ri * R = 1`, every retained singular-mode set `S` with positive
   weighted singular energy yields a rank-`≤ S.card` truncated-SVD semi-tied output patch strictly
   reducing weighted residual error (`strictPatch`).
6. **§6 Zipfian Water-Filling, Prefix Monotonicity, Native Conv Recovery & Exact Budget Witnesses
   (`water`, `tierOrder`, `prefix_feasible_monotone`, `segConjConv_exact_silu_identity`,
   `conv_recovery_and_candidates_exact`):**
   Proves global flattened-mode optimality for threshold-separated (`0 ≤ t`) top-energy mode sets,
   impossibility of two tokens (`b < a`) simultaneously weakly preferring strictly reversed shared
   tier distortions (`x < y`, common prices `p, c`: `a y + p ≤ a x + c` and `b x + c ≤ b y + p`,
   `tierOrder`), per-token prefix feasibility (for `0 ≤ w_i` and antitone spectra) and
   cross-token inclusion/rank monotonicity (for `0 ≤ w_i`, `0 ≤ e i j`, simultaneous nondecreasing
   importance `w i1 ≤ w i2`, and pointwise spectrum dominance `∀ j, e i1 j ≤ e i2 j`, in particular
   identical spectra), the exact-real scalar identity `siluAct x = (x / 2) * (1 + tanh (x / 2))`
   (complementing `Chord.V70.segConjConv4_silu_exact`), and axiom-free `decide` integer
   parameter-budget verification of native convolution recovery (`1,437,696` on `0.8B`, `2,555,904`
   on `4B`), `Qwen/Qwen3.5-0.8B` Candidates `A/B/C`, and `Qwen/Qwen3.5-4B` Candidates `4A/4B`.
-/

namespace Chord.V73.Sub5

open Finset Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73.Vocab

noncomputable section

/-! ## §1. Excess-NLL vs Forward-KL, Class Partition & Finite-Perturbation Fisher Sandwich -/

/-- Exact algebraic excess-NLL vs forward-KL identity `(∑ r_v log(p_v/q_v)) - (∑ p_v log(p_v/q_v))
= ∑ (r_v - p_v) log(p_v/q_v)` together with the `< 5%` threshold equivalence
`exp(D) < 1.05 ↔ D < log(21 / 20)` for any real `D` (instantiated at `D = NLL_S - NLL_T`). -/
theorem nll_kl_decomposition {V : ℕ} (r p q : Fin V → ℝ) (D : ℝ) :
    ((∑ v : Fin V, r v * Real.log (p v / q v)) - (∑ v : Fin V, p v * Real.log (p v / q v)) =
      ∑ v : Fin V, (r v - p v) * Real.log (p v / q v)) ∧
    (Real.exp D < 1 + 5 / 100 ↔ D < Real.log (21 / 20)) := by
  constructor
  · rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun v _ => by ring
  · have h21 : (0 : ℝ) < 21 / 20 := by norm_num
    have h105 : (1 : ℝ) + 5 / 100 = 21 / 20 := by norm_num
    rw [h105]
    exact ⟨fun h => by rw [← Real.log_exp D]; exact Real.log_lt_log (Real.exp_pos D) h,
      fun h => by rw [← Real.exp_log h21]; exact Real.exp_lt_exp.mpr h⟩

/-- Per-token generalized KL (Bregman) divergence `p_v log(p_v / q_v) - p_v + q_v`. -/
def tokenBregman {V : ℕ} (p q : Fin V → ℝ) (v : Fin V) : ℝ :=
  p v * Real.log (p v / q v) - p v + q v

/-- Exact nonnegative token-class KL decomposition: for any positive normalized distributions
`p, q` (`∀ v, 0 < p v`, `∀ v, 0 < q v`, `∑ p = 1`, `∑ q = 1`), every token contribution
`tokenBregman p q v` is nonnegative and summing over any class `S` and its complement `Sᶜ` yields
nonnegative class errors summing to exact KL `∑ v, p v * log(p v / q v)`. -/
theorem kl_class_partition_nonneg {V : ℕ} (p q : Fin V → ℝ)
    (hp : ∀ v, 0 < p v) (hq : ∀ v, 0 < q v)
    (hsp : ∑ v, p v = 1) (hsq : ∑ v, q v = 1)
    (S : Finset (Fin V)) :
    (∀ v, 0 ≤ tokenBregman p q v) ∧
    0 ≤ ∑ v ∈ S, tokenBregman p q v ∧
    0 ≤ ∑ v ∈ Sᶜ, tokenBregman p q v ∧
    (∑ v ∈ S, tokenBregman p q v) + (∑ v ∈ Sᶜ, tokenBregman p q v) =
      ∑ v, p v * Real.log (p v / q v) := by
  have hpt : ∀ v : Fin V, 0 ≤ tokenBregman p q v := by
    intro v
    unfold tokenBregman
    have hlog := Real.log_le_sub_one_of_pos (div_pos (hq v) (hp v))
    have hinv : Real.log (q v / p v) = -Real.log (p v / q v) := by
      rw [Real.log_div (hq v).ne' (hp v).ne', Real.log_div (hp v).ne' (hq v).ne']
      ring
    rw [hinv] at hlog
    have hmul := mul_le_mul_of_nonneg_left hlog (hp v).le
    have hcancel : p v * (q v / p v - 1) = q v - p v := by
      field_simp [(hp v).ne']
    linarith [hcancel]
  have htot : (∑ v : Fin V, tokenBregman p q v) = ∑ v, p v * Real.log (p v / q v) := by
    unfold tokenBregman
    simp_rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, hsp, hsq]
    ring
  refine ⟨hpt, Finset.sum_nonneg fun v _ => hpt v, Finset.sum_nonneg fun v _ => hpt v, ?_⟩
  rw [Finset.sum_add_sum_compl, htot]

private theorem softmaxVar_le_centered {V : ℕ} (hV : 0 < V) (z u : Fin V → ℝ) (c : ℝ) :
    softmaxVar z u ≤ ∑ v : Fin V, softmaxVec z v * (u v - c) ^ 2 := by
  let μ := softmaxMean z u
  have hsum1 : ∑ v : Fin V, softmaxVec z v = 1 := sum_softmaxVec_eq_one hV z
  have hcent : ∑ v : Fin V, softmaxVec z v * (u v - μ) = 0 := by
    have hs : ∀ v, softmaxVec z v * (u v - μ) = softmaxVec z v * u v - softmaxVec z v * μ :=
      fun v => by ring
    simp_rw [hs, Finset.sum_sub_distrib, ← Finset.sum_mul, hsum1, one_mul]
    dsimp only [μ, softmaxMean]; ring
  have hexp :
      (∑ v : Fin V, softmaxVec z v * (u v - c) ^ 2) =
        softmaxVar z u + (μ - c) ^ 2 := by
    have hpt : ∀ v, softmaxVec z v * (u v - c) ^ 2 =
        softmaxVec z v * (u v - μ) ^ 2 + 2 * (μ - c) * (softmaxVec z v * (u v - μ)) +
          softmaxVec z v * (μ - c) ^ 2 := fun v => by ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hsum1, one_mul,
      hcent]
    unfold softmaxVar
    dsimp only [μ]
    ring
  linarith [sq_nonneg (μ - c)]

/-- Exact finite-perturbation KL-vs-Fisher variance sandwich (`0 < V`): if logit perturbation `u`
has oscillation `R = max_v u_v - min_v u_v`, then
`exp(-R)/2 * Var_{softmax(z)}(u) ≤ klSoftmax z (z + u) ≤ exp(R)/2 * Var_{softmax(z)}(u)`. -/
theorem logit_oscillation_kl_sandwich {V : ℕ} (hV : 0 < V) (z u : Fin V → ℝ) :
    let hne : (Finset.univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, Finset.mem_univ _⟩
    let R : ℝ := Finset.univ.sup' hne u - Finset.univ.inf' hne u
    Real.exp (-R) / 2 * softmaxVar z u ≤ klSoftmax z (z + u) ∧
    klSoftmax z (z + u) ≤ Real.exp R / 2 * softmaxVar z u := by
  intro hne R
  let uMax : ℝ := Finset.univ.sup' hne u
  let uMin : ℝ := Finset.univ.inf' hne u
  have hu_bounds : ∀ v : Fin V, uMin ≤ u v ∧ u v ≤ uMax := fun v =>
    ⟨Finset.inf'_le (f := u) (Finset.mem_univ v), Finset.le_sup' (f := u) (Finset.mem_univ v)⟩
  have hR_nn : 0 ≤ R := by
    have h0 := hu_bounds ⟨0, hV⟩
    dsimp only [R]; linarith
  have hratio : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ v : Fin V,
      Real.exp (-R) * softmaxVec z v ≤ softmaxVec (z + t • u) v ∧
      softmaxVec (z + t • u) v ≤ Real.exp R * softmaxVec z v := by
    intro t ht v
    have hZ0 : 0 < ∑ w : Fin V, Real.exp (z w) := by
      exact Finset.sum_pos (fun w _ => Real.exp_pos _) hne
    have hZt : 0 < ∑ w : Fin V, Real.exp ((z + t • u) w) := by
      exact Finset.sum_pos (fun w _ => Real.exp_pos _) hne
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
      rw [Finset.mul_sum]; exact Finset.sum_le_sum fun w _ => hpt_lo w
    have hZ_hi : (∑ w : Fin V, Real.exp ((z + t • u) w)) ≤
        Real.exp (t * uMax) * (∑ w : Fin V, Real.exp (z w)) := by
      rw [Finset.mul_sum]; exact Finset.sum_le_sum fun w _ => hpt_hi w
    have htR_lo : Real.exp (-R) ≤ Real.exp (t * uMin) / Real.exp (t * uMax) := by
      rw [← Real.exp_sub]
      apply Real.exp_le_exp.mpr
      have h1 : t * (uMax - uMin) ≤ R := by
        dsimp only [R]; nlinarith [ht.2, hR_nn]
      linarith
    have htR_hi : Real.exp (t * uMax) / Real.exp (t * uMin) ≤ Real.exp R := by
      rw [← Real.exp_sub]
      apply Real.exp_le_exp.mpr
      have h1 : t * (uMax - uMin) ≤ R := by
        dsimp only [R]; nlinarith [ht.2, hR_nn]
      linarith
    constructor
    · unfold softmaxVec
      have h1 : (Real.exp (t * uMin) / Real.exp (t * uMax)) *
            (Real.exp (z v) / ∑ w, Real.exp (z w)) ≤
          Real.exp ((z + t • u) v) / ∑ w, Real.exp ((z + t • u) w) := by
        rw [div_mul_div_comm, div_le_div_iff₀
          (mul_pos (Real.exp_pos _) hZ0) hZt]
        have hm := mul_le_mul (hpt_lo v) hZ_hi hZt.le (Real.exp_pos _).le
        nlinarith [hm]
      exact (mul_le_mul_of_nonneg_right htR_lo
        (div_nonneg (Real.exp_pos _).le hZ0.le)).trans h1
    · unfold softmaxVec
      have h1 : Real.exp ((z + t • u) v) / ∑ w, Real.exp ((z + t • u) w) ≤
          (Real.exp (t * uMax) / Real.exp (t * uMin)) *
            (Real.exp (z v) / ∑ w, Real.exp (z w)) := by
        rw [div_mul_div_comm, div_le_div_iff₀ hZt (mul_pos (Real.exp_pos _) hZ0)]
        have hm := mul_le_mul (hpt_hi v) hZ_lo
          (mul_nonneg (Real.exp_pos _).le hZ0.le) (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)
        nlinarith [hm]
      exact h1.trans (mul_le_mul_of_nonneg_right htR_hi
        (div_nonneg (Real.exp_pos _).le hZ0.le))
  have hvar_bounds : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      Real.exp (-R) * softmaxVar z u ≤ softmaxVar (z + t • u) u ∧
      softmaxVar (z + t • u) u ≤ Real.exp R * softmaxVar z u := by
    intro t ht
    constructor
    · calc Real.exp (-R) * softmaxVar z u
          ≤ Real.exp (-R) * ∑ v, softmaxVec z v * (u v - softmaxMean (z + t • u) u) ^ 2 :=
            mul_le_mul_of_nonneg_left (softmaxVar_le_centered hV z u _) (Real.exp_pos _).le
        _ = ∑ v, (Real.exp (-R) * softmaxVec z v) * (u v - softmaxMean (z + t • u) u) ^ 2 := by
            rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun v _ => by ring
        _ ≤ ∑ v, softmaxVec (z + t • u) v * (u v - softmaxMean (z + t • u) u) ^ 2 :=
            Finset.sum_le_sum fun v _ =>
              mul_le_mul_of_nonneg_right (hratio t ht v).1 (sq_nonneg _)
        _ = softmaxVar (z + t • u) u := rfl
    · calc softmaxVar (z + t • u) u
          ≤ ∑ v, softmaxVec (z + t • u) v * (u v - softmaxMean z u) ^ 2 :=
            softmaxVar_le_centered hV (z + t • u) u _
        _ ≤ ∑ v, (Real.exp R * softmaxVec z v) * (u v - softmaxMean z u) ^ 2 :=
            Finset.sum_le_sum fun v _ =>
              mul_le_mul_of_nonneg_right (hratio t ht v).2 (sq_nonneg _)
        _ = Real.exp R * softmaxVar z u := by
            unfold softmaxVar; rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun v _ => by ring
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
    exact hnum.div hden fun t => (Finset.sum_pos (fun w _ => Real.exp_pos _) hne).ne'
  have hcont_mean : Continuous (fun t : ℝ => softmaxMean (z + t • u) u) :=
    continuous_finsetSum _ fun v _ => (hcont_soft v).mul continuous_const
  have hcont_var : Continuous (fun t : ℝ => softmaxVar (z + t • u) u) :=
    continuous_finsetSum _ fun v _ =>
      (hcont_soft v).mul ((continuous_const.sub hcont_mean).pow 2)
  have hcont_f : Continuous (fun t : ℝ => (1 - t) * softmaxVar (z + t • u) u) :=
    (continuous_const.sub continuous_id).mul hcont_var
  have hint_f : IntervalIntegrable (fun t : ℝ => (1 - t) * softmaxVar (z + t • u) u)
      MeasureTheory.volume 0 1 := hcont_f.intervalIntegrable 0 1
  have hint_lin (c : ℝ) : IntervalIntegrable (fun t : ℝ => (1 - t) * c)
      MeasureTheory.volume 0 1 :=
    ((continuous_const.sub continuous_id).mul continuous_const).intervalIntegrable 0 1
  have heval_lin (c : ℝ) : (∫ t in (0 : ℝ)..1, (1 - t) * c) = c / 2 := by
    rw [intervalIntegral.integral_mul_const]
    have h1 : (∫ t in (0 : ℝ)..1, (1 : ℝ) - t) = (1 : ℝ) / 2 := by
      have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1,
          HasDerivAt (fun x : ℝ => x - x ^ 2 / 2) (1 - t) t := by
        intro t _
        have hsq : HasDerivAt (fun x : ℝ => x ^ 2 / 2) ((2 * t ^ (2 - 1)) / 2) t :=
          (hasDerivAt_pow 2 t).div_const 2
        have hsub := (hasDerivAt_id t).sub hsq
        have heq : 1 - 2 * t ^ (2 - 1) / 2 = 1 - t := by ring
        rwa [heq] at hsub
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
        ((continuous_const.sub continuous_id).intervalIntegrable 0 1)]
      norm_num
    rw [h1]; ring
  rw [pathIntegral hV z u]
  constructor
  · have hlo := intervalIntegral.integral_mono_on (by norm_num : (0 : ℝ) ≤ 1)
      (hint_lin (Real.exp (-R) * softmaxVar z u)) hint_f fun t ht =>
      mul_le_mul_of_nonneg_left (hvar_bounds t ht).1 (by linarith [ht.2])
    rw [heval_lin] at hlo
    linarith
  · have hhi := intervalIntegral.integral_mono_on (by norm_num : (0 : ℝ) ≤ 1)
      hint_f (hint_lin (Real.exp R * softmaxVar z u)) fun t ht =>
      mul_le_mul_of_nonneg_left (hvar_bounds t ht).2 (by linarith [ht.2])
    rw [heval_lin] at hhi
    linarith

/-! ## §2. Softmax Gauge Invariance & Exact Matrix Pythagorean Energy Decomposition -/

/-- Exact softmax invariance under uniform additive logit shift `z ↦ c + z`. -/
theorem gauge {V : ℕ} (z : Fin V → ℝ) (c : ℝ) :
    softmaxVec (fun i => c + z i) = softmaxVec z := by
  funext i
  simp only [softmaxVec, Real.exp_add, ← Finset.mul_sum]
  exact mul_div_mul_left _ _ (Real.exp_ne_zero c)

/-- Exact forward-KL invariance under independent uniform logit shifts on teacher and student. -/
theorem gaugeKL {V : ℕ} (z y : Fin V → ℝ) (c e : ℝ) :
    klSoftmax (fun i => c + z i) (fun i => e + y i) = klSoftmax z y := by
  unfold klSoftmax
  rw [gauge, gauge]

/-- Scalar weighted Pythagorean decomposition around the weighted mean `a`:
`∑ p_i x_i² = ∑ p_i (x_i - a)² + (∑ p_i) a²`. -/
theorem energy {V : ℕ} (p x : Fin V → ℝ) (a : ℝ)
    (ha : ∑ i, p i * x i = (∑ i, p i) * a) :
    ∑ i, p i * x i ^ 2 = (∑ i, p i * (x i - a) ^ 2) + (∑ i, p i) * a ^ 2 := by
  have h (i : Fin V) :
      p i * (x i - a) ^ 2 = p i * x i ^ 2 - p i * x i * (2 * a) + p i * a ^ 2 := by
    ring
  simp_rw [h, sum_add_distrib, sum_sub_distrib, ← sum_mul, ha]
  ring

/-- Matrix-level softmax gauge-centering energy theorem: subtracting the `p`-weighted mean row `μ`
from embedding table `E` (`E_c v j = E v j - μ j`) preserves `softmaxVec (E_c.mulVec h)`
identically for every hidden state `h`, satisfies the exact weighted-trace Pythagorean identity
`∑_v p_v ‖(E R)_v‖² = ∑_v p_v ‖(E_c R)_v‖² + (∑_v p_v) ‖Rᵀ μ‖²`, and strictly reduces weighted
energy whenever `0 < ∑_v p_v` and `0 < ‖Rᵀ μ‖²`. -/
theorem matrix_gauge_energy {V d k : ℕ} (E : Rect V d) (R : Rect d k)
    (p : Fin V → ℝ) (μ : Fin d → ℝ)
    (hμ : ∀ l : Fin d, ∑ v : Fin V, p v * E v l = (∑ v : Fin V, p v) * μ l) :
    let Ec : Rect V d := fun v l => E v l - μ l
    (∀ h : Fin d → ℝ, softmaxVec (Ec.mulVec h) = softmaxVec (E.mulVec h)) ∧
    (∑ v : Fin V, p v * ∑ j : Fin k, (E * R) v j ^ 2) =
      (∑ v : Fin V, p v * ∑ j : Fin k, (Ec * R) v j ^ 2) +
      (∑ v : Fin V, p v) * (∑ j : Fin k, (R.transpose.mulVec μ) j ^ 2) ∧
    (0 < ∑ v : Fin V, p v →
      0 < ∑ j : Fin k, (R.transpose.mulVec μ) j ^ 2 →
      (∑ v : Fin V, p v * ∑ j : Fin k, (Ec * R) v j ^ 2) <
        (∑ v : Fin V, p v * ∑ j : Fin k, (E * R) v j ^ 2)) := by
  intro Ec
  have hsoft : ∀ h : Fin d → ℝ, softmaxVec (Ec.mulVec h) = softmaxVec (E.mulVec h) := by
    intro h
    have hshift : Ec.mulVec h = fun v => -(∑ l : Fin d, μ l * h l) + E.mulVec h v := by
      funext v
      simp only [Matrix.mulVec, dotProduct, Ec, sub_mul, Finset.sum_sub_distrib]
      ring
    rw [hshift, gauge]
  have hcoord : ∀ j : Fin k,
      ∑ v : Fin V, p v * (E * R) v j ^ 2 =
        (∑ v : Fin V, p v * (Ec * R) v j ^ 2) +
        (∑ v : Fin V, p v) * (R.transpose.mulVec μ) j ^ 2 := by
    intro j
    have hmean_j : ∑ v : Fin V, p v * (E * R) v j =
        (∑ v : Fin V, p v) * (R.transpose.mulVec μ) j := by
      simp only [Matrix.mul_apply, Matrix.mulVec, dotProduct, Matrix.transpose_apply]
      calc ∑ v : Fin V, p v * ∑ l : Fin d, E v l * R l j
          = ∑ v : Fin V, ∑ l : Fin d, (p v * E v l) * R l j := by
              refine Finset.sum_congr rfl fun v _ => ?_
              rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
        _ = ∑ l : Fin d, (∑ v : Fin V, p v * E v l) * R l j := by
              rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun l _ => (Finset.sum_mul _ _ _).symm
        _ = ∑ l : Fin d, ((∑ v : Fin V, p v) * μ l) * R l j :=
              Finset.sum_congr rfl fun l _ => by rw [hμ l]
        _ = (∑ v : Fin V, p v) * ∑ l : Fin d, R l j * μ l := by
              rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
    have hdiff : ∀ v : Fin V, (Ec * R) v j = (E * R) v j - (R.transpose.mulVec μ) j := by
      intro v
      simp only [Matrix.mul_apply, Matrix.mulVec, dotProduct, Matrix.transpose_apply]
      have hsub : ∀ l : Fin d, Ec v l * R l j = E v l * R l j - R l j * μ l :=
        fun l => by dsimp only [Ec]; ring
      simp_rw [hsub, Finset.sum_sub_distrib]
    have h1 := energy p (fun v => (E * R) v j) ((R.transpose.mulVec μ) j) hmean_j
    simp_rw [hdiff]
    exact h1
  have hmat :
      (∑ v : Fin V, p v * ∑ j : Fin k, (E * R) v j ^ 2) =
        (∑ v : Fin V, p v * ∑ j : Fin k, (Ec * R) v j ^ 2) +
        (∑ v : Fin V, p v) * (∑ j : Fin k, (R.transpose.mulVec μ) j ^ 2) := by
    have lhs_swap :
        (∑ v : Fin V, p v * ∑ j : Fin k, (E * R) v j ^ 2) =
          ∑ j : Fin k, ∑ v : Fin V, p v * (E * R) v j ^ 2 := by
      simp_rw [Finset.mul_sum]; exact Finset.sum_comm
    have rhs_swap :
        (∑ v : Fin V, p v * ∑ j : Fin k, (Ec * R) v j ^ 2) =
          ∑ j : Fin k, ∑ v : Fin V, p v * (Ec * R) v j ^ 2 := by
      simp_rw [Finset.mul_sum]; exact Finset.sum_comm
    rw [lhs_swap, rhs_swap, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => hcoord j
  refine ⟨hsoft, hmat, ?_⟩
  intro hp_pos hμ_pos
  linarith [mul_pos hp_pos hμ_pos]

/-! ## §3. Single-Row Restoration Gain, Closed-Form Marginal Bias, MM Majorizer & Radial Scale -/

private theorem klSoftmax_add_sub {V : ℕ} (hV : 0 < V) (z s u : Fin V → ℝ) :
    klSoftmax z (s + u) - klSoftmax z s =
      Real.log (∑ v : Fin V, softmaxVec s v * Real.exp (u v)) -
        ∑ v : Fin V, softmaxVec z v * u v := by
  have hne : (Finset.univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, Finset.mem_univ _⟩
  have hZs : 0 < ∑ v : Fin V, Real.exp (s v) := Finset.sum_pos (fun v _ => Real.exp_pos _) hne
  have hZsu : 0 < ∑ v : Fin V, Real.exp ((s + u) v) :=
    Finset.sum_pos (fun v _ => Real.exp_pos _) hne
  have hratio : (∑ v : Fin V, softmaxVec s v * Real.exp (u v)) =
      (∑ v : Fin V, Real.exp ((s + u) v)) / (∑ v : Fin V, Real.exp (s v)) := by
    unfold softmaxVec
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun v _ => ?_
    simp only [Pi.add_apply, Real.exp_add]
    ring
  rw [hratio, Real.log_div hZsu.ne' hZs.ne']
  unfold klSoftmax
  have hterm : ∀ v : Fin V,
      softmaxVec z v * Real.log (softmaxVec z v / softmaxVec (s + u) v) -
        softmaxVec z v * Real.log (softmaxVec z v / softmaxVec s v) =
        softmaxVec z v * (Real.log (∑ w, Real.exp ((s + u) w)) -
          Real.log (∑ w, Real.exp (s w))) -
        softmaxVec z v * u v := by
    intro v
    have hp := softmaxVec_pos hV z v
    have hq := softmaxVec_pos hV s v
    have hqu := softmaxVec_pos hV (s + u) v
    rw [Real.log_div hp.ne' hqu.ne', Real.log_div hp.ne' hq.ne']
    have hlogs : Real.log (softmaxVec s v) = s v - Real.log (∑ w, Real.exp (s w)) := by
      unfold softmaxVec
      rw [Real.log_div (Real.exp_pos _).ne' hZs.ne', Real.log_exp]
    have hlogsu : Real.log (softmaxVec (s + u) v) =
        (s + u) v - Real.log (∑ w, Real.exp ((s + u) w)) := by
      unfold softmaxVec
      rw [Real.log_div (Real.exp_pos _).ne' hZsu.ne', Real.log_exp]
    rw [hlogs, hlogsu, Pi.add_apply]
    ring
  rw [← Finset.sum_sub_distrib]
  simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, sum_softmaxVec_eq_one hV z, one_mul]

/-- Exact signed single-row KL change (`0 < V`): shifting a single student token logit `v0` by
`a` satisfies `klSoftmax z s - klSoftmax z s' = p_{v0} * a - log(1 + q_{v0} * (exp a - 1))`
(positive when the shift improves KL, and negative for adverse shifts). -/
theorem singleRow_kl_restoration_gain {V : ℕ} (hV : 0 < V)
    (z s : Fin V → ℝ) (v0 : Fin V) (a : ℝ) :
    klSoftmax z s - klSoftmax z (Function.update s v0 (s v0 + a)) =
      softmaxVec z v0 * a - Real.log (1 + softmaxVec s v0 * (Real.exp a - 1)) := by
  let u : Fin V → ℝ := fun v => if v = v0 then a else 0
  have hupd : Function.update s v0 (s v0 + a) = s + u := by
    funext v
    by_cases hv : v = v0
    · subst hv; simp [u]
    · simp [u, hv]
  rw [hupd]
  have hdiff := klSoftmax_add_sub hV z s u
  have hsum_u : (∑ v : Fin V, softmaxVec z v * u v) = softmaxVec z v0 * a := by
    rw [Finset.sum_eq_single v0]
    · simp [u]
    · intro v _ hv; simp [u, hv]
    · intro h; exact absurd (Finset.mem_univ v0) h
  have hsum_exp : (∑ v : Fin V, softmaxVec s v * Real.exp (u v)) =
      1 + softmaxVec s v0 * (Real.exp a - 1) := by
    have hsplit : ∀ v : Fin V, softmaxVec s v * Real.exp (u v) =
        softmaxVec s v + if v = v0 then softmaxVec s v0 * (Real.exp a - 1) else 0 := by
      intro v
      by_cases hv : v = v0
      · subst hv; simp [u]; ring
      · simp [u, hv]
    simp_rw [hsplit, Finset.sum_add_distrib, sum_softmaxVec_eq_one hV s]
    simp
  rw [hsum_u, hsum_exp] at hdiff
  linarith

/-- Separable exponential majorization upper bound (`mmBound`) for parallel affine/bias tail
calibration across `n` contexts and `v` vocabulary rows (given nonnegative weights `0 ≤ w i`,
normalized probabilities `∑ j, q i j = 1`, and positive partition terms `0 < ∑ j, q i j exp(u i j)`). -/
theorem mmBound {n v : ℕ}
    (w : Fin n → ℝ) (hw : ∀ i, 0 ≤ w i)
    (p q u : Fin n → Fin v → ℝ)
    (hq : ∀ i, ∑ j, q i j = 1)
    (hz : ∀ i, 0 < ∑ j, q i j * Real.exp (u i j)) :
    (∑ i, w i *
      (Real.log (∑ j, q i j * Real.exp (u i j)) -
        ∑ j, p i j * u i j)) ≤
    ∑ j, ∑ i, w i *
      (q i j * (Real.exp (u i j) - 1) -
        p i j * u i j) := by
  rw [sum_comm (s := (univ : Finset (Fin v)))]
  refine sum_le_sum fun i _ => ?_
  rw [← mul_sum]
  simp only [mul_sub, mul_one, sum_sub_distrib, hq i]
  have h := mul_le_mul_of_nonneg_left
    (Real.log_le_sub_one_of_pos (hz i)) (hw i)
  rw [mul_sub, mul_one] at h
  exact sub_le_sub h le_rfl

private theorem marginal_pos_and_sum {N V : ℕ} (hV : 0 < V)
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1)
    (z : Fin N → Fin V → ℝ) :
    (∀ v, 0 < ∑ i, w i * softmaxVec (z i) v) ∧
    (∑ v, ∑ i, w i * softmaxVec (z i) v) = 1 := by
  have hex : ∃ i0 : Fin N, 0 < w i0 := by
    by_contra hno
    push Not at hno
    have h0 : ∑ i : Fin N, w i = 0 :=
      Finset.sum_eq_zero fun i _ => le_antisymm (hno i) (hw i)
    linarith
  obtain ⟨i0, hi0⟩ := hex
  constructor
  · intro v
    exact Finset.sum_pos'
      (fun i _ => mul_nonneg (hw i) (softmaxVec_pos hV (z i) v).le)
      ⟨i0, Finset.mem_univ i0, mul_pos hi0 (softmaxVec_pos hV (z i0) v)⟩
  · rw [Finset.sum_comm]
    calc ∑ i : Fin N, ∑ v : Fin V, w i * softmaxVec (z i) v
        = ∑ i : Fin N, w i * ∑ v : Fin V, softmaxVec (z i) v :=
            Finset.sum_congr rfl fun i _ => (Finset.mul_sum _ _ _).symm
      _ = ∑ i : Fin N, w i :=
            Finset.sum_congr rfl fun i _ => by rw [sum_softmaxVec_eq_one hV (z i), mul_one]
      _ = 1 := hsw

private theorem kl_pos_of_ne {V : ℕ} (P Q : Fin V → ℝ)
    (hP : ∀ v, 0 < P v) (hQ : ∀ v, 0 < Q v)
    (hsP : ∑ v, P v = 1) (hsQ : ∑ v, Q v = 1) (hne : P ≠ Q) :
    0 < ∑ v : Fin V, P v * Real.log (P v / Q v) := by
  obtain ⟨v0, hv0⟩ := Function.ne_iff.mp hne
  have hge := (kl_class_partition_nonneg P Q hP hQ hsP hsQ Finset.univ).1
  have hlt0 : 0 < tokenBregman P Q v0 := by
    unfold tokenBregman
    have hne1 : Q v0 / P v0 ≠ 1 := by
      intro h1
      exact hv0 ((div_eq_one_iff_eq (hP v0).ne').mp h1).symm
    have hlog := Real.log_lt_sub_one_of_pos (div_pos (hQ v0) (hP v0)) hne1
    have hinv : Real.log (Q v0 / P v0) = -Real.log (P v0 / Q v0) := by
      rw [Real.log_div (hQ v0).ne' (hP v0).ne', Real.log_div (hP v0).ne' (hQ v0).ne']
      ring
    rw [hinv] at hlog
    have hmul := mul_lt_mul_of_pos_left hlog (hP v0)
    have hcancel : P v0 * (Q v0 / P v0 - 1) = Q v0 - P v0 := by
      field_simp [(hP v0).ne']
    linarith [hcancel]
  have hsum_pos : 0 < ∑ v : Fin V, tokenBregman P Q v :=
    Finset.sum_pos' (fun v _ => hge v) ⟨v0, Finset.mem_univ v0, hlt0⟩
  have heq : (∑ v : Fin V, tokenBregman P Q v) = ∑ v : Fin V, P v * Real.log (P v / Q v) := by
    unfold tokenBregman
    simp_rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, hsP, hsQ]
    ring
  linarith

/-- Closed-form marginal logit bias theorem (`0 < V`, nonnegative normalized context weights
`0 ≤ w i` with `∑ i, w i = 1`): setting `b_v = log(P_v / Q_v)` from the teacher and student average
marginals `P, Q` guarantees `K(s + b) ≤ K(s) - D_KL(P ‖ Q)` on the weighted calibration
distribution (with strict fitted-KL reduction `K(s + b) < K(s)` whenever `P ≠ Q`; equality in the
quantitative upper bound `K(s + b) = K(s) - D_KL(P ‖ Q)` can still be attained). -/
theorem marginal_bias_kl_drop {N V : ℕ} (hV : 0 < V)
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1)
    (z s : Fin N → Fin V → ℝ) :
    let P : Fin V → ℝ := fun v => ∑ i : Fin N, w i * softmaxVec (z i) v
    let Q : Fin V → ℝ := fun v => ∑ i : Fin N, w i * softmaxVec (s i) v
    let b : Fin V → ℝ := fun v => Real.log (P v / Q v)
    (0 ≤ ∑ v : Fin V, P v * Real.log (P v / Q v)) ∧
    (∑ i : Fin N, w i * klSoftmax (z i) (s i + b)) ≤
      (∑ i : Fin N, w i * klSoftmax (z i) (s i)) -
        (∑ v : Fin V, P v * Real.log (P v / Q v)) ∧
    (P ≠ Q →
      (∑ i : Fin N, w i * klSoftmax (z i) (s i + b)) <
        (∑ i : Fin N, w i * klSoftmax (z i) (s i))) := by
  intro P Q b
  obtain ⟨hP_pos, hP_sum⟩ := marginal_pos_and_sum hV w hw hsw z
  obtain ⟨hQ_pos, hQ_sum⟩ := marginal_pos_and_sum hV w hw hsw s
  have hkl_nn : 0 ≤ ∑ v : Fin V, P v * Real.log (P v / Q v) := by
    have h := kl_class_partition_nonneg P Q hP_pos hQ_pos hP_sum hQ_sum Finset.univ
    linarith [h.2.1, h.2.2.1, h.2.2.2]
  have hne : (Finset.univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, Finset.mem_univ _⟩
  have hdrop : (∑ i : Fin N, w i * klSoftmax (z i) (s i + b)) -
      (∑ i : Fin N, w i * klSoftmax (z i) (s i)) ≤
      -(∑ v : Fin V, P v * Real.log (P v / Q v)) := by
    have hlhs :
        (∑ i : Fin N, w i * klSoftmax (z i) (s i + b)) -
          (∑ i : Fin N, w i * klSoftmax (z i) (s i)) =
        ∑ i : Fin N, w i * (Real.log (∑ v, softmaxVec (s i) v * Real.exp (b v)) -
          ∑ v, softmaxVec (z i) v * b v) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← mul_sub, klSoftmax_add_sub hV (z i) (s i) b]
    rw [hlhs]
    have hmm := mmBound w hw (fun i => softmaxVec (z i)) (fun i => softmaxVec (s i))
      (fun _ => b) (fun i => sum_softmaxVec_eq_one hV (s i))
      (fun i => Finset.sum_pos
        (fun v _ => mul_pos (softmaxVec_pos hV (s i) v) (Real.exp_pos _)) hne)
    have hrhs :
        (∑ v : Fin V, ∑ i : Fin N,
          w i * (softmaxVec (s i) v * (Real.exp (b v) - 1) - softmaxVec (z i) v * b v)) =
        -(∑ v : Fin V, P v * Real.log (P v / Q v)) := by
      have hinner : ∀ v : Fin V,
          (∑ i : Fin N,
            w i * (softmaxVec (s i) v * (Real.exp (b v) - 1) - softmaxVec (z i) v * b v)) =
          (P v - Q v) - P v * Real.log (P v / Q v) := by
        intro v
        have hrew : ∀ i : Fin N,
            w i * (softmaxVec (s i) v * (Real.exp (b v) - 1) - softmaxVec (z i) v * b v) =
            (w i * softmaxVec (s i) v) * (Real.exp (b v) - 1) -
              (w i * softmaxVec (z i) v) * b v := fun i => by ring
        simp_rw [hrew, Finset.sum_sub_distrib, ← Finset.sum_mul]
        change Q v * (Real.exp (Real.log (P v / Q v)) - 1) - P v * Real.log (P v / Q v) = _
        have hpos_div : 0 < P v / Q v := div_pos (hP_pos v) (hQ_pos v)
        rw [Real.exp_log hpos_div, mul_sub, mul_div_cancel₀ _ (hQ_pos v).ne', mul_one]
      simp_rw [hinner, Finset.sum_sub_distrib]
      have hPs : ∑ v : Fin V, P v = 1 := hP_sum
      have hQs : ∑ v : Fin V, Q v = 1 := hQ_sum
      linarith [hPs, hQs]
    linarith [hmm, hrhs]
  refine ⟨hkl_nn, by linarith, ?_⟩
  intro hnePQ
  linarith [hdrop, kl_pos_of_ne P Q hP_pos hQ_pos hP_sum hQ_sum hnePQ]

/-- Head-preserving tail-only marginal logit bias theorem (`0 < V`, nonnegative normalized context
weights `0 ≤ w i` with `∑ i, w i = 1`, nonempty head `H.Nonempty`): keeping `b_tail v = 0` on
every exact head token `v ∈ H` and setting `b_tail v = log(P_v / Q_v) - log(P_H / Q_H)` on every
tail token `v ∉ H` leaves head logits unchanged and guarantees `K(s + b_tail) ≤ K(s) - coarseKL`
(where equality in this quantitative upper bound `K(s + b_tail) = K(s) - coarseKL` can be
attained), with nonnegative head-collapsed coarse divergence
`coarseKL = P_H log(P_H / Q_H) + ∑_{v ∈ Hᶜ} P_v log(P_v / Q_v)` that is strictly positive (giving
strict fitted-KL reduction `K(s + b_tail) < K(s)`) whenever `P_H ≠ Q_H` or some tail marginal
`v ∈ Hᶜ` differs (differences solely within `H` that preserve `P_H = Q_H` yield `coarseKL = 0`
and unchanged fitted KL). -/
theorem tail_marginal_bias_kl_drop {N V : ℕ} (hV : 0 < V)
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1)
    (z s : Fin N → Fin V → ℝ) (H : Finset (Fin V)) (hH : H.Nonempty) :
    let P : Fin V → ℝ := fun v => ∑ i : Fin N, w i * softmaxVec (z i) v
    let Q : Fin V → ℝ := fun v => ∑ i : Fin N, w i * softmaxVec (s i) v
    let PH : ℝ := ∑ v ∈ H, P v
    let QH : ℝ := ∑ v ∈ H, Q v
    let bTail : Fin V → ℝ := fun v =>
      if v ∈ H then 0 else Real.log (P v / Q v) - Real.log (PH / QH)
    let coarseKL : ℝ := PH * Real.log (PH / QH) + ∑ v ∈ Hᶜ, P v * Real.log (P v / Q v)
    (∀ v ∈ H, bTail v = 0) ∧
    0 ≤ coarseKL ∧
    (∑ i : Fin N, w i * klSoftmax (z i) (s i + bTail)) ≤
      (∑ i : Fin N, w i * klSoftmax (z i) (s i)) - coarseKL ∧
    ((PH ≠ QH ∨ ∃ v ∈ Hᶜ, P v ≠ Q v) →
      0 < coarseKL ∧
      (∑ i : Fin N, w i * klSoftmax (z i) (s i + bTail)) <
        (∑ i : Fin N, w i * klSoftmax (z i) (s i))) := by
  intro P Q PH QH bTail coarseKL
  obtain ⟨hP_pos, hP_sum⟩ := marginal_pos_and_sum hV w hw hsw z
  obtain ⟨hQ_pos, hQ_sum⟩ := marginal_pos_and_sum hV w hw hsw s
  have hPH_pos : 0 < PH := Finset.sum_pos (fun v _ => hP_pos v) hH
  have hQH_pos : 0 < QH := Finset.sum_pos (fun v _ => hQ_pos v) hH
  have hne : (Finset.univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, Finset.mem_univ _⟩
  have hhead0 : ∀ v ∈ H, bTail v = 0 := fun v hv => by simp [bTail, hv]
  have hscalar_breg_pos : ∀ a b : ℝ, 0 < a → 0 < b → a ≠ b →
      0 < a * Real.log (a / b) - a + b := by
    intro a b ha hb hab
    have hne1 : b / a ≠ 1 := fun h1 => hab ((div_eq_one_iff_eq ha.ne').mp h1).symm
    have hlog := Real.log_lt_sub_one_of_pos (div_pos hb ha) hne1
    have hinv : Real.log (b / a) = -Real.log (a / b) := by
      rw [Real.log_div hb.ne' ha.ne', Real.log_div ha.ne' hb.ne']; ring
    rw [hinv] at hlog
    have hmul := mul_lt_mul_of_pos_left hlog ha
    have hcancel : a * (b / a - 1) = b - a := by field_simp [ha.ne']
    linarith [hcancel]
  have hH_breg : 0 ≤ PH * Real.log (PH / QH) - PH + QH := by
    have hlog := Real.log_le_sub_one_of_pos (div_pos hQH_pos hPH_pos)
    have hinv : Real.log (QH / PH) = -Real.log (PH / QH) := by
      rw [Real.log_div hQH_pos.ne' hPH_pos.ne', Real.log_div hPH_pos.ne' hQH_pos.ne']
      ring
    rw [hinv] at hlog
    have hmul := mul_le_mul_of_nonneg_left hlog hPH_pos.le
    have hcancel : PH * (QH / PH - 1) = QH - PH := by field_simp [hPH_pos.ne']
    linarith [hcancel]
  have hkp := kl_class_partition_nonneg P Q hP_pos hQ_pos hP_sum hQ_sum H
  have hP_split : PH + ∑ v ∈ Hᶜ, P v = 1 := by
    dsimp only [PH]; rw [Finset.sum_add_sum_compl, hP_sum]
  have hQ_split : QH + ∑ v ∈ Hᶜ, Q v = 1 := by
    dsimp only [QH]; rw [Finset.sum_add_sum_compl, hQ_sum]
  have hcoarse_eq : coarseKL =
      (PH * Real.log (PH / QH) - PH + QH) + ∑ v ∈ Hᶜ, tokenBregman P Q v := by
    have htail_eq : (∑ v ∈ Hᶜ, tokenBregman P Q v) =
        (∑ v ∈ Hᶜ, P v * Real.log (P v / Q v)) - (∑ v ∈ Hᶜ, P v) + (∑ v ∈ Hᶜ, Q v) := by
      unfold tokenBregman
      simp_rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    dsimp only [coarseKL]
    linarith [htail_eq, hP_split, hQ_split]
  have hcoarse_nn : 0 ≤ coarseKL := by
    rw [hcoarse_eq]
    exact add_nonneg hH_breg hkp.2.2.1
  let c : ℝ := Real.log (PH / QH)
  let u : Fin V → ℝ := fun v => if v ∈ H then Real.log (PH / QH) else Real.log (P v / Q v)
  have hshift_eq : ∀ i : Fin N, klSoftmax (z i) (s i + bTail) = klSoftmax (z i) (s i + u) := by
    intro i
    have hsu : s i + u = fun v => c + (s i + bTail) v := by
      funext v
      by_cases hv : v ∈ H
      · simp [u, bTail, c, hv]; ring
      · simp [u, bTail, c, hv]; ring
    rw [hsu]
    have h0 : z i = fun v => 0 + z i v := by funext v; ring
    conv_rhs => rw [h0]
    rw [gaugeKL]
  have hdrop : (∑ i : Fin N, w i * klSoftmax (z i) (s i + u)) -
      (∑ i : Fin N, w i * klSoftmax (z i) (s i)) ≤ -coarseKL := by
    have hlhs :
        (∑ i : Fin N, w i * klSoftmax (z i) (s i + u)) -
          (∑ i : Fin N, w i * klSoftmax (z i) (s i)) =
        ∑ i : Fin N, w i * (Real.log (∑ v, softmaxVec (s i) v * Real.exp (u v)) -
          ∑ v, softmaxVec (z i) v * u v) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [← mul_sub, klSoftmax_add_sub hV (z i) (s i) u]
    rw [hlhs]
    have hmm := mmBound w hw (fun i => softmaxVec (z i)) (fun i => softmaxVec (s i))
      (fun _ => u) (fun i => sum_softmaxVec_eq_one hV (s i))
      (fun i => Finset.sum_pos
        (fun v _ => mul_pos (softmaxVec_pos hV (s i) v) (Real.exp_pos _)) hne)
    have hinner : ∀ v : Fin V,
        (∑ i : Fin N,
          w i * (softmaxVec (s i) v * (Real.exp (u v) - 1) - softmaxVec (z i) v * u v)) =
        Q v * (Real.exp (u v) - 1) - P v * u v := by
      intro v
      have hrew : ∀ i : Fin N,
          w i * (softmaxVec (s i) v * (Real.exp (u v) - 1) - softmaxVec (z i) v * u v) =
          (w i * softmaxVec (s i) v) * (Real.exp (u v) - 1) -
            (w i * softmaxVec (z i) v) * u v := fun i => by ring
      simp_rw [hrew, Finset.sum_sub_distrib, ← Finset.sum_mul]
      rfl
    have hhead_sum :
        (∑ v ∈ H, (Q v * (Real.exp (u v) - 1) - P v * u v)) =
        (PH - QH) - PH * Real.log (PH / QH) := by
      have hpt : ∀ v ∈ H, Q v * (Real.exp (u v) - 1) - P v * u v =
          Q v * (PH / QH - 1) - P v * Real.log (PH / QH) := by
        intro v hv
        simp only [u, hv, ↓reduceIte, Real.exp_log (div_pos hPH_pos hQH_pos)]
      rw [Finset.sum_congr rfl hpt, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
      change QH * (PH / QH - 1) - PH * Real.log (PH / QH) = _
      field_simp [hQH_pos.ne']
    have htail_sum :
        (∑ v ∈ Hᶜ, (Q v * (Real.exp (u v) - 1) - P v * u v)) =
        (∑ v ∈ Hᶜ, P v) - (∑ v ∈ Hᶜ, Q v) - ∑ v ∈ Hᶜ, P v * Real.log (P v / Q v) := by
      have hpt : ∀ v ∈ Hᶜ, Q v * (Real.exp (u v) - 1) - P v * u v =
          (P v - Q v) - P v * Real.log (P v / Q v) := by
        intro v hv
        have hnv : v ∉ H := Finset.mem_compl.mp hv
        simp only [u, hnv, ↓reduceIte]
        have hpos_div : 0 < P v / Q v := div_pos (hP_pos v) (hQ_pos v)
        rw [Real.exp_log hpos_div, mul_sub, mul_div_cancel₀ _ (hQ_pos v).ne', mul_one]
      rw [Finset.sum_congr rfl hpt, Finset.sum_sub_distrib, Finset.sum_sub_distrib]
    have hrhs :
        (∑ v : Fin V, ∑ i : Fin N,
          w i * (softmaxVec (s i) v * (Real.exp (u v) - 1) - softmaxVec (z i) v * u v)) =
        -coarseKL := by
      simp_rw [hinner]
      rw [← Finset.sum_add_sum_compl H, hhead_sum, htail_sum]
      dsimp only [coarseKL]
      linarith [hP_split, hQ_split]
    linarith [hmm, hrhs]
  have hdrop_btail : (∑ i : Fin N, w i * klSoftmax (z i) (s i + bTail)) ≤
      (∑ i : Fin N, w i * klSoftmax (z i) (s i)) - coarseKL := by
    simp_rw [hshift_eq]; linarith
  refine ⟨hhead0, hcoarse_nn, hdrop_btail, ?_⟩
  intro hdiff
  have hcoarse_pos : 0 < coarseKL := by
    rw [hcoarse_eq]
    rcases hdiff with hH_ne | ⟨v0, hv0, hPQ_ne⟩
    · exact add_pos_of_pos_of_nonneg (hscalar_breg_pos PH QH hPH_pos hQH_pos hH_ne) hkp.2.2.1
    · have htail_pos : 0 < ∑ v ∈ Hᶜ, tokenBregman P Q v :=
        Finset.sum_pos' (fun v _ => hkp.1 v)
          ⟨v0, hv0, hscalar_breg_pos (P v0) (Q v0) (hP_pos v0) (hQ_pos v0) hPQ_ne⟩
      exact add_pos_of_nonneg_of_pos hH_breg htail_pos
  exact ⟨hcoarse_pos, by linarith⟩

/-- Quantitative strict empirical KL improvement (`strictGain`, `0 < V`) under positive
regularization (`0 < ρ`), nonzero calibration (`0 < ‖g‖²`), nonnegative context weights (`0 ≤ w i`),
and exact stationarity (`hs`): `K(g) + ρ ‖g‖² ≤ K(0)` and `K(g) < K(0)`. -/
theorem strictGain {V N d : ℕ} (hv : 0 < V)
    (z b : Fin N → Fin V → ℝ)
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i)
    (A : Fin N → Rect V d)
    (g : Fin d → ℝ)
    (ρ : ℝ) (hp : 0 < ρ)
    (hg : 0 < ∑ j, g j ^ 2)
    (hs : ∀ u : Fin d → ℝ,
      (∑ i, w i *
        softmaxMean (b i + (A i).mulVec g)
          ((A i).mulVec u)) +
        ρ * (∑ j, g j * u j) =
      ∑ i, w i *
        softmaxMean (z i) ((A i).mulVec u)) :
    (∑ i, w i *
      klSoftmax (z i) (b i + (A i).mulVec g)) +
      ρ * (∑ j, g j ^ 2) ≤
        ∑ i, w i * klSoftmax (z i) (b i) ∧
    (∑ i, w i *
      klSoftmax (z i) (b i + (A i).mulVec g)) <
        ∑ i, w i * klSoftmax (z i) (b i) := by
  have h := (gainOptimalAffineRidge
    hv z w hw A b g 0 ρ hp.le
    (by simpa using hs)).2 0
  simp only [Pi.zero_apply, sub_zero, zero_sub,
    neg_sq, Matrix.mulVec_zero, add_zero, ne_eq,
    OfNat.ofNat_ne_zero, not_false_eq_true,
    zero_pow, sum_const_zero, mul_zero] at h
  constructor <;> linarith [mul_pos hp hg]

/-- Positive-semidefinite bilinear form `⟨x, y⟩_H = ⟨Rᵀ x, Rᵀ y⟩` for `H = R Rᵀ` (a genuine inner
product when `Rᵀ` is injective). -/
def metricInner {d k : ℕ} (R : Rect d k) (x y : Fin d → ℝ) : ℝ :=
  ∑ j : Fin k, (R.transpose.mulVec x) j * (R.transpose.mulVec y) j

/-- Positive-semidefinite squared seminorm `‖x‖_H² = ‖Rᵀ x‖²` for `H = R Rᵀ` (a genuine squared
norm when `Rᵀ` is injective). -/
def metricNormSq {d k : ℕ} (R : Rect d k) (x : Fin d → ℝ) : ℝ :=
  metricInner R x x

/-- Exact least-squares radial scale `s_LS = ⟨e, ê⟩_H / ‖ê‖_H²` vs norm-preserving scale
`s_norm = √(‖e‖_H²) / √(‖ê‖_H²)` (`0 < ‖ê‖_H²`): `s_LS` uniquely minimizes `s ↦ ‖e - s ê‖_H²`, and
whenever `ê` is an `H`-orthogonal projection of `e` with strictly positive residual `H`-energy
`0 < ‖e - ê‖_H²` (a nonzero residual vector with `‖e - ê‖_H² = 0` under singular `H` gives
`s_norm = 1`), `s_LS = 1 < s_norm` and norm restoration strictly increases `H`-reconstruction error. -/
theorem radial_ls_vs_norm_scale {d k : ℕ} (R : Rect d k) (e eh : Fin d → ℝ)
    (heh : 0 < metricNormSq R eh) :
    let sLS : ℝ := metricInner R e eh / metricNormSq R eh
    let sNorm : ℝ := Real.sqrt (metricNormSq R e) / Real.sqrt (metricNormSq R eh)
    (∀ s : ℝ, metricNormSq R (fun i => e i - s * eh i) =
      metricNormSq R (fun i => e i - sLS * eh i) + (s - sLS) ^ 2 * metricNormSq R eh) ∧
    (∀ s : ℝ, metricNormSq R (fun i => e i - sLS * eh i) ≤
      metricNormSq R (fun i => e i - s * eh i)) ∧
    (metricInner R (fun i => e i - eh i) eh = 0 →
      sLS = 1 ∧
      (0 < metricNormSq R (fun i => e i - eh i) →
        1 < sNorm ∧
        metricNormSq R (fun i => e i - eh i) <
          metricNormSq R (fun i => e i - sNorm * eh i))) := by
  intro sLS sNorm
  have hlin : ∀ (a b : ℝ) (x y : Fin d → ℝ) (j : Fin k),
      (R.transpose.mulVec (fun i => a * x i - b * y i)) j =
        a * (R.transpose.mulVec x) j - b * (R.transpose.mulVec y) j := by
    intro a b x y j
    simp only [Matrix.mulVec, dotProduct, mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
    congr 1 <;> refine Finset.sum_congr rfl fun i _ => by ring
  have hquad : ∀ s : ℝ, metricNormSq R (fun i => e i - s * eh i) =
      metricNormSq R e - 2 * s * metricInner R e eh + s ^ 2 * metricNormSq R eh := by
    intro s
    unfold metricNormSq metricInner
    have hpt : ∀ j : Fin k,
        (R.transpose.mulVec (fun i => e i - s * eh i)) j *
          (R.transpose.mulVec (fun i => e i - s * eh i)) j =
        (R.transpose.mulVec e) j * (R.transpose.mulVec e) j -
          2 * s * ((R.transpose.mulVec e) j * (R.transpose.mulVec eh) j) +
          s ^ 2 * ((R.transpose.mulVec eh) j * (R.transpose.mulVec eh) j) := by
      intro j
      have hj := hlin 1 s e eh j
      simp only [one_mul] at hj
      rw [hj]; ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  have hcomp : ∀ s : ℝ, metricNormSq R (fun i => e i - s * eh i) =
      metricNormSq R (fun i => e i - sLS * eh i) + (s - sLS) ^ 2 * metricNormSq R eh := by
    intro s
    rw [hquad s, hquad sLS]
    have hmul : sLS * metricNormSq R eh = metricInner R e eh :=
      div_mul_cancel₀ _ heh.ne'
    rw [← hmul]
    ring
  refine ⟨hcomp, fun s => by linarith [hcomp s, mul_nonneg (sq_nonneg (s - sLS)) heh.le], ?_⟩
  intro horth
  have hinner_eq : metricInner R e eh = metricNormSq R eh := by
    have hsub : metricInner R (fun i => e i - eh i) eh =
        metricInner R e eh - metricNormSq R eh := by
      unfold metricNormSq metricInner
      have hpt : ∀ j : Fin k,
          (R.transpose.mulVec (fun i => e i - eh i)) j * (R.transpose.mulVec eh) j =
          (R.transpose.mulVec e) j * (R.transpose.mulVec eh) j -
            (R.transpose.mulVec eh) j * (R.transpose.mulVec eh) j := by
        intro j
        have hj := hlin 1 1 e eh j
        simp only [one_mul] at hj
        rw [hj]; ring
      simp_rw [hpt, Finset.sum_sub_distrib]
    linarith
  have hsLS1 : sLS = 1 := by
    dsimp only [sLS]; rw [hinner_eq, div_self heh.ne']
  refine ⟨hsLS1, ?_⟩
  intro hres_pos
  have hpyth : metricNormSq R e =
      metricNormSq R (fun i => e i - eh i) + metricNormSq R eh := by
    have h1 := hquad 1
    simp only [one_mul, one_pow] at h1
    linarith [h1, hinner_eq]
  have hlt_sq : metricNormSq R eh < metricNormSq R e := by linarith
  have hsNorm_gt : 1 < sNorm := by
    dsimp only [sNorm]
    rw [one_lt_div (Real.sqrt_pos.mpr heh)]
    exact Real.sqrt_lt_sqrt heh.le hlt_sq
  refine ⟨hsNorm_gt, ?_⟩
  have h1 := hcomp sNorm
  rw [hsLS1] at h1
  simp only [one_mul] at h1
  have hpos_diff : 0 < (sNorm - 1) ^ 2 * metricNormSq R eh :=
    mul_pos (sq_pos_of_pos (by linarith)) heh
  linarith

/-! ## §4. Multi-Family KKT Optimality & Exact-Spend Bellman DP Certificates -/

/-- General non-differentiable multi-family KKT optimality certificate (`priceOpt`): any
primal-feasible allocation `a` (`∀ i, a i ∈ X i` and `∑ i, a i ≤ B`) satisfying a common
supporting-price inequality `f i (a i) + t * a i ≤ f i x + t * x` (`0 ≤ t`) and complementary
slackness `t * ∑ a = t * B` attains `IsLeast` over all budget-feasible allocations (covering
boundary dense preservation without assuming interior differentiability). -/
theorem priceOpt {n : ℕ}
    (f : Fin n → ℝ → ℝ)
    (X : Fin n → Set ℝ)
    (a : Fin n → ℝ)
    (B t : ℝ) (ht : 0 ≤ t)
    (ha : ∀ i, a i ∈ X i)
    (hb : ∑ i, a i ≤ B)
    (hc : t * (∑ i, a i) = t * B)
    (hs : ∀ i, ∀ x ∈ X i,
      f i (a i) + t * a i ≤ f i x + t * x) :
    IsLeast
      {q : ℝ | ∃ x : Fin n → ℝ,
        (∀ i, x i ∈ X i) ∧
        ∑ i, x i ≤ B ∧
        q = ∑ i, f i (x i)}
      (∑ i, f i (a i)) := by
  refine ⟨⟨a, ha, hb, rfl⟩, ?_⟩
  rintro _ ⟨x, hx, h, rfl⟩
  have he := sum_le_sum (s := univ) fun i _ => hs i (x i) (hx i)
  rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, hc] at he
  linarith [mul_le_mul_of_nonneg_left h ht]

/-- Exact-spend integer Bellman DP `IsLeast` optimality (`exactBudget`): given exact spend
`spend m a N = B`, Bellman lower-bound inequalities `hbell`, and path tightness `htight`, proves
global optimality among all multi-family architectures spending exactly integer budget `B`. -/
theorem exactBudget {C : ℕ → Type}
    (m : (i : ℕ) → C i → ℕ)
    (D : (i : ℕ) → C i → ℝ)
    (N B : ℕ) (P : ℕ → ℕ → ℝ)
    (a : (i : ℕ) → C i)
    (ha : spend m a N = B)
    (hbell : ∀ i < N, ∀ b (j : C i),
      b + m i j ≤ B →
      P (i + 1) (b + m i j) ≤ P i b + D i j)
    (htight : ∀ i < N,
      P (i + 1) (spend m a (i + 1)) =
      P i (spend m a i) + D i (a i)) :
    IsLeast
      {q : ℝ | ∃ x : (i : ℕ) → C i,
        spend m x N = B ∧ q = loss D x N}
      (loss D a N) := by
  refine ⟨⟨a, ha, rfl⟩, ?_⟩
  rintro _ ⟨x, hx, rfl⟩
  have lp := sum_range_sub (fun i => P i (spend m x i)) N
  have la := sum_range_sub (fun i => P i (spend m a i)) N
  have z (y : (i : ℕ) → C i) : spend m y 0 = 0 := by simp [spend]
  have le : P N B - P 0 0 ≤ loss D x N := by
    rw [hx, z] at lp
    rw [← lp]
    refine sum_le_sum fun i h => ?_
    have hi := mem_range.mp h
    have he : spend m x (i + 1) ≤ B :=
      le_trans (sum_le_sum_of_subset (range_mono hi)) hx.le
    simp only [spend, sum_range_succ] at he ⊢
    exact sub_le_iff_le_add'.mpr (hbell i hi _ _ he)
  rw [ha, z] at la
  refine le_trans (le_of_eq ?_) le
  rw [← la]
  exact sum_congr rfl fun i hi => by
    rw [htight i (mem_range.mp hi)]
    ring

/-- Conditional pairwise outward-rounded exact-spend Bellman DP certificate (`exactBudgetApprox`):
given exact integer spend `spend m a N = B` and approximate potential inequalities `hbell`,
`htight`, certifies `loss D a N ≤ loss D x N + N * (εBell + εTight)` for every exact-spend
alternative `x` (`spend m x N = B`). -/
theorem exactBudgetApprox {C : ℕ → Type}
    (m : (i : ℕ) → C i → ℕ)
    (D : (i : ℕ) → C i → ℝ)
    (N B : ℕ) (P : ℕ → ℕ → ℝ)
    (a : (i : ℕ) → C i) (εBell εTight : ℝ)
    (ha : spend m a N = B)
    (hbell : ∀ i < N, ∀ b (j : C i),
      b + m i j ≤ B →
      P (i + 1) (b + m i j) ≤ P i b + D i j + εBell)
    (htight : ∀ i < N,
      P i (spend m a i) + D i (a i) ≤ P (i + 1) (spend m a (i + 1)) + εTight) :
    spend m a N = B ∧
    ∀ x : (i : ℕ) → C i, spend m x N = B →
      loss D a N ≤ loss D x N + (N : ℝ) * (εBell + εTight) := by
  refine ⟨ha, ?_⟩
  intro x hx
  have lp := sum_range_sub (fun i => P i (spend m x i)) N
  have la := sum_range_sub (fun i => P i (spend m a i)) N
  have z (y : (i : ℕ) → C i) : spend m y 0 = 0 := by simp [spend]
  have hlow : P N B - P 0 0 ≤ loss D x N + (N : ℝ) * εBell := by
    rw [hx, z] at lp
    rw [← lp]
    have hstep : ∀ i ∈ range N,
        P (i + 1) (spend m x (i + 1)) - P i (spend m x i) ≤ D i (x i) + εBell := by
      intro i hi
      have hi' := mem_range.mp hi
      have he : spend m x (i + 1) ≤ B :=
        le_trans (sum_le_sum_of_subset (range_mono hi')) hx.le
      simp only [spend, sum_range_succ] at he ⊢
      linarith [hbell i hi' _ _ he]
    have hsum := sum_le_sum hstep
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul] at hsum
    exact hsum
  have hup : loss D a N ≤ P N B - P 0 0 + (N : ℝ) * εTight := by
    rw [ha, z] at la
    rw [← la]
    have hstep : ∀ i ∈ range N,
        D i (a i) ≤ (P (i + 1) (spend m a (i + 1)) - P i (spend m a i)) + εTight := by
      intro i hi
      linarith [htight i (mem_range.mp hi)]
    have hsum := sum_le_sum hstep
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul] at hsum
    exact hsum
  linarith

/-! ## §5. Activation-Weighted Shared-Input Mixer SVD & Semi-Tied Residual Decoupling -/

/-- Exact Frobenius-to-Gram trace identity `‖A X‖_F² = tr(A (X Xᵀ) Aᵀ)`. -/
theorem gram {m n k : ℕ} (A : Rect m n) (X : Rect n k) :
    frobSqRect (A * X) = Matrix.trace (A * (X * X.transpose) * A.transpose) := by
  rw [← Matrix.mul_assoc A, Matrix.mul_assoc (A * X), ← Matrix.transpose_mul]
  simp only [frobSqRect, frobInner, Matrix.trace, Matrix.diag_apply, Matrix.mul_apply,
    Matrix.transpose_apply]

/-- Exact activation-weighted rank-`r` Eckart–Young optimality (`activationEY`): when activation
Gram `X Xᵀ = R Rᵀ` with invertible whiteners `L, R` (`L * Li = 1`, `Ri * R = 1`) and `S` is a
top-singular-value mode set separated by a threshold `τ ≥ 0` (`∀ i ∈ S, τ ≤ σ_i(L W R)²` and
`∀ i ∉ S, σ_i(L W R)² ≤ τ`, allowing threshold ties), the truncated weighted SVD
`Y = Li * svdTruncateSet (L * W * R) S * Ri` achieves the `IsLeast` global minimum of
`frobSqRect (L * (W - Z) * X)` over all matrices `Z` with `Z.rank ≤ S.card`. -/
theorem activationEY {m n k : ℕ}
    (W : Rect m n) (X : Rect n k)
    (L Li : Rect m m) (R Ri : Rect n n)
    (hl : L * Li = 1) (hr : Ri * R = 1)
    (hx : X * X.transpose = R * R.transpose)
    (S : Finset (Fin n))
    (τ : ℝ) (ht : 0 ≤ τ)
    (hi : ∀ i ∈ S, τ ≤ svdSingVal (L * W * R) i ^ 2)
    (ho : ∀ i ∉ S, svdSingVal (L * W * R) i ^ 2 ≤ τ) :
    let Y := Li * svdTruncateSet (L * W * R) S * Ri
    IsLeast
      {q : ℝ | ∃ Z : Rect m n,
        Z.rank ≤ S.card ∧
        q = frobSqRect (L * (W - Z) * X)}
      (frobSqRect (L * (W - Y) * X)) := by
  have he (A : Rect m n) : frobSqRect (A * X) = frobSqRect (A * R) := by
    rw [gram, hx, ← gram]
  simp only [he]
  exact (weightedEY W L Li R Ri hl hr S τ ht hi ho).2.2

/-- Exact dense parameter-saving crossover for rank-`r` factorization of an `m × n` linear layer:
`m * r + n * r < m * n ↔ r * (m + n) < m * n`. -/
theorem cross (m n r : ℕ) : m * r + n * r < m * n ↔ r * (m + n) < m * n := by
  rw [← add_mul, mul_comm r]

/-- Nonnegative parameter savings `m * n - r * (m + n)` of a rank-`r` factorization of a
concatenated `m × n` linear projection (truncated at `0` on `ℕ` when `r * (m + n) ≥ m * n`; exact
signed saving whenever `r * (m + n) ≤ m * n`). -/
def sharedConcatSavings (m n r : ℕ) : ℕ := m * n - r * (m + n)

/-- Shared-input concatenated mixer factorization (`W_Δ = [W_qkv; W_z]`, `W_A = [W_Q; W_K; W_V]`):
appending a positive-output projection (`0 < m2`) sharing input dimension `0 < n` to an `m1 × n`
projection strictly relaxes the rank-crossover ratio
`m1 * n / (m1 + n) < (m1 + m2) * n / (m1 + m2 + n)` (cleared of fractions), with exact
`decide`-verified parameter-saving witnesses for `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-4B`. -/
theorem shared_input_concat_crossover (m1 m2 n : ℕ) (hm2 : 0 < m2) (hn : 0 < n) :
    (m1 * n) * (m1 + m2 + n) < ((m1 + m2) * n) * (m1 + n) ∧
    sharedConcatSavings 8192 1024 832 = 720896 ∧
    sharedConcatSavings 5120 1024 800 = 327680 ∧
    sharedConcatSavings 12288 2560 1920 = 2949120 ∧
    sharedConcatSavings 10240 2560 1856 = 2457600 := by
  refine ⟨?_, by decide, by decide, by decide, by decide⟩
  have hpos : 0 < m2 * n * n := Nat.mul_pos (Nat.mul_pos hm2 hn) hn
  have heq : ((m1 + m2) * n) * (m1 + n) = (m1 * n) * (m1 + m2 + n) + m2 * n * n := by ring
  omega

/-- Strict semi-tied low-rank residual improvement (`strictPatch`): given invertible whiteners
`L, R` satisfying `L * Li = 1` and `Ri * R = 1`, retaining any singular-mode set `S` with positive
weighted singular energy `0 < ∑_{i ∈ S} σ_i(L E R)²` produces a rank-`≤ S.card` truncated-SVD
patch `Y` strictly reducing weighted residual error `frobSqRect (L * (E - Y) * R) < frobSqRect (L * E * R)`. -/
theorem strictPatch {m n : ℕ}
    (E : Rect m n)
    (L Li : Rect m m)
    (R Ri : Rect n n)
    (hl : L * Li = 1) (hr : Ri * R = 1)
    (S : Finset (Fin n))
    (hp : 0 < ∑ i ∈ S, svdSingVal (L * E * R) i ^ 2) :
    ∃ Y : Rect m n, Y.rank ≤ S.card ∧
      frobSqRect (L * (E - Y) * R) < frobSqRect (L * E * R) := by
  let A := L * E * R
  let Y := Li * svdTruncateSet A S * Ri
  refine ⟨Y, (Matrix.rank_mul_le_left _ _).trans
    ((Matrix.rank_mul_le_right _ _).trans (svdTruncateSet_rank_le A S)), ?_⟩
  have he : L * (E - Y) * R = A - svdTruncateSet A S := by
    unfold Y
    rw [Matrix.mul_sub, Matrix.sub_mul, ← Matrix.mul_assoc L, ← Matrix.mul_assoc L,
      hl, Matrix.one_mul, Matrix.mul_assoc _ Ri R, hr, Matrix.mul_one]
  rw [he, truncEnergy]
  have h0 := truncEnergy A ∅
  have hz : svdTruncateSet A ∅ = 0 := by
    ext i j
    simp [svdTruncateSet, Matrix.mul_apply]
  rw [hz, sub_zero, compl_empty] at h0
  change _ < frobSqRect A
  rw [h0, ← sum_add_sum_compl S]
  exact lt_add_of_pos_left _ hp

/-! ## §6. Zipfian Water-Filling, Prefix Monotonicity, Native Conv Recovery & Architecture Witnesses -/

/-- Exact discrete flattened token-mode water-filling optimality (`water`): selecting a top-energy
mode set `S` separated by threshold `t ≥ 0` (`∀ i ∈ S, t ≤ w i` and `∀ i ∉ S, w i ≤ t`, allowing
threshold ties) attains `IsLeast` total discarded energy `∑_{i ∈ Sᶜ} w i` among all mode sets `T`
of cardinality at most `S.card`. -/
theorem water {n : ℕ}
    (w : Fin n → ℝ) (S : Finset (Fin n))
    (t : ℝ) (ht : 0 ≤ t)
    (hi : ∀ i ∈ S, t ≤ w i)
    (ho : ∀ i ∉ S, w i ≤ t) :
    IsLeast
      {q : ℝ | ∃ T : Finset (Fin n),
        T.card ≤ S.card ∧
        q = ∑ i ∈ Tᶜ, w i}
      (∑ i ∈ Sᶜ, w i) :=
  fixedHead w S t ht hi ho

/-- Exchange monotonicity lemma (`tierOrder`): for two tiers with shared distortion values `x < y`
and common prices `p, c`, a higher-importance token (`b < a`) and a lower-importance token cannot
simultaneously prefer the strictly reversed assignment (`a * y + p ≤ a * x + c` and
`b * x + c ≤ b * y + p` is impossible; strictly different importance does not force strictly
different assigned tiers). -/
theorem tierOrder {a b p c x y : ℝ}
    (hw : b < a) (hxy : x < y)
    (h₁ : a * y + p ≤ a * x + c)
    (h₂ : b * x + c ≤ b * y + p) : False := by
  nlinarith [mul_pos (sub_pos.mpr hw) (sub_pos.mpr hxy)]

/-- Per-token prefix feasibility and cross-token rank monotonicity (under nonnegative importance
weights `∀ i, 0 ≤ w i` and nonnegative antitone mode energies `∀ i j, 0 ≤ e i j`,
`j1 ≤ j2 → e i j2 ≤ e i j1`):
1. Thresholding `(i, j)` at `τ < w i * e i j` always yields a downward-closed contiguous prefix
   for every token `i`.
2. When token `i2` has both nondecreasing importance (`w i1 ≤ w i2`) and pointwise-dominating
   nonnegative mode energies (`∀ j, e i1 j ≤ e i2 j`, in particular identical spectra), its
   retained mode set contains `sel i1` and satisfies `(sel i1).card ≤ (sel i2).card`. -/
theorem prefix_feasible_monotone {V d : ℕ} (w : Fin V → ℝ) (e : Fin V → Fin d → ℝ)
    (τ : ℝ) (hw : ∀ i, 0 ≤ w i)
    (he_anti : ∀ i (j1 j2 : Fin d), j1 ≤ j2 → e i j2 ≤ e i j1)
    (he_nn : ∀ i j, 0 ≤ e i j) :
    let sel : Fin V → Finset (Fin d) := fun i => Finset.univ.filter fun j => τ < w i * e i j
    (∀ i (j1 j2 : Fin d), j1 ≤ j2 → j2 ∈ sel i → j1 ∈ sel i) ∧
    (∀ (i1 i2 : Fin V), (∀ j, e i1 j ≤ e i2 j) → w i1 ≤ w i2 →
      sel i1 ⊆ sel i2 ∧ (sel i1).card ≤ (sel i2).card) := by
  intro sel
  constructor
  · intro i j1 j2 hle hj2
    have hgt : τ < w i * e i j2 := (Finset.mem_filter.mp hj2).2
    have hmul : w i * e i j2 ≤ w i * e i j1 := mul_le_mul_of_nonneg_left (he_anti i j1 j2 hle) (hw i)
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ j1, hgt.trans_le hmul⟩
  · intro i1 i2 hele hwle
    have hsub : sel i1 ⊆ sel i2 := by
      intro j hj
      have hgt : τ < w i1 * e i1 j := (Finset.mem_filter.mp hj).2
      have hmul : w i1 * e i1 j ≤ w i2 * e i2 j :=
        mul_le_mul hwle (hele j) (he_nn i1 j) (hw i2)
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ j, hgt.trans_le hmul⟩
    exact ⟨hsub, Finset.card_le_card hsub⟩

/-- Exact-real scalar `SiLU` identity: `siluAct x = (x / 2) * (1 + tanh (x / 2))`, complementing
the depthwise convolution transplant theorem `Chord.V70.segConjConv4_silu_exact` (in
`Chord/ATGWeightTransportV70.lean`); parameter savings (`17 - 4 = 13` params/channel) are
separately proved in `conv_recovery_and_candidates_exact`. -/
theorem segConjConv_exact_silu_identity (x : ℝ) :
    siluAct x = (x / 2) * (1 + Real.tanh (x / 2)) := by
  unfold siluAct
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hden1 : 0 < Real.exp (x / 2) + Real.exp (-(x / 2)) :=
    add_pos (Real.exp_pos _) (Real.exp_pos _)
  have hden2 : 0 < 1 + Real.exp (-x) := add_pos zero_lt_one (Real.exp_pos _)
  have hprod : Real.exp (x / 2) * Real.exp (-x) = Real.exp (-(x / 2)) := by
    rw [← Real.exp_add]; congr 1; ring
  have h1 : 1 + (Real.exp (x / 2) - Real.exp (-(x / 2))) / 2 /
      ((Real.exp (x / 2) + Real.exp (-(x / 2))) / 2) =
      2 / (1 + Real.exp (-x)) := by
    field_simp [hden1.ne', hden2.ne']
    linarith [hprod]
  rw [h1]
  ring

/-- Four-tier nested head-tail vocabulary parameter count (exact head + shared basis + 4 code
tiers + tail bias & scale + mean-centering vector). -/
def fourTierVocabParams (H d t1 t2 t3 t4 r1 r2 r3 r4 : ℕ) : ℕ :=
  H * d + d * r1 + t1 * r1 + t2 * r2 + t3 * r3 + t4 * r4 + 2 * (t1 + t2 + t3 + t4) + d

/-- Axiom-free (`decide`) exact integer parameter verification of native depthwise conv recovery
and ALL five `≥ 20%`-cut candidate architectures (`Qwen/Qwen3.5-0.8B` Candidates `A, B, C` and
`Qwen/Qwen3.5-4B` Candidates `4A, 4B`):
1. `0.8B` native conv recovery: `18 * 6144 * 13 = 1,437,696` params (`+ 964,768` cap slack =
   `2,402,464 ≥ 6 * 393,216` = 6 restored 128-neuron FFN groups).
2. `0.8B` Candidate A (`601,726,784`), Candidate B (`601,857,856`, 3-family restoring 13 FFN groups
   vs A), and Candidate C (`601,544,512`, adding rank-4 semi-tied tail residual): all `< 601,900,000`
   and `≥ 20%` below `752,393,024` (`5 * P_S ≤ 4 * 752,393,024`).
3. `4B` native conv recovery (avoided expanded-convolution overhead) `24 * 8192 * 13 = 2,555,904`
   and matched-budget Candidates `4A` & `4B` (both exact `3,363,952,640`,
   `5 * P_S ≤ 4 * 4,205,751,296`, with `4B` restoring `92` FFN groups = `90,439,680` params via
   `24` Delta + `8` Attention shared-input factorizations). -/
theorem conv_recovery_and_candidates_exact :
    let orig08 := 752393024
    let core08 := 498113344
    let ffn08 := 3 * 1024 * 128
    let pv08 := fourTierVocabParams 32768 1024 26944 40416 67360 80832 640 448 352 288
    let pA := core08 - 34 * ffn08 + pv08
    let dSave08 := sharedConcatSavings 8192 1024 832
    let aSave08 := sharedConcatSavings 5120 1024 800
    let pB := core08 - 21 * ffn08 - 6 * dSave08 - 2 * aSave08 + pv08
    let pvC := pv08 + (215552 + 1024) * 4
    let pC := core08 - 24 * ffn08 - 6 * dSave08 - 2 * aSave08 + pvC
    let orig4B := 4205751296
    let core4B := orig4B - 248320 * 2560
    let ffn4B := 3 * 2560 * 128
    let pv4B := fourTierVocabParams 32768 2560 26944 40416 67360 80832 1600 1120 880 720
    let p4A := core4B - 509 * ffn4B + pv4B
    let dSave4B := sharedConcatSavings 12288 2560 1920
    let aSave4B := sharedConcatSavings 10240 2560 1856
    let p4B := core4B - 417 * ffn4B - 24 * dSave4B - 8 * aSave4B + pv4B
    18 * 6144 * (17 - 4) = 1437696 ∧
    1437696 + (601900000 - 600935232) = 2402464 ∧
    6 * ffn08 ≤ 2402464 ∧
    pv08 = 116982784 ∧
    pA = 601726784 ∧ 5 * pA ≤ 4 * orig08 ∧
    pB = 601857856 ∧ 5 * pB ≤ 4 * orig08 ∧
    pvC = 117849088 ∧
    pC = 601544512 ∧ 5 * pC ≤ 4 * orig08 ∧
    24 * 8192 * (17 - 4) = 2555904 ∧
    pv4B = 294267904 ∧
    p4A = 3363952640 ∧ p4B = p4A ∧ 5 * p4A ≤ 4 * orig4B ∧
    (509 - 417) * ffn4B = 24 * dSave4B + 8 * aSave4B := by
  decide

end
end Chord.V73.Sub5
