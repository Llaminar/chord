-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.AttnToDeltaTransportV73
import Chord.Sub5PctCompressionOptimalityV73
import Chord.CompileTimeSwiGLUOptimalityV73

/-!
# Chord v7.3 — NemoChonk Nano 95B-A7B Architectural Ledger, Component Transport & KLD Bounds

Formalizes the exact integer structural/parameter/storage/cache ledgers together with
component-level algebraic, analytic, and combinatorial transport bounds, lower bounds, and
certified KLD upper bounds for transpiling `mistralai/NemoChonk-Nano-95B-A7B-Preview`
(`dim = 3072`, `72` sublayers, `32` `P = 3` Gated DeltaProduct layers, `8` NoPE DeepSeek Sparse
Attention MQA layers, `28` MXFP4 Latent Shortcut MoE layers, `4` Dense Clamped-`ReLU²` layers,
`3`-stream Wide Residual, untied `V = 262,144` vocabulary with FP32 unembedding logits, Depth-3
MTP, and `30`-layer Vision Encoder) into Chord v7.3 (`trustLevel = 0`, zero `sorry`, standard Lean
axioms `⊆ {propext, Classical.choice, Quot.sound}`; all structural, parameter, storage, cache, and
MXFP4 grid-ratio ledgers are axiom-free via kernel `decide`):

1. **§0. Axiom-Free Structural, Parameter, Storage & Cache Accounting (`schedule_exact`,
   `ledger_exact`, `storage_and_cache_exact`, `mxfp4_grid_ratio_exact`):**
   Verifies the exact `72`-sublayer hybrid schedule (`32` `M`, `8` `*`, `28` `E`, `4` `-`), exact
   `dsa.sharing` alignment at indices `[5, 12, 21, 30, 39, 48, 57, 64]`, exact main-text total
   (`95,192,439,007`) and active (`6,759,733,471`) parameter counts, routed experts
   (`90,194,313,216`), MTP (`3,300,300,288` / `141,989,376` active), Vision (`1,669,615,616`),
   quantized storage under both BF16-stored unembedding (`54,687,837,630` B, with FP32 logit
   compute) and FP32-stored unembedding (`56,298,450,366` B), FP8 MQA KV cache
   (`4,096` / `5,280` B/tok), and constant GDP FP32 recurrent state (`25,165,824` B).
2. **§1. Stage (a) — `32` Gated DeltaProduct (`P = 3`) WY Algebra, Energy & Rank-Collapse Bounds
   (`gdp_product_contraction`, `gdp_product_nonexpansive`, `gdp_wy3_homogeneous`,
   `gdp_wy3_affine_exact`, `gdp_wy3_step_eq_sequential`, `gdp_energy_ball_scalar`,
   `gdp_energy_step_sharp`, `gdp_energy_bibo_run`, `gdp_rank_collapse_op_lower`,
   `gdp_rank3_to_rank1_constructive_lower`, `gdp_rank_collapse_spectral_cert`):**
   Proves `a²`-scaling and `|a| ≤ 1` non-expansion for closed-unit-ball `P`-step sweeps, exact
   nilpotent `3×3` WY inverse `(I + G)(I - G + G²) = I`, exact algebraic equivalence over `ℝ`
   between the fused rank-3 WY update `X + (U - G U + G² U)ᵀ K` and three sequential
   Householder-Delta writes, closed-unit-ball one-step Frobenius energy bound, invariant-budget
   BIBO horizon stability, an unconditional constructive `P = 3 → 1` orthogonal rank-collapse
   lower bound on `ℝ³`, and conditional witness/spectral truncation bounds.
3. **§2. Stage (b) — `8` NoPE DSA → Chord `O(T log T)` Dyadic `grouped_paged` MQA
   (`dsa_three_way_bridge`, `dsa_dyadic_mqa_cert`, `dsa_needle_omission_lower`):**
   Proves the conditional three-way triangle inequality, composes it directly with
   `Chord.V73.GroupedPaged.Subquadratic.ratio_bridge` to bound sparse FP8 DSA vs Chord's dyadic
   MQA output, and proves the exact single-needle omission perturbation norm identity.
4. **§3. Stage (c) — `28` MXFP4 Latent Shortcut MoE (`d_latent = 768`, `NORMALIZED_SIGMOID + bias`)
   (`moe_normalized_sigmoid_support`, `moe_normalized_sigmoid_weights_lip`,
   `moe_latent_merge_error_bound`, `moe_fractional_capacity_lower`,
   `mxfp4_normal_relative_error_le_one_fifth`, `mxfp4_normal_relative_error_sharp_witness`):**
   Proves score-space top-`k` support stability (`2(ε/4 + δ) < margin`), a fixed-support
   denominator-dependent `ℓ₁` weight sensitivity upper bound, latent-space cluster-merge error
   scaling, the fractional-capacity energy-tail lower bound, and the `20% = 1/5` MXFP4 E2M1
   normal-binade relative error bound together with an explicit sharpness witness at `x = 5/4`.
5. **§4. Stage (d) — `4` Dense Clamped-`ReLU²` (`C = 16`) Calculus, Curvature & Bellman DP
   (`clampedReLUSq`, `tanh_hasDerivAt`, `clampedReLUSq_range_bound`, `clampedReLUSq_hasDerivAt_pos`,
   `clampedReLUSq_hasDerivAt_neg`, `clampedReLUSq_slope_le`, `clampedReLUSq_secondDeriv_pos`,
   `clampedReLUSq_curvature_abs_le_two`, `dense_width_dp_optimal`):**
   Defines `clampedReLUSq C u = (C * tanh(max u 0 / C))²`, proves global range `< C²`, exact
   derivatives on `u > 0` and `u < 0`, exact slope cap `4 C / (3 √3)`, exact positive-branch
   second derivative with `|φ''(u)| ≤ 2` on `u > 0` (noting the classical second derivative jumps
   from `0` to `2` at `u = 0`), and conditional endpoint-matched 4-stage Bellman DP optimality.
6. **§5. Stage (e) — `3`-Stream Wide Residual Multi-Rail Depth-72 Majorant
   (`wide3_rail_budget_depth72`, `wide3_retention_contraction`):**
   Instantiates `Chord.V71.rail_majorant` at `k = 3, depth = 72` and verifies diagonal retention
   non-expansion on `[1 - max_forget, 1] = [9/10, 1]`.
7. **§6. Stage (f) — Untied `V = 262,144` Vocabulary Decoupling & Tail-Bias KL Drop
   (`untied_vocab_decoupled_optimal`, `untied_output_tail_bias_drop`):**
   Proves product `IsLeast` decoupling for independent input/output objectives and composes
   `Chord.V73.Sub5.tail_marginal_bias_kl_drop` (including its strict-decrease condition when
   `PH ≠ QH ∨ ∃ v ∈ Hᶜ, P v ≠ Q v`).
8. **§7. Stage (g) — Depth-3 MTP Acceptance & End-to-End Logit-Perturbation KLD Sandwich
   (`mtp_overlap_eq_one_sub_tv`, `mtp_prob_overlap_bounds`, `mtp_draft3_expected_length_mono`,
   `nemochonk_master_kl_sandwich`, `nemochonk_observable_kl_pos`, `nemochonk_zero_perturb_kl`):**
   Proves the unit-sum overlap-TV identity and its nonnegative probability-simplex `[0, 1]`
   corollary, monotone expected accepted draft tokens (`α₁ + α₁ α₂ + α₁ α₂ α₃`) and emitted tokens
   (`1 + α₁ + α₁ α₂ + α₁ α₂ α₃`), the simultaneous Fisher lower + `min(Fisher, Hoeffding)` upper +
   reverse-KL sandwich, observable positive KL lower bound, and the zero-logit-perturbation
   corollary (`u = 0 → KL = 0`).
-/

namespace Chord.V73.NemoChonkNano

open Chord Chord.V67 Chord.V70 Chord.V71 Chord.V73.AttnToDelta Finset

/-! ## §0. Axiom-Free Ground-Truth Structural, Parameter & Cache Ledgers -/

/-- The four layer kinds appearing in NemoChonk Nano's 72-sublayer `hybrid_layer_pattern`. -/
inductive LayerKind where
  | gdp   -- `'M'` : Gated DeltaProduct (`P = 3`)
  | dsa   -- `'*'` : NoPE DeepSeek Sparse Attention (`H_kv = 1, topk = 2048`)
  | moe   -- `'E'` : MXFP4 Latent Shortcut MoE (`512` top-10 + `1` shared, `d_lat = 768`)
  | dense -- `'-'` : Dense Clamped-`ReLU²` FFN (`hidden_dim = 12288, clamp = 16.0`)
  deriving DecidableEq, Repr

/-- Exact 72-sublayer schedule `"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"`. -/
def pattern : List LayerKind :=
  open LayerKind in
  [ gdp, dense, gdp, dense, gdp, dsa,
    moe, gdp, moe, gdp, moe, gdp, dsa,
    moe, gdp, moe, gdp, moe, gdp, moe, gdp, dsa,
    moe, gdp, moe, gdp, moe, gdp, moe, gdp, dsa,
    moe, gdp, moe, gdp, moe, gdp, moe, gdp, dsa,
    moe, gdp, moe, gdp, moe, gdp, moe, gdp, dsa,
    moe, gdp, moe, gdp, moe, gdp, moe, gdp, dsa,
    moe, gdp, moe, gdp, moe, gdp, dsa,
    moe, gdp, moe, gdp, dense, gdp, dense ]

/-- Exact 72-entry `dsa.sharing` boolean mask (`true` iff `"full"`, `false` iff `"off"`). -/
def dsaFullMask : List Bool :=
  [ false, false, false, false, false, true,
    false, false, false, false, false, false, true,
    false, false, false, false, false, false, false, false, true,
    false, false, false, false, false, false, false, false, true,
    false, false, false, false, false, false, false, false, true,
    false, false, false, false, false, false, false, false, true,
    false, false, false, false, false, false, false, false, true,
    false, false, false, false, false, false, true,
    false, false, false, false, false, false, false ]

/-- Count occurrences of a `LayerKind` in a list (pure kernel-computable, zero axioms). -/
def countKind (k : LayerKind) : List LayerKind → ℕ
  | [] => 0
  | x :: xs => (if x = k then 1 else 0) + countKind k xs

/-- Extract 0-indexed positions where a boolean mask is `true`. -/
def trueIndices : ℕ → List Bool → List ℕ
  | _, [] => []
  | i, b :: bs => if b then i :: trueIndices (i + 1) bs else trueIndices (i + 1) bs

/-- Axiom-free verification of NemoChonk Nano's 72-sublayer schedule, counts, and DSA mask. -/
theorem schedule_exact :
    pattern.length = 72 ∧
    countKind LayerKind.gdp pattern = 32 ∧
    countKind LayerKind.dsa pattern = 8 ∧
    countKind LayerKind.moe pattern = 28 ∧
    countKind LayerKind.dense pattern = 4 ∧
    pattern.map (fun k => decide (k = LayerKind.dsa)) = dsaFullMask ∧
    trueIndices 0 dsaFullMask = [5, 12, 21, 30, 39, 48, 57, 64] := by
  decide

/-- Exact routed-expert parameter count across all 28 MoE layers for `r` experts (`r = 512` total,
`r = 10` active per token), with `d_latent = 768` and `expert_hidden_dim = 4096` (2-matrix
Clamped-`ReLU²`). -/
def routedExpertParams (r : ℕ) : ℕ :=
  28 * (r * 2 * 768 * 4096)

/-- Exact main-text parameter ledger as a function of routed experts counted per MoE layer `r`. -/
def textCount (r : ℕ) : ℕ :=
  2 * 262144 * 3072 +
  32 * (3072 * (16896 + 3072 + 96) + 4 * 16896 + 1536 + 48) +
  8 * (3072 * (8704 + 644) + 6400) +
  28 * (r * 2 * 768 * 4096 + 3072 * (512 + 2 * 768 + 2 * 4096) + 1280) +
  4 * 2 * 3072 * 12288 +
  101 * 3072 +
  (72 * 9 + 28 * 3 + 3)

/-- Exact Depth-3 MTP parameter count (`n_layers = 1`, shared across 3 draft depths) for `r` experts. -/
def mtpCount (r : ℕ) : ℕ :=
  2 * 3072 * 3072 +
  (3072 * (8704 + 644) + 6400) +
  (r * 2 * 768 * 4096 + 3072 * (512 + 2 * 768 + 2 * 4096) + 1280) +
  6 * 3072

/-- Exact 30-layer Vision Encoder + `patch_merge` projector parameter count. -/
def visionCount : ℕ :=
  3 * 14 * 14 * 2048 +
  30 * (4 * 2048 * 2048 + 3 * 2048 * 6144) +
  (4 * 2048 * 2048 + 2048 * 3072 + 3072 * 3072) +
  62 * 2048

/-- Axiom-free verification of main-text (`95.19B` total / `6.76B` active), routed-expert, MTP,
vision, and full multimodal parameter ledgers. -/
theorem ledger_exact :
    textCount 512 = 95192439007 ∧
    textCount 10 = 6759733471 ∧
    routedExpertParams 512 = 90194313216 ∧
    routedExpertParams 10 = 1761607680 ∧
    mtpCount 512 = 3300300288 ∧
    mtpCount 10 = 141989376 ∧
    visionCount = 1669615616 ∧
    textCount 512 + mtpCount 512 + visionCount = 100162354911 := by
  decide

/-- FP8-quantized main-text linear parameter count (32 GDP + 8 DSA + 4 Dense + 28 MoE latent/shared). -/
def fp8LinearParams : ℕ :=
  32 * (3072 * (16896 + 3072)) +
  8 * (3072 * (8704 + 512)) +
  4 * (2 * 3072 * 12288) +
  28 * (3072 * (2 * 4096 + 2 * 768))

/-- Main-text quantized weight storage bytes under BF16 storage (`2` B/param) for unquantized
weights including both untied vocab tables (`unemb_logits_in_fp32` governs output logit compute
precision), plus MXFP4 (`17/32` B/param) routed experts, FP8 (`33/32` B/param) linear layers, and
FP32 (`+2` B/param extra) GDP decay/dt and MoE router biases. -/
def quantizedStorageBytes : ℕ :=
  routedExpertParams 512 * 17 / 32 +
  fp8LinearParams * 33 / 32 +
  2 * (textCount 512 - fp8LinearParams - routedExpertParams 512) +
  2 * (48 * 32 + 512 * 28)

/-- Alternative main-text quantized weight storage bytes when the unembedding matrix `E_out`
(`262,144 × 3,072`) is stored in FP32 (`4` B/param) rather than BF16 (`+2` B/param). -/
def quantizedStorageBytesFP32Unemb : ℕ :=
  quantizedStorageBytes + 2 * 262144 * 3072

/-- Axiom-free verification of quantized storage bytes (both BF16-stored and FP32-stored unembedding
conventions), FP8 MQA KV-cache bytes/token, and constant GDP FP32 recurrent + conv4 state bytes. -/
theorem storage_and_cache_exact :
    fp8LinearParams = 3328180224 ∧
    quantizedStorageBytes = 54687837630 ∧
    quantizedStorageBytesFP32Unemb = 56298450366 ∧
    8 * 1 * 2 * 256 * 1 = 4096 ∧
    8 * (2 * 256 * 33 / 32 + 128 * 33 / 32) = 5280 ∧
    5280 * 1048576 = 5536481280 ∧
    32 * 24 * 128 * 64 * 4 = 25165824 ∧
    32 * 3 * 16896 * 4 = 6488064 := by
  decide

/-- Axiom-free verification that every adjacent normal binade interval `(a, b)` in the OCP MXFP4
E2M1 positive grid `{1, 1.5, 2, 3, 4, 6}` (scaled by `2` to integers `{2, 3, 4, 6, 8, 12}`) obeys
`2 * b ≤ 3 * a`. -/
theorem mxfp4_grid_ratio_exact :
    2 * 3 ≤ 3 * 2 ∧
    2 * 4 ≤ 3 * 3 ∧
    2 * 6 ≤ 3 * 4 ∧
    2 * 8 ≤ 3 * 6 ∧
    2 * 12 ≤ 3 * 8 := by
  decide

noncomputable section

/-! ## §1. Stage (a) — `32` Gated DeltaProduct (`P = 3`) WY Algebra & Rank-Collapse Bounds -/

/-- `P`-substep Gated DeltaProduct Householder sweep on a state row `x ∈ ℝᵈ` with leading decay `a`
and substep pairs `(β_p, k_p)`. -/
def gdpSweep {d : ℕ} (a : ℝ) (x : Fin d → ℝ) : List (ℝ × (Fin d → ℝ)) → (Fin d → ℝ)
  | [] => x
  | (b, k) :: ps => gdpSweep 1 (householderMap a b k x) ps

/-- Closed-unit-ball `a²`-scaling bound for an arbitrary `P ≥ 1` Gated DeltaProduct sweep:
if every substep satisfies `‖k_p‖² ≤ 1` and `β_p ∈ [0, 2]`, then `‖gdpSweep a x ps‖² ≤ a² ‖x‖²`. -/
theorem gdp_product_contraction {d : ℕ} (ps : List (ℝ × (Fin d → ℝ)))
    (h : ∀ p ∈ ps, normSq p.2 ≤ 1 ∧ 0 ≤ p.1 ∧ p.1 ≤ 2)
    (x : Fin d → ℝ) (a : ℝ) (hn : ps ≠ []) :
    normSq (gdpSweep a x ps) ≤ a ^ 2 * normSq x := by
  induction ps generalizing x a with
  | nil => contradiction
  | cons p ps ih =>
    obtain ⟨b, k⟩ := p
    obtain ⟨hk, hb, hu⟩ := h (b, k) (by simp)
    have he := householder_ball_contraction (a := a) (x := x) hk hb hu
    by_cases ht : ps = []
    · subst ps
      exact he
    · have ht' := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
        (householderMap a b k x) 1 ht
      rw [one_pow, one_mul] at ht'
      exact ht'.trans he

/-- Non-expansion corollary for `gdpSweep` when the decay factor satisfies `|a| ≤ 1`:
`‖gdpSweep a x ps‖² ≤ ‖x‖²`. -/
theorem gdp_product_nonexpansive {d : ℕ} (ps : List (ℝ × (Fin d → ℝ)))
    (h : ∀ p ∈ ps, normSq p.2 ≤ 1 ∧ 0 ≤ p.1 ∧ p.1 ≤ 2)
    (x : Fin d → ℝ) (a : ℝ) (ha : |a| ≤ 1) (hn : ps ≠ []) :
    normSq (gdpSweep a x ps) ≤ normSq x := by
  have ha2 : a ^ 2 ≤ 1 := by
    have := mul_self_le_mul_self (abs_nonneg a) ha
    simpa [sq_abs, sq] using this
  exact (gdp_product_contraction ps h x a hn).trans
    (by nlinarith [normSq_nonneg x])

/-- Exact 3-factor homogeneous WY expansion `(1 - C)(1 - B)(1 - A)`. -/
theorem gdp_wy3_homogeneous {d : ℕ} (A B C : Rect d d) :
    (1 - C) * (1 - B) * (1 - A) =
      1 - (A + B + C - B * A - C * A - C * B + C * B * A) := by
  simp only [sub_mul, mul_sub, one_mul, mul_one]
  abel

/-- Exact `3×3` affine WY inverse identity: for any strictly lower-triangular (nilpotent `G³ = 0`)
matrix `G : Rect 3 3`, `(I + G)(U - G U + G² U) = U`. -/
theorem gdp_wy3_affine_exact {m : ℕ} (G : Rect 3 3) (U : Rect 3 m)
    (hg : G * G * G = 0) :
    (1 + G) * (U - G * U + G * (G * U)) = U := by
  have h : G * (G * (G * U)) = 0 := by
    rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, hg, Matrix.zero_mul]
  rw [Matrix.add_mul, Matrix.one_mul, Matrix.mul_add, Matrix.mul_sub, h]
  abel

/-- Exact algebraic equivalence over `ℝ` between the fused rank-3 WY update
`X + (U - G U + G² U)ᵀ K` (where `X : m × d`, `K : 3 × d`, `U : 3 × m`) and three sequential
Householder-Delta updates for arbitrary state `X ∈ ℝ^{m × d}`, keys `k₀, k₁, k₂ ∈ ℝᵈ`, values
`v₀, v₁, v₂ ∈ ℝᵐ`, and strengths `b₀, b₁, b₂ ∈ ℝ`. -/
theorem gdp_wy3_step_eq_sequential {m d : ℕ}
    (X : Fin m → Fin d → ℝ)
    (k₀ k₁ k₂ : Fin d → ℝ) (v₀ v₁ v₂ : Fin m → ℝ) (b₀ b₁ b₂ : ℝ) :
    let S₁ := deltaStep 1 b₀ k₀ v₀ X
    let S₂ := deltaStep 1 b₁ k₁ v₁ S₁
    let S₃ := deltaStep 1 b₂ k₂ v₂ S₂
    let u₀ : Fin m → ℝ := fun i => b₀ * (v₀ i - matVec X k₀ i)
    let u₁ : Fin m → ℝ := fun i => b₁ * (v₁ i - matVec X k₁ i)
    let u₂ : Fin m → ℝ := fun i => b₂ * (v₂ i - matVec X k₂ i)
    let g₁₀ : ℝ := b₁ * dot k₁ k₀
    let g₂₀ : ℝ := b₂ * dot k₂ k₀
    let g₂₁ : ℝ := b₂ * dot k₂ k₁
    let w₀ : Fin m → ℝ := u₀
    let w₁ : Fin m → ℝ := fun i => u₁ i - g₁₀ * u₀ i
    let w₂ : Fin m → ℝ := fun i => u₂ i - g₂₀ * u₀ i - g₂₁ * u₁ i + g₂₁ * g₁₀ * u₀ i
    ∀ i j, S₃ i j = X i j + w₀ i * k₀ j + w₁ i * k₁ j + w₂ i * k₂ j := by
  intro S₁ S₂ S₃ u₀ u₁ u₂ g₁₀ g₂₀ g₂₁ w₀ w₁ w₂ i j
  have hS₁ : ∀ l, S₁ i l = X i l + w₀ i * k₀ l := by
    intro l
    simp only [S₁, deltaStep, w₀, u₀, one_mul]
    ring
  have hm₁ : matVec S₁ k₁ i = matVec X k₁ i + w₀ i * dot k₁ k₀ := by
    unfold matVec dot
    simp_rw [hS₁, add_mul, sum_add_distrib]
    congr 1
    rw [mul_sum]
    refine sum_congr rfl fun l _ => ?_
    ring
  have hS₂ : ∀ l, S₂ i l = X i l + w₀ i * k₀ l + w₁ i * k₁ l := by
    intro l
    simp only [S₂, deltaStep, one_mul, hS₁, hm₁, w₁, w₀, u₁, u₀, g₁₀]
    ring
  have hm₂ : matVec S₂ k₂ i = matVec X k₂ i + w₀ i * dot k₂ k₀ + w₁ i * dot k₂ k₁ := by
    unfold matVec dot
    simp_rw [hS₂, add_mul, sum_add_distrib]
    congr 1
    · congr 1
      rw [mul_sum]
      refine sum_congr rfl fun l _ => ?_
      ring
    · rw [mul_sum]
      refine sum_congr rfl fun l _ => ?_
      ring
  simp only [S₃, deltaStep, one_mul, hS₂, hm₂, w₂, w₁, w₀, u₂, u₁, u₀, g₂₀, g₂₁, g₁₀]
  ring

/-- Sharp closed-unit-ball scalar energy inequality (`0 ≤ b < 2`, `c ≤ 1`). -/
theorem gdp_energy_ball_scalar (b c x y : ℝ) (hb : 0 ≤ b) (hu : b < 2) (hc : c ≤ 1) :
    2 * b * x * (y - x) + b ^ 2 * c * (y - x) ^ 2 ≤ b / (2 - b) * y ^ 2 := by
  have hh : 0 < 2 - b := by linarith
  rw [div_mul_eq_mul_div, le_div_iff₀ hh]
  have h1 := mul_nonneg hb (sq_nonneg ((2 - b) * x - (1 - b) * y))
  have h2 := mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg b)
    (sub_nonneg.mpr hc)) (sq_nonneg (y - x))) hh.le
  linarith only [h1, h2]

/-- Exact one-step closed-unit-ball Frobenius energy bound for `deltaStep` (`‖k‖² ≤ 1`, `0 ≤ b < 2`). -/
theorem gdp_energy_step_sharp {m d : ℕ} (a b : ℝ) (v : Fin m → ℝ)
    (k : Fin d → ℝ) (S : Fin m → Fin d → ℝ)
    (hk : normSq k ≤ 1) (hb : 0 ≤ b) (hu : b < 2) :
    frobSq (deltaStep a b k v S) ≤ a ^ 2 * frobSq S + b / (2 - b) * normSq v := by
  unfold frobSq normSq
  rw [mul_sum, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  let x := a * matVec S k i
  have h : (∑ j, deltaStep a b k v S i j ^ 2) =
      a ^ 2 * (∑ j, S i j ^ 2) + 2 * b * x * (v i - x) + b ^ 2 * normSq k * (v i - x) ^ 2 := by
    rw [show 2 * b * x * (v i - x) = (2 * b * a * (v i - x)) * matVec S k i by unfold x; ring]
    unfold matVec normSq
    rw [mul_sum, mul_sum, mul_sum, sum_mul, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    unfold deltaStep x matVec
    ring
  rw [h, add_assoc]
  exact add_le_add le_rfl (gdp_energy_ball_scalar b (normSq k) x (v i) hb hu hk)

/-- Horizon-independent BIBO state-energy bound conditional on the step recurrence `hs`, initial
bound `E 0 ≤ B`, and invariant-budget condition `∀ i, a i ^ 2 * B + J i ≤ B`. -/
theorem gdp_energy_bibo_run (E J a : ℕ → ℝ)
    (hs : ∀ i, E (i + 1) ≤ a i ^ 2 * E i + J i)
    (B : ℝ) (h0 : E 0 ≤ B)
    (hB : ∀ i, a i ^ 2 * B + J i ≤ B) (n : ℕ) : E n ≤ B := by
  induction n with
  | zero => exact h0
  | succ n ih =>
    exact (hs n).trans ((add_le_add (mul_le_mul_of_nonneg_left ih
      (sq_nonneg (a n))) (le_refl (J n))).trans (hB n))

/-- Conditional kernel-vector operator-norm lower bound: given any supplied unit vector `x`
with `B x = 0` and `a ≤ ‖A x‖`, any operator-norm bound `∀ z, ‖A z - B z‖ ≤ c * ‖z‖` implies
`a ≤ c`. -/
theorem gdp_rank_collapse_op_lower {E : Type*} [NormedAddCommGroup E]
    (A B : E → E) (x : E) (a c : ℝ)
    (hx : ‖x‖ = 1) (hk : B x = 0) (ha : a ≤ ‖A x‖)
    (hu : ∀ z, ‖A z - B z‖ ≤ c * ‖z‖) : a ≤ c := by
  simpa only [hx, mul_one] using
    (show a ≤ c * ‖x‖ from (by simpa only [hk, sub_zero] using ha :
      a ≤ ‖A x - B x‖).trans (hu x))

/-- Unconditional constructive `P = 3 → 1` orthogonal rank-collapse lower bound on `ℝ³`:
for a 3-write orthogonal perturbation `A x = fun i => b i * x i` with strengths
`0 ≤ b 1 ≤ b 0` and ANY rank-1 outer product `B x = fun i => dot v x * u i` on `Fin 3 → ℝ`,
there exists an explicit unit vector `x` (`normSq x = 1`) in `ker(B)` satisfying
`b 1 ^ 2 ≤ normSq (A x - B x)`. -/
theorem gdp_rank3_to_rank1_constructive_lower
    (b u v : Fin 3 → ℝ) (hb1 : 0 ≤ b 1) (hb01 : b 1 ≤ b 0) :
    ∃ x : Fin 3 → ℝ, normSq x = 1 ∧
      (∀ i : Fin 3, dot v x * u i = 0) ∧
      b 1 ^ 2 ≤ normSq (fun i => b i * x i - dot v x * u i) := by
  by_cases h01 : v 0 ^ 2 + v 1 ^ 2 = 0
  · have hv0 : v 0 = 0 := by nlinarith [sq_nonneg (v 0), sq_nonneg (v 1)]
    have hv1 : v 1 = 0 := by nlinarith [sq_nonneg (v 0), sq_nonneg (v 1)]
    refine ⟨![1, 0, 0], ?_, ?_, ?_⟩
    · simp [normSq, Fin.sum_univ_three]
    · intro i
      simp [dot, Fin.sum_univ_three, hv0]
    · simp [normSq, dot, Fin.sum_univ_three, hv0]
      nlinarith
  · have hpos : 0 < v 0 ^ 2 + v 1 ^ 2 :=
      lt_of_le_of_ne (by positivity) (Ne.symm h01)
    set r : ℝ := Real.sqrt (v 0 ^ 2 + v 1 ^ 2)
    have hr_pos : 0 < r := Real.sqrt_pos.mpr hpos
    have hr_sq : r ^ 2 = v 0 ^ 2 + v 1 ^ 2 := Real.sq_sqrt hpos.le
    let x : Fin 3 → ℝ := fun
      | ⟨0, _⟩ => v 1 / r
      | ⟨1, _⟩ => -v 0 / r
      | ⟨2, _⟩ => 0
    have hnx : normSq x = 1 := by
      simp only [normSq, Fin.sum_univ_three, x, Fin.isValue]
      have hrne : r ≠ 0 := hr_pos.ne'
      field_simp [hrne]
      linarith [hr_sq]
    have hdot : dot v x = 0 := by
      simp only [dot, Fin.sum_univ_three, x, Fin.isValue]
      ring
    refine ⟨x, hnx, fun i => by simp [hdot], ?_⟩
    simp only [normSq, hdot, zero_mul, sub_zero, Fin.sum_univ_three, x, Fin.isValue]
    have hrne : r ≠ 0 := hr_pos.ne'
    have hge : b 1 ^ 2 * (v 1 / r) ^ 2 + b 1 ^ 2 * (-v 0 / r) ^ 2 ≤
        (b 0 * (v 1 / r)) ^ 2 + (b 1 * (-v 0 / r)) ^ 2 := by
      have h0 : b 1 ^ 2 ≤ b 0 ^ 2 := by nlinarith
      nlinarith [sq_nonneg (v 1 / r)]
    have heq : b 1 ^ 2 * (v 1 / r) ^ 2 + b 1 ^ 2 * (-v 0 / r) ^ 2 = b 1 ^ 2 := by
      field_simp [hrne]
      nlinarith [hr_sq]
    linarith

/-- Conditional Eckart–Young Frobenius lower bound and operator-norm upper bound for rank
truncation under a supplied threshold-separated singular-mode set `S` and tail cap `η`. -/
theorem gdp_rank_collapse_spectral_cert {m n : ℕ} (A C : Rect m n) (S : Finset (Fin n))
    (t : ℝ) (ht : 0 ≤ t) (hi : ∀ i ∈ S, t ≤ svdSingVal A i ^ 2)
    (ho : ∀ i ∉ S, svdSingVal A i ^ 2 ≤ t) (hr : C.rank ≤ S.card)
    (η : ℝ) (hη : 0 ≤ η) (hd : ∀ i ∉ S, svdSingVal A i ≤ η) :
    (∑ i ∈ Sᶜ, svdSingVal A i ^ 2) ≤ frobSqRect (A - C) ∧
    frobSqRect (A - svdTruncateSet A S) = ∑ i ∈ Sᶜ, svdSingVal A i ^ 2 ∧
    opNormRect (A - svdTruncateSet A S) ≤ η :=
  ⟨Vocab.frobLower A C S t ht hi ho hr, Vocab.truncEnergy A S,
    svdTruncateSet_residual_opNorm_le A S hη hd⟩

/-! ## §2. Stage (b) — `8` NoPE DSA → Chord `O(T log T)` Dyadic `grouped_paged` MQA -/

/-- Conditional three-way triangle inequality bridging three intermediate attention outputs
`a, b, c, d` with assumed discrepancy bounds `u, v, w`. -/
theorem dsa_three_way_bridge {E : Type*} [NormedAddCommGroup E]
    (a b c d : E) (u v w : ℝ) (h₁ : ‖a - b‖ ≤ u) (h₂ : ‖b - c‖ ≤ v)
    (h₃ : ‖c - d‖ ≤ w) : ‖a - d‖ ≤ u + v + w := by
  exact (show ‖a - d‖ ≤ ‖a - c‖ + ‖c - d‖ by
      simpa only [dist_eq_norm] using dist_triangle a c d).trans
    (add_le_add ((show ‖a - c‖ ≤ ‖a - b‖ + ‖b - c‖ by
      simpa only [dist_eq_norm] using dist_triangle a b c).trans (add_le_add h₁ h₂)) h₃)

/-- Composed NoPE DSA-to-Chord Dyadic `grouped_paged` MQA output certificate: combines supplied
Lightning Indexer omission bound (`ε_idx`) and FP8 KV-cache quantization bound (`ε_kv`) directly
with Chord v7.3's proved `Chord.V73.GroupedPaged.Subquadratic.ratio_bridge`. -/
theorem dsa_dyadic_mqa_cert {K E : Type*}
    [NormedAddCommGroup K] [InnerProductSpace ℝ K]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : Chord.V73.GroupedPaged.Subquadratic.Policy} {m : ℕ}
    (hp : Chord.V73.GroupedPaged.Subquadratic.Nine p) (s : ℕ) (hm : 0 < m)
    (q : K) (k : Fin m → K) (v : Fin m → E)
    (a : Fin (Chord.V73.GroupedPaged.Subquadratic.cost m) → ℝ)
    (yDSA yDenseFP8 : E) (εIdx εKV : ℝ)
    (hIdx : ‖yDSA - yDenseFP8‖ ≤ εIdx)
    (hKV : ‖yDenseFP8 - Chord.V73.GroupedPaged.Subquadratic.denseY q k v‖ ≤ εKV) :
    let I := Chord.V73.GroupedPaged.Subquadratic.route hp s m
    let yDy := Chord.V73.GroupedPaged.grouped I a v
    ‖yDSA - yDy‖ ≤
      εIdx + εKV + Chord.V73.GroupedPaged.Subquadratic.ratioBound I q k v a yDy := by
  intro I yDy
  have hDy : ‖Chord.V73.GroupedPaged.Subquadratic.denseY q k v - yDy‖ ≤
      Chord.V73.GroupedPaged.Subquadratic.ratioBound I q k v a yDy := by
    rw [norm_sub_rev]
    exact Chord.V73.GroupedPaged.Subquadratic.ratio_bridge hp s hm q k v a
  exact dsa_three_way_bridge yDSA yDenseFP8
    (Chord.V73.GroupedPaged.Subquadratic.denseY q k v) yDy εIdx εKV _ hIdx hKV hDy

/-- Exact needle-omission perturbation norm identity: if a dropped remote needle carries
attention weight `α ≥ 0` and value separation `vNeedle - vRest`, replacing the mixture
`α • vNeedle + (1 - α) • vRest` by `vRest` incurs exact error norm `α * ‖vNeedle - vRest‖`. -/
theorem dsa_needle_omission_lower {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (α : ℝ) (hα : 0 ≤ α) (vNeedle vRest : E) :
    ‖(α • vNeedle + (1 - α) • vRest) - vRest‖ = α * ‖vNeedle - vRest‖ := by
  have heq : (α • vNeedle + (1 - α) • vRest) - vRest = α • (vNeedle - vRest) := by
    rw [sub_smul, one_smul, smul_sub]
    abel
  rw [heq, norm_smul, Real.norm_of_nonneg hα]

/-! ## §3. Stage (c) — `28` MXFP4 Latent Shortcut MoE (`d_latent = 768`) -/

/-- Exact score-space `NORMALIZED_SIGMOID + load_balancing_bias` top-`k` routing support stability:
if sigmoid scores shift by `≤ ε / 4` and score biases shift by `≤ δ` with `2 (ε / 4 + δ) < margin`,
then the active top-`k` expert set is preserved identically (`S = T`). -/
theorem moe_normalized_sigmoid_support {n : ℕ} (S T : Finset (Fin n)) (q r b c : Fin n → ℝ)
    (ε δ : ℝ) (hs : S.card = T.card)
    (hq : ∀ i, |r i - q i| ≤ ε / 4) (hb : ∀ i, |c i - b i| ≤ δ)
    (hm : ∀ i ∈ S, ∀ j ∉ S, 2 * (ε / 4 + δ) < (q i + b i) - (q j + b j))
    (ht : ∀ i ∈ T, ∀ j ∉ T, r j + c j ≤ r i + c i) : S = T := by
  refine V71.topk_margin S T (fun i => q i + b i) (fun i => r i + c i) hs ?_ hm ht
  intro i
  rw [show r i + c i - (q i + b i) = (r i - q i) + (c i - b i) by ring]
  exact (abs_add_le _ _).trans (add_le_add (hq i) (hb i))

/-- Fixed-support, denominator-dependent `ℓ₁` sensitivity upper bound for `NORMALIZED_SIGMOID`
routing weights `g_i = scale · s_i / ∑_{j ∈ S} s_j`: if `0 < Z = ∑_{j ∈ S} s_j`,
`0 < Z' = ∑_{j ∈ S} s'_j`, and `∀ i ∈ S, 0 ≤ s_i`, then
`∑_{i ∈ S} |scale · s'_i / Z' - scale · s_i / Z| ≤ (2 * |scale| / Z') * ∑_{i ∈ S} |s'_i - s_i|`. -/
theorem moe_normalized_sigmoid_weights_lip {n : ℕ} (S : Finset (Fin n))
    (s s' : Fin n → ℝ) (scale : ℝ)
    (hs0 : ∀ i ∈ S, 0 ≤ s i)
    (hZ : 0 < ∑ j ∈ S, s j) (hZ' : 0 < ∑ j ∈ S, s' j) :
    let Z := ∑ j ∈ S, s j
    let Z' := ∑ j ∈ S, s' j
    ∑ i ∈ S, |scale * s' i / Z' - scale * s i / Z| ≤
      (2 * |scale| / Z') * ∑ i ∈ S, |s' i - s i| := by
  intro Z Z'
  have hZne : Z ≠ 0 := hZ.ne'
  have hZ'ne : Z' ≠ 0 := hZ'.ne'
  have hterm : ∀ i ∈ S,
      |scale * s' i / Z' - scale * s i / Z| ≤
        |scale| / Z' * |s' i - s i| + |scale| / Z' * (s i / Z) * |Z - Z'| := by
    intro i hi
    have hEq : scale * s' i / Z' - scale * s i / Z =
        (scale / Z') * (s' i - s i) + (scale / Z') * (s i / Z) * (Z - Z') := by
      field_simp [hZne, hZ'ne]
      ring
    rw [hEq]
    calc |(scale / Z') * (s' i - s i) + (scale / Z') * (s i / Z) * (Z - Z')|
        ≤ |(scale / Z') * (s' i - s i)| + |(scale / Z') * (s i / Z) * (Z - Z')| := abs_add_le _ _
      _ = |scale| / Z' * |s' i - s i| + |scale| / Z' * (s i / Z) * |Z - Z'| := by
          rw [abs_mul, abs_mul, abs_mul, abs_div, abs_div,
              abs_of_pos hZ', abs_of_pos hZ, abs_of_nonneg (hs0 i hi)]
  have hsum := sum_le_sum hterm
  rw [sum_add_distrib, ← mul_sum] at hsum
  have h2 : ∑ i ∈ S, |scale| / Z' * (s i / Z) * |Z - Z'| = |scale| / Z' * |Z - Z'| := by
    have hrw : ∀ i ∈ S, |scale| / Z' * (s i / Z) * |Z - Z'| =
        (|scale| / Z' * |Z - Z'| / Z) * s i := fun i _ => by ring
    rw [sum_congr rfl hrw, ← mul_sum]
    change |scale| / Z' * |Z - Z'| / Z * Z = |scale| / Z' * |Z - Z'|
    field_simp [hZne]
  rw [h2] at hsum
  have hdiff : |Z - Z'| ≤ ∑ i ∈ S, |s' i - s i| := by
    have hsub : Z - Z' = ∑ i ∈ S, (s i - s' i) := by
      simp only [Z, Z', sum_sub_distrib]
    rw [hsub]
    calc |∑ i ∈ S, (s i - s' i)|
        ≤ ∑ i ∈ S, |s i - s' i| := abs_sum_le_sum_abs _ _
      _ = ∑ i ∈ S, |s' i - s i| := sum_congr rfl fun i _ => abs_sub_comm _ _
  have hcoef : 0 ≤ |scale| / Z' := by positivity
  calc ∑ i ∈ S, |scale * s' i / Z' - scale * s i / Z|
      ≤ |scale| / Z' * ∑ i ∈ S, |s' i - s i| + |scale| / Z' * |Z - Z'| := hsum
    _ ≤ |scale| / Z' * ∑ i ∈ S, |s' i - s i| + |scale| / Z' * ∑ i ∈ S, |s' i - s i| :=
        add_le_add le_rfl (mul_le_mul_of_nonneg_left hdiff hcoef)
    _ = (2 * |scale| / Z') * ∑ i ∈ S, |s' i - s i| := by ring

/-- Latent-space MoE expert merging / quantization error bound through `RMSNorm` + `W_up`:
a weighted sum of latent expert perturbations `‖y'_i - y_i‖ ≤ δ_i` propagates through any
`L_up`-Lipschitz post-map to output perturbation at most `L_up * ∑_{i ∈ S} |g_i| * δ_i`. -/
theorem moe_latent_merge_error_bound {n : ℕ} {E F : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F]
    (S : Finset (Fin n)) (g : Fin n → ℝ) (y y' : Fin n → E) (δ : Fin n → ℝ)
    (post : E → F) (L_up : ℝ) (hL : 0 ≤ L_up)
    (hpost : ∀ a b, ‖post a - post b‖ ≤ L_up * ‖a - b‖)
    (hy : ∀ i ∈ S, ‖y' i - y i‖ ≤ δ i) :
    ‖post (∑ i ∈ S, g i • y' i) - post (∑ i ∈ S, g i • y i)‖ ≤
      L_up * ∑ i ∈ S, |g i| * δ i := by
  refine (hpost _ _).trans (mul_le_mul_of_nonneg_left ?_ hL)
  rw [← sum_sub_distrib]
  calc ‖∑ i ∈ S, (g i • y' i - g i • y i)‖
      ≤ ∑ i ∈ S, ‖g i • y' i - g i • y i‖ := norm_sum_le _ _
    _ ≤ ∑ i ∈ S, |g i| * δ i := by
        refine sum_le_sum fun i hi => ?_
        rw [← smul_sub, norm_smul, Real.norm_eq_abs]
        exact mul_le_mul_of_nonneg_left (hy i hi) (abs_nonneg _)

/-- Fractional-capacity energy-tail lower bound for expert pruning / capacity truncation. -/
theorem moe_fractional_capacity_lower {n : ℕ} (p l : Fin n → ℝ) (S : Finset (Fin n))
    (τ f : ℝ) (ht : 0 ≤ τ)
    (hi : ∀ i ∈ S, τ ≤ p i) (ho : ∀ i ∉ S, p i ≤ τ)
    (hl : ∀ i, 0 ≤ l i) (hu : ∀ i, l i ≤ 1)
    (hb : ∑ i, l i ≤ (S.card : ℝ) + f) :
    (∑ i ∈ Sᶜ, p i) - f * τ ≤ ∑ i, p i * (1 - l i) := by
  have a : ∑ i ∈ S, τ * (1 - l i) ≤ ∑ i ∈ S, p i * (1 - l i) :=
    sum_le_sum fun i h => mul_le_mul_of_nonneg_right (hi i h) (sub_nonneg.mpr (hu i))
  have b : ∑ i ∈ Sᶜ, (p i - τ * l i) ≤ ∑ i ∈ Sᶜ, p i * (1 - l i) := by
    apply sum_le_sum
    intro i h
    linarith only [mul_le_mul_of_nonneg_right (ho i (mem_compl.mp h)) (hl i)]
  rw [← sum_add_sum_compl S l] at hb
  rw [← mul_sum, sum_sub_distrib] at a
  rw [sum_sub_distrib, ← mul_sum] at b
  simp only [sum_const, nsmul_eq_mul, mul_one] at a
  rw [← sum_add_sum_compl S (fun i => p i * (1 - l i))]
  linarith only [a, b, mul_le_mul_of_nonneg_left hb ht]

/-- MXFP4 E2M1 normal-binade relative quantization error bound (`20% = 1/5`):
for any adjacent grid interval `[a, b]` obeying `2 b ≤ 3 a` (verified on all normal binades
`{1, 1.5, 2, 3, 4, 6}` by `mxfp4_grid_ratio_exact`), nearest quantization obeys `|x - y| ≤ x / 5`. -/
theorem mxfp4_normal_relative_error_le_one_fifth (a b x y : ℝ) (hb : 2 * b ≤ 3 * a)
    (hy : |x - y| ≤ min (x - a) (b - x)) : |x - y| ≤ x / 5 := by
  have h := le_min_iff.mp hy
  linarith only [h.1, h.2, hb]

/-- Sharpness witness for `mxfp4_normal_relative_error_le_one_fifth`: on the normal E2M1 interval
`[1, 3/2]`, the midpoint `x = 5/4` quantized to `y = 1` attains exact relative error `|x - y| = x / 5`. -/
theorem mxfp4_normal_relative_error_sharp_witness :
    let a : ℝ := 1
    let b : ℝ := 3 / 2
    let x : ℝ := 5 / 4
    let y : ℝ := 1
    2 * b ≤ 3 * a ∧ |x - y| ≤ min (x - a) (b - x) ∧ |x - y| = x / 5 := by
  norm_num

/-! ## §4. Stage (d) — `4` Dense Clamped-`ReLU²` (`C = 16.0`) Calculus, Curvature & DP -/

/-- NemoChonk Nano's Clamped-`ReLU²` activation `φ_C(u) = (C * tanh(max u 0 / C))²`. -/
def clampedReLUSq (C u : ℝ) : ℝ :=
  (C * Real.tanh (max u 0 / C)) ^ 2

/-- Exact derivative of `Real.tanh`: `d/dx tanh(x) = 1 - tanh(x)²`. -/
theorem tanh_hasDerivAt (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have hp := Real.hasDerivAt_exp x
  have hn : HasDerivAt (fun u : ℝ => Real.exp (-u)) (-Real.exp (-x)) x := by
    simpa only [mul_neg, mul_one, Function.comp_def, id] using
      (Real.hasDerivAt_exp (-x)).comp x (hasDerivAt_id' x).neg
  have hu : Real.exp x + Real.exp (-x) ≠ 0 := by positivity
  have h := (hp.sub hn).div (hp.add hn) hu
  rw [show Real.tanh = (Real.exp - (fun u : ℝ => Real.exp (-u))) /
      (Real.exp + (fun u : ℝ => Real.exp (-u))) from funext Real.tanh_eq]
  convert h using 1
  simp only [Pi.div_apply, Pi.sub_apply, Pi.add_apply]
  field_simp
  ring

/-- Global bounded range of `clampedReLUSq`: `0 ≤ clampedReLUSq C u < C²` for every `u ∈ ℝ` and `C > 0`. -/
theorem clampedReLUSq_range_bound (C u : ℝ) (hc : 0 < C) :
    0 ≤ clampedReLUSq C u ∧ clampedReLUSq C u < C ^ 2 := by
  unfold clampedReLUSq
  constructor
  · exact sq_nonneg _
  · set z : ℝ := max u 0 / C
    have hlt : |Real.tanh z| < 1 := by
      rw [abs_lt]
      have he : Real.exp z + Real.exp (-z) > 0 := by positivity
      have h1 : 0 < Real.exp z := Real.exp_pos _
      have h2 : 0 < Real.exp (-z) := Real.exp_pos _
      rw [Real.tanh_eq]
      constructor
      · rw [lt_div_iff₀ he]; linarith
      · rw [div_lt_iff₀ he]; linarith
    have hsq : Real.tanh z ^ 2 < 1 := by
      have := mul_self_lt_mul_self (abs_nonneg _) hlt
      simpa [sq_abs, sq] using this
    have hC2 : 0 < C ^ 2 := sq_pos_of_pos hc
    calc (C * Real.tanh z) ^ 2 = C ^ 2 * Real.tanh z ^ 2 := by ring
      _ < C ^ 2 * 1 := mul_lt_mul_of_pos_left hsq hC2
      _ = C ^ 2 := mul_one _

/-- Exact derivative of `clampedReLUSq C` on the positive branch `u > 0`. -/
theorem clampedReLUSq_hasDerivAt_pos (C u : ℝ) (hc : 0 < C) (hu : 0 < u) :
    HasDerivAt (clampedReLUSq C)
      (2 * C * Real.tanh (u / C) * (1 - Real.tanh (u / C) ^ 2)) u := by
  have hsmooth : HasDerivAt (fun x => (C * Real.tanh (x / C)) ^ 2)
      (2 * C * Real.tanh (u / C) * (1 - Real.tanh (u / C) ^ 2)) u := by
    have h := (((tanh_hasDerivAt (u / C)).comp u ((hasDerivAt_id' u).div_const C)).const_mul C).pow 2
    convert h using 1
    · rfl
    · simp only [Nat.cast_ofNat, Nat.reduceSub, pow_one, Function.comp_apply]
      field_simp
  refine hsmooth.congr_of_eventuallyEq ?_
  filter_upwards [eventually_gt_nhds hu] with x hx
  simp [clampedReLUSq, max_eq_left hx.le]

/-- Exact zero derivative of `clampedReLUSq C` on the negative branch `u < 0`. -/
theorem clampedReLUSq_hasDerivAt_neg (C u : ℝ) (hu : u < 0) :
    HasDerivAt (clampedReLUSq C) 0 u := by
  refine (hasDerivAt_const u (0 : ℝ)).congr_of_eventuallyEq ?_
  filter_upwards [eventually_lt_nhds hu] with x hx
  simp [clampedReLUSq, max_eq_right hx.le, Real.tanh_eq]

/-- Exact derivative upper bound on the positive branch: `2 C t (1 - t²) ≤ 4 C a / 3` for `t ≥ 0`
and `a = 1 / √3` (`3 a² = 1`). At `C = 16`, `φ₁₆'(u) ≤ 64 / (3 √3) ≈ 12.3168`. -/
theorem clampedReLUSq_slope_le (t a C : ℝ) (ht : 0 ≤ t) (ha : 0 ≤ a)
    (ha2 : 3 * a ^ 2 = 1) (hC : 0 ≤ C) :
    2 * C * t * (1 - t ^ 2) ≤ 4 * C * a / 3 := by
  have h := mul_nonneg (mul_nonneg hC (sq_nonneg (t - a)))
    (show 0 ≤ t + 2 * a by linarith)
  linarith only [h, congrArg (fun r => r * (C * t)) ha2, congrArg (fun r => r * (C * a)) ha2]

/-- Polynomial curvature bound `|2 (1 - v)(1 - 3 v)| ≤ 2` for `v ∈ [0, 1]`. -/
theorem clampedReLUSq_curvature_abs_le_two (v : ℝ) (hl : 0 ≤ v) (hu : v ≤ 1) :
    |2 * (1 - v) * (1 - 3 * v)| ≤ 2 := by
  rw [abs_le]
  constructor
  · nlinarith [sq_nonneg (3 * v - 2)]
  · nlinarith

/-- Exact positive-branch second derivative of `clampedReLUSq C` on `u > 0` together with the
uniform bound `|φ''(u)| ≤ 2` on `u > 0` (note: on `u < 0`, `φ''(u) = 0`; at `u = 0` the one-sided
second derivatives jump from `0` to `2`, so the classical second derivative does not exist at `0`). -/
theorem clampedReLUSq_secondDeriv_pos (C u : ℝ) (hc : 0 < C) :
    let d1 : ℝ → ℝ := fun x => 2 * C * Real.tanh (x / C) * (1 - Real.tanh (x / C) ^ 2)
    let d2 : ℝ := 2 * (1 - Real.tanh (u / C) ^ 2) * (1 - 3 * Real.tanh (u / C) ^ 2)
    HasDerivAt d1 d2 u ∧ |d2| ≤ 2 := by
  intro d1 d2
  have hth : HasDerivAt (fun x => Real.tanh (x / C)) ((1 - Real.tanh (u / C) ^ 2) / C) u := by
    convert (tanh_hasDerivAt (u / C)).comp u ((hasDerivAt_id' u).div_const C) using 1
    · rfl
    · field_simp [hc.ne']
  have h1 : HasDerivAt (fun x => 2 * C * Real.tanh (x / C))
      (2 * C * ((1 - Real.tanh (u / C) ^ 2) / C)) u := hth.const_mul (2 * C)
  have h2 : HasDerivAt (fun x => 1 - Real.tanh (x / C) ^ 2)
      (-(2 * Real.tanh (u / C) * ((1 - Real.tanh (u / C) ^ 2) / C))) u := by
    have hp := hth.pow 2
    simpa [Nat.cast_ofNat, pow_one] using hp.const_sub 1
  have hprod := h1.mul h2
  have hd : HasDerivAt d1 d2 u := by
    convert hprod using 1
    dsimp only [d2]
    field_simp [hc.ne']
    ring
  have hlt : |Real.tanh (u / C)| < 1 := by
    rw [abs_lt]
    have he : Real.exp (u / C) + Real.exp (-(u / C)) > 0 := by positivity
    have ha : 0 < Real.exp (u / C) := Real.exp_pos _
    have hb : 0 < Real.exp (-(u / C)) := Real.exp_pos _
    rw [Real.tanh_eq]
    constructor
    · rw [lt_div_iff₀ he]; linarith
    · rw [div_lt_iff₀ he]; linarith
  have hsq_le : Real.tanh (u / C) ^ 2 ≤ 1 := by
    have := mul_self_le_mul_self (abs_nonneg _) hlt.le
    simpa [sq_abs, sq] using this
  exact ⟨hd, clampedReLUSq_curvature_abs_le_two (Real.tanh (u / C) ^ 2) (sq_nonneg _) hsq_le⟩

/-- Conditional 4-stage discrete Bellman DP optimality for width allocation across the `4` dense
Clamped-`ReLU²` layers: certifies `IsLeast` optimality among all feasible 4-stage paths sharing
initial state `s 0 = s_opt 0` and terminal state `s (Fin.last 4) = s_opt (Fin.last 4)`, given
Bellman step inequalities `hbell` and an attaining feasible path (`hopt_valid`, `hopt`)
(direct instantiation of `Chord.V73.width_bellman` at `L = 4`). -/
theorem dense_width_dp_optimal {State : Type*}
    (cost : Fin 4 → State → State → ℝ)
    (valid : Fin 4 → State → State → Prop)
    (V : Fin 5 → State → ℝ)
    (s_opt : Fin 5 → State)
    (hbell : ∀ (t : Fin 4) (u v : State), valid t u v → V t.succ v ≤ V t.castSucc u + cost t u v)
    (hopt_valid : ∀ t : Fin 4, valid t (s_opt t.castSucc) (s_opt t.succ))
    (hopt : ∀ t : Fin 4,
      V t.succ (s_opt t.succ) = V t.castSucc (s_opt t.castSucc) + cost t (s_opt t.castSucc) (s_opt t.succ)) :
    IsLeast
      { c : ℝ | ∃ s : Fin 5 → State,
        (∀ t : Fin 4, valid t (s t.castSucc) (s t.succ)) ∧
        s 0 = s_opt 0 ∧
        s (Fin.last 4) = s_opt (Fin.last 4) ∧
        c = ∑ t : Fin 4, cost t (s t.castSucc) (s t.succ) }
      (∑ t : Fin 4, cost t (s_opt t.castSucc) (s_opt t.succ)) :=
  (Chord.V73.width_bellman cost valid V s_opt hbell hopt_valid hopt).2.2.2

/-! ## §5. Stage (e) — `3`-Stream Wide Residual Multi-Rail Transport (`depth = 72`) -/

/-- Exact 72-sublayer 3-rail Lipschitz error propagation majorant for NemoChonk Nano's `3`-stream
Wide Residual (direct instantiation of `Chord.V71.rail_majorant` at `k = 3, depth = 72`). -/
theorem wide3_rail_budget_depth72 (A : ℕ → Rect 3 3) (b e : ℕ → Fin 3 → ℝ)
    (a : Fin 3 → ℝ) (ha : ∀ i, e 0 i ≤ a i)
    (hA : ∀ t < 72, ∀ i j, 0 ≤ A t i j)
    (hs : ∀ t < 72, ∀ i, e (t + 1) i ≤ (A t).mulVec (e t) i + b t i)
    (i : Fin 3) : e 72 i ≤ V71.railBudget A b a 72 i :=
  V71.rail_majorant A b e a 72 ha hA hs i

/-- Per-rail retention non-expansion: for `retention ∈ [1 - max_forget, 1]` (`max_forget = 1/10`),
diagonal retention scaling `ρ • x` never amplifies norm (`‖ρ • x‖ ≤ ‖x‖`). -/
theorem wide3_retention_contraction {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (ρ : ℝ) (hlo : (9 : ℝ) / 10 ≤ ρ) (hhi : ρ ≤ 1) (x : E) :
    ‖ρ • x‖ ≤ ‖x‖ := by
  rw [norm_smul, Real.norm_of_nonneg (by linarith)]
  exact mul_le_of_le_one_left (norm_nonneg x) hhi

/-! ## §6. Stage (f) — Untied `V = 262,144` Vocabulary: Zero Two-Metric Conflict -/

/-- Exact decoupled global optimality for untied embeddings (`tied_embeddings = false`):
minimizing input distortion `f(E_in)` and output distortion `g(E_out)` independently achieves
product `IsLeast` global optimality with zero two-metric conflict. -/
theorem untied_vocab_decoupled_optimal {X Y : Type*} (f : X → ℝ) (g : Y → ℝ) (x : X) (y : Y)
    (hf : ∀ u, f x ≤ f u) (hg : ∀ v, g y ≤ g v) :
    IsLeast (Set.range fun p : X × Y => f p.1 + g p.2) (f x + g y) := by
  refine ⟨⟨(x, y), rfl⟩, ?_⟩
  rintro _ ⟨⟨u, v⟩, rfl⟩
  exact add_le_add (hf u) (hg v)

/-- Direct composition with `Chord.V73.Sub5.tail_marginal_bias_kl_drop` for untied `E_out`:
adding the closed-form tail-only marginal logit bias `b_tail` (`0` on exact head `H`) reduces
output fitted KL by at least the nonnegative head-collapsed divergence `D_coarse` (and strictly
reduces fitted KL whenever `PH ≠ QH ∨ ∃ v ∈ Hᶜ, P v ≠ Q v`) while leaving `E_in` untouched. -/
theorem untied_output_tail_bias_drop {N V : ℕ} (hV : 0 < V) (H : Finset (Fin V))
    (hH : H.Nonempty) (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (hws : ∑ i, w i = 1)
    (z s : Fin N → Fin V → ℝ) :
    let P : Fin V → ℝ := fun v => ∑ i, w i * softmaxVec (z i) v
    let Q : Fin V → ℝ := fun v => ∑ i, w i * softmaxVec (s i) v
    let PH : ℝ := ∑ v ∈ H, P v
    let QH : ℝ := ∑ v ∈ H, Q v
    let bTail : Fin V → ℝ :=
      fun v => if v ∈ H then 0 else Real.log (P v / Q v) - Real.log (PH / QH)
    let Dcoarse : ℝ :=
      PH * Real.log (PH / QH) + ∑ v ∈ Hᶜ, P v * Real.log (P v / Q v)
    (∀ v ∈ H, bTail v = 0) ∧
    0 ≤ Dcoarse ∧
    (∑ i, w i * klSoftmax (z i) (s i + bTail)) ≤
      (∑ i, w i * klSoftmax (z i) (s i)) - Dcoarse ∧
    ((PH ≠ QH ∨ ∃ v ∈ Hᶜ, P v ≠ Q v) →
      0 < Dcoarse ∧
      (∑ i, w i * klSoftmax (z i) (s i + bTail)) <
        (∑ i, w i * klSoftmax (z i) (s i))) :=
  Chord.V73.Sub5.tail_marginal_bias_kl_drop hV w hw hws z s H hH

/-! ## §7. Stage (g) — Depth-3 MTP Acceptance & End-to-End Logit-Perturbation KLD Sandwich -/

/-- Exact algebraic overlap identity for any two unit-sum real vectors (`∑ p = 1, ∑ q = 1`):
`∑_i min(p_i, q_i) = 1 - (1/2) ∑_i |p_i - q_i|`. -/
theorem mtp_overlap_eq_one_sub_tv {n : ℕ} (p q : Fin n → ℝ)
    (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1) :
    ∑ i, min (p i) (q i) = 1 - (∑ i, |p i - q i|) / 2 := by
  have h : ∑ i, (p i + q i - |p i - q i|) = ∑ i, 2 * min (p i) (q i) := by
    refine sum_congr rfl fun i _ => ?_
    rcases le_total (p i) (q i) with hi | hi
    · rw [min_eq_left hi, abs_of_nonpos (sub_nonpos.mpr hi)]
      ring
    · rw [min_eq_right hi, abs_of_nonneg (sub_nonneg.mpr hi)]
      ring
  rw [sum_sub_distrib, sum_add_distrib, hp, hq, ← mul_sum] at h
  linarith

/-- Probability-simplex corollary of `mtp_overlap_eq_one_sub_tv`: for nonnegative normalized
distributions `p, q` (`∀ i, 0 ≤ p i`, `∀ i, 0 ≤ q i`, `∑ p = 1`, `∑ q = 1`), the speculative
acceptance probability `∑_i min(p_i, q_i)` equals `1 - TV(p, q)` and lies in `[0, 1]`. -/
theorem mtp_prob_overlap_bounds {n : ℕ} (p q : Fin n → ℝ)
    (hp0 : ∀ i, 0 ≤ p i) (hq0 : ∀ i, 0 ≤ q i)
    (hp : ∑ i, p i = 1) (hq : ∑ i, q i = 1) :
    ∑ i, min (p i) (q i) = 1 - (∑ i, |p i - q i|) / 2 ∧
    0 ≤ ∑ i, min (p i) (q i) ∧
    ∑ i, min (p i) (q i) ≤ 1 := by
  refine ⟨mtp_overlap_eq_one_sub_tv p q hp hq, ?_, ?_⟩
  · exact Finset.sum_nonneg fun i _ => le_min (hp0 i) (hq0 i)
  · calc ∑ i, min (p i) (q i) ≤ ∑ i, p i := Finset.sum_le_sum fun i _ => min_le_left _ _
      _ = 1 := hp

/-- Monotonicity of Depth-3 MTP expected accepted **draft** tokens (`α₁ + α₁ α₂ + α₁ α₂ α₃`) and
expected **emitted** tokens per verification step including 1 guaranteed base token
(`1 + α₁ + α₁ α₂ + α₁ α₂ α₃`) under conditional step acceptance probabilities
`0 ≤ x ≤ a`, `0 ≤ y ≤ b`, `0 ≤ z ≤ c` (in particular on `[0, 1]`). -/
theorem mtp_draft3_expected_length_mono {a b c x y z : ℝ}
    (hx : 0 ≤ x) (hy : 0 ≤ y) (hz : 0 ≤ z)
    (ha : x ≤ a) (hb : y ≤ b) (hc : z ≤ c) :
    (x + x * y + x * y * z ≤ a + a * b + a * b * c) ∧
    (1 + x + x * y + x * y * z ≤ 1 + a + a * b + a * b * c) := by
  have h := mul_le_mul ha hb hy (hx.trans ha)
  have h3 := mul_le_mul h hc hz ((mul_nonneg hx hy).trans h)
  have hdraft : x + x * y + x * y * z ≤ a + a * b + a * b * c :=
    add_le_add (add_le_add ha h) h3
  exact ⟨hdraft, by linarith⟩

/-- End-to-end logit-perturbation KLD sandwich for NemoChonk Nano → Chord v7.3:
simultaneously certifies the observable Fisher lower bound, the tighter of the finite-perturbation
Fisher and Hoeffding upper bounds for forward KL, and the Hoeffding reverse-KL bound. -/
theorem nemochonk_master_kl_sandwich {V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ)
    (floor : ℝ) (hf : floor ≤ ZeroBackprop.softmaxVar z u) :
    let hn : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
    let R := univ.sup' hn u - univ.inf' hn u
    Real.exp (-R) / 2 * floor ≤ klSoftmax z (z + u) ∧
    klSoftmax z (z + u) ≤ min (Real.exp R / 2 * ZeroBackprop.softmaxVar z u) (R ^ 2 / 8) ∧
    klSoftmax (z + u) z ≤ R ^ 2 / 8 := by
  intro hn R
  have f := Chord.V73.Sub5.logit_oscillation_kl_sandwich hv z u
  have g := (logit_oscillation_ce_tv_kl_cert hv z (z + u)).2.2.2.2.2
  have he : (fun i => (z + u) i - z i) = u := by
    funext i
    simp
  have h : klSoftmax z (z + u) ≤ R ^ 2 / 8 ∧ klSoftmax (z + u) z ≤ R ^ 2 / 8 := by
    simpa only [he] using g
  exact ⟨(mul_le_mul_of_nonneg_left hf (by positivity : 0 ≤ Real.exp (-R) / 2)).trans f.1,
    le_min f.2 h.1, h.2⟩

/-- Strictly positive end-to-end KLD lower bound whenever an internal stage error `E` projects
observably into non-constant logits (`0 < κ E - ρ` and `(κ E - ρ)² ≤ Var_{p_T}(u)`). -/
theorem nemochonk_observable_kl_pos {V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ)
    (E κ ρ : ℝ) (hp : 0 < κ * E - ρ)
    (he : (κ * E - ρ) ^ 2 ≤ ZeroBackprop.softmaxVar z u) :
    0 < klSoftmax z (z + u) :=
  lt_of_lt_of_le (by positivity) (nemochonk_master_kl_sandwich hv z u _ he).1

/-- Zero-logit-perturbation corollary of `nemochonk_master_kl_sandwich`: when student and teacher
logits coincide (`u = 0`), both forward and reverse KL vanish (`= 0`). Lossless end-to-end
compilation additionally requires establishing `z_S = z_T` across all executed layers. -/
theorem nemochonk_zero_perturb_kl {V : ℕ} (hv : 0 < V) (z : Fin V → ℝ) :
    klSoftmax z (z + 0) = 0 ∧ klSoftmax (z + 0) z = 0 := by
  have hvar0 : (0 : ℝ) ≤ ZeroBackprop.softmaxVar z 0 := by
    unfold ZeroBackprop.softmaxVar
    exact Finset.sum_nonneg fun v _ =>
      mul_nonneg (div_nonneg (Real.exp_nonneg _) (sum_exp_pos hv z).le) (sq_nonneg _)
  have h := nemochonk_master_kl_sandwich hv z 0 0 hvar0
  have hR : (univ.sup' ⟨⟨0, hv⟩, mem_univ _⟩ (0 : Fin V → ℝ) -
      univ.inf' ⟨⟨0, hv⟩, mem_univ _⟩ (0 : Fin V → ℝ)) = 0 := by
    have hs : univ.sup' ⟨⟨0, hv⟩, mem_univ _⟩ (0 : Fin V → ℝ) = 0 := by
      apply le_antisymm
      · exact Finset.sup'_le _ _ fun _ _ => le_rfl
      · exact Finset.le_sup' (0 : Fin V → ℝ) (mem_univ ⟨0, hv⟩)
    have hi : univ.inf' ⟨⟨0, hv⟩, mem_univ _⟩ (0 : Fin V → ℝ) = 0 := by
      apply le_antisymm
      · exact Finset.inf'_le (0 : Fin V → ℝ) (mem_univ ⟨0, hv⟩)
      · exact Finset.le_inf' _ _ fun _ _ => le_rfl
    rw [hs, hi, sub_self]
  have hf_le : klSoftmax z (z + 0) ≤ 0 := by
    have h1 := h.2.1.trans (min_le_right _ _)
    simpa [hR] using h1
  have hr_le : klSoftmax (z + 0) z ≤ 0 := by
    simpa [hR] using h.2.2
  have hf_ge : 0 ≤ klSoftmax z (z + 0) := by
    have h0 := h.1
    simpa [hR] using h0
  have hr_ge : 0 ≤ klSoftmax (z + 0) z := by
    simpa [add_zero] using hf_ge
  exact ⟨le_antisymm hf_le hf_ge, le_antisymm hr_le hr_ge⟩

end

end Chord.V73.NemoChonkNano
