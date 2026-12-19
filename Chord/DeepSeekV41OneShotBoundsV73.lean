-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.DeepSeekAndHealingBoundsV71
import Chord.SubquadraticGroupedPagedV73
import Chord.Sub5PctCompressionOptimalityV73
import Chord.VocabCompressionOptimalityV73

/-!
# Chord v7.3 — DeepSeek-V4.1 One-Shot KLD Lower/Upper Bounds & CED Transpilation Certificates

This standalone module (`trustLevel = 0`, `0` sorry, `0` custom axioms, standard Lean foundations
`⊆ {propext, Classical.choice, Quot.sound}`; integer accounting witnesses are axiom-free via kernel
`decide`) upgrades Chord v7.1's DeepSeek transfer bounds (`Chord.V71`) to the **Chord v7.3**
architecture targeting **DeepSeek-V4.1 (`DeepSeek-V4.1-Flash` / `CED`)**. All real-valued bounds
are exact-real (`noncomputable`) mathematical inequalities over `ℝ`.

1. **§1 Exact DeepSeek-V4.1 Accounting, Four-Bank KV Byte Ledger & Dyadic Crossover:**
   - Axiom-free `decide` verification (`deepseek_v41_ledger`, `dyadic_vs_csa2_exact_cuts`) of the
     `40`-layer asymmetric Causal Encoder–Decoder (`20` Enc + `20` Dec, `2` SWA + `4` Full + `4`
     Reindex + `30` Reuse), nominal `552B` backbone + `196B` Engram (`748B` total) and `8B` prefill
     (`1/69`) / `16B` decode (`2/69`) active ratios, untied `V = 129,280` vocabulary
     (`1,323,827,200` weights), `544,997,376,000` MoE linear weights, `196,613,849,600` Engram
     table entries, `640`-key `CSA2` budget (`512` sparse via Hierarchical Sparse Indexer + `128`
     SWA), `890 B/tok` global KV (`933,232,640` bytes at `1M`), and the proposed four-bank Chord
     v7.3 dyadic store (`880,802,304` bytes at `1M`, `52,430,336` bytes saved).
   - Universal cap crossover `G T < 640 ↔ T < 65536` (`dyadic_crossover_640`), individual
     nonmonotonic emitted-count witnesses (`cost 262366 = 640`, `cost 262367 = 641`,
     `cost 262371 = 645`, `cost 262372 = 520`, `cost 1048576 = 672`), and exact sharpness of the
     proposed four-bank node-byte threshold (`four_bank_kv_byte_budget`: `b ≤ 544 → fourBankMemory
     T b ≤ 890 * T`, strict `<` for `0 < T`, and `(∀ T, fourBankMemory T b ≤ 890 * T) ↔ b ≤ 544`).
2. **§2 Information Geometry: Fisher–Hoeffding Sandwich, Exact Tilt & Pinsker Lower Bound:**
   - Finite-perturbation Fisher–Hoeffding sandwich (`fisher_hoeffding_sandwich`):
     `exp(-osc u)/2 * Var_p(u) ≤ klSoftmax z (z + u) ≤ min (exp(osc u)/2 * Var_p(u)) (osc u ^ 2 / 8)`.
   - Exact three-distribution tilt identity (`kl_tilt_identity`), Pinsker inequality for softmax
     distributions (`pinsker_softmax_lower`), and combined pointwise lower certificate
     (`pointwise_kld_lower_bound`).
3. **§3 Constructive Zero-Shot / One-Shot KLD Lower Bounds:**
   - Pointwise common Fisher minorant `common_fisher_minorant` (`Lᵀ L ⪯ F_i`), weighted
     bias-annihilating orthogonal projector `biasAnnihilator` (`biasAnnihilator_symm_idempotent_opNorm`:
     `Qᵀ = Q`, `Q * Q = Q`, `Qᵀ * Q = Q`, `opNormRect Q ≤ 1`, and `(b 1ᵀ) D_w Q = 0`),
     and **constructive** terminal rank-to-KL floor (`constructive_terminal_rank_kld_lower`) proved
     universally over all rank-`≤ r` (`r ≤ N`, nontrivial when `r < AT.rank`) + arbitrary-constant-bias
     student factorizations `W_S H_S + b 1ᵀ` (including both pre-bias `b = 0` and post-tail-bias
     `b = bTail`) without assuming projection or rank hypotheses!
   - Exact `CED` cross-layer shared-KV energy expansion (`ced_shared_bank_energy_identity`) and
     positive coherent `m²`-amplification floor (`ced_coherent_amplification_floor`).
   - Exact `CSA2` omission-norm identity (`csa2_omission_norm_exact` for `p ∈ [0, 1]`),
     centroid-collapse oscillation floor (`centroid_collapse_osc_lower`), normalized grouped
     attention conditional KL decomposition with nonnegativity and irreducible lower bound
     (`grouped_conditional_kl_decomp`), explicit DeepSeekMoE routing-flip discrete jump floor
     (`moe_routing_flip_jump_floor`), exact Engram merged-fiber weighted squared-error increase
     (`engram_collision_mse_gap`), and nonnegative optimal fixed-gate Engram projection residual
     (`engram_gated_projection_opt`).
4. **§4 Finite Two-Phase `CED`, Delayed-Coefficient Single-Pass `mHC` & `CSA2 -> Dyadic` Bridge:**
   - Finite-horizon `20` Encoder + `20` Decoder coupled recurrence (`ced_two_phase_scalar_bound`
     with `src d ≤ 20`), exact encoder-20 shared-bank unrolling (`ced_shared_encoder20_bound`),
     coupled delayed-coefficient Single-Pass `mHC` recurrence (`single_pass_mhc_delayed_recurrence`)
     deriving the `1 + L_x` diagonal gain directly from `V71.birkhoff_tensor` on `H_t (X̂_t - X_t)`,
     optional concurrent-vs-serial gain comparison (`concurrent_vs_serial_gain_le`), and constructive
     `CSA2 -> Dyadic` attention bridge directly deriving the `2 * M * p` omission term from
     `csa2_omission_norm_exact` and instantiating `Chord.V73.GroupedPaged.Subquadratic.ratio_bridge`
     (`csa2_to_dyadic_attention_bridge`).
5. **§5 Terminal Fisher Gram Certificate, Tail Marginal Bias & Master End-to-End Two-Sided Theorem:**
   - Exact terminal Fisher Gram identity (`terminal_fisher_gram_eq`), untied LM-head variance
     decomposition (`terminal_fisher_var_upper`), oscillation bound (`terminal_osc_upper`),
     head-preserving tail-marginal-bias Fisher–Hoeffding bound with explicit strict-improvement
     condition (`tail_bias_fisher_hoeffding_master`), and the conditional **end-to-end master theorem**
     (`master_deepseek_v41_oneshot_kld_cert`) composing supplied local `20+20` CED recurrence,
     terminal-error, and oscillation witnesses to prove genuine **same-distribution two-sided
     enclosures** for BOTH the pre-bias student `s` AND the tail-bias-calibrated student `s + bTail`!
-/

namespace Chord.V73.DeepSeekV41

open Finset Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V71 Chord.V73
open Chord.V73.GroupedPaged.Subquadratic

noncomputable section

/-! ## §1. Exact DeepSeek-V4.1 Accounting, Four-Bank KV Byte Ledger & Dyadic Crossover -/

/-- Proposed four-bank Chord v7.3 global KV storage (3 encoder banks at compression ratio 2 plus
1 decoder bank at ratio 1, each with `288`-byte FP4 main-KV row and `b`-byte dyadic tree node). -/
def fourBankMemory (T b : ℕ) : ℕ :=
  3 * memory (T / 2) 288 b + memory T 288 b

/-- Axiom-free (`decide`) exact integer accounting on the published DeepSeek-V4.1-Flash (`CED`)
configuration constants (`20 + 20 = 40`, schedule `2 SWA + 4 Full + 4 Reindex + 30 Reuse = 40`,
nominal `552B + 196B = 748B`, nominal active fractions `8/552 = 1/69` and `16/552 = 2/69`, untied
vocab `1,323,827,200`, MoE `544,997,376,000`, Engram tables `196,613,849,600`, `CSA2` `640`-key
budget `512 + 128`, candidate pool `2048 * 8 = 16384`, `890 B/tok` global KV at `1M`, and Chord
v7.3 dyadic cap `G(T)` across `2K..1M`). -/
theorem deepseek_v41_ledger :
    20 + 20 = (40 : ℕ) ∧
    2 + 4 + 4 + 30 = (40 : ℕ) ∧
    552 + 196 = (748 : ℕ) ∧
    8 * 69 = (552 : ℕ) ∧
    16 * 69 = (2 * 552 : ℕ) ∧
    512 + 128 = (640 : ℕ) ∧
    2048 * 8 = (16384 : ℕ) ∧
    288 + 68 = (356 : ℕ) ∧
    356 * (3 * 524288 + 1048576) = (933232640 : ℕ) ∧
    890 * 1048576 = (933232640 : ℕ) ∧
    2 * 129280 * 5120 = (1323827200 : ℕ) ∧
    40 * 385 * (3 * 5120 * 2304) = (544997376000 : ℕ) ∧
    (384006168 + 384016682) * 256 = (196613849600 : ℕ) ∧
    G 2048 = 515 ∧ G 8192 = 575 ∧
    G 32768 = 635 ∧ G 65536 = 665 ∧
    G 131072 = 695 ∧ G 1048576 = 785 := by
  decide

/-- Axiom-free (`decide`) witnesses for the universal cap boundary (`G 65535 = 635`, `G 65536 = 665`),
individual emitted-count points (noting `cost` is nonmonotonic: `cost 262371 = 645` while
`cost 262372 = 520`), and exact `1M`-context proposed four-bank global KV storage
(`880,802,304 < 933,232,640`, saving `52,430,336` bytes > `5.6%`). -/
theorem dyadic_vs_csa2_exact_cuts :
    G 65535 = 635 ∧ G 65536 = 665 ∧
    cost 262366 = 640 ∧ cost 262367 = 641 ∧
    cost 262371 = 645 ∧ cost 262372 = 520 ∧
    cost 1048576 = 672 ∧
    fourBankMemory 1048576 384 = 880802304 ∧
    933232640 - fourBankMemory 1048576 384 = 52430336 ∧
    56 * 933232640 < 1000 * (933232640 - fourBankMemory 1048576 384) := by
  decide

/-- Exact universal crossover between Chord v7.3's logarithmic per-query group cap `G T` and
DeepSeek-V4.1's `640`-key `CSA2` (`512` sparse + `128` SWA) cap: `G T < 640 ↔ T < 65536`. -/
theorem dyadic_crossover_640 (T : ℕ) : G T < 640 ↔ T < 65536 := by
  by_cases hz : T / 16 = 0
  · simp [G, depth, hz]
    omega
  have e : Nat.log 2 (T / 16) < 12 ↔ T / 16 < 2 ^ 12 :=
    Nat.log_lt_iff_lt_pow (by decide) hz
  unfold G depth
  norm_num at e
  omega

private theorem slots_lt_two_mul {d n : ℕ} (hd : 0 < d) (hn : 0 < n) : slots d n < 2 * n := by
  induction d generalizing n with
  | zero => omega
  | succ d ih =>
    rw [slots]
    by_cases hhalf : n / 2 = 0
    · have h0 : slots d (n / 2) = 0 := by
        have hle := slots_le d (n / 2)
        omega
      omega
    · by_cases hd0 : d = 0
      · subst hd0
        simp only [slots]
        omega
      · have hrec : slots d (n / 2) < 2 * (n / 2) := ih (by omega) (by omega)
        omega

private theorem slots_pow_two (k : ℕ) : slots (k + 1) (2 ^ k) = 2 ^ (k + 1) - 1 := by
  induction k with
  | zero => decide
  | succ k ih =>
    rw [slots]
    have hdiv : 2 ^ (k + 1) / 2 = 2 ^ k := by
      rw [pow_succ]
      omega
    rw [hdiv, ih]
    have hp : 1 ≤ 2 ^ (k + 1) := Nat.one_le_pow _ _ (by decide)
    rw [pow_succ (2 : ℕ) (k + 1)]
    omega

/-- Exact four-bank global KV byte budget theorem and sharpness of the `b ≤ 544` node-byte
threshold:
1. For all `T`, `b ≤ 544 → fourBankMemory T b ≤ 890 * T`.
2. For all `0 < T`, `b ≤ 544 → fourBankMemory T b < 890 * T`.
3. Sharpness: `(∀ T, fourBankMemory T b ≤ 890 * T) ↔ b ≤ 544`. -/
theorem four_bank_kv_byte_budget (b : ℕ) :
    (b ≤ 544 → ∀ T, fourBankMemory T b ≤ 890 * T) ∧
    (b ≤ 544 → ∀ T, 0 < T → fourBankMemory T b < 890 * T) ∧
    ((∀ T, fourBankMemory T b ≤ 890 * T) ↔ b ≤ 544) := by
  have hle : b ≤ 544 → ∀ T, fourBankMemory T b ≤ 890 * T := by
    intro hb T
    unfold fourBankMemory memory
    have h1 : slots (depth (T / 2)) ((T / 2) / 16) ≤ 2 * ((T / 2) / 16) := slots_le _ _
    have h2 : slots (depth T) (T / 16) ≤ 2 * (T / 16) := slots_le _ _
    have hm1 := Nat.mul_le_mul h1 hb
    have hm2 := Nat.mul_le_mul h2 hb
    omega
  have hlt : b ≤ 544 → ∀ T, 0 < T → fourBankMemory T b < 890 * T := by
    intro hb T hT
    unfold fourBankMemory memory
    by_cases h16 : T < 16
    · have h0a : (T / 2) / 16 = 0 := by omega
      have h0b : T / 16 = 0 := by omega
      have hs1 : slots (depth (T / 2)) ((T / 2) / 16) = 0 := by
        have := slots_le (depth (T / 2)) ((T / 2) / 16); omega
      have hs2 : slots (depth T) (T / 16) = 0 := by
        have := slots_le (depth T) (T / 16); omega
      rw [hs1, hs2]
      omega
    · have hpos : 0 < T / 16 := by omega
      have hdpos : 0 < depth T := by unfold depth; omega
      have h2lt : slots (depth T) (T / 16) < 2 * (T / 16) := slots_lt_two_mul hdpos hpos
      have h1le : slots (depth (T / 2)) ((T / 2) / 16) ≤ 2 * ((T / 2) / 16) := slots_le _ _
      by_cases hb0 : b = 0
      · subst hb0
        omega
      · have hm1 := Nat.mul_le_mul h1le hb
        have hm2 : slots (depth T) (T / 16) * b + b ≤ 2 * (T / 16) * b := by
          have : slots (depth T) (T / 16) + 1 ≤ 2 * (T / 16) := h2lt
          nlinarith
        have hm2' : 2 * (T / 16) * b ≤ 2 * (T / 16) * 544 :=
          Nat.mul_le_mul_left _ hb
        omega
  refine ⟨hle, hlt, ⟨?_, hle⟩⟩
  intro hall
  by_contra hgt
  have hb545 : 545 ≤ b := by omega
  let k := b + 1
  let T := 16 * 2 ^ (k + 1)
  have hT_le := hall T
  have hT_div16 : T / 16 = 2 ^ (k + 1) := by
    dsimp only [T]
    omega
  have hT2_div16 : (T / 2) / 16 = 2 ^ k := by
    dsimp only [T]
    rw [pow_succ]
    omega
  have hT2 : T / 2 = 8 * 2 ^ (k + 1) := by
    dsimp only [T]
    omega
  have hd1 : depth T = (k + 1) + 1 := by
    unfold depth
    rw [hT_div16, Nat.log_pow (by decide : 1 < 2)]
  have hd2 : depth (T / 2) = k + 1 := by
    unfold depth
    rw [hT2_div16, Nat.log_pow (by decide : 1 < 2)]
  have hmem : fourBankMemory T b =
      (3 * (8 * 2 ^ (k + 1)) + 16 * 2 ^ (k + 1)) * 288 +
        (3 * (2 ^ (k + 1) - 1) + (2 ^ (k + 2) - 1)) * b := by
    unfold fourBankMemory memory
    rw [hd2, hT2_div16, hT2, slots_pow_two k, hd1, hT_div16, slots_pow_two (k + 1)]
    dsimp only [T]
    ring
  rw [hmem] at hT_le
  have hp1 : 1 ≤ 2 ^ (k + 1) := Nat.one_le_pow _ _ (by decide)
  have hp2 : 2 ^ (k + 2) = 2 * 2 ^ (k + 1) := by rw [pow_succ]; ring
  have hpow_gt : b < 2 ^ (k + 1) := by
    have hlt1 : k + 1 < 2 ^ (k + 1) := Nat.lt_two_pow_self
    omega
  have hslots_eq : 3 * (2 ^ (k + 1) - 1) + (2 ^ (k + 2) - 1) = 5 * 2 ^ (k + 1) - 4 := by
    omega
  rw [hslots_eq] at hT_le
  have hcoef : (3 * (8 * 2 ^ (k + 1)) + 16 * 2 ^ (k + 1)) * 288 = 11520 * 2 ^ (k + 1) := by ring
  have hrhs : 890 * T = 14240 * 2 ^ (k + 1) := by dsimp only [T]; ring
  rw [hcoef, hrhs] at hT_le
  have h4le : 4 ≤ 5 * 2 ^ (k + 1) := by omega
  have hmul_lb : (5 * 2 ^ (k + 1) - 4) * b + 4 * b = 5 * 2 ^ (k + 1) * b := by
    rw [← add_mul, Nat.sub_add_cancel h4le]
  have h545 : 5 * 2 ^ (k + 1) * 545 ≤ 5 * 2 ^ (k + 1) * b :=
    Nat.mul_le_mul_left _ hb545
  omega

/-! ## §2. Information Geometry: Fisher–Hoeffding Sandwich, Exact Tilt & Pinsker -/

/-- Exact logit-perturbation oscillation `max_v u_v - min_v u_v` over nonempty vocabulary `0 < V`. -/
def osc {V : ℕ} (hv : 0 < V) (u : Fin V → ℝ) : ℝ :=
  let ne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
  univ.sup' ne u - univ.inf' ne u

theorem osc_nonneg {V : ℕ} (hv : 0 < V) (u : Fin V → ℝ) : 0 ≤ osc hv u := by
  let ne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
  have h0 : univ.inf' ne u ≤ u ⟨0, hv⟩ := inf'_le u (mem_univ _)
  have h1 : u ⟨0, hv⟩ ≤ univ.sup' ne u := le_sup' u (mem_univ _)
  dsimp only [osc]
  linarith

/-- Combined v7.3 Fisher–Hoeffding KLD upper cap `min (exp(osc u)/2 * Var_p(u), osc(u)² / 8)`. -/
def fisherHoeffdingCap {V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ) : ℝ :=
  min (Real.exp (osc hv u) / 2 * softmaxVar z u) (osc hv u ^ 2 / 8)

/-- Two-sided finite-perturbation Fisher–Hoeffding KLD sandwich upgrading v7.1's `D² / 8` bound:
`exp(-osc u)/2 * Var_p(u) ≤ klSoftmax z (z + u) ≤ min (exp(osc u)/2 * Var_p(u), osc(u)² / 8)`. -/
theorem fisher_hoeffding_sandwich {V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ) :
    Real.exp (-osc hv u) / 2 * softmaxVar z u ≤ klSoftmax z (z + u) ∧
    klSoftmax z (z + u) ≤ fisherHoeffdingCap hv z u := by
  have h := Sub5.logit_oscillation_kl_sandwich hv z u
  refine ⟨h.1, le_min h.2 ?_⟩
  have e : (fun i => (z + u) i - z i) = u := by
    ext i
    simp
  have b := (logit_oscillation_ce_tv_kl_cert hv z (z + u)).2.2.2.2.2.1
  rw [e] at b
  exact b

/-- Exact three-distribution softmax KL tilt identity:
`KL(z ‖ s + u) = KL(z ‖ s) + KL(s ‖ s + u) - ∑_v (p_v - q_v) u_v`. -/
theorem kl_tilt_identity {V : ℕ} (hv : 0 < V) (z s u : Fin V → ℝ) :
    klSoftmax z (s + u) =
      klSoftmax z s + klSoftmax s (s + u) -
        ∑ i, (softmaxVec z i - softmaxVec s i) * u i := by
  let c := logSumExp (s + u) - logSumExp s
  have l (i : Fin V) :
      Real.log (softmaxVec s i / softmaxVec (s + u) i) = c - u i := by
    rw [Real.log_div (softmaxVec_pos hv _ _).ne' (softmaxVec_pos hv _ _).ne']
    unfold softmaxVec
    rw [Real.log_div (Real.exp_pos _).ne' (sum_exp_pos hv _).ne',
      Real.log_div (Real.exp_pos _).ne' (sum_exp_pos hv _).ne',
      Real.log_exp, Real.log_exp]
    dsimp only [c, logSumExp, Pi.add_apply]
    ring
  have g (i : Fin V) :
      Real.log (softmaxVec z i / softmaxVec (s + u) i) =
        Real.log (softmaxVec z i / softmaxVec s i) + (c - u i) := by
    rw [← l,
      Real.log_div (softmaxVec_pos hv _ _).ne' (softmaxVec_pos hv _ _).ne',
      Real.log_div (softmaxVec_pos hv _ _).ne' (softmaxVec_pos hv _ _).ne',
      Real.log_div (softmaxVec_pos hv _ _).ne' (softmaxVec_pos hv _ _).ne']
    ring
  simp only [klSoftmax, g, l, mul_add, mul_sub, sub_mul,
    sum_add_distrib, sum_sub_distrib, ← sum_mul, sum_softmaxVec_eq_one hv]
  ring

/-- Exact Pinsker lower bound for softmax distributions: `2 * TV(p, q)² ≤ KL(p ‖ q)`. -/
theorem pinsker_softmax_lower {V : ℕ} (hv : 0 < V) (z s : Fin V → ℝ) :
    2 * ((∑ i, |softmaxVec z i - softmaxVec s i|) / 2) ^ 2 ≤ klSoftmax z s := by
  let d := fun i => softmaxVec z i - softmaxVec s i
  let t := ∑ i, |d i|
  let u := fun i => if 0 ≤ d i then t else -t
  have ht : 0 ≤ t := sum_nonneg fun _ _ => abs_nonneg _
  have hu (i : Fin V) : |(s + u) i - s i| ≤ t := by
    simp only [Pi.add_apply, add_sub_cancel_left, u]
    split <;> simp [abs_of_nonneg ht]
  have hd : ∑ i, d i * u i = t ^ 2 := by
    rw [sq]
    change _ = (∑ i, |d i|) * t
    rw [sum_mul]
    refine sum_congr rfl fun i _ => ?_
    dsimp only [u]
    split
    · next h => rw [abs_of_nonneg h]
    · next h =>
      rw [abs_of_neg (lt_of_not_ge h)]
      ring
  have h := logit_oscillation_ce_tv_kl_cert hv s (s + u)
  have h1 := h.2.2.2.2.2.1.trans
    (div_le_div_of_nonneg_right
      (pow_le_pow_left₀ h.1 (h.2.1 hu) 2) (by norm_num))
  have h2 : 0 ≤ klSoftmax z (s + u) := by
    have h3 := (fisher_path hv z (s + u - z)).2.2.2.2.2.2.2 1
    have e : (fun i => z i + 1 * (s + u - z) i) = s + u := by
      ext i
      simp
    dsimp only at h3
    rw [e] at h3
    exact h3
  rw [kl_tilt_identity hv, hd] at h2
  change 2 * (t / 2) ^ 2 ≤ _
  linarith

/-- Combined pointwise KLD lower certificate uniting the finite Fisher lower sandwich and Pinsker:
`max (exp(-osc u)/2 * Var_p(u), 2 * TV(p, q)²) ≤ klSoftmax z (z + u)`. -/
theorem pointwise_kld_lower_bound {V : ℕ} (hv : 0 < V) (z u : Fin V → ℝ) :
    max (Real.exp (-osc hv u) / 2 * softmaxVar z u)
      (2 * ((∑ i, |softmaxVec z i - softmaxVec (z + u) i|) / 2) ^ 2) ≤
      klSoftmax z (z + u) :=
  max_le (fisher_hoeffding_sandwich hv z u).1 (pinsker_softmax_lower hv z (z + u))

/-! ## §3. Constructive Zero-Shot / One-Shot KLD Lower Bounds -/

/-- Common Fisher minorant factor `L = diag(√α) (I - 1 πᵀ)` built from pointwise probability
lower envelopes `α v` with positive sum `A = ∑ v, α v > 0` (`π v = α v / A`). -/
def commonFisherMinorant {V : ℕ} (α : Fin V → ℝ) : Rect V V :=
  let A := ∑ v, α v
  Matrix.of fun i j =>
    Real.sqrt (α i) * ((if i = j then (1 : ℝ) else 0) - α j / A)

/-- Common Fisher minorant Loewner inequality: whenever `0 ≤ α v ≤ softmaxVec z v` for all `v`
and `0 < ∑ v, α v`, `L = commonFisherMinorant α` satisfies `‖L u‖² ≤ softmaxVar z u` uniformly
over all logit perturbation vectors `u`. -/
theorem common_fisher_minorant {V : ℕ} (z α u : Fin V → ℝ)
    (hα_nn : ∀ v, 0 ≤ α v) (hα_le : ∀ v, α v ≤ softmaxVec z v)
    (hA_pos : 0 < ∑ v, α v) :
    normSq ((commonFisherMinorant α).mulVec u) ≤ softmaxVar z u := by
  let A := ∑ v, α v
  let c := (∑ v, α v * u v) / A
  have hmul (i : Fin V) :
      (commonFisherMinorant α).mulVec u i = Real.sqrt (α i) * (u i - c) := by
    simp only [commonFisherMinorant, Matrix.mulVec, dotProduct, Matrix.of_apply, mul_assoc,
      ← mul_sum]
    congr 1
    simp only [sub_mul, ite_mul, one_mul, zero_mul, sum_sub_distrib, sum_ite_eq, mem_univ,
      ↓reduceIte, div_mul_eq_mul_div, ← sum_div]
    rfl
  have hnorm : normSq ((commonFisherMinorant α).mulVec u) = ∑ i, α i * (u i - c) ^ 2 := by
    unfold normSq
    refine sum_congr rfl fun i _ => ?_
    rw [hmul i, mul_pow, Real.sq_sqrt (hα_nn i)]
  have hmean : ∑ i, α i * u i = (∑ i, α i) * c := by
    dsimp only [c, A]
    field_simp [hA_pos.ne']
  have hopt : ∑ i, α i * (u i - c) ^ 2 ≤ ∑ i, α i * (u i - softmaxMean z u) ^ 2 := by
    let μ := softmaxMean z u
    have hexp (i : Fin V) :
        α i * (u i - μ) ^ 2 =
          α i * (u i - c) ^ 2 + 2 * (c - μ) * (α i * (u i - c)) + α i * (c - μ) ^ 2 := by
      ring
    have hcent : ∑ i, α i * (u i - c) = 0 := by
      have hsub (i : Fin V) : α i * (u i - c) = α i * u i - α i * c := by ring
      simp_rw [hsub, sum_sub_distrib, ← sum_mul, hmean]
      ring
    have hsum : ∑ i, α i * (u i - μ) ^ 2 =
        (∑ i, α i * (u i - c) ^ 2) + A * (c - μ) ^ 2 := by
      simp_rw [hexp, sum_add_distrib, ← mul_sum, ← sum_mul, hcent, mul_zero, add_zero]
      rfl
    have hnn : 0 ≤ A * (c - μ) ^ 2 := mul_nonneg hA_pos.le (sq_nonneg _)
    linarith
  have hdom : ∑ i, α i * (u i - softmaxMean z u) ^ 2 ≤ softmaxVar z u := by
    unfold softmaxVar
    exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hα_le i) (sq_nonneg _)
  rw [hnorm]
  exact hopt.trans hdom

/-- Diagonal square-root context-weight matrix `diag(√w_i)`. -/
def sqrtWeightDiag {N : ℕ} (w : Fin N → ℝ) : Rect N N :=
  Matrix.diagonal fun i => Real.sqrt (w i)

/-- Weighted bias-annihilating orthogonal projector `Q = I - a aᵀ` where `a_i = √w_i`
(for normalized nonnegative weights `∑ w_i = 1`). -/
def biasAnnihilator {N : ℕ} (w : Fin N → ℝ) : Rect N N :=
  Matrix.of fun i j => (if i = j then (1 : ℝ) else 0) - Real.sqrt (w i) * Real.sqrt (w j)

/-- Exact orthogonal projector properties of `Q = biasAnnihilator w` for normalized nonnegative
weights (`∀ i, 0 ≤ w i`, `∑ i, w i = 1`): `Qᵀ = Q`, `Q * Q = Q`, `Qᵀ * Q = Q`, and
`opNormRect Q ≤ 1`. -/
theorem biasAnnihilator_symm_idempotent_opNorm {N : ℕ} (w : Fin N → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1) :
    let Q := biasAnnihilator w
    Q.transpose = Q ∧ Q * Q = Q ∧ Q.transpose * Q = Q ∧ opNormRect Q ≤ 1 := by
  intro Q
  have hsym : Q.transpose = Q := by
    ext i j
    simp only [Q, biasAnnihilator, Matrix.transpose_apply, Matrix.of_apply, eq_comm, mul_comm]
  have hidem : Q * Q = Q := by
    ext i j
    simp only [Q, biasAnnihilator, Matrix.mul_apply, Matrix.of_apply]
    have hpt (k : Fin N) :
        ((if i = k then (1 : ℝ) else 0) - Real.sqrt (w i) * Real.sqrt (w k)) *
          ((if k = j then (1 : ℝ) else 0) - Real.sqrt (w k) * Real.sqrt (w j)) =
        (if i = k then (if k = j then (1 : ℝ) else 0) else 0) -
        (if i = k then Real.sqrt (w k) * Real.sqrt (w j) else 0) -
        (if k = j then Real.sqrt (w i) * Real.sqrt (w k) else 0) +
        (Real.sqrt (w i) * Real.sqrt (w j)) * w k := by
      have hsq : Real.sqrt (w k) * Real.sqrt (w k) = w k := Real.mul_self_sqrt (hw k)
      have hmul4 :
          (Real.sqrt (w i) * Real.sqrt (w k)) * (Real.sqrt (w k) * Real.sqrt (w j)) =
            (Real.sqrt (w i) * Real.sqrt (w j)) * w k := by
        calc
          (Real.sqrt (w i) * Real.sqrt (w k)) * (Real.sqrt (w k) * Real.sqrt (w j))
              = (Real.sqrt (w i) * Real.sqrt (w j)) * (Real.sqrt (w k) * Real.sqrt (w k)) := by
                ring
          _ = (Real.sqrt (w i) * Real.sqrt (w j)) * w k := by rw [hsq]
      by_cases hik : i = k <;> by_cases hkj : k = j
      · subst hik; subst hkj; simp only [↓reduceIte]; linarith [hmul4]
      · subst hik; simp only [hkj, ↓reduceIte]; linarith [hmul4]
      · subst hkj; simp only [hik, ↓reduceIte]; linarith [hmul4]
      · simp only [hik, hkj, ↓reduceIte]; linarith [hmul4]
    simp_rw [hpt, sum_add_distrib, sum_sub_distrib, sum_ite_eq, sum_ite_eq', mem_univ,
      ite_true, ← mul_sum, hsw, mul_one]
    ring
  have hqtq : Q.transpose * Q = Q := by rw [hsym, hidem]
  have hop : opNormRect Q ≤ 1 := by
    rw [opNormRect_le_iff zero_le_one]
    intro x
    rw [one_mul, ← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _),
      vec_norm_sq_eq_normSq, vec_norm_sq_eq_normSq]
    have he : (Q.toEuclideanLin x).ofLp = Q.mulVec x.ofLp := funext (toEuclideanLin_ofLp Q x)
    rw [he]
    let c : ℝ := ∑ k, Real.sqrt (w k) * x.ofLp k
    have hentry (i : Fin N) : (Q.mulVec x.ofLp) i = x.ofLp i - c * Real.sqrt (w i) := by
      simp only [Q, biasAnnihilator, Matrix.mulVec, dotProduct, Matrix.of_apply, sub_mul, ite_mul,
        one_mul, zero_mul, sum_sub_distrib, sum_ite_eq, mem_univ, ↓reduceIte, mul_assoc,
        ← mul_sum, c]
      ring
    unfold normSq
    simp_rw [hentry]
    have hsq (i : Fin N) :
        (x.ofLp i - c * Real.sqrt (w i)) ^ 2 =
          x.ofLp i ^ 2 - 2 * c * (Real.sqrt (w i) * x.ofLp i) + c ^ 2 * w i := by
      have hwi : Real.sqrt (w i) ^ 2 = w i := Real.sq_sqrt (hw i)
      calc
        (x.ofLp i - c * Real.sqrt (w i)) ^ 2
            = x.ofLp i ^ 2 - 2 * c * (Real.sqrt (w i) * x.ofLp i) + c ^ 2 * Real.sqrt (w i) ^ 2 := by
              ring
        _ = x.ofLp i ^ 2 - 2 * c * (Real.sqrt (w i) * x.ofLp i) + c ^ 2 * w i := by rw [hwi]
    simp_rw [hsq, sum_add_distrib, sum_sub_distrib, ← mul_sum]
    have hceq : ∑ i, Real.sqrt (w i) * x.ofLp i = c := rfl
    rw [hceq, hsw, mul_one]
    nlinarith [sq_nonneg c]
  exact ⟨hsym, hidem, hqtq, hop⟩

private theorem biasAnnihilator_frob_le {V N : ℕ} (w : Fin N → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1) (M : Rect V N) :
    frobSqRect (M * biasAnnihilator w) ≤ frobSqRect M := by
  let Q := biasAnnihilator w
  have hrow (v : Fin V) :
      ∑ j, (M * Q) v j ^ 2 ≤ ∑ j, M v j ^ 2 := by
    let c : ℝ := ∑ k, M v k * Real.sqrt (w k)
    have hentry (j : Fin N) : (M * Q) v j = M v j - c * Real.sqrt (w j) := by
      simp only [Matrix.mul_apply, Q, biasAnnihilator, Matrix.of_apply, mul_sub, mul_ite, mul_one,
        mul_zero, sum_sub_distrib, sum_ite_eq', mem_univ, ↓reduceIte, ← mul_assoc, ← sum_mul, c]
    have hsq (j : Fin N) :
        (M v j - c * Real.sqrt (w j)) ^ 2 =
          M v j ^ 2 - 2 * c * (M v j * Real.sqrt (w j)) + c ^ 2 * w j := by
      have hwj : Real.sqrt (w j) ^ 2 = w j := Real.sq_sqrt (hw j)
      calc
        (M v j - c * Real.sqrt (w j)) ^ 2
            = M v j ^ 2 - 2 * c * (M v j * Real.sqrt (w j)) + c ^ 2 * Real.sqrt (w j) ^ 2 := by
              ring
        _ = M v j ^ 2 - 2 * c * (M v j * Real.sqrt (w j)) + c ^ 2 * w j := by rw [hwj]
    simp_rw [hentry, hsq, sum_add_distrib, sum_sub_distrib, ← mul_sum]
    have hc_eq : ∑ j, M v j * Real.sqrt (w j) = c := rfl
    rw [hc_eq, hsw, mul_one]
    nlinarith [sq_nonneg c]
  unfold frobSqRect frobInner
  simp only [← sq]
  exact sum_le_sum fun v _ => hrow v

private theorem biasAnnihilator_kills_const {V N : ℕ} (w : Fin N → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1) (b : Fin V → ℝ) :
    (Matrix.of fun v (_ : Fin N) => b v) * sqrtWeightDiag w * biasAnnihilator w = 0 := by
  ext v j
  have h1 (k : Fin N) :
      ((Matrix.of fun v (_ : Fin N) => b v) * sqrtWeightDiag w) v k = b v * Real.sqrt (w k) := by
    simp [Matrix.mul_apply, sqrtWeightDiag, Matrix.diagonal_apply]
  simp only [Matrix.mul_apply, h1, biasAnnihilator, Matrix.of_apply, Matrix.zero_apply, mul_sub,
    mul_ite, mul_one, mul_zero, sum_sub_distrib, sum_ite_eq', mem_univ, ↓reduceIte]
  have hterm (k : Fin N) :
      b v * Real.sqrt (w k) * (Real.sqrt (w k) * Real.sqrt (w j)) =
        (b v * Real.sqrt (w j)) * w k := by
    have hsq : Real.sqrt (w k) * Real.sqrt (w k) = w k := Real.mul_self_sqrt (hw k)
    calc
      b v * Real.sqrt (w k) * (Real.sqrt (w k) * Real.sqrt (w j))
          = (b v * Real.sqrt (w j)) * (Real.sqrt (w k) * Real.sqrt (w k)) := by ring
      _ = (b v * Real.sqrt (w j)) * w k := by rw [hsq]
  simp_rw [hterm, ← mul_sum, hsw, mul_one, sub_self]

/-- Spectral tail transfer lemma for a thresholded (`τ ≥ 0`) leading singular-value set `S`:
any rank-`≤ |S|` approximation `C` of `A` satisfying `a * ‖A - C‖_F² ≤ K` (`a ≥ 0`) enforces
the Eckart–Young tail floor `a * ∑_{i ∉ S} σ_i(A)² ≤ K`. -/
theorem spectral_energy_lower {m n : ℕ} (A C : Rect m n) (S : Finset (Fin n))
    (t a K : ℝ) (ht : 0 ≤ t) (ha : 0 ≤ a)
    (hi : ∀ i ∈ S, t ≤ svdSingVal A i ^ 2)
    (ho : ∀ i ∉ S, svdSingVal A i ^ 2 ≤ t)
    (hr : C.rank ≤ S.card) (h : a * frobSqRect (A - C) ≤ K) :
    a * (∑ i ∈ Sᶜ, svdSingVal A i ^ 2) ≤ K :=
  (mul_le_mul_of_nonneg_left (Vocab.frobLower A C S t ht hi ho hr) ha).trans h

/-- Conditional terminal rank-to-KL transfer for a thresholded (`t ≥ 0`) leading singular-value
set `S`: given a Fisher-projected witness `‖A - C‖_F² ≤ ∑ w_i Var_{p_i}(u_i)`, `C.rank ≤ |S|`,
and oscillation cap `osc(u_i) ≤ R`, yields `exp(-R)/2 * ∑_{i ∉ S} σ_i(A)² ≤ ∑ w_i KL(z_i, z_i + u_i)`.
See `constructive_terminal_rank_kld_lower` for the constructive proof discharging both `hproj`
and `hr` universally over all rank-`≤ |S|` + arbitrary-constant-bias student factorizations. -/
theorem terminal_rank_kld_lower {V N m : ℕ} (hv : 0 < V)
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i)
    (z u : Fin N → Fin V → ℝ) (R : ℝ)
    (hR : ∀ i, osc hv (u i) ≤ R)
    (A C : Rect m N) (S : Finset (Fin N)) (t : ℝ)
    (ht : 0 ≤ t)
    (hi : ∀ i ∈ S, t ≤ svdSingVal A i ^ 2)
    (ho : ∀ i ∉ S, svdSingVal A i ^ 2 ≤ t)
    (hr : C.rank ≤ S.card)
    (hproj : frobSqRect (A - C) ≤ ∑ i, w i * softmaxVar (z i) (u i)) :
    Real.exp (-R) / 2 * (∑ i ∈ Sᶜ, svdSingVal A i ^ 2) ≤
      ∑ i, w i * klSoftmax (z i) (z i + u i) := by
  refine (mul_le_mul_of_nonneg_left
    ((Vocab.frobLower A C S t ht hi ho hr).trans hproj)
    (by positivity : 0 ≤ Real.exp (-R) / 2)).trans ?_
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  rw [mul_left_comm]
  have v : 0 ≤ softmaxVar (z i) (u i) :=
    sum_nonneg fun j _ => mul_nonneg (softmaxVec_pos hv _ _).le (sq_nonneg _)
  exact mul_le_mul_of_nonneg_left
    ((mul_le_mul_of_nonneg_right
      (div_le_div_of_nonneg_right
        (Real.exp_le_exp.mpr (neg_le_neg (hR i))) (by norm_num)) v).trans
      (fisher_hoeffding_sandwich hv (z i) (u i)).1)
    (hw i)

/-- **Constructive universal terminal rank-to-KL lower bound** over ALL rank-`≤ r` student
factorizations with arbitrary context-independent bias (`s_i v = (W_S * H_S) v i + b v`, covering
both pre-bias `b = 0` and tail-bias-calibrated `b = bTail`; note `S.card = r` requires `r ≤ N`,
and a strictly positive floor requires `r < AT.rank`):
constructs `L = commonFisherMinorant α`, `D_w = sqrtWeightDiag w`, `Q = biasAnnihilator w`,
proves `A_S = L (W_S H_S + b 1ᵀ) D_w Q` has rank `≤ r` and `‖A_T - A_S‖_F² ≤ ∑ w_i Var_{p_i}(s_i - z_i)`,
and concludes `exp(-Rbar)/2 * ∑_{j ∉ S} σ_j(L Z D_w Q)² ≤ ∑ w_i KL(z_i, s_i)` (strictly positive
whenever `0 < ∑_{j ∉ S} σ_j(L Z D_w Q)²`). -/
theorem constructive_terminal_rank_kld_lower {V N r : ℕ} (hv : 0 < V)
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1)
    (Z : Rect V N) (α : Fin V → ℝ)
    (hα_nn : ∀ v, 0 ≤ α v)
    (hα_le : ∀ i v, α v ≤ softmaxVec (fun v' => Z v' i) v)
    (hA_pos : 0 < ∑ v, α v)
    (S : Finset (Fin N)) (hScard : S.card = r) (τ : ℝ) (hτ : 0 ≤ τ)
    (hi : ∀ j ∈ S, τ ≤ svdSingVal (commonFisherMinorant α * Z * sqrtWeightDiag w * biasAnnihilator w) j ^ 2)
    (ho : ∀ j ∉ S, svdSingVal (commonFisherMinorant α * Z * sqrtWeightDiag w * biasAnnihilator w) j ^ 2 ≤ τ)
    (WS : Rect V r) (HS : Rect r N) (b : Fin V → ℝ) (Rbar : ℝ)
    (hRbar : ∀ i, osc hv (fun v => (WS * HS) v i + b v - Z v i) ≤ Rbar) :
    let AT := commonFisherMinorant α * Z * sqrtWeightDiag w * biasAnnihilator w
    let z := fun i v => Z v i
    let s := fun i v => (WS * HS) v i + b v
    Real.exp (-Rbar) / 2 * (∑ j ∈ Sᶜ, svdSingVal AT j ^ 2) ≤
      ∑ i, w i * klSoftmax (z i) (s i) ∧
    (0 < ∑ j ∈ Sᶜ, svdSingVal AT j ^ 2 →
      0 < Real.exp (-Rbar) / 2 * (∑ j ∈ Sᶜ, svdSingVal AT j ^ 2)) := by
  intro AT z s
  let L := commonFisherMinorant α
  let Dw := sqrtWeightDiag w
  let Q := biasAnnihilator w
  let Bmat : Rect V N := Matrix.of fun v _ => b v
  let Zhat : Rect V N := WS * HS + Bmat
  let AS : Rect V N := L * (WS * HS) * Dw * Q
  have hbias_zero : L * Bmat * Dw * Q = 0 := by
    rw [Matrix.mul_assoc L Bmat Dw, Matrix.mul_assoc L (Bmat * Dw) Q,
      biasAnnihilator_kills_const w hw hsw b, Matrix.mul_zero]
  have hdiff_eq : AT - AS = L * (Z - Zhat) * Dw * Q := by
    have hZhat : L * Zhat * Dw * Q = AS := by
      dsimp only [Zhat, AS]
      rw [Matrix.mul_add, Matrix.add_mul, Matrix.add_mul, hbias_zero, add_zero]
    rw [← hZhat]
    dsimp only [AT]
    rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.sub_mul]
  have hrank : AS.rank ≤ S.card := by
    rw [hScard]
    exact (Matrix.rank_mul_le_left _ _).trans
      ((Matrix.rank_mul_le_left _ _).trans
        ((Matrix.rank_mul_le_right _ _).trans
          ((Matrix.rank_mul_le_left _ _).trans (Matrix.rank_le_width WS))))
  have hproj : frobSqRect (AT - AS) ≤ ∑ i, w i * softmaxVar (z i) (fun v => s i v - z i v) := by
    rw [hdiff_eq]
    refine (biasAnnihilator_frob_le w hw hsw (L * (Z - Zhat) * Dw)).trans ?_
    have hcol :
        frobSqRect (L * (Z - Zhat) * Dw) =
          ∑ i : Fin N, w i * normSq (L.mulVec (fun v => s i v - z i v)) := by
      unfold frobSqRect frobInner normSq
      simp only [← sq]
      rw [sum_comm]
      refine sum_congr rfl fun i _ => ?_
      rw [mul_sum]
      refine sum_congr rfl fun v _ => ?_
      have hentry :
          (L * (Z - Zhat) * Dw) v i =
            -(L.mulVec (fun v' => s i v' - z i v') v * Real.sqrt (w i)) := by
        simp only [Matrix.mul_apply, Dw, sqrtWeightDiag, Matrix.diagonal_apply, mul_ite, mul_zero,
          sum_ite_eq', mem_univ, ↓reduceIte, Matrix.sub_apply, Matrix.mulVec, dotProduct, Zhat,
          Bmat, Matrix.add_apply, Matrix.of_apply, z, s]
        rw [← neg_mul]
        congr 1
        rw [← sum_neg_distrib]
        refine sum_congr rfl fun k _ => by ring
      rw [hentry, neg_sq, mul_pow, Real.sq_sqrt (hw i), mul_comm]
    rw [hcol]
    exact sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (common_fisher_minorant (z i) α _ hα_nn (hα_le i) hA_pos) (hw i)
  have hkl := terminal_rank_kld_lower hv w hw z (fun i v => s i v - z i v) Rbar hRbar AT AS S τ hτ
    hi ho hrank hproj
  have hs_eq : ∀ i, z i + (fun v => s i v - z i v) = s i := fun i => by
    funext v; simp
  simp_rw [hs_eq] at hkl
  exact ⟨hkl, fun hpos => mul_pos (div_pos (Real.exp_pos _) (by norm_num)) hpos⟩

/-- Exact `CED` cross-layer shared-KV energy expansion across `m` consumer decoder layers:
`‖∑_{d < m} u_d‖² = ∑_d ∑_e ⟨u_d, u_e⟩`. -/
theorem ced_shared_bank_energy_identity {m n : ℕ} (u : Fin m → Vec n) :
    ‖∑ i, u i‖ ^ 2 = ∑ i, ∑ j, inner ℝ (u i) (u j) := by
  rw [← real_inner_self_eq_norm_sq, sum_inner]
  simp only [inner_sum]

/-- Coherent `CED` shared-KV cross-layer amplification floor: when `m` consumer decoder layers
share pairwise coherent response inner products `⟨u_i, u_j⟩ ≥ a`, the cumulative error energy
satisfies `(m : ℝ)² * a ≤ ‖∑_{d < m} u_d‖²`, which is strictly positive whenever `0 < m` and `0 < a`. -/
theorem ced_coherent_amplification_floor {m n : ℕ} (u : Fin m → Vec n) (a : ℝ)
    (h : ∀ i j, a ≤ inner ℝ (u i) (u j)) :
    (m : ℝ) ^ 2 * a ≤ ‖∑ i, u i‖ ^ 2 ∧
    (0 < m → 0 < a → 0 < (m : ℝ) ^ 2 * a) := by
  constructor
  · rw [ced_shared_bank_energy_identity]
    have t := sum_le_sum (s := univ) fun i _ =>
      sum_le_sum (s := univ) fun j _ => h i j
    simpa [sq, mul_assoc] using t
  · intro hm ha
    have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
    positivity

/-- Exact `CSA2` support-omission output discrepancy identity: for omitted probability mass
`p ∈ [0, 1]`, if dense retrieval `d` decomposes as `(1 - p) • r + p • o` with retained part `r`
and omitted part `o`, then `‖r - d‖ = p * ‖r - o‖`. -/
theorem csa2_omission_norm_exact {n : ℕ} (r d o : Vec n) {p : ℝ}
    (hp : p ∈ Set.Icc (0 : ℝ) 1) (h : d = (1 - p) • r + p • o) :
    ‖r - d‖ = p * ‖r - o‖ := by
  have t : r - d = p • (r - o) := by
    rw [h, sub_smul, one_smul, smul_sub]
    abel
  rw [t, norm_smul, Real.norm_eq_abs, abs_of_nonneg hp.1]

/-- Centroid-collapse logit-error lower bound: collapsing two keys with logits `a, b` onto any
shared group logit `r` incurs average absolute logit error at least `|a - b| / 2`. -/
theorem centroid_collapse_osc_lower {a b r : ℝ} :
    |a - b| / 2 ≤ (|a - r| + |b - r|) / 2 := by
  rw [abs_sub_comm b r]
  exact div_le_div_of_nonneg_right (abs_sub_le a r b) (by norm_num)

/-- Exact normalized grouped-attention conditional KL decomposition and irreducible lower bound:
for any positive probability distribution `π` (`∑ π = 1`) and positive group-mass distribution
`Phat` (`∑ Phat = 1`) defining the group-uniform student `q i = Phat (I i) / |fiber I (I i)|`:
1. `KL(π ‖ q) = KL(P ‖ Phat) + ∑_j P_j * KL(π(· | P_j) ‖ Unif(P_j))`,
2. Both `KL(P ‖ Phat) ≥ 0` and every conditional term `KL(π(· | P_j) ‖ Unif(P_j)) ≥ 0`,
3. Irreducible lower bound: `∑_j P_j * KL(π(· | P_j) ‖ Unif(P_j)) ≤ KL(π ‖ q)` (cannot be
   removed by any calibration of group masses `Phat` alone). -/
theorem grouped_conditional_kl_decomp {m r : ℕ} (I : Fin m → Fin r)
    (hi : Function.Surjective I) (π : Fin m → ℝ) (Phat : Fin r → ℝ)
    (hπ : ∀ i, 0 < π i) (hPhat : ∀ j, 0 < Phat j)
    (hsπ : ∑ i, π i = 1) (hsPhat : ∑ j, Phat j = 1) :
    let P := fun j : Fin r => ∑ i ∈ fiber I j, π i
    let q := fun i : Fin m => Phat (I i) / ((fiber I (I i)).card : ℝ)
    let condKL := fun j : Fin r =>
      ∑ i ∈ fiber I j, (π i / P j) * Real.log ((π i / P j) / (1 / ((fiber I j).card : ℝ)))
    (∑ i : Fin m, π i * Real.log (π i / q i)) =
      (∑ j : Fin r, P j * Real.log (P j / Phat j)) + (∑ j : Fin r, P j * condKL j) ∧
    0 ≤ (∑ j : Fin r, P j * Real.log (P j / Phat j)) ∧
    (∀ j : Fin r, 0 ≤ condKL j) ∧
    (∑ j : Fin r, P j * condKL j) ≤ ∑ i : Fin m, π i * Real.log (π i / q i) := by
  intro P q condKL
  have hPpos (j : Fin r) : 0 < P j := sum_pos (fun i _ => hπ i) (fiber_live hi j)
  have hCpos (j : Fin r) : 0 < ((fiber I j).card : ℝ) :=
    Nat.cast_pos.mpr (fiber_live hi j).card_pos
  have hsP : ∑ j : Fin r, P j = 1 := by
    have hf : ∑ j : Fin r, ∑ i ∈ fiber I j, π i = ∑ i : Fin m, π i := by
      simpa [fiber] using sum_fiberwise (s := (univ : Finset (Fin m))) (g := I) (f := π)
    exact hf.trans hsπ
  have hdecomp :
      (∑ i : Fin m, π i * Real.log (π i / q i)) =
        (∑ j : Fin r, P j * Real.log (P j / Phat j)) + (∑ j : Fin r, P j * condKL j) := by
    have hgroup :
        (∑ i : Fin m, π i * Real.log (π i / q i)) =
          ∑ j : Fin r, ∑ i ∈ fiber I j, π i * Real.log (π i / q i) := by
      simpa [fiber] using (sum_fiberwise (s := (univ : Finset (Fin m))) (g := I)
        (f := fun i => π i * Real.log (π i / q i))).symm
    rw [hgroup, ← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    have hterm : ∀ i ∈ fiber I j,
        π i * Real.log (π i / q i) =
          π i * Real.log (P j / Phat j) +
          P j * ((π i / P j) * Real.log ((π i / P j) / (1 / ((fiber I j).card : ℝ)))) := by
      intro i him
      have hIj : I i = j := (mem_filter.mp him).2
      have hqi : q i = Phat j / ((fiber I j).card : ℝ) := by simp [q, hIj]
      have hcancel : P j * (π i / P j) = π i := mul_div_cancel₀ _ (hPpos j).ne'
      have hlog :
          Real.log (π i / q i) =
            Real.log (P j / Phat j) + Real.log ((π i / P j) / (1 / ((fiber I j).card : ℝ))) := by
        rw [hqi, ← Real.log_mul (div_pos (hPpos j) (hPhat j)).ne'
          (div_pos (div_pos (hπ i) (hPpos j)) (div_pos zero_lt_one (hCpos j))).ne']
        congr 1
        field_simp [(hPpos j).ne', (hPhat j).ne', (hCpos j).ne']
      rw [hlog, mul_add, ← mul_assoc, hcancel]
    rw [sum_congr rfl hterm, sum_add_distrib, ← sum_mul, ← mul_sum]
  have hcoarse_nn : 0 ≤ ∑ j : Fin r, P j * Real.log (P j / Phat j) := by
    have hkp := Sub5.kl_class_partition_nonneg P Phat hPpos hPhat hsP hsPhat univ
    linarith [hkp.2.1, hkp.2.2.1, hkp.2.2.2]
  have hcond_nn (j : Fin r) : 0 ≤ condKL j := by
    let u : ℝ := 1 / ((fiber I j).card : ℝ)
    have hu_pos : 0 < u := div_pos zero_lt_one (hCpos j)
    have hpt (i : Fin m) :
        0 ≤ (π i / P j) * Real.log ((π i / P j) / u) - (π i / P j) + u := by
      have hp_pos : 0 < π i / P j := div_pos (hπ i) (hPpos j)
      have hlog := Real.log_le_sub_one_of_pos (div_pos hu_pos hp_pos)
      have hinv : Real.log (u / (π i / P j)) = -Real.log ((π i / P j) / u) := by
        rw [Real.log_div hu_pos.ne' hp_pos.ne', Real.log_div hp_pos.ne' hu_pos.ne']
        ring
      rw [hinv] at hlog
      have hmul := mul_le_mul_of_nonneg_left hlog hp_pos.le
      have hcancel : (π i / P j) * (u / (π i / P j) - 1) = u - (π i / P j) := by
        field_simp [(hπ i).ne', (hPpos j).ne']
      linarith [hcancel]
    have hsum_nn := sum_nonneg fun i (_ : i ∈ fiber I j) => hpt i
    have hsum_p : ∑ i ∈ fiber I j, π i / P j = 1 := by
      rw [← sum_div, div_self (hPpos j).ne']
    have hsum_u : ∑ _ ∈ fiber I j, u = 1 := by
      rw [sum_const, nsmul_eq_mul]
      dsimp only [u]
      field_simp [(hCpos j).ne']
    simp_rw [sum_add_distrib, sum_sub_distrib, hsum_p, hsum_u] at hsum_nn
    dsimp only [condKL, u] at hsum_nn ⊢
    linarith
  exact ⟨hdecomp, hcoarse_nn, hcond_nn, by linarith⟩

/-- Generic reverse-triangle squared-norm lower bound `max 0 (a - b)² ≤ ‖x + y‖²`. -/
theorem robust_jump_floor {n : ℕ} (x y : Vec n) (a b : ℝ)
    (h : a ≤ ‖x‖) (g : ‖y‖ ≤ b) :
    max 0 (a - b) ^ 2 ≤ ‖x + y‖ ^ 2 := by
  apply pow_le_pow_left₀ (le_max_left _ _)
  refine max_le (norm_nonneg _) (sub_le_iff_le_add.mpr ?_)
  have l := norm_sub_le (x + y) y
  rw [add_sub_cancel_right] at l
  exact h.trans (l.trans (add_le_add le_rfl g))

/-- Explicit DeepSeekMoE single-expert routing-flip discrete jump floor: if a routing flip
exchanges expert `F_i` for expert `F_j` with weight `w ≥ 0`, expert output separation
`‖F_j - F_i‖ ≥ η`, and remainder perturbation `‖r‖ ≤ ε`, then the MoE output jump
`ΔM = (w • F_j - w • F_i) + r` satisfies `max 0 (w * η - ε)² ≤ ‖ΔM‖²`. -/
theorem moe_routing_flip_jump_floor {d : ℕ} (F_i F_j r : Vec d) {w η ε : ℝ}
    (hw : 0 ≤ w) (hsep : η ≤ ‖F_j - F_i‖) (hr : ‖r‖ ≤ ε) :
    max 0 (w * η - ε) ^ 2 ≤ ‖(w • F_j - w • F_i) + r‖ ^ 2 := by
  have hx : w * η ≤ ‖w • F_j - w • F_i‖ := by
    rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_nonneg hw]
    exact mul_le_mul_of_nonneg_left hsep hw
  exact robust_jump_floor (w • F_j - w • F_i) r (w * η) ε hx hr

/-- Exact Engram hash-collision merged-fiber weighted squared-error increase: merging two disjoint
address fibers `A, B` with positive total weights `W_A, W_B` and optimal fiber means `μ_A, μ_B`
increases the minimum address-only weighted squared error by exactly
`(W_A * W_B) / (W_A + W_B) * ‖μ_A - μ_B‖²`. -/
theorem engram_collision_mse_gap {ι : Type*} [DecidableEq ι] {d : ℕ} (A B : Finset ι)
    (hdisj : Disjoint A B) (w : ι → ℝ) (r : ι → Vec d)
    (hwA : ∀ i ∈ A, 0 ≤ w i) (hwB : ∀ i ∈ B, 0 ≤ w i)
    (hWA : 0 < ∑ i ∈ A, w i) (hWB : 0 < ∑ i ∈ B, w i) :
    let WA := ∑ i ∈ A, w i
    let WB := ∑ i ∈ B, w i
    let WAB := WA + WB
    let μA := WA⁻¹ • ∑ i ∈ A, w i • r i
    let μB := WB⁻¹ • ∑ i ∈ B, w i • r i
    let μAB := WAB⁻¹ • ∑ i ∈ A ∪ B, w i • r i
    (∑ i ∈ A ∪ B, w i * ‖r i - μAB‖ ^ 2) -
      ((∑ i ∈ A, w i * ‖r i - μA‖ ^ 2) + (∑ i ∈ B, w i * ‖r i - μB‖ ^ 2)) =
      (WA * WB / WAB) * ‖μA - μB‖ ^ 2 := by
  intro WA WB WAB μA μB μAB
  have hWAB_pos : 0 < WAB := add_pos hWA hWB
  have hWAB_ne : WA + WB ≠ 0 := hWAB_pos.ne'
  have hsumAB : ∑ i ∈ A ∪ B, w i • r i = WA • μA + WB • μB := by
    rw [sum_union hdisj]
    have hA : ∑ i ∈ A, w i • r i = WA • μA := by
      dsimp only [μA]; rw [smul_smul, mul_inv_cancel₀ hWA.ne', one_smul]
    have hB : ∑ i ∈ B, w i • r i = WB • μB := by
      dsimp only [μB]; rw [smul_smul, mul_inv_cancel₀ hWB.ne', one_smul]
    rw [hA, hB]
  have hμAB : μAB = (WA / WAB) • μA + (WB / WAB) • μB := by
    calc
      μAB = WAB⁻¹ • (WA • μA + WB • μB) := by dsimp only [μAB]; rw [hsumAB]
      _ = (WAB⁻¹ * WA) • μA + (WAB⁻¹ * WB) • μB := by
          rw [smul_add, smul_smul WAB⁻¹ WA μA, smul_smul WAB⁻¹ WB μB]
      _ = (WA / WAB) • μA + (WB / WAB) • μB := by
          rw [div_eq_inv_mul, div_eq_inv_mul]
  have hdiffA : μA - μAB = (WB / WAB) • (μA - μB) := by
    rw [hμAB]
    have h1 : (1 : ℝ) - WA / WAB = WB / WAB := by
      dsimp only [WAB]; field_simp [hWAB_ne]; ring
    calc
      μA - ((WA / WAB) • μA + (WB / WAB) • μB)
          = ((1 : ℝ) - WA / WAB) • μA - (WB / WAB) • μB := by
            rw [sub_smul, one_smul, sub_add_eq_sub_sub]
      _ = (WB / WAB) • μA - (WB / WAB) • μB := by rw [h1]
      _ = (WB / WAB) • (μA - μB) := (smul_sub _ _ _).symm
  have hdiffB : μB - μAB = (-(WA / WAB)) • (μA - μB) := by
    rw [hμAB]
    have h1 : (1 : ℝ) - WB / WAB = WA / WAB := by
      dsimp only [WAB]; field_simp [hWAB_ne]; ring
    calc
      μB - ((WA / WAB) • μA + (WB / WAB) • μB)
          = ((1 : ℝ) - WB / WAB) • μB - (WA / WAB) • μA := by
            rw [sub_smul, one_smul]; abel
      _ = (WA / WAB) • μB - (WA / WAB) • μA := by rw [h1]
      _ = (-(WA / WAB)) • (μA - μB) := by
            rw [neg_smul, smul_sub, neg_sub]
  have hpA := (ssd_fiber_projection A w r hwA hWA μAB).1
  have hpB := (ssd_fiber_projection B w r hwB hWB μAB).1
  dsimp only at hpA hpB
  rw [sum_union hdisj, hpA, hpB]
  change ((∑ i ∈ A, w i * ‖r i - μA‖ ^ 2) + WA * ‖μA - μAB‖ ^ 2) +
    ((∑ i ∈ B, w i * ‖r i - μB‖ ^ 2) + WB * ‖μB - μAB‖ ^ 2) - _ = _
  rw [hdiffA, hdiffB, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
    mul_pow, mul_pow, sq_abs, sq_abs]
  have halg : WA * (WB / WAB) ^ 2 + WB * (-(WA / WAB)) ^ 2 = WA * WB / WAB := by
    dsimp only [WAB]
    field_simp [hWAB_ne]
    ring
  calc
    (∑ i ∈ A, w i * ‖r i - μA‖ ^ 2) + WA * ((WB / WAB) ^ 2 * ‖μA - μB‖ ^ 2) +
        ((∑ i ∈ B, w i * ‖r i - μB‖ ^ 2) + WB * ((-(WA / WAB)) ^ 2 * ‖μA - μB‖ ^ 2)) -
        ((∑ i ∈ A, w i * ‖r i - μA‖ ^ 2) + ∑ i ∈ B, w i * ‖r i - μB‖ ^ 2)
        = (WA * (WB / WAB) ^ 2 + WB * (-(WA / WAB)) ^ 2) * ‖μA - μB‖ ^ 2 := by ring
    _ = (WA * WB / WAB) * ‖μA - μB‖ ^ 2 := by rw [halg]

/-- Exact fixed-gate Engram fiber projection optimality with nonnegative weights `∀ i ∈ S, 0 ≤ w i`:
for a fixed scalar gate `g i` and fiber `S` with positive gated weight `D = ∑_{i ∈ S} w i * (g i)² > 0`,
the weighted least-squares row `v* = D⁻¹ • ∑ w i * g i • r i` globally minimizes gated weighted
squared error, attains the nonnegative closed-form floor `0 ≤ loss v* = ∑ w i ‖r i‖² - ‖m‖² / D`. -/
theorem engram_gated_projection_opt {ι : Type*} {d : ℕ} (S : Finset ι)
    (w g : ι → ℝ) (r : ι → Vec d)
    (hw : ∀ i ∈ S, 0 ≤ w i)
    (hD : 0 < ∑ i ∈ S, w i * g i ^ 2) (v : Vec d) :
    let D := ∑ i ∈ S, w i * g i ^ 2
    let m := ∑ i ∈ S, (w i * g i) • r i
    let vstar := D⁻¹ • m
    let loss := fun a : Vec d => ∑ i ∈ S, w i * ‖r i - g i • a‖ ^ 2
    loss v = loss vstar + D * ‖vstar - v‖ ^ 2 ∧
    0 ≤ loss vstar ∧
    loss vstar ≤ loss v ∧
    loss vstar = (∑ i ∈ S, w i * ‖r i‖ ^ 2) - ‖m‖ ^ 2 / D := by
  intro D m vstar loss
  have hexp (a : Vec d) :
      loss a = (∑ i ∈ S, w i * ‖r i‖ ^ 2) - 2 * inner ℝ m a + D * ‖a‖ ^ 2 := by
    have hpt (i : ι) :
        w i * ‖r i - g i • a‖ ^ 2 =
          w i * ‖r i‖ ^ 2 - 2 * inner ℝ ((w i * g i) • r i) a + (w i * g i ^ 2) * ‖a‖ ^ 2 := by
      rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
        real_inner_smul_right, real_inner_smul_left]
      ring
    unfold loss D m
    simp_rw [hpt, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_inner, ← sum_mul]
  have hmv : inner ℝ m vstar = ‖m‖ ^ 2 / D := by
    dsimp only [vstar]
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq, div_eq_inv_mul]
  have hvnorm : D * ‖vstar‖ ^ 2 = ‖m‖ ^ 2 / D := by
    dsimp only [vstar]
    rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, inv_pow]
    field_simp [hD.ne']
  have hfloor : loss vstar = (∑ i ∈ S, w i * ‖r i‖ ^ 2) - ‖m‖ ^ 2 / D := by
    rw [hexp vstar, hmv, hvnorm]
    ring
  have hpyth : loss v = loss vstar + D * ‖vstar - v‖ ^ 2 := by
    rw [hexp v, hfloor, norm_sub_sq_real, mul_add, mul_sub, hvnorm]
    have hcross : D * (2 * inner ℝ vstar v) = 2 * inner ℝ m v := by
      dsimp only [vstar]
      rw [real_inner_smul_left]
      have hDc : D * (D⁻¹ * inner ℝ m v) = inner ℝ m v := by
        rw [← mul_assoc, mul_inv_cancel₀ hD.ne', one_mul]
      linarith
    linarith
  have hnn : 0 ≤ loss vstar :=
    sum_nonneg fun i hi => mul_nonneg (hw i hi) (sq_nonneg _)
  refine ⟨hpyth, hnn, ?_, hfloor⟩
  rw [hpyth]
  exact le_add_of_nonneg_right (mul_nonneg hD.le (sq_nonneg _))

/-! ## §4. Finite Two-Phase `CED`, Delayed Single-Pass `mHC` & `CSA2 -> Dyadic` Bridge -/

/-- Optional concurrent-vs-serial sublayer gain comparison: for nonnegative sublayer gains
`L_att, L_moe ≥ 0`, a concurrent residual update has scalar gain `1 + L_att + L_moe ≤ (1 + L_att)(1 + L_moe)`.
Note: DeepSeek-V4.1's native Single-Pass `mHC` preserves sequential attention/FFN ordering with
one-block-delayed input-mixing coefficients; see `single_pass_mhc_delayed_recurrence`. -/
theorem concurrent_vs_serial_gain_le {L_att L_moe : ℝ}
    (ha : 0 ≤ L_att) (hm : 0 ≤ L_moe) :
    1 + L_att + L_moe ≤ (1 + L_att) * (1 + L_moe) := by
  nlinarith

private theorem frob_sqrt_add_le {k d : ℕ} (A B : Rect k d) :
    Real.sqrt (frobSqRect (A + B)) ≤ Real.sqrt (frobSqRect A) + Real.sqrt (frobSqRect B) := by
  have h1 : frobSqRect (A + B) = frobSqRect A + 2 * frobInner A B + frobSqRect B := by
    unfold frobSqRect frobInner
    have hpt (i : Fin k) (j : Fin d) :
        (A i j + B i j) * (A i j + B i j) = A i j * A i j + 2 * (A i j * B i j) + B i j * B i j := by
      ring
    simp only [Matrix.add_apply]
    simp_rw [hpt, sum_add_distrib, ← mul_sum]
  have hcs : frobInner A B ≤ Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B) := by
    have hcs_sq : (frobInner A B) ^ 2 ≤ frobSqRect A * frobSqRect B := by
      let u : Fin (k * d) → ℝ := fun idx => A (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2
      let v : Fin (k * d) → ℝ := fun idx => B (finProdFinEquiv.symm idx).1 (finProdFinEquiv.symm idx).2
      have hinner : frobInner A B = ∑ idx : Fin (k * d), u idx * v idx := by
        unfold frobInner
        rw [← Fintype.sum_prod_type', ← Equiv.sum_comp finProdFinEquiv.symm]
      have hA : frobSqRect A = ∑ idx : Fin (k * d), u idx ^ 2 := by
        unfold frobSqRect frobInner
        simp only [← sq]
        rw [← Fintype.sum_prod_type', ← Equiv.sum_comp finProdFinEquiv.symm]
      have hB : frobSqRect B = ∑ idx : Fin (k * d), v idx ^ 2 := by
        unfold frobSqRect frobInner
        simp only [← sq]
        rw [← Fintype.sum_prod_type', ← Equiv.sum_comp finProdFinEquiv.symm]
      rw [hinner, hA, hB]
      exact sum_mul_sq_le_sq_mul_sq univ u v
    have hnn : 0 ≤ Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B) :=
      mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    have hprod_sq : (Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B)) ^ 2 =
        frobSqRect A * frobSqRect B := by
      rw [mul_pow, Real.sq_sqrt (frobSqRect_nonneg A), Real.sq_sqrt (frobSqRect_nonneg B)]
    nlinarith [sq_nonneg (frobInner A B - Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B))]
  have hsq_le : frobSqRect (A + B) ≤ (Real.sqrt (frobSqRect A) + Real.sqrt (frobSqRect B)) ^ 2 := by
    have hexp : (Real.sqrt (frobSqRect A) + Real.sqrt (frobSqRect B)) ^ 2 =
        frobSqRect A + 2 * (Real.sqrt (frobSqRect A) * Real.sqrt (frobSqRect B)) + frobSqRect B := by
      rw [add_sq, Real.sq_sqrt (frobSqRect_nonneg A), Real.sq_sqrt (frobSqRect_nonneg B)]
      ring
    linarith
  exact Real.sqrt_le_iff.mpr ⟨add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _), hsq_le⟩

/-- **Coupled Delayed-Coefficient Single-Pass `mHC` Recurrence** (faithful to DeepSeek-V4.1 Eq. 6):
For multi-rail states `X t, Xh t : Rect k d` evolving via `Xh (t + 1) - X (t + 1) =
H t * (Xh t - X t) + D t` with doubly stochastic Birkhoff mixers `H t` (`opNormRect (H t) = 1`,
`V71.birkhoff_op_eq_one` & `V71.birkhoff_tensor`) and one-block-delayed mixing-coefficient error
`a t` consumed inside `D t` (`√‖D t‖_F² ≤ L_x t * e t + γ_x t * a t + b_x t`) and updated along
the same traversal (`a (t + 1) ≤ L_a t * e t + ρ_a t * a t + b_a t`), **derives** the exact
coupled `2 × 2` recurrence matrix `M t = !![1 + L_x t, γ_x t; L_a t, ρ_a t]` (with the `1` gain
coming directly from Birkhoff Frobenius contraction `‖H t (Xh t - X t)‖_F ≤ ‖Xh t - X t‖_F`) and
bounds both `e T = √‖Xh T - X T‖_F²` and `a T` via `V71.rail_majorant`. -/
theorem single_pass_mhc_delayed_recurrence {k d : ℕ} (hk : 0 < k) (T : ℕ)
    (H : ℕ → Rect k k) (X Xh D : ℕ → Rect k d) (a : ℕ → ℝ)
    (Lx γx bx La ρa ba : ℕ → ℝ) (e0 a0 : ℝ)
    (hrow : ∀ t < T, rowStochastic (H t))
    (hcol : ∀ t < T, ∀ j, ∑ i, H t i j = 1)
    (hLx : ∀ t < T, 0 ≤ Lx t) (hγx : ∀ t < T, 0 ≤ γx t)
    (hLa : ∀ t < T, 0 ≤ La t) (hρa : ∀ t < T, 0 ≤ ρa t)
    (he0 : Real.sqrt (frobSqRect (Xh 0 - X 0)) ≤ e0) (ha0 : a 0 ≤ a0)
    (hupd : ∀ t < T, Xh (t + 1) - X (t + 1) = H t * (Xh t - X t) + D t)
    (hD : ∀ t < T, Real.sqrt (frobSqRect (D t)) ≤
      Lx t * Real.sqrt (frobSqRect (Xh t - X t)) + γx t * a t + bx t)
    (ha_step : ∀ t < T, a (t + 1) ≤
      La t * Real.sqrt (frobSqRect (Xh t - X t)) + ρa t * a t + ba t) :
    let M : ℕ → Rect 2 2 := fun t => !![1 + Lx t, γx t; La t, ρa t]
    let bvec : ℕ → Fin 2 → ℝ := fun t => ![bx t, ba t]
    let init : Fin 2 → ℝ := ![e0, a0]
    (∀ t < T, opNormRect (H t) = 1) ∧
    Real.sqrt (frobSqRect (Xh T - X T)) ≤ railBudget M bvec init T 0 ∧
    a T ≤ railBudget M bvec init T 1 := by
  intro M bvec init
  let state : ℕ → Fin 2 → ℝ := fun t => ![Real.sqrt (frobSqRect (Xh t - X t)), a t]
  have hM_nn : ∀ t < T, ∀ i j : Fin 2, 0 ≤ M t i j := by
    intro t ht i j
    fin_cases i <;> fin_cases j <;> dsimp [M]
    · linarith [hLx t ht]
    · exact hγx t ht
    · exact hLa t ht
    · exact hρa t ht
  have h0 : ∀ i : Fin 2, state 0 i ≤ init i := by
    intro i
    fin_cases i
    · exact he0
    · exact ha0
  have hstep : ∀ t < T, ∀ i : Fin 2, state (t + 1) i ≤ (M t).mulVec (state t) i + bvec t i := by
    intro t ht i
    fin_cases i
    · dsimp only [state, M, bvec, Matrix.mulVec, dotProduct]
      rw [Fin.sum_univ_two]
      dsimp
      have htri : Real.sqrt (frobSqRect (Xh (t + 1) - X (t + 1))) ≤
          Real.sqrt (frobSqRect (H t * (Xh t - X t))) + Real.sqrt (frobSqRect (D t)) := by
        rw [hupd t ht]
        exact frob_sqrt_add_le _ _
      have hbirk : Real.sqrt (frobSqRect (H t * (Xh t - X t))) ≤
          Real.sqrt (frobSqRect (Xh t - X t)) :=
        Real.sqrt_le_sqrt (birkhoff_tensor (hrow t ht) (hcol t ht) (Xh t - X t))
      linarith [hD t ht]
    · dsimp only [state, M, bvec, Matrix.mulVec, dotProduct]
      rw [Fin.sum_univ_two]
      dsimp
      linarith [ha_step t ht]
  have hmaj := rail_majorant M bvec state init T h0 hM_nn hstep
  exact ⟨fun t ht => birkhoff_op_eq_one hk (hrow t ht) (hcol t ht), hmaj 0, hmaj 1⟩

private theorem transportBudget_finite (e L b : ℕ → ℝ) (x : ℝ) (N : ℕ)
    (hL : ∀ i < N, 0 ≤ L i) (hx : e 0 ≤ x)
    (he : ∀ i < N, e (i + 1) ≤ L i * e i + b i) :
    ∀ n ≤ N, e n ≤ transportBudget L b x n := by
  intro n hn
  induction n with
  | zero => exact hx
  | succ k ih =>
    have hk : k < N := by omega
    refine (he k hk).trans ?_
    simp only [transportBudget]
    exact add_le_add (mul_le_mul_of_nonneg_left (ih (by omega)) (hL k hk)) le_rfl

/-- Finite-horizon two-phase DeepSeek-V4.1 `CED` (`20` Encoder + `20` Decoder) scalar error
certificate with valid finite source map `∀ d < 20, src d ≤ 20`: propagates initial error
`e 0 ≤ x` through the `20` encoder layers, maps stored encoder KV errors `k s ≤ c s * e s + r s`
for `s ≤ 20` into the `20` decoder layers, and bounds final decoder error `f 20`. -/
theorem ced_two_phase_scalar_bound (L b c r A a B e k f : ℕ → ℝ)
    (src : ℕ → ℕ) (x : ℝ)
    (hsrc : ∀ d < 20, src d ≤ 20)
    (hL : ∀ i < 20, 0 ≤ L i) (hc : ∀ s ≤ 20, 0 ≤ c s)
    (hA : ∀ d < 20, 0 ≤ A d) (ha : ∀ d < 20, 0 ≤ a d)
    (hx : e 0 ≤ x)
    (he : ∀ i < 20, e (i + 1) ≤ L i * e i + b i)
    (hk : ∀ s ≤ 20, k s ≤ c s * e s + r s)
    (hf : f 0 ≤ e 20)
    (hs : ∀ d < 20, f (d + 1) ≤ A d * f d + (B d + a d * k (src d))) :
    let E := transportBudget L b x
    f 20 ≤ transportBudget A
      (fun d => B d + a d * (c (src d) * E (src d) + r (src d)))
      (E 20) 20 := by
  intro E
  have u := transportBudget_finite e L b x 20 hL hx he
  refine transportBudget_finite f A _ (E 20) 20 hA (hf.trans (u 20 le_rfl)) ?_ 20 le_rfl
  intro d hd
  have hsd : src d ≤ 20 := hsrc d hd
  exact (hs d hd).trans
    (add_le_add le_rfl
      (add_le_add le_rfl
        (mul_le_mul_of_nonneg_left
          ((hk _ hsd).trans (add_le_add (mul_le_mul_of_nonneg_left (u _ hsd) (hc _ hsd)) le_rfl))
          (ha d hd))))

/-- Exact linearity of `transportBudget` separating the shared encoder-20 global KV bank error
`K20 = c 20 * E 20 + r 20` multiplied by decoder amplification factor `Γ_D = transportBudget A a 0 n`. -/
theorem ced_common_decoder_bank_unroll (A B a : ℕ → ℝ) (E20 K20 : ℝ) (n : ℕ) :
    transportBudget A (fun d => B d + a d * K20) E20 n =
      transportBudget A B E20 n + transportBudget A a 0 n * K20 := by
  induction n with
  | zero => simp [transportBudget]
  | succ k ih =>
    simp only [transportBudget, ih]
    ring

/-- Finite `20+20` `CED` shared encoder-20 bank certificate (`∀ d < 20, src d = 20`):
proves `f 20 ≤ transportBudget A B (E 20) 20 + transportBudget A a 0 20 * (c 20 * E 20 + r 20)`
explicitly isolating the 20-consumer decoder bank amplification factor `Γ_D = transportBudget A a 0 20`. -/
theorem ced_shared_encoder20_bound (L b A a B e f : ℕ → ℝ) (c20 r20 k20 x : ℝ)
    (hL : ∀ i < 20, 0 ≤ L i) (hc20 : 0 ≤ c20)
    (hA : ∀ d < 20, 0 ≤ A d) (ha : ∀ d < 20, 0 ≤ a d)
    (hx : e 0 ≤ x)
    (he : ∀ i < 20, e (i + 1) ≤ L i * e i + b i)
    (hk20 : k20 ≤ c20 * e 20 + r20)
    (hf : f 0 ≤ e 20)
    (hs : ∀ d < 20, f (d + 1) ≤ A d * f d + (B d + a d * k20)) :
    let E20 := transportBudget L b x 20
    f 20 ≤ transportBudget A B E20 20 + transportBudget A a 0 20 * (c20 * E20 + r20) := by
  intro E20
  have hE20 : e 20 ≤ E20 := transportBudget_finite e L b x 20 hL hx he 20 le_rfl
  have hk_bound : k20 ≤ c20 * E20 + r20 :=
    hk20.trans (add_le_add (mul_le_mul_of_nonneg_left hE20 hc20) le_rfl)
  have hdec : f 20 ≤ transportBudget A (fun d => B d + a d * (c20 * E20 + r20)) E20 20 := by
    refine transportBudget_finite f A _ E20 20 hA (hf.trans hE20) ?_ 20 le_rfl
    intro d hd
    exact (hs d hd).trans
      (add_le_add le_rfl (add_le_add le_rfl (mul_le_mul_of_nonneg_left hk_bound (ha d hd))))
  rwa [ced_common_decoder_bank_unroll] at hdec

/-- Constructive `CSA2` (`Full`/`Reindex`/`Reuse`) to Chord v7.3 dyadic `grouped_paged` attention
output bridge:
1. Directly derives the omitted-mass bound `‖r_ret - denseY q k v‖ ≤ 2 * M * p` from the exact
   mixture decomposition `denseY q k v = (1 - p) • r_ret + p • o_omit` (`p ∈ [0, 1]`,
   `‖r_ret‖ ≤ M`, `‖o_omit‖ ≤ M`) via `csa2_omission_norm_exact`,
2. Directly instantiates `Chord.V73.GroupedPaged.Subquadratic.ratio_bridge` for the dyadic
   grouped student `GroupedPaged.grouped I a v`, and
3. Combines with route/mode discrepancy `‖s_csa2 - r_ret‖ ≤ j` into
   `‖s_csa2 - GroupedPaged.grouped I a v‖ ≤ j + 2 * M * p + ratioBound I q k v a (GroupedPaged.grouped I a v)`. -/
theorem csa2_to_dyadic_attention_bridge
    {K E : Type*} [NormedAddCommGroup K] [InnerProductSpace ℝ K]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {pick : Policy} (hp : Nine pick) (s_doc m : ℕ) (hm : 0 < m)
    (q : K) (k : Fin m → K) (v : Fin m → E) (a : Fin (cost m) → ℝ)
    (s_csa2 r_ret o_omit : E) {j M p : ℝ}
    (hp_mem : p ∈ Set.Icc (0 : ℝ) 1)
    (hret : ‖r_ret‖ ≤ M) (homit : ‖o_omit‖ ≤ M)
    (hdecomp : denseY q k v = (1 - p) • r_ret + p • o_omit)
    (hs : ‖s_csa2 - r_ret‖ ≤ j) :
    let I := route hp s_doc m
    0 ≤ M ∧ 0 ≤ 2 * M * p ∧
    ‖r_ret - denseY q k v‖ ≤ 2 * M * p ∧
    ‖s_csa2 - GroupedPaged.grouped I a v‖ ≤
      j + 2 * M * p + ratioBound I q k v a (GroupedPaged.grouped I a v) := by
  intro I
  have hM : 0 ≤ M := (norm_nonneg r_ret).trans hret
  have hdiff_exact : r_ret - denseY q k v = p • (r_ret - o_omit) := by
    rw [hdecomp, sub_smul, one_smul, smul_sub]
    abel
  have hr : ‖r_ret - denseY q k v‖ ≤ 2 * M * p := by
    rw [hdiff_exact, norm_smul, Real.norm_eq_abs, abs_of_nonneg hp_mem.1]
    have hro : ‖r_ret - o_omit‖ ≤ 2 * M := by
      have h1 := norm_sub_le r_ret o_omit
      linarith
    nlinarith [hp_mem.1]
  have hrb := ratio_bridge hp s_doc hm q k v a
  dsimp only at hrb
  rw [norm_sub_rev] at hrb
  refine ⟨hM, by nlinarith [hp_mem.1], hr, ?_⟩
  exact (norm_sub_le_norm_sub_add_norm_sub s_csa2 (denseY q k v) (GroupedPaged.grouped I a v)).trans
    (add_le_add ((norm_sub_le_norm_sub_add_norm_sub s_csa2 r_ret (denseY q k v)).trans
      (add_le_add hs hr)) hrb)

/-! ## §5. Terminal Fisher Gram Certificate, Tail Marginal Bias & Master End-to-End Theorem -/

/-- Square-root teacher-weighted centered LM-head Fisher factor `rootFisher z W` with entries
`√(p_v) * (W_{v,j} - E_p[W_{·,j}])`, satisfying `(rootFisher z W)ᵀ (rootFisher z W) = Wᵀ F_p W`. -/
def rootFisher {V d : ℕ} (z : Fin V → ℝ) (W : Rect V d) : Rect V d :=
  fun i j => Real.sqrt (softmaxVec z i) * (W i j - softmaxMean z (fun k => W k j))

/-- Exact terminal Fisher Gram quadratic identity:
`softmaxVar z (W x) = xᵀ ((rootFisher z W)ᵀ * (rootFisher z W)) x`. -/
theorem terminal_fisher_gram_eq {V d : ℕ} (hv : 0 < V)
    (z : Fin V → ℝ) (W : Rect V d) (x : Fin d → ℝ) :
    softmaxVar z (W.mulVec x) =
      dotProduct x (((rootFisher z W).transpose * rootFisher z W).mulVec x) := by
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_transpose_mulVec]
  have he (i : Fin V) :
      (rootFisher z W).mulVec x i =
        Real.sqrt (softmaxVec z i) * (W.mulVec x i - softmaxMean z (W.mulVec x)) := by
    simp only [rootFisher, Matrix.mulVec, dotProduct, softmaxMean, mul_assoc, ← mul_sum]
    congr 1
    simp only [sub_mul, sum_sub_distrib, sum_mul, mul_assoc, mul_sum]
    rw [sum_comm (f := fun j k => softmaxVec z k * (W k j * x j))]
  unfold softmaxVar dotProduct
  refine sum_congr rfl fun i _ => ?_
  rw [he, ← sq, mul_pow, Real.sq_sqrt (softmaxVec_pos hv z i).le]

/-- Exact-real terminal Fisher standard-deviation decomposition for untied LM heads
(`z_S - z_T = W (h_S - h_T) + (W_S - W) h_S`):
`√Var_p(W x + D y) ≤ ‖rootFisher z W‖_op * ‖x‖ + √Var_p(D y)`. -/
theorem terminal_fisher_var_upper {V d : ℕ} (hv : 0 < V)
    (z : Fin V → ℝ) (W D : Rect V d) (x y : Vec d) :
    Real.sqrt (softmaxVar z (W.mulVec x.ofLp + D.mulVec y.ofLp)) ≤
      opNormRect (rootFisher z W) * ‖x‖ + Real.sqrt (softmaxVar z (D.mulVec y.ofLp)) := by
  let f := fun u : Fin V → ℝ =>
    (WithLp.toLp 2 (fun i => Real.sqrt (softmaxVec z i) * (u i - softmaxMean z u)) : Vec V)
  have e (u : Fin V → ℝ) : Real.sqrt (softmaxVar z u) = ‖f u‖ := by
    have h : softmaxVar z u = ‖f u‖ ^ 2 := by
      rw [vec_norm_sq_eq_normSq]
      exact sum_congr rfl fun i _ => by
        dsimp [f]
        rw [mul_pow, Real.sq_sqrt (softmaxVec_pos hv z i).le]
    rw [h, Real.sqrt_sq (norm_nonneg _)]
  have g (u v : Fin V → ℝ) : f (u + v) = f u + f v := by
    ext i
    simp only [f, PiLp.add_apply, Pi.add_apply, softmaxMean, mul_add, sum_add_distrib]
    ring
  have l : ‖f (W.mulVec x.ofLp)‖ = ‖(rootFisher z W).toEuclideanLin x‖ := by
    rw [← e, terminal_fisher_gram_eq hv, ← Matrix.mulVec_mulVec,
      Matrix.dotProduct_transpose_mulVec]
    refine (congrArg Real.sqrt ?_).trans (Real.sqrt_sq (norm_nonneg _))
    rw [vec_norm_sq_eq_normSq]
    simp only [normSq, dotProduct, toEuclideanLin_ofLp, sq]
  rw [e, e, g]
  exact (norm_add_le _ _).trans (add_le_add (l.le.trans (opNormRect_mulVec_le _ x)) le_rfl)

/-- Exact-real logit oscillation upper bound for `u = W x + D y`:
`osc(W x + D y) ≤ 2 * (opNormRect W * ‖x‖ + opNormRect D * ‖y‖)`. -/
theorem terminal_osc_upper {V d : ℕ} (hv : 0 < V)
    (W D : Rect V d) (x y : Vec d) :
    osc hv (W.mulVec x.ofLp + D.mulVec y.ofLp) ≤
      2 * (opNormRect W * ‖x‖ + opNormRect D * ‖y‖) := by
  let u := W.mulVec x.ofLp + D.mulVec y.ofLp
  let ne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hv⟩, mem_univ _⟩
  have hpt (v : Fin V) : |u v| ≤ opNormRect W * ‖x‖ + opNormRect D * ‖y‖ := by
    have h1 : |W.mulVec x.ofLp v| ≤ opNormRect W * ‖x‖ := by
      have hle := (PiLp.norm_apply_le (W.toEuclideanLin x) v).trans (opNormRect_mulVec_le W x)
      simpa only [toEuclideanLin_ofLp, Real.norm_eq_abs] using hle
    have h2 : |D.mulVec y.ofLp v| ≤ opNormRect D * ‖y‖ := by
      have hle := (PiLp.norm_apply_le (D.toEuclideanLin y) v).trans (opNormRect_mulVec_le D y)
      simpa only [toEuclideanLin_ofLp, Real.norm_eq_abs] using hle
    exact (abs_add_le _ _).trans (add_le_add h1 h2)
  have hsup : univ.sup' ne u ≤ opNormRect W * ‖x‖ + opNormRect D * ‖y‖ :=
    sup'_le ne u fun v _ => (le_abs_self (u v)).trans (hpt v)
  have hinf : -(opNormRect W * ‖x‖ + opNormRect D * ‖y‖) ≤ univ.inf' ne u :=
    le_inf' ne u fun v _ => (abs_le.mp (hpt v)).1
  dsimp only [osc]
  linarith

/-- Certified head-preserving tail-marginal-bias Fisher–Hoeffding KLD upper bound:
combining `Sub5.tail_marginal_bias_kl_drop` with `fisher_hoeffding_sandwich` yields a nonnegative
reduction `0 ≤ coarseKL`, `∑ w_i KL(z_i, s_i + bTail) ≤ (∑ w_i fisherHoeffdingCap) - coarseKL`,
and strict improvement `0 < coarseKL ∧ ∑ w_i KL(z_i, s_i + bTail) < ∑ w_i KL(z_i, s_i)` whenever
`pH ≠ qH` or any tail marginal `v ∈ Hᶜ` differs (`P v ≠ Q v`). -/
theorem tail_bias_fisher_hoeffding_master {N V : ℕ} (hv : 0 < V)
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1)
    (z s : Fin N → Fin V → ℝ) (H : Finset (Fin V)) (hH : H.Nonempty) :
    let P := fun v => ∑ i, w i * softmaxVec (z i) v
    let Q := fun v => ∑ i, w i * softmaxVec (s i) v
    let pH := ∑ v ∈ H, P v
    let qH := ∑ v ∈ H, Q v
    let bTail := fun v => if v ∈ H then 0 else Real.log (P v / Q v) - Real.log (pH / qH)
    let coarseKL := pH * Real.log (pH / qH) + ∑ v ∈ Hᶜ, P v * Real.log (P v / Q v)
    (∀ v ∈ H, bTail v = 0) ∧
    0 ≤ coarseKL ∧
    (∑ i, w i * klSoftmax (z i) (s i + bTail)) ≤
      (∑ i, w i * fisherHoeffdingCap hv (z i) (s i - z i)) - coarseKL ∧
    ((pH ≠ qH ∨ ∃ v ∈ Hᶜ, P v ≠ Q v) →
      0 < coarseKL ∧
      (∑ i, w i * klSoftmax (z i) (s i + bTail)) < ∑ i, w i * klSoftmax (z i) (s i)) := by
  intro P Q pH qH bTail coarseKL
  have htb := Sub5.tail_marginal_bias_kl_drop hv w hw hsw z s H hH
  refine ⟨htb.1, htb.2.1, htb.2.2.1.trans (sub_le_sub (sum_le_sum fun i _ =>
    mul_le_mul_of_nonneg_left ?_ (hw i)) le_rfl), htb.2.2.2⟩
  have e := (fisher_hoeffding_sandwich hv (z i) (s i - z i)).2
  rw [add_sub_cancel] at e
  exact e

/-- **Master Chord v7.3 DeepSeek-V4.1 Conditional End-to-End Two-Sided One-Shot KLD Certificate:**
Conditional on the supplied local `20+20` CED recurrence, terminal-error, and oscillation witnesses,
directly composes:
1. The finite `20` Encoder + `20` Decoder coupled `CED` shared-encoder-20-bank recurrence
   (`ced_shared_encoder20_bound`) to derive `E_CED i` bounding `‖hS i - hT i‖`,
2. Untied LM-head terminal Fisher Gram variance bound `Fplus i` (`terminal_fisher_var_upper`),
3. Head-preserving closed-form tail marginal logit bias (`tail_bias_fisher_hoeffding_master`), AND
4. Constructive universal rank-`≤ r` spectral lower bounds (`constructive_terminal_rank_kld_lower`,
   requiring `r ≤ N`, and nontrivial when `r < AT.rank`) using exact bias annihilation (`Q` kills
   `bTail` identically!),

proving **genuine same-distribution two-sided enclosures** for BOTH:
- the pre-bias student `s` (`L(Rbar_pre) ≤ ∑ w_i KL(z_i, s_i) ≤ U_pre(E_CED)`), AND
- the tail-bias-calibrated student `s + bTail`
  (`L(Rbar_post) ≤ ∑ w_i KL(z_i, s_i + bTail) ≤ U_pre(E_CED) - coarseKL`). -/
theorem master_deepseek_v41_oneshot_kld_cert {N V d r : ℕ} (hv : 0 < V)
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1)
    (WT WS : Rect V d) (hT hS : Fin N → Vec d)
    -- Finite 20-Enc + 20-Dec CED recurrence parameters per calibration context `i`
    (L b A a B e f : Fin N → ℕ → ℝ) (c20 r20 k20 x0 : Fin N → ℝ)
    (hL : ∀ i, ∀ l < 20, 0 ≤ L i l)
    (hc20 : ∀ i, 0 ≤ c20 i)
    (hA : ∀ i, ∀ l < 20, 0 ≤ A i l)
    (ha : ∀ i, ∀ l < 20, 0 ≤ a i l)
    (hx0 : ∀ i, e i 0 ≤ x0 i)
    (he : ∀ i, ∀ l < 20, e i (l + 1) ≤ L i l * e i l + b i l)
    (hk20 : ∀ i, k20 i ≤ c20 i * e i 20 + r20 i)
    (hf0 : ∀ i, f i 0 ≤ e i 20)
    (hfs : ∀ i, ∀ l < 20, f i (l + 1) ≤ A i l * f i l + (B i l + a i l * k20 i))
    (hTerm : ∀ i, ‖hS i - hT i‖ ≤ f i 20)
    -- Rank-≤ r factorization of student head `WS = U_S * V_S` for constructive lower bound
    (US : Rect V r) (VS : Rect r d) (hWS_fac : WS = US * VS)
    -- Common pointwise probability minorant & thresholded leading singular-value set `S`
    (α : Fin V → ℝ)
    (hα_nn : ∀ v, 0 ≤ α v)
    (hα_le : ∀ i v, α v ≤ softmaxVec (WT.mulVec (hT i).ofLp) v)
    (hA_pos : 0 < ∑ v, α v)
    (S : Finset (Fin N)) (hScard : S.card = r) (τ : ℝ) (hτ : 0 ≤ τ)
    (hi : ∀ j ∈ S, τ ≤ svdSingVal
      (commonFisherMinorant α * (Matrix.of fun v i => WT.mulVec (hT i).ofLp v) *
        sqrtWeightDiag w * biasAnnihilator w) j ^ 2)
    (ho : ∀ j ∉ S, svdSingVal
      (commonFisherMinorant α * (Matrix.of fun v i => WT.mulVec (hT i).ofLp v) *
        sqrtWeightDiag w * biasAnnihilator w) j ^ 2 ≤ τ)
    -- Verified oscillation envelopes and exact head set `H`
    (Rplus : Fin N → ℝ) (Rbar_pre Rbar_post : ℝ)
    (H : Finset (Fin V)) (hH : H.Nonempty)
    (hR : ∀ i, osc hv (WS.mulVec (hS i).ofLp - WT.mulVec (hT i).ofLp) ≤ Rplus i)
    (hRbar_pre : ∀ i, osc hv (WS.mulVec (hS i).ofLp - WT.mulVec (hT i).ofLp) ≤ Rbar_pre)
    (hRbar_post :
      let z := fun i => WT.mulVec (hT i).ofLp
      let s := fun i => WS.mulVec (hS i).ofLp
      let P := fun v => ∑ i, w i * softmaxVec (z i) v
      let Q := fun v => ∑ i, w i * softmaxVec (s i) v
      let pH := ∑ v ∈ H, P v
      let qH := ∑ v ∈ H, Q v
      let bTail := fun v => if v ∈ H then 0 else Real.log (P v / Q v) - Real.log (pH / qH)
      ∀ i, osc hv ((s i + bTail) - z i) ≤ Rbar_post) :
    let z := fun i => WT.mulVec (hT i).ofLp
    let s := fun i => WS.mulVec (hS i).ofLp
    let ZT : Rect V N := Matrix.of fun v i => z i v
    let AT := commonFisherMinorant α * ZT * sqrtWeightDiag w * biasAnnihilator w
    let D := WS - WT
    let E20 := fun i => transportBudget (L i) (b i) (x0 i) 20
    let E_CED := fun i =>
      transportBudget (A i) (B i) (E20 i) 20 +
        transportBudget (A i) (a i) 0 20 * (c20 i * E20 i + r20 i)
    let Fplus := fun i =>
      (opNormRect (rootFisher (z i) WT) * E_CED i +
        Real.sqrt (softmaxVar (z i) (D.mulVec (hS i).ofLp))) ^ 2
    let U_pre := ∑ i, w i * min (Real.exp (Rplus i) / 2 * Fplus i) (Rplus i ^ 2 / 8)
    let P := fun v => ∑ i, w i * softmaxVec (z i) v
    let Q := fun v => ∑ i, w i * softmaxVec (s i) v
    let pH := ∑ v ∈ H, P v
    let qH := ∑ v ∈ H, Q v
    let bTail := fun v => if v ∈ H then 0 else Real.log (P v / Q v) - Real.log (pH / qH)
    let coarseKL := pH * Real.log (pH / qH) + ∑ v ∈ Hᶜ, P v * Real.log (P v / Q v)
    let specTail := ∑ j ∈ Sᶜ, svdSingVal AT j ^ 2
    -- 1. Same-distribution two-sided enclosure for the PRE-BIAS student `s`:
    (Real.exp (-Rbar_pre) / 2 * specTail ≤ ∑ i, w i * klSoftmax (z i) (s i) ∧
     ∑ i, w i * klSoftmax (z i) (s i) ≤ U_pre) ∧
    -- 2. Same-distribution two-sided enclosure for the POST-TAIL-BIAS student `s + bTail`:
    (Real.exp (-Rbar_post) / 2 * specTail ≤ ∑ i, w i * klSoftmax (z i) (s i + bTail) ∧
     ∑ i, w i * klSoftmax (z i) (s i + bTail) ≤ U_pre - coarseKL) := by
  intro z s ZT AT D E20 E_CED Fplus U_pre P Q pH qH bTail coarseKL specTail
  -- Step 1: Derive `‖hS i - hT i‖ ≤ E_CED i` directly from the finite 20+20 CED recurrence
  have hEh : ∀ i, ‖hS i - hT i‖ ≤ E_CED i := fun i =>
    (hTerm i).trans (ced_shared_encoder20_bound (L i) (b i) (A i) (a i) (B i) (e i) (f i)
      (c20 i) (r20 i) (k20 i) (x0 i) (hL i) (hc20 i) (hA i) (ha i) (hx0 i) (he i) (hk20 i)
      (hf0 i) (hfs i))
  -- Step 2: Upper bound `fisherHoeffdingCap hv (z i) (s i - z i)` by `min (exp(Rplus)/2 * Fplus, Rplus²/8)`
  have hcap_le : ∀ i, fisherHoeffdingCap hv (z i) (s i - z i) ≤
      min (Real.exp (Rplus i) / 2 * Fplus i) (Rplus i ^ 2 / 8) := by
    intro i
    have hsplit : s i - z i = WT.mulVec (hS i - hT i).ofLp + D.mulVec (hS i).ofLp := by
      ext v
      have hof : (hS i - hT i).ofLp = (hS i).ofLp - (hT i).ofLp := rfl
      rw [hof, Matrix.mulVec_sub]
      simp only [z, s, D, Pi.sub_apply, Pi.add_apply, Matrix.sub_mulVec]
      ring
    have hvar_nn : 0 ≤ softmaxVar (z i) (s i - z i) :=
      sum_nonneg fun v _ => mul_nonneg (softmaxVec_pos hv _ _).le (sq_nonneg _)
    have hFvar : softmaxVar (z i) (s i - z i) ≤ Fplus i := by
      have htv := terminal_fisher_var_upper hv (z i) WT D (hS i - hT i) (hS i)
      rw [← hsplit] at htv
      have hmono : opNormRect (rootFisher (z i) WT) * ‖hS i - hT i‖ +
          Real.sqrt (softmaxVar (z i) (D.mulVec (hS i).ofLp)) ≤
          opNormRect (rootFisher (z i) WT) * E_CED i +
          Real.sqrt (softmaxVar (z i) (D.mulVec (hS i).ofLp)) :=
        add_le_add (mul_le_mul_of_nonneg_left (hEh i) (opNormRect_nonneg _)) le_rfl
      have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) (htv.trans hmono) 2
      rwa [Real.sq_sqrt hvar_nn] at hsq
    have hcap1 : Real.exp (osc hv (s i - z i)) / 2 * softmaxVar (z i) (s i - z i) ≤
        Real.exp (Rplus i) / 2 * Fplus i :=
      mul_le_mul
        (div_le_div_of_nonneg_right (Real.exp_le_exp.mpr (hR i)) (by norm_num))
        hFvar hvar_nn (by positivity)
    have hcap2 : osc hv (s i - z i) ^ 2 / 8 ≤ Rplus i ^ 2 / 8 :=
      div_le_div_of_nonneg_right
        (pow_le_pow_left₀ (osc_nonneg hv _) (hR i) 2) (by norm_num)
    exact le_min (min_le_of_left_le hcap1) (min_le_of_right_le hcap2)
  have hsum_cap : (∑ i, w i * fisherHoeffdingCap hv (z i) (s i - z i)) ≤ U_pre :=
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hcap_le i) (hw i)
  -- Step 3: Build rank-r student factor matrix `HS_mat = VS * H_S` for constructive lower bounds
  let HS_mat : Rect r N := Matrix.of fun k i => (VS.mulVec (hS i).ofLp) k
  have hprod (i : Fin N) (v : Fin V) : (US * HS_mat) v i = s i v := by
    dsimp only [s]
    rw [hWS_fac, ← Matrix.mulVec_mulVec]
    simp only [Matrix.mul_apply, Matrix.mulVec, dotProduct, HS_mat, Matrix.of_apply]
  -- Pre-bias constructive lower bound (`b = 0`)
  have hlo_pre : Real.exp (-Rbar_pre) / 2 * specTail ≤ ∑ i, w i * klSoftmax (z i) (s i) := by
    have hR0 : ∀ i, osc hv (fun v => (US * HS_mat) v i + (0 : Fin V → ℝ) v - ZT v i) ≤ Rbar_pre := by
      intro i
      have heq : (fun v => (US * HS_mat) v i + (0 : Fin V → ℝ) v - ZT v i) = s i - z i := by
        funext v; simp [hprod i v, ZT]
      rw [heq]
      exact hRbar_pre i
    have hbase := (constructive_terminal_rank_kld_lower hv w hw hsw ZT α hα_nn hα_le hA_pos S hScard
      τ hτ hi ho US HS_mat 0 Rbar_pre hR0).1
    have hzeq : ∀ i, (fun v => ZT v i) = z i := fun i => rfl
    have hseq : ∀ i, (fun v => (US * HS_mat) v i + (0 : Fin V → ℝ) v) = s i := fun i => by
      funext v; simp [hprod i v]
    simpa only [hzeq, hseq] using hbase
  -- Pre-bias upper bound
  have hhi_pre : (∑ i, w i * klSoftmax (z i) (s i)) ≤ U_pre := by
    refine (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hw i)).trans hsum_cap
    have e := (fisher_hoeffding_sandwich hv (z i) (s i - z i)).2
    rwa [add_sub_cancel] at e
  -- Post-tail-bias constructive lower bound (`b = bTail`, annihilated identically by `Q`!)
  have hlo_post : Real.exp (-Rbar_post) / 2 * specTail ≤
      ∑ i, w i * klSoftmax (z i) (s i + bTail) := by
    have hR1 : ∀ i, osc hv (fun v => (US * HS_mat) v i + bTail v - ZT v i) ≤ Rbar_post := by
      intro i
      have heq : (fun v => (US * HS_mat) v i + bTail v - ZT v i) = (s i + bTail) - z i := by
        funext v; simp [hprod i v, ZT]
      rw [heq]
      exact hRbar_post i
    have hbase := (constructive_terminal_rank_kld_lower hv w hw hsw ZT α hα_nn hα_le hA_pos S hScard
      τ hτ hi ho US HS_mat bTail Rbar_post hR1).1
    have hzeq : ∀ i, (fun v => ZT v i) = z i := fun i => rfl
    have hseq : ∀ i, (fun v => (US * HS_mat) v i + bTail v) = s i + bTail := fun i => by
      funext v; simp [hprod i v]
    simpa only [hzeq, hseq] using hbase
  -- Post-tail-bias upper bound
  have hhi_post : (∑ i, w i * klSoftmax (z i) (s i + bTail)) ≤ U_pre - coarseKL :=
    (tail_bias_fisher_hoeffding_master hv w hw hsw z s H hH).2.2.1.trans
      (sub_le_sub hsum_cap le_rfl)
  exact ⟨⟨hlo_pre, hhi_pre⟩, ⟨hlo_post, hhi_post⟩⟩

end
end Chord.V73.DeepSeekV41
