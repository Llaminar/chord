-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.ATGWeightTransportV70

/-!
# Chord v7.1 — DeepSeek-V4.1 ATG Transfer, SSD-Backed N-Grams, and O6 Healing Bounds

This standalone module formalizes the exact-real mathematical contracts for Chord v7.1
(`trustLevel = 0`, zero unproved placeholders, standard logical foundations only):

1. **§1 mHC Birkhoff Spectral Contraction, Consensus Disagreement & Reversible Lifts:**
   - Exact operator norm bound (`birkhoff_op`), sharp equality `opNormRect H = 1` for `0 < k`
     (`birkhoff_op_eq_one`), and tensor Frobenius contraction (`birkhoff_tensor`) for doubly
     stochastic multi-rail hyper-connection mixers `H`.
   - Exact multi-step disagreement bound relative to the uniform consensus projector
     `meanProjRect k` (`birkhoff_disagreement_contraction`) and explicit non-expansiveness
     `opNormRect (H - meanProjRect k) ≤ 1` (`birkhoff_disagreement_op_le_one`).
   - Multi-rail linear error majorant across arbitrary depth (`railBudget`, `rail_majorant`)
     and constructive bijective reversible lattice lift (`reversible_lift`).
2. **§2 DeepSeek Hybrid Attention (`SWA`/`CSA`/`CSA2`/`HCA`/`MQA`) & Indexer Recall:**
   - Lightning Indexer omission mass upper bound (`index_mass_bound`).
   - Multi-head shared single KV page store (`H_kv = 1`) feeding arbitrary query heads over
     a shared visible universe into Chord's secant-paged mixed remote retrieval certificate
     (`mqa_shared_store`).
3. **§3 DeepSeekMoE Routing Stability, Router-Weighted Merging, Engram Gauge & Pruning Bounds:**
   - Exact top-`k` expert set preservation under score perturbation (`topk_margin`) and
     auxiliary load-balancing bias recalibration (`topk_bias_recalibration_margin`).
   - Pointwise router-weighted SwiGLU expert cluster merge error bound (`router_merge`).
   - Exact gated Engram residual-branch gauge transport under retained-width RMSNorm
     (`engram_gauge`).
   - Unrenormalized expert-pruning residual upper bound (`expert_pruning_upper`) and sharp
     fractional-capacity energy-tail lower bound (`expert_energy_tail`).
4. **§4 SSD-Backed N-Grams (Consumer-GPU External Associative Memory Tier):**
   - Exact Layer-0 asynchronous prefetch zero-stall equivalence, legal zero-stall injection
     depth, and cold NVMe miss budget (`ssdCeil`, `ssd_prefetch_iff`).
   - Global optimality of static top-`C` host-RAM pinning with exact Zipf integral bounds
     (`zipfPrimitive`, `ssd_static_topC`).
   - Page-packing read bounds (parameterized by per-page capacity `p`), exact lossless
     RAM+SSD passthrough, and isometric gauge preservation (`ssd_page_reads`).
   - Multi-head quantization + collision norm bounds and exact weighted second-moment
     reduction under pairwise orthogonality (`ssd_head_error`), plus normalized centered
     `1 / H` variance suppression (`ssd_head_centered_variance_suppression`).
   - Post-ATG FFN-to-N-gram residual offloading Pythagorean MSE reduction and non-negative
     context-dependent residual (`ssd_fiber_projection`).
   - Direct composition of pointwise N-gram residual budgets into `Chord.V70.transportBudget`
     and end-to-end logit / CE / TV / KL certificates (`ssdBudget`, `ssdRadius`,
     `ssd_transport_logits`).
5. **§5 O6 Healing Pass Upper & Lower Bounds:**
   - Multi-group exact block-polar steepest descent (`product_polar`), noisy one-step
     descent (`noisy_descent`), finite-horizon PL sequence recurrence (`pl_noise_envelope`),
     strict-contraction PL steady-state upper envelope (`pl_strict_contraction_steady_state`),
     deterministic PL recurrence & strict-contraction envelope-scaling corollaries
     (`pl_deterministic_warmstart_rate`, `pl_deterministic_strict_contraction`), and
     non-convex scaled best-iterate and telescoping-average bounds (`nonconvex_average`,
     `nonconvex_telescoping_average`).
   - Multi-step `O6` operator-norm displacement upper bound (`path_op`), minimum healing
     step-count lower bound (`o6_min_steps_from_displacement`), multi-step primal-dual
     residual lower bound (`trajectory_dual`), and conditional projected rank capacity floor
     (`rank_floor_sq`).
6. **§6 Master DeepSeek-V4.1 + SSD N-Grams + O6 Healing End-to-End Logit Certificates:**
   - Compositional `T`-step `O6` weight drift + paged retrieval (`healed_paged_logits`)
     and unified composition with SSD-backed N-gram budgets (`healed_ssd_paged_master_logits`)
     over shared fusion/head/query parameters, yielding full pairwise logit, conditional
     Top-1, oscillation, cross-entropy, softmax `ℓ₁`/TV, and bidirectional Hoeffding KL
     bounds (`logitOutcome`).
-/

namespace Chord.V71

open Finset Chord.V67 Chord.V70

noncomputable section

/-! ## 1. mHC Birkhoff Contraction, Consensus Disagreement & Reversible Lifts -/

private theorem row_jensen {k : ℕ} (w x : Fin k → ℝ)
    (hw : ∀ j, 0 ≤ w j) (hs : ∑ j, w j = 1) :
    (∑ j, w j * x j) ^ 2 ≤ ∑ j, w j * x j ^ 2 := by
  let a := ∑ j, w j * x j
  have h := sum_nonneg (s := univ) (fun j _ => mul_nonneg (hw j) (sq_nonneg (x j - a)))
  have he : ∀ j, w j * (x j - a) ^ 2 =
      w j * x j ^ 2 - 2 * a * (w j * x j) + a ^ 2 * w j := fun j => by ring
  simp only [he, sum_add_distrib, sum_sub_distrib, ← mul_sum, hs] at h
  change a ^ 2 ≤ _
  change 0 ≤ (∑ j, w j * x j ^ 2) - 2 * a * a + a ^ 2 * 1 at h
  linarith

private theorem dsSq {k : ℕ} {H : Rect k k} (hr : rowStochastic H)
    (hc : ∀ j, ∑ i, H i j = 1) (x : Fin k → ℝ) :
    normSq (H.mulVec x) ≤ normSq x := by
  unfold normSq
  calc
    _ ≤ ∑ i, ∑ j, H i j * x j ^ 2 :=
      sum_le_sum fun i _ => row_jensen (H i) x (hr.1 i) (hr.2 i)
    _ = _ := by rw [sum_comm]; simp only [← sum_mul, hc, one_mul]

private theorem normSq_mulVec_le_opNorm_sq {m n : ℕ} (A : Rect m n) (x : Fin n → ℝ) :
    normSq (A.mulVec x) ≤ opNormRect A ^ 2 * normSq x := by
  let xv : Vec n := WithLp.toLp 2 x
  have h := opNormRect_mulVec_le A xv
  have hsq := (sq_le_sq₀ (norm_nonneg _)
    (mul_nonneg (opNormRect_nonneg A) (norm_nonneg xv))).mpr h
  rw [mul_pow, vec_norm_sq_eq_normSq, vec_norm_sq_eq_normSq] at hsq
  have he : (A.toEuclideanLin xv).ofLp = A.mulVec x := funext (toEuclideanLin_ofLp A xv)
  rwa [he] at hsq

/-- Every doubly stochastic mHC rail-mixing matrix `H` is a spectral contraction (`‖H‖_op ≤ 1`). -/
theorem birkhoff_op {k : ℕ} {H : Rect k k} (hr : rowStochastic H)
    (hc : ∀ j, ∑ i, H i j = 1) : opNormRect H ≤ 1 := by
  rw [opNormRect_le_iff zero_le_one]
  intro x
  rw [one_mul, ← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _),
    vec_norm_sq_eq_normSq, vec_norm_sq_eq_normSq]
  have he : (H.toEuclideanLin x).ofLp = H.mulVec x.ofLp :=
    funext (toEuclideanLin_ofLp H x)
  rw [he]
  exact dsSq hr hc _

/-- For any positive rail count `k > 0`, every doubly stochastic matrix `H` has operator norm
strictly equal to `1` (attained on the all-ones consensus vector). -/
theorem birkhoff_op_eq_one {k : ℕ} (hk : 0 < k) {H : Rect k k} (hr : rowStochastic H)
    (hc : ∀ j, ∑ i, H i j = 1) : opNormRect H = 1 := by
  apply le_antisymm (birkhoff_op hr hc)
  let ones : Vec k := WithLp.toLp 2 (fun _ => (1 : ℝ))
  have hfix : H.toEuclideanLin ones = ones := by
    ext i
    rw [toEuclideanLin_ofLp]
    change ∑ j, H i j * 1 = 1
    simp [hr.2 i]
  have hpos : 0 < ‖ones‖ := by
    have hns : 0 < normSq ones.ofLp := by
      unfold normSq
      have : ∑ _ : Fin k, (1 : ℝ) ^ 2 = (k : ℝ) := by simp
      change 0 < ∑ _ : Fin k, (1 : ℝ) ^ 2
      rw [this]
      exact Nat.cast_pos.mpr hk
    have hsq : 0 < ‖ones‖ ^ 2 := by rwa [vec_norm_sq_eq_normSq]
    nlinarith [norm_nonneg ones]
  have hle := opNormRect_mulVec_le H ones
  rw [hfix] at hle
  nlinarith

/-- Doubly stochastic rail mixing contracts the Frobenius energy of any `k × d` multi-rail
feature tensor (`‖H X‖_F² ≤ ‖X‖_F²`). -/
theorem birkhoff_tensor {k d : ℕ} {H : Rect k k} (hr : rowStochastic H)
    (hc : ∀ j, ∑ i, H i j = 1) (X : Rect k d) :
    frobSqRect (H * X) ≤ frobSqRect X := by
  unfold frobSqRect frobInner
  simp only [← sq]
  rw [sum_comm, sum_comm (f := fun i j => X i j ^ 2)]
  exact sum_le_sum fun j _ => dsSq hr hc (fun i => X i j)

/-- Uniform consensus projector `(1 / k) 1 1^T` onto the equal-rail subspace of `k` mHC rails. -/
def meanProjRect (k : ℕ) : Rect k k :=
  Matrix.of fun _ _ => (k : ℝ)⁻¹

/-- Exact multi-step mHC disagreement contraction: for any doubly stochastic `H` with `k > 0`,
the consensus projector `P = meanProjRect k` is invariant on both sides (`H P = P = P H`),
idempotent (`P² = P`), and `t` mixing steps contract rail disagreement Frobenius energy by
`opNormRect (H - P) ^ (2 * t)`. -/
theorem birkhoff_disagreement_contraction {k d : ℕ} (hk : 0 < k) {H : Rect k k}
    (hr : rowStochastic H) (hc : ∀ j, ∑ i, H i j = 1) (X : Rect k d) (t : ℕ) :
    let P := meanProjRect k
    H * P = P ∧ P * H = P ∧ P * P = P ∧
    H ^ t * X - P * X = (H - P) ^ t * (X - P * X) ∧
    frobSqRect (H ^ t * X - P * X) ≤
      opNormRect (H - P) ^ (2 * t) * frobSqRect (X - P * X) := by
  intro P
  have hk0 : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
  have hHP : H * P = P := by
    ext i j
    simp [P, meanProjRect, Matrix.mul_apply, ← sum_mul, hr.2 i]
  have hPH : P * H = P := by
    ext i j
    simp [P, meanProjRect, Matrix.mul_apply, ← mul_sum, hc j]
  have hPP : P * P = P := by
    ext i j
    simp [P, meanProjRect, Matrix.mul_apply]
    field_simp
  have hPpow (m : ℕ) : P * H ^ m = P := by
    induction m with
    | zero => simp
    | succ n ih => rw [pow_succ, ← Matrix.mul_assoc, ih, hPH]
  have hstep_alg (Y : Rect k d) : (H - P) * (Y - P * Y) = H * Y - P * Y := by
    rw [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, ← Matrix.mul_assoc, hHP,
      ← Matrix.mul_assoc, hPP]
    abel
  have hiter_alg (m : ℕ) : H ^ m * X - P * X = (H - P) ^ m * (X - P * X) := by
    induction m with
    | zero => simp
    | succ n ih =>
      rw [pow_succ', Matrix.mul_assoc, pow_succ', Matrix.mul_assoc, ← ih]
      have h1 : H * (H ^ n * X) - P * X = H * (H ^ n * X) - P * (H ^ n * X) := by
        rw [← Matrix.mul_assoc P (H ^ n) X, hPpow n]
      rw [h1, ← hstep_alg (H ^ n * X), ← Matrix.mul_assoc P (H ^ n) X, hPpow n]
  have hstep_frob (Y : Rect k d) :
      frobSqRect ((H - P) * Y) ≤ opNormRect (H - P) ^ 2 * frobSqRect Y := by
    unfold frobSqRect frobInner
    simp only [← sq]
    rw [sum_comm, sum_comm (f := fun i j => Y i j ^ 2), mul_sum]
    refine sum_le_sum fun j _ => ?_
    simpa [normSq, Matrix.mul_apply, Matrix.mulVec, dotProduct] using
      normSq_mulVec_le_opNorm_sq (H - P) (fun i => Y i j)
  have hfrob (m : ℕ) :
      frobSqRect (H ^ m * X - P * X) ≤
        opNormRect (H - P) ^ (2 * m) * frobSqRect (X - P * X) := by
    induction m with
    | zero => simp
    | succ n ih =>
      rw [hiter_alg (n + 1), pow_succ', Matrix.mul_assoc, ← hiter_alg n]
      refine (hstep_frob (H ^ n * X - P * X)).trans ?_
      calc
        opNormRect (H - P) ^ 2 * frobSqRect (H ^ n * X - P * X)
            ≤ opNormRect (H - P) ^ 2 *
                (opNormRect (H - P) ^ (2 * n) * frobSqRect (X - P * X)) :=
              mul_le_mul_of_nonneg_left ih (sq_nonneg _)
        _ = opNormRect (H - P) ^ (2 * (n + 1)) * frobSqRect (X - P * X) := by
              rw [← mul_assoc, ← pow_add, show 2 + 2 * n = 2 * (n + 1) by omega]
  exact ⟨hHP, hPH, hPP, hiter_alg t, hfrob t⟩

/-- Every doubly stochastic matrix `H` (`k > 0`) satisfies `opNormRect (H - meanProjRect k) ≤ 1`,
since `H - P = H * (1 - P)` and `1 - P` is an orthogonal projector onto the zero-mean subspace. -/
theorem birkhoff_disagreement_op_le_one {k : ℕ} (hk : 0 < k) {H : Rect k k}
    (hr : rowStochastic H) (hc : ∀ j, ∑ i, H i j = 1) :
    opNormRect (H - meanProjRect k) ≤ 1 := by
  let P := meanProjRect k
  have hHP : H * P = P := (birkhoff_disagreement_contraction hk hr hc (1 : Rect k k) 0).1
  have hfact : H - P = H * (1 - P) := by
    rw [Matrix.mul_sub, Matrix.mul_one, hHP]
  have hIsubP : opNormRect (1 - P) ≤ 1 := by
    rw [opNormRect_le_iff zero_le_one]
    intro x
    rw [one_mul, ← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _),
      vec_norm_sq_eq_normSq, vec_norm_sq_eq_normSq]
    have he : ((1 - P).toEuclideanLin x).ofLp = (1 - P).mulVec x.ofLp :=
      funext (toEuclideanLin_ofLp (1 - P) x)
    rw [he]
    let c : ℝ := (k : ℝ)⁻¹ * ∑ j : Fin k, x.ofLp j
    have hentry : ∀ i : Fin k, ((1 - P).mulVec x.ofLp) i = x.ofLp i - c := by
      intro i
      rw [Matrix.sub_mulVec, Matrix.one_mulVec]
      simp [P, meanProjRect, Matrix.mulVec, dotProduct, ← mul_sum, c]
    unfold normSq
    simp_rw [hentry]
    have hexp : ∀ i : Fin k, (x.ofLp i - c) ^ 2 =
        x.ofLp i ^ 2 - 2 * c * x.ofLp i + c ^ 2 := fun i => by ring
    simp_rw [hexp, sum_add_distrib, sum_sub_distrib, ← mul_sum, sum_const, card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    have hk0 : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
    have hkc : (k : ℝ) * c = ∑ j : Fin k, x.ofLp j := by
      unfold c
      field_simp
    have hkc2 : 2 * c * (∑ j : Fin k, x.ofLp j) - (k : ℝ) * c ^ 2 = (k : ℝ) * c ^ 2 := by
      rw [← hkc]
      ring
    have hnn : 0 ≤ (k : ℝ) * c ^ 2 := mul_nonneg (Nat.cast_nonneg k) (sq_nonneg c)
    linarith
  rw [hfact]
  calc
    opNormRect (H * (1 - P)) ≤ opNormRect H * opNormRect (1 - P) := opNormRect_mul_le H (1 - P)
    _ ≤ 1 * 1 := mul_le_mul (birkhoff_op hr hc) hIsubP (opNormRect_nonneg _) zero_le_one
    _ = 1 := one_mul 1

/-- Vector recurrence for propagating per-rail error budgets through `T` coupled layers. -/
def railBudget {k : ℕ} (A : ℕ → Rect k k) (b : ℕ → Fin k → ℝ)
    (a : Fin k → ℝ) : ℕ → Fin k → ℝ
  | 0 => a
  | t + 1 => (A t).mulVec (railBudget A b a t) + b t

/-- Entrywise comparison majorant for multi-rail linear error recurrences with entrywise
non-negative coupling matrices `A t` (initial bounds `a` and additive terms `b t` may be signed). -/
theorem rail_majorant {k : ℕ} (A : ℕ → Rect k k) (b e : ℕ → Fin k → ℝ)
    (a : Fin k → ℝ) (T : ℕ) (ha : ∀ i, e 0 i ≤ a i)
    (hA : ∀ t < T, ∀ i j, 0 ≤ A t i j)
    (hs : ∀ t < T, ∀ i, e (t + 1) i ≤ (A t).mulVec (e t) i + b t i) :
    ∀ i, e T i ≤ railBudget A b a T i := by
  induction T with
  | zero => exact ha
  | succ t ih =>
    intro i
    apply (hs t (by omega) i).trans
    apply add_le_add_left
    exact sum_le_sum (s := univ) fun j _ => mul_le_mul_of_nonneg_left
      (ih (fun s h => hA s (by omega)) (fun s h => hs s (by omega)) j) (hA t (by omega) i j)

/-- Constructive reversible lift embedding an arbitrary non-invertible residual map `F`
into a bijective two-rail Chord lattice step. -/
theorem reversible_lift {A : Type*} [AddCommGroup A] (F : A → A) (x : A) :
    latticeStep ⟨F, fun _ => 0⟩ (0, x) = (F x, x) ∧
    Function.Bijective (latticeStep (A := A) ⟨F, fun _ => 0⟩) := by
  refine ⟨by simp [latticeStep], ?_⟩
  exact ⟨(Function.LeftInverse.injective (latticeUnstep_latticeStep _)),
    Function.RightInverse.surjective (latticeStep_latticeUnstep _)⟩

/-! ## 2. DeepSeek Hybrid Attention (`SWA`/`CSA`/`CSA2`/`HCA`/`MQA`) & Indexer Recall -/

/-- Exact mass-omission upper bound for dropping page set `D` with non-negative scores `z i`
bounded by `exp a` against retained denominator `L ≥ l > 0`. Applying this bound directly to
the secant proxy `omittedSecantMass` requires a matching cap on that proxy itself. -/
theorem index_mass_bound {P : Type*} (D : Finset P) (z : P → ℝ)
    {L l a : ℝ} (hl : 0 < l) (hL : l ≤ L)
    (hz : ∀ i ∈ D, 0 ≤ z i) (hu : ∀ i ∈ D, z i ≤ Real.exp a) :
    (∑ i ∈ D, z i) / (L + ∑ i ∈ D, z i) ≤
    (D.card : ℝ) * Real.exp a / (l + (D.card : ℝ) * Real.exp a) := by
  have h0 := sum_nonneg hz
  have h1 : (∑ i ∈ D, z i) ≤ (D.card : ℝ) * Real.exp a := by
    simpa only [sum_const, nsmul_eq_mul] using sum_le_sum hu
  have h2 := hl.trans_le hL
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [mul_le_mul h1 hL hl.le (h0.trans h1)]

/-- Shared single KV page store (`H_kv = 1` MQA / cross-layer KV sharing) over a shared
visible record universe `R`, feeding arbitrary query heads `q h` with per-head exact sets
`O h` and omitted sets `D h` into Chord's secant-paged mixed remote retrieval certificate. -/
theorem mqa_shared_store {ι P H : Type*} [DecidableEq ι] [DecidableEq P]
    {dK dV r : ℕ} {R : Finset ι} {S : Finset P}
    {p : P → SemanticPage ι dK dV} {B : P → Rect dV r} {A : P → Rect dK r}
    {η : P → ℝ} {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {τ M : ℝ} (q : H → Fin dK → ℝ) (u : H → ℝ) (O D : H → Finset P)
    (hp : PagePartition R S p ω k v) (ho : ∀ h, O h ⊆ S) (hd : ∀ h, D h ⊆ S \ O h)
    (hu : ∀ h, 0 < u h) (ht : 0 ≤ τ) (hm : 0 ≤ M)
    (hv : ∀ i ∈ R, Real.sqrt (normSq (v i)) ≤ M)
    (he : ∀ h, ∀ c ∈ (S \ D h) \ O h,
      opNormRect (pageCovRect (p c) ω k v - B c * (A c).transpose) ≤ η c) :
    ∀ h, let K := S \ D h
         let U := omittedSecantMass (D h) p τ (q h)
         let L := remoteOmitZLb S (O h) (D h) p (u h) τ (q h) ω k
         Real.sqrt (normSq (vecSub
           (secantLowRankPagedRetrieval K (O h) p B A ω k v (u h) τ (q h))
           (visibleDenseRetrieval R (u h) ω (fun i => τ * vecDot (q h) (k i)) v))) ≤
           (2 * M * pagedSecantTail K (O h) p τ (q h) +
            τ * Real.sqrt (normSq (q h)) * secantLowRankSpecTail K (O h) p η τ (q h)) /
            secantPagedZ K (O h) p ω k (u h) τ (q h) + 2 * M * U / (L + U) := by
  intro h
  exact (paged_mixed_secant_remote_cert (q h) hp (ho h) (hd h) (hu h)
    ht hm hv (he h)).2.2.2.2

/-! ## 3. DeepSeekMoE Routing Stability, Merging, Engram Gauge & Pruning Bounds -/

/-- Exact top-`k` expert selection set invariance under `ℓ_∞` router score perturbation `≤ δ`
whenever the boundary margin strictly exceeds `2 δ`. -/
theorem topk_margin {ι : Type*} (S T : Finset ι) (s t : ι → ℝ) {δ : ℝ}
    (hc : S.card = T.card) (he : ∀ i, |t i - s i| ≤ δ)
    (hs : ∀ i ∈ S, ∀ j ∉ S, 2 * δ < s i - s j)
    (ht : ∀ i ∈ T, ∀ j ∉ T, t j ≤ t i) : S = T := by
  apply eq_of_subset_of_card_le _ hc.ge
  intro i hi
  by_contra h
  have hns : ¬ T ⊆ S := fun hsub => h (by rw [eq_of_subset_of_card_le hsub hc.le]; exact hi)
  obtain ⟨j, hj, hj'⟩ := not_subset.mp hns
  linarith [(abs_le.mp (he i)).1, (abs_le.mp (he j)).2, hs i hi j hj', ht j hj i h]

/-- Top-`k` expert routing stability under joint router-score perturbation `≤ δs` and
auxiliary load-balancing bias recalibration perturbation `≤ δb`, plus exact uniform-shift
margin invariance. -/
theorem topk_bias_recalibration_margin {ι : Type*} (S T : Finset ι)
    (s t b b' : ι → ℝ) {δs δb : ℝ}
    (hc : S.card = T.card)
    (hes : ∀ i, |t i - s i| ≤ δs)
    (heb : ∀ i, |b' i - b i| ≤ δb)
    (hs : ∀ i ∈ S, ∀ j ∉ S, 2 * (δs + δb) < (s i + b i) - (s j + b j))
    (ht : ∀ i ∈ T, ∀ j ∉ T, t j + b' j ≤ t i + b' i) :
    S = T ∧ ∀ c : ℝ, ∀ i ∈ S, ∀ j ∉ S,
      2 * (δs + δb) < (s i + b i + c) - (s j + b j + c) := by
  refine ⟨topk_margin S T (fun i => s i + b i) (fun i => t i + b' i) hc ?_ hs ht, ?_⟩
  · intro i
    have hEq : (t i + b' i) - (s i + b i) = (t i - s i) + (b' i - b i) := by ring
    rw [hEq]
    exact (abs_add_le _ _).trans (add_le_add (hes i) (heb i))
  · intro c i hi j hj
    simpa [add_sub_add_right_eq_sub] using hs i hi j hj

/-- Pointwise router-weighted SwiGLU expert cluster merging error bound generalizing
`swiglu_cluster_merge_error` to arbitrary signed router weights `w i` and merged weight `p`
(expectation-based router-correlation objectives require separate statistical assumptions). -/
theorem router_merge {ι : Type*} {d : ℕ} (C : Finset ι) (w : ι → ℝ)
    (p : ℝ) (A : ι → Rect d d) (g : ι → Fin d → ℝ)
    (g₀ : Fin d → ℝ) (M : Rect d d) (x : Fin d → ℝ) {R : ℝ}
    (hR : 0 ≤ R) (hx : Real.sqrt (normSq x) ≤ R) :
    let F := fun j => ∑ i ∈ C, w i * siluAct (vecDot (g i) x) * (A i).mulVec x j
    let Y := fun j => p * siluAct (vecDot g₀ x) * M.mulVec x j
    Real.sqrt (normSq (vecSub F Y)) ≤ R ^ 2 *
      (11 / 10 * (∑ i ∈ C, |w i| * opNormRect (A i) *
        Real.sqrt (normSq (vecSub (g i) g₀))) +
       opNormRect ((∑ i ∈ C, w i • A i) - p • M) * Real.sqrt (normSq g₀)) := by
  have h := (swiglu_cluster_merge_error (m := 1) C (fun i => w i • A i) g g₀
    (p • M) x hR hx).2.1
  simp only [opNormRect_smul_eq, Matrix.smul_mulVec, Pi.smul_apply, smul_eq_mul,
    mul_left_comm (siluAct _)] at h
  simp only [mul_assoc] at h ⊢
  exact h

/-- Exact gated Engram residual-branch transport under retained-width RMSNorm gauge
`(U * Q, a)`. -/
theorem engram_gauge {d n : ℕ} (hd : 0 < d) (hn : 0 < n)
    {U : Rect d n} {Q : Rect n n} (hU : U.transpose * U = 1)
    (hQ : Q.transpose * Q = 1) {e e' a : ℝ} (he : 0 < e) (ha : 0 < a)
    (hs : a ^ 2 * (d : ℝ) * e = (n : ℝ) * e')
    (gain : Fin d → ℝ) (K : Rect 1 d) (V : Rect d 1)
    (gate : ℝ → ℝ) (y : Fin n → ℝ) :
    let P := U * Q
    let X := P.mulVec y
    let Y := fun i => a * y i
    let R := a • P.transpose
    let A := Real.sqrt ((d : ℝ) / (n : ℝ)) • (K * Matrix.diagonal gain * P)
    Y + (R * V).mulVec (fun i => gate (A.mulVec (rmsNorm e' Y) i)) =
      R.mulVec (X + V.mulVec (fun i => gate (K.mulVec (rmsNormGain e gain X) i))) := by
  intro P X Y R A
  have hP : P.transpose * P = 1 := by
    unfold P
    rw [Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc U.transpose U Q,
      hU, Matrix.one_mul, hQ]
  have hy : R.mulVec X = Y := by
    unfold R X
    rw [Matrix.smul_mulVec, Matrix.mulVec_mulVec, hP, Matrix.one_mulVec]
    rfl
  rw [Matrix.mulVec_add, hy]
  have hb := rmsNorm_retained_branch_transport hd hn hU hQ he ha hs gain K V
    (fun z i => gate (z i)) y
  unfold R
  rw [Matrix.smul_mul]
  exact congrArg (Y + ·) hb

/-- Deterministic residual upper bound for unrenormalized deletion of an expert subset
`D ⊆ E` with unchanged routing weights `w i` and per-expert output norm bounds `M i`
(renormalizing retained weights requires an additional perturbation bound). -/
theorem expert_pruning_upper {ι : Type*} {d : ℕ}
    (E D : Finset ι) (hDE : D ⊆ E) (w : ι → ℝ) (y : ι → Fin d → ℝ) (M : ι → ℝ)
    (hy : ∀ i ∈ D, Real.sqrt (normSq (y i)) ≤ M i) :
    open scoped Classical in
    let full : Fin d → ℝ := fun j => ∑ i ∈ E, w i * y i j
    let kept : Fin d → ℝ := fun j => ∑ i ∈ E \ D, w i * y i j
    Real.sqrt (normSq (vecSub full kept)) ≤ ∑ i ∈ D, |w i| * M i := by
  classical
  intro full kept
  let diffV : Vec d := WithLp.toLp 2 (vecSub full kept)
  have hdiff : diffV = ∑ i ∈ D, w i • (WithLp.toLp 2 (y i) : Vec d) := by
    ext j
    have hsplit : (∑ i ∈ E \ D, w i * y i j) + ∑ i ∈ D, w i * y i j =
        ∑ i ∈ E, w i * y i j := sum_sdiff hDE
    have hsub : full j - kept j = ∑ i ∈ D, w i * y i j := by
      change (∑ i ∈ E, w i * y i j) - (∑ i ∈ E \ D, w i * y i j) = _
      linarith
    have hrhs : (∑ i ∈ D, w i • (WithLp.toLp 2 (y i) : Vec d)).ofLp j =
        ∑ i ∈ D, w i * y i j := by
      simp [WithLp.ofLp_sum, WithLp.ofLp_smul]
    exact hsub.trans hrhs.symm
  have hnorm : Real.sqrt (normSq (vecSub full kept)) = ‖diffV‖ := by
    rw [← vec_norm_sq_eq_normSq diffV, Real.sqrt_sq (norm_nonneg _)]
  rw [hnorm, hdiff]
  refine (norm_sum_le D (fun i => w i • (WithLp.toLp 2 (y i) : Vec d))).trans ?_
  refine sum_le_sum fun i hi => ?_
  rw [norm_smul, Real.norm_eq_abs]
  have hyi : ‖(WithLp.toLp 2 (y i) : Vec d)‖ ≤ M i := by
    have hny : Real.sqrt (normSq (y i)) = ‖(WithLp.toLp 2 (y i) : Vec d)‖ := by
      rw [← vec_norm_sq_eq_normSq (WithLp.toLp 2 (y i)), Real.sqrt_sq (norm_nonneg _)]
    rw [← hny]
    exact hy i hi
  exact mul_le_mul_of_nonneg_left hyi (abs_nonneg _)

/-- Sharp fractional-capacity energy-tail lower bound: retaining the top-`S` energy entries
minimizes discarded tail energy among all fractional allocations `0 ≤ l i ≤ 1`,
`∑ l i ≤ |S|` (yielding a minimax pruning floor under orthogonal dictionary/subspace models,
not a universal floor on arbitrary relearned nonlinear experts). -/
theorem expert_energy_tail {E : ℕ} (p l : Fin E → ℝ) (S : Finset (Fin E))
    {t : ℝ} (ht : 0 ≤ t) (hi : ∀ i ∈ S, t ≤ p i) (ho : ∀ i ∉ S, p i ≤ t)
    (hl : ∀ i, 0 ≤ l i) (hu : ∀ i, l i ≤ 1)
    (hb : ∑ i, l i ≤ (S.card : ℝ)) :
    (∑ i ∈ univ \ S, p i) ≤ ∑ i, p i * (1 - l i) := by
  have ha : ∀ i, (p i - t) * l i ≤ if i ∈ S then p i - t else 0 := by
    intro i
    split
    · next h => exact mul_le_of_le_one_right (sub_nonneg.mpr (hi i h)) (hu i)
    · next h => exact mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (ho i h)) (hl i)
  have h := sum_le_sum (s := univ) (fun i _ => ha i)
  simp only [sub_mul, sum_sub_distrib, ← mul_sum, ← sum_filter, filter_mem_eq_inter,
    univ_inter, sum_const, nsmul_eq_mul] at h
  rw [sum_sdiff_eq_sub (subset_univ S)]
  simp only [mul_sub, mul_one, sum_sub_distrib]
  linarith [mul_le_mul_of_nonneg_left hb ht]

/-! ## 4. SSD-Backed N-Grams (Consumer-GPU External Associative Memory Tier) -/

/-- Exact integer ceiling division `⌈x / y⌉` for positive timing/queue divisors `y > 0`. -/
def ssdCeil (x y : ℕ) : ℕ := (x + y - 1) / y

/-- Exact Layer-0 asynchronous SSD prefetch zero-stall equivalence: with fixed overhead `A`,
`k` cold NVMe pages at concurrency `Q` and wave latency `τ`, `j` preceding GPU blocks of
`g` ticks each, and minimum legal injection depth `m`, raw zero stall holds iff `P ≤ j * g`
(equivalently `A ≤ j * g` and `k ≤ ⌊(j * g - A) / τ⌋ * Q`), while **legal** zero-stall
injection (`m ≤ j` and `max (j * g) P = j * g`) holds iff `max m ⌈P / g⌉ ≤ j`. -/
theorem ssd_prefetch_iff (m j A k Q τ g : ℕ) (hQ : 0 < Q) (ht : 0 < τ) (hg : 0 < g) :
    let P := A + ssdCeil k Q * τ
    (max (j * g) P = j * g ↔ P ≤ j * g) ∧
    (m ≤ j ∧ max (j * g) P = j * g ↔ max m (ssdCeil P g) ≤ j) ∧
    (max (j * g) P = j * g ↔ A ≤ j * g ∧ k ≤ ((j * g - A) / τ) * Q) := by
  have hc (x y z : ℕ) (hy : 0 < y) : ssdCeil x y ≤ z ↔ x ≤ z * y := by
    unfold ssdCeil
    rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hy, Nat.succ_mul]
    omega
  intro P
  refine ⟨max_eq_left_iff, ?_, ?_⟩
  · rw [max_eq_left_iff, max_le_iff, hc _ _ _ hg]
  · rw [max_eq_left_iff, ← hc _ _ _ hQ, Nat.le_div_iff_mul_le ht]
    unfold P
    omega

/-- Antiderivative of `x ^ (-α)` on `(0, ∞)` for exact Zipf cache-miss integral bounds. -/
def zipfPrimitive (α x : ℝ) : ℝ :=
  if α = 1 then Real.log x else x ^ (1 - α) / (1 - α)

/-- Global optimality of static top-`C` host-RAM N-gram pinning over every subset `S ⊆ range M`
of size `|S| ≤ C`, together with exact two-sided integral comparison bounds for all `α ≥ 0`. -/
theorem ssd_static_topC {α : ℝ} (ha : 0 ≤ α) {C M : ℕ} (hC : 0 < C) (hCM : C ≤ M)
    (S : Finset ℕ) (hs : S ⊆ range M) (hc : S.card ≤ C) :
    let w := fun i : ℕ => ((i : ℝ) + 1) ^ (-α)
    let T := ∑ i ∈ Ico C M, w i
    let F := zipfPrimitive α
    T = (∑ i ∈ range M, w i) - ∑ i ∈ range C, w i ∧
    T ≤ ∑ i ∈ range M \ S, w i ∧
    F (M + 1) - F (C + 1) ≤ T ∧ T ≤ F M - F C := by
  intro w T F
  have hw : Antitone w := by
    intro i j hij
    exact Real.rpow_le_rpow_of_nonpos (by positivity)
      (add_le_add_left (Nat.cast_le.mpr hij) 1) (neg_nonpos.mpr ha)
  have hn (i : ℕ) : 0 ≤ w i := Real.rpow_nonneg (by positivity) _
  have hcard : (S \ range C).card ≤ (range C \ S).card := by
    rw [card_sdiff, card_sdiff, inter_comm, card_range]
    exact Nat.sub_le_sub_right hc _
  have hsum : ∑ i ∈ S, w i ≤ ∑ i ∈ range C, w i := by
    rw [← sum_inter_add_sum_sdiff S (range C), ← sum_inter_add_sum_sdiff (range C) S,
      inter_comm S]
    refine add_le_add le_rfl ((sum_le_card_nsmul _ _ (w C) ?_).trans
      ((nsmul_le_nsmul_left (hn C) hcard).trans (card_nsmul_le_sum _ _ _ ?_)))
    · exact fun i hi => hw (le_of_not_gt (fun h => (mem_sdiff.mp hi).2 (mem_range.mpr h)))
    · exact fun i hi => hw (mem_range.mp (mem_sdiff.mp hi).1).le
  have deriv (x : ℝ) (hx : 0 < x) : HasDerivAt F (x ^ (-α)) x := by
    by_cases h : α = 1
    · subst α
      rw [show F = Real.log by funext y; simp [F, zipfPrimitive], Real.rpow_neg_one]
      exact Real.hasDerivAt_log hx.ne'
    · have hn1 : 1 - α ≠ 0 := sub_ne_zero.mpr (Ne.symm h)
      have hd := (((Real.hasDerivAt_log hx.ne').mul_const (1 - α)).exp).div_const (1 - α)
      have he : Real.exp (Real.log x * (1 - α)) * (x⁻¹ * (1 - α)) / (1 - α) =
          x ^ (-α) := by
        rw [← Real.rpow_def_of_pos hx, show 1 - α = -α + 1 by ring, Real.rpow_add_one hx.ne']
        have : -α + 1 ≠ 0 := by rw [add_comm, ← sub_eq_add_neg]; exact hn1
        field_simp
      rw [he] at hd
      apply hd.congr_of_eventuallyEq
      filter_upwards [lt_mem_nhds hx] with y hy
      simp [F, zipfPrimitive, h, Real.rpow_def_of_pos hy]
  have bounds (x : ℝ) (hx : 0 < x) :
      (x + 1) ^ (-α) ≤ F (x + 1) - F x ∧ F (x + 1) - F x ≤ x ^ (-α) := by
    obtain ⟨c, hc', he⟩ := exists_hasDerivAt_eq_slope F (fun t => t ^ (-α))
      (show x < x + 1 by linarith)
      (fun y hy => (deriv y (hx.trans_le hy.1)).continuousAt.continuousWithinAt)
      (fun y hy => deriv y (hx.trans hy.1))
    rw [add_sub_cancel_left, div_one] at he
    rw [← he]
    exact ⟨Real.rpow_le_rpow_of_nonpos (hx.trans hc'.1) hc'.2.le (neg_nonpos.mpr ha),
      Real.rpow_le_rpow_of_nonpos hx hc'.1.le (neg_nonpos.mpr ha)⟩
  refine ⟨sum_Ico_eq_sub w hCM, ?_, ?_, ?_⟩
  · rw [sum_sdiff_eq_sub hs]
    exact (sum_Ico_eq_sub w hCM).le.trans (sub_le_sub_left hsum _)
  · rw [← sum_Ico_sub (fun i : ℕ => F (i + 1)) hCM]
    refine sum_le_sum fun i _ => ?_
    simpa [w] using (bounds (i + 1) (by positivity)).2
  · rw [← sum_Ico_sub (fun i : ℕ => F i) hCM]
    refine sum_le_sum fun i hi => ?_
    simpa [w] using (bounds i (Nat.cast_pos.mpr (hC.trans_le (mem_Ico.mp hi).1))).1

/-- Page-packing read bounds (`|π(S)| ≤ |S| ≤ p * |π(S)|`, where physical 4 KiB packing
enters via the externally verified per-page capacity `p` and single-page row map `page`),
exact lossless RAM+SSD passthrough (`got = ref`), and exact `(Q, U)` orthogonal and
retained-width gauge preservation for any gated N-gram branch `F`. -/
theorem ssd_page_reads {ι π E : Type*} [DecidableEq ι] [DecidableEq π]
    {H d t : ℕ} (key : Fin H → ι) (hot : Finset ι) (page : ι → π) (p : ℕ)
    (table ram : ι → E) (disk : π → ι → E)
    (hram : ∀ i ∈ hot, ram i = table i)
    (hdisk : ∀ b ∈ ((univ.image key) \ hot).image page,
      ∀ i, page i = b → disk b i = table i)
    (hp : ∀ b ∈ ((univ.image key) \ hot).image page,
      (((univ.image key) \ hot).filter fun i => page i = b).card ≤ p)
    (F : (Fin H → E) → Fin t → ℝ) {Q : Rect t t} {U : Rect t d}
    (hQ : Q.transpose * Q = 1) (hU : U.transpose * U = 1) :
    let S := (univ.image key) \ hot
    let fetch := fun i => if i ∈ hot then ram i else disk (page i) i
    let ref := F (fun i => table (key i))
    let got := F (fun i => fetch (key i))
    (S.image page).card ≤ S.card ∧ S.card ≤ p * (S.image page).card ∧
    got = ref ∧ normSq (Q.mulVec got) = normSq ref ∧
    ∀ y, Q.mulVec ref = U.mulVec y →
      U.transpose.mulVec (Q.mulVec got) = y ∧ normSq y = normSq ref := by
  intro S fetch ref got
  have hread (i : Fin H) : fetch (key i) = table (key i) := by
    by_cases hi : key i ∈ hot
    · simpa [fetch, hi] using hram (key i) hi
    · have hm : key i ∈ S := mem_sdiff.mpr ⟨mem_image_of_mem key (mem_univ i), hi⟩
      simpa [fetch, hi] using hdisk _ (mem_image_of_mem page hm) (key i) rfl
  have he : got = ref := congrArg F (funext hread)
  refine ⟨card_image_le, card_le_mul_card_image S p hp, he, ?_, ?_⟩
  · rw [he, normSq_mulVec_isometry hQ]
  · intro y hret
    rw [he, hret, Matrix.mulVec_mulVec, hU, Matrix.one_mulVec]
    exact ⟨rfl, by rw [← normSq_mulVec_isometry hU y, ← hret, normSq_mulVec_isometry hQ]⟩

/-- Multi-head SSD N-gram quantization and hash-collision error bounds: per-row rounding
`|q_i| ≤ Δ/2` plus collision norm `≤ ρ` yields exact averaged and concatenated error bounds,
plus an exact weighted **second-moment** reduction `∑ w_ω ‖avg_ω‖² = (∑_h ∑ w_ω ‖u_{ω h}‖²) / H²`
under pairwise orthogonality of uncentered head errors `u` (for nonnegative probability
weights `w`, this is the MSE reduction; centered variance suppression is proved separately
in `ssd_head_centered_variance_suppression`). -/
theorem ssd_head_error {H d : ℕ} (hH : 0 < H) {Ω : Type*} [Fintype Ω]
    (q c : Ω → Fin H → Vec d) (Δ ρ : Ω → Fin H → ℝ)
    (hq : ∀ ω h i, |(q ω h).ofLp i| ≤ Δ ω h / 2)
    (hc : ∀ ω h, ‖c ω h‖ ≤ ρ ω h) (hΔ : ∀ ω h, 0 ≤ Δ ω h) :
    let a := fun ω h => Real.sqrt d * (Δ ω h / 2) + ρ ω h
    let u := fun ω h => q ω h + c ω h
    let avg := fun ω => (H : ℝ)⁻¹ • ∑ h, u ω h
    (∀ ω, ‖avg ω‖ ≤ (∑ h, a ω h) / H ∧
      ∑ h, ‖u ω h‖ ^ 2 ≤ ∑ h, (a ω h) ^ 2) ∧
    ∀ w : Ω → ℝ, (∀ i j, i ≠ j →
      ∑ ω, w ω * inner ℝ (u ω i) (u ω j) = 0) →
      ∑ ω, w ω * ‖avg ω‖ ^ 2 =
        (∑ i, ∑ ω, w ω * ‖u ω i‖ ^ 2) / (H : ℝ) ^ 2 := by
  intro a u avg
  constructor
  · intro ω
    have hrow (h : Fin H) : ‖q ω h + c ω h‖ ≤ a ω h := by
      refine (norm_add_le _ _).trans (add_le_add ?_ (hc ω h))
      have hd : 0 ≤ Δ ω h / 2 := div_nonneg (hΔ ω h) (by norm_num)
      have hsq : normSq (q ω h).ofLp ≤ (d : ℝ) * (Δ ω h / 2) ^ 2 := by
        simpa [normSq] using (sum_le_sum (s := univ) (fun i _ =>
          sq_le_sq' (abs_le.mp (hq ω h i)).1 (abs_le.mp (hq ω h i)).2))
      rw [← vec_norm_sq_eq_normSq] at hsq
      have hh := Real.sqrt_le_sqrt hsq
      rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_mul (Nat.cast_nonneg d), Real.sqrt_sq hd] at hh
    constructor
    · have hpos : (0 : ℝ) < H := Nat.cast_pos.mpr hH
      unfold avg u
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos), div_eq_inv_mul]
      exact mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans
        (sum_le_sum fun h _ => hrow h)) (by positivity)
    · exact sum_le_sum fun h _ => pow_le_pow_left₀ (norm_nonneg _) (hrow h) 2
  · intro w horth
    have hsq (ω : Ω) : ‖avg ω‖ ^ 2 =
        (∑ i, ∑ j, inner ℝ (u ω i) (u ω j)) / (H : ℝ) ^ 2 := by
      unfold avg
      rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, inv_pow, div_eq_inv_mul,
        ← real_inner_self_eq_norm_sq, sum_inner]
      simp_rw [inner_sum]
    simp_rw [hsq, ← mul_div_assoc, ← sum_div]
    congr 1
    simp_rw [mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_comm, Fintype.sum_eq_single i (fun j hj => horth i j hj.symm)]
    simp_rw [real_inner_self_eq_norm_sq]

/-- Normalized centered multi-head variance suppression: under probability weights
`w ω ≥ 0`, `∑ ω, w ω = 1`, the centered head errors `v ω h = u ω h - μ h` have exact
weighted mean zero, and whenever they are pairwise orthogonal under `w`, the weighted
variance of the head average equals `(1 / H^2)` times the sum of per-head weighted variances
(hence at most `σ2 / H` whenever each head's weighted variance is at most `σ2`). -/
theorem ssd_head_centered_variance_suppression {H d : ℕ} (hH : 0 < H) {Ω : Type*} [Fintype Ω]
    (u : Ω → Fin H → Vec d) (w : Ω → ℝ)
    (hw_nonneg : ∀ ω, 0 ≤ w ω) (hw_sum : ∑ ω, w ω = 1) :
    let μ : Fin H → Vec d := fun h => ∑ ω, w ω • u ω h
    let avg : Ω → Vec d := fun ω => (H : ℝ)⁻¹ • ∑ h, u ω h
    let μ_avg : Vec d := ∑ ω, w ω • avg ω
    let v : Ω → Fin H → Vec d := fun ω h => u ω h - μ h
    (∀ h, ∑ ω, w ω • v ω h = 0) ∧
    μ_avg = (H : ℝ)⁻¹ • ∑ h, μ h ∧
    (∀ ω, avg ω - μ_avg = (H : ℝ)⁻¹ • ∑ h, v ω h) ∧
    0 ≤ ∑ ω, w ω * ‖avg ω - μ_avg‖ ^ 2 ∧
    ((∀ i j, i ≠ j → ∑ ω, w ω * inner ℝ (v ω i) (v ω j) = 0) →
      ∑ ω, w ω * ‖avg ω - μ_avg‖ ^ 2 =
        (∑ h, ∑ ω, w ω * ‖u ω h - μ h‖ ^ 2) / (H : ℝ) ^ 2 ∧
      ∀ σ2 : ℝ, (∀ h, ∑ ω, w ω * ‖u ω h - μ h‖ ^ 2 ≤ σ2) →
        ∑ ω, w ω * ‖avg ω - μ_avg‖ ^ 2 ≤ σ2 / (H : ℝ)) := by
  intro μ avg μ_avg v
  have hzero (h : Fin H) : ∑ ω, w ω • v ω h = 0 := by
    simp_rw [v, smul_sub, sum_sub_distrib, ← sum_smul, hw_sum, one_smul]
    exact sub_self (μ h)
  have hμavg : μ_avg = (H : ℝ)⁻¹ • ∑ h, μ h := by
    unfold μ_avg avg μ
    simp_rw [smul_comm (w _) ((H : ℝ)⁻¹), ← smul_sum, smul_sum]
    rw [sum_comm]
  have hdiff (ω : Ω) : avg ω - μ_avg = (H : ℝ)⁻¹ • ∑ h, v ω h := by
    rw [hμavg]
    unfold avg v
    rw [← smul_sub, sum_sub_distrib]
  have hnn : 0 ≤ ∑ ω, w ω * ‖avg ω - μ_avg‖ ^ 2 :=
    sum_nonneg fun ω _ => mul_nonneg (hw_nonneg ω) (sq_nonneg _)
  refine ⟨hzero, hμavg, hdiff, hnn, fun horth => ?_⟩
  have hvar : ∑ ω, w ω * ‖avg ω - μ_avg‖ ^ 2 =
      (∑ h, ∑ ω, w ω * ‖u ω h - μ h‖ ^ 2) / (H : ℝ) ^ 2 := by
    have hsq (ω : Ω) : ‖avg ω - μ_avg‖ ^ 2 =
        (∑ i, ∑ j, inner ℝ (v ω i) (v ω j)) / (H : ℝ) ^ 2 := by
      rw [hdiff ω, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, inv_pow, div_eq_inv_mul,
        ← real_inner_self_eq_norm_sq, sum_inner]
      simp_rw [inner_sum]
    simp_rw [hsq, ← mul_div_assoc, ← sum_div]
    congr 1
    simp_rw [mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_comm, Fintype.sum_eq_single i (fun j hj => horth i j hj.symm)]
    simp_rw [real_inner_self_eq_norm_sq]
    rfl
  refine ⟨hvar, fun σ2 hσ => ?_⟩
  rw [hvar]
  have hHpos : (0 : ℝ) < (H : ℝ) := Nat.cast_pos.mpr hH
  have hsum : (∑ h : Fin H, ∑ ω, w ω * ‖u ω h - μ h‖ ^ 2) ≤ (H : ℝ) * σ2 := by
    calc
      (∑ h : Fin H, ∑ ω, w ω * ‖u ω h - μ h‖ ^ 2) ≤ ∑ _ : Fin H, σ2 :=
        sum_le_sum fun h _ => hσ h
      _ = (H : ℝ) * σ2 := by simp
  calc
    (∑ h : Fin H, ∑ ω, w ω * ‖u ω h - μ h‖ ^ 2) / (H : ℝ) ^ 2
        ≤ ((H : ℝ) * σ2) / (H : ℝ) ^ 2 := div_le_div_of_nonneg_right hsum (sq_nonneg _)
    _ = σ2 / (H : ℝ) := by field_simp

/-- Exact Pythagorean MSE decomposition for ATG FFN-to-N-gram residual offloading on a nonempty
key fiber `S`: the weighted fiber mean `μ` of post-ATG residual `r = f_teacher - g_student`
minimizes MSE globally, attains exact gain `loss 0 - loss μ = W * ‖μ‖²`, and leaves the
non-negative irreducible context-dependent floor `loss μ ≥ 0`. -/
theorem ssd_fiber_projection {ι : Type*} {d : ℕ} (S : Finset ι)
    (w : ι → ℝ) (r : ι → Vec d) (hw : ∀ i ∈ S, 0 ≤ w i)
    (hW : 0 < ∑ i ∈ S, w i) (v : Vec d) :
    let W := ∑ i ∈ S, w i
    let μ := W⁻¹ • ∑ i ∈ S, w i • r i
    let loss := fun a : Vec d => ∑ i ∈ S, w i * ‖r i - a‖ ^ 2
    loss v = loss μ + W * ‖μ - v‖ ^ 2 ∧
      0 ≤ loss μ ∧ loss μ ≤ loss v ∧ loss 0 - loss μ = W * ‖μ‖ ^ 2 := by
  intro W μ loss
  have hz : ∑ i ∈ S, w i • (r i - μ) = 0 := by
    simp_rw [smul_sub, sum_sub_distrib, ← sum_smul]
    exact sub_eq_zero.mpr (smul_inv_smul₀ (ne_of_gt hW) _).symm
  have pid (a : Vec d) : loss a = loss μ + W * ‖μ - a‖ ^ 2 := by
    have hcross := congrArg (fun z : Vec d => inner ℝ z (μ - a)) hz
    simp only [sum_inner, real_inner_smul_left, inner_zero_left] at hcross
    have hexp (i : ι) : w i * ‖r i - a‖ ^ 2 =
        w i * ‖r i - μ‖ ^ 2 + 2 * (w i * inner ℝ (r i - μ) (μ - a)) +
        w i * ‖μ - a‖ ^ 2 := by
      rw [← sub_add_sub_cancel (r i) μ a, norm_add_sq_real]
      ring
    unfold loss W
    simp_rw [hexp, sum_add_distrib, ← mul_sum, hcross, ← sum_mul, mul_zero, add_zero]
  refine ⟨pid v, sum_nonneg (fun i hi => mul_nonneg (hw i hi) (sq_nonneg _)), ?_, ?_⟩
  · rw [pid v]
    exact le_add_of_nonneg_right (mul_nonneg hW.le (sq_nonneg _))
  · rw [pid 0, sub_zero, add_sub_cancel_left]

/-- Augmented per-layer residual perturbation budget incorporating SSD N-gram quantization
(`quant`), collision (`coll`), and offloading (`off`) error terms. -/
def ssdBudget (b quant coll off : ℕ → ℝ) (n : ℕ) : ℝ :=
  b n + (quant n + coll n + off n)

/-- Pulled-back fusion logit radius for a single LM head row or pairwise row difference `w`. -/
def ssdRadius {h r f : ℕ} (A : Rect f h) (B : Rect f r) (O : Rect h f)
    (s : Fin f → ℝ) (E R : ℝ) (w : Fin h → ℝ) : ℝ :=
  let u := O.transpose.mulVec w
  let t := Real.sqrt (normSq (fun j => u j * s j))
  Real.sqrt (normSq w) * E +
    min ((∑ j, |u j| * s j * Real.sqrt (normSq (fun i => A j i))) * E)
      (t * opNormRect A * E) +
    min ((∑ j, |u j| * s j * Real.sqrt (normSq (fun i => B j i))) * R)
      (t * opNormRect B * R)

/-- End-to-end SSD-backed N-gram transport certificate composing pointwise per-layer
`(quant, coll, off)` residual witnesses (`hmem`; note that calibration MSE from
`ssd_fiber_projection` does not independently discharge `hmem`) into
`Chord.V70.transportBudget`, `pulledBack_fusion_full_logit_cert`, and
`logit_oscillation_ce_tv_kl_cert`. The first conjunct also supplies the step hypothesis of
`Chord.V70.atg_master_transport_logit_certificate`. -/
theorem ssd_transport_logits {V h r f : ℕ} (hV : 0 < V) (N : ℕ)
    (e L b quant coll off : ℕ → ℝ) (e0 : ℝ)
    (hL : ∀ n, 0 ≤ L n) (h0 : e 0 ≤ e0)
    (x y z : ℕ → Fin h → ℝ)
    (hstep : ∀ n, e (n + 1) ≤ Real.sqrt (normSq (vecSub (x n) (z n))))
    (hbase : ∀ n, Real.sqrt (normSq (vecSub (x n) (y n))) ≤ L n * e n + b n)
    (hmem : ∀ n, Real.sqrt (normSq (vecSub (y n) (z n))) ≤ quant n + coll n + off n)
    (ht hs : Fin h → ℝ) (hh : Real.sqrt (normSq (vecSub ht hs)) ≤ e N)
    (rt rs : Fin r → ℝ) (R : ℝ) (hr : Real.sqrt (normSq (vecSub rt rs)) ≤ R)
    (A : Rect f h) (B : Rect f r) (a : Fin f → ℝ) (O : Rect h f)
    (W : Rect V h) (d : Fin V → ℝ) (σ : ℝ → ℝ) (s : Fin f → ℝ)
    (hs0 : ∀ j, 0 ≤ s j)
    (hσ : ∀ j t, |t - fusionPreAct A B a hs rs j| ≤
      Real.sqrt (normSq (fun i => A j i)) * transportBudget L (ssdBudget b quant coll off) e0 N +
      Real.sqrt (normSq (fun i => B j i)) * R →
      |σ t - σ (fusionPreAct A B a hs rs j)| ≤ s j * |t - fusionPreAct A B a hs rs j|)
    (star : Fin V) :
    let b' := ssdBudget b quant coll off
    let E := transportBudget L b' e0 N
    let zT := lmLogits W d (fusionHidden A B a O σ ht rt)
    let zS := lmLogits W d (fusionHidden A B a O σ hs rs)
    let rad := ssdRadius A B O s E R
    let ne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, mem_univ _⟩
    let ε := univ.sup' ne (fun v => rad (W v))
    let D := univ.sup' ne (fun v => zS v - zT v) - univ.inf' ne (fun v => zS v - zT v)
    (∀ n, e (n + 1) ≤ L n * e n + b' n) ∧
    Real.sqrt (normSq (vecSub ht hs)) ≤ E ∧
    (∀ v, |zS v - zT v| ≤ ε) ∧
    ((∀ v, v ≠ star → rad (fun i => W star i - W v i) < zS star - zS v) →
      ∀ v, v ≠ star → zT v < zT star) ∧
    D ≤ 2 * ε ∧ (∀ v, |crossEntropy zS v - crossEntropy zT v| ≤ D) ∧
    (∑ v, |softmaxVec zS v - softmaxVec zT v|) ≤ 2 * Real.tanh (D / 4) ∧
    klSoftmax zT zS ≤ D ^ 2 / 8 ∧ klSoftmax zS zT ≤ D ^ 2 / 8 := by
  intro b' E zT zS rad ne ε D
  have step (n : ℕ) : e (n + 1) ≤ L n * e n + b' n := by
    rw [show b' n = b n + (quant n + coll n + off n) from rfl, ← add_assoc]
    exact (hstep n).trans ((sqrt_normSq_sub_triangle (x n) (y n) (z n)).trans
      (add_le_add (hbase n) (hmem n)))
  have htE := hh.trans (transportBudget_unroll_and_ATG_drift.1 e L b' e0 hL h0 step N)
  have hp := pulledBack_fusion_full_logit_cert A B a O W d σ ht hs rt rs E R s hs0 htE hr hσ
  have hlog (v : Fin V) : |zS v - zT v| ≤ ε := by
    rw [abs_sub_comm]
    exact (hp.1 v).trans (le_sup' (f := fun i => rad (W i)) (mem_univ v))
  have ho := logit_oscillation_ce_tv_kl_cert hV zT zS
  refine ⟨step, htE, hlog, ?_, ho.2.1 hlog, ho.2.2.1, ho.2.2.2.1, ho.2.2.2.2.2⟩
  exact output_logit_top1_preserved zT zS star (fun v => rad (fun i => W star i - W v i))
    (fun v _ => hp.2 star v)

/-! ## 5. O6 Healing Pass Upper & Lower Bounds -/

/-- Exact multi-group block-polar steepest descent over product spectral-norm balls
`{X | ∀ i, opNormRect (X i) ≤ c i}` attains the dual nuclear-norm sum `∑ c i * ‖G i‖_*`. -/
theorem product_polar {k : ℕ} {m n : Fin k → ℕ}
    (G : ∀ i, Rect (m i) (n i)) (c : Fin k → ℝ) (hc : ∀ i, 0 ≤ c i) :
    let U := fun i => c i • partialPolar (G i)
    (∀ i, opNormRect (U i) ≤ c i) ∧
    (∑ i, frobInner (G i) (U i)) = ∑ i, c i * nuclearNormRect (G i) ∧
    ∀ X : ∀ i, Rect (m i) (n i), (∀ i, opNormRect (X i) ≤ c i) →
      (∑ i, frobInner (G i) (X i)) ≤ ∑ i, c i * nuclearNormRect (G i) := by
  intro U
  refine ⟨?_, ?_, ?_⟩
  · intro i
    unfold U
    rw [opNormRect_smul_eq, abs_of_nonneg (hc i)]
    exact mul_le_of_le_one_right (hc i) (rect_partialPolar_contractive _)
  · apply sum_congr rfl
    intro i _
    unfold U
    rw [frobInner_symm, frobInner_smul_left, frobInner_symm, rect_partialPolar_attains]
  · intro X hx
    exact sum_le_sum fun i _ => (frobInner_le_opNorm_mul_nuclearNorm _ _).trans
      (mul_le_mul_of_nonneg_right (hx i) (nuclearNormRect_nonneg _))

/-- One-step noisy/inexact O6 polar descent lemma separating true gradient progress
`-(a / 4) * g²` from stochastic / polar-approximation noise `+(5 * a / 2) * e²`. -/
theorem noisy_descent {f f' g v e s L a : ℝ} (ha : 0 ≤ a) (hcap : L * a ≤ 1)
    (hg : 0 ≤ g) (hv : 0 ≤ v) (hclose : g ≤ v + e)
    (halign : v - e ≤ s) (hs : f' - f ≤ -(a * v) * s + L / 2 * (a * v) ^ 2) :
    f' - f ≤ -a / 4 * g ^ 2 + 5 * a / 2 * e ^ 2 := by
  have h1 : g ^ 2 ≤ (v + e) ^ 2 := (sq_le_sq₀ hg (hg.trans hclose)).mpr hclose
  have h2 : -(v * s) + v ^ 2 / 2 ≤ -g ^ 2 / 4 + 5 / 2 * e ^ 2 := by
    nlinarith [sq_nonneg (v - 3 * e), mul_le_mul_of_nonneg_left halign hv]
  linarith [mul_le_mul_of_nonneg_left h2 ha,
    mul_le_mul_of_nonneg_right hcap (mul_nonneg ha (sq_nonneg v))]

/-- General finite-horizon Polyak-Lojasiewicz (PL) sequence inequality for any `a ≥ 0` and
`1 - 2 * a * μ ≥ 0`. Strict geometric contraction (`q < 1`) and the closed-form steady-state
envelope require `0 < a` and `0 < μ`, formalized in `pl_strict_contraction_steady_state`. -/
theorem pl_noise_envelope (F G : ℕ → ℝ) (T : ℕ) {a μ b : ℝ}
    (ha : 0 ≤ a) (hq : 0 ≤ 1 - 2 * a * μ)
    (hpl : ∀ t < T, 2 * μ * F t ≤ G t)
    (hs : ∀ t < T, F (t + 1) - F t ≤ -a * G t + b) :
    F T ≤ (1 - 2 * a * μ) ^ T * F 0 +
      (∑ t ∈ range T, (1 - 2 * a * μ) ^ t) * b := by
  induction T with
  | zero => simp
  | succ t ih =>
    have h := ih (fun i h => hpl i (by omega)) (fun i h => hs i (by omega))
    have hs' := hs t (by omega)
    have hp := mul_le_mul_of_nonneg_left (hpl t (by omega)) ha
    rw [pow_succ, sum_range_succ']
    simp only [pow_succ, ← sum_mul, pow_zero]
    linarith [mul_le_mul_of_nonneg_left h hq]

/-- Strict-contraction PL steady-state upper envelope: under `0 < a`, `0 < μ`, and
`0 ≤ 1 - 2 * a * μ`, the factor `q = 1 - 2 * a * μ` satisfies `0 ≤ q < 1`, and `T` steps
satisfy `F T ≤ F_plateau + q ^ T * (F 0 - F_plateau)` with `F_plateau = b / (2 * a * μ)`
(and `F T ≤ q ^ T * F 0 + F_plateau`, `F T ≤ max (F 0) F_plateau` when `0 ≤ b`).
The plateau `F_plateau` is a sufficient upper envelope, not an irreducible lower floor. -/
theorem pl_strict_contraction_steady_state (F G : ℕ → ℝ) (T : ℕ) {a μ b : ℝ}
    (ha : 0 < a) (hμ : 0 < μ) (hq : 0 ≤ 1 - 2 * a * μ)
    (hpl : ∀ t < T, 2 * μ * F t ≤ G t)
    (hs : ∀ t < T, F (t + 1) - F t ≤ -a * G t + b) :
    let q := 1 - 2 * a * μ
    let F_plateau := b / (2 * a * μ)
    0 ≤ q ∧ q < 1 ∧
    F T ≤ F_plateau + q ^ T * (F 0 - F_plateau) ∧
    (0 ≤ b → F T ≤ q ^ T * F 0 + F_plateau ∧ F T ≤ max (F 0) F_plateau) := by
  intro q F_plateau
  have h2 : 0 < 2 * a * μ := by positivity
  have hq_lt : q < 1 := by unfold q; linarith
  have hbase := pl_noise_envelope F G T ha.le hq hpl hs
  have hgeom : (∑ t ∈ range T, q ^ t) * (1 - q) = 1 - q ^ T := geom_sum_mul_neg q T
  have h1mq : 1 - q = 2 * a * μ := by unfold q; ring
  have hsum : ∑ t ∈ range T, q ^ t = (1 - q ^ T) / (2 * a * μ) := by
    rw [eq_div_iff h2.ne', ← h1mq]
    exact hgeom
  have hclosed : F T ≤ F_plateau + q ^ T * (F 0 - F_plateau) := by
    change F T ≤ q ^ T * F 0 + (∑ t ∈ range T, q ^ t) * b at hbase
    rw [hsum] at hbase
    have heq : q ^ T * F 0 + (1 - q ^ T) / (2 * a * μ) * b =
        F_plateau + q ^ T * (F 0 - F_plateau) := by
      unfold F_plateau
      field_simp
      ring
    linarith
  refine ⟨hq, hq_lt, hclosed, fun hb => ?_⟩
  have hFp : 0 ≤ F_plateau := div_nonneg hb h2.le
  have hqpow_nn : 0 ≤ q ^ T := pow_nonneg hq T
  have hqpow_le : q ^ T ≤ 1 := pow_le_one₀ hq hq_lt.le
  refine ⟨by nlinarith, ?_⟩
  have hm1 : F 0 ≤ max (F 0) F_plateau := le_max_left _ _
  have hm2 : F_plateau ≤ max (F 0) F_plateau := le_max_right _ _
  nlinarith

/-- General deterministic specialization (`a = 1 / (2 L)`, `b = 0`, `L > 0`, `μ ≤ L`) of
`pl_noise_envelope`, together with linear scaling of the upper envelope by any initial-gap
factor `κ` with `F 0 ≤ κ * F_cold0` (comparing upper envelopes rather than realized
trajectories or stopping times; strict contraction `1 - μ / L < 1` additionally requires
`0 < μ`, formalized in `pl_deterministic_strict_contraction`). -/
theorem pl_deterministic_warmstart_rate (F G : ℕ → ℝ) (T : ℕ) {L μ : ℝ}
    (hL : 0 < L) (hμL : μ ≤ L)
    (hpl : ∀ t < T, 2 * μ * F t ≤ G t)
    (hs : ∀ t < T, F (t + 1) - F t ≤ -(1 / (2 * L)) * G t) :
    F T ≤ (1 - μ / L) ^ T * F 0 ∧
    ∀ κ F_cold0 : ℝ, F 0 ≤ κ * F_cold0 → F T ≤ κ * ((1 - μ / L) ^ T * F_cold0) := by
  have ha : 0 ≤ 1 / (2 * L) := by positivity
  have heq : 1 - 2 * (1 / (2 * L)) * μ = 1 - μ / L := by
    have hL0 : L ≠ 0 := hL.ne'
    field_simp
  have hq0 : 0 ≤ 1 - μ / L := sub_nonneg.mpr ((div_le_one hL).mpr hμL)
  have hq : 0 ≤ 1 - 2 * (1 / (2 * L)) * μ := by rwa [heq]
  have hstep : ∀ t < T, F (t + 1) - F t ≤ -(1 / (2 * L)) * G t + 0 := fun t ht => by
    simpa using hs t ht
  have hmain : F T ≤ (1 - μ / L) ^ T * F 0 := by
    have h := pl_noise_envelope F G T ha hq hpl hstep
    rw [heq, mul_zero, add_zero] at h
    exact h
  refine ⟨hmain, fun κ F_cold0 hwarm => ?_⟩
  have hpow : 0 ≤ (1 - μ / L) ^ T := pow_nonneg hq0 T
  calc
    F T ≤ (1 - μ / L) ^ T * F 0 := hmain
    _ ≤ (1 - μ / L) ^ T * (κ * F_cold0) := mul_le_mul_of_nonneg_left hwarm hpow
    _ = κ * ((1 - μ / L) ^ T * F_cold0) := by ring

/-- Strict deterministic PL linear convergence (`0 < μ ≤ L`, `a = 1 / (2 L)`, `b = 0`):
guarantees strict contraction ratio `0 ≤ 1 - μ / L < 1`, geometric decay
`F T ≤ (1 - μ / L) ^ T * F 0`, and scaled upper-envelope dominance over any reference
initial gap `F_cold0` with `F 0 ≤ κ * F_cold0`. -/
theorem pl_deterministic_strict_contraction (F G : ℕ → ℝ) (T : ℕ) {L μ : ℝ}
    (hL : 0 < L) (hμ : 0 < μ) (hμL : μ ≤ L)
    (hpl : ∀ t < T, 2 * μ * F t ≤ G t)
    (hs : ∀ t < T, F (t + 1) - F t ≤ -(1 / (2 * L)) * G t) :
    0 ≤ 1 - μ / L ∧ 1 - μ / L < 1 ∧
    F T ≤ (1 - μ / L) ^ T * F 0 ∧
    ∀ κ F_cold0 : ℝ, F 0 ≤ κ * F_cold0 → F T ≤ κ * ((1 - μ / L) ^ T * F_cold0) := by
  have hdiv_pos : 0 < μ / L := div_pos hμ hL
  have hbase := pl_deterministic_warmstart_rate F G T hL hμL hpl hs
  exact ⟨sub_nonneg.mpr ((div_le_one hL).mpr hμL), by linarith, hbase.1, hbase.2⟩

/-- Scaled best-iterate descent inequality across `T > 0` steps (`∃ t < T, T * a * G t ≤ F 0 + T * b`).
For positive step weight `a > 0`, dividing by `a * T` yields `min_{t < T} G t ≤ F 0 / (a * T) + b / a`
with persistent noise floor `b / a` (and exact `O(1 / T)` decay on `G t`, e.g. squared dual
gradient norm, when `b = 0`); see `nonconvex_telescoping_average` for the explicit divided
average and best-iterate bounds. -/
theorem nonconvex_average (F G : ℕ → ℝ) (T : ℕ) {a b : ℝ}
    (hT : 0 < T) (hF : 0 ≤ F T)
    (hs : ∀ t < T, F (t + 1) - F t ≤ -a * G t + b) :
    ∃ t < T, (T : ℝ) * a * G t ≤ F 0 + T * b := by
  have h := sum_le_sum (s := range T) fun i hi => hs i (mem_range.mp hi)
  rw [sum_range_sub, sum_add_distrib, ← mul_sum, sum_const, card_range, nsmul_eq_mul] at h
  obtain ⟨t, ht, hmin⟩ := exists_min_image (range T) (fun i => a * G i)
    (nonempty_range_iff.mpr hT.ne')
  have hm := sum_le_sum (s := range T) fun i hi => hmin i hi
  rw [sum_const, card_range, nsmul_eq_mul, ← mul_sum] at hm
  exact ⟨t, mem_range.mp ht, by linarith⟩

/-- Explicit non-convex telescoping average and best-iterate bounds for positive step weight
`a > 0`: proves `a * ∑_{t < T} G t ≤ F 0 + T * b`, average progress
`(∑_{t < T} G t) / T ≤ F 0 / (a * T) + b / a`, and a matching best iterate `G t`, showing
the persistent noise floor `b / a` for `b > 0` and exact `O(1 / T)` decay on `G t`
(corresponding to `O(T^{-1/2})` on gradient norm when `G t = ‖∇f_t‖_*²`) when `b = 0`. -/
theorem nonconvex_telescoping_average (F G : ℕ → ℝ) (T : ℕ) {a b : ℝ}
    (hT : 0 < T) (hF : 0 ≤ F T) (ha : 0 < a)
    (hs : ∀ t < T, F (t + 1) - F t ≤ -a * G t + b) :
    a * (∑ t ∈ range T, G t) ≤ F 0 + (T : ℝ) * b ∧
    (∑ t ∈ range T, G t) / (T : ℝ) ≤ F 0 / (a * (T : ℝ)) + b / a ∧
    (∃ t < T, G t ≤ F 0 / (a * (T : ℝ)) + b / a) ∧
    (b = 0 →
      (∑ t ∈ range T, G t) / (T : ℝ) ≤ F 0 / (a * (T : ℝ)) ∧
      ∃ t < T, G t ≤ F 0 / (a * (T : ℝ))) := by
  have hTpos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hT
  have haT : 0 < a * (T : ℝ) := mul_pos ha hTpos
  have hsum := sum_le_sum (s := range T) fun i hi => hs i (mem_range.mp hi)
  rw [sum_range_sub, sum_add_distrib, ← mul_sum, sum_const, card_range, nsmul_eq_mul] at hsum
  have htel : a * (∑ t ∈ range T, G t) ≤ F 0 + (T : ℝ) * b := by linarith
  have hsplit : F 0 / (a * (T : ℝ)) + b / a = (F 0 + (T : ℝ) * b) / (a * (T : ℝ)) := by
    field_simp
  have havg : (∑ t ∈ range T, G t) / (T : ℝ) ≤ F 0 / (a * (T : ℝ)) + b / a := by
    rw [hsplit, div_le_div_iff₀ hTpos haT]
    nlinarith
  obtain ⟨t, ht, hmin⟩ := nonconvex_average F G T hT hF hs
  have hGt : G t ≤ F 0 / (a * (T : ℝ)) + b / a := by
    rw [hsplit, le_div_iff₀ haT]
    linarith
  refine ⟨htel, havg, ⟨t, ht, hGt⟩, ?_⟩
  intro hb
  subst hb
  simp only [zero_div, add_zero] at havg hGt
  exact ⟨havg, t, ht, hGt⟩

/-- Multi-step O6 operator-norm displacement upper bound across `T` bounded spectral updates. -/
theorem path_op {m n : ℕ} (X : ℕ → Rect m n) (η : ℕ → ℝ) (T : ℕ)
    (hs : ∀ t < T, opNormRect (X (t + 1) - X t) ≤ η t) :
    opNormRect (X T - X 0) ≤ ∑ t ∈ range T, η t := by
  induction T with
  | zero =>
    rw [sub_self, sum_range_zero]
    exact (opNormRect_le_iff le_rfl).mpr (by intro x; simp)
  | succ t ih =>
    rw [← sub_add_sub_cancel (X (t + 1)) (X t) (X 0), sum_range_succ,
      add_comm (∑ i ∈ range t, η i)]
    exact (opNormRect_add_le _ _).trans
      (add_le_add (hs t (by omega)) (ih fun i h => hs i (by omega)))

/-- Hard minimum healing step-count lower bound: reaching operator displacement `≥ D` under
per-step spectral step cap `≤ η_max` (`η_max > 0`) requires at least `D / η_max` steps. -/
theorem o6_min_steps_from_displacement {m n : ℕ} (X : ℕ → Rect m n) (η : ℕ → ℝ)
    (T : ℕ) {η_max D : ℝ} (hη : 0 < η_max)
    (hstep : ∀ t < T, opNormRect (X (t + 1) - X t) ≤ η t)
    (hcap : ∀ t < T, η t ≤ η_max)
    (hdisp : D ≤ opNormRect (X T - X 0)) :
    D ≤ (T : ℝ) * η_max ∧ D / η_max ≤ (T : ℝ) := by
  have hsum : (∑ t ∈ range T, η t) ≤ (T : ℝ) * η_max := by
    calc
      (∑ t ∈ range T, η t) ≤ ∑ _ ∈ range T, η_max :=
        sum_le_sum fun t ht => hcap t (mem_range.mp ht)
      _ = (T : ℝ) * η_max := by simp
  have hD : D ≤ (T : ℝ) * η_max := hdisp.trans ((path_op X η T hstep).trans hsum)
  exact ⟨hD, (div_le_iff₀ hη).mpr hD⟩

/-- Multi-step primal-dual O6 healing residual lower bound composing cumulative per-group
step budgets `∑_{t < T} b t g` with `Chord.V70.o6_primal_dual_healing_lower_cert`. -/
theorem trajectory_dual {γ : Type*} {m n : ℕ} (G : Finset γ)
    (J : γ → Rect m n) (r z y : Fin m → ℝ) (X : ℕ → γ → Fin n → ℝ)
    (N D : γ → (Fin n → ℝ) → ℝ) (b : ℕ → γ → ℝ) (T : ℕ) (R : ℝ)
    (hzero : ∀ g ∈ G, N g 0 = 0)
    (htri : ∀ g ∈ G, ∀ u v, N g (u + v) ≤ N g u + N g v)
    (hdual : ∀ g ∈ G, ∀ u v, |dotProduct u v| ≤ D g u * N g v)
    (hn : ∀ g ∈ G, ∀ u, 0 ≤ D g u)
    (hs : ∀ t < T, ∀ g ∈ G, N g (X (t + 1) g - X t g) ≤ b t g)
    (hy : Real.sqrt (normSq y) ≤ 1)
    (hr : Real.sqrt (normSq (vecSub z (fun i =>
      r i + ∑ g ∈ G, (J g).mulVec (X T g - X 0 g) i))) ≤ R) :
    dotProduct y r - (∑ g ∈ G, (∑ t ∈ range T, b t g) *
      D g ((J g).transpose.mulVec y)) - R ≤ Real.sqrt (normSq z) := by
  have hb : ∀ g ∈ G, N g (X T g - X 0 g) ≤ ∑ t ∈ range T, b t g := by
    clear hr
    intro g hg
    induction T with
    | zero => simp [hzero g hg]
    | succ t ih =>
      rw [← sub_add_sub_cancel (X (t + 1) g) (X t g) (X 0 g), sum_range_succ,
        add_comm (∑ i ∈ range t, b i g)]
      exact (htri g hg _ _).trans
        (add_le_add (hs t (by omega) g hg) (ih fun i h => hs i (by omega)))
  exact (o6_primal_dual_healing_lower_cert.1 G r J (fun g => X T g - X 0 g)
    (fun g => ∑ t ∈ range T, b t g) N D hdual hn hb y hy).2 z R hr

/-- Conditional projected squared Frobenius capacity floor from a `(d + 1)`-element singular
value witness of `P * Z * Q` against any rank-`d` student factorization `W * H + b 1^T`.
Here `P` and `Q` are general matrices subject only to bias annihilation `Qᵀ 1 = 0`;
interpreting this floor as an unprojected error or KL lower bound requires supplying
orthogonal centering / contractivity properties for `P` and `Q`. -/
theorem rank_floor_sq {V N d : ℕ} (Z : Rect V N) (W : Rect V d) (H : Rect d N)
    (b : Fin V → ℝ) (P : Rect V V) (Q : Rect N N)
    (hq : Q.transpose.mulVec (fun _ => (1 : ℝ)) = 0)
    (S : Finset (Fin N)) {s : ℝ} (hc : S.card = d + 1) (hn : 0 ≤ s)
    (hv : ∀ i ∈ S, s ≤ svdSingVal (P * Z * Q) i) :
    s ^ 2 ≤ frobSqRect (P * (Z - (W * H + Matrix.of fun i _ => b i)) * Q) := by
  let A := P * (Z - (W * H + Matrix.of fun i _ => b i)) * Q
  have hl : s ≤ opNormRect A := (logit_rank_lower_bound Z W H b P Q hq S hc hn hv).2
  have hu : opNormRect A ≤ Real.sqrt (frobSqRect A) := by
    apply (opNormRect_le_iff_svdSingVal A (Real.sqrt_nonneg _)).mpr
    intro i
    apply Real.le_sqrt_of_sq_le
    rw [← sum_svdSingVal_sq_eq_frobSqRect]
    exact single_le_sum (f := fun j => svdSingVal A j ^ 2)
      (fun j _ => sq_nonneg _) (mem_univ i)
  exact (Real.le_sqrt hn (frobSqRect_nonneg _)).mp (hl.trans hu)

/-! ## 6. Master End-to-End Composition: Healing + SSD N-Grams + Paged Retrieval → Logits -/

/-- Pairwise pulled-back fusion logit perturbation cost between vocabulary rows `i` and `j`. -/
def pairCost {V dH dR dF : ℕ} (Wh : Rect dF dH) (Wr : Rect dF dR)
    (Wo : Rect dH dF) (W : Rect V dH) (L : Fin dF → ℝ)
    (a b : ℝ) (i j : Fin V) : ℝ :=
  let w := fun t => W i t - W j t
  let u := Wo.transpose.mulVec w
  let term := fun {d : ℕ} (A : Rect dF d) (e : ℝ) =>
    min ((∑ t, |u t| * L t * Real.sqrt (normSq (fun c => A t c))) * e)
        (Real.sqrt (normSq (fun t => u t * L t)) * opNormRect A * e)
  Real.sqrt (normSq w) * a + term Wh a + term Wr b

/-- Unified end-to-end output-distribution certificate bundling pairwise logit errors,
exact Top-1 preservation, logit oscillation `D`, cross-entropy drift, softmax `ℓ₁`/TV
distance, and bidirectional Hoeffding KL bounds `≤ D² / 8`. -/
def logitOutcome {V : ℕ} (hV : 0 < V) (z w : Fin V → ℝ)
    (C : Fin V → Fin V → ℝ) : Prop :=
  let ne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, mem_univ _⟩
  let D := univ.sup' ne (fun i => w i - z i) - univ.inf' ne (fun i => w i - z i)
  (∀ i j, |(z i - z j) - (w i - w j)| ≤ C i j) ∧
  (∀ i, (∀ j, j ≠ i → C i j < w i - w j) → ∀ j, j ≠ i → z j < z i) ∧
  D ≤ univ.sup' ne (fun i => univ.sup' ne (C i)) ∧
  (∀ y, |crossEntropy w y - crossEntropy z y| ≤ D) ∧
  (∑ i, |softmaxVec w i - softmaxVec z i|) ≤ 2 * Real.tanh (D / 4) ∧
  klSoftmax z w ≤ D ^ 2 / 8 ∧ klSoftmax w z ≤ D ^ 2 / 8

private theorem pair_finish {V : ℕ} (hV : 0 < V) (z w : Fin V → ℝ)
    (C : Fin V → Fin V → ℝ)
    (h : ∀ i j, |(z i - z j) - (w i - w j)| ≤ C i j) : logitOutcome hV z w C := by
  have hc := (logit_oscillation_ce_tv_kl_cert hV z w).2.2
  refine ⟨h, fun i => output_logit_top1_preserved z w i (C i) (fun j _ => h i j),
    ?_, hc.1, hc.2.1, hc.2.2.2⟩
  let ne : (univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, mem_univ _⟩
  obtain ⟨i, hi, ei⟩ := exists_mem_eq_sup' ne (fun a => w a - z a)
  obtain ⟨j, hj, ej⟩ := exists_mem_eq_inf' ne (fun a => w a - z a)
  rw [ei, ej]
  apply le_trans _ (le_sup' (fun a => univ.sup' ne (C a)) hi)
  apply le_trans _ (le_sup' (C i) hj)
  linarith [(abs_le.mp (h i j)).1]

/-- Combined secant-paged + low-rank covariance + indexer-omitted retrieval error radius. -/
def mixedCost {ι P : Type*} [DecidableEq P] {dK dV : ℕ}
    (S O D : Finset P) (p : P → SemanticPage ι dK dV)
    (η : P → ℝ) (ω : ι → ℝ) (k : ι → Fin dK → ℝ)
    (u τ M : ℝ) (q : Fin dK → ℝ) : ℝ :=
  let K := S \ D
  let U := omittedSecantMass D p τ q
  let L := remoteOmitZLb S O D p u τ q ω k
  (2 * M * pagedSecantTail K O p τ q +
    τ * Real.sqrt (normSq q) * secantLowRankSpecTail K O p η τ q) /
      secantPagedZ K O p ω k u τ q + 2 * M * U / (L + U)

/-- Compositional end-to-end healed transport + secant-paged retrieval logit certificate
combining `T`-step O6 weight drift (`path_op`), depth-unrolled residual transport
(`transportBudget`), and mixed remote paged retrieval (`paged_mixed_secant_remote_cert`)
into `logitOutcome`, assuming common fusion matrices, LM-head weights, biases, and terminal
query (differing queries, output heads, copy logits, or finite-precision enclosures require
separate certificates). -/
theorem healed_paged_logits {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {V dH dK dV dF r m n : ℕ} (hV : 0 < V)
    (T depth : ℕ) (X : ℕ → ℕ → Rect m n) (step : ℕ → ℕ → ℝ)
    (e L b K : ℕ → ℝ)
    (hstep : ∀ i t, t < T → opNormRect (X i (t + 1) - X i t) ≤ step i t)
    (hL : ∀ i, 0 ≤ L i) (hK : ∀ i, 0 ≤ K i)
    (hrec : ∀ i, e (i + 1) ≤ L i * e i +
      (b i + K i * opNormRect (X i T - X i 0)))
    (x y : Fin dH → ℝ) (hx : Real.sqrt (normSq (vecSub x y)) ≤ e depth)
    {R : Finset ι} {S O D : Finset P} {p : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {A : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M : ℝ} (q : Fin dK → ℝ)
    (hp : PagePartition R S p ω k v) (ho : O ⊆ S) (hd : D ⊆ S \ O)
    (hu : 0 < u) (ht : 0 ≤ τ) (hm : 0 ≤ M)
    (hv : ∀ i ∈ R, Real.sqrt (normSq (v i)) ≤ M)
    (he : ∀ c ∈ (S \ D) \ O,
      opNormRect (pageCovRect (p c) ω k v - B c * (A c).transpose) ≤ η c)
    (Wh : Rect dF dH) (Wr : Rect dF dV) (bi : Fin dF → ℝ)
    (Wo : Rect dH dF) (W : Rect V dH) (bo : Fin V → ℝ)
    (σ : ℝ → ℝ) (c : Fin dF → ℝ) (hc : ∀ j, 0 ≤ c j)
    (hs : let a := transportBudget L (fun i => b i + K i * ∑ t ∈ range T, step i t) (e 0) depth
          let d := mixedCost S O D p η ω k u τ M q
          let ry := secantLowRankPagedRetrieval (S \ D) O p B A ω k v u τ q
          ∀ j z, |z - fusionPreAct Wh Wr bi y ry j| ≤
            Real.sqrt (normSq (fun i => Wh j i)) * a + Real.sqrt (normSq (fun i => Wr j i)) * d →
            |σ z - σ (fusionPreAct Wh Wr bi y ry j)| ≤ c j * |z - fusionPreAct Wh Wr bi y ry j|) :
    let a := transportBudget L (fun i => b i + K i * ∑ t ∈ range T, step i t) (e 0) depth
    let d := mixedCost S O D p η ω k u τ M q
    let rx := visibleDenseRetrieval R u ω (fun i => τ * vecDot q (k i)) v
    let ry := secantLowRankPagedRetrieval (S \ D) O p B A ω k v u τ q
    logitOutcome hV (lmLogits W bo (fusionHidden Wh Wr bi Wo σ x rx))
      (lmLogits W bo (fusionHidden Wh Wr bi Wo σ y ry)) (pairCost Wh Wr Wo W c a d) := by
  intro a d rx ry
  have ha : Real.sqrt (normSq (vecSub x y)) ≤ a := by
    apply hx.trans
    apply transportBudget_unroll_and_ATG_drift.1 e L _ (e 0) hL le_rfl _ depth
    intro i
    exact (hrec i).trans (add_le_add_right (add_le_add_right
      (mul_le_mul_of_nonneg_left (path_op (X i) (step i) T (hstep i)) (hK i)) _) _)
  have hr : Real.sqrt (normSq (vecSub rx ry)) ≤ d := by
    rw [normSq_vecSub_comm]
    exact (paged_mixed_secant_remote_cert q hp ho hd hu ht hm hv he).2.2.2.2
  exact pair_finish hV _ _ _ (pulledBack_fusion_full_logit_cert Wh Wr bi Wo W bo σ
    x y rx ry a d c hc ha hr hs).2

/-- Unified Chord v7.1 master certificate composing `T`-step O6 healing weight drift,
supplied per-layer SSD-backed N-gram perturbation budgets `(quant, coll, off)` (`ssdBudget`;
pointwise witnesses, not automatically discharged by calibration MSE), multi-layer residual
transport, and secant-paged mixed remote retrieval into full `logitOutcome` over shared
fusion matrices, LM-head weights, biases, and terminal query. -/
theorem healed_ssd_paged_master_logits {ι P : Type*} [DecidableEq ι] [DecidableEq P]
    {V dH dK dV dF r m n : ℕ} (hV : 0 < V)
    (T depth : ℕ) (X : ℕ → ℕ → Rect m n) (step : ℕ → ℕ → ℝ)
    (e L b quant coll off K : ℕ → ℝ)
    (hstep : ∀ i t, t < T → opNormRect (X i (t + 1) - X i t) ≤ step i t)
    (hL : ∀ i, 0 ≤ L i) (hK : ∀ i, 0 ≤ K i)
    (hrec : ∀ i, e (i + 1) ≤ L i * e i +
      (ssdBudget b quant coll off i + K i * opNormRect (X i T - X i 0)))
    (x y : Fin dH → ℝ) (hx : Real.sqrt (normSq (vecSub x y)) ≤ e depth)
    {R : Finset ι} {S O D : Finset P} {p : P → SemanticPage ι dK dV}
    {B : P → Rect dV r} {A : P → Rect dK r} {η : P → ℝ}
    {ω : ι → ℝ} {k : ι → Fin dK → ℝ} {v : ι → Fin dV → ℝ}
    {u τ M : ℝ} (q : Fin dK → ℝ)
    (hp : PagePartition R S p ω k v) (ho : O ⊆ S) (hd : D ⊆ S \ O)
    (hu : 0 < u) (ht : 0 ≤ τ) (hm : 0 ≤ M)
    (hv : ∀ i ∈ R, Real.sqrt (normSq (v i)) ≤ M)
    (he : ∀ c ∈ (S \ D) \ O,
      opNormRect (pageCovRect (p c) ω k v - B c * (A c).transpose) ≤ η c)
    (Wh : Rect dF dH) (Wr : Rect dF dV) (bi : Fin dF → ℝ)
    (Wo : Rect dH dF) (W : Rect V dH) (bo : Fin V → ℝ)
    (σ : ℝ → ℝ) (c : Fin dF → ℝ) (hc : ∀ j, 0 ≤ c j)
    (hs : let a := transportBudget L
            (fun i => ssdBudget b quant coll off i + K i * ∑ t ∈ range T, step i t) (e 0) depth
          let d := mixedCost S O D p η ω k u τ M q
          let ry := secantLowRankPagedRetrieval (S \ D) O p B A ω k v u τ q
          ∀ j z, |z - fusionPreAct Wh Wr bi y ry j| ≤
            Real.sqrt (normSq (fun i => Wh j i)) * a + Real.sqrt (normSq (fun i => Wr j i)) * d →
            |σ z - σ (fusionPreAct Wh Wr bi y ry j)| ≤ c j * |z - fusionPreAct Wh Wr bi y ry j|) :
    let a := transportBudget L
      (fun i => ssdBudget b quant coll off i + K i * ∑ t ∈ range T, step i t) (e 0) depth
    let d := mixedCost S O D p η ω k u τ M q
    let rx := visibleDenseRetrieval R u ω (fun i => τ * vecDot q (k i)) v
    let ry := secantLowRankPagedRetrieval (S \ D) O p B A ω k v u τ q
    logitOutcome hV (lmLogits W bo (fusionHidden Wh Wr bi Wo σ x rx))
      (lmLogits W bo (fusionHidden Wh Wr bi Wo σ y ry)) (pairCost Wh Wr Wo W c a d) :=
  healed_paged_logits hV T depth X step e L (ssdBudget b quant coll off) K
    hstep hL hK hrec x y hx q hp ho hd hu ht hm hv he Wh Wr bi Wo W bo σ c hc hs

end

end Chord.V71
