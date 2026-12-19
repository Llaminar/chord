-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.Sub5PctCompressionOptimalityV73
import Chord.VocabCompressionOptimalityV73
import Chord.OneShotKLDBoundsQwen35V73
import Chord.UnifiedRepresentationAndSkillTransportV73

/-!
# Chord v8.0 Module #40 — Minimax Worst-Domain and Multi-Script Vocabulary Compression

First-principles ATG formalization of **minimax worst-domain and multi-script vocabulary
compression** (`Chord.V80.MinimaxVocab`), directly addressing cross-domain and multilingual
degradation under fixed parameter budgets (`≤ B`) by combining obstruction lower bounds, exact
four-arm vocabulary-versus-backbone isolation, sharp exponential-weights (`Hedge`) minimax
convergence, block-clustered multi-subspace Eckart–Young optimality, stratified cross-cluster
Bellman DP allocation, and axiom-free `Qwen3.5-0.8B` (`-20.03%`) design-capacity parameter ledgers.

## Theorem Index (`MV01`–`MV50`)

1. **Root-Cause Obstructions & Worst-Domain Criteria (`MV01`–`MV07`, `MV47`)**:
   - `MV01`–`MV04`: Worst-domain `sup'` dominance, zero-weight support invariance (`MV02`), strict
     positivity of the Fisher multiplier `phi x > 0` (`MV03`), and positive worst-domain KL lower
     bound `0 < phi (-R) * softmaxVar z u ≤ worst L` under `0 < n`, `diamLe u R`,
     `0 < softmaxVar z u`, and domain loss identification `L i = klSoftmax z (z + u)` (`MV04`).
   - `MV05`, `MV47`: Pooled-frequency exact-head starvation (`(∀ i ∈ H, q i = 0) ∧ ∑_{i ∈ Hᶜ} q i = 1`
     whenever `∀ i ∈ H, τ ≤ p i`, `∀ i, q i ≠ 0 → p i < τ`, and `∑ i, q i = 1`) and the exact
     closed-form script logit-suppression KL identity
     `klSoftmax z (z + u) = log (1 - m + m * exp (-a)) + m * a` for `0 < n` (`MV47`).
   - `MV06`–`MV07`: Exact ground-truth cross-entropy gap `nll r q - nll r p = divg r q - divg r p`
     for strictly positive normalized `prob p, prob q` (`MV06`, highlighting how excess NLL and
     teacher-student forward KL can move differently) and exact `< 5%` worst-domain perplexity
     equivalence `(∀ i, exp (x i) < 21 / 20) ↔ worst x < log (21 / 20)` (`MV07`).
2. **Exact Four-Arm Vocabulary-vs-Backbone Decomposition & Multi-Axis Attribution (`MV08`–`MV16`, `MV40`–`MV41`, `MV49`)**:
   - `MV08`–`MV10`, `MV40`: Exact fixed-hidden four-arm logit identity (`MV08`), exact four-arm
     scalar NLL interaction identity (`MV09`), bilinear operator-norm energy bound (`MV10`), and
     the full tied-embedding four-arm interaction identity accounting for input-swap hidden-state
     shift (`MV40`).
   - `MV11`–`MV15`: Exact three-source Fisher covariance Gram (`MV11`), whitened Euclidean seminorm
     `‖whiten z x‖ = sd z x` (`MV12`), Fisher Minkowski triangle (`MV13`) and reverse-triangle
     inequalities (`MV14`), and the two-sided vocab-dominance KL sandwich (`MV15`: under `0 < n`,
     `0 < R`, total-perturbation oscillation bound `diamLe (a + b + c) R`, and strict dominance
     `sd z b + sd z c < sd z a`, proves `0 < phi (-R) * (sd z a - sd z b - sd z c)^2 ≤ klSoftmax z (z + a + b + c) ≤ phi R * (sd z a + sd z b + sd z c)^2`).
   - `MV16`, `MV41`, `MV49`: Lossless nonnegative `tokenBregman` decomposition over any finite
     vocabulary partition (Unicode scripts, frequency deciles, or Cartesian refinements) for
     strictly positive normalized distributions `prob p, prob q` (`MV16`) and nonnegative
     context-weighted softmax sums (`MV41`, `0 < n`, `∀ t, 0 ≤ w t`), plus the surjective
     macro-script-mass vs within-script conditional KL chain rule for strictly positive normalized
     `prob p, prob q` (`MV49`, via `partitionKLChain`).
3. **Minimax Duality, Hoeffding Hedge (`M² / 8`) & Deterministic Certificates (`MV17`–`MV30`, `MV42`, `MV48`, `MV50`)**:
   - `MV17`–`MV19`: Simplex average upper bound (`MV17`), weak minimax duality (`MV18`, for
     nonnegative losses on nonempty `X`), and global minimax saddle-point sufficiency via
     complementary slackness (`MV19`).
   - `MV20`–`MV22`: Exact log-partition KL identity (`MV20`, `0 < n`), Popoviciu bounded-variance
     upper bound `softmaxVar z x ≤ A^2 / 4` (`MV21`, `0 < n`, `∀ i, 0 ≤ x i ∧ x i ≤ A`), and
     Hoeffding KL upper bound `klSoftmax z (z + x) ≤ A^2 / 8` via `Vocab.pathIntegral` (`MV22`,
     `0 < n`, `∀ i, 0 ≤ x i ∧ x i ≤ A`).
   - `MV23`–`MV29`: Exact cumulative Hedge score recursion (`MV23`), simplex invariance &
     multiplicative update (`MV24`), per-round potential step (`MV25`), finite-round Hedge regret
     (`MV26`), average bound (`MV27`), oracle dual lower bound (`MV28`), and the full non-asymptotic
     minimax convergence theorem `worst (mix T (L ∘ a)) ≤ (⨅ x, worst (L x)) + ε + log D / (η * T) + η * M^2 / 8`
     under `0 < η`, `0 < T`, uniformly bounded per-round losses `0 ≤ L (a t) i ≤ M`, and per-round
     `ε`-approximate weighted minimization oracles (`MV29`).
   - `MV30`, `MV42`, `MV48`, `MV50`: Explicit 2-domain counterexample (`MV50`) disproving the naive
     discrete iterate inequality `min_t worst (l t) ≤ worst (mix T l)`, paired with the exact
     valid deterministic best-iterate dual-gap certificate under `0 < T`, nonempty `X`, and
     per-round `ε`-approximate weighted minimization comparison
     `∀ t < T, ∀ x, bill (L ∘ a) η t ≤ pay (hedge (L ∘ a) η t) (L x) + ε` (`MV42`), conditional
     near-average certificate (`MV30`), and surrogate-to-true oracle error transfer (`MV48`).
4. **Multi-Subspace Separation, Block Weighted Eckart–Young, Stratified Bellman DP & Semi-Untied Trade-Off (`MV31`–`MV39`, `MV43`)**:
   - `MV31`–`MV34`, `MV39`: Exact pooled-vs-multi-subspace parameter gap
     `(C * n + d) * (C * k) = C * (n + d) * k + C * (C - 1) * n * k` forcing strict rank starvation
     `r < C * k` whenever `1 < C`, `0 < n`, `0 < k`, and `(C * n + d) * r ≤ C * (n + d) * k`
     (`MV31`), truncated singular-energy Frobenius floor (`MV32`), equal-budget worst-script lower
     bound `0 < ((C * k - r : ℕ) : ℝ) * s^2 / C ≤ worst err` under `1 < C`, `0 < n`, `0 < k`,
     `0 < s`, `(C * n + d) * r ≤ C * (n + d) * k`, a supplied rank-`r` spectral cutoff `S` at
     `τ ≥ 0`, `C * k` squared singular values of `A` bounded below by `s^2`, and
     `∑ i, err i = frobSqRect (A - U * B)` (`MV33`) vs exact zero error for local rank-`k` blocks
     (`MV34`), and an explicit identity-matrix constructive separation witness (`MV39`).
   - `MV35`–`MV38`, `MV43`: Independent block-clustered weighted Eckart–Young global `IsLeast`
     optimality (`MV35`), stratified cross-cluster discrete Bellman DP `IsLeast` optimality
     enforcing per-cluster exact-head floors `floor ≤ head` (`MV36`), exact tied-vs-semi-untied
     equal-budget rank exchange (`MV37`), worst-domain improvement equivalence (`MV38`), and
     separable additive exponential KL upper majorizer (`MV43`).
5. **Axiom-Free `Qwen3.5-0.8B` (`-20.03%`) Concrete Design-Capacity Ledgers (`MV44`–`MV46`)**:
   - `MV44`: Exact teacher (`752,393,024 = 498,113,344 core + 254,279,680 vocab`) and Candidate A
     (`601,726,784 = 484,744,000 core + 116,982,784 vocab`, `20.0249%..20.0250%` cut) arithmetic.
   - `MV45`–`MV46`: Six-cluster design-capacity configurations `M1` (tied stratified multi-subspace)
     and `M2` (semi-untied `16` output-residual rank per cluster, exact residual cost `3,547,136`):
     both match `116,918,784` vocab parameters (`601,662,784` total, `64,000` below Candidate A,
     `> 20.025%` cut) with `2,160` (`M1`) / `2,064` (`M2`) summed local tied ranks vs `385`
     (no-bias Candidate A cap) / `383` (bias-matched `M1` cap) uniform pooled rank (note that the
     stacked global tail matrix rank remains bounded by `d = 1024`, and the six cluster sizes
     `[104448, 28672, 57344, 24576, 20480, 12800]` are design capacities rather than measured
     tokenizer Unicode counts).

All analytic theorems are exact-real (`noncomputable` where over `ℝ`) conditional statements
verified at `trustLevel = 0` using only standard Lean axioms (`propext`, `Classical.choice`,
`Quot.sound`); `MV44`, `MV45`, and `MV46` depend on zero axioms (`decide`). Empirical Qwen
tokenizer partitions, GPU runtime execution, and `< 5%` / `< 1 pp` downstream benchmark outcomes
remain external verification obligations.
-/

namespace Chord.V80.MinimaxVocab
noncomputable section
open Finset Real Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V73 Vocab OneShotQwen35 UnifiedRep Sub5

variable {n d D : ℕ}

/-! ### Section 1: Root-Cause Obstructions, Worst-Domain Criteria & Excess-NLL Separation (`MV01`–`MV07`) -/

/-- Worst-domain (maximum) value `max_{i : Fin D} x i` over a nonempty finite domain index set. -/
def worst [NeZero D] (x : RVec D) : ℝ := univ.sup' univ_nonempty x

/-- MV01 — Every domain coordinate `x i` is bounded above by `worst x`. -/
theorem MV01 [NeZero D] (x : RVec D) (i : Fin D) : x i ≤ worst x :=
  le_sup' x (mem_univ i)

/-- MV02 — Zero-calibration-support invariance: any weighted sum `∑ i, w i * a i` is completely
insensitive to coordinates where `w i = 0`. -/
theorem MV02 (w a b : RVec n) (h : ∀ i, w i ≠ 0 → a i = b i) :
    ∑ i, w i * a i = ∑ i, w i * b i := by
  refine sum_congr rfl fun i _ => ?_
  by_cases e : w i = 0
  · simp [e]
  · rw [h i e]

/-- MV03 — Strict positivity of the exact finite-perturbation Fisher path multiplier `phi x` for
every `x : ℝ`. -/
theorem MV03 (x : ℝ) : 0 < phi x := by
  unfold phi
  refine intervalIntegral.integral_pos zero_lt_one ?_ ?_ ⟨0, ⟨le_rfl, zero_le_one⟩, ?_⟩
  · exact ((continuous_const.sub continuous_id).mul
      (continuous_exp.comp (continuous_id.mul continuous_const))).continuousOn
  · exact fun _ ht => mul_nonneg (sub_nonneg.mpr ht.2) (exp_pos _).le
  · simp

/-- MV04 — Strict positive worst-domain KL lower bound: if domain `i` incurs `klSoftmax z (z + u)`
with logit oscillation `diamLe u R` (`0 < n`) and strictly positive Fisher variance
`0 < softmaxVar z u`, then `0 < phi (-R) * softmaxVar z u ≤ worst L`. -/
theorem MV04 [NeZero D] (hn : 0 < n) (z u : RVec n) (R : ℝ) (hd : diamLe u R)
    (h : 0 < softmaxVar z u) (L : RVec D) (i : Fin D)
    (hi : L i = klSoftmax z (z + u)) :
    0 < phi (-R) * softmaxVar z u ∧ phi (-R) * softmaxVar z u ≤ worst L :=
  ⟨mul_pos (MV03 _) h, (sharpSandwich hn z u R hd).1.trans (hi ▸ MV01 L i)⟩

/-- MV05 — Pooled-frequency exact-head starvation: if every row in exact head `H` has pooled score
`p i ≥ τ` while every support token of domain distribution `q` (`∑ i, q i = 1`) has pooled score
`p i < τ`, then `H` captures zero probability mass of `q` and `100%` of `q`'s mass falls in `Hᶜ`. -/
theorem MV05 (p q : RVec n) (H : Finset (Fin n)) (τ : ℝ)
    (hi : ∀ i ∈ H, τ ≤ p i) (rare : ∀ i, q i ≠ 0 → p i < τ)
    (hs : ∑ i, q i = 1) :
    (∀ i ∈ H, q i = 0) ∧ ∑ i ∈ Hᶜ, q i = 1 := by
  have hz : ∀ i ∈ H, q i = 0 :=
    fun i h => by_contra fun e => (rare i e).not_ge (hi i h)
  exact ⟨hz, by simpa [sum_eq_zero hz, hs] using sum_add_sum_compl H q⟩

/-- Cross-entropy / negative log-likelihood `-∑ i, r i * log (p i)` of predictive distribution `p`
evaluated under reference vector `r`. -/
def nll (r p : RVec n) : ℝ := -∑ i, r i * log (p i)

/-- MV06 — Exact ground-truth excess-NLL decomposition: for strictly positive normalized predictive
distributions `prob p, prob q`, `nll r q - nll r p = divg r q - divg r p` (distinct in general from
teacher-to-student forward KL `divg p q`). -/
theorem MV06 (r p q : RVec n) (hp : prob p) (hq : prob q) :
    nll r q - nll r p = divg r q - divg r p := by
  unfold nll divg
  rw [neg_sub_neg, ← sum_sub_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun i _ => ?_
  by_cases h : r i = 0
  · simp [h]
  · rw [Real.log_div h (hq.1 i).ne', Real.log_div h (hp.1 i).ne']
    ring

/-- MV07 — Exact worst-domain `< 5%` perplexity equivalence: every domain satisfies
`exp (x i) < 21 / 20` iff `worst x < log (21 / 20)`. -/
theorem MV07 [NeZero D] (x : RVec D) :
    (∀ i, exp (x i) < 21 / 20) ↔ worst x < log (21 / 20) := by
  unfold worst
  rw [sup'_lt_iff]
  simp only [mem_univ, forall_const]
  apply forall_congr'
  intro i
  simpa only [show (1 : ℝ) + 5 / 100 = 21 / 20 by norm_num] using
    (nll_kl_decomposition x x x (x i)).2

/-! ### Section 2: Four-Arm Vocab-vs-Backbone Decomposition & Multi-Axis Attribution (`MV08`–`MV16`) -/

/-- MV08 — Exact fixed-hidden four-arm logit identity:
`F k - E h = (F h - E h) + (E k - E h) + (F - E)(k - h)` separating pure vocabulary compression,
pure backbone compression, and the bilinear interaction residual. -/
theorem MV08 (E F : Rect n d) (h k : RVec d) :
    F.mulVec k - E.mulVec h =
      (F.mulVec h - E.mulVec h) + (E.mulVec k - E.mulVec h) +
      (F - E).mulVec (k - h) := by
  rw [Matrix.sub_mulVec, Matrix.mulVec_sub, Matrix.mulVec_sub]
  abel

/-- MV09 — Exact four-arm scalar interaction accounting identity:
`e - a = (b - a) + (c - a) + ((e - b) - (c - a))` for any four arm losses `(TT, TS, ST, SS)`. -/
theorem MV09 (a b c e : ℝ) :
    e - a = (b - a) + (c - a) + ((e - b) - (c - a)) := by ring

/-- MV10 — Operator-norm upper bound on the bilinear vocab-backbone interaction residual
`‖(F - E)(k - h)‖ ≤ opNormRect (F - E) * ‖k - h‖`. -/
theorem MV10 (E F : Rect n d) (h k : Chord.V67.Vec d) :
    ‖(F - E).toEuclideanLin (k - h)‖ ≤ opNormRect (F - E) * ‖k - h‖ :=
  opNormRect_mulVec_le _ _

/-- MV11 — Exact signed three-source Fisher covariance Gram expansion for `a + b + c` (instantiating
`sourceGram` on `![a, b, c]`). -/
theorem MV11 (z a b c : RVec n) :
    softmaxVar z (a + b + c) =
      ∑ i : Fin 3, ∑ j : Fin 3, covar z (![a, b, c] i) (![a, b, c] j) := by
  rw [← sourceGram z ![a, b, c], Fin.sum_univ_three]
  rfl

/-- Softmax-whitened centered logit vector `i ↦ √(softmaxVec z i) * (x i - softmaxMean z x)` in
`EuclideanSpace ℝ (Fin n)`. -/
def whiten (z x : RVec n) : EuclideanSpace ℝ (Fin n) :=
  WithLp.toLp 2 fun i => √(softmaxVec z i) * (x i - softmaxMean z x)

/-- Fisher standard-deviation seminorm `√(softmaxVar z x)` of logit perturbation `x` at base logits
`z`. -/
def sd (z x : RVec n) : ℝ := √(softmaxVar z x)

/-- MV12 — Exact Euclidean-norm realization of the Fisher seminorm (`0 < n`):
`‖whiten z x‖ = sd z x`. -/
theorem MV12 (hn : 0 < n) (z x : RVec n) : ‖whiten z x‖ = sd z x := by
  rw [EuclideanSpace.norm_eq]
  unfold sd softmaxVar
  congr 1
  refine sum_congr rfl fun i _ => ?_
  change ‖√(softmaxVec z i) * (x i - softmaxMean z x)‖ ^ 2 = _
  rw [Real.norm_eq_abs, sq_abs, mul_pow, Real.sq_sqrt (softmaxVec_pos hn z i).le]

/-- MV13 — Fisher Minkowski triangle inequality (`0 < n`): `sd z (x + y) ≤ sd z x + sd z y`. -/
theorem MV13 (hn : 0 < n) (z x y : RVec n) :
    sd z (x + y) ≤ sd z x + sd z y := by
  have e : whiten z (x + y) = whiten z x + whiten z y := by
    ext i
    simp only [whiten, PiLp.add_apply, WithLp.ofLp_toLp, softmaxMean, Pi.add_apply,
      mul_add, sum_add_distrib]
    ring
  rw [← MV12 hn, ← MV12 hn, ← MV12 hn, e]
  exact norm_add_le _ _

/-- MV14 — Three-source Fisher reverse-triangle and triangle inequalities (`0 < n`):
`sd z a - sd z b - sd z c ≤ sd z (a + b + c) ≤ sd z a + sd z b + sd z c`. -/
theorem MV14 (hn : 0 < n) (z a b c : RVec n) :
    sd z a - sd z b - sd z c ≤ sd z (a + b + c) ∧
    sd z (a + b + c) ≤ sd z a + sd z b + sd z c := by
  have neg (x : RVec n) : sd z (-x) = sd z x := by
    simp only [sd, softmaxVar, softmaxMean, Pi.neg_apply, mul_neg, sum_neg_distrib,
      neg_sub_neg]
    congr 1
    exact sum_congr rfl fun i _ => by rw [sub_sq_comm]
  have h := MV13 hn z (a + b + c) (-c)
  have g := MV13 hn z (a + b) (-b)
  rw [add_neg_cancel_right, neg] at h g
  constructor
  · linarith
  · exact (MV13 hn z _ _).trans (add_le_add_left (MV13 hn z a b) _)

/-- MV15 — Two-sided vocabulary-dominance KL certificate (`0 < n`, `0 < R`): when vocabulary
perturbation `a` strictly exceeds backbone plus bilinear interaction `sd z b + sd z c < sd z a`
under oscillation `diamLe (a + b + c) R`, proves a strictly positive lower bound
`0 < phi (-R) * (sd z a - sd z b - sd z c)^2 ≤ klSoftmax z (z + a + b + c)` and upper bound
`phi R * (sd z a + sd z b + sd z c)^2`. -/
theorem MV15 (hn : 0 < n) (z a b c : RVec n) (R : ℝ) (hR : 0 < R)
    (hd : diamLe (a + b + c) R) (h : sd z b + sd z c < sd z a) :
    let u := a + b + c
    let g := sd z a - sd z b - sd z c
    0 < phi (-R) * g ^ 2 ∧ phi (-R) * g ^ 2 ≤ klSoftmax z (z + u) ∧
    klSoftmax z (z + u) ≤ phi R * (sd z a + sd z b + sd z c) ^ 2 := by
  intro u g
  have hg : 0 < g := by unfold g; linarith
  have hv : 0 ≤ softmaxVar z u :=
    sum_nonneg fun i _ => mul_nonneg (softmaxVec_pos hn z i).le (sq_nonneg _)
  have e : sd z u ^ 2 = softmaxVar z u := Real.sq_sqrt hv
  obtain ⟨l, r⟩ := MV14 hn z a b c
  obtain ⟨p, q⟩ := unifiedFisherCap hn z u R hR hd
  refine ⟨mul_pos (MV03 _) (pow_pos hg _), le_trans ?_ p, (le_min_iff.mp q).1.trans ?_⟩
  · rw [← e]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hg.le l _) (MV03 _).le
  · rw [← e]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (sqrt_nonneg _) r _) (MV03 _).le

/-- MV16 — Lossless nonnegative `tokenBregman` decomposition over any finite vocabulary classifier
`f : Fin n → G` (e.g., Unicode script, frequency decile, or script × frequency refinement) for
strictly positive normalized distributions `prob p, prob q`. -/
theorem MV16 {G : Type} [Fintype G] [DecidableEq G] (f : Fin n → G)
    (p q : RVec n) (hp : prob p) (hq : prob q) :
    divg p q = ∑ j, ∑ i with f i = j, tokenBregman p q i ∧
    ∀ j, 0 ≤ ∑ i with f i = j, tokenBregman p q i := by
  have h := kl_class_partition_nonneg p q hp.1 hq.1 hp.2 hq.2 univ
  rw [sum_fiberwise]
  exact ⟨by simpa [divg] using h.2.2.2.symm, fun _ => sum_nonneg fun i _ => h.1 i⟩

/-! ### Section 3: Minimax Duality, Sharp Hoeffding Hedge (`M² / 8`) & Certificates (`MV17`–`MV30`) -/

section Game
variable {X : Type} [NeZero D]

/-- Probability simplex predicate on `RVec D`: nonnegative coordinates summing to `1`. -/
def simplex (w : RVec D) : Prop := (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1

/-- Weighted multi-domain objective `∑ i, w i * x i`. -/
def pay (w x : RVec D) : ℝ := ∑ i, w i * x i

/-- MV17 — Every simplex-weighted domain average is bounded above by `worst x`. -/
theorem MV17 (w x : RVec D) (hw : simplex w) : pay w x ≤ worst x := by
  calc
    _ ≤ ∑ i, w i * worst x :=
      sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (MV01 x i) (hw.1 i)
    _ = _ := by rw [← sum_mul, hw.2, one_mul]

/-- MV18 — Weak minimax duality: for any nonnegative domain loss family `L : X → RVec D` on a
nonempty feasible set `X` and any simplex weighting `w`, the weighted infimum is a valid lower
bound on the global minimax optimum `(⨅ x, pay w (L x)) ≤ ⨅ x, worst (L x)`. -/
theorem MV18 [Nonempty X] (L : X → RVec D) (h : ∀ x i, 0 ≤ L x i)
    (w : RVec D) (hw : simplex w) :
    (⨅ x, pay w (L x)) ≤ ⨅ x, worst (L x) := by
  have hb : BddBelow (Set.range fun x => pay w (L x)) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨x, rfl⟩
    exact sum_nonneg fun i _ => mul_nonneg (hw.1 i) (h x i)
  exact le_ciInf fun x => (ciInf_le hb x).trans (MV17 w (L x) hw)

/-- MV19 — Global minimax saddle-point sufficiency: if `(a, w)` minimizes `pay w (L ·)` over `X`
with `simplex w` and complementary slackness `∀ i, 0 < w i → L a i = worst (L a)`, then `a` is
globally minimax optimal (`∀ x, worst (L a) ≤ worst (L x)`). -/
theorem MV19 (L : X → RVec D) (w : RVec D) (hw : simplex w) (a : X)
    (opt : ∀ x, pay w (L a) ≤ pay w (L x))
    (slack : ∀ i, 0 < w i → L a i = worst (L a)) :
    ∀ x, worst (L a) ≤ worst (L x) := by
  have he : pay w (L a) = worst (L a) := by
    unfold pay
    rw [MV02 w (L a) (fun _ => worst (L a))
      (fun i hi => slack i (lt_of_le_of_ne (hw.1 i) (Ne.symm hi))),
      ← sum_mul, hw.2, one_mul]
  exact fun x => he.ge.trans ((opt x).trans (MV17 w (L x) hw))

end Game

/-- Log-sum-exp partition potential `log (∑ i, exp (z i))`. -/
def pot (z : RVec n) : ℝ := log (∑ i, exp (z i))

/-- MV20 — Exact log-partition Bregman identity for softmax KL (`0 < n`):
`klSoftmax z (z + u) = pot (z + u) - pot z - pay (softmaxVec z) u`. -/
theorem MV20 (hn : 0 < n) (z u : RVec n) :
    klSoftmax z (z + u) = pot (z + u) - pot z - pay (softmaxVec z) u := by
  have e (x : RVec n) (i : Fin n) :
      log (softmaxVec x i) = x i - pot x := by
    unfold softmaxVec pot
    rw [Real.log_div (exp_pos _).ne' (sum_exp_pos hn x).ne', Real.log_exp]
  have h (i : Fin n) :
      log (softmaxVec z i / softmaxVec (z + u) i) = pot (z + u) - pot z - u i := by
    rw [Real.log_div (softmaxVec_pos hn _ _).ne' (softmaxVec_pos hn _ _).ne',
      e, e, Pi.add_apply]
    ring
  unfold klSoftmax pay
  simp only [h, mul_sub, sum_sub_distrib, ← sum_mul, sum_softmaxVec_eq_one hn, one_mul]

/-- MV21 — Popoviciu bounded-variance upper bound (`0 < n`): if `0 ≤ x i ≤ A` for all `i`,
then `softmaxVar z x ≤ A ^ 2 / 4`. -/
theorem MV21 (hn : 0 < n) (z x : RVec n) (A : ℝ)
    (hx : ∀ i, 0 ≤ x i ∧ x i ≤ A) : softmaxVar z x ≤ A ^ 2 / 4 := by
  have h := energy (softmaxVec z) x (softmaxMean z x)
    (by rw [sum_softmaxVec_eq_one hn, one_mul]; rfl)
  rw [sum_softmaxVec_eq_one hn, one_mul] at h
  have e : ∑ i, softmaxVec z i * x i ^ 2 ≤ softmaxMean z x * A := by
    unfold softmaxMean
    rw [sum_mul]
    refine sum_le_sum fun i _ => ?_
    rw [mul_assoc, sq]
    exact mul_le_mul_of_nonneg_left
      (mul_le_mul_of_nonneg_left (hx i).2 (hx i).1) (softmaxVec_pos hn z i).le
  unfold softmaxVar
  linarith [sq_nonneg (softmaxMean z x - A / 2)]

/-- MV22 — Hoeffding KL upper bound (`0 < n`) via `Vocab.pathIntegral`: if `0 ≤ x i ≤ A` for
all `i`, then `klSoftmax z (z + x) ≤ A ^ 2 / 8`. -/
theorem MV22 (hn : 0 < n) (z x : RVec n) (A : ℝ)
    (hx : ∀ i, 0 ≤ x i ∧ x i ≤ A) : klSoftmax z (z + x) ≤ A ^ 2 / 8 := by
  rw [pathIntegral hn]
  have hp (i : Fin n) : Continuous (fun t : ℝ => softmaxVec (z + t • x) i) := by
    unfold softmaxVec
    apply Continuous.div
    · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      fun_prop
    · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      fun_prop
    · exact fun t => (sum_exp_pos hn (z + t • x)).ne'
  have hv : Continuous (fun t : ℝ => softmaxVar (z + t • x) x) :=
    continuous_finsetSum _ fun i _ => (hp i).mul
      ((continuous_const.sub (continuous_finsetSum _ fun j _ =>
        (hp j).mul continuous_const)).pow 2)
  have hc : Continuous (fun t : ℝ => (1 - t) * (A ^ 2 / 4)) := by fun_prop
  have hd (t : ℝ) : HasDerivAt (fun y : ℝ => (y - y ^ 2 / 2) * (A ^ 2 / 4))
      ((1 - t) * (A ^ 2 / 4)) t := by
    convert ((hasDerivAt_id' t).sub ((hasDerivAt_pow 2 t).div_const 2)).mul_const
      (A ^ 2 / 4) using 1
    ring
  apply le_trans (intervalIntegral.integral_mono_on zero_le_one
    (((continuous_const.sub continuous_id).mul hv).intervalIntegrable 0 1)
    (hc.intervalIntegrable 0 1)
    (fun t ht => mul_le_mul_of_nonneg_left (MV21 hn _ x A hx) (sub_nonneg.mpr ht.2)))
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hd t)
    (hc.intervalIntegrable 0 1)]
  exact le_of_eq (by ring)

section Hedge
variable [NeZero D] {X : Type}

/-- Cumulative scaled domain loss score `i ↦ η * ∑_{s < t} l s i` after `t` Hedge rounds. -/
def score (l : ℕ → RVec D) (η : ℝ) (t : ℕ) : RVec D :=
  fun i => η * ∑ s ∈ range t, l s i

/-- Exponentiated-Gradient / Hedge domain weight distribution `softmaxVec (score l η t)` at round
`t`. -/
def hedge (l : ℕ → RVec D) (η : ℝ) (t : ℕ) : RVec D := softmaxVec (score l η t)

omit [NeZero D] in
/-- MV23 — Exact one-step additive recursion for cumulative Hedge scores:
`score l η (t + 1) = score l η t + η • l t`. -/
theorem MV23 (l : ℕ → RVec D) (η : ℝ) (t : ℕ) :
    score l η (t + 1) = score l η t + η • l t := by
  funext i
  simp [score, sum_range_succ, mul_add]

/-- MV24 — Exact Hedge initialization, simplex preservation, and multiplicative-weights update:
`hedge l η 0 i = 1 / D`, `simplex (hedge l η t)`, and
`hedge l η (t + 1) i = hedge l η t i * exp (η * l t i) / ∑ j, hedge l η t j * exp (η * l t j)`. -/
theorem MV24 (l : ℕ → RVec D) (η : ℝ) (t : ℕ) (i : Fin D) :
    hedge l η 0 i = 1 / D ∧ simplex (hedge l η t) ∧
    hedge l η (t + 1) i = hedge l η t i * exp (η * l t i) /
      ∑ j, hedge l η t j * exp (η * l t j) := by
  have hn := NeZero.pos D
  refine ⟨by simp [hedge, score, softmaxVec],
    ⟨fun j => (softmaxVec_pos hn _ j).le, sum_softmaxVec_eq_one hn _⟩, ?_⟩
  have e (j : Fin D) : hedge l η t j * exp (η * l t j) =
      exp (score l η (t + 1) j) / ∑ k, exp (score l η t k) := by
    simp only [hedge, softmaxVec, MV23, Pi.add_apply, Pi.smul_apply, smul_eq_mul, exp_add]
    ring
  simp only [e, ← sum_div]
  rw [div_div_div_cancel_right₀ (sum_exp_pos hn (score l η t)).ne']
  rfl

/-- MV25 — Sharp one-round Hedge log-partition potential step (`0 < η`, `0 ≤ l t i ≤ M`):
`pot (score l η (t + 1)) - pot (score l η t) ≤ η * pay (hedge l η t) (l t) + (η * M) ^ 2 / 8`. -/
theorem MV25 (l : ℕ → RVec D) (η M : ℝ) (hη : 0 < η) (t : ℕ)
    (hl : ∀ i, 0 ≤ l t i ∧ l t i ≤ M) :
    pot (score l η (t + 1)) - pot (score l η t) ≤
      η * pay (hedge l η t) (l t) + (η * M) ^ 2 / 8 := by
  have h := MV22 (NeZero.pos D) (score l η t) (η • l t) (η * M)
    (fun i => ⟨mul_nonneg hη.le (hl i).1, mul_le_mul_of_nonneg_left (hl i).2 hη.le⟩)
  rw [MV20 (NeZero.pos D), ← MV23] at h
  have e : pay (softmaxVec (score l η t)) (η • l t) = η * pay (hedge l η t) (l t) := by
    unfold pay hedge
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  rw [e] at h
  linarith

/-- Uniform finite-horizon time average `(∑ t ∈ range T, x t) / T`. -/
def avg (T : ℕ) (x : ℕ → ℝ) : ℝ := (∑ t ∈ range T, x t) / T

/-- Per-domain time-averaged loss vector `i ↦ avg T (fun t => l t i)` across `T` rounds. -/
def mix (T : ℕ) (l : ℕ → RVec D) : RVec D := fun i => avg T fun t => l t i

/-- Round-`t` Hedge-weighted scalar objective `pay (hedge l η t) (l t)`. -/
def bill (l : ℕ → RVec D) (η : ℝ) (t : ℕ) : ℝ := pay (hedge l η t) (l t)

/-- MV26 — Finite-round sharp Hedge regret bound (`0 < η`, `0 < T`, `0 ≤ l t i ≤ M`):
`worst (mix T l) ≤ avg T (bill l η) + log D / (η * T) + η * M ^ 2 / 8`. -/
theorem MV26 (l : ℕ → RVec D) (η M : ℝ) (hη : 0 < η) (T : ℕ) (hT : 0 < T)
    (hl : ∀ t < T, ∀ i, 0 ≤ l t i ∧ l t i ≤ M) :
    worst (mix T l) ≤ avg T (bill l η) + log D / (η * T) + η * M ^ 2 / 8 := by
  have ht : 0 < (T : ℝ) := by exact_mod_cast hT
  have h := sum_le_sum (s := range T)
    (fun t h => MV25 l η M hη t (hl t (mem_range.mp h)))
  rw [sum_range_sub (fun t => pot (score l η t)), sum_add_distrib, ← mul_sum,
    sum_const, card_range, nsmul_eq_mul, show pot (score l η 0) = log D by
      simp [pot, score]] at h
  apply (sup'_le_iff _ _).mpr
  intro i _
  have a : score l η T i ≤ pot (score l η T) := by
    have b := Real.log_le_log (exp_pos (score l η T i))
      (single_le_sum (f := fun j => exp (score l η T j))
        (fun j _ => (exp_pos _).le) (mem_univ i))
    rwa [Real.log_exp] at b
  have b := le_trans (sub_le_sub a (le_refl (log D))) h
  unfold mix avg bill
  unfold score at b
  field_simp
  linarith

/-- MV27 — Uniform upper-bound preservation under finite-horizon averaging (`0 < T`). -/
theorem MV27 (T : ℕ) (hT : 0 < T) (f : ℕ → ℝ) (b : ℝ)
    (h : ∀ t < T, f t ≤ b) : avg T f ≤ b := by
  apply (div_le_iff₀ (show 0 < (T : ℝ) by exact_mod_cast hT)).mpr
  simpa [mul_comm] using sum_le_card_nsmul (range T) f b (fun i hi => h i (mem_range.mp hi))

/-- MV28 — Oracle dual lower bound (`Nonempty X`, `0 < T`): if the supplied loss sequence `l`
satisfies the per-round comparison inequality `∀ t < T, ∀ x, bill l η t ≤ pay (hedge l η t) (L x) + ε`
against every feasible comparator `x : X`, then `avg T (bill l η) - ε ≤ ⨅ x, worst (L x)` (note
that `l` is not required to arise from realized iterates in `X`). -/
theorem MV28 [Nonempty X] (L : X → RVec D) (l : ℕ → RVec D) (η ε : ℝ)
    (T : ℕ) (hT : 0 < T)
    (ho : ∀ t < T, ∀ x, bill l η t ≤ pay (hedge l η t) (L x) + ε) :
    avg T (bill l η) - ε ≤ ⨅ x, worst (L x) := by
  refine le_ciInf fun x => sub_le_iff_le_add.mpr (MV27 T hT _ _ fun t ht => ?_)
  exact (ho t ht x).trans (add_le_add_left (MV17 _ _ (MV24 l η t 0).2.1) _)

/-- MV29 — Exact finite-round Hedge minimax convergence rate (`0 < η`, `0 < T`, `0 ≤ L (a t) i ≤ M`):
under per-round `ε`-approximate weighted minimization oracles, the time-averaged per-domain loss
satisfies `worst (mix T (L ∘ a)) ≤ (⨅ x, worst (L x)) + ε + log D / (η * T) + η * M ^ 2 / 8`. -/
theorem MV29 [Nonempty X] (L : X → RVec D) (a : ℕ → X)
    (η M ε : ℝ) (hη : 0 < η) (T : ℕ) (hT : 0 < T)
    (hl : ∀ t < T, ∀ i, 0 ≤ L (a t) i ∧ L (a t) i ≤ M)
    (ho : ∀ t < T, ∀ x, bill (L ∘ a) η t ≤ pay (hedge (L ∘ a) η t) (L x) + ε) :
    worst (mix T (L ∘ a)) ≤
      (⨅ x, worst (L x)) + ε + log D / (η * T) + η * M ^ 2 / 8 := by
  exact (MV26 (L ∘ a) η M hη T hT hl).trans
    (add_le_add_left (add_le_add_left (sub_le_iff_le_add.mp
      (MV28 L (L ∘ a) η ε T hT ho)) _) _)

/-- MV30 — Conditional deterministic dual-gap bound (`0 < η`, `0 < T`, uniformly bounded losses
`∀ t < T, ∀ i, 0 ≤ l t i ∧ l t i ≤ M`): for any comparison index `j : ℕ` satisfying
`∀ t < T, worst (l j) ≤ worst (l t)` (not restricted to `j < T`) and any real `δ` witnessing a
round `t < T` with one-sided coordinatewise bound `∀ i, l t i ≤ mix T l i + δ`, proves
`worst (l j) - avg T (bill l η) ≤ log D / (η * T) + η * M ^ 2 / 8 + δ`. -/
theorem MV30 (l : ℕ → RVec D) (η M : ℝ) (hη : 0 < η) (T : ℕ) (hT : 0 < T)
    (hl : ∀ t < T, ∀ i, 0 ≤ l t i ∧ l t i ≤ M)
    (j : ℕ) (best : ∀ t < T, worst (l j) ≤ worst (l t))
    (δ : ℝ) (near : ∃ t < T, ∀ i, l t i ≤ mix T l i + δ) :
    worst (l j) - avg T (bill l η) ≤ log D / (η * T) + η * M ^ 2 / 8 + δ := by
  obtain ⟨t, ht, h⟩ := near
  have e : worst (l t) ≤ worst (mix T l) + δ :=
    (sup'_le_iff _ _).mpr fun i _ => (h i).trans (add_le_add_left (MV01 _ i) _)
  linarith [best t ht, MV26 l η M hη T hT hl]

end Hedge

/-! ### Section 4: Multi-Subspace Separation, Block Weighted Eckart–Young & Stratified Bellman DP (`MV31`–`MV39`) -/

variable {C k r : ℕ}

/-- Tied parameter cost `h * d + (t + d) * r` of a vocabulary block with `h` exact rows of width
`d` and `t` tail rows factored at rank `r`. -/
def cost (h t d r : ℕ) : ℕ := h * d + (t + d) * r

/-- MV31 — Exact pooled-vs-multi-subspace parameter gap and equal-budget rank starvation: for
`1 < C`, `0 < n`, `0 < k`, a pooled shared basis of rank `C * k` costs exactly `C * (C - 1) * n * k`
more parameters than `C` independent local rank-`k` blocks, so any pooled rank `r` fitting within
`C * (n + d) * k` satisfies strictly `r < C * k`. -/
theorem MV31 (hc : 1 < C) (hn : 0 < n) (hk : 0 < k)
    (hb : (C * n + d) * r ≤ C * (n + d) * k) :
    (C * n + d) * (C * k) = C * (n + d) * k + C * (C - 1) * n * k ∧ r < C * k := by
  have e : (C * n + d) * (C * k) = C * (n + d) * k + C * (C - 1) * n * k := by
    obtain ⟨a, ha⟩ := Nat.exists_eq_succ_of_ne_zero (show C ≠ 0 by omega)
    rw [ha, Nat.succ_sub_one, Nat.succ_eq_add_one]
    ring
  refine ⟨e, ?_⟩
  have h : 0 < C * (C - 1) * n * k := by
    have : 0 < C - 1 := by omega
    positivity
  by_contra! g
  have := Nat.mul_le_mul_left (C * n + d) g
  omega

/-- MV32 — Shared-rank truncated singular-energy Frobenius lower bound: if `A` has a set `K` of
squared singular values satisfying `∀ i ∈ K, s ^ 2 ≤ svdSingVal A i ^ 2` (equivalently
`|s| ≤ svdSingVal A i`, as `s : ℝ` is unrestricted) and `Y.rank ≤ S.card` where `S` separates
squared singular values at threshold `τ ≥ 0`, then
`((K.card - S.card : ℕ) : ℝ) * s ^ 2 ≤ ∑ i ∈ Sᶜ, svdSingVal A i ^ 2 ≤ frobSqRect (A - Y)`
(truncated natural subtraction `K.card - S.card` is strictly positive whenever `S.card < K.card`, as
instantiated in `MV33`). -/
theorem MV32 (A Y : Rect n d) (S K : Finset (Fin d)) (τ s : ℝ)
    (ht : 0 ≤ τ) (hi : ∀ i ∈ S, τ ≤ svdSingVal A i ^ 2)
    (ho : ∀ i ∉ S, svdSingVal A i ^ 2 ≤ τ) (hr : Y.rank ≤ S.card)
    (hs : ∀ i ∈ K, s ^ 2 ≤ svdSingVal A i ^ 2) :
    ((K.card - S.card : ℕ) : ℝ) * s ^ 2 ≤ ∑ i ∈ Sᶜ, svdSingVal A i ^ 2 ∧
    ∑ i ∈ Sᶜ, svdSingVal A i ^ 2 ≤ frobSqRect (A - Y) := by
  refine ⟨?_, frobLower A Y S τ ht hi ho hr⟩
  have h : K.card - S.card ≤ (K \ S).card := by
    rw [card_sdiff]
    exact Nat.sub_le_sub_left (card_le_card inter_subset_left) _
  calc
    _ ≤ ((K \ S).card : ℝ) * s ^ 2 :=
      mul_le_mul_of_nonneg_right (by exact_mod_cast h) (sq_nonneg _)
    _ = ∑ _i ∈ K \ S, s ^ 2 := by rw [sum_const, nsmul_eq_mul]
    _ ≤ ∑ i ∈ K \ S, svdSingVal A i ^ 2 :=
      sum_le_sum fun i h => hs i (mem_sdiff.mp h).1
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg
      (fun _ h => mem_compl.mpr (mem_sdiff.mp h).2) (fun _ _ _ => sq_nonneg _)

/-- MV33 — Equal-budget worst-script spectral lower bound for pooled single-subspace compression:
under `1 < C`, `0 < n`, `0 < k`, `0 < s`, equal budget `(C * n + d) * r ≤ C * (n + d) * k`, a
supplied rank-`r` spectral cutoff set `S` (`S.card = r`) separating squared singular values of `A`
at threshold `τ ≥ 0`, and a set `K` (`K.card = C * k`) with `∀ i ∈ K, s ^ 2 ≤ svdSingVal A i ^ 2`,
any pooled rank-`r` factorization `U * B` and vector `err` satisfying
`∑ i, err i = frobSqRect (A - U * B)` incurs strictly positive worst-script error
`0 < ((C * k - r : ℕ) : ℝ) * s ^ 2 / C ≤ worst err`. -/
theorem MV33 [NeZero C] (hc : 1 < C) (hn : 0 < n) (hk : 0 < k)
    (hb : (C * n + d) * r ≤ C * (n + d) * k)
    (A : Rect (C * n) d) (U : Rect (C * n) r) (B : Rect r d)
    (S K : Finset (Fin d)) (hS : S.card = r) (hK : K.card = C * k)
    (τ s : ℝ) (ht : 0 ≤ τ) (hp : 0 < s)
    (hi : ∀ i ∈ S, τ ≤ svdSingVal A i ^ 2)
    (ho : ∀ i ∉ S, svdSingVal A i ^ 2 ≤ τ)
    (hs : ∀ i ∈ K, s ^ 2 ≤ svdSingVal A i ^ 2)
    (err : RVec C) (he : ∑ i, err i = frobSqRect (A - U * B)) :
    0 < ((C * k - r : ℕ) : ℝ) * s ^ 2 / C ∧
    ((C * k - r : ℕ) : ℝ) * s ^ 2 / C ≤ worst err := by
  have hr : (U * B).rank ≤ S.card := by
    rw [hS]
    exact (Matrix.rank_mul_le_left U B).trans (by simpa using Matrix.rank_le_card_width U)
  obtain ⟨a, b⟩ := MV32 A (U * B) S K τ s ht hi ho hr hs
  rw [hK, hS] at a
  have hd := Nat.sub_pos_of_lt (MV31 hc hn hk hb).2
  have hC : 0 < (C : ℝ) := by positivity
  refine ⟨by positivity, (div_le_iff₀ hC).mpr ((a.trans b).trans ?_)⟩
  rw [← he]
  simpa [mul_comm] using sum_le_card_nsmul univ err (worst err) (fun i _ => MV01 err i)

/-- MV34 — Exact zero worst-script error when each script block `A i` lies in its own local
rank-`k` subspace `U i * B i`. -/
theorem MV34 [NeZero C] (U : Fin C → Rect n k) (B : Fin C → Rect k d)
    (A : Fin C → Rect n d) (h : ∀ i, A i = U i * B i) :
    worst (fun i => frobSqRect (A i - U i * B i)) = 0 := by
  simp [h, frobSqRect, frobInner, worst]

/-- MV35 — Independent block-clustered weighted Eckart–Young global `IsLeast` optimality: given
left/right cluster weights `(L i, R i)` with explicit right/left inverse factors `(I i, J i)`
satisfying `∀ i, L i * I i = 1` and `∀ i, J i * R i = 1`, nonnegative spectral thresholds
`τ i ≥ 0`, and index sets `S i` separating the squared singular values of `L i * E i * R i` at
threshold `τ i` (`j ∈ S i → τ i ≤ σ_j^2` and `j ∉ S i → σ_j^2 ≤ τ i`), the cluster-wise truncated
SVD `X i = I i * svdTruncateSet (L i * E i * R i) (S i) * J i` globally minimizes
`∑ i, frobSqRect (L i * (E i - Y i) * R i)` over all families `Y` satisfying
`∀ i, (Y i).rank ≤ (S i).card`. -/
theorem MV35 (m : Fin C → ℕ) (E : (i : Fin C) → Rect (m i) d)
    (L I : (i : Fin C) → Rect (m i) (m i)) (R J : Fin C → Rect d d)
    (S : Fin C → Finset (Fin d)) (τ : RVec C)
    (hl : ∀ i, L i * I i = 1) (hr : ∀ i, J i * R i = 1) (ht : ∀ i, 0 ≤ τ i)
    (hi : ∀ i j, j ∈ S i → τ i ≤ svdSingVal (L i * E i * R i) j ^ 2)
    (ho : ∀ i j, j ∉ S i → svdSingVal (L i * E i * R i) j ^ 2 ≤ τ i) :
    let X := fun i => I i * svdTruncateSet (L i * E i * R i) (S i) * J i
    let f := fun Y : (i : Fin C) → Rect (m i) d =>
      ∑ i, frobSqRect (L i * (E i - Y i) * R i)
    IsLeast {v | ∃ Y, (∀ i, (Y i).rank ≤ (S i).card) ∧ v = f Y} (f X) := by
  intro X f
  have h (i : Fin C) := weightedEY (E i) (L i) (I i) (R i) (J i) (hl i) (hr i)
    (S i) (τ i) (ht i) (hi i) (ho i)
  refine ⟨⟨X, fun i => (h i).1, rfl⟩, ?_⟩
  rintro _ ⟨Y, hY, rfl⟩
  exact sum_le_sum fun i _ => (h i).2.2.2 ⟨Y i, hY i, rfl⟩

/-- Stratified candidate option row for one vocabulary cluster enforcing a minimum protected
exact-head count `floor ≤ head` directly at the type level. -/
structure OptionRow (floor : ℕ) where
  /-- Exact full-width head row count selected in this cluster. -/
  head : ℕ
  /-- Compressed low-rank tail row count in this cluster. -/
  tail : ℕ
  /-- Local tail subspace rank allocated to this cluster. -/
  rank : ℕ
  /-- Additional cluster parameters (e.g., tail output bias or semi-untied residual factors). -/
  extra : ℕ
  /-- Proof that this candidate satisfies the cluster's protected exact-head floor. -/
  floorOk : floor ≤ head

/-- Total parameter price of a stratified cluster option row at hidden width `width`. -/
def priceRow {h : ℕ} (width : ℕ) (x : OptionRow h) : ℕ :=
  cost x.head x.tail width x.rank + x.extra

/-- MV36 — Stratified cross-cluster discrete Bellman DP global `IsLeast` optimality: for any fixed
domain weights `w : RVec D`, per-cluster exact-head floors `h : ℕ → ℕ`, and integer parameter
budget `B`, any policy `a` certified by Bellman table `P` globally minimizes the weighted cluster
surrogate `loss (fun i x => pay w (ℓ i x)) a N` over all budget-feasible stratified choices
(instantiating `Vocab.jointBellman`). -/
theorem MV36 (h : ℕ → ℕ) (w : RVec D) (N B width : ℕ)
    (A : (i : ℕ) → Type) (row : ∀ i, A i → OptionRow (h i))
    (ℓ : ∀ i, A i → RVec D) (P : ℕ → ℕ → ℝ) (a : ∀ i, A i) :
    let m := fun i x => priceRow width (row i x)
    let f := fun i x => pay w (ℓ i x)
    spend m a N ≤ B →
    (∀ i < N, ∀ b j, b + m i j ≤ B → P (i + 1) (b + m i j) ≤ P i b + f i j) →
    (∀ i < N, P (i + 1) (spend m a (i + 1)) = P i (spend m a i) + f i (a i)) →
    (∀ b ≤ B, P N (spend m a N) ≤ P N b) →
    IsLeast (attainable m f N B) (loss f a N) := by
  intro m f
  exact jointBellman m f N B P a

/-- MV37 — Exact equal-budget rank-exchange identity: trading `u` local tied rank dimensions for
`u` independent output-residual rank dimensions in a cluster of `t` tail rows and width `d`
preserves total parameter cost identically (`cost h t d (r + u) = cost h t d r + (t + d) * u`). -/
theorem MV37 (h t u : ℕ) : cost h t d (r + u) = cost h t d r + (t + d) * u := by
  unfold cost
  ring

/-- MV38 — Exact worst-domain semi-untied improvement equivalence: semi-untied achieves a strictly
larger worst-domain reduction over `base` iff `worst semi < worst tied`. -/
theorem MV38 [NeZero D] (base tied semi : RVec D) :
    worst base - worst tied < worst base - worst semi ↔ worst semi < worst tied := by
  constructor <;> intro h <;> linarith

/-- MV39 — Explicit identity-matrix equal-budget separation witness: for `1 < C`, `0 < k`, and
any pooled rank `r` fitting within the `C`-block budget `(C * k + C * k) * r ≤ C * (k + C * k) * k`,
every pooled rank-`r` approximation to the `(C * k) × (C * k)` identity incurs strictly positive
squared Frobenius error `0 < (C * k : ℝ) - r ≤ frobSqRect (1 - U * B)`, while every local rank-`k`
block `A : Rect k (C * k)` is recovered with exact `0` error. -/
theorem MV39 (hc : 1 < C) (hk : 0 < k)
    (hb : (C * k + C * k) * r ≤ C * (k + C * k) * k)
    (U : Rect (C * k) r) (B : Rect r (C * k)) :
    0 < ((C * k : ℕ) : ℝ) - r ∧
    ((C * k : ℕ) : ℝ) - r ≤ frobSqRect (1 - U * B) ∧
    ∀ A : Rect k (C * k), frobSqRect (A - (1 : Rect k k) * A) = 0 := by
  have hr := (MV31 hc hk hk hb).2
  have hy : (U * B).rank ≤ r :=
    (Matrix.rank_mul_le_left U B).trans (by simpa using Matrix.rank_le_card_width U)
  exact ⟨sub_pos.mpr (by exact_mod_cast hr), rank_identity_frob_lower hy hr.le,
    fun A => by simp [frobSqRect, frobInner]⟩

/-! ### Section 5: Tied-Swap Interaction, Context Attribution, Best-Iterate Gap, Axiom-Free Qwen Ledgers & Bridges (`MV40`–`MV50`) -/

/-- MV40 — Exact full tied-embedding four-arm logit interaction identity: when input and output
embeddings are tied (`E` vs `F`), swapping the vocabulary shifts hidden states from `(a, c)` to
`(b, e)` and the exact interaction decomposes into the fixed-hidden bilinear term `(F - E)(c - a)`
plus the induced hidden-state difference-of-differences `F ((e - b) - (c - a))`. -/
theorem MV40 (E F : Rect n d) (a b c e : RVec d) :
    (F.mulVec e - F.mulVec b) - (E.mulVec c - E.mulVec a) =
    (F - E).mulVec (c - a) + F.mulVec ((e - b) - (c - a)) := by
  rw [Matrix.sub_mulVec, Matrix.mulVec_sub F (e - b), Matrix.mulVec_sub,
    Matrix.mulVec_sub, Matrix.mulVec_sub]
  abel

open scoped Classical in
/-- MV41 — Context-weighted lossless multi-axis KL attribution (`0 < n`, `∀ t, 0 ≤ w t`): over any
finite vocabulary partition `f : Fin n → G`, the context-weighted KL equals the sum of nonnegative
per-slice `tokenBregman` contributions across all contexts. -/
theorem MV41 (hn : 0 < n) {G : Type} [Fintype G]
    (f : Fin n → G) (w : RVec d) (hw : ∀ t, 0 ≤ w t) (Z S : Rect d n) :
    let b := fun j t => ∑ i with f i = j,
      tokenBregman (softmaxVec (Z t)) (softmaxVec (S t)) i
    (∑ t, w t * klSoftmax (Z t) (S t)) = ∑ j, ∑ t, w t * b j t ∧
      ∀ j, 0 ≤ ∑ t, w t * b j t := by
  intro b
  have h (t : Fin d) := MV16 f (softmaxVec (Z t)) (softmaxVec (S t))
    ⟨softmaxVec_pos hn _, sum_softmaxVec_eq_one hn _⟩
    ⟨softmaxVec_pos hn _, sum_softmaxVec_eq_one hn _⟩
  constructor
  · rw [sum_comm (s := univ) (t := univ) (f := fun j t => w t * b j t)]
    exact sum_congr rfl fun t _ => by rw [← mul_sum]; exact congrArg (w t * ·) (h t).1
  · exact fun j => sum_nonneg fun t _ => mul_nonneg (hw t) ((h t).2 j)

/-- MV42 — Valid deterministic best-iterate dual-gap certificate (`0 < T`, nonempty `X`): under
per-round `ε`-approximate weighted minimization oracles
`∀ t < T, ∀ x, bill (L ∘ a) η t ≤ pay (hedge (L ∘ a) η t) (L x) + ε`, among the `T` Hedge iterates
`a 0, ..., a (T - 1)` there exists an observed minimizer `j < T` whose suboptimality against the
global minimax infimum is bounded by the exact-real primal-dual gap expression
`worst (L (a j)) - avg T (bill (L ∘ a) η) + ε` (evaluable from the observed losses, Hedge weights,
and oracle slack `ε`). -/
theorem MV42 [NeZero D] {X : Type} [Nonempty X] (L : X → RVec D)
    (a : ℕ → X) (η ε : ℝ) (T : ℕ) (hT : 0 < T)
    (ho : ∀ t < T, ∀ x, bill (L ∘ a) η t ≤ pay (hedge (L ∘ a) η t) (L x) + ε) :
    ∃ j < T, (∀ t < T, worst (L (a j)) ≤ worst (L (a t))) ∧
      worst (L (a j)) - (⨅ x, worst (L x)) ≤
      worst (L (a j)) - avg T (bill (L ∘ a) η) + ε := by
  obtain ⟨j, hj, h⟩ := exists_min_image (range T) (fun t => worst (L (a t)))
    ⟨0, mem_range.mpr hT⟩
  exact ⟨j, mem_range.mp hj, fun t ht => h t (mem_range.mpr ht),
    by linarith [MV28 L (L ∘ a) η ε T hT ho]⟩

/-- MV43 — Separable additive exponential KL upper majorizer (`0 < n`):
`klSoftmax z (z + u) ≤ ∑ i, softmaxVec z i * (exp (u i) - 1 - u i)`, decomposing forward KL into
an additive per-token upper bound suitable for independent cluster-level optimization. -/
theorem MV43 (hn : 0 < n) (z u : RVec n) :
    klSoftmax z (z + u) ≤ ∑ i, softmaxVec z i * (exp (u i) - 1 - u i) := by
  have h : ∑ i, softmaxVec z i * exp (u i) =
      (∑ i, exp ((z + u) i)) / ∑ i, exp (z i) := by
    rw [sum_div]
    refine sum_congr rfl fun i _ => ?_
    simp only [softmaxVec, Pi.add_apply, exp_add]
    ring
  rw [MV20 hn]
  simp only [pay, mul_sub, mul_one, sum_sub_distrib, sum_softmaxVec_eq_one hn, h]
  have p := sum_exp_pos hn (z + u)
  have q := sum_exp_pos hn z
  have b := Real.log_le_sub_one_of_pos (div_pos p q)
  rw [Real.log_div p.ne' q.ne'] at b
  exact sub_le_sub b le_rfl

/-- Parameter count of one `d = 1024` vocabulary cluster with `h` exact rows, `t` tail rows,
local tied rank `r`, per-tail-row output bias `t`, and semi-untied output residual rank `u`. -/
def block08 (h t r u : ℕ) : ℕ := cost h t 1024 r + t + (t + 1024) * u

/-- Six-cluster design-capacity vocabulary parameter total for `Qwen3.5-0.8B` (`d = 1024`,
`V = 248,320`, `H = 32,768`, `T = 215,552`) exchanging `u ≤ 320` tied rank dimensions per cluster
for `u` independent output-residual rank dimensions (`u = 0` gives tied `M1`; `u = 16` gives
semi-untied `M2`). Note that the six cluster capacities are design capacities, not measured
tokenizer Unicode counts. -/
def multi08 (u : ℕ) : ℕ :=
  block08 12288 92160 (384 - u) u + block08 6144 22528 (352 - u) u +
  block08 6144 51200 (400 - u) u + block08 3072 21504 (352 - u) u +
  block08 3072 17408 (352 - u) u + block08 2048 10752 (320 - u) u

/-- MV44 — Axiom-free `Qwen3.5-0.8B` teacher (`752,393,024`) and Candidate A (`601,726,784 =
484,744,000 core + 116,982,784 vocab`, `20.0249%..20.0250%` cut) integer parameter ledger. -/
theorem MV44 :
    let p := fourTierVocabParams 32768 1024 26944 40416 67360 80832 640 448 352 288
    248320 * 1024 = 254279680 ∧ 498113344 + 254279680 = 752393024 ∧
    498113344 - 34 * (3 * 1024 * 128) = 484744000 ∧
    p = 116982784 ∧ 484744000 + p = 601726784 ∧
    752393024 - 601726784 = 150666240 ∧
    5 * 601726784 ≤ 4 * 752393024 ∧
    200249 * 752393024 ≤ 1000000 * 150666240 ∧
    1000000 * 150666240 < 200250 * 752393024 := by decide

/-- MV45 — Axiom-free `Qwen3.5-0.8B` six-cluster `M1` (`u = 0`, tied) and `M2` (`u = 16`,
semi-untied, exact residual cost `3,547,136`) parameter ledger: both partition `248,320 = 32,768 +
215,552` exactly, use `116,918,784` vocab parameters (`64,000` below Candidate A), and deploy
`601,662,784 ≤ 601,726,784` total parameters (`20.025% < cut < 20.035%`). -/
theorem MV45 :
    12288 + 6144 + 6144 + 3072 + 3072 + 2048 = 32768 ∧
    92160 + 22528 + 51200 + 21504 + 17408 + 10752 = 215552 ∧
    104448 + 28672 + 57344 + 24576 + 20480 + 12800 = 248320 ∧
    32768 + 215552 = 248320 ∧
    multi08 0 = 116918784 ∧ multi08 16 = multi08 0 ∧
    (215552 + 6 * 1024) * 16 = 3547136 ∧
    multi08 0 + 64000 = 116982784 ∧
    484744000 + multi08 0 = 601662784 ∧ 601662784 ≤ 601726784 ∧
    20025 * 752393024 < 100000 * (752393024 - 601662784) ∧
    100000 * (752393024 - 601662784) < 20035 * 752393024 := by decide

/-- MV46 — Axiom-free local-rank capacity comparison for `M1` (`2,160` summed local tied ranks) and
`M2` (`2,064` summed local tied ranks) against uniform pooled rank ceilings (`385` at Candidate A
cap with no bias, `383` at bias-matched `M1` cap), plus the `200,000`-tail-row `6 × 128 = 768`
illustration (`26,386,432` multi-subspace vs `154,386,432` pooled; uniform pooled ceiling `131`,
discarding `637` dimensions). Note that the stacked global matrix rank remains bounded by
`d = 1024`. -/
theorem MV46 :
    384 + 352 + 400 + 352 + 352 + 320 = 2160 ∧ 2160 - 6 * 16 = 2064 ∧
    (116982784 - 32768 * 1024) / (215552 + 1024) = 385 ∧
    (multi08 0 - 32768 * 1024 - 215552) / (215552 + 1024) = 383 ∧
    385 < 2064 ∧ 640 < 1024 ∧ 1024 < 2064 ∧
    (200000 + 6 * 1024) * 128 = 26386432 ∧
    (200000 + 1024) * 768 = 154386432 ∧
    26386432 / (200000 + 1024) = 131 ∧ 768 - 131 = 637 := by decide

/-- MV47 — Exact closed-form script logit-suppression KL identity (`0 < n`): suppressing all tokens
in script subset `G` uniformly by `-a` incurs `klSoftmax z (z + u) = log (1 - m + m * exp (-a)) + m * a`,
where `m = ∑ i ∈ G, softmaxVec z i` is the total script probability mass. -/
theorem MV47 (hn : 0 < n) (z : RVec n) (G : Finset (Fin n)) (a : ℝ) :
    let u := fun i => if i ∈ G then -a else (0 : ℝ)
    let m := ∑ i ∈ G, softmaxVec z i
    klSoftmax z (z + u) = log (1 - m + m * exp (-a)) + m * a := by
  intro u m
  have h : (∑ i, exp ((z + u) i)) / ∑ i, exp (z i) = 1 - m + m * exp (-a) := by
    calc
      _ = ∑ i, softmaxVec z i * exp (u i) := by
        rw [sum_div]
        exact sum_congr rfl fun i _ => by rw [Pi.add_apply, exp_add]; unfold softmaxVec; ring
      _ = _ := by
        rw [← sum_add_sum_compl G]
        have h₁ : ∑ i ∈ G, softmaxVec z i * exp (u i) = m * exp (-a) := by
          unfold m
          rw [sum_mul]
          exact sum_congr rfl fun i hi => by simp [u, hi]
        have h₂ : ∑ i ∈ Gᶜ, softmaxVec z i * exp (u i) = ∑ i ∈ Gᶜ, softmaxVec z i :=
          sum_congr rfl fun i hi => by simp [u, mem_compl.mp hi]
        rw [h₁, h₂]
        unfold m
        linarith [sum_add_sum_compl G (softmaxVec z), sum_softmaxVec_eq_one hn z]
  have g : pay (softmaxVec z) u = m * (-a) := by
    unfold pay m u
    simp only [mul_ite, mul_zero, ← sum_filter, filter_mem_eq_inter, univ_inter, sum_mul]
  rw [MV20 hn, g, ← h, Real.log_div (sum_exp_pos hn _).ne' (sum_exp_pos hn _).ne']
  unfold pot
  ring

/-- MV48 — Exact surrogate-to-true oracle error transfer: if `a` is an `e`-approximate minimizer of
surrogate `g` with `∀ x, g x - lo ≤ f x` and `f a ≤ g a + hi`, then `a` is an
`(e + lo + hi)`-approximate minimizer of true objective `f`. -/
theorem MV48 {X : Type} (f g : X → ℝ) (a : X) (e lo hi : ℝ)
    (opt : ∀ x, g a ≤ g x + e)
    (lower : ∀ x, g x - lo ≤ f x) (upper : f a ≤ g a + hi) :
    ∀ x, f a ≤ f x + (e + lo + hi) := by
  intro x
  linarith [opt x, lower x]

/-- MV49 — Direct imported bridge to Module #37's `partitionKLChain` (`UR12`): for strictly
positive normalized distributions `prob p` and `prob q` and any surjective script classifier
`f : Fin n → Fin d`, proves the exact split of full-vocabulary KL into macro script-mass KL plus
nonnegative mass-weighted within-script conditional KL. -/
theorem MV49 (f : Fin n → Fin d) (hf : Function.Surjective f)
    (p q : RVec n) (hp : prob p) (hq : prob q) :
    divg p q = divg (mass f p) (mass f q) + ∑ j, mass f p j * condCellKL f p q j ∧
    (∀ j, 0 ≤ condCellKL f p q j) ∧ divg (mass f p) (mass f q) ≤ divg p q :=
  partitionKLChain f p q hf hp hq

/-- MV50 — Constructive 2-domain counterexample showing that for non-convex discrete iterates
`x = ![0, 1]` and `y = ![1, 0]`, the worst-domain loss of the time average `(1/2) • (x + y)` (`1/2`)
is strictly smaller than the best individual iterate `min (worst x) (worst y)` (`1`), motivating
the valid deterministic dual-gap certificate `MV42`. -/
theorem MV50 :
    let x : RVec 2 := ![0, 1]
    let y : RVec 2 := ![1, 0]
    worst ((1 / 2 : ℝ) • (x + y)) < min (worst x) (worst y) := by
  intro x y
  have a := MV01 x 1
  have b := MV01 y 0
  apply lt_of_lt_of_le _ (le_min a b)
  apply (sup'_lt_iff _).mpr
  intro i _
  fin_cases i <;> norm_num [x, y]

end
end Chord.V80.MinimaxVocab
