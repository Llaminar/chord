-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.ATGVisionAndUnifiedOptV67
import Chord.UniversalParetoHubV80
import Chord.DerivedLedgerAndExecutableHubV80
import Chord.UnifiedRepresentationAndSkillTransportV73
import Chord.DenseAttentionBridgeV80
import Chord.ZeroBackpropAlignmentV70
import Chord.DecodeRegimeOptimizationV80
import Chord.PromptSubcircuitAndMTPV80
import Chord.NativeMTPKernelV80
import Chord.MinimaxVocabCoverageV80
import Chord.CalibrationCoverageV80

/-!
# Chord v8.0 Module #57 — Kolmogorov Complexity, Variational MDL and the Universal Hub

A finite, Kraft-honest formal bridge between the description-length theory of Shaw et al.
(arXiv:2509.22445v3) and the Chord `UniversalHub` / ATG transport theory.

## Main results

* **Finite MDL hierarchy.** `gibbs` (Gibbs variational identity), `atomF`,
  `mdl_variational_hierarchy_exact`, `strict_witness`.
* **ATG bridge.** `atg_gap`: the variational gap of softmax posteriors is the repository's
  potential/pay Bregman gap.
* **Finite prefix machines & Kraft soundness.** `Packet` (prefix-free codes), `finite_program`,
  `paid_hierarchy`, `kraft` (`∑ 2^{-|s|} ≤ 1`), `kraft_bits`, `kraft_complete`.
* **Finite surjective MDL transport (applicable to Dense → Chord compression).** `kl_chain`
  (surjective KL chain rule allowing zero-mass fibers), `mdl_transport` (exact free-energy
  change with distortion and prior mismatch), `mdl_merge`, `saving_strict` (3→2 colliding
  witness), `mean_merge` (evidence-preserving Bayes-posterior merge). Concrete Dense → Chord
  transpilation and executable distortion certification remain separate obligations.
* **Table 2 and priors.** `ladder`, `ladder_witness`, `cluster_gap`, `gaussian_bit`,
  `active_prefix`.
* **Appendix B.12 & signed-permutation programs.** `rank_vs_prefix`, `typed_tape_floor`,
  `signedProgram_mulVec_basis`, `signedProgram_transpose_mul_self`,
  `signedProgram_bit_injective`, `signedProgram_rank`, `signedProgram_frob_lower`,
  `signedProgram_op_lower`, `signedProgram_1010` (`n = 4` cyclic `1010` witness).
* **§6.3 decoder + CoT.** `counter`, `paired_mul`, `latest_margin`, `cot_traffic`,
  `reserved_cost`, `cot_spec`, `cot_refines`, and the nonconstant executable witness
  `Flip.flip_realizes`.
* **Hardware pricing.** `book_pareto`, `book_time`, `gqa_witness`, `dyadic_plan`,
  `cost_witness`.
* **Seven-architecture & dataset MDL bridge.** `hubCode`, `HubMDL`,
  `sevenKolmogorovHubBridge`, `datasetLikelihood_valid`, `dataset_mdl`, and `sevenDatasetMDL`
  (strict dataset-level free-energy drop across every member of `DenseAttentionBridge.family`).

The universal-machine (all-input) Kolmogorov statements of the paper are deliberately not
introduced as axioms; every result here is a finite-index or finite-horizon mathematical
statement verified under `{propext, Classical.choice, Quot.sound}`, with executable
witnesses formulated in `ExecutableHub` semantics.
-/

namespace Chord.V80.KolmogorovUniversalHubBridge

noncomputable section

open Finset Chord.V80.ParetoHub Chord.V80.ExecutableHub
open Chord.V80.DenseAttentionBridge Chord.V80.DecodeRegimeOptimization
open Chord.V80.NativeMTPKernel

variable {n : ℕ}

/-- A finite probability law on `Fin n`: nonnegative weights summing to one. -/
structure Law (n : ℕ) where
  /-- Probability weights. -/
  p : Fin n → ℝ
  /-- Nonnegativity. -/
  nn : ∀ i, 0 ≤ p i
  /-- Normalization. -/
  mass : ∑ i, p i = 1

/-- A finite two-part (Bayesian) code: a strictly positive prior over `n` hypotheses and a likelihood in `(0, 1]` for the observed data under each hypothesis. -/
structure Code (n : ℕ) where
  /-- Prior over hypotheses. -/
  prior : Law n
  /-- Strict positivity of the prior (no invalid zero-prior hypotheses). -/
  pos : ∀ i, 0 < prior.p i
  /-- Likelihood of the observed data under each hypothesis. -/
  lik : Fin n → ℝ
  /-- Likelihoods are valid probabilities in `(0, 1]`. -/
  valid : ∀ i, 0 < lik i ∧ lik i ≤ 1

/-- Joint weight `π_i L_i` of hypothesis `i` and the data. -/
def joint (c : Code n) (i : Fin n) :=
  c.prior.p i * c.lik i

/-- Evidence (partition function) `∑_i π_i L_i`. -/
def Z (c : Code n) :=
  ∑ i, joint c i

/-- Exact Bayesian posterior `π_i L_i / Z`. -/
def post (c : Code n) (i : Fin n) :=
  joint c i / Z c

/-- Totalized Kullback–Leibler expression `∑ q_i log(q_i / p_i)` in nats.
Agrees with finite KL when `p` is a probability law
(`∀ i, 0 ≤ p i` and `∑ i, p i = 1`) covering the support of `q`
(`∀ i, 0 < q.p i → 0 < p i`). Outside this domain the totalized
expression can be negative. -/
def D (q : Law n) (p : Fin n → ℝ) :=
  ∑ i, q.p i * Real.log (q.p i / p i)

/-- Variational description length (free energy) of posterior `q`: `KL(q ‖ π) - E_q[log L]` in nats. -/
def F (c : Code n) (q : Law n) :=
  D q c.prior.p - ∑ i, q.p i * Real.log (c.lik i)

/-- Point-mass law at hypothesis `i` (the two-part MDL code for `i`). -/
def atom (i : Fin n) : Law n :=
  ⟨fun j => if j = i then 1 else 0,
    by intro j; split <;> norm_num,
    by simp⟩

/-- **Gibbs variational identity.** `F(q) = -log Z + KL(q ‖ post)` and the gap is nonnegative. -/
theorem gibbs (hn : 0 < n) (c : Code n) (q : Law n) :
    F c q = -Real.log (Z c) + D q (post c) ∧
    0 ≤ D q (post c) := by
  have hj (i) : 0 < joint c i :=
    mul_pos (c.pos i) (c.valid i).1
  have hz : 0 < Z c :=
    sum_pos (fun i _ => hj i) ⟨⟨0,hn⟩, mem_univ _⟩
  have hp (i) : 0 < post c i :=
    div_pos (hj i) hz
  have hs : ∑ i, post c i = 1 := by
    unfold post
    rw [← Finset.sum_div]
    exact div_self hz.ne'
  constructor
  · have ha :
        -Real.log (Z c) =
          ∑ i, q.p i * (-Real.log (Z c)) := by
      rw [← sum_mul, q.mass, one_mul]
    unfold F D
    rw [ha, ← sum_sub_distrib, ← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    by_cases h : q.p i = 0
    · simp [h]
    rw [Real.log_div h (c.pos i).ne',
        Real.log_div h (hp i).ne']
    unfold post
    rw [Real.log_div (hj i).ne' hz.ne']
    unfold joint
    rw [Real.log_mul (c.pos i).ne' (c.valid i).1.ne']
    ring
  · have ht (i) :
        q.p i - post c i ≤
          q.p i * Real.log (q.p i / post c i) := by
      rcases (q.nn i).eq_or_lt with h|h
      · rw [← h, zero_mul, zero_sub]
        exact neg_nonpos.mpr (hp i).le
      have hlog :=
        Real.log_le_sub_one_of_pos (div_pos (hp i) h)
      rw [Real.log_div (hp i).ne' h.ne'] at hlog
      rw [Real.log_div h.ne' (hp i).ne']
      have he := mul_le_mul_of_nonneg_left hlog h.le
      rw [mul_sub, mul_sub, mul_div_cancel₀ _ h.ne'] at he
      linarith
    have hc := sum_le_sum (s := univ) fun i _ => ht i
    rw [sum_sub_distrib, q.mass, hs, sub_self] at hc
    exact hc

/-- The free energy of a point mass is the two-part code length `-log(π_i L_i)`. -/
theorem atomF (c : Code n) (i : Fin n) :
    F c (atom i) = -Real.log (joint c i) := by
  simp [F, D, atom, joint,
    Real.log_mul (c.pos i).ne' (c.valid i).1.ne']
  ring

/-- **Exact finite MDL hierarchy.** Any finite posterior family containing all point masses has a minimizer whose free energy lies between the Bayesian evidence code `-log Z` and every two-part code length, with the exact Gibbs gap. -/
theorem mdl_variational_hierarchy_exact
    (hn : 0 < n) (c : Code n)
    (Q : Finset (Law n))
    (ha : ∀ i, atom i ∈ Q) :
    ∃ q ∈ Q, (∀ r ∈ Q, F c q ≤ F c r) ∧
      F c q = -Real.log (Z c) + D q (post c) ∧
      -Real.log (Z c) ≤ F c q ∧
      ∀ i, F c q ≤ -Real.log (joint c i) := by
  obtain ⟨q,hq,h⟩ :=
    exists_min_image Q (F c) ⟨_, ha ⟨0,hn⟩⟩
  obtain ⟨e,g⟩ := gibbs hn c q
  exact ⟨q,hq,h,e,
    e.symm ▸
      (le_add_of_nonneg_right g :
        -Real.log (Z c) ≤ _ + D q (post c)),
    fun i => (h _ (ha i)).trans_eq (atomF c i)⟩

/-- Convert nats to bits. -/
def bits (x : ℝ) := x / Real.log 2

/-- Uniform law on two hypotheses. -/
def two : Law 2 :=
  ⟨![1/2,1/2],
    by intro i; fin_cases i <;> norm_num,
    by norm_num [Fin.sum_univ_two]⟩

/-- Two-hypothesis code with uniform prior and likelihoods `(3/4, 1/4)`. -/
def exampleCode : Code 2 :=
  ⟨two,
    by intro i; fin_cases i <;> norm_num [two],
    ![3/4,1/4],
    by intro i; fin_cases i <;> norm_num⟩

/-- Strict hierarchy witness: the uniform posterior is strictly between the Bayesian evidence code and both two-part codes. -/
theorem strict_witness :
    -Real.log (Z exampleCode) < F exampleCode two ∧
    ∀ i, F exampleCode two <
      -Real.log (joint exampleCode i) := by
  have hl := Real.log_lt_log
    (by norm_num : (0:ℝ) < 3/16)
    (by norm_num : (3:ℝ)/16 < (1/2)^2)
  have hu := Real.log_lt_log
    (by norm_num : (0:ℝ) < (3/8)^2)
    (by norm_num : ((3:ℝ)/8)^2 < (3/4)*(1/4))
  have hv := Real.log_lt_log
    (by norm_num : (0:ℝ) < 1/8)
    (by norm_num : (1:ℝ)/8 < 3/8)
  rw [Real.log_pow] at hl hu
  rw [show (3:ℝ)/16 = (3/4)*(1/4) by norm_num] at hl
  rw [Real.log_mul (by norm_num) (by norm_num)] at hl hu
  norm_num [F,D,two,Z,exampleCode,joint,
    Fin.sum_univ_two] at *
  constructor
  · linarith
  · constructor <;> linarith

/-- **ATG free-energy bridge.** For softmax-parameterized posteriors, the variational gap equals the repository's potential/pay Bregman gap (`MinimaxVocab.MV20`). -/
theorem atg_gap (hn : 0 < n) (c : Code n) (q : Law n)
    (z u : Fin n → ℝ)
    (hq : q.p = Chord.V67.softmaxVec z)
    (hp : post c = Chord.V67.softmaxVec (z + u)) :
    F c q + Real.log (Z c) =
      MinimaxVocab.pot (z+u) -
      MinimaxVocab.pot z -
      MinimaxVocab.pay (Chord.V67.softmaxVec z) u := by
  rw [← MinimaxVocab.MV20 hn,
      (gibbs hn c q).1,
      add_comm (-Real.log (Z c)),
      neg_add_cancel_right]
  unfold D
  rw [hq, hp]
  rfl

/-- A finite prefix-free binary code (packet) with a partial decoder valid on every codeword. -/
structure Packet (Y : Type) where
  /-- Codewords. -/
  words : Finset (List Bool)
  /-- Decoder. -/
  dec : List Bool → Option Y
  /-- Prefix-freeness: no codeword is a proper prefix of another. -/
  pf : ∀ s ∈ words, ∀ t ∈ words, s <+: t → s = t
  /-- Every codeword decodes. -/
  valid : ∀ s ∈ words, ∃ y, dec s = some y

/-- Lengths of all codewords decoding to `y`. -/
def costs {Y : Type} [DecidableEq Y]
    (B : Packet Y) (y : Y) :=
  (B.words.filter fun s =>
    B.dec s = some y).image List.length

/-- **Finite shortest-program existence.** A packet containing a codeword for `y` shorter than `x + 1` has a shortest codeword for `y`, also shorter than `x + 1`. -/
theorem finite_program {Y : Type} [DecidableEq Y]
    (B : Packet Y) (y : Y)
    (x : ℝ) (s : List Bool)
    (hs : s ∈ B.words)
    (hd : B.dec s = some y)
    (hlen : (s.length : ℝ) < x + 1) :
    ∃ k ∈ costs B y, (∀ j ∈ costs B y, k ≤ j) ∧
      (k : ℝ) < x + 1 := by
  have hm : s.length ∈ costs B y :=
    mem_image.mpr
      ⟨s, mem_filter.mpr ⟨hs,hd⟩, rfl⟩
  obtain ⟨k,hk,h⟩ :=
    exists_min_image (costs B y) id ⟨_,hm⟩
  exact ⟨k,hk,h,
    lt_of_le_of_lt
      (by exact_mod_cast
        (show k ≤ s.length from h _ hm))
      hlen⟩

/-- **Paid hierarchy.** A short finite-packet program composes with the exact MDL hierarchy, all in bits. -/
theorem paid_hierarchy {Y : Type} [DecidableEq Y]
    (B : Packet Y) (y : Y)
    (s : List Bool)
    (hs : s ∈ B.words)
    (hd : B.dec s = some y)
    (hn : 0 < n)
    (c : Code n)
    (Q : Finset (Law n))
    (ha : ∀ i, atom i ∈ Q)
    (hc : (s.length : ℝ) <
      bits (-Real.log (Z c)) + 1) :
    ∃ k ∈ costs B y, (∀ j ∈ costs B y, k ≤ j) ∧
    ∃ q ∈ Q, (∀ r ∈ Q, F c q ≤ F c r) ∧
      (k : ℝ) < bits (-Real.log (Z c)) + 1 ∧
      bits (-Real.log (Z c)) ≤ bits (F c q) ∧
      ∀ i, bits (F c q) ≤
        bits (-Real.log (joint c i)) := by
  obtain ⟨k,hk,hj,he⟩ :=
    finite_program B y _ s hs hd hc
  obtain ⟨q,hq,hmin,_,h1,h2⟩ :=
    mdl_variational_hierarchy_exact hn c Q ha
  have lp := (Real.log_pos
    (by norm_num : (1:ℝ) < 2)).le
  exact ⟨k,hk,hj,q,hq,hmin,he,
    div_le_div_of_nonneg_right h1 lp,
    fun i => div_le_div_of_nonneg_right (h2 i) lp⟩

/-- Table 2 literal code lengths `(L₁, L₂, L₃, L₄)`: quantized adaptive prefix, literal adaptive prefix, literal padded prefix (all with a shared interpreter), and padded prefix with `t + 2` independent interpreter blocks. -/
def pricing (h s t b w z : ℕ) :=
  (h+w+z+Nat.clog 2 s,
   h+w+b*z+Nat.clog 2 s,
   h+w+b*s,
   h+(t+2)*w+b*s)

/-- **Table 2 ladder.** Strict-ordering consequence of monograph Theorem 7 for the finite
Table 2 pricing model: with `b > 1`, `w > 0`, `0 < z ≤ s` and padding saving
`b (s - z) > ⌈log₂ s⌉`, the four literal code lengths are strictly increasing. -/
theorem ladder (h s t b w z : ℕ)
    (hb : 1 < b)
    (hw : 0 < w)
    (hz : 0 < z)
    (hs : z ≤ s)
    (hg : Nat.clog 2 s < b*(s-z)) :
    let (a,c,d,e) := pricing h s t b w z
    a < c ∧ c < d ∧ d < e := by
  have he := Nat.add_sub_of_le hs
  have hm : b*z + b*(s-z) = b*s := by
    rw [← mul_add,he]
  have hx := Nat.mul_lt_mul_of_pos_right hb hz
  have hy := Nat.mul_lt_mul_of_pos_right
    (show 1 < t+2 by omega) hw
  dsimp [pricing]
  omega

/-- Concrete Table 2 ladder `(62, 110, 296, 456)`. -/
theorem ladder_witness :
    pricing 8 64 4 4 32 16 =
      (62,110,296,456) := by decide

/-- A peaked unimodal three-point prior. -/
def uni : Law 3 :=
  ⟨![1/40,38/40,1/40],
    by intro i; fin_cases i <;> norm_num,
    by norm_num [Fin.sum_univ_succ]⟩

/-- A bimodal three-point prior placing mass on both clusters. -/
def bim : Law 3 :=
  ⟨![2/5,1/5,2/5],
    by intro i; fin_cases i <;> norm_num,
    by norm_num [Fin.sum_univ_succ]⟩

/-- **Four-bit cluster advantage.** Coding an off-peak cluster point under the bimodal prior saves exactly four bits. -/
theorem cluster_gap (i : Fin 3) (h : i ≠ 1) :
    bits (D (atom i) uni.p -
      D (atom i) bim.p) = 4 := by
  have a : uni.p i = 1/40 := by
    fin_cases i <;> norm_num [uni] at *
  have b : bim.p i = 2/5 := by
    fin_cases i <;> norm_num [bim] at *
  simp [bits, D, atom, a, b]
  have e := Real.log_pow (2:ℝ) 4
  norm_num at e
  rw [div_eq_iff
    (Real.log_pos
      (by norm_num : (1:ℝ) < 2)).ne']
  rw [← Real.log_div (by norm_num) (by norm_num)]
  convert e using 2
  norm_num

/-- Nonnegativity of the optimized unimodal Gaussian remainder `(u - 1 - log u) / (2 log 2)`. -/
theorem gaussian_bit (u : ℝ) (hu : 0 < u) :
    0 ≤ (u - 1 - Real.log u)/(2 * Real.log 2) := by
  exact div_nonneg
    (sub_nonneg.mpr (Real.log_le_sub_one_of_pos hu))
    (mul_nonneg (by norm_num)
      (Real.log_nonneg (by norm_num)))

/-- Cardinality identity behind the exact `n`-bit cost of an active prefix with an unconstrained suffix. -/
theorem active_prefix {m : ℕ} (z : Fin n → Bool) :
    Fintype.card {u : Fin n → Bool // u = z} *
      Fintype.card (Fin m → Bool) * 2^n
      = Fintype.card (Fin (n+m) → Bool) := by
  simp [pow_add,mul_comm]

/-- **Appendix B.12 rank obstruction.** A rank-deficient approximation of the identity
(`r < n`) has positive squared Frobenius error, and for `n ≥ 3` the nominal bit-count
expression `n + ⌈log₂ n⌉` is strictly below `n²` (no prefix-code construction is asserted
by this arithmetic inequality). -/
theorem rank_vs_prefix {r : ℕ}
    (B : Matrix (Fin n) (Fin n) ℝ)
    (hb : B.rank ≤ r)
    (hr : r < n)
    (hn : 3 ≤ n) :
    0 < Chord.V67.frobSqRect (1 - B) ∧
    n + Nat.clog 2 n < n*n := by
  have h :=
    Chord.V67.rank_identity_frob_lower hb hr.le
  have hlog : Nat.clog 2 n ≤ n :=
    (Nat.clog_le_iff_le_pow (by decide)).mpr
      (Nat.lt_pow_self (by decide)).le
  exact ⟨lt_of_lt_of_le
    (sub_pos.mpr (by exact_mod_cast hr)) h,
    by nlinarith⟩

/-- **Information floor.** An injective encoding of `n`-bit tapes into `m`-bit tapes needs `n ≤ m`. -/
theorem typed_tape_floor {m : ℕ}
    (enc : (Fin n → Bool) → (Fin m → Bool))
    (h : Function.Injective enc) :
    n ≤ m := by
  have e := Fintype.card_le_of_injective enc h
  simp only [Fintype.card_fun, Fintype.card_fin,
    Fintype.card_bool] at e
  exact (Nat.pow_le_pow_iff_right
    (by decide : 1 < 2)).mp e

/-- Exact scalar counter with the existing DeltaProduct step: two writes add `v` to state `s`. -/
theorem counter (s v : ℝ) :
    let k : Fin 1 → ℝ := fun _ => 1
    let a :=
      Chord.deltaStep 1 2 k
        (fun _ : Fin 1 => 0)
        (fun _ _ => s)
    Chord.deltaStep 1 2 k
      (fun _ => v / 2) a 0 0 = s + v := by
  simp [Chord.deltaStep, Chord.matVec]
  ring

/-- Exact multiplication from opposite SiLU gates with a shared multiplicand. -/
theorem paired_mul (x y : ℝ) :
    Chord.V67.swigluScalar x y -
      Chord.V67.swigluScalar (-x) y = x*y := by
  unfold Chord.V67.swigluScalar
  rw [← sub_mul, Chord.V70.siluAct_sub_neg]

/-- Integer latest-write attention score for position `j` comparing addresses `a` and `b`. -/
def latestScore (j a b : ℤ) :=
  3*j*(1-2*(a-b)^2)

/-- **Latest-write score margin.** For any positive competitor index `j ≥ 1` and
`m ≥ 0` (`m = 0` serving as the no-matching-write sentinel), if matching address implies
`j < m`, then `latestScore j a b + 3 ≤ 3 m`. -/
theorem latest_margin (j m a b : ℤ)
    (hj : 1 ≤ j) (hm : 0 ≤ m)
    (h : b = a → j < m) :
    latestScore j a b + 3 ≤ 3*m := by
  unfold latestScore
  by_cases e : b = a
  · have := h e
    subst b
    simp only [sub_self, zero_pow, ne_eq,
      OfNat.ofNat_ne_zero, not_false_eq_true,
      mul_zero, sub_zero, mul_one]
    omega
  · have he : 1 ≤ (a-b)^2 := by
      rcases lt_or_gt_of_ne e with h'|h' <;>
        nlinarith
    nlinarith [mul_le_mul_of_nonneg_left he
      (show 0 ≤ j by omega)]

/-- Cumulative full-history KV row reads over `t` decode steps from initial length `s`. -/
def cacheWork (row s t : ℕ) :=
  ∑ j ∈ range t, row*(s+j)

/-- **CoT cumulative traffic.** `2 · cacheWork = row · t · (2s + t - 1)`. -/
theorem cot_traffic (row s t : ℕ) :
    2 * cacheWork row s t =
      row*t*(2*s+t-1) := by
  induction t with
  | zero => simp [cacheWork]
  | succ t ih =>
    unfold cacheWork at *
    rw [sum_range_succ, mul_add, ih]
    cases t with
    | zero => simp; ring
    | succ k =>
      rw [show 2*s + (k+1) - 1 = 2*s+k by omega,
          show 2*s + (k+1+1) - 1 =
            2*s+k+1 by omega]
      ring

/-- Resident weights are independent of sequence length while the KV cache floor strictly increases with it (`deriveLedger`). -/
theorem reserved_cost
    (H : HubSpec)
    (p : DeploymentPolicy)
    (h : HardwareProfile)
    (hp : 0 < p.batchSize)
    (hb : 0 < H.banks)
    (hr : 0 < rowBytes p)
    (t u : ℕ)
    (htu : t < u) :
    let a := deriveLedger H {p with seqLen := t} h
    let b := deriveLedger H {p with seqLen := u} h
    a.residentWeightBytes =
      b.residentWeightBytes ∧
    p.batchSize * rowBytes p * (H.banks * t) <
      p.batchSize * rowBytes p * (H.banks * u) ∧
    p.batchSize * rowBytes p * (H.banks * u) ≤
      b.kvCacheBytes := by
  refine ⟨rfl,
    Nat.mul_lt_mul_of_pos_left
      (Nat.mul_lt_mul_of_pos_left htu hb)
      (Nat.mul_pos hp hr), ?_⟩
  exact Nat.mul_le_mul_left _
    (Nat.le_add_right _ _)

/-- Next-token logit kernel of an executable hub model on a decoded prefix. -/
def predict {H : HubSpec}
    (M : HubModel H)
    (hv : 0 < H.vocab) :
    PrefixKernel H.vocab :=
  fun k u =>
    evalLogits M.net (extTok hv u) (k-1)

/-- **Decoder + CoT speculative composition.** Greedy speculative cycles reproduce an exact
greedy rollout, preserve the cache invariant, strictly increase the final cache length, and
satisfy the full-history reference read formula `cot_traffic` for the emitted token count
(not a physical traffic trace of rejected speculative writes or crops). -/
theorem cot_spec {H : HubSpec}
    (M : HubModel H)
    (hv : 0 < H.vocab)
    {β : Type} {S P : ℕ}
    (hp : 0 < P)
    (γ : ℕ)
    (f : Builder P (Fin H.vocab) β)
    (draft :
      Fin γ → (k : ℕ) →
        (Fin k → Fin H.vocab) → Fin H.vocab)
    (T pos : ℕ)
    (u : Fin pos → Fin H.vocab)
    (cache : Buf (Fin H.vocab) β)
    (hlen : cache.len = pos)
    (hok : okAt S f (extTok hv u) cache)
    (row : ℕ)
    (hr : 0 < row)
    (ht : 0 < T) :
    let res :=
      greedySpecCycles hv S P γ f
        (predict M hv) draft T (⟨pos,u⟩,cache)
    ∃ E : ℕ, T ≤ E ∧ E ≤ T*(γ+1) ∧
      res.1 =
        ⟨pos + E,
          greedyRollout hv (predict M hv) E pos u⟩ ∧
      res.2.len = pos + E ∧
      okAt S f (extTok hv res.1.2) res.2 ∧
      row*pos < row*res.2.len ∧
      2*cacheWork row pos E =
        row*E*(2*pos+E-1) := by
  intro res
  obtain ⟨E,h1,h2,h3,h4,h5⟩ :=
    greedySpecCycles_eq_greedyRollout hv hp γ f
      (predict M hv) draft T pos u cache hlen hok
  have hl : res.2.len = pos+E :=
    h4.trans (congrArg Sigma.fst h3)
  exact ⟨E,h1,h2,h3,hl,h5,
    Nat.mul_lt_mul_of_pos_left (by omega) hr,
    cot_traffic _ _ _⟩

/-- A deterministic output machine over vocabulary `Fin v`. -/
structure Machine (v : ℕ) (A : Type) where
  /-- Token emitted in state `a`. -/
  emit : A → Fin v
  /-- State transition. -/
  step : A → A

/-- Append `t` machine emissions to a decoded prefix. -/
noncomputable def run {A : Type} (P : Machine n A) :
    (t : ℕ) → A → (k : ℕ) →
      (Fin k → Fin n) → Fin (k + t) → Fin n
  | 0, _, _, u => u
  | t+1, a, k, u => fun i =>
    run P t (P.step a) (k+1)
      (Fin.snoc u (P.emit a))
      (Fin.cast (by omega) i)

/-- **Simulation refinement.** If an invariant forces the machine's token to be the strict argmax and is preserved, greedy decoding reproduces the machine for every horizon. -/
theorem cot_refines {H : HubSpec}
    (M : HubModel H)
    (hv : 0 < H.vocab)
    {A : Type}
    (P : Machine H.vocab A)
    (I : A → (k : ℕ) →
      (Fin k → Fin H.vocab) → Prop)
    (h : ∀ a k u, I a k u →
      (∀ j, j ≠ P.emit a →
        predict M hv k u j <
          predict M hv k u (P.emit a)) ∧
      I (P.step a) (k+1) (Fin.snoc u (P.emit a)))
    (t : ℕ) (a : A)
    (k : ℕ) (u : Fin k → Fin H.vocab)
    (hi : I a k u) :
    greedyRollout hv (predict M hv) t k u =
      run P t a k u := by
  induction t generalizing a k with
  | zero => rfl
  | succ t ih =>
    obtain ⟨hm,hs⟩ := h a k u hi
    have e :
        greedyArgmax hv (predict M hv k u) =
          P.emit a := by
      by_contra he
      exact (hm _ he).not_ge
        ((greedyArgmax_spec hv _).2 _)
    rw [greedyRollout, run, e, ih _ _ _ hs]

namespace Flip

/-- Embedding `±1` of the two tokens. -/
def e : Matrix (Fin 2) (Fin 1) ℝ :=
  !![1; -1]

/-- Attention value scale `1/2`. -/
def a : Matrix (Fin 1) (Fin 1) ℝ :=
  !![1/2]

/-- One-layer, one-dimensional, two-token real self-attention hub with residual and sign-flip head. -/
def net : Net 1 2 1 :=
  directNet 1 e
    (fun _ => .readKV 0 ⟨.full, 1, a⟩)
    !![-1; 1] 0 1 true

/-- Hub specification of `Flip.net`. -/
def shape : HubSpec :=
  ⟨1,1,2,1,[.readKV .full],[],
    false,2,[],0,1,true⟩

/-- Certified hub model of `Flip.net`. -/
def M : HubModel shape :=
  ⟨net,rfl,by decide,rfl⟩

/-- Real embedding `±1` of a token. -/
def bit (i : Fin 2) :=
  if i = 0 then (1:ℝ) else -1

/-- Closed form of the `Flip.net` logits: `(-z, z)` with `z = bit + r/2`. -/
theorem form (c : ℕ → Fin 2) (t : ℕ) :
    let x := fun j (_ : Fin 1) => bit (c j)
    let r := exactRead (t+1) (x t) x x 0
    let z := bit (c t) + (1/2:ℝ) * r
    evalLogits net c t = ![-z,z] := by
  have ee :
      ∀ i : Fin 2, e i = (fun _ => bit i) := by
    intro i
    funext j
    fin_cases i <;> fin_cases j <;> simp [e,bit]
  have el : net.embed.mat = e := rfl
  have hl : net.head = !![-1;1] := rfl
  have hc :
      ∀ i : Fin net.banks,
        bankUseCount net i = 1 := by
    change ∀ i : Fin 1, _
    intro i
    fin_cases i
    rfl
  have hlin (v : Fin 1 → ℝ) :
      lin (1 : Matrix (Fin 1) (Fin 1) ℝ) v = v := by
    change Matrix.mulVec
      (1 : Matrix (Fin 1) (Fin 1) ℝ) v = v
    simp
  have stag (i : Fin 1) :
      net.stages i =
        .readKV ⟨0,by decide⟩ ⟨.full,1,a⟩ := rfl
  have k (i : Fin net.banks) :
      net.pool i = ⟨1,1⟩ := rfl
  simp only [evalLogits,evalHidden,evalRails,
    show 0 < 1 by decide,dite_true,advance,
    show net.tables = [] by rfl,
    List.isEmpty_nil, Bool.true_eq_false, and_false,
    ite_false,mixStep,show net.rails = 1 from rfl,
    lt_self_iff_false,dite_false,localStep,
    step,branch,cache,hc,readMap,
    el,ee,hl,stag,k,hlin,
    show net.bias = 0 from rfl, add_zero]
  funext i
  have hvec {m n : ℕ}
      (U : Matrix (Fin m) (Fin n) ℝ)
      (v : Fin n → ℝ) :
      lin U v = Matrix.mulVec U v := rfl
  fin_cases i <;>
    simp [hvec,a, Matrix.mulVec, dotProduct]

/-- The attention read of `±1` values is bounded by `1` in absolute value. -/
theorem mix_bound (x : Stream 1) (t : ℕ)
    (h : ∀ i, |x i 0| = 1) :
    |exactRead (t+1) (x t) x x 0| ≤ 1 := by
  have hz :
      0 < ∑ j ∈ range (t+1),
        Real.exp (dot (x t) (x j)) :=
    sum_pos (fun _ _ => Real.exp_pos _)
      ⟨0,mem_range.mpr (by omega)⟩
  have hp (j) : 0 ≤ alpha (t+1) (x t) x j :=
    div_nonneg (Real.exp_pos _).le hz.le
  simp only [exactRead,Finset.sum_apply,
    Pi.smul_apply,smul_eq_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  simp only [abs_mul,h,
    show ∀ i, |alpha (t+1) (x t) x i| =
      alpha (t+1) (x t) x i
      from fun i => abs_of_nonneg (hp i),
    mul_one]
  simp only [alpha, ← sum_div, div_self hz.ne', le_refl]

/-- Token flip. -/
def next (i : Fin 2) :=
  if i = 0 then (1 : Fin 2) else 0

/-- `Flip.net` strictly prefers the flipped token at every position. -/
theorem flip_step (c : ℕ → Fin 2)
    (t : ℕ) (j : Fin 2)
    (hj : j ≠ next (c t)) :
    evalLogits net c t j <
      evalLogits net c t (next (c t)) := by
  let x : Stream 1 := fun i _ => bit (c i)
  have he : ∀ i, |x i 0| = 1 := by
    intro i
    unfold x bit
    split <;> norm_num
  have h := abs_le.mp (mix_bound x t he)
  rw [form]
  change ![-(bit (c t) +
    1/2 * exactRead (t+1) (x t) x x 0),
    bit (c t) +
    1/2 * exactRead (t+1) (x t) x x 0] j < _
  generalize hr :
    exactRead (t+1) (x t) x x 0 = r at *
  generalize hi : c t = i at *
  fin_cases i <;> fin_cases j <;>
    norm_num [bit,next] at * <;> linarith

/-- Alternating machine. -/
def protocol : Machine 2 (Fin 2) :=
  ⟨next, next⟩

/-- Invariant: the last decoded token is the machine state. -/
def Inv (a : Fin 2) (k : ℕ)
    (u : Fin k → Fin 2) :=
  0 < k ∧
  extTok (by decide : 0 < 2) u (k-1) = a

/-- **Nonconstant executable witness.** Greedy decoding of `Flip.M` realizes the alternating machine for every horizon. -/
theorem flip_realizes (t : ℕ) :
    greedyRollout (by decide : 0 < 2)
      (predict M (by decide)) t 1 ![(0 : Fin 2)] =
    run protocol t 0 1 ![(0 : Fin 2)] := by
  refine cot_refines M (by decide) protocol Inv ?_
    t 0 1 ![(0 : Fin 2)] ⟨by decide,rfl⟩
  intro a k u hi
  obtain ⟨_,ha⟩ := hi
  constructor
  · intro j hj
    subst a
    exact flip_step
      (extTok (by decide) u) (k-1) j hj
  · refine ⟨by omega,?_⟩
    simp [extTok, protocol]
    exact Fin.snoc_last
      (α := fun _ => Fin 2) (next a) u

end Flip

/-- Codebook (GMM-style) bytes for `g` groups: `64`-byte indices plus `32`-byte centroids. -/
def book (g : ℕ) := g*(64+32)

/-- INT8 bytes for `g` groups: `128` coefficients plus a `2`-byte scale. -/
def int8 (g : ℕ) := g*(128+2)

/-- **Codebook vs INT8 bytes.** The codebook is strictly smaller and remains so after auxiliary bytes `a` iff `a < 34 g`. -/
theorem book_pareto (g a : ℕ)
    (hg : 0 < g) :
    book g < int8 g ∧
    (book g + a < int8 g ↔ a < 34*g) := by
  unfold book int8
  omega

/-- Codebook decode arena work over `g` groups (`128 g`). -/
def arena (g : ℕ) := 128*g

/-- **Codebook vs INT8 time.** Under the two-resource model the codebook is faster iff `128 b < 130 i`. -/
theorem book_time {g b i : ℕ}
    (hg : 0 < g)
    (_hb : 0 < b)
    (hi : 0 < i) :
    (max (book g * i) (arena g * b) <
      int8 g * i ↔ 128*b < 130*i) := by
  rw [max_lt_iff,
    and_iff_right
      (Nat.mul_lt_mul_of_pos_right
        (book_pareto g 0 hg).1 hi)]
  unfold arena int8
  rw [mul_comm 128 g, mul_assoc,
    mul_assoc, Nat.mul_lt_mul_left hg]

/-- Exact Qwen2.5-7B BF16 GQA KV byte counts (per position, 4K, 32K) and the #54
incremental SwiGLU channel budget in bytes (`304,496,640`) and bits (`2,435,973,120`). -/
theorem gqa_witness :
    28*4*128*2*2 = 57344 ∧
    57344*4096 = 234881024 ∧
    57344*32768 = 1879048192 ∧
    14160*6*3584 = 304496640 ∧
    304496640*8 = 2435973120 := by decide

/-- Dyadic memory slot bytes at prefix length `p`. -/
def dyadicSlots (p : ℕ) :=
  112 * (32*p + 512*slotCount p)

/-- Exact dyadic plan charges at the `28,367`-token boundary. -/
theorem dyadic_plan :
    dyadicSlots 28367 = 304493056 ∧
    dyadicSlots 28368 = 304553984 ∧
    Chord.V73.GroupedPaged.Subquadratic.cost
      28367 = 521 ∧
    112 * (32 * (271 + 9 * 25) + 512 * 25)
      = 3211264 := by decide

/-- Arithmetic obstruction (§1.13): no natural full-width Qwen2.5-7B active-weight charge of the form `2 (3584 k + 152064)` equals `14,141,245,440 B`. -/
theorem cost_witness :
    (14141245440 / 2) % 3584 = 0 ∧
    152064 % 3584 = 1536 ∧
    (∀ k : ℕ,
      2 * (3584 * k + 152064) ≠
        14141245440) := by
  exact ⟨by decide,by decide,by intro k; omega⟩

/-- Executable likelihood code: a finite family of actual hub models with likelihoods from `semantics` on one observation. -/
def hubCode {H : HubSpec}
    (M : Fin n → HubModel H)
    (π : Law n)
    (hπ : ∀ i, 0 < π.p i)
    (x : Context H.vocab)
    (t : ℕ)
    (y : Fin H.vocab) : Code n where
  prior := π
  pos := hπ
  lik i := semantics (M i).net x t y
  valid i := by
    obtain ⟨p,s⟩ :=
      normalized (M i).net x t
        (Nat.zero_lt_of_lt y.isLt)
    exact ⟨p y,
      (single_le_sum
        (fun j _ => (p j).le)
        (mem_univ y)).trans_eq s⟩

/-- Every finite family of executable hub models admits the exact finite MDL hierarchy on every observation. -/
def HubMDL (H : HubSpec) : Prop :=
  ∀ (m : ℕ) (_hm : 0 < m)
    (M : Fin m → HubModel H)
    (π : Law m)
    (hπ : ∀ i, 0 < π.p i)
    (x : Context H.vocab)
    (t : ℕ)
    (y : Fin H.vocab)
    (Q : Finset (Law m)),
    (∀ i, atom i ∈ Q) →
    let c := hubCode M π hπ x t y
    ∃ q ∈ Q, (∀ r ∈ Q, F c q ≤ F c r) ∧
      F c q = -Real.log (Z c) + D q (post c) ∧
      -Real.log (Z c) ≤ F c q ∧
      ∀ i, F c q ≤ -Real.log (joint c i)

/-- **Seven-architecture Kolmogorov bridge.** Every member of `DenseAttentionBridge.family`
is ready, executable-certified, satisfies the abstract `CalibrationCoverage.HubCoverageBundle`,
has a certified optimized plan (`sevenNative`), satisfies `HubMDL`, and has strictly
positive aligned KV storage. -/
theorem sevenKolmogorovHubBridge :
    ∀ H ∈ family,
      ready H = true ∧
      ExecutableCertificate H ∧
      CalibrationCoverage.HubCoverageBundle H ∧
      (∃ R : OptimizedPlan H,
        PlanCertified H R ∧ planLaw H R) ∧
      HubMDL H ∧
      0 < (ledger H).kvCacheBytes := by
  intro H h
  obtain ⟨ok,ex,_,_,_,_,p⟩ := sevenNative H h
  refine ⟨ok,ex,
    (CalibrationCoverage.bundleIff H).mpr ok,
    p,?_,?_⟩
  · intro m hm M π hπ x t y Q ha
    exact mdl_variational_hierarchy_exact hm
      (hubCode M π hπ x t y) Q ha
  · have hb : 0 < H.banks :=
      of_decide_eq_true
        (List.all_eq_true.mp
          (show family.all
            (fun X => decide (0 < X.banks)) =
              true by decide) H h)
    have hd := (dimensions ok).2.1
    simp only [ledger, deriveLedger,
      rowBytes, l4AlignedPolicy]
    positivity

/-- A finite binary prefix code uses at most one unit of Kraft mass. -/
theorem kraft {Y : Type} (B : Packet Y) :
    ∑ s ∈ B.words, (1/2 : ℝ) ^ s.length ≤ 1 := by
  suffices aux : ∀ (d : ℕ) (S : Finset (List Bool)),
      (∀ s ∈ S, s.length ≤ d) →
      (∀ s ∈ S, ∀ t ∈ S, s <+: t → s = t) →
      ∑ s ∈ S, (1/2 : ℝ) ^ s.length ≤ 1 from
    aux (B.words.sup List.length) B.words (fun _ h => le_sup h) B.pf
  intro d
  induction d with
  | zero =>
    intro S hd _
    have sub : S ⊆ {[]} := fun s hs =>
      mem_singleton.mpr (List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero (hd s hs)))
    exact (sum_le_sum_of_subset_of_nonneg sub (fun _ _ _ => by positivity)).trans (by simp)
  | succ d ih =>
    intro S hd pf
    by_cases h : [] ∈ S
    · have e : S = {[]} := by
        ext s
        exact ⟨fun hs => mem_singleton.mpr (pf _ h _ hs List.nil_prefix).symm,
          fun hs => (mem_singleton.mp hs).symm ▸ h⟩
      simp [e]
    have half (b : Bool) :
        ∑ s ∈ S with s.headD false = b, (1/2 : ℝ) ^ s.length ≤ 1/2 := by
      have inj : Function.Injective (List.cons b) := fun _ _ e => (List.cons.inj e).2
      let T := S.preimage (List.cons b) inj.injOn
      have mem (s) : s ∈ T ↔ b :: s ∈ S := mem_preimage
      have he : S.filter (fun s => s.headD false = b) = T.image (List.cons b) := by
        ext s
        cases s with
        | nil => simp [h]
        | cons a s =>
          by_cases ha : a = b
          · subst a
            simp [mem]
          · simp [ha, Ne.symm ha]
      have ht := ih T (fun s hs => Nat.le_of_succ_le_succ (hd _ ((mem s).mp hs)))
        (fun s hs t ht hp => (List.cons.inj (pf _ ((mem s).mp hs) _ ((mem t).mp ht)
          (List.cons_prefix_cons.mpr ⟨rfl,hp⟩))).2)
      rw [he, sum_image inj.injOn]
      simp only [List.length_cons, pow_succ, ← sum_mul]
      exact mul_le_of_le_one_left (by norm_num) ht
    rw [← sum_fiberwise S (fun s => s.headD false), Fintype.sum_bool]
    linarith [half true, half false]

/-- Some word in any nonempty packet pays at least the log-cardinality in bits. -/
theorem kraft_bits {Y : Type} (B : Packet Y) (h : B.words.Nonempty) :
    ∃ s ∈ B.words, bits (Real.log B.words.card) ≤ (s.length : ℝ) := by
  obtain ⟨s,hs,hm⟩ := exists_max_image B.words List.length h
  have he : ∑ _ ∈ B.words, (1/2 : ℝ) ^ s.length ≤ 1 :=
    (sum_le_sum fun t ht => pow_le_pow_of_le_one (by norm_num) (by norm_num)
      (hm t ht)).trans (kraft B)
  rw [sum_const, nsmul_eq_mul, div_pow, one_pow, ← mul_div_assoc, mul_one,
    div_le_iff₀ (by positivity), one_mul] at he
  have hp : (0 : ℝ) < B.words.card := by exact_mod_cast card_pos.mpr h
  refine ⟨s,hs,(div_le_iff₀ (Real.log_pos (by norm_num : (1:ℝ) < 2))).mpr ?_⟩
  rw [← Real.log_pow]
  exact Real.log_le_log hp he

/-- Four leaves with the identity decoder on binary words. -/
def completePacket : Packet (List Bool) where
  words := {[false], [true,false], [true,true,false], [true,true,true]}
  dec := some
  pf := by
    intro s hs t ht
    simp only [mem_insert, mem_singleton] at hs ht
    rcases hs with rfl|rfl|rfl|rfl <;> rcases ht with rfl|rfl|rfl|rfl <;> decide
  valid s _ := ⟨s,rfl⟩

/-- The four leaves have three distinct lengths and saturate Kraft's bound. -/
theorem kraft_complete :
    completePacket.words.card = 4 ∧
    completePacket.words.image List.length = {1,2,3} ∧
    ∑ s ∈ completePacket.words, (1/2 : ℝ) ^ s.length = 1 := by
  refine ⟨by decide, by decide, ?_⟩
  norm_num [completePacket, sum_insert]

/-- The original indices represented by cell `j`. -/
def cell {k : ℕ} (f : Fin n → Fin k) (j : Fin k) :=
  univ.filter fun i => f i = j

/-- The law of the merged index. -/
def push {k : ℕ} (f : Fin n → Fin k) (q : Law n) : Law k where
  p j := ∑ i ∈ cell f j, q.p i
  nn _ := sum_nonneg fun i _ => q.nn i
  mass := (sum_fiberwise univ f q.p).trans q.mass

/-- A positive prior gives every cell of a surjection positive mass. -/
theorem push_pos {k : ℕ} {f : Fin n → Fin k} (hf : Function.Surjective f)
    {π : Law n} (hp : ∀ i, 0 < π.p i) (j : Fin k) : 0 < (push f π).p j := by
  obtain ⟨i,hi⟩ := hf j
  exact sum_pos (fun a _ => hp a) ⟨i,mem_filter.mpr ⟨mem_univ _,hi⟩⟩

/-- Expectations of cell observables can be taken before merging. -/
theorem push_sum {k : ℕ} (f : Fin n → Fin k) (q : Law n) (g : Fin k → ℝ) :
    ∑ j, (push f q).p j * g j = ∑ i, q.p i * g (f i) := by
  rw [← sum_fiberwise univ f (fun i => q.p i * g (f i))]
  refine sum_congr rfl fun j _ => ?_
  change (∑ i ∈ cell f j, q.p i) * g j = _
  rw [sum_mul]
  exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]

/-- Conditioning on a positive-mass cell, extended by zero off the cell. -/
def givenCell {k : ℕ} (f : Fin n → Fin k) (q : Law n) (j : Fin k)
    (h : 0 < (push f q).p j) : Law n where
  p i := if f i = j then q.p i / (push f q).p j else 0
  nn i := by
    split
    · exact div_nonneg (q.nn i) h.le
    · exact le_rfl
  mass := by
    rw [← sum_filter, ← sum_div]
    exact div_self h.ne'

/-- Totalized conditional divergence in nats, defined as zero on a posterior-null cell.
Agrees with finite conditional KL whenever `π` covers the support of `q` on cell `j`
(in particular whenever `∀ i, 0 < π.p i`). -/
def fiberKL {k : ℕ} (f : Fin n → Fin k) (q π : Law n) (j : Fin k)
    (hp : 0 < (push f π).p j) : ℝ :=
  if h : 0 < (push f q).p j then D (givenCell f q j h) (givenCell f π j hp).p else 0

/-- Average conditional divergence for a merge under a positive prior. -/
def saving {k : ℕ} (f : Fin n → Fin k) (hf : Function.Surjective f)
    (q π : Law n) (hp : ∀ i, 0 < π.p i) :=
  ∑ j, (push f q).p j * fiberKL f q π j (push_pos hf hp j)

/-- Gibbs' inequality when the second law covers the support of the first. -/
theorem D_nonneg (q p : Law n) (hs : ∀ i, 0 < q.p i → 0 < p.p i) :
    0 ≤ D q p.p := by
  have h (i) : q.p i - p.p i ≤ q.p i * Real.log (q.p i / p.p i) := by
    rcases (q.nn i).eq_or_lt with e|e
    · rw [← e, zero_mul, zero_sub]
      exact neg_nonpos.mpr (p.nn i)
    have t := hs i e
    have a := Real.log_le_sub_one_of_pos (div_pos t e)
    rw [Real.log_div t.ne' e.ne'] at a
    have b := mul_le_mul_of_nonneg_left a e.le
    rw [mul_sub, mul_sub, mul_div_cancel₀ _ e.ne'] at b
    rw [Real.log_div e.ne' t.ne']
    linarith
  have u := sum_le_sum (s := univ) fun i _ => h i
  rw [sum_sub_distrib, q.mass, p.mass, sub_self] at u
  exact u

/-- The information saved by forgetting the within-cell index is nonnegative. -/
theorem saving_nonneg {k : ℕ} {f : Fin n → Fin k} (hf : Function.Surjective f)
    (q π : Law n) (hp : ∀ i, 0 < π.p i) : 0 ≤ saving f hf q π hp := by
  refine sum_nonneg fun j _ => mul_nonneg ((push f q).nn j) ?_
  unfold fiberKL
  split
  · apply D_nonneg
    intro i hi
    by_cases e : f i = j
    · simpa [givenCell,e] using div_pos (hp i) (push_pos hf hp j)
    · simp [givenCell,e] at hi
  · exact le_rfl

/-- Each cell's contribution is its marginal term plus its weighted conditional KL. -/
theorem cell_chain {k : ℕ} (f : Fin n → Fin k) (q π : Law n)
    (hp : ∀ i, 0 < π.p i) (j : Fin k) (hj : 0 < (push f π).p j) :
    ∑ i ∈ cell f j, q.p i * Real.log (q.p i / π.p i) =
      (push f q).p j * Real.log ((push f q).p j / (push f π).p j) +
      (push f q).p j * fiberKL f q π j hj := by
  rcases ((push f q).nn j).eq_or_lt with h|h
  · have hz := (sum_eq_zero_iff_of_nonneg (s := cell f j)
      (fun i _ => q.nn i)).mp h.symm
    rw [← h, zero_mul, zero_mul, zero_add]
    exact sum_eq_zero fun i hi => by rw [hz i hi, zero_mul]
  have he : fiberKL f q π j hj =
      ∑ i ∈ cell f j, q.p i / (push f q).p j *
        Real.log ((q.p i / (push f q).p j) / (π.p i / (push f π).p j)) := by
    simp only [fiberKL, h, dite_true, D, cell, sum_filter]
    refine sum_congr rfl fun i _ => ?_
    by_cases e : f i = j <;> simp [givenCell,e]
  rw [he, mul_sum]
  conv_rhs => lhs; lhs; change ∑ i ∈ cell f j, q.p i
  rw [sum_mul, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [← mul_assoc, mul_div_cancel₀ _ h.ne']
  rcases (q.nn i).eq_or_lt with a|a
  · simp [← a]
  rw [Real.log_div (div_pos a h).ne' (div_pos (hp i) hj).ne',
    Real.log_div a.ne' (hp i).ne', Real.log_div h.ne' hj.ne',
    Real.log_div a.ne' h.ne', Real.log_div (hp i).ne' hj.ne']
  ring

/-- KL chain rule in nats for a surjection, allowing zero posterior masses. -/
theorem kl_chain {k : ℕ} {f : Fin n → Fin k} (hf : Function.Surjective f)
    (q π : Law n) (hp : ∀ i, 0 < π.p i) :
    D q π.p = D (push f q) (push f π).p + saving f hf q π hp := by
  unfold D saving
  rw [← sum_fiberwise univ f (fun i => q.p i * Real.log (q.p i / π.p i)),
    ← sum_add_distrib]
  exact sum_congr rfl fun j _ => cell_chain f q π hp j (push_pos hf hp j)

/-- Exact free-energy change in nats, including distortion and prior mismatch. -/
theorem mdl_transport {k : ℕ} {f : Fin n → Fin k} (hf : Function.Surjective f)
    (d : Code n) (c : Code k) (q : Law n) :
    F c (push f q) - F d q =
      (∑ i, q.p i * (Real.log (d.lik i) - Real.log (c.lik (f i)))) -
      saving f hf q d.prior d.pos +
      ∑ j, (push f q).p j * Real.log ((push f d.prior).p j / c.prior.p j) := by
  have e : D (push f q) c.prior.p = D (push f q) (push f d.prior).p +
      ∑ j, (push f q).p j * Real.log ((push f d.prior).p j / c.prior.p j) := by
    unfold D
    rw [← sum_add_distrib]
    refine sum_congr rfl fun j _ => ?_
    rcases ((push f q).nn j).eq_or_lt with h|h
    · simp [← h]
    have p := push_pos hf d.pos j
    rw [Real.log_div h.ne' (c.pos j).ne', Real.log_div h.ne' p.ne',
      Real.log_div p.ne' (c.pos j).ne']
    ring
  unfold F
  rw [e, kl_chain hf q d.prior d.pos, push_sum f q (fun j => Real.log (c.lik j))]
  simp only [mul_sub, sum_sub_distrib]
  ring

/-- With induced prior and preserved likelihood, the gap is exactly the saving. -/
theorem mdl_merge {k : ℕ} {f : Fin n → Fin k} (hf : Function.Surjective f)
    (d : Code n) (c : Code k) (q : Law n)
    (hp : c.prior = push f d.prior) (hl : ∀ i, d.lik i = c.lik (f i)) :
    F d q - F c (push f q) = saving f hf q d.prior d.pos ∧
    F c (push f q) ≤ F d q := by
  have e : F d q - F c (push f q) = saving f hf q d.prior d.pos := by
    unfold F
    rw [hp, kl_chain hf q d.prior d.pos, push_sum f q (fun j => Real.log (c.lik j))]
    simp only [hl]
    ring
  exact ⟨e, sub_nonneg.mp (e.symm ▸ saving_nonneg hf q d.prior d.pos)⟩

/-- Merge the first two hypotheses and retain the third separately. -/
def merge32 : Fin 3 → Fin 2 := ![0,0,1]

/-- Both cells are represented. -/
theorem merge32_onto : Function.Surjective merge32 := by
  intro j
  fin_cases j
  · exact ⟨0,rfl⟩
  · exact ⟨2,rfl⟩

/-- Uniform prior and two distinct cell likelihoods. -/
def dense32 : Code 3 where
  prior := ⟨fun _ => 1/3, fun _ => by norm_num, by norm_num⟩
  pos _ := by norm_num
  lik i := exampleCode.lik (merge32 i)
  valid i := exampleCode.valid _

/-- The induced prior with the same cell likelihoods. -/
def merged32 : Code 2 :=
  ⟨push merge32 dense32.prior, push_pos merge32_onto dense32.pos,
    exampleCode.lik, exampleCode.valid⟩

/-- Unequal weights on the two colliding hypotheses. -/
def q32 : Law 3 :=
  ⟨![1/2,1/4,1/4], by intro i; fin_cases i <;> norm_num,
    by norm_num [Fin.sum_univ_succ]⟩

/-- This collision strictly decreases both KL and variational free energy. -/
theorem saving_strict :
    0 < saving merge32 merge32_onto q32 dense32.prior dense32.pos ∧
    F merged32 (push merge32 q32) < F dense32 q32 := by
  have h := Real.log_lt_log (by norm_num : (0:ℝ) < (9/8)^3)
    (by norm_num : ((9:ℝ)/8)^3 < (3/2)^2 * (3/4))
  rw [Real.log_mul (by norm_num) (by norm_num), Real.log_pow, Real.log_pow] at h
  have s : 0 < saving merge32 merge32_onto q32 dense32.prior dense32.pos := by
    have e := kl_chain merge32_onto q32 dense32.prior dense32.pos
    rw [← (sub_eq_iff_eq_add'.mpr e)]
    simp only [D, push, cell, sum_filter]
    norm_num [merge32, dense32, q32, Fin.sum_univ_succ] at h ⊢
    linarith
  exact ⟨s, sub_pos.mp ((mdl_merge merge32_onto dense32 merged32 q32 rfl
    (fun _ => rfl)).1.symm ▸ s)⟩

/-- Merge by averaging likelihoods within each cell under the conditional prior. -/
def meanCode {k : ℕ} {f : Fin n → Fin k} (hf : Function.Surjective f) (d : Code n) :
    Code k where
  prior := push f d.prior
  pos := push_pos hf d.pos
  lik j := (∑ i ∈ cell f j, joint d i) / (push f d.prior).p j
  valid j := by
    have p := push_pos hf d.pos j
    obtain ⟨i,hi⟩ := hf j
    refine ⟨div_pos (sum_pos (fun a _ => mul_pos (d.pos a) (d.valid a).1)
      ⟨i,mem_filter.mpr ⟨mem_univ _,hi⟩⟩) p, (div_le_one p).mpr ?_⟩
    exact sum_le_sum fun a _ => mul_le_of_le_one_right (d.prior.nn a) (d.valid a).2

/-- Averaging preserves evidence and pushes the Bayes posterior forward. The exact
free-energy drop is the conditional divergence relative to that posterior. -/
theorem mean_merge {k : ℕ} {f : Fin n → Fin k} (hf : Function.Surjective f)
    (hn : 0 < n) (d : Code n) (q : Law n) :
    let c := meanCode hf d
    Z c = Z d ∧ F c (push f q) ≤ F d q ∧
    ∃ (r : Law n) (hr : ∀ i, 0 < r.p i), r.p = post d ∧ (push f r).p = post c ∧
      F d q - F c (push f q) = saving f hf q r hr := by
  intro c
  have hj (j) : joint c j = ∑ i ∈ cell f j, joint d i :=
    mul_div_cancel₀ _ (push_pos hf d.pos j).ne'
  have he : Z c = Z d := (sum_congr rfl (fun j _ => hj j)).trans (sum_fiberwise univ f _)
  have hz : 0 < Z d := sum_pos (fun i _ => mul_pos (d.pos i) (d.valid i).1)
    ⟨⟨0,hn⟩,mem_univ _⟩
  have hr (i) : 0 < post d i := div_pos (mul_pos (d.pos i) (d.valid i).1) hz
  let r : Law n := ⟨post d,fun i => (hr i).le, by
    unfold post
    rw [← sum_div]
    exact div_self hz.ne'⟩
  have ep : (push f r).p = post c := by
    funext j
    rw [post, hj, he, sum_div]
    rfl
  have hk : 0 < k := Nat.zero_lt_of_lt (f ⟨0,hn⟩).isLt
  have gap : F d q - F c (push f q) = saving f hf q r hr := by
    rw [(gibbs hn d q).1, (gibbs hk c (push f q)).1, he, ← ep,
      show post d = r.p from rfl, kl_chain hf q r hr]
    ring
  exact ⟨he,sub_nonneg.mp ((saving_nonneg hf q r hr).trans_eq gap.symm),r,hr,rfl,ep,gap⟩

/-- A permutation matrix with a negative sign in each column whose bit is true. -/
def signedProgram (σ : Equiv.Perm (Fin n)) (z : Fin n → Bool) :
    Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => if i = σ j then (if z j then -1 else 1) else 0

/-- A basis input reads the column bit and moves to the permuted coordinate. -/
theorem signedProgram_mulVec_basis (σ : Equiv.Perm (Fin n)) (z : Fin n → Bool) (j : Fin n) :
    (signedProgram σ z).mulVec (Pi.single j 1) =
      Pi.single (σ j) (if z j then -1 else 1) := by
  rw [Matrix.mulVec_single_one]
  funext i
  simp [Pi.single_apply, signedProgram]

/-- The signed columns are orthonormal. -/
theorem signedProgram_transpose_mul_self (σ : Equiv.Perm (Fin n)) (z : Fin n → Bool) :
    (signedProgram σ z).transpose * signedProgram σ z = 1 := by
  ext i j
  rw [Matrix.mul_apply, sum_eq_single (σ i)]
  · by_cases h : i = j
    · subst j
      cases e : z i <;> simp [signedProgram, e]
    · simp [signedProgram, h]
  · intro a _ ha
    simp [signedProgram, ha]
  · simp

/-- Each sign can be recovered at its prescribed row. -/
theorem signedProgram_bit_injective (σ : Equiv.Perm (Fin n)) :
    Function.Injective (signedProgram σ) := by
  intro z w h
  funext j
  have e := congrArg (fun A : Matrix (Fin n) (Fin n) ℝ => A (σ j) j) h
  cases hz : z j <;> cases hw : w j <;> first | rfl | norm_num [signedProgram, hz, hw] at e

/-- The signed program has full rank. -/
theorem signedProgram_rank (σ : Equiv.Perm (Fin n)) (z : Fin n → Bool) :
    (signedProgram σ z).rank = n := by
  have h := Matrix.rank_mul_le_right (signedProgram σ z).transpose (signedProgram σ z)
  rw [signedProgram_transpose_mul_self, Matrix.rank_one, Fintype.card_fin] at h
  exact le_antisymm (by simpa using (signedProgram σ z).rank_le_card_width) h

open Chord.V67 in
/-- Orthogonally transforming the residual by the transpose preserves its Euclidean action
norms. -/
theorem signedProgram_residual (σ : Equiv.Perm (Fin n)) (z : Fin n → Bool)
    (B : Rect n n) (x : Vec n) :
    let A := signedProgram σ z
    ‖(1 - A.transpose * B).toEuclideanLin x‖ = ‖(A - B).toEuclideanLin x‖ := by
  intro A
  have h : A.transpose * A = 1 := signedProgram_transpose_mul_self σ z
  have g : A * A.transpose = 1 := mul_eq_one_comm.mp h
  rw [show 1 - A.transpose * B = A.transpose * (A - B) by rw [Matrix.mul_sub, h],
    toEuclideanLin_mul]
  have e (y : Vec n) : ‖A.transpose.toEuclideanLin y‖ ^ 2 = ‖y‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq, toEuclideanLin_adjoint, Matrix.transpose_transpose,
      ← toEuclideanLin_mul, g, toEuclideanLin_one, real_inner_self_eq_norm_sq]
  exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp (e _)

open Chord.V67 in
/-- Squared Frobenius error for any approximation of rank at most `r`. -/
theorem signedProgram_frob_lower (σ : Equiv.Perm (Fin n)) (z : Fin n → Bool)
    {r : ℕ} {B : Rect n n} (hb : B.rank ≤ r) (hr : r ≤ n) :
    (n : ℝ) - r ≤ frobSqRect (signedProgram σ z - B) := by
  have h := (Matrix.rank_mul_le_right (signedProgram σ z).transpose B).trans hb
  refine (rank_identity_frob_lower h hr).trans_eq ?_
  let b := EuclideanSpace.basisFun (Fin n) ℝ
  rw [← sum_norm_sq_orthonormalBasis_eq_frobSqRect _ b,
    ← sum_norm_sq_orthonormalBasis_eq_frobSqRect _ b]
  exact sum_congr rfl fun i _ => congrArg (fun t : ℝ => t ^ 2)
    (signedProgram_residual σ z B (b i))

open Chord.V67 in
/-- A rank-deficient approximation has operator error at least one. -/
theorem signedProgram_op_lower (σ : Equiv.Perm (Fin n)) (z : Fin n → Bool)
    {B : Rect n n} (hb : B.rank < n) : 1 ≤ opNormRect (signedProgram σ z - B) := by
  have h := (Matrix.rank_mul_le_right (signedProgram σ z).transpose B).trans_lt hb
  refine (rank_deficient_identity_op_lower h).trans
    ((opNormRect_le_iff (opNormRect_nonneg _)).mpr fun x => ?_)
  exact (signedProgram_residual σ z B x).trans_le (opNormRect_mulVec_le _ x)

/-- Cyclic program 1010 and its rank-two approximation bounds. -/
theorem signedProgram_1010 :
    let A := signedProgram (finRotate 4) ![true,false,true,false]
    A = !![0,0,0,1; -1,0,0,0; 0,1,0,0; 0,0,-1,0] ∧ A.rank = 4 ∧
    ∀ B : Chord.V67.Rect 4 4, B.rank ≤ 2 →
      2 ≤ Chord.V67.frobSqRect (A - B) ∧ 1 ≤ Chord.V67.opNormRect (A - B) := by
  intro A
  refine ⟨?_, signedProgram_rank _ _, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> rfl
  · intro B hb
    refine ⟨?_, signedProgram_op_lower _ _ (hb.trans_lt (by decide))⟩
    have h := signedProgram_frob_lower (finRotate 4) ![true,false,true,false] hb (by decide)
    norm_num at h
    exact h

/-- One supervised prediction at a specified position in a context. -/
structure Observation (H : HubSpec) where
  /-- Token stream presented to the model. -/
  ctx : Context H.vocab
  /-- Position at which logits are read. -/
  time : ℕ
  /-- Observed target token. -/
  label : Fin H.vocab

/-- Product of the executable model's probabilities for the supplied observations. -/
def datasetLikelihood {H : HubSpec} {N : ℕ} (M : HubModel H)
    (X : Fin N → Observation H) :=
  ∏ j, semantics M.net (X j).ctx (X j).time (X j).label

/-- A ready hub has at least two tokens, so a nonempty product lies strictly between zero and one. -/
theorem datasetLikelihood_valid {H : HubSpec} {N : ℕ} (hN : 0 < N)
    (M : HubModel H) (X : Fin N → Observation H) :
    0 < datasetLikelihood M X ∧ datasetLikelihood M X < 1 := by
  have hv := (dimensions M.ok).2.2.1
  have : Nontrivial (Fin H.vocab) :=
    Fintype.one_lt_card_iff_nontrivial.mp (by simpa using hv)
  have bounds (x : Observation H) :
      0 < semantics M.net x.ctx x.time x.label ∧ semantics M.net x.ctx x.time x.label < 1 := by
    obtain ⟨p,s⟩ := normalized M.net x.ctx x.time (Nat.zero_lt_of_lt hv)
    obtain ⟨a,ha⟩ := exists_ne x.label
    refine ⟨p _, ?_⟩
    rw [← s, ← add_sum_erase _ _ (mem_univ x.label)]
    exact lt_add_of_pos_right _ (sum_pos (fun i _ => p i)
      ⟨a,mem_erase.mpr ⟨ha,mem_univ _⟩⟩)
  refine ⟨prod_pos fun j _ => (bounds (X j)).1, ?_⟩
  exact (prod_lt_prod_of_nonempty₀ (g := fun _ => (1 : ℝ))
    (fun j _ => (bounds (X j)).1) (fun j _ => (bounds (X j)).2)
    ⟨⟨0,hN⟩,mem_univ _⟩).trans_eq prod_const_one

/-- Code on executable hypotheses for a nonempty supervised dataset. -/
def datasetCode {H : HubSpec} {N : ℕ} (hN : 0 < N) (M : Fin n → HubModel H)
    (π : Law n) (hp : ∀ i, 0 < π.p i) (X : Fin N → Observation H) : Code n where
  prior := π
  pos := hp
  lik i := datasetLikelihood (M i) X
  valid i := (datasetLikelihood_valid hN (M i) X).imp_right le_of_lt

/-- Finite variational hierarchy for nonempty datasets on a hub. -/
def DatasetMDL (H : HubSpec) : Prop :=
  ∀ {m N : ℕ}, 0 < m → ∀ (hN : 0 < N) (M : Fin m → HubModel H)
    (π : Law m) (hp : ∀ i, 0 < π.p i) (X : Fin N → Observation H)
    (Q : Finset (Law m)), (∀ i, atom i ∈ Q) →
    let c := datasetCode hN M π hp X
    ∃ q ∈ Q, (∀ r ∈ Q, F c q ≤ F c r) ∧
      F c q = -Real.log (Z c) + D q (post c) ∧
      -Real.log (Z c) ≤ F c q ∧
      ∀ i, F c q ≤ -Real.log (joint c i)

/-- The dataset hierarchy follows from the finite variational theorem. -/
theorem dataset_mdl (H : HubSpec) : DatasetMDL H := by
  intro m N hm hN M π hp X Q ha
  exact mdl_variational_hierarchy_exact hm (datasetCode hN M π hp X) Q ha

/-- Each family member admits distinct models and observations. Duplicating the first
model and then merging its two indices strictly reduces free energy for `q32`. -/
theorem sevenDatasetMDL :
    ∀ H ∈ family, DatasetMDL H ∧
    ∃ (M : Fin 2 → HubModel H) (X : Fin 2 → Observation H),
      M 0 ≠ M 1 ∧ X 0 ≠ X 1 ∧
      F (datasetCode (by decide) M merged32.prior merged32.pos X) (push merge32 q32) <
      F (datasetCode (by decide) (M ∘ merge32) dense32.prior dense32.pos X) q32 := by
  intro H h
  obtain ⟨_,_,_,T,S,i,j,hl,_,_,hk,_⟩ := sevenExecutableBridge H h
  have hij : i ≠ j := by
    intro e
    subst j
    exact (lt_irrefl _) hl
  have hts : T ≠ S := by
    intro e
    subst S
    have hv := Nat.zero_lt_of_lt i.isLt
    simp [ExecutableHub.loss, Chord.V70.klSoftmax,
      div_self (Chord.V67.softmaxVec_pos hv _ _).ne'] at hk
  let M : Fin 2 → HubModel H := ![T,S]
  let X : Fin 2 → Observation H := ![⟨fun _ => i,0,i⟩,⟨fun _ => j,0,j⟩]
  refine ⟨dataset_mdl H,M,X,hts,fun e => hij (congrArg Observation.label e),?_⟩
  have e := (mdl_merge merge32_onto
    (datasetCode (by decide) (M ∘ merge32) dense32.prior dense32.pos X)
    (datasetCode (by decide) M merged32.prior merged32.pos X) q32 rfl (fun _ => rfl)).1
  exact sub_pos.mp (saving_strict.1.trans_eq e.symm)

end

end Chord.V80.KolmogorovUniversalHubBridge
