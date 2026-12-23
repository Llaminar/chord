-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.ClosMonarch
import Chord.ATGWeightTransportV70
import Chord.BlackBoxSkillRecreationBoundsV80
import Chord.DLSSDistillationSpeedupV80

import Mathlib.Analysis.Matrix.Normed
import Mathlib.RingTheory.AlgebraicIndependent.TranscendenceBasis
import Chord.NGramTrainingBoundsV72

namespace Chord.V80.Clos3BB

open Chord.V67 Chord.V70 ParetoHub DenseAttentionBridge ExecutableHub
open DecodeRegimeOptimization NativeMTPKernel BlackBoxSkillRecreation

noncomputable section

open Finset Chord.V73.UnifiedRep Chord.V73.OneShotQwen35
/-- One shared residual basis, with both interfaces charged separately. -/
def Fits (a b : ℕ) (W : Rect (b*a) (b*a)) : Prop :=
  ∃ (Q : Rect (b*a) (b*a)), ∃ A D B,
    Q.transpose * Q = 1 ∧
    Q.transpose * W * Q = closDense A D B

/-- End-to-end equality for all input panels and all readouts. -/
theorem sandwich {a b n v : ℕ} {W : Rect (b*a) (b*a)}
    (h : Fits a b W) (R : Rect v (b*a)) (E : Rect (b*a) n) :
    ∃ (Q : Rect (b*a) (b*a)), ∃ A D B,
      Q.transpose * Q = 1 ∧
      (R * Q) * closDense A D B * (Q.transpose * E) =
        R * W * E := by
  obtain ⟨Q,A,D,B,hq,hw⟩ := h
  have hr : Q * Q.transpose = 1 := mul_eq_one_comm.mp hq
  refine ⟨Q,A,D,B,hq,?_⟩
  rw [← hw, ← Matrix.mul_assoc (R * Q) (Q.transpose * W) Q,
    ← Matrix.mul_assoc (R * Q) Q.transpose W,
    Matrix.mul_assoc R Q, hr, Matrix.mul_one,
    Matrix.mul_assoc (R * W) Q,
    ← Matrix.mul_assoc Q, hr, Matrix.one_mul]

/-- Blockwise outer changes can be absorbed without widening. -/
theorem absorb {a b : ℕ}
    (A B U V : Fin b → Rect a a)
    (D : Fin a → Rect b b) (i j : Fin b) :
    U i * blockExtract (closDense A D B) i j * V j =
      blockExtract
        (closDense (fun t => A t * V t) D
          (fun t => U t * B t)) i j := by
  simp only [blockExtract_closDense, Matrix.mul_assoc]

/-- A shared readout of two Hub feature groups computes a quadratic program. -/
theorem pair {d : ℕ} (R : Rect d d) (x : Fin d → ℝ) :
    ExecutableHub.swigluOut (⟨1,1,R⟩ : Feature d d) x +
    ExecutableHub.swigluOut (⟨-1,-1,R⟩ : Feature d d) x =
    lin R (fun i => x i ^ 2) := by
  have h : lin (1 : Rect d d) x = x := Matrix.one_mulVec x
  have k : lin (-1 : Rect d d) x = -x := by
    change (- (1 : Rect d d)).mulVec x = -x
    rw [Matrix.neg_mulVec, Matrix.one_mulVec]
  simp only [ExecutableHub.swigluOut, h, k, ← map_add]
  apply congrArg (lin R)
  funext i
  simp only [Pi.add_apply, Pi.neg_apply, swigluScalar]
  linear_combination x i * siluAct_sub_neg (x i)

/-- The simulator may have a different width and layer count. -/
theorem output {G H : HubSpec} (T : HubModel G) (S : HubModel H)
    {v n : ℕ} (tv : Fin G.vocab ≃ Fin v)
    (sv : Fin H.vocab ≃ Fin v)
    (hv : 0 < v)
    (ct : Fin n → Context G.vocab)
    (cs : Fin n → Context H.vocab)
    (t : Fin n → ℕ) (P : Rect v n) (b : Fin n → ℝ)
    (ht : ∀ i j,
      evalLogits T.net (ct j) (t j) (tv.symm i) = P i j)
    (hs : ∀ i j,
      evalLogits S.net (cs j) (t j) (sv.symm i) =
        b j + P i j) :
    ∀ j, klSoftmax
      (evalLogits T.net (ct j) (t j) ∘ tv.symm)
      (evalLogits S.net (cs j) (t j) ∘ sv.symm) = 0 := by
  intro j
  exact (Chord.V73.UnifiedRep.zeroKLIffShift hv _ _).mpr
    ⟨b j,fun i => by simp only [Function.comp_apply,ht,hs]⟩

/-- A strict, attained fixed-coordinate obstruction with a free-basis solution. -/
theorem separation :
    (∀ A D B, 1 - 1 / Real.sqrt 2 ≤
      opNormRect (closSepTarget - closDense A D B)^2) ∧
    (∃ A D B,
      opNormRect (closSepTarget - closDense A D B)^2 =
        1 - 1 / Real.sqrt 2) ∧
    Fits 2 2 closSepTarget := by
  obtain ⟨l,u,q,_⟩ := clos3_cross_block_separation_sharp
  exact ⟨l,u,q⟩

/-- Universal stable lower bound from an annihilating scalar witness. -/
theorem hard {a b : ℕ} (W : Rect (b*a) (b*a))
    (p : Rect (b*a) (b*a) → ℝ) {L : ℝ} (hl : 0 < L)
    (zero : ∀ C, Fits a b C → p C = 0)
    (lip : ∀ C, Fits a b C →
      |p W - p C| ≤ L * opNormRect (W-C))
    (C : Rect (b*a) (b*a)) (hc : Fits a b C) :
    |p W| / L ≤ opNormRect (W-C) := by
  rw [div_le_iff₀ hl, mul_comm,
    ← sub_zero (p W), ← zero C hc]
  exact lip C hc

/-- Scalar certificate for a leg with decay, bounded updates and radius R. -/
theorem leg {s r u x y : ℝ} (hs : 0 ≤ s) (hx : x ≤ r)
    (hu : u ≤ (1-s)*r) (step : y ≤ s*x+u) :
    y ≤ r := by
  nlinarith [mul_le_mul_of_nonneg_left hx hs]

/-- Continuous losses attain their minimum on nonempty compact domains. -/
theorem attain {X : Type} [TopologicalSpace X] {K : Set X}
    (hc : IsCompact K) (hn : K.Nonempty)
    {f : X → ℝ} (hf : ContinuousOn f K) :
    ∃ x ∈ K, IsMinOn f K x :=
  hc.exists_isMinOn hn hf

/-- A price certificate carries positive sampling scale and nonnegative floor. -/
structure Curve where
  /-- Normalized loss floor. -/
  base : ℝ
  /-- Scale per square root of an independent unit. -/
  scale : ℝ
  /-- Admissible floor. -/
  low : 0 ≤ base
  /-- Avoids a spurious zero price. -/
  pos : 0 < scale

/-- Compare a certified student upper bound with a competitor lower bound. -/
theorem beats (r : Curve) {c d a : ℝ} {q : ℕ}
    (u : c ≤ r.base + r.scale / Real.sqrt q)
    (l : 1-a < d)
    (hf : r.base < 1-a)
    (budget :
      ⌈BlackBoxSkillRecreation.price r.scale
        (a+r.base)⌉₊ ≤ q) :
    c < d :=
  lt_of_le_of_lt
    (u.trans (((cdInverse r.pos r.base a q).mpr
      ⟨hf,budget⟩).2)) l

/-- Any underprovisioned fact code has a failing word. -/
theorem miss {n a d b r : ℕ} (ha : 0 < a)
    (save : Word n a → Word b 2 × Word r 2)
    (read : Word b 2 × Word r 2 → Word n a)
    (cut :
      2^(b+r) *
        (∑ k ∈ Finset.range (d+1),
          n.choose k * (a-1)^k) < a^n) :
    ∃ x,
      d < (Finset.univ.filter
        fun i => x i ≠ read (save x) i).card := by
  by_contra! h
  exact cut.not_ge (boundedFactCut ha save read h).1

/-- Witnesses for price, cutoff, matched storage, and both student sizes. -/
theorem sanity :
    (∀ q, cdMeets 4 0 (19/20) q ↔ 6400 ≤ q) ∧
    (∀ q, ¬ cdMeets 4 (1/20) (19/20) q) ∧
    (let d := 3584
     let p := d * (2*32+112)
     let f := 9*p
     let a := 152064*d +
       28*(2*d*(d+512)+f+d+1024) + 57*d
     f = 3*d*528 ∧ 6*p+8*236544 = f ∧
       a = 1526371840 ∧
       a + 152064*d + 28*d = 2071469568) := by
  refine ⟨fun q => ?_,fun q => ?_,by decide⟩
  · rw [cdInverse (by norm_num : (0:ℝ) < 4)]
    norm_num [BlackBoxSkillRecreation.price]
  · rw [cdInverse (by norm_num : (0:ℝ) < 4)]
    norm_num

/-- Erased Qwen-width student backbone.
Side tables and physical storage need separate ledgers. -/
def shell (tied : Bool) : HubSpec :=
  ⟨1,3584,152064,28,
    (List.replicate 28
      [Op.readKV .full, denseFF 3584 10752]).flatten,
    [],tied,152064,[],0,4096,true⟩

/-- Structural readiness is independent of tying in these examples. -/
theorem shells (t : Bool) :
    ready (shell t) = true ∧
    Nonempty (HubModel (shell t)) := by
  have h : ready (shell t) = true := by
    cases t <;> decide
  exact ⟨h,readyRealizable _ h⟩

/-- A width-indexed native diagonal family and acquisition law. -/
def Law (G : HubSpec) : Prop :=
  cdTeacherLaw G.vocab ∧
  ∃ b : ℕ, G.d = b*32 ∧ 64+b < G.d ∧
    ∀ z : Fin (b*32) → ℝ,
      Fits 32 b (Matrix.diagonal z)

/-- Every named schedule has a compressed linear family and a certified plan. -/
theorem seven (G : HubSpec) (hg : G ∈ family) :
    ready G = true ∧ Law G ∧ QueryBound G ∧
    ExecutableCertificate G ∧ Nonempty (HubModel G) ∧
    (∃ R : OptimizedPlan G,
      PlanCertified G R ∧ planLaw G R) ∧
    10000 * DLSSDistillation.cycle G <
      40951 * DLSSDistillation.scan G := by
  have widths : family.all (fun H => decide
      (H.d = H.d/32*32 ∧ 64+H.d/32 < H.d)) =
      true := by decide
  obtain ⟨hd,hc⟩ :=
    of_decide_eq_true (List.all_eq_true.mp widths G hg)
  obtain ⟨_,ex,_,plan,_,_,gap,_⟩ :=
    DLSSDistillation.sevenDLSSDistillSpeedup G hg
  have ok := List.all_eq_true.mp readyLedger G hg
  refine ⟨ok,⟨chordTeacherTokenCut G.vocab,
    G.d/32,hd,hc,?_⟩,
    (sevenQuery G hg).1,ex,readyRealizable G ok,
    plan,gap⟩
  intro z
  obtain ⟨A,D,B,he⟩ :=
    diagonal_mem_closDense (a := 32) (b := G.d/32) z
  exact ⟨1,A,D,B,by simp,by simpa using he⟩


/-- Equality of block families under invertible changes of outer coordinates. -/
theorem blockLocalInvariant {a b : ℕ} (U V I J : Fin b → Rect a a)
    (hu : ∀ i, U i * I i = 1) (hv : ∀ j, J j * V j = 1)
    (W : Rect (b*a) (b*a)) :
    (∃ A D B, ∀ i j, blockExtract W i j =
      U i * blockExtract (closDense A D B) i j * V j) ↔
    ∃ A D B, W = closDense A D B := by
  constructor
  · rintro ⟨A,D,B,h⟩
    refine ⟨fun t => A t * V t,D,fun t => U t * B t,?_⟩
    rw [← blockAssemble_blockExtract W]
    exact (congrArg blockAssemble (funext fun i => funext fun j =>
      (h i j).trans (absorb A B U V D i j))).trans (blockAssemble_blockExtract _)
  · rintro ⟨A,D,B,rfl⟩
    refine ⟨fun t => A t * J t,D,fun t => I t * B t,fun i j => ?_⟩
    rw [absorb]
    simp only [blockExtract_closDense, Matrix.mul_assoc (A j), hv, Matrix.mul_one,
      ← Matrix.mul_assoc (U i), hu, Matrix.one_mul]

/-- Planar rotation when the coefficients have unit length. -/
def givens2 (c s : ℝ) : Rect 2 2 := !![c,-s;s,c]

/-- Pair coordinates via e. With row-major indexing each pair spans two blocks. -/
def rotations {n a : ℕ} (e : Fin n ≃ Fin 2 × Fin a) (c s : RVec a) : Rect n n :=
  (Matrix.blockDiagonal fun i => givens2 (c i) (s i)).submatrix e e

/-- Both isometry identities hold for every disjoint pairing. -/
theorem rotationLaw {n a : ℕ} (e : Fin n ≃ Fin 2 × Fin a) (c s : RVec a)
    (h : ∀ i, c i ^ 2 + s i ^ 2 = 1) :
    let G := rotations e c s
    G.transpose * G = 1 ∧ G * G.transpose = 1 := by
  intro G
  suffices H : G.transpose * G = 1 from ⟨H,mul_eq_one_comm.mp H⟩
  have l : (fun i => (givens2 (c i) (s i)).transpose * givens2 (c i) (s i)) =
      (1 : Fin a → Rect 2 2) := by
    funext i
    ext j k
    fin_cases j <;> fin_cases k <;>
      norm_num [givens2,Matrix.mul_apply,Fin.sum_univ_two] <;> nlinarith [h i]
  unfold G rotations
  rw [Matrix.transpose_submatrix, Matrix.submatrix_mul_equiv, Matrix.blockDiagonal_transpose,
    ← Matrix.blockDiagonal_mul, l, Matrix.blockDiagonal_one, Matrix.submatrix_one_equiv]

/-- Residual branch in rotated coordinates. -/
def givensBranch {n : ℕ} (G : Rect n n) (F : RVec n → RVec n) (x : RVec n) :=
  x + G.transpose.mulVec (F (G.mulVec x))

/-- Identity angles recover the original branch pointwise. -/
theorem givensContainsUngauged {n a : ℕ} (e : Fin n ≃ Fin 2 × Fin a)
    (F : RVec n → RVec n) (x : RVec n) :
    givensBranch (rotations e 1 0) F x = x + F x := by
  have h : (fun i : Fin a => givens2 ((1 : RVec a) i) 0) = (1 : Fin a → Rect 2 2) := by
    funext i
    ext j k
    fin_cases j <;> fin_cases k <;> norm_num [givens2]
  unfold givensBranch rotations
  simp only [Pi.zero_apply, h, Matrix.blockDiagonal_one, Matrix.submatrix_one_equiv,
    Matrix.transpose_one, Matrix.one_mulVec]

/-- The quarter turn on coordinates 1 and 2 crosses the two outer blocks. -/
theorem givensStrictExtension :
    let e := (Equiv.swap (2 : Fin (2*2)) 3).trans
      (finProdFinEquiv (m := 2) (n := 2)).symm
    let G := rotations e ![1,0] ![0,1]
    G.transpose * G = 1 ∧ (∃ A D B, G.transpose * closSepTarget * G = closDense A D B) ∧
    0 < 1 - 1 / Real.sqrt 2 ∧ ∀ A D B, 1 - 1 / Real.sqrt 2 ≤
      opNormRect (closSepTarget - closDense A D B)^2 := by
  intro e G
  let R : Rect 2 2 := !![1,0;1,1]
  refine ⟨(rotationLaw e ![1,0] ![0,1] (by intro i; fin_cases i <;> norm_num)).1,
    ⟨fun _ => R.transpose, ![!![1,0;0,-1],!![-1,1;1,1]],fun _ => R,?_⟩,
    sub_pos.mpr ((div_lt_iff₀ (by positivity)).mpr (by
      nlinarith [Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2), Real.sqrt_nonneg 2])),separation.1⟩
  have g : G = !![1,0,0,0;0,0,-1,0;0,1,0,0;0,0,0,1] := by
    ext i j
    fin_cases i <;> fin_cases j <;> first | rfl | exact neg_zero
  have w : closSepTarget = !![1,0,1,0;0,-1,0,1;1,0,0,1;0,1,1,0] := by
    ext i j
    fin_cases i <;> fin_cases j <;> rfl
  rw [g,w]
  ext i j
  fin_cases i <;> fin_cases j <;> norm_num [Matrix.mul_apply,Fin.sum_univ_succ,
    closDense,blockAssemble,finProdFinEquiv,R,
    show (0 : Fin (2*2)).modNat = (0 : Fin 2) from rfl,
    show (1 : Fin (2*2)).modNat = (1 : Fin 2) from rfl,
    show (2 : Fin (2*2)).modNat = (0 : Fin 2) from rfl,
    show (3 : Fin (2*2)).modNat = (1 : Fin 2) from rfl,
    show (0 : Fin (2*2)).divNat = (0 : Fin 2) from rfl,
    show (1 : Fin (2*2)).divNat = (0 : Fin 2) from rfl,
    show (2 : Fin (2*2)).divNat = (1 : Fin 2) from rfl,
    show (3 : Fin (2*2)).divNat = (1 : Fin 2) from rfl]


/-- The positive-law conditional KL identity, with its attained lower bound. -/
theorem frozenInterfaceFloor {N K V : ℕ} (f : Fin N → Fin K)
    (p : Fin N → RVec V) (q : Fin K → RVec V) (w : RVec N)
    (hf : Function.Surjective f) (hw : ∀ i, 0 < w i)
    (hp : ∀ i, prob (p i)) (hq : ∀ j, prob (q j)) :
    let m := fun j v => (∑ i ∈ cell f j, w i * p i v) / mass f w j
    (∀ j, 0 < mass f w j ∧ prob (m j)) ∧
    ∑ i, w i * divg (p i) (q (f i)) =
      (∑ i, w i * divg (p i) (m (f i))) + ∑ j, mass f w j * divg (m j) (q j) ∧
    ∑ i, w i * divg (p i) (m (f i)) ≤ ∑ i, w i * divg (p i) (q (f i)) :=
  collisionFiberFloor f p q w hf hw hp hq

/-- Two different binary teachers share one code. Their optimal risk is positive. -/
theorem frozenInterfaceWitness :
    let p : Fin 2 → RVec 2 := ![![3/4,1/4],![1/4,3/4]]
    let f : Fin 2 → Fin 1 := fun _ => 0
    ∃ L : ℝ, 0 < L ∧ ∀ q : Fin 1 → RVec 2, (∀ j, prob (q j)) →
      L ≤ ∑ i, (1/2) * divg (p i) (q (f i)) := by
  intro p f
  have hp : ∀ i, prob (p i) := by
    intro i
    constructor
    · intro j
      fin_cases i <;> fin_cases j <;> norm_num [p]
    · fin_cases i <;> norm_num [p,Fin.sum_univ_two]
  let w : RVec 2 := fun _ => 1/2
  let m := fun j v => (∑ i ∈ cell f j, w i * p i v) / mass f w j
  refine ⟨∑ i, w i * divg (p i) (m (f i)),?_,fun q h =>
    (frozenInterfaceFloor f p q w (fun j => ⟨0,Subsingleton.elim _ _⟩)
      (fun _ => by norm_num [w]) hp h).2.2⟩
  have he : 0 < Real.log ((3/2)^3 * (1/2)) := Real.log_pos (by norm_num)
  rw [Real.log_mul (by norm_num) (by norm_num),Real.log_pow] at he
  norm_num [m,w,p,divg,mass,cell,f,Fin.sum_univ_two] at *
  linarith

/-- Protected energy gate, general crossover, and strict failure direction. -/
theorem protectedFeasibilityGate {m n k : ℕ} (A : Rect m n) (B : Rect k n) (P : Rect n n)
    (y : RVec m) (d : RVec n) (h0 : B * P = 0)
    (fixP : ∀ v, B.mulVec v = 0 → P.mulVec v = v)
    (hd : (A * P).transpose.mulVec (y - (A * P).mulVec d) = 0) :
    let g := dotProduct d ((A * P).transpose.mulVec y)
    ((∃ v, B.mulVec v = 0 ∧ skillCost A y v ≤ normSq y / 20) ↔
      normSq y - g ≤ normSq y / 20) ∧
    (∀ α, (∃ v, B.mulVec v = 0 ∧ skillCost A y v ≤ (1-α) * normSq y) ↔ α * normSq y ≤ g) ∧
    (normSq y / 20 < normSq y - g → ∀ v, B.mulVec v = 0 → normSq y / 20 < skillCost A y v) :=
  ⟨DLSSDistillation.frozen95 A B P y d h0 fixP hd, protectedCrossover A B P y d h0 fixP hd,
    frozen95 A B P y d h0 fixP hd⟩

/-- Identity succeeds without protection and fails when the first coordinate is frozen. -/
theorem protectedWitness :
    let y : RVec 2 := ![1,1]
    (∃ v, (0 : Rect 1 2).mulVec v = 0 ∧ skillCost 1 y v ≤ normSq y / 20) ∧
    ∀ v, (!![1,0] : Rect 1 2).mulVec v = 0 → normSq y / 20 < skillCost 1 y v := by
  intro y
  refine ⟨⟨y,by simp,?_⟩,projectionNonzero.2.2.2.2⟩
  norm_num [skillCost,y,normSq,Fin.sum_univ_two]


/-- Minimum integer acquisition count on the feasible side of the cutoff. -/
def units (h D α : ℝ) := ⌈BlackBoxSkillRecreation.price h (α+D)⌉₊

/-- Discrete minimum-cost comparison and the unrounded comparison with positive slack. -/
theorem warmStartCrossover {a b x y A B α F : ℝ} (_ha : 0 < a) (hb : 0 < b)
    (hx : 0 < x) (hy : 0 < y) (hA : A < 1-α) (hF : 0 < a * BlackBoxSkillRecreation.price x (α+A) - F) :
    ((∃ q, cdMeets y B α q ∧ F+b*q < a*units x A α) ↔
      B < 1-α ∧ F+b*units y B α < a*units x A α) ∧
    ((B < 1-α ∧ F+b*BlackBoxSkillRecreation.price y (α+B) < a*BlackBoxSkillRecreation.price x (α+A)) ↔
      B < 1-α-y*Real.sqrt (b/(a*BlackBoxSkillRecreation.price x (α+A)-F))) ∧
    (∀ q, cdMeets x A α q ↔ units x A α ≤ q) := by
  refine ⟨?_,?_,fun q => (cdInverse hx A α q).trans (and_iff_right hA)⟩
  · constructor
    · rintro ⟨q,h,k⟩
      obtain ⟨l,r⟩ := (cdInverse hy B α q).mp h
      exact ⟨l,lt_of_le_of_lt (add_le_add_right
        (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr r) hb.le) _) k⟩
    · exact fun h => ⟨_,(cdInverse hy B α _).mpr ⟨h.1,le_rfl⟩,h.2⟩
  · let t := a*BlackBoxSkillRecreation.price x (α+A)-F
    have ht : 0 < t := hF
    have hs : 0 < y*Real.sqrt (b/t) := by positivity
    by_cases k : B < 1-α
    · rw [and_iff_right k, ← lt_sub_iff_add_lt']
      change b * (y / (1-(α+B)))^2 < t ↔ B < 1-α-y*Real.sqrt (b/t)
      rw [show B < 1-α-y*Real.sqrt (b/t) ↔ y*Real.sqrt (b/t) < 1-(α+B) by constructor <;> intro <;> linarith,
        ← sq_lt_sq₀ hs.le (by linarith), mul_pow, Real.sq_sqrt (by positivity),div_pow]
      field_simp [show 0 < 1-(α+B) by linarith]

    · exact iff_of_false (fun h => k h.1) (fun h => k (h.trans (sub_lt_self _ hs)))

/-- No finite 95 percent certificate at or above the floor. -/
theorem warmStartFloorObstruction {y B : ℝ} (hy : 0 < y) (h : 1/20 ≤ B) :
    ∀ q, ¬ cdMeets y B (19/20) q := by
  intro q hq
  linarith [((cdInverse hy B (19/20) q).mp hq).1]

/-- Unit rates, zero setup. One hybrid wins at 95 percent, another only at 80 percent. -/
theorem crossoverWitness :
    (∀ h, BlackBoxSkillRecreation.price h (19/20+1/40) = 49 * BlackBoxSkillRecreation.price h (4/5+1/40)) ∧
    units 7 (1/40) (19/20) = 49 * units 7 (1/40) (4/5) ∧
    units 1 (1/40) (19/20) < units 5 0 (19/20) ∧
    units 3 (1/20) (4/5) < units 5 0 (4/5) ∧
    ∀ q, ¬ cdMeets 3 (1/20) (19/20) q := by
  refine ⟨fun h => ?_,?_,?_,?_,warmStartFloorObstruction (by norm_num) le_rfl⟩
  all_goals norm_num [units,BlackBoxSkillRecreation.price]
  ring


/-- Residual projection orthogonal to the constant column and all readout columns. -/
theorem residualProjection {d r : ℕ} (W : Rect d r) :
    ∃ P : Rect d d, (∀ i, ∑ j, P i j = 0) ∧ (∀ j, ∑ i, P i j = 0) ∧
      (∀ i h, dotProduct (P i) (W.mulVec h) = 0) ∧
      (∀ i, ∑ j, P i j ^ 2 = P i i) ∧ ((d-1-r : ℕ) : ℝ) ≤ ∑ i, P i i := by
  let H : Rect (r+1) d := Matrix.of (Fin.cons (fun _ => 1) (fun j i => W i j))
  let k := Module.finrank ℝ (LinearMap.ker H.toEuclideanLin)
  let b := stdOrthonormalBasis ℝ (LinearMap.ker H.toEuclideanLin)
  let u : Fin k → V67.Vec d := fun i => b i
  let U : Rect k d := Matrix.of fun i => (u i).ofLp
  have o : Orthonormal ℝ u := ⟨fun i => b.orthonormal.1 i,fun _ _ h => b.orthonormal.2 h⟩
  have l : U * U.transpose = 1 := by
    ext i j
    have v := (orthonormal_iff_ite.mp o) j i
    rw [EuclideanSpace.inner_eq_star_dotProduct] at v
    rw [Matrix.mul_apply,Matrix.one_apply]
    simpa only [U, Matrix.of_apply,Matrix.transpose_apply,dotProduct,star_trivial,eq_comm (a := j)] using v
  have z : U * H.transpose = 0 := by
    ext i j
    have e : H.toEuclideanLin (u i) = 0 := LinearMap.mem_ker.mp (b i).property
    have v : H.mulVec (U i) j = 0 := congrArg (fun x : V67.Vec (r+1) => x j) e
    rw [Matrix.mul_apply, Matrix.zero_apply]
    change dotProduct (U i) (H j) = 0
    rw [dotProduct_comm]
    exact v
  let P := U.transpose * U
  have sy : P.transpose = P := by simp [P]
  have ph : P * H.transpose = 0 := by unfold P; rw [Matrix.mul_assoc,z,Matrix.mul_zero]
  have s (i) : ∑ j, P i j = 0 := by
    simpa [Matrix.mul_apply,H,Fin.cons_zero,Fin.cons_succ] using congrFun (congrFun ph i) 0
  refine ⟨P,s,fun j => by rw [← sy]; exact s j,?_,?_,?_⟩
  · intro i h
    have e : Matrix.vecMul (P i) W = 0 := by
      funext j
      simpa [Matrix.mul_apply,H,Fin.cons_zero,Fin.cons_succ,Matrix.vecMul,dotProduct] using congrFun (congrFun ph i) j.succ
    rw [Matrix.dotProduct_mulVec,e,zero_dotProduct]
  · intro i
    have e : P * P.transpose = P := by
      rw [sy]
      unfold P
      rw [Matrix.mul_assoc,← Matrix.mul_assoc U,l,Matrix.one_mul]
    simpa [Matrix.mul_apply,sq] using congrFun (congrFun e i) i
  · change _ ≤ Matrix.trace (U.transpose * U)
    rw [Matrix.trace_mul_comm,l,Matrix.trace_one,Fintype.card_fin]
    have t := LinearMap.finrank_range_add_finrank_ker H.toEuclideanLin
    rw [finrank_range_toEuclideanLin_eq_rank,finrank_euclideanSpace_fin] at t
    have m := Matrix.rank_le_card_height H
    rw [Fintype.card_fin] at m
    exact Nat.cast_le.mpr (by unfold k; omega)


/-- Scalar tilted KL inequality in units of twice the teacher partition sum. -/
theorem tilt {u b v : ℝ} (hu : 2 ≤ u) (hb : 0 < b) (hv : v ≤ 1) :
    2*(u-b) + 2*v*Real.log (u/b) - v^2 ≤ 2*u*Real.log (u/b) := by
  have hp : 0 < u := by linarith
  have hr : 0 < u-v := by linarith
  have l := Real.log_le_sub_one_of_pos (div_pos hb hr)
  have m := Real.log_le_sub_one_of_pos (div_pos hr hp)
  rw [Real.log_div hb.ne' hr.ne'] at l
  rw [Real.log_div hr.ne' hp.ne'] at m
  have h := (le_div_iff₀ hr).mp (show Real.log b - Real.log (u-v)+1 ≤ b/(u-v) by linarith)
  have k := (le_div_iff₀ hp).mp (show Real.log (u-v) - Real.log u+1 ≤ (u-v)/u by linarith)
  rw [Real.log_div hp.ne' hb.ne']
  apply le_of_mul_le_mul_left _ hp
  linear_combination 2*u*h + 2*(u-v)*k + v^2*hu

/-- A coordinate spike. -/
def spike {d : ℕ} (i : Fin d) : RVec d := fun j => if i = j then 1 else 0

/-- The row inequality eliminates the softmax normalization by centering. -/
theorem rowKL {d : ℕ} (hd : 0 < d) (i : Fin d) (z v : RVec d)
    (s : ∑ j, v j = 0) (n : ∑ j, v j ^ 2 = v i) :
    v i - 2*dotProduct v z ≤ 4*((d:ℝ)-1+Real.exp 1)*klSoftmax (spike i) z := by
  let S := (d:ℝ)-1+Real.exp 1
  let p := softmaxVec (spike i)
  let q := softmaxVec z
  have e : ∑ j, Real.exp (spike i j) = S := by
    have t (j) : Real.exp (spike i j) = (if i = j then Real.exp 1 - 1 else 0) + 1 := by
      unfold spike
      split <;> simp
    simp [t,sum_add_distrib,S]
    ring
  have hs : 0 < S := by rw [← e]; exact sum_exp_pos hd _
  have h (j : Fin d) :
      4*S*(p j-q j) + 2*v j*(spike i j-z j+(logSumExp z-Real.log S)) - v j^2 ≤
      4*S*(p j*Real.log (p j/q j)) := by
    have hp : 0 < p j := softmaxVec_pos hd _ _
    have hq : 0 < q j := softmaxVec_pos hd _ _
    have l : 2 ≤ 2*S*p j := by
      unfold p softmaxVec
      rw [e,mul_assoc, mul_div_cancel₀ _ hs.ne']
      have r : 0 ≤ spike i j := by unfold spike; split <;> norm_num
      linarith [Real.add_one_le_exp (spike i j)]
    have hv (k) : v k^2 ≤ v i := by rw [← n]; exact single_le_sum (f := fun t => v t^2) (fun t _ => sq_nonneg _) (mem_univ k)
    have a := tilt l (mul_pos (mul_pos two_pos hs) hq)
      (show v j ≤ 1 by
        have vi : v i ≤ 1 := by nlinarith [hv i]
        nlinarith [hv j])
    rw [mul_div_mul_left _ _ (by positivity : 2*S ≠ 0)] at a
    have m : Real.log (p j/q j) = spike i j-z j+(logSumExp z-Real.log S) := by
      rw [Real.log_div hp.ne' hq.ne']
      unfold p q softmaxVec logSumExp
      rw [e,Real.log_div (Real.exp_pos _).ne' hs.ne',Real.log_exp,
        Real.log_div (Real.exp_pos _).ne' (sum_exp_pos hd z).ne',Real.log_exp]
      ring
    rw [← m]
    linarith
  have u := sum_le_sum (s := univ) (fun j _ => h j)
  simp only [mul_add,mul_sub, mul_assoc, sum_sub_distrib,sum_add_distrib,
    ← Finset.mul_sum, ← Finset.sum_mul, s, n] at u
  have ep : ∑ j, p j = 1 := sum_softmaxVec_eq_one hd _
  have eq : ∑ j, q j = 1 := sum_softmaxVec_eq_one hd _
  have t : ∑ j, v j * spike i j = v i := by simp [spike]
  change _ ≤ 4*S*(∑ j, p j * Real.log (p j/q j))
  unfold dotProduct
  rw [ep,eq,t] at u
  linarith


/-- Affine width obstruction for a permuted spike panel with arbitrary hidden states. -/
theorem matchedRankKL {d r : ℕ} (hd : 0 < d) (hr : r < d-1) (π : Equiv.Perm (Fin d))
    (c : RVec d) (W : Rect d r) (h : Fin d → RVec r) :
    let L := ((d-1-r : ℕ) : ℝ) / (4*d*((d:ℝ)-1+Real.exp 1))
    0 < L ∧ L ≤ (1/(d:ℝ)) * ∑ i, klSoftmax (spike (π i)) (c + W.mulVec (h i)) := by
  intro L
  obtain ⟨P,s,t,z,n,m⟩ := residualProjection W
  have u (i) := rowKL hd (π i) (c + W.mulVec (h i)) (P (π i)) (s _) (n _)
  simp only [dotProduct_add,z,add_zero] at u
  have y := sum_le_sum (s := univ) (fun i _ => u i)
  have v : ∑ i, dotProduct (P (π i)) c = 0 := by
    rw [Equiv.sum_comp π (fun i => dotProduct (P i) c)]
    unfold dotProduct
    rw [sum_comm]
    simp [← Finset.sum_mul,t]
  rw [sum_sub_distrib,Equiv.sum_comp π (fun i => P i i),← Finset.mul_sum,
    v,mul_zero,sub_zero,← Finset.mul_sum] at y
  have hd' : 1 ≤ (d:ℝ) := by exact_mod_cast hd
  have hs : 0 < (d:ℝ)-1+Real.exp 1 := by linarith [Real.exp_pos 1]
  have ht := Nat.sub_pos_of_lt hr
  unfold L
  refine ⟨by positivity, (div_le_iff₀ (by positivity)).mpr ?_⟩
  apply (m.trans y).trans
  field_simp
  exact le_rfl


/-- Binary entropy in nats, using the real logarithm at zero. -/
def binEnt (p : ℝ) := -(p*Real.log p + (1-p)*Real.log (1-p))

/-- Chernoff estimate on the increasing side of the Hamming volume curve. -/
theorem ballEntropy {m a d : ℕ} (ha : 2 ≤ a) (hd : 0 < d) (hm : d < m)
    (hc : (d:ℝ)/m ≤ ((a:ℝ)-1)/a) :
    let p := (d:ℝ)/m
    Real.log (∑ k ∈ range (d+1), m.choose k * (a-1)^k : ℕ) ≤
      m*(binEnt p+p*Real.log ((a:ℝ)-1)) := by
  intro p
  have am : 1 < (a:ℝ) := by exact_mod_cast ha
  have mm : 0 < (m:ℝ) := by exact_mod_cast hd.trans hm
  have hp : 0 < p := by unfold p; positivity
  have hq : 0 < 1-p := sub_pos.mpr (by
    unfold p
    rw [div_lt_one mm]
    exact_mod_cast hm)
  let x := p/(((a:ℝ)-1)*(1-p))
  have hx : 0 < x := by unfold x; positivity
  have hu : x ≤ 1 := by
    rw [le_div_iff₀ (by positivity)] at hc
    apply (div_le_one (by positivity)).mpr
    unfold p
    linarith
  let V := ∑ k ∈ range (d+1), m.choose k * (a-1)^k
  have hv : 0 < (V:ℝ) := by
    exact_mod_cast (show 0 < V from sum_pos' (fun _ _ => Nat.zero_le _)
      ⟨0,by simp,by simp⟩)
  have e : (V:ℝ)*x^d ≤ (1/(1-p))^m := by
    have g : 1/(1-p) = ((a:ℝ)-1)*x+1 := by
      unfold x
      rw [mul_comm ((a:ℝ)-1) (1-p),← div_div, mul_div_cancel₀ _ (sub_pos.mpr am).ne']
      field_simp
      ring
    rw [g,add_pow]
    unfold V
    simp only [Nat.cast_sum,Nat.cast_mul,Nat.cast_pow,Nat.cast_sub (show 1 ≤ a by omega),
      Nat.cast_one,Finset.sum_mul]
    refine (sum_le_sum fun k hk => ?_).trans
      (sum_le_sum_of_subset_of_nonneg (range_mono (Nat.succ_le_succ hm.le))
        (fun _ _ _ => by positivity))
    rw [one_pow,mul_one,mul_pow]
    calc
      _ ≤ (m.choose k:ℝ)*((a:ℝ)-1)^k*x^k := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        exact pow_le_pow_of_le_one hx.le hu (by have := mem_range.mp hk; omega)
      _ = _ := by ring
  have l := Real.log_le_log (mul_pos hv (pow_pos hx d)) e
  rw [Real.log_mul hv.ne' (pow_pos hx d).ne',Real.log_pow,Real.log_pow,
    Real.log_div one_ne_zero hq.ne',Real.log_one] at l
  have eq : (d:ℝ) = m*p := by unfold p; field_simp
  unfold x at l
  rw [Real.log_div hp.ne' (by positivity), Real.log_mul (by positivity) hq.ne',eq] at l
  change Real.log (V:ℝ) ≤ _
  unfold binEnt
  linarith

/-- Worst-case distortion imposes the same necessary rate on storage and acquisition. -/
theorem factRateDistortion {m a d : ℕ} (ha : 2 ≤ a) (hd : 0 < d) (hm : d < m)
    (hc : (d:ℝ)/m ≤ ((a:ℝ)-1)/a) :
    let p := (d:ℝ)/m
    ∀ {B R : ℕ} (save : Word m a → Word B 2 × Word R 2)
      (read : Word B 2 × Word R 2 → Word m a),
      (∀ x, (univ.filter fun i => x i ≠ read (save x) i).card ≤ d) →
      a^m ≤ 2^(B+R) * (∑ k ∈ range (d+1), m.choose k * (a-1)^k) ∧
      m*(Real.log a-binEnt p-p*Real.log ((a:ℝ)-1)) ≤ ((B:ℝ)+R)*Real.log 2 := by
  intro p B R save read ok
  obtain ⟨c,h⟩ := boundedFactCut (by omega) save read ok
  refine ⟨c,?_⟩
  unfold p
  linarith [ballEntropy ha hd hm hc]

/-- Both cuts apply when the stored code factors through prior and transcript bits. -/
theorem twoCuts {m a d B R I W : ℕ} (ha : 2 ≤ a) (hd : 0 < d) (hm : d < m)
    (hc : (d:ℝ)/m ≤ ((a:ℝ)-1)/a) (get : Word m a → Word I 2 × Word W 2)
    (save : Word I 2 × Word W 2 → Word B 2 × Word R 2)
    (read : Word B 2 × Word R 2 → Word m a)
    (ok : ∀ x, (univ.filter fun i => x i ≠ read (save (get x)) i).card ≤ d) :
    let p := (d:ℝ)/m
    m*(Real.log a-binEnt p-p*Real.log ((a:ℝ)-1)) ≤
      min (((B:ℝ)+R)*Real.log 2) (((I:ℝ)+W)*Real.log 2) :=
  le_min (factRateDistortion ha hd hm hc (save ∘ get) read ok).2
    (factRateDistortion ha hd hm hc get (read ∘ save) ok).2

/-- The binary majority code gives a nonempty radius-one example. -/
theorem factWitness :
    3*(Real.log 2-binEnt (1/3)-(1/3)*Real.log 1) ≤ Real.log 2 := by
  obtain ⟨s,r,h,_⟩ := majorityFactCut
  simpa [show (2:ℝ)-1=1 by norm_num] using twoCuts (by decide) (by decide) (by decide) (by norm_num) s id r h

/-- Bias-variance tradeoff for learned table entries, with exact minimizing coefficient. -/
theorem tableOptimum {S V : ℝ} (h : 0 < S+V) (a : ℝ) :
    V72.risk S V (S/(S+V)) = S*V/(S+V) ∧ S*V/(S+V) ≤ V72.risk S V a := by
  rw [V72.risk_square _ _ _ h,V72.risk_square S V a h]
  simp only [sub_self,zero_pow (by decide : 2 ≠ 0),mul_zero,add_zero,le_add_iff_nonneg_right]
  exact ⟨trivial,mul_nonneg h.le (sq_nonneg _)⟩


open scoped Matrix.Norms.Frobenius

/-- Three factor banks, with the maximum Frobenius norm within each bank. -/
abbrev Banks (a b : ℕ) :=
  (Fin b → Rect a a) × (Fin a → Rect b b) × (Fin b → Rect a a)

/-- Erase the bank representation into one square map. -/
def realize {a b : ℕ} (u : Banks a b) := closDense u.1 u.2.1 u.2.2

/-- Independent closed radii, in input, middle, output order. -/
def box (a b : ℕ) (r s t : ℝ) : Set (Banks a b) :=
  Metric.closedBall 0 r ×ˢ Metric.closedBall 0 s ×ˢ Metric.closedBall 0 t

/-- Continuous objectives have global minimizers on the physical factor domain. -/
theorem compactClosMinimizer {a b : ℕ} {r s t : ℝ} (hr : 0 ≤ r) (hs : 0 ≤ s) (ht : 0 ≤ t)
    (L : Rect (b*a) (b*a) → ℝ) (h : Continuous L) :
    ∃ u ∈ box a b r s t, IsMinOn (fun v => L (realize v)) (box a b r s t) u := by
  have g : Continuous (realize (a := a) (b := b)) := by
    apply continuous_matrix
    intro i j
    unfold realize closDense blockAssemble
    simp only [Matrix.of_apply]
    fun_prop
  exact attain ((isCompact_closedBall _ _).prod
    ((isCompact_closedBall _ _).prod (isCompact_closedBall _ _)))
    ⟨0,by simpa [box] using And.intro hr (And.intro hs ht)⟩ (h.comp g).continuousOn

/-- The defective target has positive bounded error but arbitrarily small free error. -/
theorem jordanBoundedFloor {R : ℝ} (hR : 0 ≤ R) :
    (∃ c : ℝ, 0 < c ∧ ∀ u ∈ box 2 2 R R R, c ≤ opNormRect (realize u - closJordanTarget 0)) ∧
    ∀ ε : ℝ, 0 < ε → ∃ A D B, opNormRect (closDense A D B - closJordanTarget 0) < ε := by
  obtain ⟨p,q,z⟩ := clos3_unbounded_nonclosed_jordan
  let L := fun X => opNormRect (X - closJordanTarget 0)
  have h : Continuous L := by
    let T : Rect 4 4 →ₗ[ℝ] V67.Vec 4 →L[ℝ] V67.Vec 4 :=
      LinearMap.toContinuousLinearMap.toLinearMap.comp Matrix.toEuclideanLin.toLinearMap
    exact (T.continuous_of_finiteDimensional.comp (continuous_id.sub continuous_const)).norm
  obtain ⟨u,_,m⟩ := compactClosMinimizer hR hR hR L h
  refine ⟨⟨L (realize u),norm_pos_iff.mpr ?_,fun _ hv => m hv⟩,fun ε he => ?_⟩
  · intro e
    have y := LinearMap.toContinuousLinearMap.injective (e.trans (map_zero _).symm)
    have f := Matrix.toEuclideanLin.injective (y.trans (map_zero _).symm)
    exact z ⟨u.1,u.2.1,u.2.2,(sub_eq_zero.mp f).symm⟩
  · obtain ⟨A,D,B,l⟩ := p (ε/2) (by positivity)
    refine ⟨A,D,B,?_⟩
    rw [← l]
    exact (q _).trans_lt (by rw [abs_of_pos (by positivity)]; linarith)


/-- The peak sensitivity has a sharp lower bound, attained only by equal legs. -/
theorem balancedLegSensitivity {k : ℕ} (hk : 0 < k) (s : Fin k → ℝ)
    (hs : ∀ i, 0 < s i) {g : ℝ} (hg : 0 < g) (e : ∏ i, s i = g) :
    (∃ i, g ^ (1-1/(k:ℝ)) ≤ g/s i) ∧
    ((∀ i, g/s i ≤ g ^ (1-1/(k:ℝ))) ↔ ∀ i, s i = g ^ (1/(k:ℝ))) := by
  let t := g ^ (1/(k:ℝ))
  have h : 0 < t := by unfold t; positivity
  have ht : ∏ _ : Fin k, t = ∏ i, s i := by rw [prod_const,card_univ,Fintype.card_fin,e]; exact balanced_leg_product hg hk
  rw [Real.rpow_sub hg,Real.rpow_one]
  constructor
  · by_contra! q
    exact (prod_lt_prod_of_nonempty₀ (fun _ _ => h)
      (fun i _ => (div_lt_div_iff_of_pos_left hg (hs i) h).mp (q i))
      ⟨⟨0,hk⟩,mem_univ _⟩).ne ht
  · refine ⟨fun u i => ?_,fun l i => by rw [l]⟩
    have w (j) := (div_le_div_iff_of_pos_left hg (hs j) h).mp (u j)
    exact (w i).eq_or_lt.resolve_right (fun l =>
      (prod_lt_prod₀ (fun _ _ => h) (fun j _ => w j) ⟨i,mem_univ _,l⟩).ne ht) |>.symm

/-- Exact per-step shrinkage and invariant spectral radius for any of the three legs. -/
theorem clos3WeightDecayBall {η c w m : ℝ} (he : 0 < η) (hc : 0 ≤ c)
    (hw : 0 < w) (hm : 0 < m) (hl : η*w < 1) :
    let d := (1-η*w)^((1:ℝ)/3)
    let R := η*c/(1-d)
    (1-η*m*((1-d)/(η*m)))^3 = 1-η*w ∧
    ∀ {n : ℕ} (X : ℕ → Rect n n),
      (∀ t, opNormRect (X (t+1)) ≤ d*opNormRect (X t)+η*c) →
      opNormRect (X 0) ≤ R → ∀ t, opNormRect (X t) ≤ R := by
  intro d R
  refine ⟨by simpa [d] using exact_k_factor_weight_decay he hm (by decide : 0 < 3) hl,?_⟩
  intro n X step h
  have l : 0 ≤ d := Real.rpow_nonneg (by linarith) _
  have u : d < 1 := Real.rpow_lt_one (by linarith) (by nlinarith) (by norm_num)
  have z := normed_wd_invariant_ball l u he.le hc (fun i => opNormRect (X i)) step
  intro t
  cases t with
  | zero => exact h
  | succ i =>
    exact leg l (z.2.2 h i) (by unfold R; rw [mul_div_cancel₀ _ (sub_pos.mpr u).ne']) (step i)


/-- Finite three-leg perturbation with all mixed terms included. -/
theorem threeFactorPerturb {n : ℕ} (A B C X Y Z : Rect n n)
    {a b c x y z : ℝ} (ha : opNormRect A ≤ a) (hb : opNormRect B ≤ b)
    (hc : opNormRect C ≤ c) (hx : opNormRect X ≤ x) (hy : opNormRect Y ≤ y)
    (hz : opNormRect Z ≤ z) :
    opNormRect ((A+X)*(B+Y)*(C+Z)-A*B*C) ≤ (a+x)*(b+y)*(c+z)-a*b*c := by
  have mul {P Q : Rect n n} {r s : ℝ} (h : opNormRect P ≤ r) (k : opNormRect Q ≤ s) :=
    (opNormRect_mul_le P Q).trans
      (mul_le_mul h k (opNormRect_nonneg _) ((opNormRect_nonneg _).trans h))
  have add {P Q : Rect n n} {r s : ℝ} (h : opNormRect P ≤ r) (k : opNormRect Q ≤ s) :=
    (opNormRect_add_le P Q).trans (add_le_add h k)
  rw [show (A+X)*(B+Y)*(C+Z)-A*B*C =
    X*(B+Y)*(C+Z)+A*Y*(C+Z)+A*B*Z by noncomm_ring]
  apply (add (add (mul (mul hx (add hb hy)) (add hc hz))
    (mul (mul ha hy) (add hc hz))) (mul (mul ha hb) hz)).trans
  exact le_of_eq (by ring)

/-- Closed form of the balanced perturbation polynomial. -/
theorem balancedCubic {g : ℝ} (h : 0 < g) (e : ℝ) :
    (g^((1:ℝ)/3)+e)^3-g = 3*g^((2:ℝ)/3)*e+3*g^((1:ℝ)/3)*e^2+e^3 := by
  have k := balanced_leg_product h (by decide : 0 < 3)
  norm_num at k
  rw [show (2:ℝ)/3 = (1:ℝ)/3+1/3 by ring,Real.rpow_add h]
  norm_num
  linarith


/-- Exact threshold for positive stationary points of balanced regularized regression. -/
theorem tripleSaddleThreshold {y μ : ℝ} (hy : 0 < y) (hm : 0 ≤ μ) :
    (∃ t : ℝ, 0 < t ∧ HasDerivAt
      (fun x : ℝ => (x^3-y)^2/2+3*μ*x^2/2) 0 t) ↔ μ ≤ 3*(y/4)^((4:ℝ)/3) := by
  let u := (y/4)^((1:ℝ)/3)
  have h : 0 < u := by unfold u; positivity
  have e : u^3 = y/4 := by simpa [u] using balanced_leg_product (show 0 < y/4 by positivity) (by decide : 0 < 3)
  have p : (y/4)^((4:ℝ)/3) = u^4 := by
    rw [show (4:ℝ)/3 = (1:ℝ)/3*(4:ℕ) by norm_num,Real.rpow_mul_natCast (by positivity)]
  let f := fun t : ℝ => t^4-y*t+μ
  have k (t : ℝ) : HasDerivAt (fun x : ℝ => (x^3-y)^2/2+3*μ*x^2/2) (3*t*f t) t := by
    convert! (((((hasDerivAt_id' t).pow 3).sub_const y).pow 2).div_const 2).add
      ((((hasDerivAt_id' t).pow 2).const_mul (3*μ)).div_const 2) using 1
    unfold f
    simp only [Pi.pow_apply]
    ring
  rw [p]
  constructor
  · rintro ⟨t,ht,ht'⟩
    have z := (mul_eq_zero.mp ((k t).unique ht')).resolve_left (by positivity)
    unfold f at z
    have a : 0 ≤ (t-u)^2*(t^2+2*t*u+3*u^2) := by positivity
    linear_combination z + a - 4*t*e
  · intro b
    have l : f u ≤ 0 := by unfold f; linear_combination b + 4*u*e
    obtain ⟨t,ht,z⟩ := intermediate_value_Icc' h.le (show ContinuousOn f _ by
      unfold f; fun_prop) (show (0:ℝ) ∈ Set.Icc (f u) (f 0) from ⟨l,by simpa [f] using hm⟩)
    rcases ht.1.eq_or_lt with a | a
    · subst t
      have q : μ = 0 := by simpa [f] using z
      refine ⟨y^((1:ℝ)/3),by positivity,?_⟩
      have r := balanced_leg_product hy (by decide : 0 < 3)
      norm_num at r
      have v := k (y^((1:ℝ)/3))
      rw [show f (y^((1:ℝ)/3)) = 0 by
        unfold f; rw [pow_succ _ 3,q]; norm_num; rw [r]; ring, mul_zero] at v
      exact v
    · exact ⟨t,a,by simpa only [z,mul_zero] using k t⟩

/-- The unpenalized balanced gain changes sign. A positive penalty traps the origin locally. -/
theorem originTrap {y μ a b c t : ℝ} (hy : 0 < y) (_hm : 0 < μ)
    (ht : 0 < t) (hs : t^3 < y) (ha : y*|a| < μ) (hn : 0 < a^2+b^2+c^2) :
    (t^3-y)^2 < y^2 ∧ y^2 < ((-t)^3-y)^2 ∧
    y^2 < (a*b*c-y)^2 + μ*(a^2+b^2+c^2) := by
  have g : 2*(a*b*c) ≤ |a| *(b^2+c^2) := by
    rcases le_total 0 a with h|h
    · rw [abs_of_nonneg h]
      nlinarith [mul_nonneg h (sq_nonneg (b-c))]
    · rw [abs_of_nonpos h]
      nlinarith [mul_nonneg (neg_nonneg.mpr h) (sq_nonneg (b+c))]
  refine ⟨by nlinarith [pow_pos ht 3],by nlinarith [mul_pos hy (pow_pos ht 3)],?_⟩
  nlinarith [mul_lt_mul_of_pos_right ha hn, mul_le_mul_of_nonneg_left g hy.le,
    mul_nonneg (mul_nonneg hy.le (abs_nonneg a)) (sq_nonneg a),sq_nonneg (a*b*c)]


section
variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Euclidean projection criterion, with no convexity assumption. -/
def projects (K : Set E) (η : ℝ) (x g p : E) :=
  p ∈ K ∧ IsMinOn (fun z => ‖z - (x - η • g)‖^2) K p

/-- Compact feasibility supplies a possibly nonunique projection. -/
theorem projectionExists {K : Set E} (hk : IsCompact K) (hn : K.Nonempty)
    (η : ℝ) (x g : E) : ∃ p, projects K η x g p :=
  attain hk hn (by fun_prop)

/-- Projection and the quadratic upper model imply descent for any minimizing choice. -/
theorem projectedStep {K : Set E} {η L : ℝ} (he : 0 < η) (J : E → ℝ)
    {x g p : E} (hx : x ∈ K) (hp : projects K η x g p)
    (h : J p ≤ J x + inner ℝ g (p-x) + L/2*‖p-x‖^2) :
    inner ℝ g (p-x) ≤ -‖p-x‖^2/(2*η) ∧
    J p ≤ J x - (1-η*L)/(2*η)*‖p-x‖^2 := by
  have m : ‖p-(x-η • g)‖^2 ≤ ‖x-(x-η • g)‖^2 := hp.2 hx
  rw [sub_sub_cancel,← sub_add, norm_add_sq_real,real_inner_smul_right,real_inner_comm] at m
  have w : inner ℝ g (p-x) ≤ -‖p-x‖^2/(2*η) := (le_div_iff₀ (by positivity)).mpr (by linarith)
  refine ⟨w,?_⟩
  field_simp
  linear_combination 2*η*h + m

/-- Squared projected gradient mapping bound over accepted safeguarded steps. -/
theorem protectedProjectedDescent {K : Set E} {η L b : ℝ} (he : 0 < η)
    (hl : η*L < 1) (J : E → ℝ) (x g p : ℕ → E) {T : ℕ} (ht : 0 < T)
    (hx : ∀ t, x t ∈ K) (hb : ∀ z ∈ K, b ≤ J z)
    (hp : ∀ t < T, projects K η (x t) (g t) (p t))
    (hs : ∀ t < T, J (p t) ≤ J (x t) + inner ℝ (g t) (p t-x t) + L/2*‖p t-x t‖^2)
    (safe : ∀ t < T, J (x (t+1)) ≤ J (p t)) :
    ∃ t < T, (‖x t-p t‖/η)^2 ≤ 2*(J (x 0)-b)/(η*(1-η*L)*T) := by
  let f (i : ℕ) := ‖p i-x i‖^2
  obtain ⟨t,ht',h⟩ := exists_min_image (range T) f (nonempty_range_iff.mpr ht.ne')
  have a := sub_pos.mpr hl
  have m (i) (hi : i ∈ range T) :
      (1-η*L)/(2*η)*f t ≤ J (x i)-J (x (i+1)) := by
    have u := mem_range.mp hi
    apply (mul_le_mul_of_nonneg_left (h i hi) (by positivity : 0 ≤ (1-η*L)/(2*η))).trans
    unfold f
    linarith [(projectedStep he J (hx i) (hp i u) (hs i u)).2,safe i u]
  have l := sum_le_sum m
  rw [sum_const,card_range,nsmul_eq_mul,sum_range_sub' (fun i => J (x i))] at l
  refine ⟨t,mem_range.mp ht',?_⟩
  rw [norm_sub_rev,div_pow]
  change f t/η^2 ≤ _
  field_simp
  field_simp at l
  linarith [mul_le_mul_of_nonneg_left (hb _ (hx T)) he.le,hb _ (hx T)]

/-- A nonzero step from one to one half for the quadratic objective. -/
theorem descentWitness :
    projects (Set.Icc (0:ℝ) 1) (1/2) 1 1 (1/2) ∧
    (1/2:ℝ)^2/2 < 1^2/2 := by
  refine ⟨⟨by norm_num,fun z _ => ?_⟩,by norm_num⟩
  change ‖(1/2:ℝ)-(1-(1/2:ℝ) • (1:ℝ))‖^2 ≤ _
  norm_num
  positivity
end


/-- Some diagonal sign choice puts an orthogonal matrix in a Cayley chart. -/
theorem signChart {n : ℕ} (Q : Rect n n) (hq : Q.transpose*Q = 1) :
    ∃ d : RVec n, (∀ i, d i*d i = 1) ∧ IsUnit (Q+Matrix.diagonal d).det := by
  suffices h : ∀ s : Finset (Fin n), ∃ d : RVec n, (∀ i ∈ s, d i*d i = 1) ∧
      (∀ i ∉ s, d i = 0) ∧ (Q+Matrix.diagonal d).det ≠ 0 by
    obtain ⟨d,t,_,u⟩ := h univ
    exact ⟨d,fun i => t i (mem_univ _),isUnit_iff_ne_zero.mpr u⟩
  intro s
  induction s using Finset.induction_on with
  | empty =>
    refine ⟨0,by simp,by simp,?_⟩
    have a := congrArg Matrix.det hq
    rw [Matrix.det_mul,Matrix.det_transpose,Matrix.det_one] at a
    simp
    exact left_ne_zero_of_mul_eq_one a
  | @insert i s hi ih =>
    obtain ⟨d,l,z,k⟩ := ih
    let M := Q+Matrix.diagonal d
    let R (x : ℝ) := Q + Matrix.diagonal (Function.update d i x)
    have u (x) : R x = M.updateRow i (R x i) := by
      ext j w
      by_cases e : j = i
      · subst j; rw [Matrix.updateRow_self]
      · rw [Matrix.updateRow_ne e]
        simp [M,R,Matrix.diagonal_apply,e]
    have y : R 1 i + R (-1) i = (2:ℝ) • M i := by
      funext j
      simp [R,M,Matrix.diagonal_apply,z i hi]
      split <;> ring
    have t : (R 1).det + (R (-1)).det = 2*M.det := by
      calc
        _ = (M.updateRow i (R 1 i + R (-1) i)).det := by
          rw [Matrix.det_updateRow_add,← u,← u]
        _ = _ := by rw [y,Matrix.det_updateRow_smul,Matrix.updateRow_eq_self]
    have a : ∃ x, x*x = (1:ℝ) ∧ (R x).det ≠ 0 := by
      by_cases e : (R 1).det = 0
      · exact ⟨-1,by norm_num,fun f => k (by change M.det = 0; linarith)⟩
      · exact ⟨1,by norm_num,e⟩
    obtain ⟨x,hx,hr⟩ := a
    refine ⟨Function.update d i x,?_,?_,hr⟩
    · intro j hj
      rcases mem_insert.mp hj with rfl|h
      · simpa using hx
      · simpa [Function.update_of_ne (show j ≠ i by grind)] using l j h
    · intro j hj
      simp [Function.update_of_ne (show j ≠ i by grind),z j (by grind)]

/-- Polynomial reconstruction from a skew matrix, sign diagonal and reciprocal determinant. -/
theorem cayley {n : ℕ} (Q : Rect n n) (hq : Q.transpose*Q = 1) :
    ∃ (S : Rect n n) (d : RVec n) (r : ℝ), S.transpose = -S ∧
      r • ((1+S).adjugate * (1-S) * Matrix.diagonal d) = Q := by
  obtain ⟨d,h,k⟩ := signChart Q hq
  let D := Matrix.diagonal d
  let M := Q+D
  let S := (D-Q)*M⁻¹
  have l : D.transpose*D = 1 := by simp [D,Matrix.diagonal_mul_diagonal,h]
  have g : S*M = D-Q := by
    unfold S
    rw [Matrix.mul_assoc,Matrix.nonsing_inv_mul M k,Matrix.mul_one]
  have a : M.transpose*(S.transpose+S)*M = 0 := by
    rw [Matrix.mul_add M.transpose S.transpose S,Matrix.add_mul,← Matrix.transpose_mul,Matrix.mul_assoc M.transpose S,g]
    unfold M
    simp only [Matrix.transpose_sub,Matrix.transpose_add,Matrix.mul_add,Matrix.add_mul,
      Matrix.mul_sub,Matrix.sub_mul,hq,l]
    abel
  have b : S.transpose = -S := by
    apply eq_neg_of_add_eq_zero_left
    have t := congrArg (fun X => (M⁻¹).transpose * X * M⁻¹) a
    rw [← Matrix.mul_assoc,← Matrix.mul_assoc,← Matrix.transpose_mul,
      Matrix.mul_nonsing_inv M k,Matrix.transpose_one,Matrix.one_mul,
      Matrix.mul_assoc,Matrix.mul_nonsing_inv M k,Matrix.mul_one,Matrix.mul_zero,Matrix.zero_mul] at t
    exact t
  have v : (1+S)*M = (2:ℝ) • D := by
    rw [Matrix.add_mul,Matrix.one_mul,g,two_smul]
    unfold M
    abel
  have r : (1+S).det ≠ 0 := by
    have t := congrArg Matrix.det v
    rw [Matrix.det_mul,Matrix.det_smul] at t
    have u := congrArg Matrix.det l
    rw [Matrix.det_mul,Matrix.det_one] at u
    exact left_ne_zero_of_mul (t.symm ▸ mul_ne_zero (by positivity) (right_ne_zero_of_mul_eq_one u))
  refine ⟨S,d,(1+S).det⁻¹,b,?_⟩
  have y : (1-S)*D = (1+S)*Q := by
    unfold M at g
    rw [Matrix.mul_add] at g
    rw [Matrix.sub_mul,Matrix.add_mul,Matrix.one_mul,Matrix.one_mul]
    linear_combination (norm := abel) -g
  change (1+S).det⁻¹ • ((1+S).adjugate * (1-S) * D) = Q
  rw [Matrix.mul_assoc,y,← Matrix.mul_assoc,Matrix.adjugate_mul,Matrix.smul_mul,
    Matrix.one_mul,inv_smul_smul₀ r]


/-- Integer grids detect nonzero real polynomials in finitely many variables. -/
theorem gridTest {n : ℕ} (P : MvPolynomial (Fin n) ℝ)
    (h : ∀ z : Fin n → ℕ, MvPolynomial.eval (fun i => (z i : ℝ)) P = 0) : P = 0 := by
  induction n with
  | zero =>
    apply (MvPolynomial.isEmptyRingEquiv ℝ (Fin 0)).injective
    simpa [MvPolynomial.constantCoeff] using h 0
  | succ n ih =>
    apply (MvPolynomial.finSuccEquiv ℝ n).injective
    rw [map_zero]
    apply Polynomial.eq_zero_of_infinite_isRoot
    have inj : Function.Injective (fun m : ℕ => MvPolynomial.C (m:ℝ) : ℕ → MvPolynomial (Fin n) ℝ) :=
      (MvPolynomial.C_injective _ _).comp Nat.cast_injective
    apply (Set.infinite_range_of_injective inj).mono
    rintro _ ⟨m,rfl⟩
    apply ih
    intro x
    have l (f : MvPolynomial (Fin (n+1)) ℝ) :
        MvPolynomial.eval (fun i => (x i : ℝ))
          (Polynomial.eval (MvPolynomial.C (m:ℝ)) (MvPolynomial.finSuccEquiv ℝ n f)) =
        MvPolynomial.eval (fun i => (((Fin.cons m x : Fin (n+1) → ℕ) i : ℕ) : ℝ)) f := by
      induction f using MvPolynomial.induction_on with
      | C a => simp [MvPolynomial.finSuccEquiv_apply]
      | add a b ha hb => simp only [map_add,Polynomial.eval_add,ha,hb]
      | mul_X a i ha => cases i using Fin.cases <;>
          simp only [map_mul,Polynomial.eval_mul,ha,MvPolynomial.eval_X] <;>
          simp [MvPolynomial.finSuccEquiv_X_zero,MvPolynomial.finSuccEquiv_X_succ]
    exact (l P).trans (h _)

/-- Strict variable deficit gives a nonzero annihilator and a rational grid point. -/
theorem gridDeficit {ι : Type} [Fintype ι] {n : ℕ} (hn : Fintype.card ι < n)
    (f : Fin n → MvPolynomial ι ℝ) :
    ∃ (z : Fin n → ℕ) (P : MvPolynomial (Fin n) ℝ),
      MvPolynomial.eval (fun i => (z i : ℝ)) P ≠ 0 ∧
      ∀ x : ι → ℝ, MvPolynomial.eval (fun i => MvPolynomial.eval x (f i)) P = 0 := by
  have h : ¬ AlgebraicIndependent ℝ f := by
    intro k
    have l := k.cardinalMk_le_trdeg
    rw [MvPolynomial.trdeg_of_isDomain,Cardinal.lift_id,Cardinal.mk_fintype,
      Cardinal.mk_fintype,Fintype.card_fin] at l
    exact hn.not_ge (by exact_mod_cast l)
  unfold AlgebraicIndependent Function.Injective at h
  push Not at h
  obtain ⟨a,b,l,u⟩ := h
  have ex : ∃ z : Fin n → ℕ, MvPolynomial.eval (fun i => (z i : ℝ)) (a-b) ≠ 0 :=
    Classical.byContradiction fun k => u (sub_eq_zero.mp (gridTest _ (not_exists_not.mp k)))
  obtain ⟨z,hz⟩ := ex
  refine ⟨z,a-b,hz,fun x => ?_⟩
  have v (p : MvPolynomial (Fin n) ℝ) :
      MvPolynomial.eval x (MvPolynomial.aeval f p) =
      MvPolynomial.eval (fun i => MvPolynomial.eval x (f i)) p := by
    induction p using MvPolynomial.induction_on with
    | C c => simp
    | add p q hp hq => simp only [map_add,hp,hq]
    | mul_X p i hp => simp only [map_mul,hp,MvPolynomial.aeval_X,MvPolynomial.eval_X]
  rw [← v,map_sub,l,sub_self,map_zero]


/-- Free chart coordinates, including the signs and one denominator slot. -/
abbrev Slots (a b : ℕ) :=
  (Σ i : Fin (b*a), Fin i.val) ⊕ Fin (b*a) ⊕ Unit ⊕
    (Fin b × Fin a × Fin a) ⊕ (Fin a × Fin b × Fin b) ⊕ (Fin b × Fin a × Fin a)

/-- Extend a strict lower triangle by skew symmetry. -/
def skew {n : ℕ} {R : Type} [CommRing R] (f : (Σ i : Fin n, Fin i.val) → R) :
    Matrix (Fin n) (Fin n) R := Matrix.of fun i j =>
  if h : j.val < i.val then f ⟨i,⟨j,h⟩⟩ else
  if h : i.val < j.val then -f ⟨j,⟨i,h⟩⟩ else 0

/-- Polynomial overparameterization of the entire shared orthogonal orbit. -/
def chart {a b : ℕ} {R : Type} [CommRing R] (x : Slots a b → R) :
    Matrix (Fin (b*a)) (Fin (b*a)) R :=
  let S := skew (fun i => x (.inl i))
  let d := fun i => x (.inr (.inl i))
  let r := x (.inr (.inr (.inl ())))
  let Q := r • ((1+S).adjugate * (1-S) * Matrix.diagonal d)
  let y := fun i => x (.inr (.inr (.inr i)))
  let C : Matrix (Fin (b*a)) (Fin (b*a)) R := Matrix.of fun i j =>
    let u := (finProdFinEquiv (m := b) (n := a)).symm i
    let v := (finProdFinEquiv (m := b) (n := a)).symm j
    ∑ k, y (.inl (u.1,u.2,k)) * y (.inr (.inl (k,u.1,v.1))) * y (.inr (.inr (v.1,k,v.2)))
  Q*C*Q.transpose

/-- Evaluation commutes with the chart, including its adjugate. -/
theorem chartEval {a b : ℕ} (x : Slots a b → ℝ) :
    (MvPolynomial.eval x).mapMatrix (chart MvPolynomial.X) = chart x := by
  let f := MvPolynomial.eval x
  have e : f.mapMatrix (skew (n := b*a) (fun i => MvPolynomial.X (Sum.inl i))) =
      skew (fun i => x (.inl i)) := by
    ext i j
    simp [RingHom.mapMatrix_apply,skew,f]; split_ifs <;> simp
  change f.mapMatrix (chart MvPolynomial.X) = chart x
  unfold chart
  dsimp only
  rw [map_mul,map_mul,show ∀ A : Matrix (Fin (b*a)) (Fin (b*a)) (MvPolynomial (Slots a b) ℝ),
      f.mapMatrix A.transpose = (f.mapMatrix A).transpose from fun A => rfl]
  have m (r : MvPolynomial (Slots a b) ℝ) (A : Matrix (Fin (b*a)) (Fin (b*a)) (MvPolynomial (Slots a b) ℝ)) :
      f.mapMatrix (r • A) = f r • f.mapMatrix A := by
    ext; simp [RingHom.mapMatrix_apply]
  simp only [m,map_mul,RingHom.map_adjugate,map_add,map_one,map_sub,e]
  have u : f.mapMatrix (Matrix.diagonal (fun i : Fin (b*a) => MvPolynomial.X (.inr (.inl i)))) =
      Matrix.diagonal (fun i => x (.inr (.inl i))) := by
    ext i j
    by_cases h : i = j <;> simp [RingHom.mapMatrix_apply,f,h]
  rw [u]
  simp only [f,MvPolynomial.eval_X]
  congr 2
  ext i j
  simp [RingHom.mapMatrix_apply]

/-- No restriction on the original factors or orthogonal gauge is needed. -/
theorem chartCovers {a b : ℕ} {C : Rect (b*a) (b*a)} (h : Fits a b C) :
    ∃ x : Slots a b → ℝ, chart x = C := by
  obtain ⟨Q,A,D,B,hq,l⟩ := h
  obtain ⟨S,d,r,t,g⟩ := cayley Q hq
  let z := fun i : (Σ i : Fin (b*a), Fin i.val) => S i.1 ⟨i.2,lt_trans i.2.isLt i.1.isLt⟩
  have k : skew z = S := by
    ext i j
    have c : S j i = -S i j := congrFun (congrFun t i) j
    simp only [skew, Matrix.of_apply,z]
    split
    · rfl
    · split
      · exact (congrArg Neg.neg c).trans (neg_neg _)
      · have e : i = j := by omega
        subst j
        linarith
  refine ⟨Sum.elim z (Sum.elim d (Sum.elim (fun _ => r)
    (Sum.elim (fun i => B i.1 i.2.1 i.2.2)
      (Sum.elim (fun i => D i.1 i.2.1 i.2.2) (fun i => A i.1 i.2.1 i.2.2))))),?_⟩
  change (r • ((1+skew z).adjugate * (1-skew z) * Matrix.diagonal d)) * closDense A D B *
    (r • ((1+skew z).adjugate * (1-skew z) * Matrix.diagonal d)).transpose = C
  rw [k,g,← l,← Matrix.mul_assoc,← Matrix.mul_assoc,mul_eq_one_comm.mp hq,Matrix.one_mul,
    Matrix.mul_assoc,mul_eq_one_comm.mp hq,Matrix.mul_one]


/-- The unnormalized chart still has a strict deficit at all required widths. -/
theorem slotCount (a b : ℕ) :
    Fintype.card (Slots a b) = b*a*(b*a-1)/2+b*a+1+b*a*a+a*b*b+b*a*a := by
  simp only [Slots,Fintype.card_sum,Fintype.card_sigma,Fintype.card_fin,Fintype.card_prod,
    Fintype.card_unit,Fin.sum_univ_eq_sum_range (fun i => i),sum_range_id]
  ring

/-- An integer matrix on a finite grid has a positive distance even to the orbit closure.
The grid radius and separation constant are existential, without a Bernstein estimate. -/
theorem rationalHardOperator {a b : ℕ} (h : Fintype.card (Slots a b) < b*a*(b*a)) :
    ∃ (N : ℕ) (W : Fin (b*a) → Fin (b*a) → ℕ) (c : ℝ),
      (∀ i j, W i j ≤ N) ∧ 0 < c ∧ ∀ C ∈ closure {C | Fits a b C},
      c ≤ opNormRect (Matrix.of (fun i j => (W i j:ℝ)) - C) := by
  let e := (finProdFinEquiv (m := b*a) (n := b*a))
  let flat {R : Type} (M : Matrix (Fin (b*a)) (Fin (b*a)) R) :=
    fun i => M (e.symm i).1 (e.symm i).2
  obtain ⟨z,P,hz,k⟩ := gridDeficit h (flat (chart MvPolynomial.X))
  let p (x : RVec (b*a*(b*a))) := MvPolynomial.eval x P
  let A := {x | p x = 0}
  have v : Continuous p := by
    unfold p
    clear hz k
    induction P using MvPolynomial.induction_on with
    | C r => simp; exact continuous_const
    | add f g hf hg => simp only [map_add]; exact hf.add hg
    | mul_X f i hf => simp only [map_mul,MvPolynomial.eval_X]; exact hf.mul (continuous_apply _)
  have cl : IsClosed A := isClosed_eq v continuous_const
  have sub : closure {C | Fits a b C} ⊆ flat ⁻¹' A := by
    apply closure_minimal _ (cl.preimage (by unfold flat; fun_prop))
    intro C hc
    obtain ⟨x,rfl⟩ := chartCovers hc
    change p (flat (chart x)) = 0
    rw [← chartEval x]
    exact k x
  obtain ⟨c,hc,r⟩ := Metric.isOpen_iff.mp cl.isOpen_compl (fun i => (z i:ℝ)) hz
  let W := fun i j => z (e (i,j))
  refine ⟨univ.sup z,W,c,fun i j => le_sup (f := z) (mem_univ _),hc,fun C u => ?_⟩
  by_contra! l
  apply r _ (sub u)
  rw [Metric.mem_ball, dist_comm,dist_eq_norm,pi_norm_lt_iff hc]
  intro i
  have t := (abs_entry_le_opNormRect (Matrix.of (fun j w => (W j w:ℝ))-C)
    (e.symm i).1 (e.symm i).2).trans_lt l
  simpa [W,flat,Real.norm_eq_abs] using t

/-- No assumptions on intermediate computation. An orthogonal basis can be shared at the head. -/
theorem sharedReadout {v n d : ℕ} (T : Rect v n) (W : Rect v d) (H : Rect d n)
    (Q : Rect d d) (hq : Q.transpose*Q = 1) (b : RVec v) (P : Rect v v) (R : Rect n n)
    (h : R.transpose.mulVec (fun _ => 1) = 0) (s : Finset (Fin n))
    {σ : ℝ} (k : s.card = d+1) (l : 0 ≤ σ) (t : ∀ i ∈ s, σ ≤ svdSingVal (P*T*R) i) :
    let Z := W*Q*(Q.transpose*H) + Matrix.of fun i _ => b i
    (P*Z*R).rank ≤ d ∧ σ ≤ opNormRect (P*(T-Z)*R) := by
  dsimp only
  rw [← Matrix.mul_assoc, Matrix.mul_assoc W Q, mul_eq_one_comm.mp hq,Matrix.mul_one]
  exact logit_rank_lower_bound T W H b P R h s k l t


/-- A scalar annihilator transfers any separation on a finite rational grid. -/
theorem gridTransfer {a b : ℕ} (W : Rect (b*a) (b*a)) {c : ℝ} (h : 0 < c)
    (s : ∀ C ∈ closure {C | Fits a b C}, c ≤ opNormRect (W-C)) :
    ∃ p : Rect (b*a) (b*a) → ℝ, p W = c ∧ (∀ C, Fits a b C → p C = 0) ∧
      ∀ C, Fits a b C → |p W|/1 ≤ opNormRect (W-C) := by
  let p := fun C => max (c - opNormRect (W-C)) 0
  have e : p W = c := by simp [p,opNormRect,h.le]
  have z (C) (k : Fits a b C) : p C = 0 :=
    max_eq_right (sub_nonpos.mpr (s C (subset_closure k)))
  exact ⟨p,e,z,hard W p one_pos z (fun C k => by
    rw [e,z C k,sub_zero,abs_of_pos h,one_mul]
    exact s _ (subset_closure k))⟩

/-- A concrete rational obstruction for the unit spectral ball and all its orthogonal gauges.
The unrestricted family instead has the existential grid obstruction. -/
theorem unitBallWitness {a b : ℕ} (n : 0 < b*a) (A B : Fin b → Rect a a)
    (D : Fin a → Rect b b) (h : opNormRect (closDense A D B) ≤ 1)
    (Q : Rect (b*a) (b*a)) (q : Q.transpose*Q = 1) :
    1 ≤ opNormRect ((2:ℝ) • (1 : Rect (b*a) (b*a)) - Q*closDense A D B*Q.transpose) := by
  let i : Fin (b*a) := ⟨0,n⟩
  let C := closDense A D B
  obtain ⟨u,l⟩ := opNormRect_le_one_of_isometry q
  have m : opNormRect (Q*C*Q.transpose) ≤ 1 := by
    apply (opNormRect_mul_le _ _).trans
    apply (mul_le_of_le_one_right (opNormRect_nonneg _) l).trans
    exact (opNormRect_mul_le _ _).trans ((mul_le_of_le_one_left (opNormRect_nonneg _) u).trans h)
  apply le_trans _ (abs_entry_le_opNormRect _ i i)
  apply le_trans _ (le_abs_self _)
  simp only [Matrix.sub_apply,Matrix.smul_apply,Matrix.one_apply_eq,smul_eq_mul,mul_one]
  change 1 ≤ 2 - (Q*C*Q.transpose) i i
  linarith [(le_abs_self _).trans ((abs_entry_le_opNormRect _ i i).trans m)]

/-- A small square geometry already certifies an integer witness without a norm cap. -/
theorem orbitExample :
    ∃ (N : ℕ) (W : Fin (8*8) → Fin (8*8) → ℕ) (c : ℝ), (∀ i j, W i j ≤ N) ∧
      0 < c ∧ ∀ C ∈ closure {C | Fits 8 8 C}, c ≤ opNormRect (Matrix.of
        (fun i j => (W i j:ℝ)) - C) :=
  rationalHardOperator (by rw [slotCount]; decide)


/-- Integer entries and a reciprocal error certificate for the 64 by 64 example. -/
abbrev Candidate := (Fin 64 → Fin 64 → ℕ) × ℕ

/-- Decode the nonnegative integer matrix exactly. -/
def target (x : Candidate) : Rect 64 64 := Matrix.of fun i j => (x.1 i j : ℝ)

/-- Rational lower bound against all limits of gauge realizations. -/
def separated (x : Candidate) : Prop :=
  ∀ C ∈ closure {C | Fits 8 8 C}, 1/((x.2:ℝ)+1) ≤ opNormRect (target x - C)

/-- The ordered enumeration contains a separating pair. -/
theorem codeExists : ∃ n : ℕ, ∃ x : Candidate, Encodable.encode x = n ∧ separated x := by
  obtain ⟨_,W,c,_,hc,s⟩ := orbitExample
  obtain ⟨m,h⟩ := exists_nat_one_div_lt hc
  exact ⟨_,(W,m),rfl,fun C u => h.le.trans (s C u)⟩

/-- Canonical first separating code. This definition uses classical tests over the orbit. -/
def firstCode : Candidate := by
  classical
  exact Classical.choose (Nat.find_spec codeExists)

/-- Uniquely specified rational witness and positive rational gap, without evaluating the code. -/
theorem canonicalGap :
    (∀ x, separated x → Encodable.encode firstCode ≤ Encodable.encode x) ∧
    0 < 1/((firstCode.2:ℝ)+1) ∧ separated firstCode ∧
    ∀ A D B, 1/((firstCode.2:ℝ)+1) ≤ opNormRect (target firstCode - closDense (a := 8) (b := 8) A D B) := by
  classical
  have g : Encodable.encode firstCode = Nat.find codeExists ∧ separated firstCode :=
    Classical.choose_spec (Nat.find_spec codeExists)
  refine ⟨fun x l => ?_,by positivity,g.2,?_⟩
  · exact g.1.le.trans (Nat.find_min' codeExists ⟨x,rfl,l⟩)
  · intro A D B
    have s : Fits 8 8 (closDense A D B) := ⟨1,A,D,B,by simp,by simp⟩
    exact g.2 (closDense A D B) (subset_closure s)

/-- A rational identity panel is at least one away from every width-one linear readout. -/
theorem readoutWitness (W : Rect 2 1) (H : Rect 1 2) :
    1 ≤ opNormRect (1-W*H) :=
  rank_deficient_identity_op_lower ((Matrix.rank_mul_le_left W H).trans_lt
    ((Matrix.rank_le_card_width W).trans_lt (by simp)))

/-- Inhabited decay, balance and threshold hypotheses at positive scales. -/
theorem scaleWitness :
    (∃ i : Fin 3, (8:ℝ)^(1-1/(3:ℝ)) ≤ 8/(2:ℝ) ∧ i.val < 3) ∧
    (∃ t : ℝ, 0 < t ∧ HasDerivAt (fun x : ℝ => (x^3-4)^2/2+3*3*x^2/2) 0 t) ∧
    (1-(1:ℝ)*1*((1-(1-1*(1/2))^((1:ℝ)/3))/(1*1)))^3 = 1-1*(1/2) := by
  obtain ⟨i,hi⟩ := (balancedLegSensitivity (by decide : 0 < 3) (fun _ => 2)
    (by intros; norm_num) (show (0:ℝ) < 8 by norm_num) (by norm_num)).1
  refine ⟨⟨i,by simpa using hi,i.isLt⟩,
    (tripleSaddleThreshold (by norm_num) (by norm_num)).mpr (by norm_num),?_⟩
  exact (clos3WeightDecayBall (by norm_num : (0:ℝ) < 1) (by norm_num : (0:ℝ) ≤ 1)
    (by norm_num : (0:ℝ) < 1/2) (by norm_num : (0:ℝ) < 1) (by norm_num)).1

/-- The safeguarded bound applies to an actual accepted nonzero projected step. -/
theorem acceptedWitness :
    ∃ t < (1:ℕ), (‖(if t = 0 then (1:ℝ) else 1/2)-1/2‖/(1/2))^2 ≤
      2*((1:ℝ)^2/2-0)/((1/2)*(1-(1/2)*1)*1) := by
  let x := fun t : ℕ => if t = 0 then (1:ℝ) else 1/2
  have k := protectedProjectedDescent (K := Set.Icc (0:ℝ) 1) (η := 1/2) (L := 1)
    (b := 0) (by norm_num) (by norm_num) (fun z => z^2/2) x x (fun _ => 1/2)
    (by decide : 0 < 1) (by intro i; unfold x; split <;> norm_num)
    (by intro z _; positivity)
    (by intro t ht; have : t = 0 := by omega
        subst t; exact descentWitness.1)
    (by intro t ht; have : t = 0 := by omega
        subst t; norm_num [x,Real.norm_eq_abs])
    (by intro t _; simp [x])
  simpa [x] using k


/-- Actual trainable banks of a single square feature group. Layer extras are separate. -/
structure NativeClosFeature (a b : ℕ) where
  /-- Up projection. -/
  up : Banks a b
  /-- Gate projection. -/
  gate : Banks a b
  /-- Down projection. -/
  down : Banks a b

/-- Erasure into executable Hub semantics. -/
def NativeClosFeature.toFeature {a b : ℕ} (F : NativeClosFeature a b) :
    Feature (b*a) (b*a) := ⟨realize F.up,realize F.gate,realize F.down⟩

/-- Scalar slots of three banks of three factors. -/
def nativeFeatureParams (a b : ℕ) := 3*(b*a*a+a*b*b+b*a*a)

/-- The Qwen backbone excluding FFNs, with a choice of embedding count. -/
def backbone (copies : ℕ) :=
  let d := 3584
  copies*152064*d + 28*(2*d*(d+512)+d+1024)+57*d

/-- Design A stores three groups per layer and ties the embedding. -/
def nativeStudentLedger := backbone 1 + 28*3*nativeFeatureParams 32 112

/-- Hybrid trainable slots include one pair of coefficients per pair per layer. -/
def hybridTrain := 28*3*nativeFeatureParams 32 112+28*3584

/-- Model scalars of the two hybrid variants. -/
def hybridStudentLedger (tied : Bool) := backbone (if tied then 1 else 2)+hybridTrain

/-- Two tiers of 16-byte factual records. -/
def tableBytes := 16*(2^18+2^20 : ℕ)

/-- O6 persistent bytes with frozen BF16 slots and a separate table tariff. -/
def o6TrainingBytes (frozen train table : ℕ) := 2*frozen+8*train+table

/-- AdamW persistent bytes under the 16-byte trainable-slot convention. -/
def adamWTrainingBytes (frozen train table : ℕ) := 2*frozen+16*train+table

/-- Persistent storage only. Headroom excludes activations and workspace. -/
theorem physicalLedger :
    let t := V73.OneShotQwen25Dense.params 152064 3584 28 28 4 18944 2
    let a := nativeStudentLedger
    let b := hybridStudentLedger false
    let u := hybridStudentLedger true
    let o := o6TrainingBytes 0 a 0
    let w := adamWTrainingBytes 0 a 0
    let v := o6TrainingBytes (backbone 2) hybridTrain tableBytes
    let z := o6TrainingBytes (backbone 1) hybridTrain tableBytes
    let l := 23659151360
    t = 7615616512 ∧ 2*t = 15231233024 ∧
    a = 1526371840 ∧ 2*a = 3052743680 ∧ o = 12210974720 ∧
    w = 24421949440 ∧ l < w ∧ 2*t+o = 27442207744 ∧ l+3783056384 = 2*t+o ∧
    backbone 2 = 1912411648 ∧ 28*3*nativeFeatureParams 32 112 = 158957568 ∧
    28*3584 = 100352 ∧ hybridTrain = 159057920 ∧ b = 2071469568 ∧
    tableBytes = 20971520 ∧ 2*b+tableBytes = 4163910656 ∧
    v = 5118258176 ∧ 2*t+v = 20349491200 ∧ 2*t+v+3309660160 = l ∧
    u = 1526472192 ∧ 2*u+tableBytes = 3073915904 ∧
    z = 4028263424 ∧ 2*t+z = 19259496448 ∧ 2*t+z < l := by decide

/-- Semantic refinement with the corresponding design ledger. -/
theorem nativeFeatureRefinement {a b : ℕ} (F : NativeClosFeature a b) (x : RVec (b*a)) :
    swigluOut F.toFeature x = lin (realize F.down) (fun i =>
      swigluScalar (lin (realize F.gate) x i) (lin (realize F.up) x i)) ∧
    nativeFeatureParams a b = 3*(b*a*(2*a+b)) ∧ (type_of% physicalLedger) :=
  ⟨rfl,by unfold nativeFeatureParams; ring,physicalLedger⟩

/-- Two actual native groups square every coordinate and exactly match every spike. -/
theorem nativePair {a b : ℕ} (hd : 0 < b*a) :
    ∃ F G : NativeClosFeature a b,
      (∀ x, swigluOut F.toFeature x + swigluOut G.toFeature x = fun i => x i ^ 2) ∧
      ∀ i, klSoftmax (spike i) (swigluOut F.toFeature (spike i) +
        swigluOut G.toFeature (spike i)) = 0 := by
  obtain ⟨A,D,B,l⟩ := diagonal_mem_closDense (a := a) (b := b) (fun _ => 1)
  obtain ⟨X,Y,Z,k⟩ := diagonal_mem_closDense (a := a) (b := b) (fun _ => -1)
  rw [Matrix.diagonal_one] at l
  rw [← Matrix.diagonal_neg, Matrix.diagonal_one] at k
  let U : Banks a b := (A,D,B)
  let V : Banks a b := (X,Y,Z)
  let F : NativeClosFeature a b := ⟨U,U,U⟩
  let G : NativeClosFeature a b := ⟨V,V,U⟩
  have h (x : RVec (b*a)) :
      swigluOut F.toFeature x + swigluOut G.toFeature x = fun i => x i ^ 2 := by
    simp only [F,G,U,V,NativeClosFeature.toFeature,realize,← l,← k,pair]
    exact Matrix.one_mulVec _
  refine ⟨F,G,h,fun i => ?_⟩
  rw [h]
  apply (zeroKLIffShift hd _ _).mpr
  exact ⟨0,fun j => by by_cases h : i = j <;> simp [spike,h]⟩

/-- Matched BF16 slots and exact positive Qwen-width mean KL gap. -/
theorem qwenParity :
    6*(3584*(2*32+112))+8*236544 = 3*3584*528 ∧ 3*3584*528 = 5677056 ∧
    2*5677056 = 11354112 ∧ 528 < 3583 ∧
    3584*(3584+3*32+2*112-4)/2 < 3584^2 ∧
    (type_of% (@nativePair 32 112 (by decide))) ∧
    ∀ (π : Equiv.Perm (Fin 3584)) (c : RVec 3584) (W : Rect 3584 528) (h : Fin 3584 → RVec 528),
      let L := 3055/(4*3584*(3583+Real.exp 1))
      0 < L ∧ L ≤ (1/3584:ℝ) * ∑ i, klSoftmax (spike (π i)) (c+W.mulVec (h i)) := by
  refine ⟨by decide,by decide,by decide,by decide,by decide,nativePair (by decide),?_⟩
  intro π c W h
  convert! matchedRankKL (by decide) (by decide) π c W h using 2
  norm_num


/-- Width-specific laws. Feasibility, rank, distortion and descent keep their hypotheses. -/
def prerequisites (G : HubSpec) : Prop :=
  (type_of% (@rotationLaw G.d (G.d/2))) ∧
  (type_of% (@givensContainsUngauged G.d (G.d/2))) ∧
  (type_of% givensStrictExtension) ∧
  (type_of% (@blockLocalInvariant 32 (G.d/32))) ∧
  (type_of% @frozenInterfaceFloor) ∧
  (type_of% @protectedFeasibilityGate) ∧
  (type_of% @warmStartCrossover) ∧
  (type_of% @warmStartFloorObstruction) ∧
  (type_of% (@matchedRankKL G.d)) ∧
  (type_of% @sharedReadout) ∧
  (type_of% @factRateDistortion) ∧
  (type_of% @twoCuts) ∧
  (type_of% (@compactClosMinimizer 32 (G.d/32))) ∧
  (type_of% (@balancedLegSensitivity 3 (by decide))) ∧
  (type_of% (@threeFactorPerturb G.d)) ∧
  (type_of% @clos3WeightDecayBall) ∧
  (type_of% @projectionExists) ∧
  (type_of% @protectedProjectedDescent) ∧
  (type_of% (@nativeFeatureRefinement 32 (G.d/32)))

/-- Seven ready schedules inherit the physical construction, genuine orbit obstruction,
conditional training laws and the extra-byte crossover. No checkpoint fit is assumed. -/
theorem sevenClos3Bridge (G : HubSpec) (hg : G ∈ family) :
    (type_of% (seven G hg)) ∧ (type_of% (DLSSDistillation.sevenDLSSDistillSpeedup G hg)) ∧
    prerequisites G ∧
    let b := G.d/32
    G.d = b*32 ∧ G.d = 2*(G.d/2) ∧
    G.d*(G.d+3*32+2*b-4)/2 < G.d^2 ∧
    (∃ F H : NativeClosFeature 32 b, ∀ i, klSoftmax (spike i)
      (swigluOut F.toFeature (spike i) + swigluOut H.toFeature (spike i)) = 0) ∧
    ∃ (W : Fin (b*32) → Fin (b*32) → ℕ) (c : ℝ), 0 < c ∧
      ∀ C ∈ closure {C | Fits 32 b C}, c ≤ opNormRect (Matrix.of
        (fun i j => (W i j:ℝ)) - C) := by
  refine ⟨seven G hg,DLSSDistillation.sevenDLSSDistillSpeedup G hg,
    ⟨@rotationLaw _ _,@givensContainsUngauged _ _,givensStrictExtension,
      @blockLocalInvariant _ _,@frozenInterfaceFloor,@protectedFeasibilityGate,
      @warmStartCrossover,@warmStartFloorObstruction,@matchedRankKL _,@sharedReadout,
      @factRateDistortion,@twoCuts,@compactClosMinimizer _ _,@balancedLegSensitivity 3 (by decide),
      @threeFactorPerturb _,@clos3WeightDecayBall,@projectionExists,@protectedProjectedDescent,
      @nativeFeatureRefinement _ _⟩,?_⟩
  have all : family.all (fun H => decide (let d := H.d; let b := d/32
    d = b*32 ∧ d = 2*(d/2) ∧ d*(d+3*32+2*b-4)/2 < d^2 ∧ 0 < b*32 ∧
    b*32*(b*32-1)/2+b*32+1+b*32*32+32*b*b+b*32*32 < b*32*(b*32))) = true := by decide
  obtain ⟨hd,he,hl,hp,hs⟩ := of_decide_eq_true (List.all_eq_true.mp all G hg)
  obtain ⟨F,H,_,k⟩ := nativePair (a := 32) (b := G.d/32) hp
  obtain ⟨_,W,c,_,u,v⟩ := rationalHardOperator (a := 32) (b := G.d/32)
    (by rw [slotCount]; exact hs)
  exact ⟨hd,he,hl,⟨F,H,k⟩,W,c,u,v⟩

end
end Chord.V80.Clos3BB
