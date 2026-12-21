-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.BridgeTailTighteningV80
namespace Chord.V80.DecodeRegimeOptimization
noncomputable section
open Finset Chord Chord.V70 Chord.V73 Chord.V73.GroupedPaged.Subquadratic
open ParetoHub AdaptiveRetrieval Real DenseAttentionBridge BridgeTailTightening
open Chord.V67 hiding Vec
open ExecutableHub hiding upper
open Chord.V73.UnifiedRep
open Matrix
variable {n d m T K g : ℕ} {G : Cells}
section
variable {v r : ℕ}

/-- Matrix contraction on Euclidean query space. Store C transposed. -/
def contract (A : Matrix (Fin v) (Fin d) ℝ) (q : Vec d) : Vec v := A.toEuclideanLin q

/-- Frobenius control without a spectral certificate. -/
theorem frobeniusBound (A : Matrix (Fin v) (Fin d) ℝ) (q : Vec d) :
    ‖contract A q‖ ≤ √(∑ i, ∑ j, A i j ^ 2) * ‖q‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp
  rw [mul_pow, sq_sqrt (by positivity), EuclideanSpace.norm_sq_eq,
    EuclideanSpace.norm_sq_eq, sum_mul]
  simp only [Real.norm_eq_abs, sq_abs]
  exact sum_le_sum fun i _ => sum_mul_sq_le_sq_mul_sq univ (A i) q.ofLp

/-- Evaluate the rank-r surrogate in two contractions. -/
theorem factor (C : Matrix (Fin d) (Fin v) ℝ) (U : Matrix (Fin d) (Fin r) ℝ)
    (V : Matrix (Fin v) (Fin r) ℝ) (q : Vec d) :
    contract (V*Uᵀ) q = contract V (contract Uᵀ q) ∧
    ‖contract Cᵀ q - contract V (contract Uᵀ q)‖ ≤
      √(∑ i, ∑ j, (Cᵀ i j - (V*Uᵀ) i j)^2) * ‖q‖ := by
  have h : contract (V*Uᵀ) q = contract V (contract Uᵀ q) := by
    apply WithLp.ofLp_injective
    exact (mulVec_mulVec q.ofLp V Uᵀ).symm
  refine ⟨h,?_⟩
  rw [← h]
  simpa only [contract,map_sub,LinearMap.sub_apply,Matrix.sub_apply] using frobeniusBound (Cᵀ - V*Uᵀ) q

end
section
variable {v r : ℕ}
/-- Count, reduced key sum, full value sum and reduced value-by-key cross moment. -/
abbrev Remote (r v : ℕ) := ℕ × RVec r × RVec v × Matrix (Fin v) (Fin r) ℝ

/-- Shared key coordinates permit a single accumulated state. -/
def remote (u : Cell) (k : Stream r) (w : Stream v) : Remote r v :=
  ∑ i ∈ u, (1, k i, w i, vecMulVec (w i) (k i))

/-- One rank-one update per newly remote token. -/
theorem remoteStep (k : Stream r) (w : Stream v) (T : ℕ) :
    remote (range (T+1)) k w =
      remote (range T) k w + (1, k T, w T, vecMulVec (w T) (k T)) := sum_range_succ _ _

/-- The affine evaluation shared by value and normalizer lanes. -/
def remoteLane (q : RVec r) (l D b : ℝ) (x : RVec r) :=
  exp (l - DenseAttentionBridge.gap D / 2) * ((1 - DenseAttentionBridge.slope D*l) * b +
    DenseAttentionBridge.slope D * dot q x)

/-- Estimated partition function from count and key sum. -/
def remoteZ (s : Remote r v) (q : RVec r) (l D : ℝ) := remoteLane q l D s.1 s.2.1

/-- Running moments and a coordinate box, initialized to include the origin. -/
abbrev SmoothState (r v : ℕ) := Remote r v × Box r
/-- FP32 count, enclosure error, moments and both coordinate extrema. -/
def smoothSlots (r v : ℕ) := 2+r+v+r*v+2*r
/-- Two coordinate comparisons per reduced dimension. -/
def smoothStep (s : SmoothState r v) (k : RVec r) (w : RVec v) : SmoothState r v :=
  (s.1+(1,k,w,vecMulVec w k),⟨fun i => min (s.2.lo i) (k i),fun i => max (s.2.hi i) (k i)⟩)
/-- Stream a remote prefix. -/
def smooth (k : Stream r) (w : Stream v) : ℕ → SmoothState r v
  | 0 => (0,⟨0,0⟩)
  | t+1 => smoothStep (smooth k w t) (k t) (w t)
/-- No history is needed to maintain the two invariants. -/
theorem smoothInvariant (k : Stream r) (w : Stream v) (t : ℕ) :
    let s := smooth k w t
    s.1 = remote (range t) k w ∧ ∀ i < t, ∀ j, s.2.lo j ≤ k i j ∧ k i j ≤ s.2.hi j := by
  induction t with
  | zero => simp [smooth,remote]
  | succ t ih =>
    refine ⟨by simp only [smooth,smoothStep,ih.1,remoteStep],fun i hi j => ?_⟩
    rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ hi) with rfl|b
    · exact ⟨min_le_right _ _,le_max_right _ _⟩
    exact ⟨(min_le_left _ _).trans (ih.2 i b j).1,(ih.2 i b j).2.trans (le_max_left _ _)⟩
/-- Approximate projection widens both endpoints. -/
theorem smoothEnclosure (k : Stream r) (w : Stream v) (q : Vec r) (x : ℕ → ℝ)
    {ε : ℝ} (h : ∀ i < T, |dot q.ofLp (k i)-x i| ≤ ε) :
    let b := (smooth k w T).2
    ∀ i < T, boxL q b - ε ≤ x i ∧ x i ≤ boxU q b + ε := by
  intro b i hi
  have a (p : Vec r) : dot p.ofLp (k i) ≤ boxU p b := by
    have z := (smoothInvariant k w T).2 i hi
    simpa [dot,EuclideanSpace.inner_eq_star_dotProduct,dotProduct,mul_comm] using
      boxPoint p (WithLp.toLp 2 (k i)) b (fun j => (z j).1) (fun j => (z j).2)
  have u := a (-q)
  simp [dot] at u
  unfold boxL
  have e : -boxU (-q) b ≤ dot q.ofLp (k i) := by unfold dot; linarith
  constructor <;> linarith [a q,(abs_le.mp (h i hi)).1,(abs_le.mp (h i hi)).2]
/-- Exact local scores and approximate remote scores share one partition function. -/
def SmoothOn {r v : ℕ} (T n : ℕ) (k : Stream r) (w : Stream v) : Prop :=
  ∀ (q : Vec r) (x : ℕ → ℝ)
    (j : Fin v) (ε M : ℝ), 0 < T → 0 ≤ ε →
    (∀ i < T, |dot q.ofLp (k i)-x i| ≤ ε) → (∀ i < T+n, |w i j| ≤ M) →
    let s := smooth k w T
    let l := boxL q s.2 - ε
    let D := boxU q s.2 + ε - l
    let a := fun (f : ℕ → ℝ) => ∑ i ∈ range n, exp (x (T+i))*f (T+i)
    let N := remoteLane q.ofLp l D (s.1.2.2.1 j) (s.1.2.2.2 j)
    let Z := remoteZ s.1 q.ofLp l D
    let b := D^2/16 + ε
    smoothSlots r v = 2+r+v+r*v+2*r ∧
    smooth k w (T+1) = smoothStep s (k T) (w T) ∧
    (∀ i < T, l ≤ x i ∧ x i ≤ l+D) ∧
    0 < Z+a (fun _ => 1) ∧
    |(N+a (fun i => w i j))/(Z+a (fun _ => 1)) -
      readout (fun i : Fin (T+n) => x i) (fun i => w i j)| ≤ 2*tanh (b/2)*M
/-- Uniform smooth state law. -/
def SmoothLaw (v : ℕ) := ∀ (r T n : ℕ) (k : Stream r) (w : Stream v), SmoothOn T n k w
/-- Running enclosure, positive normalizer and joint readout accuracy. -/
theorem smoothCert (v : ℕ) : SmoothLaw v := by
  intro r T n k w q x j ε M ht he h hv s l D a N Z b
  have bounds (i) (hi : i < T) : l ≤ x i ∧ x i ≤ l+D := by
    rw [show l+D = boxU q s.2 + ε by unfold D; ring]
    exact smoothEnclosure k w q x h i hi
  refine ⟨rfl,rfl,bounds,?_⟩
  have u (i) (hi : i < T) : l ≤ dot q.ofLp (k i) ∧ dot q.ofLp (k i) ≤ l+D := by
    have z := smoothEnclosure k w q (fun i => dot q.ofLp (k i)) (T := T) (ε := 0) (by simp) i hi
    unfold D l s
    constructor <;> linarith [z.1,z.2]
  let f := fun i => if i < T then fitted l D (dot q.ofLp (k i)) else x i
  let y := fun i : Fin (T+n) => f i
  have ht' : 0 < T+n := by omega
  have g (p : ℕ → ℝ) :
      moment (range T) q.ofLp k p l D + a p = ∑ i : Fin (T+n), exp (y i)*p i := by
    rw [momentEq _ _ _ _ _ _ (fun i hi => (u i (mem_range.mp hi)).1)
      (by linarith [(u 0 ht).1,(u 0 ht).2]),Fin.sum_univ_eq_sum_range (fun i => exp (f i)*p i),sum_range_add]
    exact congrArg₂ (· + ·) (sum_congr rfl fun i hi => by simp [f,mem_range.mp hi])
      (sum_congr rfl fun i _ => by simp [f])
  have z : Z+a (fun _ => 1) = ∑ i, exp (y i) := by
    simpa [Z,s,(smoothInvariant k w T).1,remoteZ,remoteLane,remote,Prod.fst_sum,Prod.snd_sum,
      Finset.sum_apply,dot,moment] using g (fun _ => 1)
  have e : N+a (fun i => w i j) = ∑ i, exp (y i)*w i j := by
    simpa [N,s,(smoothInvariant k w T).1,remoteLane,remote,Prod.fst_sum,Prod.snd_sum,dot,Finset.sum_apply,
      Matrix.sum_apply,vecMulVec_apply,moment,mul_comm] using g (fun i => w i j)
  rw [z,e]
  refine ⟨sum_exp_pos ht' y,?_⟩
  have t := envelope ht' (fun i => x i) y (fun i => w i j) (show 0 ≤ b by unfold b; positivity)
    ((abs_nonneg _).trans (hv 0 ht')) (fun i => by rw [Real.norm_eq_abs]; exact hv i i.isLt)
    (by
      intro i
      by_cases hi : i.val < T
      · simp only [y,f,ite_eq_left hi]
        exact (abs_sub_le _ _ _).trans (add_le_add
          ((fit (u i hi).1 (u i hi).2).1.trans (fit (u i hi).1 (u i hi).2).2.1) (h i hi))
      simp [y,f,hi,b,show 0 ≤ D^2/16 + ε by positivity])
  have r₁ : (∑ i, exp (y i)*w i j)/(∑ i, exp (y i)) = readout y (fun i => w i j) := by
    rw [sum_div]; exact sum_congr rfl fun i _ => by simp only [softmaxVec,smul_eq_mul]; ring
  rw [r₁,← Real.norm_eq_abs]
  exact t.2.2

end
section
variable (q₁ q₂ : Vec d) (k : ℕ → Vec d) (z : Vec d) {u : Cell} {δ R : ℝ}

/-- Shift both cached endpoints by the score drift at the center, paying only for residuals. -/
theorem driftInterval (hd : ‖q₂ - q₁‖ ≤ δ) (hr : ∀ i ∈ u, ‖k i - z‖ ≤ R) {i : ℕ} (hi : i ∈ u) :
    tightLower q₁ k z u + inner ℝ (q₂ - q₁) z - δ*R ≤ inner ℝ q₂ (k i) ∧
    inner ℝ q₂ (k i) ≤ tightUpper q₁ k z u + inner ℝ (q₂ - q₁) z + δ*R := by
  have h : u.Nonempty := ⟨i, hi⟩
  have b := enclosed q₁ (k i) (boxOn k u h) (ballOn k z u h)
    (fun j => inf'_le (fun t => k t j) hi) (fun j => le_sup' (fun t => k t j) hi)
    (le_sup' (fun t => ‖k t - z‖) hi)
  have a := abs_le.mp ((abs_real_inner_le_norm (q₂ - q₁) (k i - z)).trans
    (mul_le_mul hd (hr i hi) (norm_nonneg _) ((norm_nonneg _).trans hd)))
  rw [inner_sub_right, inner_sub_left] at a
  simp only [tightLower, tightUpper, dite_eq_left h]
  unfold AdaptiveRetrieval.lower at b
  constructor <;> linarith [a.1, a.2, b.1, b.2]

end
/-- One budget controlling both normalizers, forward KL, TV and every retrieval event. -/
def Budget (x y : RVec T) (w : ℝ) : Prop :=
  |logSumExp y - logSumExp x| ≤ w ∧ klSoftmax x y ≤ 2*w ∧
  (∑ i, |softmaxVec y i - softmaxVec x i|)/2 ≤ w ∧
  ∀ A : Finset (Fin T), |(∑ i ∈ A, softmaxVec y i) - ∑ i ∈ A, softmaxVec x i| ≤ w

/-- Pass a score envelope to the actual mass-weighted bridge. -/
theorem budgetOf (c : Cover G (range T) m) (ht : 0 < T) (x y : RVec T) (p e : Cell → ℝ)
    (h : ∀ u ∈ G, ∀ i : Fin T, i.val ∈ u → |y i - x i| ≤ e u)
    (hp : ∀ u ∈ G, cellMass x u ≤ p u ∧ cellMass y u ≤ p u)
    {w : ℝ} (hw : weighted G p e ≤ w) : Budget x y w := by
  obtain ⟨a,b,l,t⟩ := massWeighted c ht x y p e h hp
  exact ⟨a.trans hw,b.trans (by linarith),l.trans hw,fun A => (t A).trans hw⟩

/-- Inflate stored masses using a uniform absolute logit displacement. -/
theorem inflate (ht : 0 < T) (x y : RVec T) {a : ℝ} (h : ∀ i, |y i-x i| ≤ a) (u : Cell) :
    cellMass y u ≤ exp (2*a)*cellMass x u := by
  have l : (∑ i, exp (x i)) ≤ exp a * ∑ i, exp (y i) := by
    rw [mul_sum]
    exact sum_le_sum fun i _ => by rw [← exp_add]; exact exp_le_exp.mpr (by linarith [(abs_le.mp (h i)).1])
  unfold cellMass
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  split_ifs with hi
  · have b : exp (y ⟨i,hi⟩) ≤ exp a * exp (x ⟨i,hi⟩) := by
      rw [← exp_add]; exact exp_le_exp.mpr (by linarith [(abs_le.mp (h ⟨i,hi⟩)).2])
    unfold softmaxVec
    rw [← mul_div_assoc, div_le_div_iff₀ (sum_exp_pos ht _) (sum_exp_pos ht _), two_mul,exp_add]
    exact (mul_le_mul b l (sum_exp_pos ht _).le (by positivity)).trans_eq (by ring)
  · simp

/-- Score row on the current query. -/
def scores (q : Vec d) (k : ℕ → Vec d) : RVec T := fun i => inner ℝ q (k i)

/-- Re-evaluate the positive affine fit on cached cells without rerouting. -/
def reuse (G : Cells) (k : ℕ → Vec d) (z : Cell → Vec d) (R : Cell → ℝ)
    (a q : Vec d) (δ : ℝ) : RVec T :=
  fun i => approxScore G
    (fun u => tightLower a k (z u) u + inner ℝ (q-a) (z u) - δ*R u)
    (fun u => tightWidth a k (z u) u + 2*δ*R u) (fun j => inner ℝ q (k j)) i

/-- Pointwise drift envelope for the re-evaluated affine scores. -/
theorem reusePoint (c : Cover G (range T) m) (k : ℕ → Vec d) (z : Cell → Vec d)
    (R : Cell → ℝ) (a q : Vec d) {δ : ℝ} (hd : ‖q-a‖ ≤ δ)
    (hr : ∀ u ∈ G, ∀ i ∈ u, ‖k i-z u‖ ≤ R u) (u : Cell) (hu : u ∈ G)
    (i : Fin T) (hi : i.val ∈ u) :
    |reuse G k z R a q δ i - scores q k i| ≤ tightWidth a k (z u) u/2 + δ*R u := by
  obtain ⟨l,h⟩ := driftInterval a q k (z u) hd (hr u hu) hi
  let D := tightWidth a k (z u) u + 2*δ*R u
  have w : inner ℝ q (k i) ≤ tightLower a k (z u) u + inner ℝ (q-a) (z u) - δ*R u + D := by
    unfold D tightWidth; linarith
  have b : DenseAttentionBridge.gap D ≤ D := by
    rcases (show 0 ≤ D by linarith).eq_or_lt with e | e
    · simp [← e,DenseAttentionBridge.gap,DenseAttentionBridge.slope]
    exact (gapRange e).2
  unfold reuse scores approxScore
  rw [sum_eq_single_of_mem u hu,ite_eq_left hi]
  · exact (fit l w).1.trans (by unfold D at b ⊢; linarith)
  exact fun v hv ne => ite_eq_right fun hj => ne (c.unique v hv u hu i hj hi)

/-- Old masses alone suffice given one maximum over the cached cells. -/
theorem cachedCaps (c : Cover G (range T) m) (ht : 0 < T)
    (k : ℕ → Vec d) (z : Cell → Vec d) (R : Cell → ℝ) (a q : Vec d) {δ B : ℝ}
    (hd : ‖q-a‖ ≤ δ) (hr : ∀ u ∈ G, ∀ i ∈ u, ‖k i-z u‖ ≤ R u)
    (hb : ∀ u ∈ G, tightWidth a k (z u) u/2 + δ*R u + δ*(R u+‖z u‖) ≤ B) :
    ∀ u ∈ G, let p := exp (2*B)*cellMass (T := T) (scores a k) u
      cellMass (T := T) (scores q k) u ≤ p ∧ cellMass (T := T) (reuse G k z R a q δ) u ≤ p := by
  have e (i : Fin T) :
      |scores q k i - scores a k i| ≤ B ∧ |reuse G k z R a q δ i - scores a k i| ≤ B := by
    obtain ⟨u,hu,hi⟩ := c.total i (mem_range.mpr i.isLt)
    have l := reusePoint c k z R a q hd hr u hu i hi
    have r : ‖k i‖ ≤ R u + ‖z u‖ := by
      simpa using (norm_sub_le_norm_sub_add_norm_sub (k i) (z u) 0).trans
        (add_le_add (hr u hu i hi) le_rfl)
    have b : |scores q k i - scores a k i| ≤ δ*(R u+‖z u‖) := by
      unfold scores
      rw [← inner_sub_left]
      exact (abs_real_inner_le_norm _ _).trans (mul_le_mul hd r (norm_nonneg _) ((norm_nonneg _).trans hd))
    exact ⟨by linarith [(abs_nonneg _).trans l,hb u hu],
      (abs_sub_le _ (scores q k i) _).trans ((add_le_add l b).trans (hb u hu))⟩
  exact fun u _ => ⟨inflate ht _ _ (fun i => (e i).1) u,inflate ht _ _ (fun i => (e i).2) u⟩

/-- Reuse is certified on the common prefix. Each bank may use its own center per cell. -/
theorem reuseGate (c : Cover G (range T) m) (ht : 0 < T) (k : ℕ → Vec d)
    (z : Cell → Vec d) (R p : Cell → ℝ) (a q : Vec d) {δ ε : ℝ}
    (hd : ‖q-a‖ ≤ δ) (hr : ∀ u ∈ G, ∀ i ∈ u, ‖k i-z u‖ ≤ R u)
    (hp : ∀ u ∈ G, cellMass (T := T) (scores q k) u ≤ p u ∧
      cellMass (T := T) (reuse G k z R a q δ) u ≤ p u)
    (gate : weighted G p (fun u => tightWidth a k (z u) u/2) + δ*weighted G p R ≤ ε) :
    Budget (T := T) (scores q k) (reuse G k z R a q δ) ε := by
  refine budgetOf c ht _ _ p (fun u => tightWidth a k (z u) u/2 + δ*R u) ?_ hp ?_
  · exact reusePoint c k z R a q hd hr
  · refine le_trans (le_of_eq ?_) gate
    unfold weighted
    rw [mul_sum,← sum_add_distrib]
    exact sum_congr rfl fun u _ => by ring

/-- Signed error in the partition function. -/
theorem denominatorError {x y z t e : ℝ} (ht : |t| < z) (h : |x-y| ≤ e) :
    |x/(z+t)-y/z| ≤ (e + |t| *|y/z|)/(z-|t|) := by
  have hz := (abs_nonneg _).trans_lt ht
  have p : z-|t| ≤ z+t := by linarith [neg_le_abs t]
  have hp := (sub_pos.mpr ht).trans_le p
  rw [show x/(z+t)-y/z = ((x-y)-t*(y/z))/(z+t) by field_simp; ring,abs_div,abs_of_pos hp]
  exact div_le_div₀ (add_nonneg ((abs_nonneg _).trans h) (by positivity))
    ((abs_sub _ _).trans (add_le_add h (abs_mul _ _).le)) (sub_pos.mpr ht) p
/-- Uncentered key-by-value sums. Take t = 0 for the exact denominator. -/
def LowLaw (d : ℕ) : Prop :=
  ∀ {T m r : ℕ} {G : Cells}, Cover G (range T) m → 0 < T →
    ∀ (q : Vec d) (k w : Stream d) (U V : Cell → Rect d r) (j : Fin d) (l D : Cell → ℝ) (b M : ℝ),
    Bounds G l D (fun i => dot q.ofLp (k i)) → 0 ≤ b → 0 ≤ M →
    (∀ u ∈ G, DenseAttentionBridge.gap (D u)/2 ≤ b) → (∀ i < T, |w i j| ≤ M) →
    let C := fun u : Cell => Matrix.of fun i h => ∑ s ∈ u, k s i * w s h
    let E := fun u => √(∑ i, ∑ h, ((C u)ᵀ i h - (V u*(U u)ᵀ) i h)^2) * ‖q‖
    let a := fun u => exp (l u - DenseAttentionBridge.gap (D u)/2)
    let f := fun u => DenseAttentionBridge.slope (D u)
    let N := ∑ u ∈ G, a u * ((1 - f u*l u)*(∑ s ∈ u, w s j) +
      f u * contract (V u) (contract (U u)ᵀ q) j)
    let Z := totalLane G l D q.ofLp k (fun _ => 1)
    0 < Z ∧ ∀ t : ℝ, |t| < Z →
      |N/(Z+t) - readout (fun i : Fin T => dot q.ofLp (k i)) (fun i => w i j)| ≤
        2*tanh (b/2)*M + ((∑ u ∈ G, |a u*f u| *E u) +
          |t| *|bridge G l D q.ofLp k (fun i => w i j)|)/(Z-|t|)
/-- Factored multi-cell lane against dense softmax. -/
theorem lowCert (d : ℕ) : LowLaw d := by
  intro T m r G c ht q k w U V j l D b M h hb hm g v C E a f N Z
  have z := certify c ht q.ofLp k l D (fun i => w i j) b M h hb hm g v
  refine ⟨z.1,fun t p => ?_⟩
  rw [add_comm (2*tanh (b/2)*M)]
  refine (abs_sub_le _ (bridge G l D q.ofLp k (fun i => w i j)) _).trans
    (add_le_add (denominatorError p ?_) z.2.2.2.2)
  unfold N totalLane
  rw [← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun u _ => ?_)
  have eq : dot q.ofLp (fun i => ∑ s ∈ u, k s i * w s j) = contract (C u)ᵀ q j := by
    change _ = ∑ i, (∑ s ∈ u, k s i * w s j) * q i
    simp only [dot,mul_comm]
  have e := (PiLp.norm_apply_le _ j).trans (factor (C u) (U u) (V u) q).2
  rw [Real.norm_eq_abs,PiLp.sub_apply,abs_sub_comm] at e
  rw [moment,eq,← mul_sub,add_sub_add_left_eq_sub,← mul_sub,← mul_assoc,abs_mul]
  exact mul_le_mul_of_nonneg_left e (abs_nonneg _)
/-- Stored enclosure and moments for one lane. -/
structure CachedCell (d : ℕ) where
  /-- Old lower endpoint. -/
  lo : ℝ
  /-- Old width. -/
  wd : ℝ
  /-- Center. -/
  z : Vec d
  /-- Radius. -/
  R : ℝ
  /-- Token count. -/
  count : ℕ
  /-- Key sum. -/
  sumK : RVec d
  /-- Lane sum. -/
  sumV : ℝ
  /-- Cross moment. -/
  cross : RVec d
/-- Construct once on closing a cell. -/
def snapshot (k : ℕ → Vec d) (w : ℕ → ℝ) (z : Cell → Vec d) (R : Cell → ℝ)
    (a : Vec d) (u : Cell) : CachedCell d :=
  ⟨tightLower a k (z u) u,tightWidth a k (z u) u,z u,R u,u.card,
   fun j => ∑ i ∈ u, k i j,∑ i ∈ u, w i,fun j => ∑ i ∈ u, k i j * w i⟩
/-- Only cached records and their IDs enter the prefix evaluation. -/
def evalCached {ι : Type} (S : Finset ι) (f : ι → CachedCell d) (a q : Vec d) (δ : ℝ) :=
  let L := fun i => remoteLane q.ofLp ((f i).lo + inner ℝ (q-a) (f i).z - δ*(f i).R)
    ((f i).wd + 2*δ*(f i).R)
  (∑ i ∈ S, L i (f i).sumV (f i).cross) / ∑ i ∈ S, L i (f i).count (f i).sumK
/-- Agreement with shifted token-level semantics. -/
theorem evalCached_eq_reuse (c : Cover G (range T) m) (ht : 0 < T)
    (k : ℕ → Vec d) (w : ℕ → ℝ) (z : Cell → Vec d) (R : Cell → ℝ) (a q : Vec d) {δ : ℝ}
    (hd : ‖q-a‖ ≤ δ) (hr : ∀ u ∈ G, ∀ i ∈ u, ‖k i-z u‖ ≤ R u)
    (f : Cell → CachedCell d) (hf : ∀ u ∈ G, f u = snapshot k w z R a u) :
    evalCached G f a q δ = readout (reuse (T := T) G k z R a q δ) (fun i => w i) := by
  let l := fun u => tightLower a k (z u) u + inner ℝ (q-a) (z u) - δ*R u
  let D := fun u => tightWidth a k (z u) u + 2*δ*R u
  let K := fun i => (k i).ofLp
  have e (i) : dot q.ofLp (K i) = inner ℝ q (k i) := by
    simp [K,dot,EuclideanSpace.inner_eq_star_dotProduct,dotProduct,mul_comm]
  have b : Bounds G l D (fun i => dot q.ofLp (K i)) := by
    intro u hu i hi
    simp only [e]
    obtain ⟨x,y⟩ := driftInterval a q k (z u) hd (hr u hu) hi
    exact ⟨x,by unfold l D tightWidth; linarith⟩
  have p := (certify c ht q.ofLp K l D w (∑ u ∈ G, |DenseAttentionBridge.gap (D u)/2|)
    (∑ i ∈ range T, |w i|) b (sum_nonneg fun _ _ => abs_nonneg _) (sum_nonneg fun _ _ => abs_nonneg _)
    (fun _ hu => (le_abs_self _).trans (single_le_sum (f := fun u => |DenseAttentionBridge.gap (D u)/2|)
      (fun _ _ => abs_nonneg _) hu))
    (fun _ hi => single_le_sum (f := fun i => |w i|) (fun _ _ => abs_nonneg _) (mem_range.mpr hi))).2.2.2.1
  simp only [e] at p
  refine Eq.trans ?_ p
  unfold evalCached bridge totalLane
  dsimp only
  congr 1 <;> refine sum_congr rfl fun u hu => ?_ <;> rw [hf u hu]
  · rfl
  · simp [snapshot,remoteLane,moment,K,l,D]
/-- Reuse gate with only old masses. -/
def ReuseOn (T : ℕ) (G : Cells) (k : ℕ → Vec d) : Prop :=
  ∀ (z : Cell → Vec d) (R : Cell → ℝ) (a q : Vec d) (δ B ε : ℝ),
    ‖q-a‖ ≤ δ → (∀ u ∈ G, ∀ i ∈ u, ‖k i-z u‖ ≤ R u) →
    (∀ u ∈ G, tightWidth a k (z u) u/2 + δ*R u + δ*(R u+‖z u‖) ≤ B) →
    let p := fun u => exp (2*B)*cellMass (T := T) (scores a k) u
    weighted G p (fun u => tightWidth a k (z u) u/2) + δ*weighted G p R ≤ ε →
    Budget (T := T) (scores q k) (reuse G k z R a q δ) ε ∧
    ∀ (w : ℕ → ℝ) (f : Cell → CachedCell d), (∀ u ∈ G, f u = snapshot k w z R a u) →
      evalCached G f a q δ = readout (reuse (T := T) G k z R a q δ) (fun i => w i)
/-- Uniform cached evaluation. -/
def CacheLaw (d : ℕ) : Prop :=
  ∀ {T m : ℕ} {G : Cells}, Cover G (range T) m → 0 < T → ∀ k : ℕ → Vec d, ReuseOn T G k
/-- No fresh mass premise. -/
theorem cachedReuseCert (d : ℕ) : CacheLaw d := by
  intro T m G c ht k z R a q δ B ε hd hr hb p gate
  exact ⟨reuseGate c ht k z R p a q hd hr (cachedCaps c ht k z R a q hd hr hb) gate,
    fun w => evalCached_eq_reuse c ht k w z R a q hd hr⟩
/-- The inverse of a square orthogonal value transform preserves Euclidean error. -/
theorem inverseNorm (U : Matrix (Fin d) (Fin d) ℝ) (h : Uᵀ * U = 1) (x : Vec d) :
    ‖Uᵀ.toEuclideanLin x‖ = ‖x‖ := by
  have a : (Uᵀ)ᵀ * Uᵀ = 1 := by rw [transpose_transpose]; exact mul_eq_one_comm.mp h
  have e : inner ℝ (Uᵀ.toEuclideanLin x) (Uᵀ.toEuclideanLin x) = inner ℝ x x := by
    simp only [EuclideanSpace.inner_eq_star_dotProduct,star_trivial]
    exact orthogonalDot a x.ofLp x.ofLp
  simpa only [real_inner_self_eq_norm_sq,Real.sqrt_sq (norm_nonneg _)] using congrArg Real.sqrt e

/-- Folding the inverse into W leaves exactly one additive rotated residual. -/
theorem folded (U : Matrix (Fin d) (Fin d) ℝ) (h : Uᵀ * U = 1)
    (W : Matrix (Fin n) (Fin d) ℝ) (y : RVec T) (v e : Fin T → RVec d) :
    (W*Uᵀ) *ᵥ readout y (fun i => U *ᵥ v i + e i) =
    W *ᵥ readout y v + (W*Uᵀ) *ᵥ readout y e := by
  rw [← offlineReadout h W y v]
  simp only [readout,smul_add,sum_add_distrib,mulVec_add]

/-- The additive cost uses the perturbed remote mass, with no local error charge. -/
theorem valueError (ht : 0 < T) (x y : RVec T) (v e : Fin T → Vec d)
    (U : Matrix (Fin d) (Fin d) ℝ) (h : Uᵀ * U = 1)
    (R : Finset (Fin T)) (ε : ℝ) (he : ∀ i, ‖e i‖ ≤ if i ∈ R then ε else 0) :
    ‖readout y (fun i => v i + Uᵀ.toEuclideanLin (e i)) - readout x v‖ ≤
      ‖readout y v - readout x v‖ + (∑ i ∈ R, softmaxVec y i)*ε := by
  simp only [readout,smul_add,sum_add_distrib,add_sub_right_comm]
  refine (norm_add_le _ _).trans (add_le_add le_rfl ((norm_sum_le _ _).trans ?_))
  rw [sum_mul, ← univ_inter R, ← sum_ite_mem]
  refine sum_le_sum fun i _ => ?_
  have a := (softmaxVec_pos ht y i).le
  rw [norm_smul,Real.norm_of_nonneg a,inverseNorm U h]
  exact (mul_le_mul_of_nonneg_left (he i) a).trans_eq (by split_ifs <;> simp)

private def halves (k : ℕ) : Fin (2^k) ⊕ Fin (2^k) ≃ Fin (2^(k+1)) :=
  finSumFinEquiv.trans (finCongr (by rw [pow_succ,mul_two]))
/-- Normalized Sylvester matrix. -/
def sylvester : (k : ℕ) → Matrix (Fin (2^k)) (Fin (2^k)) ℝ
  | 0 => 1
  | k+1 => let A := sylvester k
           reindex (halves k) (halves k) ((√2)⁻¹ • fromBlocks A A A (-A))
/-- The two half identities add on each diagonal block. -/
theorem sylvester_orth (k : ℕ) : (sylvester k)ᵀ * sylvester k = 1 := by
  induction k with
  | zero => simp [sylvester]
  | succ k ih =>
    have h : (√2)⁻¹ * (√2)⁻¹ = (2:ℝ)⁻¹ := by rw [← mul_inv,Real.mul_self_sqrt (by norm_num)]
    rw [sylvester,reindex_apply,transpose_submatrix,submatrix_mul_equiv,transpose_smul,
      Matrix.smul_mul,Matrix.mul_smul,smul_smul,h,fromBlocks_transpose,fromBlocks_multiply]
    simp only [transpose_neg,Matrix.neg_mul,Matrix.mul_neg,ih,neg_neg,add_neg_cancel,
      fromBlocks_smul,smul_zero,← two_smul ℝ,inv_smul_smul₀ (by norm_num : (2:ℝ) ≠ 0),
      fromBlocks_one,submatrix_one_equiv]
/-- Equal entry magnitude. -/
theorem sylvester_flat (k : ℕ) : ∀ i j, |sylvester k i j| = 1 / √(↑(2^k : ℕ) : ℝ) := by
  induction k with
  | zero => intro i j; simp [sylvester,show i = j by omega,Matrix.one_apply]
  | succ k ih =>
    intro i j
    rw [sylvester,reindex_apply,submatrix_apply,Matrix.smul_apply,smul_eq_mul,
      abs_mul,abs_of_pos (by positivity : 0 < (√2)⁻¹)]
    cases (halves k).symm i <;> cases (halves k).symm j <;> simp [ih,pow_succ,mul_comm]
/-- Concrete transform. -/
def H128 : Matrix (Fin 128) (Fin 128) ℝ := sylvester 7
/-- Transpose inverse. -/
theorem H128_orth : H128ᵀ * H128 = 1 := sylvester_orth 7
/-- Flat spectrum for a spike. -/
theorem H128_flat : ∀ i j, |H128 i j| = 1 / √(↑(128 : ℕ) : ℝ) := sylvester_flat 7
/-- Suppression at the upstream spike magnitude. -/
theorem H128_spike (j i : Fin 128) : |(H128 *ᵥ ((46375:ℝ) • Pi.single j 1)) i| < 4100 := by
  rw [spikePeak H128_flat j i,abs_of_pos (by norm_num : (0:ℝ)<46375)]
  norm_num
  exact spike128
private theorem folded_eq (U : Matrix (Fin d) (Fin d) ℝ) (h : Uᵀ * U = 1)
    (W : Matrix (Fin n) (Fin d) ℝ) (y : RVec T) (v e : Fin T → Vec d) :
    WithLp.toLp 2 ((W*Uᵀ) *ᵥ readout y (fun i => U *ᵥ (v i).ofLp + (e i).ofLp)) =
      W.toEuclideanLin (readout y (fun i => v i + Uᵀ.toEuclideanLin (e i))) := by
  rw [folded U h W y (fun i => (v i).ofLp) (fun i => (e i).ofLp)]
  apply WithLp.ofLp_injective
  change _ = W *ᵥ (readout y (fun i => v i + Uᵀ.toEuclideanLin (e i))).ofLp
  simp only [readout,smul_add,sum_add_distrib,WithLp.ofLp_add,WithLp.ofLp_sum,
    WithLp.ofLp_smul,mulVec_add,mulVec_sum,mulVec_smul,← mulVec_mulVec]
  rfl
/-- Unchanged local intervals and widened remote fits, with folded output. -/
def AsymOn (T n : ℕ) (G : Cells) (q : Vec d) (k : ℕ → Vec d) : Prop :=
  ∀ (k' : ℕ → Vec d) (L : Cell) (l D p : Cell → ℝ) (εK εV M : ℝ)
    (v e : Fin T → Vec d) (U : Matrix (Fin d) (Fin d) ℝ) (W : Matrix (Fin n) (Fin d) ℝ),
    let x : RVec T := scores q k
    let R := univ.filter fun i : Fin T => i.val ∉ L
    let δ := fun u : Cell => if u ⊆ L then 0 else εK
    let Δ := fun u => D u + 2*δ u
    let y := fun i : Fin T => approxScore G (fun u => l u - δ u) Δ (fun j => inner ℝ q (k' j)) i
    let B := weighted G p (fun u => DenseAttentionBridge.gap (Δ u)/2 + δ u)
    let a := readout y (fun i => v i + Uᵀ.toEuclideanLin (e i))
    let E := 2*B*M + (∑ i ∈ R, softmaxVec y i)*εV
    Uᵀ * U = 1 → (∀ i, ‖v i‖ ≤ M) → (∀ i, ‖e i‖ ≤ if i ∈ R then εV else 0) →
    (∀ i : Fin T, |inner ℝ q (k' i - k i)| ≤ if i.val ∈ L then 0 else εK) →
    (∀ u ∈ G, ∀ i ∈ u, i ∈ L ↔ u ⊆ L) →
    (∀ u ∈ G, ∀ i : Fin T, i.val ∈ u → l u ≤ x i ∧ x i ≤ l u + D u) →
    (∀ u ∈ G, cellMass x u ≤ p u ∧ cellMass y u ≤ p u) →
    Budget x y B ∧ ‖a - readout x v‖ ≤ E ∧
    ‖WithLp.toLp 2 ((W*Uᵀ) *ᵥ readout y (fun i => U *ᵥ (v i).ofLp + (e i).ofLp)) -
      W.toEuclideanLin (readout x v)‖ ≤ ‖W.toEuclideanLin.toContinuousLinearMap‖ * E
/-- Uniform asymmetric law for the actual input keys. -/
def AsymLaw (d : ℕ) : Prop :=
  ∀ {T m n : ℕ} {G : Cells}, Cover G (range T) m → 0 < T →
    ∀ (q : Vec d) k, AsymOn T n G q k
/-- Raw key displacement precedes fitting and routing. -/
theorem asymmetricReadoutCert (d : ℕ) : AsymLaw d := by
  intro T m n G c ht q k k' L l D p εK εV M v e U W x R δ Δ y B a E h hv he hk hs b hp
  have cert : Budget x y B := by
    unfold B
    refine budgetOf c ht x y p _ ?_ hp le_rfl
    intro u hu i hi
    have r : |inner ℝ q (k' i) - x i| ≤ δ u := by
      simpa only [inner_sub_right,hs u hu i hi,x,scores,δ] using hk i
    obtain ⟨lo,up⟩ := b u hu i hi
    obtain ⟨r₁,r₂⟩ := abs_le.mp r
    unfold y approxScore
    rw [sum_eq_single_of_mem u hu,ite_eq_left hi]
    · exact (abs_sub_le _ _ _).trans (add_le_add (fit
        (show l u-δ u ≤ inner ℝ q (k' i) by linarith)
        (show inner ℝ q (k' i) ≤ l u-δ u+Δ u by unfold Δ; linarith)).1 r)
    exact fun z hz ne => ite_eq_right fun h' => ne (c.unique z hz u hu i h' hi)
  have r := route ht x y v v M 0 hv (by simp)
  rw [zero_add] at r
  have hM := (norm_nonneg _).trans (hv ⟨0,ht⟩)
  have err : ‖a - readout x v‖ ≤ E := (valueError ht x y v e U h R εV he).trans
    (add_le_add (r.trans (mul_le_mul_of_nonneg_right (by linarith [cert.2.2.1]) hM)) le_rfl)
  refine ⟨cert,err,?_⟩
  rw [folded_eq U h W y v e,← map_sub]
  exact (W.toEuclideanLin.toContinuousLinearMap.le_opNorm _).trans
    (mul_le_mul_of_nonneg_left err (norm_nonneg _))
/-- Closed form for a constant conditional acceptance probability. -/
theorem geometric (K : ℕ) {a : ℝ} (h : a < 1) :
    emitted K (fun _ => a) = (1-a^(K+1))/(1-a) := by
  rw [← neg_div_neg_eq, neg_sub, neg_sub, ← geom_sum_eq h.ne, sum_range_succ']
  simp [emitted,add_comm]

/-- No independence assumption is needed for the conditional survival bound. -/
theorem geometricFloor (acc : ℕ → ℝ) {a : ℝ} (ha : 0 ≤ a) (h : a < 1)
    (b : ∀ i < K, a ≤ acc i) : (1-a^(K+1))/(1-a) ≤ emitted K acc := by
  rw [← geometric K h]
  refine add_le_add le_rfl (sum_le_sum fun j hj =>
    prod_le_prod₀ (fun _ _ => ha) (fun i hi => b i ?_))
  simp only [mem_range] at hi hj
  omega
/-- Apply the same bound under the deployed ledger and its actual draft switch. -/
theorem deployed {H : HubSpec} (p : DeploymentPolicy) (h : HardwareProfile)
    (teacher : Net H.d H.vocab H.ops.length) (s : HubModel H) (data : Sample H.vocab n) (j : Fin (n+1)) (hj : 0 < data.weight j)
    (v : Valid p h) (u : Aligned p H) {a : ℝ} (ha : 0 ≤ a) (l : a < 1)
    (b : ∀ i < H.draft, a ≤ condAcc s.net (data.ctx j) (p.seqLen-1) p.enableDraft i) :
    let E := seqEmitted s.net (data.ctx j) (p.seqLen-1) p.enableDraft
    (1-a^(H.draft+1))/(1-a) ≤ E ∧ E ≤ 1+H.draft := by
  have z := deployedSpeculativeCert p h teacher s data j hj v u (fun _ => a) (fun _ _ => ha) b
  exact ⟨(geometric H.draft l).symm.trans_le z.2.2.1,z.2.2.2.1⟩

/-- A threshold on conditional target versus draft KL, not a dataset average. -/
theorem pinskerPoint : (9087:ℝ)/10000 < 1 - √((1665/100000)/2) := by
  have h : √((1665/100000)/2) < (913:ℝ)/10000 :=
    (Real.sqrt_lt (by norm_num) (by norm_num)).mpr (by norm_num)
  linarith

section
/-- Finite probability law allowing missing support. -/
def ProbVec (n : ℕ) (p : RVec n) := (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1
variable {p q : RVec n}
/-- Acceptance given a proposal. -/
def acceptProb (p q : RVec n) (i : Fin n) := if q i = 0 then 0 else min 1 (p i/q i)
/-- Unconditional acceptance. -/
def overlap (p q : RVec n) := ∑ i, min (p i) (q i)
/-- Recovery law, unused at full acceptance. -/
def residDist (p q : RVec n) (i : Fin n) :=
  if overlap p q = 1 then 0 else (p i - min (p i) (q i))/(1-overlap p q)
/-- One verification step. -/
def specStepLaw (p q : RVec n) (i : Fin n) :=
  q i * acceptProb p q i + (1-overlap p q)*residDist p q i
/-- Accepted mass including zero proposal probability. -/
theorem acceptMass (hp : ProbVec n p) (hq : ProbVec n q) (i : Fin n) :
    (0 ≤ acceptProb p q i ∧ acceptProb p q i ≤ 1) ∧ q i * acceptProb p q i = min (p i) (q i) := by
  unfold acceptProb
  split_ifs with h
  · simp [h,min_eq_right (hp.1 i)]
  exact ⟨⟨le_min zero_le_one (div_nonneg (hp.1 i) (hq.1 i)),min_le_left _ _⟩,
    by rw [mul_min_of_nonneg _ _ (hq.1 i),mul_one,mul_div_cancel₀ _ h,min_comm]⟩
/-- Both branches are valid. -/
theorem recovery (hp : ProbVec n p) (hq : ProbVec n q) :
    (0 ≤ overlap p q ∧ overlap p q ≤ 1) ∧ (∑ i, q i * acceptProb p q i) = overlap p q ∧
    (overlap p q = 1 → residDist p q = 0) ∧ (overlap p q ≠ 1 → ProbVec n (residDist p q)) := by
  have b := (NemoChonkNano.mtp_prob_overlap_bounds p q hp.1 hq.1 hp.2 hq.2).2
  refine ⟨b,sum_congr rfl fun i _ => (acceptMass hp hq i).2,fun h => by ext; simp [residDist,h],fun h => ?_⟩
  simp only [ProbVec,residDist,ite_eq_right h,← sum_div,sum_sub_distrib,hp.2]
  exact ⟨fun i => div_nonneg (sub_nonneg.mpr (min_le_left _ _)) (sub_nonneg.mpr b.2),
    div_self (sub_ne_zero.mpr (Ne.symm h))⟩
/-- Recovery preserves the verifier. -/
theorem lossless (hp : ProbVec n p) (hq : ProbVec n q) : specStepLaw p q = p := by
  funext i
  rw [specStepLaw,(acceptMass hp hq i).2,residDist]
  split_ifs with h
  · rw [mul_zero,add_zero]
    exact (sum_eq_sum_iff_of_le (s := univ) (fun j _ => min_le_left (p j) (q j))).mp
      (h.trans hp.2.symm) i (mem_univ _)
  · rw [mul_div_cancel₀ _ (sub_ne_zero.mpr (Ne.symm h)),add_sub_cancel]
/-- The teacher distance remains exactly the verifier distance. -/
theorem teacherTV (hp : ProbVec n p) (hq : ProbVec n q) (z : RVec n) {ε : ℝ}
    (h : (∑ i, |p i-z i|)/2 ≤ ε) :
    ProbVec n (specStepLaw p q) ∧ (∑ i, |specStepLaw p q i-z i|)/2 ≤ ε ∧ (p = z → specStepLaw p q = z) :=
  by rw [lossless hp hq]; exact ⟨hp,h,id⟩
end
section
/-- Kernel conditioned on a complete generated prefix. -/
abbrev PrefixKernel (n : ℕ) := (k : ℕ) → (Fin k → Fin n) → RVec n
variable (P Q : PrefixKernel n)
/-- Target continuation probability. -/
def targetTail : (k : ℕ) → (Fin k → Fin n) → List (Fin n) → ℝ
  | _, _, [] => 1
  | k, u, i::w => P k u i * targetTail (k+1) (Fin.snoc u i) w
/-- A rejection or bonus restarts a block. Acceptance spends one slot. -/
def specTail (K : ℕ) : ℕ → (k : ℕ) → (Fin k → Fin n) → List (Fin n) → ℝ
  | _, _, _, [] => 1
  | 0, k, u, i::w => P k u i * specTail K K (k+1) (Fin.snoc u i) w
  | r+1, k, u, i::w =>
    let p := P k u
    let q := Q k u
    q i * acceptProb p q i * specTail K r (k+1) (Fin.snoc u i) w +
      (1-overlap p q) * residDist p q i * specTail K K (k+1) (Fin.snoc u i) w
/-- Autoregressive trajectory. -/
def targetJointLaw (K : ℕ) (w : Fin K → Fin n) := targetTail P 0 Fin.elim0 (List.ofFn w)
/-- Speculative trajectory. -/
def specJointLaw (K : ℕ) (w : Fin K → Fin n) := specTail P Q K K 0 Fin.elim0 (List.ofFn w)
/-- Induction over continuation length for every remaining budget. -/
theorem jointPreserved (hp : ∀ k u, ProbVec n (P k u)) (hq : ∀ k u, ProbVec n (Q k u))
    (K r k : ℕ) (u : Fin k → Fin n) (w : List (Fin n)) :
    specTail P Q K r k u w = targetTail P k u w := by
  induction w generalizing r k with
  | nil => rfl
  | cons i w ih =>
    cases r
    · rw [specTail,targetTail,ih]
    · simp only [specTail,targetTail,ih,← add_mul]
      exact congrArg (· * _) (congrFun (lossless (hp k u) (hq k u)) i)
/-- Equality on every fixed-horizon word. -/
theorem jointLaw (hp : ∀ k u, ProbVec n (P k u)) (hq : ∀ k u, ProbVec n (Q k u))
    (K : ℕ) (w : Fin K → Fin n) : specJointLaw P Q K w = targetJointLaw P K w :=
  jointPreserved P Q hp hq K K 0 Fin.elim0 (List.ofFn w)
end
section
variable (M : Net d n m) (c : Context n) (t j : ℕ)
/-- The only new data is a depth index. -/
def selfDraftProgram := (M,j)
/-- Early exit through the existing projection. -/
def selfDraftLogits :=
  let (N,i) := selfDraftProgram M j
  lin N.head (evalRails N c i t N.primary) + N.bias
/-- Conditional proposal. -/
def selfDraftDist := softmaxVec (selfDraftLogits M c t j)
/-- Storage difference under the same deployment. -/
def selfDraftExtraParams (p : DeploymentPolicy) :=
  trainableParams (selfDraftProgram M j).1.spec p - trainableParams M.spec p
/-- No new trainable parameters. -/
theorem noExtra (p : DeploymentPolicy) : selfDraftExtraParams M j p = 0 := Nat.sub_self _
/-- Strict proposal normalization. -/
theorem selfDraftNormalized (hn : 0 < n) : OneShotQwen35.prob (selfDraftDist M c t j) :=
  ⟨softmaxVec_pos hn _,sum_softmaxVec_eq_one hn _⟩
/-- Verifier on the extended history. -/
def verifyAt : PrefixKernel n := fun k u => semantics M (extendCtx c t k u) (t+k)
/-- Proposal on the same history. -/
def proposeAt : PrefixKernel n := fun k u => selfDraftDist M (extendCtx c t k u) (t+k) j
section
variable (target : PrefixKernel n)
/-- Mass of accepted branches only. -/
def pathMassAt : (k : ℕ) → (Fin k → Fin n) → ℝ
  | 0, _ => 1
  | k+1, w =>
    let u := fun i : Fin k => w i.castSucc
    let i := w (Fin.last k)
    pathMassAt k u * min (target k u i) (proposeAt M c t j k u i)
/-- Survival through k proposals. -/
def survivalAt (k : ℕ) := ∑ u, pathMassAt M c t j target k u
/-- Conditional acceptance. -/
def condAt (k : ℕ) := survivalAt M c t j target (k+1) / survivalAt M c t j target k
/-- Expected length including the recovery or bonus. -/
def emittedAt (K : ℕ) := 1 + ∑ k ∈ range K, survivalAt M c t j target (k+1)
local notation "A" => pathMassAt M c t j target
local notation "S" => survivalAt M c t j target
local notation "C" => condAt M c t j target
local notation "P" => target
local notation "Q" => proposeAt M c t j
private theorem pathPos (hp : ∀ k u, OneShotQwen35.prob (target k u)) (hn : 0 < n) (k : ℕ) (u : Fin k → Fin n) : 0 < A k u := by
  induction k with
  | zero => exact zero_lt_one
  | succ k ih => exact mul_pos (ih _) (lt_min ((hp _ _).1 _)
      ((selfDraftNormalized M _ _ _ hn).1 _))
private theorem survPos (hp : ∀ k u, OneShotQwen35.prob (target k u)) (hn : 0 < n) (k : ℕ) : 0 < S k :=
  sum_pos (fun u _ => pathPos M c t j target hp hn k u) ⟨fun _ => ⟨0,hn⟩,mem_univ _⟩
private theorem nextSurvival (k : ℕ) : S (k+1) = ∑ u, A k u * overlap (P k u) (Q k u) := by
  let f := Fin.snocEquiv (fun _ : Fin (k+1) => Fin n)
  rw [survivalAt,← Equiv.sum_comp f,Fintype.sum_prod_type,sum_comm]
  simp only [pathMassAt,f,Fin.snocEquiv_apply,Fin.snoc_castSucc,Fin.snoc_last,← mul_sum,overlap]
/-- Conditional bounds and exact telescoping. -/
theorem condAt_props (hp : ∀ k u, OneShotQwen35.prob (target k u)) (hn : 0 < n) (K : ℕ) :
    (∀ k, 0 ≤ C k ∧ C k ≤ 1) ∧ emitted K C = emittedAt M c t j target K := by
  have pos := survPos M c t j target hp hn
  have prod (k : ℕ) : ∏ i ∈ range k, C i = S k := by
    induction k with
    | zero => rw [prod_range_zero,survivalAt,Fintype.sum_unique]; rfl
    | succ k ih => rw [prod_range_succ,ih,condAt,mul_div_cancel₀ _ (pos k).ne']
  refine ⟨fun k => ⟨(div_pos (pos _) (pos _)).le,(div_le_one (pos k)).mpr ?_⟩,
    by simp only [emitted,prod,emittedAt]⟩
  rw [nextSurvival]
  exact sum_le_sum fun u _ => mul_le_of_le_one_right (pathPos M c t j target hp hn k u).le
    (draftToken _ _ (hp _ _) (selfDraftNormalized M _ _ _ hn)).2.2
/-- Pointwise prefix condition. -/
def PrefixKLAt (K : ℕ) := ∀ k < K, ∀ u, OneShotQwen35.divg (P k u) (Q k u) ≤ 1665/100000
/-- Average Pinsker over surviving histories. -/
theorem pathFloorAt (hp : ∀ k u, OneShotQwen35.prob (target k u)) (hn : 0 < n) (h : PrefixKLAt M c t j target K) : ∀ k < K, 9/10 ≤ C k := by
  intro k hk
  rw [condAt,le_div_iff₀ (survPos M c t j target hp hn k),nextSurvival,mul_comm,survivalAt,sum_mul]
  refine sum_le_sum fun u _ => mul_le_mul_of_nonneg_left ?_ (pathPos M c t j target hp hn k u).le
  have a := (draftToken (P k u) (Q k u) (hp _ _) (selfDraftNormalized M _ _ _ hn)).2.1
  refine le_trans ?_ ((le_max_right _ _).trans a)
  linarith [pinskerPoint,Real.sqrt_le_sqrt (div_le_div_of_nonneg_right (h k hk u) (by norm_num : (0:ℝ) ≤ 2))]
/-- Arbitrary horizon independent of legacy draft count. -/
theorem geometricAt (hp : ∀ k u, OneShotQwen35.prob (target k u)) (hn : 0 < n) (h : PrefixKLAt M c t j target K) :
    (1-(9/10)^(K+1))/(1-9/10) ≤ emittedAt M c t j target K := by
  rw [← (condAt_props M c t j target hp hn K).2]
  exact geometricFloor _ (by norm_num) (by norm_num) (pathFloorAt M c t j target hp hn h)
/-- Even without a KL premise, every positive horizon has positive extra emission. -/
theorem nontrivialAt (hp : ∀ k u, OneShotQwen35.prob (target k u)) (hn : 0 < n) (hk : 0 < K) : 1 < emittedAt M c t j target K :=
  lt_add_of_pos_right _ (sum_pos (fun _ _ => survPos M c t j target hp hn _) (nonempty_range_iff.mpr hk.ne'))
/-- Every finite positive horizon has a strictly positive common survival ratio. -/
theorem positiveRatio (hp : ∀ k u, OneShotQwen35.prob (target k u)) (hn : 0 < n) (hk : 0 < K) :
    ∃ a : ℝ, 0 < a ∧ a < 1 ∧ (∀ i < K, a ≤ C i) ∧
      (1-a^(K+1))/(1-a) ≤ emittedAt M c t j target K := by
  obtain ⟨i,hi,b⟩ := exists_min_image (range K) C (nonempty_range_iff.mpr hk.ne')
  let a := min (C i) (1/2)
  have p := survPos M c t j target hp hn
  have ha : 0 < a := lt_min (div_pos (p _) (p _)) (by norm_num)
  have hb : a < 1 := (min_le_right _ _).trans_lt (by norm_num)
  have e : ∀ k < K, a ≤ C k := fun k h => (min_le_left _ _).trans (b k (mem_range.mpr h))
  exact ⟨a,ha,hb,e,(geometricFloor C ha.le hb e).trans_eq (condAt_props M c t j target hp hn K).2⟩
end
/-- Accepted path mass under the upstream target. -/
abbrev selfAcceptedPathMass := pathMassAt M c t j (verifyAt M c t)
/-- Survival under the upstream target. -/
abbrev selfSeqSurvival := survivalAt M c t j (verifyAt M c t)
/-- Conditional survival under the upstream target. -/
abbrev selfCondAcc := condAt M c t j (verifyAt M c t)
/-- Select the verification kernel explicitly when it differs from the upstream target. -/
def selfSeqEmitted (K : ℕ) (target : PrefixKernel n := verifyAt M c t) := emittedAt M c t j target K
/-- Pointwise KL premise for the selected verifier. -/
def SelfPrefixKL (K : ℕ) (target : PrefixKernel n := verifyAt M c t) := PrefixKLAt M c t j target K
private theorem basePos (hn : 0 < n) : ∀ k u, OneShotQwen35.prob (verifyAt M c t k u) :=
  fun _ _ => normalized M _ _ hn
/-- Telescoping for the upstream target. -/
theorem selfCondAcc_props (hn : 0 < n) (K : ℕ) :
    let C := selfCondAcc M c t j
    (∀ k, 0 ≤ C k ∧ C k ≤ 1) ∧ emitted K C = selfSeqEmitted M c t j K :=
  condAt_props M c t j _ (basePos M c t hn) hn K
/-- Conditional acceptance from prefix KL. -/
theorem selfPathFloor (hn : 0 < n) (h : SelfPrefixKL M c t j K) : ∀ k < K, 9/10 ≤ selfCondAcc M c t j k :=
  pathFloorAt M c t j _ (basePos M c t hn) hn h
/-- Geometric emission floor for upstream verification. -/
theorem selfGeometricFloor (hn : 0 < n) (h : SelfPrefixKL M c t j K) :
    (1-(9/10)^(K+1))/(1-9/10) ≤ selfSeqEmitted M c t j K :=
  geometricAt M c t j _ (basePos M c t hn) hn h
/-- Strict extra emission for every nonzero horizon. -/
theorem selfNontrivial (hn : 0 < n) (hk : 0 < K) : 1 < selfSeqEmitted M c t j K :=
  nontrivialAt M c t j _ (basePos M c t hn) hn hk
/-- Four proposals under the prefix condition. -/
theorem selfFourEmitted (hn : 0 < n) (h : SelfPrefixKL M c t j 4) :
    40951/10000 ≤ selfSeqEmitted M c t j 4 := by
  have b := selfGeometricFloor M c t j hn h
  norm_num at b ⊢
  exact b
end
/-- At full depth terminal bias and any scheduled injections agree. -/
theorem selfDraftFull_eq_semantics {H : HubSpec} (s : HubModel H)
    (c : Context H.vocab) (t : ℕ) :
    selfDraftDist s.net c t H.ops.length = semantics s.net c t := rfl
/-- Round-robin prefix banks, full readout and all tables, with legacy heads off. -/
def prefixActiveParams (H : HubSpec) (p : DeploymentPolicy) (j : ℕ) :=
  let J := {H with ops := H.ops.take j}
  activeParams {J with banks := min H.banks (nt J)} {p with enableDraft := false}
/-- Active weight traffic for the prefix. -/
def prefixActiveBytes (H : HubSpec) (p : DeploymentPolicy) (j : ℕ) :=
  prefixActiveParams H p j * p.weightBytes
private theorem tallyTake (f : Op → ℕ) (xs : List Op) (j : ℕ) :
    tally f (xs.take j) ≤ tally f xs := by
  induction xs generalizing j with
  | nil => simp
  | cons x xs ih =>
    cases j with
    | zero => exact Nat.zero_le _
    | succ j => exact Nat.add_le_add_left (ih j) _
/-- Truncation cannot increase active weight bytes. -/
theorem prefixActiveBytes_le (H : HubSpec) (p : DeploymentPolicy) (h : HardwareProfile) (j : ℕ) :
    prefixActiveBytes H p j ≤ (deriveLedger H p h).activeWeightBytes := by
  apply Nat.mul_le_mul_right
  simp only [prefixActiveParams,activeParams,projections,railParams]
  repeat' first | exact le_rfl | exact Nat.zero_le _ | apply Nat.add_le_add | exact tallyTake _ _ _
  · exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.add_le_add (tallyTake _ _ _) (min_le_left _ _)))
  · split
    · exact Nat.mul_le_mul_right _ (List.take_sublist _ _).length_le
    · exact le_rfl
/-- Self-speculation for every model and budget. -/
def SelfLaw (H : HubSpec) : Prop :=
  ∀ (s : HubModel H) (c : Context H.vocab) (t j K : ℕ), j ≤ H.ops.length →
    let M := s.net
    ProbVec H.vocab (selfDraftDist M c t j) ∧ (∀ p, selfDraftExtraParams M j p = 0) ∧
    (∀ w, specJointLaw (verifyAt M c t) (proposeAt M c t j) K w =
      targetJointLaw (verifyAt M c t) K w) ∧
    (0 < K → 1 < selfSeqEmitted M c t j K) ∧
    (SelfPrefixKL M c t j K → (1-(9/10)^(K+1))/(1-9/10) ≤ selfSeqEmitted M c t j K)
/-- No dense teacher equivalence premise. -/
theorem selfLaw (H : HubSpec) : SelfLaw H := by
  intro s c t j K _
  have hn : 0 < H.vocab := by have := (dimensions s.ok).2.2.1; omega
  have b := selfDraftNormalized s.net c t j hn
  exact ⟨⟨fun i => (b.1 i).le,b.2⟩,noExtra s.net j,
    jointLaw (verifyAt s.net c t) (proposeAt s.net c t j) (fun k u => by
      have a := normalized s.net (extendCtx c t k u) (t+k) hn
      exact ⟨fun i => (a.1 i).le,a.2⟩)
      (fun k u => by
        have a := selfDraftNormalized s.net (extendCtx c t k u) (t+k) j hn
        exact ⟨fun i => (a.1 i).le,a.2⟩) K,
    selfNontrivial s.net c t j hn,selfGeometricFloor s.net c t j hn⟩
/-- Legacy projection counts in family order. -/
theorem familyDraftSummary : family.map HubSpec.draft = [0,0,0,3,0,1,1] := by decide
/-- Nominal 24 GiB L4 profile retaining the upstream IO port. -/
def l4Profile : HardwareProfile := {probeHardware with vramBytes := 24*1024^3}

/-- Batch one with a full hub-width K/V pair and the upstream group charge. -/
def l4AlignedPolicy (H : HubSpec) : DeploymentPolicy :=
  ⟨2,4,2,1,32768,2*H.d,10,4*H.d+4,24,false,false,true,24*1024^3,10^9,1⟩
/-- Deployment checks for arbitrary positive widths. -/
theorem validAlignedL4_of {H : HubSpec} (hd : 0 < H.d) :
    Valid (l4AlignedPolicy H) l4Profile ∧ Aligned (l4AlignedPolicy H) H := by
  refine ⟨?_,rfl,fun _ => le_rfl,fun _ => by change 20 ≤ (24 : ℕ); decide⟩
  constructor <;> first | decide | norm_num [l4AlignedPolicy] <;> omega
/-- All seven models have positive width. -/
theorem validAlignedL4 : ∀ H ∈ family,
    Valid (l4AlignedPolicy H) l4Profile ∧ Aligned (l4AlignedPolicy H) H := by
  intro H h
  obtain ⟨_,⟨s⟩,_⟩ := sevenTailBridge H h
  exact validAlignedL4_of (dimensions s.ok).2.1
/-- Actual hub ledger used below. -/
abbrev ledger (H : HubSpec) := deriveLedger H (l4AlignedPolicy H) l4Profile
/-- Dense GQA geometry, with separate head and backbone widths. -/
structure PhysicalGQA where
  /-- Vocabulary size. -/
  vocab : ℕ
  /-- Backbone width. -/
  hiddenDim : ℕ
  /-- Decoder depth. -/
  layers : ℕ
  /-- Query heads. -/
  qHeads : ℕ
  /-- KV heads. -/
  kvHeads : ℕ
  /-- Head width. -/
  headDim : ℕ
  /-- MLP width. -/
  ffnDim : ℕ
  /-- Separate input table. -/
  untied : Bool
/-- Untied Qwen2.5 7B. -/
def qwen257b : PhysicalGQA := ⟨152064,3584,28,28,4,128,18944,true⟩
/-- BF16 parameters including every input row. -/
def residentWeightBytes (a : PhysicalGQA) :=
  OneShotQwen25Dense.params a.vocab a.hiddenDim a.layers a.qHeads a.kvHeads a.ffnDim
    (if a.untied then 2 else 1) * 2
/-- Full-table untied embedding view for the upstream row tariff. -/
def embedView (a : PhysicalGQA) : HubSpec :=
  {hubQwen2505B with d := a.hiddenDim, vocab := a.vocab, head := a.vocab, tied := !a.untied, tails := []}
/-- Omit only unselected rows of a separate embedding. -/
def unusedEmbedBytes (a : PhysicalGQA) :=
  let H := embedView a
  if a.untied then (a.vocab*a.hiddenDim - untiedEmbedReadParams H (l4AlignedPolicy H))*2 else 0
/-- Active decode scan in bytes. -/
def activeWeightBytes (a : PhysicalGQA) := residentWeightBytes a - unusedEmbedBytes a
/-- BF16 KV across physical banks. -/
def denseKV (a : PhysicalGQA) := a.layers*a.kvHeads*32768*2*a.headDim*2
/-- Packed factors use half-byte units. Summary and metadata use bytes. -/
structure NodeLayout where
  /-- Summary words. -/
  summaryScalars : ℕ
  /-- Bytes per summary word. -/
  summaryBytes : ℕ
  /-- Cross rank. -/
  factorRank : ℕ
  /-- Head width. -/
  factorDim : ℕ
  /-- Nibbles per factor entry. -/
  factorHalfBytes : ℕ
  /-- Scale bytes. -/
  metaBytes : ℕ
/-- Each pair packs exactly, including at odd rank and width. -/
def nodeRecordBytes (L : NodeLayout) :=
  L.summaryScalars*L.summaryBytes + L.factorRank*L.factorDim*L.factorHalfBytes + L.metaBytes
/-- Four-byte summaries and two four-byte scales. -/
def layout (d r b : ℕ) : NodeLayout := ⟨5*d+2,4,r,d,b,8⟩
/-- Two INT4 factors. -/
abbrev int4 := layout 128 2 1
/-- Reserve all levels on all banks. -/
def residentTreeBytes (a : PhysicalGQA) (L : NodeLayout) :=
  a.layers*a.kvHeads*crossSlots 32768 16 0*nodeRecordBytes L
/-- Two retrieval banks, one smooth with complete FP32 state, one local. -/
def consistentAttentionBytes (L : NodeLayout) (rows : ℕ) :=
  qwen257b.layers*(qwen257b.kvHeads*rows*2*L.factorDim*2 +
    smoothSlots 4 L.factorDim*4 + 2*64*nodeRecordBytes L)
/-- Exact resident and active accounting, with zero arithmetic charge. -/
theorem readFloors :
    let a := qwen257b
    let A := consistentAttentionBytes int4
    a.qHeads*a.headDim = a.hiddenDim ∧
    OneShotQwen25Dense.params 152064 3584 28 28 4 18944 2 = 7615616512 ∧
    residentWeightBytes a = 15231233024 ∧ unusedEmbedBytes a = 1089987584 ∧
    activeWeightBytes a = 14141245440 ∧ denseKV a = 1879048192 ∧
    activeWeightBytes a + denseKV a = 16020293632 ∧ floorNs l4Profile 0 16020293632 = 53400979 ∧
    nodeRecordBytes int4 = 2832 ∧ nodeRecordBytes (layout 128 4 2) = 3600 ∧
    residentWeightBytes a + denseKV a + residentTreeBytes a int4 < l4Profile.vramBytes ∧
    smoothSlots 4 int4.factorDim = 654 ∧ 20+4*smoothSlots 3 5 = 144 ∧ 20+nodeRecordBytes (layout 5 1 1) = 141 ∧
    A 272 = 25820704 ∧ floorNs l4Profile 0 (A 272) = 86070 ∧ 72*A 272 < denseKV a ∧
    A 276 = 26050080 ∧ floorNs l4Profile 0 (A 276) = 86834 := by decide
/-- Cycle traffic for K serial drafts and one fused verification. -/
def cycle (K : ℕ) (ρ W D V : ℝ) := K*(ρ*W+D)+(W+V)

/-- Speedup in the bandwidth-only model. -/
def speed (K : ℕ) (ρ W B D V E : ℝ) := E*(W+B)/cycle K ρ W D V

/-- Exact geometric witness. -/
theorem emission90 : emitted 4 (fun _ => 9/10) = 40951/10000 := by
  rw [geometric _ (by norm_num)]
  norm_num

/-- Even free KV loses through 4.41 emissions. The second bound fixes acceptance. -/
theorem naive :
    (∀ E : ℝ, E ≤ 441/100 → E*16020293632 < cycle 4 1 14141245440 0 0) ∧
    17266000000 < cycle 4 1 14141245440 0 (consistentAttentionBytes int4 276) /
      emitted 4 (fun _ => 9/10) := by
  rw [emission90,show consistentAttentionBytes int4 276 = 26050080 by decide]
  norm_num [cycle]
  intro E h
  linarith
/-- Conditional ideal bandwidth ceiling under a quarter of the entire active scan. -/
theorem breakthrough {E : ℝ} (e : 40951/10000 ≤ E) :
    let A : ℝ := consistentAttentionBytes int4 276
    let W : ℝ := activeWeightBytes qwen257b
    let C := cycle 4 (1/4) W A A
    C = 28412741280 ∧ C/E < 7000000000 ∧
    230/100 < speed 4 (1/4) W 1879048192 A A E ∧ 432/10 < 300000000000*E/C := by
  rw [show consistentAttentionBytes int4 276 = 26050080 by decide,
    show activeWeightBytes qwen257b = 14141245440 by decide]
  have h : 0 < E := by linarith
  norm_num [speed,cycle,div_lt_iff₀ h]
  exact ⟨by linarith,by linarith,by linarith⟩
/-- Factored cross payload, retaining the FP32 summaries and extra pairs of module 49. -/
def lowRankStateBytes (T P L M d r b : ℕ) :=
  tailStateBytes T P L M d 0 + crossSlots T P L * (2*r*d) * b

/-- Charge each bank's summaries and cores, and each used dictionary once. -/
def sharedBasisStateBytes {nBanks nBasis : ℕ} (T P L M d r bc bb : ℕ)
    (share : Fin nBanks → Fin nBasis) :=
  nBanks*tailStateBytes T P L M d 0 + nBanks*crossSlots T P L*(r*r)*bc + (univ.image share).card*(2*d*r)*bb
/-- Compare the same bank population even when dictionary IDs have gaps. -/
theorem basisSaving {nBanks nBasis : ℕ} (T P L M d r bc bb a : ℕ)
    (share : Fin nBanks → Fin nBasis) :
    sharedBasisStateBytes T P L M d r bc bb share < nBanks*tailStateBytes T P L M d a ↔
    nBanks*crossSlots T P L*(r*r)*bc + (univ.image share).card*(2*d*r)*bb < nBanks*crossSlots T P L*(d*d)*a := by
  simp only [sharedBasisStateBytes,tailStateBytes,Nat.mul_add,Nat.mul_assoc]
  omega
/-- The 64 independent dictionaries together with their cores still save space. -/
theorem basis64 :
    let common := 64*tailStateBytes 276 16 0 0 3 0
    let F := sharedBasisStateBytes 276 16 0 0 3 1 1 1 (id : Fin 64 → Fin 64)
    let D := 64*tailStateBytes 276 16 0 0 3 1
    F-common = 2432 ∧ D-common = 18432 ∧ F < D := by
  simp only [sharedBasisStateBytes,image_id,card_univ,Fintype.card_fin]
  decide
/-- Exact joint crossover against truncated dense cross storage, with common KV residency.
The fallback reads one missing cell at level j. -/
theorem crossover (T P L M j d r b a kv : ℕ) (_hp : 0 < P) (_hL : 0 < L)
    (_hj : j < L) (_hT : P*2^j ≤ T) (hd : 0 < d) :
    (2*r*d*b < P*2^j*(2*d*kv) ∧
      lowRankStateBytes T P 0 M d r b < tailStateBytes T P L M d a) ↔
    r*b < P*2^j*kv ∧ crossSlots T P 0 * (2*r*b) < crossSlots T P L * (d*a) := by
  unfold lowRankStateBytes tailStateBytes
  rw [show 2*r*d*b = (2*d)*(r*b) by ring,
    show P*2^j*(2*d*kv) = (2*d)*(P*2^j*kv) by ring, mul_lt_mul_iff_right₀ (show 0 < 2*d by positivity)]
  refine and_congr_right fun _ => ?_
  conv_rhs => rw [← mul_lt_mul_iff_right₀ hd]
  ring_nf
  omega

/-- A node at the offset and scale of the persistent tree. -/
def dyadicBlock (P ℓ idx : ℕ) : Cell :=
  Ico (4 + P*2^ℓ*idx) (4 + P*2^ℓ*(idx+1))
/-- Truncation discards every selected level. Raw fallback reads the union once. -/
theorem frontierSaving (F : Cells) (ne : F.Nonempty) (lev : Cell → ℕ)
    {L r b kv : ℕ} (_hl : 0 < L) (hd : 0 < d) (sep : (F : Set Cell).PairwiseDisjoint id)
    (closed : ∀ u ∈ F, lev u < L ∧ ∃ i < pages T / 2^lev u, u = dyadicBlock 16 (lev u) i)
    (h : ∀ u ∈ F, r*b < 16*2^lev u*kv) :
    (F.biUnion id).card = ∑ u ∈ F, 16*2^lev u ∧
    (∑ _u ∈ F, 2*r*d*b) < (F.biUnion id).card*(2*d*kv) := by
  have e : (F.biUnion id).card = ∑ u ∈ F, 16*2^lev u := by
    rw [card_biUnion sep]
    refine sum_congr rfl fun u hu => ?_
    obtain ⟨i,_,a⟩ := (closed u hu).2
    exact (congrArg Finset.card a).trans (by simp [dyadicBlock,Nat.mul_add,← add_assoc])
  refine ⟨e,?_⟩
  rw [e,sum_mul]
  apply sum_lt_sum_of_nonempty ne
  intro u hu
  rw [show 2*r*d*b = 2*d*(r*b) by ring,
    show 16*2^lev u*(2*d*kv) = 2*d*(16*2^lev u*kv) by ring]
  exact Nat.mul_lt_mul_of_pos_left (h u hu) (by positivity)
/-- Between page closures the entire state except its length is unchanged. -/
theorem idle (k y : Stream d) (s : DyadicState d) (h : pages s.len = pages (s.len+1)) :
    stepTree k y s = {s with len := s.len+1} := by simp [stepTree,h]

/-- Idle offsets in any full block after the initial window. -/
theorem cadence (P b : ℕ) (hp : 0 < P) :
    ((range P).filter fun i => (P*b+i)/P = (P*b+i+1)/P) = range (P-1) := by
  ext i
  rw [mem_filter,mem_range,mem_range,add_assoc,Nat.mul_add_div hp,Nat.mul_add_div hp]
  by_cases h : i < P
  · rw [Nat.div_eq_of_lt h]
    rcases (show i+1 ≤ P by omega).eq_or_lt with e | e
    · rw [e,Nat.div_self hp]; omega
    · rw [Nat.div_eq_of_lt e]; omega
  omega
/-- Exactly fifteen idle offsets per sixteen. -/
theorem cadence16 (b : ℕ) :
    ((range 16).filter fun i => pages (260+16*b+i) = pages (260+16*b+i+1)) = range 15 := by
  apply Finset.ext
  intro i
  rw [mem_filter,mem_range,mem_range]
  unfold pages
  omega
/-- Cumulative node writes, worst single-step closures and worst depth. -/
theorem buildBound (k y : Stream d) (t : ℕ) :
    (runTree k y t).buildWrites = 10 * built (depth t) t ∧
    built (depth t) t ≤ 2*(t/16) ∧ closes (t+1) ≤ depth (t+1) ∧
    depth (t+1) ≤ Nat.log 2 (t/16)+2 := by
  obtain ⟨v,e⟩ := runTree_valid k y t
  refine ⟨by simpa only [e] using v.2.2, (slots_le _ _).trans ?_, ?_, ?_⟩
  · unfold pages; omega
  · simpa only [closes,Nat.add_sub_cancel] using (decode (depth (t+1)) t).2
  · unfold depth
    by_cases a : (t+1)/16 = 0
    · simp [a]
    have w := Nat.lt_pow_succ_log_self (by decide : 1 < 2) (t/16)
    have l := Nat.log_lt_of_lt_pow a (show (t+1)/16 < 2^(Nat.log 2 (t/16)+1+1) by
      rw [pow_succ]; omega)
    omega

/-- A fetch is keyed by the record, independently of which queries use it. -/
def physPool (F : Fin g → Cells) := univ.biUnion F
/-- Each query keeps its own cut, including when the cuts overlap. -/
theorem poolBound (F E : Fin g → Cells) (T : Fin g → ℕ) (b : ℕ)
    (c : ∀ j, Cover (F j) (range (T j)) (F j).card) (h : ∀ j, F j ⊆ G ∪ E j) :
    (∀ j, F j ⊆ physPool F ∧ Cover (F j) (range (T j)) (F j).card) ∧
    (physPool F).card ≤ G.card + ∑ j, (E j).card ∧
    b*(physPool F).card ≤ b*(G.card + ∑ j, (E j).card) := by
  have a : physPool F ⊆ G ∪ physPool E := by
    intro u hu
    obtain ⟨j,hj,w⟩ := mem_biUnion.mp hu
    exact mem_union.mpr ((mem_union.mp (h j w)).imp_right fun e => mem_biUnion.mpr ⟨j,hj,e⟩)
  have z := (card_le_card a).trans ((card_union_le _ _).trans
    (Nat.add_le_add_left (card_biUnion_le (s := univ) (t := E)) _))
  exact ⟨fun j => ⟨fun _ w => mem_biUnion.mpr ⟨j,mem_univ _,w⟩,c j⟩,z,Nat.mul_le_mul_left b z⟩
/-- Shared frontier fetch budget for verification. -/
theorem sharedPool (F : Fin g → Cells) (L : NodeLayout) (h : ∀ j, F j ⊆ G) :
    (physPool F).card ≤ G.card ∧ nodeRecordBytes L*(physPool F).card ≤ nodeRecordBytes L*G.card := by
  have a : physPool F ⊆ G := by
    intro u hu
    obtain ⟨j,_,w⟩ := mem_biUnion.mp hu
    exact h j w
  exact ⟨card_le_card a,Nat.mul_le_mul_left _ (card_le_card a)⟩
/-- Verification view with tentative rows outside the persistent tree. -/
def frozen (k y : Stream d) (t m : ℕ) :=
  (runTree k y t, fun i : Fin m => (k (t+i),y (t+i)))
/-- No speculative node writes. Commit can close one page and several ancestors. -/
theorem deferred (k y : Stream d) (T : ℕ) (hm : m ≤ K) (hk : K < 16) :
    TreeValid k y (frozen k y T m).1 ∧
    (frozen k y T m).1.buildWrites = (runTree k y T).buildWrites ∧
    (∀ i, (frozen k y T m).2 i = (k (T+i),y (T+i))) ∧
    sinks T + (T-last 0 T) + m ≤ 275+K ∧ pages (T+m) ≤ pages T+1 := by
  refine ⟨(runTree_valid k y T).1,rfl,fun _ => rfl,?_,?_⟩ <;> simp only [last,sinks,pages] <;> omega
/-- Crossing the 32K boundary. -/
theorem crossing :
    sinks 32768 + (32768-last 0 32768) + 4 = 276 ∧
    pages 32772 = pages 32768 + 1 ∧ closes 32772 = 5 := by decide

/-- Unsharing replicates one raw cache per read, and one tree per tree read. -/
def unshared (H : HubSpec) : HubSpec := {H with banks := nt H}
/-- Strict storage difference with mixed full and dyadic reads.
The decode read difference charges closures only. -/
theorem bankLedger {H : HubSpec} (M : HubModel H) (h : H.banks < nt H)
    {p : DeploymentPolicy} {a : HardwareProfile} (v : Valid p a) :
    let D := deriveLedger H p a
    let E := deriveLedger (unshared H) p a
    let U := p.batchSize * rowBytes p
    let B := (treeReads H-treeBanks H)*p.dyadicNodeGroups
    (∃ b, 1 < bankUseCount M.net b ∧ ∀ c s u, cache M.net c s b = cache M.net c u b) ∧
    D.kvCacheBytes < E.kvCacheBytes ∧
    E.kvCacheBytes = D.kvCacheBytes + U*((nt H-H.banks)*p.seqLen + B*slotCount p.seqLen) ∧
    E.decodeKVReadBytes = D.decodeKVReadBytes +
      U*((treeReads H-treeBanks H)*max 16 (2*p.dyadicNodeGroups)*closes p.seqLen) := by
  intro D E U B
  have e : treeBanks (unshared H) = treeReads H := by
    change (if nt H ≤ treeReads H then nt H else treeReads H) = treeReads H
    have : treeReads H ≤ nt H := Nat.sub_le _ _
    split <;> omega
  have b : treeBanks H ≤ treeReads H := by unfold treeBanks; split <;> omega
  have hu : 0 < U := Nat.mul_pos v.batch (Nat.mul_pos v.dim v.kv)
  refine ⟨sharedBankWitness M h,?_,?_,?_⟩
  · apply Nat.mul_lt_mul_of_pos_left _ hu
    rw [e]
    exact Nat.add_lt_add_of_lt_of_le (Nat.mul_lt_mul_of_pos_right h v.len)
      (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ b))
  · simp only [D,E,U,B,deriveLedger,e]
    simp only [unshared]
    rw [Nat.sub_mul,Nat.sub_mul,Nat.sub_mul]
    have := Nat.mul_le_mul_right p.seqLen h.le
    have := Nat.mul_le_mul_right (slotCount p.seqLen) (Nat.mul_le_mul_right p.dyadicNodeGroups b)
    rw [← Nat.mul_add]; congr 1; omega
  · simp only [D,E,U,deriveLedger,e,Nat.sub_mul]
    change _ * (fullReads H * _ + treeReads H * _ + _) = _
    rw [← Nat.mul_add]; congr 1
    have := Nat.mul_le_mul_right (closes p.seqLen) (Nat.mul_le_mul_right (max 16 (2*p.dyadicNodeGroups)) b)
    omega
/-- All four canonical DeepSeek banks have ten consumers and shared contents. -/
theorem deepSharing :
    let M := (canonicalModel hubDeepSeekV41 (by decide)).net
    hubDeepSeekV41.banks < nt hubDeepSeekV41 ∧
    ∀ b : Fin M.banks, bankUseCount M b = 10 ∧ ∀ c s u, cache M c s b = cache M c u b := by
  intro M
  refine ⟨by decide,fun b => ⟨deepSeekBankCoverage b,fun c s u => (sharedCache M c s u b).1 ?_⟩⟩
  rw [show bankUseCount M b = 10 from deepSeekBankCoverage b]
  decide
/-- Hard conditioning on the retained support. -/
def restrictRow (x : RVec T) (L : Finset (Fin T)) : RVec T :=
  fun i => if i ∈ L then softmaxVec x i / (∑ j ∈ L, softmaxVec x j) else 0

/-- Exact TV, all events and vector readout after local conditioning. -/
theorem localCert (ht : 0 < T) (x : RVec T) (L : Finset (Fin T)) (hl : L.Nonempty)
    (v : Fin T → Vec d) {M η : ℝ} (hm : 0 ≤ M) (hv : ∀ i, ‖v i‖ ≤ M)
    (he : ∑ i ∈ Lᶜ, softmaxVec x i ≤ η) :
    let p := softmaxVec x
    let q := restrictRow x L
    (∑ i, |q i - p i|)/2 = ∑ i ∈ Lᶜ, p i ∧
    (∀ A : Finset (Fin T), |(∑ i ∈ A, q i) - ∑ i ∈ A, p i| ≤ η) ∧
    ‖(∑ i, q i • v i) - readout x v‖ ≤ 2*η*M := by
  intro p q
  have hp : ∑ i, p i = 1 := sum_softmaxVec_eq_one ht x
  have h (i) : 0 < p i := softmaxVec_pos ht x i
  have s : 0 < ∑ i ∈ L, p i := sum_pos (fun i _ => h i) hl
  have l : ∑ i ∈ L, p i ≤ 1 := (sum_le_univ_sum_of_nonneg fun i => (h i).le).trans_eq hp
  have hq : ∑ i, q i = 1 := by
    unfold q restrictRow
    rw [sum_ite_mem, univ_inter, ← sum_div, div_self s.ne']
  let f := fun i => q i - p i
  have z : ∑ i, f i = 0 := by rw [sum_sub_distrib q p,hq,hp,sub_self]
  have tv : (∑ i, |f i|)/2 = ∑ i ∈ Lᶜ, p i := by
    have e (i) : |f i| = f i + (if i ∈ Lᶜ then 2*p i else 0) := by
      by_cases a : i ∈ L
      · rw [ite_eq_right (by simpa using a : i ∉ Lᶜ), add_zero, abs_of_nonneg]
        apply sub_nonneg.mpr
        change p i ≤ if i ∈ L then p i / (∑ j ∈ L,p j) else 0
        rw [ite_eq_left a, le_div_iff₀ s]
        exact mul_le_of_le_one_right (h i).le l
      · have b : q i = 0 := ite_eq_right a
        simp [f,b,a,abs_of_pos (h i)]; ring
    simp_rw [e]
    rw [sum_add_distrib,z,zero_add,sum_ite_mem,univ_inter,← mul_sum,mul_div_cancel_left₀ _ (by norm_num)]
  change ∑ i ∈ Lᶜ, p i ≤ η at he
  refine ⟨tv,fun A => ?_,?_⟩
  · have b := abs_sum_le_sum_abs f Aᶜ
    have a := sum_add_sum_compl A f
    rw [z] at a
    rw [show ∑ i ∈ Aᶜ, f i = -(∑ i ∈ A, f i) by linarith,abs_neg] at b
    rw [← sum_sub_distrib]
    apply le_trans _ (tv.trans_le he)
    rw [← sum_add_sum_compl A (fun i => |f i|),le_div_iff₀ (by norm_num : (0:ℝ)<2),mul_two]
    exact add_le_add (abs_sum_le_sum_abs f A) b
  · change ‖(∑ i, q i • v i) - ∑ i, p i • v i‖ ≤ _
    rw [← sum_sub_distrib]
    refine (norm_sum_le _ _).trans (le_trans ?_ (mul_le_mul_of_nonneg_right
      (show ∑ i, |f i| ≤ 2*η by linarith) hm))
    rw [sum_mul]
    exact sum_le_sum fun i _ => by
      rw [← sub_smul,norm_smul,Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left (hv i) (abs_nonneg _)

/-- Hard deletion destroys support. -/
theorem needleRestrict :
    let x : RVec 2 := ![log 2000,0]
    (∑ i, |restrictRow x {1} i-softmaxVec x i|)/2 = 2000/2001 ∧
    (999:ℝ)/1000 < 2000/2001 ∧ restrictRow x {1} 0 = 0 ∧ 999/1000 < softmaxVec x 0 := by
  norm_num [restrictRow,softmaxVec,Fin.sum_univ_two,exp_log (by norm_num : (0:ℝ)<2000)]
/-- A single needle against m bulk tokens. -/
theorem needleMass (m : ℕ) {ε : ℝ} (h : 0 < ε) :
    ∃ s : ℝ, 0 < s ∧ 1-ε < exp s/(exp s+m) := by
  let s : ℝ := m/ε+1
  refine ⟨s,by unfold s; positivity,?_⟩
  rw [lt_div_iff₀ (by positivity)]
  have a : (m:ℝ)/ε < exp s := by linarith [add_one_le_exp s,show s = m/ε+1 by rfl]
  nlinarith [(div_lt_iff₀ h).mp a, mul_nonneg h.le (Nat.cast_nonneg (α := ℝ) m)]
/-- Arbitrarily close to unit TV. -/
theorem needleRestrictEps (ε : ℝ) (h : 0 < ε) :
    ∃ s : ℝ, 1-ε < (∑ i, |restrictRow ![s,0] {1} i-softmaxVec ![s,0] i|)/2 := by
  obtain ⟨s,_,b⟩ := needleMass 1 h
  refine ⟨s,?_⟩
  have a := (localCert (d := 1) (by decide : 0 < 2) ![s,0] {1} (by simp)
    (fun _ => 0) (le_refl 0) (by simp) le_rfl).1
  rw [a,show ({1} : Finset (Fin 2))ᶜ = {0} by decide]
  simpa [softmaxVec,Fin.sum_univ_two] using b
/-- Loss against a uniform surrogate. -/
theorem needleSmoothUniform :
    softmaxVec ![log 2000,0] 0 - 1/2 = 1999/4002 ∧
    ∀ (m : ℕ) (ε : ℝ), 0 < ε → ∃ s : ℝ, 0 < s ∧
      1-1/((m:ℝ)+1)-ε <
        softmaxVec (V := m+1) (fun i => if i = 0 then s else 0) 0 - 1/((m:ℝ)+1) := by
  constructor
  · norm_num [softmaxVec,Fin.sum_univ_two,exp_log (by norm_num : (0:ℝ)<2000)]
  intro m ε h
  obtain ⟨s,hs,b⟩ := needleMass m h
  refine ⟨s,hs,?_⟩
  simp [softmaxVec,Fin.sum_univ_succ]
  linarith
/-- Unbounded minimax gap. With only endpoints the common shift changes log Z but cancels in softmax. -/
theorem needleAffineGap (B : ℝ) :
    ∃ s : ℝ, 0 < s ∧
    B < DenseAttentionBridge.gap (tightWidth (!₂[1] : Vec 1)
      (fun i => if i = 0 then !₂[s] else !₂[0]) 0 {0,1,2})/2 := by
  let s := 4*|B|+8
  let k : ℕ → Vec 1 := fun i => if i = 0 then !₂[s] else !₂[0]
  let u : Cell := {0,1,2}
  have c : Cover {u} u 1 := ⟨by simp,by simp [u],by simp,by simp,by simp⟩
  have a := tightBounds c (!₂[1] : Vec 1) k 0 u (mem_singleton_self _)
  have x := (a 0 (by simp [u])).2
  have y := (a 1 (by simp [u])).1
  dsimp only at x y
  rw [show inner ℝ (!₂[1] : Vec 1) (k 0) = s by simp [k,EuclideanSpace.inner_eq_star_dotProduct,dotProduct]] at x
  rw [show inner ℝ (!₂[1] : Vec 1) (k 1) = 0 by simp [k,EuclideanSpace.inner_eq_star_dotProduct,dotProduct]] at y
  have p : 0 < s := by unfold s; positivity
  refine ⟨s,p,?_⟩
  change B < DenseAttentionBridge.gap (tightWidth (!₂[1] : Vec 1) k 0 u)/2
  linarith [(gapRange (show 0 < tightWidth (!₂[1] : Vec 1) k 0 u by linarith)).1,le_abs_self B,
    show s = 4*|B|+8 by rfl]
/-- The minimax shift leaves Z below dense Z. The interior score cuts needle mass from 16/21 to 32/51 by 16/119. -/
theorem needleAffineLoss :
    let x : RVec 3 := ![2*log 4,log 4,0]
    let p := softmaxVec x 0
    let q := softmaxVec (fun i => fitted 0 (2*log 4) (x i)) 0
    p = 16/21 ∧ q = 32/51 ∧ p-q = 16/119 ∧ 0 < p-q := by
  have h : 0 < log 4 := log_pos (by norm_num)
  have e : exp (2*log 4) = 16 := by
    rw [two_mul,exp_add,exp_log (by norm_num)]
    norm_num
  let a := DenseAttentionBridge.slope (2*log 4)
  have s : a*log 4 = 15/2 := by
    unfold a DenseAttentionBridge.slope
    rw [ite_eq_right (by positivity),e]
    field_simp
    ring
  have t : a*(2*log 4) = 15 := by linarith
  have u : a = DenseAttentionBridge.slope (2*log 4) := rfl
  norm_num [softmaxVec,Fin.sum_univ_three,fitted,exp_add,e,← u,s,t,
    exp_log (by norm_num : (0:ℝ)<4),exp_log (by norm_num : (0:ℝ)<16),
    exp_log (by norm_num : (0:ℝ)<17/2)]
  all_goals field_simp
  all_goals ring_nf
  all_goals norm_num
/-- Removing a priced traffic component preserves the compute floor and reduces the HBM floor. -/
theorem replaceRead (H : HubSpec) (p : DeploymentPolicy) (h : HardwareProfile) (v : Valid p h)
    {old new : ℕ} (a : new < old) (b : old ≤ (deriveLedger H p h).decodeTrafficBytes) :
    let D := deriveLedger H p h
    let t := D.decodeTrafficBytes - old + new
    t + old = D.decodeTrafficBytes + new ∧ t < D.decodeTrafficBytes ∧
    floorNs h D.decodeOps t ≤ D.rooflineNs := by
  intro D t
  change old ≤ D.decodeTrafficBytes at b
  have e : t < D.decodeTrafficBytes := by unfold t; omega
  refine ⟨by unfold t; omega,e,?_⟩
  have w := (DL03 p h v D.decodeOps D.decodeTrafficBytes D.rooflineNs).mp le_rfl
  exact (DL03 p h v _ _ _).mpr ⟨w.1,(Nat.mul_le_mul_left _ e.le).trans w.2⟩

/-- A bank must support the strongest role of any dependent query. -/
inductive HeadRole where
  | localOnly | smoothOnly | retrieval
  deriving DecidableEq

/-- Constructor index decoding for the three roles. -/
add_decl_doc HeadRole.ofNat_ctorIdx

open HeadRole

/-- Reduction across the query heads attached to one KV bank. -/
def groupRole (f : Fin g → HeadRole) :=
  if ∃ i, f i = retrieval then retrieval else if ∃ i, f i = smoothOnly then smoothOnly else localOnly

/-- Apply separately to KV bytes, tree bytes, or decode traffic with their own prices. -/
def splitCost (f : Fin n → Fin g → HeadRole) (l s r : ℕ) :=
  ∑ i, match groupRole (f i) with
    | localOnly => l
    | smoothOnly => s
    | retrieval => r

/-- Strict saving in any resource where both reduced layouts are cheaper. -/
theorem splitSaving (_hg : 0 < g) (f : Fin n → Fin g → HeadRole) {l s r : ℕ} (hl : l < r) (hs : s < r)
    (h : ∃ i, groupRole (f i) ≠ retrieval) : splitCost f l s r < n*r := by
  obtain ⟨i,hi⟩ := h
  unfold splitCost
  rw [show n*r = ∑ _ : Fin n, r by simp]
  refine sum_lt_sum (fun j _ => ?_) ⟨i,mem_univ _,?_⟩
  · cases groupRole (f j) <;> simp [hl.le,hs.le]
  · cases e : groupRole (f i) <;> simp_all

/-- Per-bank window and remote capacities. -/
structure RolePrices (L : NodeLayout) where
  /-- Exact BF16 rows. -/
  W : ℕ
  /-- Smooth key dimension. -/
  r : ℕ
  /-- Retrieval records. -/
  B : ℕ
  /-- Nonempty window. -/
  window : 0 < W
  /-- The complete smooth state including box fits strictly below retrieval. -/
  cheaper : 4*smoothSlots r L.factorDim < B*nodeRecordBytes L
variable {L : NodeLayout}
/-- Exact K/V read. -/
def lPrice (p : RolePrices L) := p.W*4*L.factorDim
/-- Exact window plus complete FP32 state. -/
def sPrice (p : RolePrices L) := lPrice p + 4*smoothSlots p.r L.factorDim
/-- Exact window plus the physical retrieval pool. -/
def rPrice (p : RolePrices L) := lPrice p + p.B*nodeRecordBytes L
/-- Both cheaper roles save bytes. -/
theorem roleCost (p : RolePrices L) : lPrice p < rPrice p ∧ sPrice p < rPrice p := by
  have h := p.cheaper
  unfold rPrice sPrice
  omega
/-- Uncentered key-by-value sum. -/
def momentMat (u : Cell) (k v : Stream d) : Rect d d :=
  Matrix.of fun i j => ∑ t ∈ u, k t i * v t j
/-- The two factor arrays each have one scale. Arithmetic on scales and summaries
is ideal real arithmetic. The entry codes themselves fit the charged bit width. -/
def Encoded {r : ℕ} (b : ℕ) (A : Rect d r) : Prop :=
  ∃ s : ℝ, ∀ i j, ∃ a : Fin (2^(4*b)), A i j = s * a.val
/-- Prefix data in Euclidean coordinates. -/
def keys (k : Stream d) (i : ℕ) : Vec d := WithLp.toLp 2 (k i)
/-- One physical record. The cell ID supplies the count. -/
structure Record (d r : ℕ) where
  /-- Coordinate extrema. -/
  box : Box d
  /-- Center and radius. -/
  ball : Ball d
  /-- Sums of keys and values. -/
  sums : RVec d × RVec d
  /-- Low rank pair. -/
  uv : Rect d r × Rect d r
/-- The evaluator has no history argument. Only IDs in the stored support are read. -/
inductive BankStore (d : ℕ) where
  | window (I : Cell) (rows : ℕ → RVec d × RVec d)
  | running (r : ℕ) (P : Rect r d) (state : SmoothState r d) (e : ℝ)
      (I : Cell) (rows : ℕ → RVec d × RVec d)
  | tree (r : ℕ) (F : Cells) (data : Cell → Record d r)
/-- Exact suffix contribution to either lane. -/
def exactLane (I : Cell) (x : ℕ → RVec d × RVec d) (q : Vec d) (f : RVec d → ℝ) :=
  ∑ i ∈ I, exp (dot q.ofLp (x i).1)*f (x i).2
/-- Evaluate the materialized record using its intersection interval. -/
def recordLane {r : ℕ} (a : Record d r) (q : Vec d) :=
  let l := AdaptiveRetrieval.lower q a.box a.ball
  remoteLane q.ofLp l (AdaptiveRetrieval.upper q a.box a.ball-l)
/-- One deterministic program for each role. -/
def evalBankStore (s : BankStore d) (q : Vec d) : RVec d :=
  match s with
  | .window I x => fun j => exactLane I x q (· j) / exactLane I x q (fun _ => 1)
  | .running _ P a e I x =>
    let p := contract P q
    let l := boxL p a.2-e
    let D := boxU p a.2+e-l
    fun j => (remoteLane p.ofLp l D (a.1.2.2.1 j) (a.1.2.2.2 j) + exactLane I x q (· j)) /
      (remoteZ a.1 p.ofLp l D + exactLane I x q (fun _ => 1))
  | .tree _ F f => fun j =>
    (∑ u ∈ F, recordLane (f u) q ((f u).sums.2 j) (((f u).uv.2 * (f u).uv.1ᵀ) j)) /
    ∑ u ∈ F, recordLane (f u) q u.card (f u).sums.1
/-- A single query-independent contract on all records. -/
def RecordValid {r : ℕ} (a : Record d r) (k v : Stream d) (u : Cell) (b : ℕ) (E : ℝ) : Prop :=
  ∃ (h : u.Nonempty) (z : Vec d), a.box = boxOn (keys k) u h ∧ a.ball = ballOn (keys k) z u h ∧
    a.sums = (fun j => ∑ i ∈ u, k i j,fun j => ∑ i ∈ u, v i j) ∧
    Encoded b a.uv.1 ∧ Encoded b a.uv.2 ∧
    √(∑ i, ∑ j, ((momentMat u k v)ᵀ i j - (a.uv.2*a.uv.1ᵀ) i j)^2) ≤ E
/-- Capacities and residual limits are fixed before the store. -/
def StoreValid (s : BankStore d) (k v : Stream d) (T : ℕ) (role : HeadRole)
    (W r B rank b : ℕ) (E : Cell → ℝ) (Q : ℝ) : Prop :=
  match s with
  | .window I x => role = localOnly ∧ I.Nonempty ∧ I ⊆ range T ∧ I.card ≤ W ∧
    ∀ i ∈ I, x i = (k i,v i)
  | .running n P a e I x => role = smoothOnly ∧ n = r ∧ I = Ico (T-W) T ∧
    P = Matrix.of (fun i j => if i.val = j.val then 1 else 0) ∧ 0 ≤ e ∧
    (∀ i ∈ I, x i = (k i,v i)) ∧ a = smooth (fun i => lin P (k i)) v (T-W) ∧
    ∀ q : Vec d, ‖q‖ ≤ Q → ∀ i < T-W, |dot (contract P q).ofLp (lin P (k i))-dot q.ofLp (k i)| ≤ e
  | .tree n F f => role = retrieval ∧ n = rank ∧ 0 < b ∧ Cover F (range T) F.card ∧
    F.card ≤ B ∧ ∀ u ∈ F, RecordValid (f u) k v u b (E u)
/-- All queries see the same bounded-error implementation. -/
def HeadOK (p : RolePrices L) (role : HeadRole) (k v : Stream d) (T : ℕ)
    (E : Cell → ℝ) (Q ε : ℝ) (s : BankStore d) : Prop :=
  StoreValid s k v T role p.W p.r p.B L.factorRank L.factorHalfBytes E Q ∧
  ∀ q : Vec d, ‖q‖ ≤ Q →
    ‖WithLp.toLp 2 (evalBankStore s q) - readout (fun i : Fin T => dot q.ofLp (k i))
      (fun i => keys v i)‖ ≤ ε
/-- A history encoder for each bank is chosen before contexts, stage inputs or queries.
Shared caches give the same encoder input even when consumer streams differ. -/
def Routed {H : HubSpec} (M : HubModel H) (p : RolePrices L)
    (f : Fin M.net.banks → Fin g → HeadRole) (E : Cell → ℝ) (Q ε : ℝ) : Prop :=
  L.factorDim = H.d ∧ L = layout H.d L.factorRank L.factorHalfBytes ∧ 0 < Q ∧
  (∀ b, bankUseCount M.net b = g) ∧
  let T := (l4AlignedPolicy H).seqLen
  ∃ build : Fin M.net.banks → (Fin T → RVec H.d × RVec H.d) → BankStore H.d,
    ∀ b c s,
      let kv := cache M.net c s b
      let store := build b (fun i => (kv.1 i,kv.2 i))
      HeadOK p (groupRole (f b)) kv.1 kv.2 (l4AlignedPolicy H).seqLen E Q ε store ∧
      ∀ i R, M.net.stages i = .readKV b R → ∀ x,
        ‖WithLp.toLp 2 (lin R.query x)‖ ≤ Q →
        ‖WithLp.toLp 2 (evalBankStore store (WithLp.toLp 2 (lin R.query x))) -
          readout (fun i : Fin (l4AlignedPolicy H).seqLen => dot (lin R.query x) (kv.1 i))
            (fun i => keys kv.2 i)‖ ≤ ε
/-- An exact finite local store realizes conditioning on the retained support. -/
theorem localHead (p : RolePrices L) (k v : Stream d) (ht : 0 < T)
    (I : Finset (Fin T)) (hi : I.Nonempty) (b : I.card ≤ p.W) {M η Q : ℝ} (hm : 0 ≤ M)
    (hw : ∀ i : Fin T, ‖keys v i‖ ≤ M)
    (h : ∀ q : Vec d, ‖q‖ ≤ Q → ∑ i ∈ Iᶜ, softmaxVec (fun i : Fin T => dot q.ofLp (k i)) i ≤ η) :
    HeadOK p localOnly k v T 0 Q (2*η*M) (.window (I.image Fin.val) (fun i => (k i,v i))) := by
  refine ⟨⟨rfl,hi.image _,?_,card_image_le.trans b,fun _ _ => rfl⟩,fun q hq => ?_⟩
  · intro i a
    obtain ⟨j,_,rfl⟩ := mem_image.mp a
    exact mem_range.mpr j.isLt
  let x := fun i : Fin T => dot q.ofLp (k i)
  have e : WithLp.toLp 2 (evalBankStore (.window (I.image Fin.val) (fun i => (k i,v i))) q) =
      ∑ i, restrictRow x I i • keys v i := by
    ext j
    have nz := (sum_exp_pos ht x).ne'
    simp only [evalBankStore,exactLane,sum_image Fin.val_injective.injOn,WithLp.ofLp_sum,Finset.sum_apply,
      WithLp.ofLp_smul,Pi.smul_apply,smul_eq_mul,restrictRow,ite_mul,zero_mul,sum_ite_mem,univ_inter,
      softmaxVec,← sum_div,mul_one,keys]
    simp only [div_div_div_cancel_right₀ nz,div_mul_eq_mul_div,← sum_div,x]
  rw [e]
  exact (localCert ht x I hi _ hm hw (h q hq)).2.2
/-- Original query term, excluding shared closure reads. -/
def queryBytes (H : HubSpec) :=
  let p := l4AlignedPolicy H
  p.batchSize*rowBytes p*(fullReads H*p.seqLen + treeReads H*cost p.seqLen)
/-- One shared role per bank. Scratch, closures and KV writes remain charged. -/
def SplitLaw (H : HubSpec) : Prop :=
  ∀ {g : ℕ} {L : NodeLayout} (M : HubModel H) (p : RolePrices L)
    (f : Fin M.net.banks → Fin g → HeadRole) (E : Cell → ℝ) (Q ε : ℝ), 0 < g → Routed M p f E Q ε →
    (∃ b, groupRole (f b) ≠ retrieval) → M.net.banks*rPrice p ≤ queryBytes H →
    let D := ledger H
    let t := D.decodeTrafficBytes-queryBytes H+splitCost f (lPrice p) (sPrice p) (rPrice p)
    Routed M p f E Q ε ∧ t < D.decodeTrafficBytes ∧ floorNs l4Profile D.decodeOps t ≤ D.rooflineNs
/-- Nonempty actual groups and strict decode savings. -/
theorem splitLedger (H : HubSpec) : SplitLaw H := by
  intro g L M p f E Q ε hg a b e
  have v := (validAlignedL4_of (dimensions M.ok).2.1).1
  have z : queryBytes H ≤ (ledger H).decodeTrafficBytes := by
    apply le_trans _ (show (ledger H).decodeKVReadBytes ≤ (ledger H).decodeTrafficBytes by
      simp only [ledger,deriveLedger]; omega)
    exact Nat.mul_le_mul_left _ (Nat.le_add_right _ _)
  exact ⟨a,(replaceRead H _ _ v
    ((splitSaving hg f (roleCost p).1 (roleCost p).2 b).trans_le e) z).2⟩
/-- Euclidean linear projection. -/
abbrev Proj (n d : ℕ) := Vec n →ₗ[ℝ] Vec d

/-- An operator bound, also usable for the difference of two projections. -/
def Controls (A : Proj n d) (a : ℝ) := ∀ x, ‖A x‖ ≤ a*‖x‖

/-- Bilinear score error with a mixed original and reconstructed norm, avoiding
a separate double-error term. -/
theorem scoreError (q k q' k' : Vec d) {a b Q J : ℝ}
    (hq : ‖q'-q‖ ≤ a) (hk : ‖k'-k‖ ≤ b) (u : ‖q‖ ≤ Q) (v : ‖k'‖ ≤ J) :
    |inner ℝ q' k' - inner ℝ q k| ≤ a*J + Q*b := by
  have e := (abs_real_inner_le_norm (q'-q) k').trans
    (mul_le_mul hq v (norm_nonneg _) ((norm_nonneg _).trans hq))
  have f := (abs_real_inner_le_norm q (k'-k)).trans
    (mul_le_mul u hk (norm_nonneg _) ((norm_nonneg _).trans u))
  rw [inner_sub_left] at e
  rw [inner_sub_right] at f
  exact (abs_sub_le _ (inner ℝ q k') _).trans (add_le_add e f)

/-- Two-factor projection. -/
def factoredProj {r : ℕ} (U : Rect d r) (V : Rect n r) : Proj n d := (U*Vᵀ).toEuclideanLin
/-- Frobenius residual. -/
def residual {r : ℕ} (A : Rect d n) (U : Rect d r) (V : Rect n r) :=
  √(∑ i, ∑ j, (A i j - (U*Vᵀ) i j)^2)
/-- Residual controls the actual operator. -/
theorem factoredProj_controls {r : ℕ} (A : Rect d n) (U : Rect d r) (V : Rect n r) :
    Controls (A.toEuclideanLin - factoredProj U V) (residual A U V) := by
  intro x
  simpa only [contract,factoredProj,residual,map_sub,LinearMap.sub_apply,Matrix.sub_apply] using
    frobeniusBound (A-U*Vᵀ) x
private theorem revControls {r : ℕ} (A : Rect d n) (U : Rect d r) (V : Rect n r) :
    Controls (factoredProj U V - A.toEuclideanLin) (residual A U V) := by
  intro x
  simpa only [LinearMap.sub_apply,norm_sub_rev (A.toEuclideanLin x)] using factoredProj_controls A U V x
/-- Factored Q/K/V/O on bounded hidden states. -/
def ProjectionLaw (d : ℕ) : Prop :=
  ∀ {n T m r : ℕ} {G : Cells}, Cover G (range T) m → 0 < T →
  ∀ (q k v : Rect d n) (o : Rect n d) (u i j z : Rect d r) (w t₁ t₂ t₃ : Rect n r)
    (x : Vec n) (t : Fin T → Vec n) (A B F C M : ℝ) (p : Cell → ℝ),
    let Q := q.toEuclideanLin
    let J := k.toEuclideanLin
    let V := v.toEuclideanLin
    let O := o.toEuclideanLin
    let Q' := factoredProj u w
    let J' := factoredProj i t₁
    let V' := factoredProj j t₂
    let O' := factoredProj t₃ z
    let a := residual q u w
    let b := residual k i t₁
    let f := residual v j t₂
    let l := residual o t₃ z
    Controls Q A → Controls J' B → Controls V F → Controls O' C → 0 ≤ C →
    ‖x‖ ≤ M → (∀ i, ‖t i‖ ≤ M) →
    let y := fun i => inner ℝ (Q x) (J (t i))
    let z := fun i => inner ℝ (Q' x) (J' (t i))
    let e := |a| *M*(|B| *M) + |A| *M*(|b| *M)
    let W := weighted G p (fun _ => e)
    (∀ u ∈ G, cellMass y u ≤ p u ∧ cellMass z u ≤ p u) →
    Budget y z W ∧
      ‖O' (readout z (fun i => V' (t i))) - O (readout y (fun i => V (t i)))‖ ≤
      C*(|f| *M + 2*W*(|F| *M)) + |l| *(|F| *M)
/-- Linear projections only. Orthogonal RoPE preserves norms by orthogonalDot.
Include 1/√d in the Q/K bounds and encode biases by augmenting the input before
computing operator norms. No independent affine or positional error is assumed away. -/
theorem projectionsCert (d : ℕ) : ProjectionLaw d := by
  intro n T m r G c ht q k v o u₀ i₀ j₀ z₀ w₀ t₁ t₂ t₃ x t A B F C M p
    Q J V O Q' J' V' O' a b f l u w r₀ s hc h ht' y z e W hp
  have ha := revControls q u₀ w₀
  have hb := revControls k i₀ t₁
  have hf := revControls v j₀ t₂
  have hl := revControls o t₃ z₀
  have aux {i j : ℕ} {P : Proj i j} {a : ℝ} (b : Controls P a) {v : Vec i} {m : ℝ} (g : ‖v‖ ≤ m) :
      ‖P v‖ ≤ |a| *m := (b v).trans (mul_le_mul (le_abs_self _) g (norm_nonneg _) (abs_nonneg _))
  have cert : Budget y z W := budgetOf c ht y z p (fun _ => e)
    (fun _ _ i _ => scoreError _ _ _ _ (aux ha h) (aux hb (ht' i)) (aux u h) (aux w (ht' i))) hp le_rfl
  refine ⟨cert,?_⟩
  let v := fun i => V (t i)
  let v' := fun i => V' (t i)
  have vm (i) : ‖v i‖ ≤ |F| *M := aux r₀ (ht' i)
  have h₁ := route ht y z v v' _ (|f| *M) vm (fun i => aux hf (ht' i))
  have h₂ := (DenseAttentionBridge.partition ht 0 0 ∅ y v _ vm).2.2
  refine (norm_sub_le_norm_sub_add_norm_sub _ (O' (readout y v)) _).trans (add_le_add ?_ (aux hl h₂))
  rw [← map_sub]
  refine (s _).trans (mul_le_mul_of_nonneg_left (h₁.trans (add_le_add le_rfl
    (mul_le_mul_of_nonneg_right ?_ (h₂.trans' (norm_nonneg _))))) hc)
  linarith [cert.2.2.1]

/-- Per-layer block count with shared keys and values. -/
def blocks (q k : ℕ) := 2*(q+k)
/-- Physical GQA count. -/
theorem qwenBlocks : blocks qwen257b.qHeads qwen257b.kvHeads = 64 := by decide
/-- Replace exactly the shared attention-projection term in activeParams. -/
theorem projectionSaving (H : HubSpec) (r : ℕ) (v : Valid (l4AlignedPolicy H) l4Profile)
    (a : 0 < nt H) (b : r*(H.d+H.d) < H.d*H.d) :
    let D := ledger H
    let c := blocks (nt H) H.banks * 2
    let t := D.decodeTrafficBytes - c*(H.d*H.d) + c*(r*(H.d+H.d))
    t < D.decodeTrafficBytes ∧ floorNs l4Profile D.decodeOps t ≤ D.rooflineNs := by
  intro D c t
  have e : c*(H.d*H.d) ≤ D.activeWeightBytes := by
    change _ ≤ activeParams H (l4AlignedPolicy H) * 2
    rw [show c*(H.d*H.d) = (nt H+H.banks)*H.d*(l4AlignedPolicy H).kvDimPerBank*2 by
      simp only [c,blocks,l4AlignedPolicy]; ring]
    apply Nat.mul_le_mul_right
    simp only [activeParams,projections]
    omega
  exact (replaceRead H _ _ v (Nat.mul_lt_mul_of_pos_left b (show 0 < c by unfold c blocks; positivity))
    (e.trans (Nat.le_add_right _ _))).2

/-- Replace only the shared Q/K/V/O byte term. -/
def projTraffic (H : HubSpec) (r : ℕ) :=
  let c := blocks (nt H) H.banks * 2
  (ledger H).decodeTrafficBytes - c*(H.d*H.d) + c*(r*(2*H.d))
/-- Nanoseconds saved at the largest admissible rank. -/
def minProjSaving (H : HubSpec) :=
  let D := ledger H
  D.rooflineNs - floorNs l4Profile D.decodeOps (projTraffic H ((H.d-1)/2))
/-- Minimum savings for the aligned seven-hub family. -/
theorem sevenProjectionMinima :
    family.map minProjSaving = [328,1092,1147,1310,6007,1638,1638] := by decide
/-- Lower ranks cost at most as much traffic, keeping compute fixed. -/
theorem sevenProjectionStrict (H : HubSpec) (h : H ∈ family) (r : ℕ)
    (b : r*(2*H.d) < H.d*H.d) :
    let D := ledger H
    projTraffic H r < D.decodeTrafficBytes ∧
    floorNs l4Profile D.decodeOps (projTraffic H r) < D.rooflineNs := by
  intro D
  have p : 0 < minProjSaving H := by
    have a := List.mem_map_of_mem (f := minProjSaving) h
    rw [sevenProjectionMinima] at a
    revert a
    exact (by decide : ∀ n ∈ [328,1092,1147,1310,6007,1638,1638], 0 < (n : ℕ)) _
  have hd : 0 < H.d := Nat.pos_of_mul_pos_right (Nat.zero_le _ |>.trans_lt b)
  rw [← Nat.mul_assoc,Nat.mul_lt_mul_right hd] at b
  have u : projTraffic H r ≤ projTraffic H ((H.d-1)/2) :=
    Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (by omega))) _
  have mono {x y : ℕ} (a : x ≤ y) :
      floorNs l4Profile D.decodeOps x ≤ floorNs l4Profile D.decodeOps y :=
    max_le_max le_rfl (Nat.div_le_div_right
      (Nat.sub_le_sub_right (Nat.add_le_add_right (Nat.mul_le_mul_left _ a) _) _))
  have z := (mono u).trans_lt (Nat.lt_of_sub_pos p)
  exact ⟨lt_of_not_ge fun g => z.not_ge (mono g),z⟩
/-- Vector readout with independent numerator and denominator budgets. -/
theorem perturbed {x y : Vec d} {z w a b : ℝ}
    (h : |w-z| ≤ b) (hb : b < z) (e : ‖x-y‖ ≤ a) :
    ‖w⁻¹ • x - z⁻¹ • y‖ ≤ (a+b*‖z⁻¹ • y‖)/(z-b) := by
  have hz := (abs_nonneg _).trans_lt (h.trans_lt hb)
  have p : z-b ≤ w := by linarith [(abs_le.mp h).1]
  have hw := (sub_pos.mpr hb).trans_le p
  have t := (abs_nonneg _).trans h
  rw [show w⁻¹ • x - z⁻¹ • y = w⁻¹ • ((x-y)-(w-z) • (z⁻¹ • y)) by
    rw [sub_smul,smul_inv_smul₀ hz.ne',sub_sub_sub_cancel_right,smul_sub,inv_smul_smul₀ hw.ne'],
    norm_smul,Real.norm_of_nonneg (by positivity : 0 ≤ w⁻¹),← div_eq_inv_mul]
  refine div_le_div₀ (add_nonneg ((norm_nonneg _).trans e) (by positivity))
    ((norm_sub_le _ _).trans (add_le_add e ?_)) (sub_pos.mpr hb) p
  rw [norm_smul,Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_right h (norm_nonneg _)
/-- A new causal row extends just the exact fringe. -/
theorem appendExact (c : Cover G (range T) m) :
    Cover (insert {T} G) (range (T+1)) (insert {T} G).card := by
  have a (u) (hu : u ∈ G) : T ∉ u := fun h => (lt_irrefl T) (mem_range.mp (c.inside u hu h))
  rw [range_add_one]
  refine ⟨rfl,?_,?_,?_,?_⟩
  · intro u hu
    rcases mem_insert.mp hu with rfl | h
    · exact singleton_nonempty _
    exact c.live u h
  · intro u hu
    rcases mem_insert.mp hu with rfl | h
    · simp
    exact (c.inside u h).trans (subset_insert _ _)
  · intro i hi
    rcases mem_insert.mp hi with rfl | h
    · exact ⟨_,mem_insert_self _ _,mem_singleton_self _⟩
    obtain ⟨u,hu,b⟩ := c.total i h
    exact ⟨u,mem_insert_of_mem hu,b⟩
  · intro u hu v hv i hi hj
    rcases mem_insert.mp hu with rfl|r <;> rcases mem_insert.mp hv with rfl|s
    · rfl
    · exact (a v s (mem_singleton.mp hi ▸ hj)).elim
    · exact (a u r (mem_singleton.mp hj ▸ hi)).elim
    exact c.unique u r v s i hi hj
/-- Keep the committed cells and append tentative keys as singletons. -/
def frozenCover (F : Cells) (T m : ℕ) := F ∪ atoms (Ico T (T+m))
/-- Adjacent ranges remain disjoint even across a page closure. -/
theorem frozenCover_valid (c : Cover G (range T) g) (m : ℕ) :
    Cover (frozenCover G T m) (range (T+m)) (frozenCover G T m).card := by
  have b : Cover G (Ico 0 T) g := by simpa using c
  have h := b.adj (atoms_cover (Ico T (T+m))) (Nat.zero_le _) (Nat.le_add_right _ _)
  simpa [frozenCover, h.size] using h
/-- Token logits for the tight affine moment read with center zero. -/
def tightScores (F : Cells) (q : Vec d) (k : ℕ → Vec d) : RVec T :=
  fun i => approxScore F (tightLower q k 0) (tightWidth q k 0) (fun j => inner ℝ q (k j)) i
/-- All cells share one softmax. -/
def frozenScores (F : Cells) (T m : ℕ) (q : Vec d) (k : ℕ → Vec d) : RVec (T+m) :=
  tightScores (frozenCover F T m) q k
/-- Local logit bound from the unique covering cell. -/
theorem tightPoint (c : Cover G (range T) g) (q : Vec d) (k : ℕ → Vec d)
    (u : Cell) (hu : u ∈ G) (i : Fin T) (hi : i.val ∈ u) :
    |tightScores G q k i - scores q k i| ≤ DenseAttentionBridge.gap (tightWidth q k 0 u)/2 := by
  obtain ⟨a,b⟩ := tightBounds c q k 0 u hu i hi
  unfold tightScores approxScore scores
  rw [sum_eq_single_of_mem u hu,ite_eq_left hi]
  · exact (fit a b).1
  exact fun v hv ne => ite_eq_right fun hj => ne (c.unique v hv u hu i hj hi)
/-- Exact logits for both retained and tentative singleton keys. -/
theorem frozenExact (c : Cover G (range T) g) (q : Vec d) (k : ℕ → Vec d)
    (i : Fin (T+m)) (hi : {i.val} ∈ G ∨ T ≤ i.val) :
    {i.val} ∈ frozenCover G T m ∧ tightWidth q k 0 {i.val} = 0 ∧
    frozenScores G T m q k i = inner ℝ q (k i) := by
  have a : {i.val} ∈ frozenCover G T m := mem_union.mpr
    (hi.imp_right fun h => mem_image_of_mem _ (mem_Ico.mpr ⟨h,i.isLt⟩))
  refine ⟨a,singletonWidth q k 0 i,?_⟩
  have b := tightPoint (frozenCover_valid c m) q k _ a i (mem_singleton_self _)
  simpa [singletonWidth,DenseAttentionBridge.gap,DenseAttentionBridge.slope,sub_eq_zero,
    frozenScores,scores] using b
/-- Simultaneous mass caps for the dense and fitted rows. -/
def tightCharge (T : ℕ) (F : Cells) (q : Vec d) (k : ℕ → Vec d) :=
  weighted F (fun u => max (cellMass (T := T) (scores q k) u)
    (cellMass (T := T) (tightScores F q k) u)) (fun u => DenseAttentionBridge.gap (tightWidth q k 0 u)/2)
/-- Log partition, forward KL, total variation and every event. -/
theorem tightBudget (c : Cover G (range T) g) (ht : 0 < T) (q : Vec d) (k : ℕ → Vec d) :
    Budget (T := T) (scores q k) (tightScores G q k) (tightCharge T G q k) :=
  massWeighted c ht _ _ _ _ (tightPoint c q k) (fun _ _ => ⟨le_max_left _ _,le_max_right _ _⟩)
/-- Compare the entire verification row with dense attention. -/
theorem frozenBudget (c : Cover G (range T) g) (ht : 0 < T+m) (q : Vec d) (k : ℕ → Vec d) :
    Budget (scores q k) (frozenScores G T m q k) (tightCharge (T+m) (frozenCover G T m) q k) :=
  tightBudget (frozenCover_valid c m) ht q k
/-- Both comparisons use the same dense softmax. -/
theorem affineComparison (c : Cover G (range T) g) (ht : 0 < T+m) (q : Vec d) (k : ℕ → Vec d) :
    let F := frozenCover G T m
    let R := groups firstNine 0 (T+m)
    (∑ i, |softmaxVec (frozenScores G T m q k) i - softmaxVec (tightScores R q k) i|)/2 ≤
      tightCharge (T+m) F q k + tightCharge (T+m) R q k := by
  intro F R
  let x : RVec (T+m) := softmaxVec (scores q k)
  let y := softmaxVec (frozenScores G T m q k)
  let z : RVec (T+m) := softmaxVec (tightScores R q k)
  have h : (∑ i, |y i - z i|) ≤ ∑ i, (|y i - x i| + |z i - x i|) :=
    sum_le_sum fun i _ => by rw [abs_sub_comm (z i)]; exact abs_sub_le _ _ _
  rw [sum_add_distrib] at h
  refine (div_le_div_of_nonneg_right h (by norm_num : (0:ℝ) ≤ 2)).trans ?_
  rw [add_div]
  exact add_le_add (frozenBudget c ht q k).2.2.1 (tightBudget (EX01.2 _) ht q k).2.2.1
/-- A nonempty block of queries fetches one committed frontier. -/
theorem frozenPool (G : Cells) (K : ℕ) (L : NodeLayout) {B : ℕ} (hb : G.card ≤ B) :
    let P := physPool (fun _ : Fin (K+1) => G)
    P = G ∧ P.card ≤ B ∧ nodeRecordBytes L * P.card = nodeRecordBytes L * G.card ∧
    nodeRecordBytes L * P.card ≤ nodeRecordBytes L * B := by
  intro P
  have e : P = G := by ext u; simp [P,physPool]
  rw [e]
  exact ⟨rfl,hb,rfl,Nat.mul_le_mul_left _ hb⟩
/-- Committed moments and appended cells share one denominator. -/
def frozenRow (c : Cover G (range T) g) (m : ℕ) (q : Vec d) (k : ℕ → Vec d) (w : ℕ → ℝ) :
    Row d (T+m) :=
  ⟨_, _, frozenCover_valid c m, q.ofLp, fun i => (k i).ofLp, w, tightLower q k 0, tightWidth q k 0,
    by simpa [dot, EuclideanSpace.inner_eq_star_dotProduct, dotProduct, mul_comm]
      using tightBounds (frozenCover_valid c m) q k 0⟩
/-- The lane is exactly the readout of the logits in the TV comparison. -/
private theorem frozenRowData (c : Cover G (range T) g) (ht : 0 < T+m) (q : Vec d)
    (k : ℕ → Vec d) (w : ℕ → ℝ) :
    let a := frozenRow c m q k w
    0 < totalLane a.cells a.lo a.width a.q a.k (fun _ => 1) ∧
    RowLaw a ∧ bridge a.cells a.lo a.width a.q a.k a.v =
      readout (frozenScores G T m q k) (fun i => w i) := by
  intro a
  let e := fun u => |DenseAttentionBridge.gap (a.width u)/2|
  have p := (certify a.cover ht _ _ _ _ a.v (∑ u ∈ a.cells, e u) (∑ i ∈ range (T+m), |w i|) a.sound
    (sum_nonneg fun _ _ => abs_nonneg _) (sum_nonneg fun _ _ => abs_nonneg _)
    (fun _ hu => (le_abs_self _).trans (single_le_sum (f := e) (fun _ _ => abs_nonneg _) hu))
    (fun _ hi => single_le_sum (f := fun i => |w i|) (fun _ _ => abs_nonneg _) (mem_range.mpr hi)))
  refine ⟨p.1,rowLaw ht a,?_⟩
  have v := p.2.2.2.1
  have e' (j : ℕ) : dot a.q (a.k j) = inner ℝ q (k j) := by
    simp [a,frozenRow,dot,EuclideanSpace.inner_eq_star_dotProduct,dotProduct,mul_comm]
  simp only [e'] at v
  exact v
/-- The fitted lane and its joint row guarantee. -/
theorem frozenRowLaw (c : Cover G (range T) g) (ht : 0 < T+m) (q : Vec d)
    (k : ℕ → Vec d) (w : ℕ → ℝ) :
    let a := frozenRow c m q k w
    RowLaw a ∧ bridge a.cells a.lo a.width a.q a.k a.v =
      readout (frozenScores G T m q k) (fun i => w i) :=
  (frozenRowData c ht q k w).2
/-- Remote part of the whole-block frontier. The remaining cells are exact rows. -/
def remoteCut (T : ℕ) := wholeCut (0+sinks T) (depth T) 16 (pages T)
/-- Count the actual remote records. -/
theorem cutSize : (remoteCut 32768).card = 25 :=
  (wholeCut_cover _ _ _ _ (by decide : 0 < 16)
    (by decide : pages 32768 < 2^depth 32768)).size.trans (by decide)
/-- Committed sinks, local rows and tentative suffix. -/
def exactIndices (T m : ℕ) : Cell := (range (sinks T) ∪ Ico (sinks T+16*pages T) T) ∪ Ico T (T+m)
/-- Remote records only cover nonsingleton cells. -/
theorem remoteWide {u : Cell} (h : u ∈ remoteCut T) : 1 < u.card := by
  suffices ∀ a d w n, 1 < w → u ∈ wholeCut a d w n → 1 < u.card from this _ _ _ _ (by decide) h
  intro a d
  induction d with
  | zero => simp [wholeCut]
  | succ d ih =>
    intro w n hw hu
    rw [wholeCut] at hu
    rcases mem_union.mp hu with h₁ | h₂
    · exact ih _ _ (by omega) h₁
    generalize a + 2*w*older n = b, keep n = k at h₂
    induction k with
    | zero => simp [wholeWide] at h₂
    | succ k fk =>
      rw [wholeWide] at h₂
      rcases mem_union.mp h₂ with e | e
      · exact fk e
      rw [mem_singleton.mp e,Nat.card_Ico,Nat.mul_succ]
      omega
/-- The two physical supports generate precisely the frozen cover. -/
theorem frozenSplit (T m : ℕ) :
    frozenCover (wholeGroups 0 T) T m = remoteCut T ∪ atoms (exactIndices T m) := by
  simp only [frozenCover,wholeGroups,remoteCut,exactIndices,atoms,image_union,Nat.zero_add,Nat.Ico_zero_eq_range]
  rw [union_comm _ (wholeCut ..)]
  simp only [union_assoc]
/-- No singleton requires a remote record. -/
theorem remoteDisjoint (T m : ℕ) : Disjoint (remoteCut T) (atoms (exactIndices T m)) := by
  refine disjoint_left.mpr fun u hu h => ?_
  obtain ⟨i,_,rfl⟩ := mem_image.mp h
  simpa using remoteWide hu
/-- Count every row outside the complete pages. -/
theorem exactSize (T m : ℕ) : (exactIndices T m).card = T - 16*pages T + m := by
  unfold exactIndices
  rw [card_union_of_disjoint,card_union_of_disjoint,card_range,Nat.card_Ico,Nat.card_Ico]
  all_goals simp only [disjoint_left,mem_union,mem_Ico,mem_range,sinks,pages]; omega
/-- Five verification queries share 25 records per retrieval bank. The published
64-record tariff therefore has slack even across the closure. -/
theorem verifyPrice (hm : m ≤ 4) :
    let P := physPool (fun _ : Fin 5 => remoteCut 32768)
    P.card = 25 ∧
    28*(4*(272+m)*2*128*2 + smoothSlots 4 128*4 + 2*P.card*nodeRecordBytes int4)
      ≤ consistentAttentionBytes int4 276 := by
  intro P
  have e : P = remoteCut 32768 := (frozenPool _ 4 int4 cutSize.le).1
  rw [e,cutSize,show nodeRecordBytes int4 = 2832 by decide, show smoothSlots 4 128 = 654 by decide,
    show consistentAttentionBytes int4 276 = 26050080 by decide]
  exact ⟨rfl,by omega⟩
/-- A uniform 7-layer draft that rereads the full vocabulary head, one
input row and final norm each time has a different tariff. -/
theorem headScan :
    let F := (qwen257b.vocab+2)*qwen257b.hiddenDim*2
    let W := activeWeightBytes qwen257b
    let b := (W-F)/28
    let D := 7*b+F
    let A := consistentAttentionBytes int4 276
    28*b+F = W ∧ D = 4352818176 ∧ W < 4*D ∧ 4*(D+A)+W+A = 31682768544 ∧
    residentTreeBytes qwen257b int4 = 1298868480 ∧
    residentWeightBytes qwen257b + denseKV qwen257b + residentTreeBytes qwen257b int4 =
      18409149696 := by decide
/-- Seven backbone layers, full head, one embedding row and final norm. -/
def fullHeadDraftBytes :=
  let F := (qwen257b.vocab+2)*qwen257b.hiddenDim*2
  7*((activeWeightBytes qwen257b-F)/28)+F
/-- Bandwidth-only rates with the entire head reread at every proposal. -/
def FullHeadRates (E : ℝ) : Prop :=
  let D : ℝ := fullHeadDraftBytes
  let W : ℝ := activeWeightBytes qwen257b
  let A : ℝ := consistentAttentionBytes int4 276
  let C := 4*(D+A)+(W+A)
  D = 4352818176 ∧ C = 31682768544 ∧ C/E < 7737000000 ∧
    207/100 < E*(W+denseKV qwen257b)/C ∧ 3877/100 < 300000000000*E/C
/-- No quarter-scan assumption is needed for the full-head tariff. -/
theorem headScanBreakthrough {E : ℝ} (e : 40951/10000 ≤ E) : FullHeadRates E := by
  unfold FullHeadRates
  rw [show fullHeadDraftBytes = 4352818176 by decide,
    show activeWeightBytes qwen257b = 14141245440 by decide,
    show consistentAttentionBytes int4 276 = 26050080 by decide,
    show denseKV qwen257b = 1879048192 by decide]
  have h : 0 < E := by linarith
  norm_num [div_lt_iff₀ h]
  exact ⟨by linarith,by linarith,by linarith⟩
/-- A compressed head must bring the whole scan below the stated cap. -/
theorem breakthroughOfLe {E : ℝ} (e : 40951/10000 ≤ E) (D : ℝ) (hd : 0 ≤ D)
    (charge : D ≤ (activeWeightBytes qwen257b : ℝ)/4) :
    let W : ℝ := activeWeightBytes qwen257b
    let A : ℝ := consistentAttentionBytes int4 276
    let C := 4*(D+A)+(W+A)
    C ≤ 28412741280 ∧ C/E < 7000000000 ∧
    230/100 < E*(W+denseKV qwen257b)/C ∧ 432/10 < 300000000000*E/C := by
  rw [show activeWeightBytes qwen257b = 14141245440 by decide] at charge ⊢
  rw [show consistentAttentionBytes int4 276 = 26050080 by decide,
    show denseKV qwen257b = 1879048192 by decide]
  intro W A C
  have h : 0 < C := by unfold C W A; positivity
  rw [div_lt_iff₀ (by linarith : 0 < E),lt_div_iff₀ h,lt_div_iff₀ h]
  unfold C W A
  norm_num at charge ⊢
  exact ⟨by linarith,by linarith,by linarith,by linarith⟩
/-- K prefix scans and one full scan under the same physical policy. -/
def groundedCycle (H : HubSpec) (p : DeploymentPolicy) (h : HardwareProfile) (j K Ad Av : ℕ) :=
  K*(prefixActiveBytes H p j + Ad) + ((deriveLedger H p h).activeWeightBytes + Av)
/-- Upper bound on bytes per expected emission against the upstream target. -/
theorem groundedSelfSpeed {H : HubSpec} (M : HubModel H) (p : DeploymentPolicy) (h : HardwareProfile)
    (c : Context H.vocab) (t j K Ad Av : ℕ) (kl : SelfPrefixKL M.net c t j K) :
    let C : ℝ := groundedCycle H p h j K Ad Av
    C/selfSeqEmitted M.net c t j K ≤ C/((1-(9/10)^(K+1))/(1-9/10)) := by
  have hn : 0 < H.vocab := by have := (dimensions M.ok).2.2.1; omega
  exact div_le_div_of_nonneg_left (Nat.cast_nonneg _)
    (div_pos (sub_pos.mpr (pow_lt_one₀ (by norm_num) (by norm_num) (Nat.succ_ne_zero K))) (by norm_num))
    (selfGeometricFloor M.net c t j hn kl)
/-- On a hub stream, between closures only the length changes. -/
theorem idleRun (k y : Stream d) (t : ℕ) (h : pages t = pages (t+1)) :
    runTree k y (t+1) = {runTree k y t with len := t+1} := by
  have e := (runTree_valid k y t).2
  rw [runTree,idle k y _ (by rw [e]; exact h),e]
/-- Verification reads shared records once and stages the exact suffix separately. -/
def PoolLaw (d : ℕ) : Prop :=
  ∀ {g T K m : ℕ} (k y : Stream d) (F E : Fin g → Cells) (G : Cells)
    (n : Fin g → ℕ) (L : NodeLayout),
    (∀ j, Cover (F j) (range (n j)) (F j).card) → (∀ j, F j ⊆ G ∪ E j) →
    m ≤ K → K < 16 →
    (∀ j, F j ⊆ physPool F ∧ Cover (F j) (range (n j)) (F j).card) ∧
    nodeRecordBytes L*(physPool F).card ≤ nodeRecordBytes L*(G.card + ∑ j, (E j).card) ∧
    TreeValid k y (frozen k y T m).1 ∧
    (frozen k y T m).1.buildWrites = (runTree k y T).buildWrites ∧
    (∀ i, (frozen k y T m).2 i = (k (T+i),y (T+i))) ∧
    sinks T + (T-last 0 T) + m ≤ 275+K ∧ pages (T+m) ≤ pages T+1
/-- Validity is per query and the budget is per pool. -/
theorem poolCert (d : ℕ) : PoolLaw d := by
  intro g T K m k y F E G n L c a b h
  have z := poolBound F E n (nodeRecordBytes L) c a
  exact ⟨z.1,z.2.2,deferred k y T b h⟩
/-- Nonzero rank-one factors for a concrete family witness. -/
def rankCol (d : ℕ) : Rect d 1 := Matrix.of fun _ _ => 1
/-- A factored square projection. -/
def rankMat (d : ℕ) : Rect d d := rankCol d * (rankCol d)ᵀ
/-- Every output coordinate is the same scalar. -/
theorem rank_lin (x : RVec d) (i : Fin d) : lin (rankMat d) x i = ∑ j, x j := by
  simp [lin, rankMat, rankCol, Matrix.mulVec, dotProduct, Matrix.vecMul]
/-- Keep all stage tags and bank indices. -/
def rankStage {b : ℕ} : ExecutableHub.Stage d b → ExecutableHub.Stage d b
  | .readKV i R => .readKV i ⟨R.kind, rankMat d, rankMat d⟩
  | a => a
/-- Replace all Q, K, V and O projections consistently. -/
def rankModel {H : HubSpec} (M : HubModel H) : HubModel H := by
  let N := { M.net with pool := fun _ => ⟨rankMat _, rankMat _⟩, stages := rankStage ∘ M.net.stages }
  refine ⟨N, ?_, M.ok, ?_⟩
  · have h (a : ExecutableHub.Stage H.d M.net.banks) : tag (rankStage a) = tag a := by cases a <;> rfl
    refine Eq.trans ?_ M.shape
    simp only [N, Net.spec, Function.comp_apply, h]
  · refine Eq.trans ?_ M.bankRouting
    unfold readBanks
    dsimp only [N]
    rw [← List.map_ofFn, List.filterMap_map]
    apply List.filterMap_congr
    intro a _
    cases a <;> rfl
/-- All consumer projections use the charged rank. -/
theorem rank_read {H : HubSpec} (M : HubModel H) (i) (b) (R)
    (h : (rankModel M).net.stages i = .readKV b R) :
    R.query = rankMat H.d ∧ R.out = rankMat H.d := by
  change rankStage (M.net.stages i) = .readKV b R at h
  generalize M.net.stages i = a at h
  cases a <;> simp [rankStage] at h
  rw [← (ExecutableHub.Stage.readKV.inj h).2]
  exact ⟨rfl, rfl⟩
/-- Key and value lanes agree on every coordinate. -/
theorem rank_cache {H : HubSpec} (M : HubModel H) (c : Context H.vocab) (s : Stream H.d)
    (b : Fin (rankModel M).net.banks) (t) (i j : Fin H.d) :
    let kv := cache (rankModel M).net c s b
    kv.1 t i = kv.1 t j ∧ kv.2 t i = kv.1 t j := by
  intro kv
  let z := if 1 < bankUseCount (rankModel M).net b then (rankModel M).net.embed.mat (c t) else s t
  have e : kv.1 t = lin (rankMat H.d) z := by
    unfold kv cache z
    split <;> rfl
  change kv.1 t i = kv.1 t j ∧ kv.1 t i = kv.1 t j
  rw [e, rank_lin, rank_lin]
  exact ⟨rfl, rfl⟩
/-- Record construction depends only on the cell. -/
def pack (k v : Stream d) (a : Fin d) (u : Cell) : Record d 1 :=
  if h : u.Nonempty then
    ⟨boxOn (keys k) u h,ballOn (keys k) 0 u h,
      (fun j => ∑ i ∈ u, k i j,fun j => ∑ i ∈ u, v i j),
      rankCol d,(∑ t ∈ u, k t a * v t a) • rankCol d⟩
  else ⟨⟨0,0⟩,⟨0,0⟩,0,0⟩
/-- A single INT4 code per entry with a per-array scale. -/
theorem codeOne (s : ℝ) : Encoded 1 (s • rankCol d) :=
  ⟨s,fun _ _ => ⟨⟨1,by decide⟩,by simp [rankCol]⟩⟩
/-- Exact uncentered cross moment in the witness. -/
theorem rank_cross (k v : Stream d) (a : Fin d)
    (h : ∀ t i, k t i = k t a ∧ v t i = k t a) (u : Cell) (hu : u.Nonempty) :
    let f := pack k v a u
    (momentMat u k v)ᵀ = f.uv.2 * f.uv.1ᵀ := by
  ext i j
  simp only [pack,dite_eq_left hu,momentMat,Matrix.transpose_apply, Matrix.of_apply,
    Matrix.mul_apply, Fin.sum_univ_one,Matrix.smul_apply, smul_eq_mul, rankCol, mul_one]
  exact sum_congr rfl fun t _ => congrArg₂ (· * ·) (h t j).1 ((h t i).2.trans (h t a).2.symm)
/-- Valid even for unbounded queries. -/
theorem packedValid (c : Cover G (range T) m) (k v : Stream d) (a : Fin d)
    (h : ∀ t i, k t i = k t a ∧ v t i = k t a) (Q : ℝ) :
    StoreValid (.tree 1 G (pack k v a)) k v T retrieval 0 0 m 1 1 0 Q := by
  refine ⟨rfl,rfl,by decide,c.size.symm ▸ c,c.size.le,fun u hu => ?_⟩
  have b := c.live u hu
  refine ⟨b,0,?_,?_,?_,?_,?_,?_⟩
  · simp only [pack,dite_eq_left b]
  · simp only [pack,dite_eq_left b]
  · simp only [pack,dite_eq_left b]
  · simpa [pack,b] using (codeOne (d := d) 1)
  · simp only [pack,dite_eq_left b]; exact codeOne _
  · rw [rank_cross k v a h u b]; simp
/-- The exact factors recover the affine readout for every query. -/
theorem packedRead (c : Cover G (range T) m) (k v : Stream d) (a : Fin d)
    (h : ∀ t i, k t i = k t a ∧ v t i = k t a) (q : Vec d) (j : Fin d) :
    evalBankStore (.tree 1 G (pack k v a)) q j =
    bridge G (tightLower q (keys k) 0) (tightWidth q (keys k) 0) q.ofLp k (fun i => v i j) := by
  simp only [evalBankStore,bridge,totalLane]
  congr 1 <;> refine sum_congr rfl fun u hu => ?_
  · rw [← rank_cross k v a h u (c.live u hu)]
    simp only [recordLane,pack,dite_eq_left (c.live u hu),tightWidth,tightLower,tightUpper]
    rfl
  · simp [recordLane,pack,c.live u hu,tightWidth,tightLower,tightUpper,AdaptiveRetrieval.lower,remoteLane,moment]
/-- Committed coordinates and tentative projections are supplied separately. -/
def spliceKV (T : ℕ) (k k' : Stream d) : Stream d := fun i => if i < T then k i else k' i
/-- A record on the committed frontier can be read from the old store unchanged. -/
theorem packStable (c : Cover G (range T) m) (k v x y : Stream d) (a : Fin d)
    (u : Cell) (hu : u ∈ G) :
    pack (spliceKV T k x) (spliceKV T v y) a u = pack k v a u := by
  have h := c.live u hu
  have e (i) (hi : i ∈ u) : i < T := mem_range.mp (c.inside u hu hi)
  simp only [pack,dite_eq_left h,boxOn,ballOn,Record.mk.injEq,Box.mk.injEq,Ball.mk.injEq,Prod.mk.injEq]
  refine ⟨⟨funext fun j => ?_,funext fun j => ?_⟩,⟨trivial,?_⟩,
    ⟨funext fun j => ?_,funext fun j => ?_⟩,trivial,?_⟩
  · exact inf'_congr h rfl fun i hi => by simp [keys,spliceKV,e i hi]
  · exact sup'_congr h rfl fun i hi => by simp [keys,spliceKV,e i hi]
  · exact sup'_congr h rfl fun i hi => by simp [keys,spliceKV,e i hi]
  · exact sum_congr rfl fun i hi => by simp [spliceKV,e i hi]
  · exact sum_congr rfl fun i hi => by simp [spliceKV,e i hi]
  · exact congrArg (· • rankCol d) (sum_congr rfl fun i hi => by simp [spliceKV,e i hi])
/-- The prefill frontier before any speculative appends. -/
theorem prefillCover (T : ℕ) : Cover (wholeGroups 0 T) (range T) (wholeCost T) := by
  simpa using wholeGroups_cover 0 T
/-- Each remote cell carries its payload. Raw K/V pairs are addressed only on exactRows. -/
structure MixedBank (d : ℕ) where
  /-- Rank common to this bank. -/
  rank : ℕ
  /-- Cell IDs paired with the stored records. -/
  remote : Finset (Cell × Record d rank)
  /-- Raw K/V positions. -/
  exactRows : Cell
  /-- Raw row access. -/
  rows : ℕ → RVec d × RVec d
/-- Tag each record with its unique cell ID. -/
def tagRecord {r : ℕ} (f : Cell → Record d r) : Cell ↪ Cell × Record d r :=
  ⟨fun u => (u,f u),fun _ _ h => congrArg Prod.fst h⟩
/-- Project the query into rank space before contracting the value factor. -/
def factorLane {r : ℕ} (a : Record d r) (q : Vec d) (j : Fin d) :=
  let l := AdaptiveRetrieval.lower q a.box a.ball
  remoteLane (contract a.uv.1ᵀ q).ofLp l (AdaptiveRetrieval.upper q a.box a.ball-l)
    (a.sums.2 j) (a.uv.2 j)
/-- Actual shared denominator of the physical read. -/
def mixedZ (s : MixedBank d) (q : Vec d) :=
  (∑ p ∈ s.remote, recordLane p.2 q p.1.card p.2.sums.1) + exactLane s.exactRows s.rows q (fun _ => 1)
/-- Coefficient of the cross moment in a stored record. -/
def remoteSlope {r : ℕ} (a : Record d r) (q : Vec d) :=
  let l := AdaptiveRetrieval.lower q a.box a.ball
  let D := AdaptiveRetrieval.upper q a.box a.ball-l
  exp (l - DenseAttentionBridge.gap D / 2) * DenseAttentionBridge.slope D
/-- Charge each cell's Frobenius cap at its actual slope before normalization. -/
def remoteFactorCharge (s : MixedBank d) (q : Vec d) (E : Cell → ℝ) :=
  (∑ p ∈ s.remote, |remoteSlope p.2 q| * E p.1) * ‖q‖ / mixedZ s q
/-- A single denominator normalizes both disjoint contributions. -/
def evalMixedBank (s : MixedBank d) (q : Vec d) : RVec d := fun j =>
  ((∑ p ∈ s.remote, factorLane p.2 q j) + exactLane s.exactRows s.rows q (· j)) /
  mixedZ s q
/-- One packed read per remote cell, one BF16 pair per raw row. -/
def mixedReadBytes (L : NodeLayout) (s : MixedBank d) :=
  s.remote.card * nodeRecordBytes L + s.exactRows.card * (4*d)
/-- Exact support and query-independent residual caps for the charged format. -/
def MixedValid (s : MixedBank d) (k v : Stream d) (T m : ℕ) (L : NodeLayout) (E : Cell → ℝ) :=
  L = layout d s.rank L.factorHalfBytes ∧ 0 < L.factorHalfBytes ∧
  s.exactRows = exactIndices T m ∧ (∀ i ∈ s.exactRows, s.rows i = (k i,v i)) ∧
  ∃ f, s.remote = (remoteCut T).map (tagRecord f) ∧
    ∀ u ∈ remoteCut T, RecordValid (f u) k v u L.factorHalfBytes (E u) ∧ (f u).ball.c = 0
/-- Only the mixed view enters the read. The tree stays at its committed length. -/
def frozenBank (T m : ℕ) (k v : Stream d) (a : Fin d) : DyadicState d × MixedBank d :=
  (runTree k v T,⟨1,(remoteCut T).map (tagRecord (pack k v a)),exactIndices T m,fun i => (k i,v i)⟩)
/-- Every frozen read has valid factors at its actual Frobenius residual. -/
theorem mixedValid (k v : Stream d) (a : Fin d) (T m : ℕ) (E : Cell → ℝ)
    (e : ∀ u ∈ remoteCut T, let f := pack k v a u
      residual (momentMat u k v)ᵀ f.uv.2 f.uv.1 ≤ E u) :
    MixedValid (frozenBank T m k v a).2 k v T m (layout d 1 1) E := by
  refine ⟨rfl,Nat.zero_lt_one,rfl,fun _ _ => rfl,pack k v a,rfl,fun u hu => ?_⟩
  have b := card_pos.mp (Nat.zero_lt_of_lt (remoteWide hu))
  refine ⟨⟨b,0,?_,?_,?_,?_,?_,e u hu⟩,?_⟩
  all_goals simp only [pack,dite_eq_left b]
  · simpa [frozenBank,layout] using (codeOne (d := d) 1)
  · exact codeOne _
  · rfl
/-- At 32K the same execution costs 25 records and 272+m raw pairs per bank. -/
theorem mixedPrice (k v : Stream d) (a : Fin d) (m : ℕ) (L : NodeLayout) :
    mixedReadBytes L (frozenBank 32768 m k v a).2 = 25*nodeRecordBytes L + (272+m)*(4*d) := by
  simp only [mixedReadBytes,frozenBank,card_map,cutSize,exactSize,show 32768-16*pages 32768 = 272 by decide]
/-- One head slice of the concatenated queries or the four stored KV heads. -/
def qwenSlice (a : ℕ) (x : RVec d) : RVec 128 := fun i =>
  if h : 128*a+i.val < d then x ⟨_,h⟩ else 0
/-- Seven queries share each KV head. Two retrieval banks, one four-coordinate
running state and one local window replace the hub read. -/
def qwenRead (kv : Stream d × Stream d) (q : RVec d) (m : ℕ) : RVec d := fun i =>
  let a := i.val / 128
  let b := a / 7
  let k := qwenSlice b ∘ kv.1
  let v := qwenSlice b ∘ kv.2
  let x := WithLp.toLp 2 (qwenSlice a q)
  let I := Ico 32496 (32768+m)
  let rows := fun t => (k t,v t)
  let P : Rect 4 128 := Matrix.of fun r j => if r.val = j.val then 1 else 0
  let y := if b < 2 then evalMixedBank (frozenBank 32768 m k v 0).2 x else
    evalBankStore (if b = 2 then .running 4 P (smooth (lin P ∘ k) v 32496) 0 I rows
      else .window I rows) x
  y ⟨i.val % 128,Nat.mod_lt _ (by decide)⟩
/-- A single layer reads each bank once, pooling verification at the longest suffix. -/
def qwenLayer (m : ℕ) :=
  2*(25*nodeRecordBytes (layout 128 1 1)) + 4*(272+m)*512 + 4*smoothSlots 4 128
/-- Both retrieval payloads use their actual rank-one INT4 format. -/
theorem qwenLayerPrice (k v z w : Stream 128) (m : ℕ) :
    qwenLayer m = mixedReadBytes (layout 128 1 1) (frozenBank 32768 m k v 0).2 +
      mixedReadBytes (layout 128 1 1) (frozenBank 32768 m z w 0).2 +
      2*(Ico 32496 (32768+m)).card*512 + 4*smoothSlots 4 128 := by
  rw [mixedPrice,mixedPrice,Nat.card_Ico,qwenLayer]
  omega
/-- The union of the five raw supports equals the support at the longest suffix. -/
theorem qwenPool :
    (univ.biUnion fun m : Fin 5 => exactIndices 32768 m.val) = exactIndices 32768 4 ∧
    (univ.biUnion fun m : Fin 5 => Ico 32496 (32768+m.val)) = Ico 32496 32772 := by
  constructor <;> ext i <;> simp only [mem_biUnion,mem_univ,true_and,exactIndices,mem_union,mem_Ico,mem_range]
  all_goals
    constructor
    · rintro ⟨m,h⟩; omega
    · intro h; exact ⟨4,h⟩
/-- Replace the aligned KV term only under equality to every deployed branch.
The four serial drafts are charged in aggregate without rounding. -/
structure Qwen25Scan {H : HubSpec} (M : HubModel H) (j Ad Av : ℕ) : Prop where
  /-- Physical layer, head, routing and dense-comparator geometry. -/
  shape : H.d = 28*128 ∧ H.vocab = 152064 ∧ nt H = 28 ∧ H.banks = 28 ∧
    nt {H with ops := H.ops.take j} = 7 ∧ H.banks*4*32768*2*128*2 = denseKV qwen257b
  /-- No unsplit full-attention operators. -/
  sparse : fullReads H = 0
  /-- Exact agreement on actual caches and projections throughout the block. -/
  reads : ∀ i b R, M.net.stages i = .readKV b R → ∀ c s x m, m ≤ 4 →
    let kv := cache M.net c s b
    readMap R kv (32767+m) x = lin R.out (qwenRead kv (lin R.query x) m)
  /-- All verifier prefixes run on one common block trace with one cache per stage. -/
  block : ∀ c (w : Fin 4 → Fin H.vocab) (i : Fin 5),
    verifyAt M.net c 32767 i.val (fun j => w ⟨j.val,by omega⟩) =
      semantics M.net (extendCtx c 32767 4 w) (32767+i.val)
  /-- Same active weight scan as the dense comparator. -/
  weight : (ledger H).activeWeightBytes = activeWeightBytes qwen257b
  /-- Four draft scans including every raw pair. -/
  draft : 4*Ad = nt {H with ops := H.ops.take j} * (qwenLayer 0+qwenLayer 1+qwenLayer 2+qwenLayer 3)
  /-- One pooled pass over the union of the five nested frontiers. -/
  verify : Av = H.banks*qwenLayer 4
  /-- Single-expert stages, no recurrence, auxiliary heads, links or tables. -/
  dense : (∀ x ∈ H.ops, match x with | .feature b => b.experts = 1 | .delta .. => False | .readKV _ => True) ∧
    H.tables = [] ∧ H.rails = 1 ∧ H.draft = 0 ∧ H.tied = false ∧ H.tails = []
/-- A five-position pass adds exactly four untied rows and no recurrent state. -/
theorem Qwen25Scan.batch {H : HubSpec} {M : HubModel H} {j Ad Av : ℕ} (g : Qwen25Scan M j Ad Av) :
    let B := (deriveLedger H {l4AlignedPolicy H with batchSize := 5} l4Profile).activeWeightBytes
    state H = 0 ∧ (∀ q h, (deriveLedger H q h).recurrentStateBytes = 0) ∧
    B = (ledger H).activeWeightBytes + 4*H.d*2 ∧ B = 14141274112 := by
  intro B
  suffices h : state H = 0 ∧ B = (ledger H).activeWeightBytes + 4*H.d*2 from
    ⟨h.1,fun _ _ => by simp [deriveLedger,h.1],h.2,by rw [h.2,g.weight,g.shape.1]; decide⟩
  obtain ⟨ho,ht,_,_,hu,hl⟩ := g.dense
  simp [B,state,ledger,deriveLedger,activeParams,untiedEmbedReadParams,residentTableReadParams,projections,
    draftActiveParams,ht,hu,hl,g.shape.2.1,l4AlignedPolicy,tally]
  generalize H.ops = xs at ho ⊢
  induction xs with
  | nil => simp; omega
  | cons x xs ih =>
    obtain ⟨hx,t⟩ := List.forall_mem_cons.mp ho; specialize ih t
    cases x <;> simp at hx ⊢ <;> try omega
    rename_i b; rw [show min b.experts (5*b.live) = min b.experts b.live by omega]; omega
/-- Four drafts, one pooled five-position scan, five BF16 GQA writes and state I/O. -/
def groundedCycleFull (H : HubSpec) (j Ad Av : ℕ) := 4*(prefixActiveBytes H (l4AlignedPolicy H) j + Ad) +
  ((deriveLedger H {l4AlignedPolicy H with batchSize := 5} l4Profile).activeWeightBytes + Av) +
  5*(28*4*512) + 2*(ledger H).recurrentStateBytes
/-- The certified physical reads fit both caps and bound the entire cycle. -/
theorem qwenCycle {H : HubSpec} {M : HubModel H} {j Ad Av B : ℕ}
    (g : Qwen25Scan M j Ad Av) (d : prefixActiveBytes H (l4AlignedPolicy H) j ≤ B) :
    let C := groundedCycleFull H j Ad Av
    Ad ≤ consistentAttentionBytes int4 276 ∧ Av ≤ consistentAttentionBytes int4 276 ∧
    groundedCycle H (l4AlignedPolicy H) l4Profile j 4 Ad Av ≤ C ∧
    0 < C ∧ C ≤ 4*(B+26050080)+(14141245440+26050080) := by
  have a := g.draft; have b := g.verify; rw [g.shape.2.2.2.2.1] at a
  norm_num [g.shape.2.2.2.1,qwenLayer,nodeRecordBytes,layout,smoothSlots] at a b
  unfold groundedCycleFull groundedCycle
  rw [g.batch.2.2.2,g.batch.2.1 _ _,g.weight,show activeWeightBytes qwen257b = 14141245440 by decide,
    show consistentAttentionBytes int4 276 = 26050080 by decide]
  omega
/-- Conditional physical rates for a matching seven-read prefix with the entire head. -/
theorem qwen25_7bFullHeadTraffic {H : HubSpec} (M : HubModel H) (c : Context H.vocab)
    (j Ad Av : ℕ) (geo : Qwen25Scan M j Ad Av)
    (draft : H.head = H.vocab ∧ H.tied = false ∧ prefixActiveBytes H (l4AlignedPolicy H) j = fullHeadDraftBytes)
    (kl : SelfPrefixKL M.net c 32767 j 4) :
    let C : ℝ := groundedCycleFull H j Ad Av
    let E := selfSeqEmitted M.net c 32767 j 4
    C ≤ 31682768544 ∧ C/E < 7737000000 ∧
    207/100 < E*((ledger H).activeWeightBytes+denseKV qwen257b : ℝ)/C ∧ 3877/100 < 300000000000*E/C := by
  intro C E; have e : 40951/10000 ≤ E := selfFourEmitted _ _ _ _ (by rw [geo.shape.2.1]; decide) kl
  obtain ⟨u,v⟩ : 0 < C ∧ C ≤ 31682768544 := by unfold C; exact_mod_cast (qwenCycle geo draft.2.2.le).2.2.2
  rw [geo.weight,show activeWeightBytes qwen257b = 14141245440 by decide,
    show denseKV qwen257b = 1879048192 by decide,div_lt_iff₀ (by linarith : 0 < E),lt_div_iff₀ u,lt_div_iff₀ u]
  push_cast; exact ⟨v,by linarith,by linarith,by linarith⟩
/-- A smaller prefix must meet the quarter cap under the same policy. -/
theorem qwen25_7bQuarterTraffic {H : HubSpec} (M : HubModel H) (c : Context H.vocab)
    (j Ad Av : ℕ) (geo : Qwen25Scan M j Ad Av) (draft : prefixActiveBytes H (l4AlignedPolicy H) j ≤ 3535311360)
    (kl : SelfPrefixKL M.net c 32767 j 4) :
    let C : ℝ := groundedCycleFull H j Ad Av
    let E := selfSeqEmitted M.net c 32767 j 4
    C ≤ 28412741280 ∧ C/E < 7000000000 ∧
    230/100 < E*((ledger H).activeWeightBytes+denseKV qwen257b : ℝ)/C ∧ 432/10 < 300000000000*E/C := by
  intro C E; have e : 40951/10000 ≤ E := selfFourEmitted _ _ _ _ (by rw [geo.shape.2.1]; decide) kl
  obtain ⟨u,v⟩ : 0 < C ∧ C ≤ 28412741280 := by unfold C; exact_mod_cast (qwenCycle geo draft).2.2.2
  rw [geo.weight,show activeWeightBytes qwen257b = 14141245440 by decide,
    show denseKV qwen257b = 1879048192 by decide,div_lt_iff₀ (by linarith : 0 < E),lt_div_iff₀ u,lt_div_iff₀ u]
  push_cast; exact ⟨v,by linarith,by linarith,by linarith⟩
/-- Raw rows reproduce singleton affine moments for arbitrary key and value streams. -/
theorem rawMoments (I : Cell) (k v : Stream d) (q : Vec d) (w : RVec d → ℝ) :
    exactLane I (fun i => (k i,v i)) q w =
      totalLane (atoms I) (tightLower q (keys k) 0) (tightWidth q (keys k) 0) q.ofLp k (w ∘ v) := by
  unfold totalLane atoms
  rw [sum_image (by simp [Set.InjOn])]
  refine sum_congr rfl fun i _ => ?_
  have b := tightBounds (atoms_cover I) q (keys k) 0
  have h := b {i} (mem_image_of_mem _ ‹i ∈ I›) i (mem_singleton_self i)
  rw [singletonWidth,add_zero] at h
  have e : tightLower q (keys k) 0 {i} = dot q.ofLp (k i) := by
    simpa [keys,dot,EuclideanSpace.inner_eq_star_dotProduct,dotProduct,mul_comm] using le_antisymm h.1 h.2
  simp [singletonWidth,e,momentEq, fitted,DenseAttentionBridge.gap,DenseAttentionBridge.slope]
/-- Exact raw lanes cancel. Factor errors add as vectors before the common division. -/
theorem mixedReadResidual {s : MixedBank d} {k v : Stream d} {E : Cell → ℝ}
    (h : MixedValid s k v T m L E) (ht : 0 < T+m) (q : Vec d) :
    0 < mixedZ s q ∧
    ‖WithLp.toLp 2 (evalMixedBank s q) -
      readout (frozenScores (wholeGroups 0 T) T m q (keys k)) (fun i => keys v i)‖ ≤ remoteFactorCharge s q E := by
  obtain ⟨_,_,hi,hr,f,hf,hv⟩ := h
  let l := tightLower q (keys k) 0
  let D := tightWidth q (keys k) 0
  let F := frozenCover (wholeGroups 0 T) T m
  have raw (w : RVec d → ℝ) : exactLane s.exactRows s.rows q w =
      totalLane (atoms (exactIndices T m)) l D q.ofLp k (w ∘ v) := by
    rw [← hi,← rawMoments]
    exact sum_congr rfl fun i h => by rw [hr i h]
  have data (u) (hu : u ∈ remoteCut T) :
      recordLane (f u) q = remoteLane q.ofLp (l u) (D u) ∧
      (f u).sums = (fun j => ∑ i ∈ u, k i j,fun j => ∑ i ∈ u, v i j) := by
    obtain ⟨⟨b,z,x,y,w,_⟩,e⟩ := hv u hu
    have ez : z = 0 := by rw [y] at e; exact e
    exact ⟨by simp only [recordLane,x,y,ez,l,D,tightWidth,tightLower,tightUpper,dite_eq_left b]; rfl,w⟩
  have den : mixedZ s q = totalLane F l D q.ofLp k (fun _ => 1) := by
    simp only [mixedZ,hf,sum_map,raw,F,frozenSplit,totalLane,sum_union (remoteDisjoint T m),Function.comp_def]
    refine congrArg (· + _) (sum_congr rfl fun u hu => ?_)
    change recordLane (f u) q u.card (f u).sums.1 = _
    simp [(data u hu).1,(data u hu).2,remoteLane,moment]
  have pos : 0 < mixedZ s q := den.symm ▸ (frozenRowData (prefillCover T) ht q (keys k) 0).1
  let δ := fun u => contract (momentMat u k v)ᵀ q - contract (f u).uv.2 (contract (f u).uv.1ᵀ q)
  let B := fun u => remoteSlope (f u) q • δ u
  refine ⟨pos,?_⟩
  rw [norm_sub_rev]
  have eq : readout (frozenScores (wholeGroups 0 T) T m q (keys k)) (fun i => keys v i) -
      WithLp.toLp 2 (evalMixedBank s q) = (mixedZ s q)⁻¹ • ∑ u ∈ remoteCut T, B u := by
    ext j
    have lane := (frozenRowLaw (prefillCover T) ht q (keys k) (fun i => v i j)).2
    change totalLane F l D q.ofLp k (fun i => v i j) / totalLane F l D q.ofLp k (fun _ => 1) = _ at lane
    have col : (readout (frozenScores (wholeGroups 0 T) T m q (keys k)) (fun i => keys v i)).ofLp j =
        totalLane F l D q.ofLp k (fun i => v i j) / mixedZ s q := by
      rw [den,lane]
      simp only [readout,WithLp.ofLp_sum,Finset.sum_apply,WithLp.ofLp_smul,Pi.smul_apply]
      rfl
    simp only [WithLp.ofLp_sub,Pi.sub_apply,col,WithLp.ofLp_smul,Pi.smul_apply,smul_eq_mul,
      WithLp.ofLp_sum,Finset.sum_apply,evalMixedBank,hf,sum_map,raw,F,frozenSplit,totalLane,
      sum_union (remoteDisjoint T m),Function.comp_def]
    rw [← sub_div,div_eq_inv_mul,add_sub_add_right_eq_sub,← sum_sub_distrib]
    refine congrArg (_ * ·) (sum_congr rfl fun u hu => ?_)
    obtain ⟨⟨b,z,x,y,w,_⟩,e⟩ := hv u hu
    have ez : z = 0 := by rw [y] at e; exact e
    have dotEq {r : ℕ} (A : Rect d r) (p : Vec r) : dot p.ofLp (A j) = contract A p j := by
      simp [contract,dot,mulVec,dotProduct,mul_comm]
    change _ - factorLane (f u) q j = _
    simp only [B,δ,PiLp.smul_apply,smul_eq_mul,PiLp.sub_apply,factorLane,remoteSlope,
      remoteLane,moment,w,x,y,ez,l,D,tightWidth,tightLower,tightUpper,dite_eq_left b,
      dotEq (f u).uv.2,← dotEq (momentMat u k v)ᵀ q]
    simp only [AdaptiveRetrieval.lower]
    rw [← mul_sub,add_sub_add_left_eq_sub,← mul_sub,← mul_assoc]
    rfl
  rw [eq,norm_smul,Real.norm_of_nonneg (inv_nonneg.mpr pos.le),remoteFactorCharge,div_eq_inv_mul,hf,sum_map,sum_mul]
  refine mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans (sum_le_sum fun u hu => ?_)) (inv_nonneg.mpr pos.le)
  obtain ⟨⟨_,_,_,_,_,_,_,a⟩,_⟩ := hv u hu
  simp only [B,norm_smul,Real.norm_eq_abs,mul_assoc]
  exact mul_le_mul_of_nonneg_left ((factor _ _ _ _).2.trans (mul_le_mul_of_nonneg_right a (norm_nonneg _)))
    (abs_nonneg _)
/-- Exact factors have no query-dependent surcharge. -/
@[simp] theorem remoteFactorZero (s : MixedBank d) (q : Vec d) : remoteFactorCharge s q 0 = 0 := by simp [remoteFactorCharge]
/-- Every zero-budget bank recovers each affine lane. -/
theorem mixedReadExact {s : MixedBank d} {k v : Stream d} (h : MixedValid s k v T m L 0)
    (ht : 0 < T+m) (q : Vec d) (j : Fin d) :
    evalMixedBank s q j = readout (frozenScores (wholeGroups 0 T) T m q (keys k)) (fun i => v i j) := by
  have a := (mixedReadResidual h ht q).2
  rw [remoteFactorZero] at a
  have b := congrArg (fun x : Vec d => x j) (sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm a (norm_nonneg _))))
  simpa only [readout,WithLp.ofLp_sum,Finset.sum_apply,WithLp.ofLp_smul,Pi.smul_apply] using! b
/-- Exact remote factors suffice. No rank condition is imposed on any raw row. -/
theorem mixedRead (k v : Stream d) (a : Fin d) (m : ℕ) (ht : 0 < T+m)
    (h : ∀ u ∈ remoteCut T, let f := pack k v a u
      (momentMat u k v)ᵀ = f.uv.2*f.uv.1ᵀ) (q : Vec d) (j : Fin d) :
    evalMixedBank (frozenBank T m k v a).2 q j =
      readout (frozenScores (wholeGroups 0 T) T m q (keys k)) (fun i => v i j) := by
  apply mixedReadExact (L := layout d 1 1) _ ht
  exact mixedValid k v a T m 0 fun u hu => by
    simp only [residual,show (momentMat u k v)ᵀ = _ from h u hu]
    simp
/-- Every query pays its own slope-weighted charge under the same factor caps. -/
def UniformReadResidual (k v : Stream d) (T : ℕ) (F : Cells) (s : MixedBank d) (E : Cell → ℝ) : Prop :=
  ∀ q : Vec d, ∀ M : ℝ, (∀ i : Fin T, ‖keys v i‖ ≤ M) →
    ‖WithLp.toLp 2 (evalMixedBank s q) - readout (scores (T := T) q (keys k))
      (fun i => keys v i)‖ ≤ 2*tightCharge T F q (keys k)*M + remoteFactorCharge s q E
/-- Compose the shared-denominator bound with the frozen row's mass displacement. -/
theorem uniformReadResidual {s : MixedBank d} {k v : Stream d} {E : Cell → ℝ}
    (h : MixedValid s k v T m L E) (ht : 0 < T+m) :
    UniformReadResidual k v (T+m) (frozenCover (wholeGroups 0 T) T m) s E := by
  intro q M hv
  rw [add_comm _ (remoteFactorCharge ..)]
  refine (norm_sub_le_norm_sub_add_norm_sub _ _ _).trans (add_le_add (mixedReadResidual h ht q).2 ?_)
  have b := route ht (scores q (keys k)) (frozenScores (wholeGroups 0 T) T m q (keys k))
    (fun i => keys v i) (fun i => keys v i) M 0 hv (by simp)
  rw [zero_add] at b
  exact b.trans (mul_le_mul_of_nonneg_right (by linarith [(frozenBudget (prefillCover T) ht q (keys k)).2.2.1])
    ((norm_nonneg _).trans (hv ⟨0,ht⟩)))
/-- Build one frozen view from a cell encoder and the exact fringe. -/
def mixedView {r : ℕ} (f : Stream d → Stream d → Cell → Record d r) (T m : ℕ)
    (k v : Stream d) : MixedBank d :=
  ⟨r,(remoteCut T).map (tagRecord (f k v)),exactIndices T m,fun i => (k i,v i)⟩
/-- The caller fixes caps before choosing the encoder. All spliced caches must meet them. -/
structure FrozenEncoder (M : Net d n g) (E : Cell → ℝ) where
  /-- Common physical format. -/
  fmt : NodeLayout
  /-- Per-bank encoding independent of the query. -/
  encode : Fin M.banks → Stream d → Stream d → Cell → Record d fmt.factorRank
  /-- Tentative rows never alter committed records. -/
  stable : ∀ b T k v x y, ∀ u ∈ remoteCut T,
    encode b (spliceKV T k x) (spliceKV T v y) u = encode b k v u
  /-- Validity for the very inputs used in each frozen branch. -/
  valid : ∀ b c u old s T m,
    let z := cache M c old b
    let w := cache M u s b
    let k := spliceKV T z.1 w.1
    let v := spliceKV T z.2 w.2
    MixedValid (mixedView (encode b) T m k v) k v T m fmt E
/-- The transformed model admits a zero-cap encoder on every bank. -/
def rankFrozenBank {H : HubSpec} (M : HubModel H) (a : Fin H.d) : FrozenEncoder (rankModel M).net 0 := by
  refine ⟨layout H.d 1 1,fun _ k v => pack k v a,fun _ T k v x y u hu =>
    packStable (prefillCover T) k v x y a u (mem_union_left _ (mem_union_right _ hu)),?_⟩
  intro b c u s r T m z w k v
  have h (t i) : k t i = k t a ∧ v t i = k t a := by
    unfold k v spliceKV
    split
    · exact rank_cache M c s b t i a
    · exact rank_cache M u r b t i a
  refine mixedValid k v a T m 0 fun u hu => ?_
  have r := rank_cross k v a h u (card_pos.mp (Nat.zero_lt_of_lt (remoteWide hu)))
  simp only [residual,show (momentMat u k v)ᵀ = _ from r]
  simp
variable {E : Cell → ℝ}
/-- Apply a read using the committed bank before t+1 and only the tentative suffix thereafter. -/
def frozenBranch (M : Net d n g) (a : FrozenEncoder M E) (c u : Context n) (t p : ℕ)
    (old s : Stream d) (op : ExecutableHub.Stage d M.banks) : RVec d :=
  match op with
  | .readKV b R =>
    let z := cache M c old b
    let w := cache M u s b
    let f := spliceKV (t+1)
    let store := mixedView (a.encode b) (t+1) (p-t) (f z.1 w.1) (f z.2 w.2)
    lin R.out (evalMixedBank store (WithLp.toLp 2 (lin R.query (s p))))
  | other => branch (cache M u s) s p (s p) other
/-- The upstream pooling, residual and table schedule with frozen attention dispatch. -/
def frozenAdvance (M : Net d n g) (a : FrozenEncoder M E) (c u : Context n) (t : ℕ) (i : Fin g)
    (s : ℕ → RailState M.rails d) (p : ℕ) : RailState M.rails d :=
  let base := evalRails M c i.val
  let op := M.stages i
  let y : RailState M.rails d :=
    if hr : 1 < M.rails then
      let P := M.links hr i
      let pool := fun (v : ℕ → RailState M.rails d) j => ∑ r, P.input r • v j r
      let z := frozenBranch M a c u t p (pool base) (pool s) op
      fun r => (∑ k, P.mix r k • s p k) + P.output r • z
    else fun r => s p r + frozenBranch M a c u t p (fun j => base j r) (fun j => s j r) op
  if tick (tag op) = 1 ∧ M.tables.isEmpty = false then
    fun r => y r + injection M.tables (tally tick (M.spec.ops.take i.val)) u p
  else y
/-- The anchor uses committed K/V. Earlier rail states are taken from prefill. -/
def frozenRails (M : Net d n g) (a : FrozenEncoder M E) (c u : Context n) (t : ℕ) :
    ℕ → ℕ → RailState M.rails d
  | 0 => fun p _ => M.embed.mat (u p)
  | i+1 => fun p =>
    if p < t then evalRails M c (i+1) p
    else if h : i < g then frozenAdvance M a c u t ⟨i,h⟩ (frozenRails M a c u t i) p
    else frozenRails M a c u t i p
/-- Declared target at a fixed block anchor, with one causal cut per generated prefix. -/
def frozenVerifierOf (M : Net d n g) (a : FrozenEncoder M E) (c : Context n) (t : ℕ) : PrefixKernel n :=
  fun j w => softmaxVec (lin M.head
    (frozenRails M a c (extendCtx c t j w) t g (t+j) M.primary) + M.bias)
/-- Normalization of the declared verifier. -/
theorem frozenProb (M : Net d n g) (a : FrozenEncoder M E) (c : Context n) (t : ℕ) (hn : 0 < n) :
    ∀ j w, OneShotQwen35.prob (frozenVerifierOf M a c t j w) :=
  fun _ _ => ⟨softmaxVec_pos hn _,sum_softmaxVec_eq_one hn _⟩
/-- At a fixed anchor every word has exactly its target probability. -/
theorem frozenLossless (M : Net d n g) (a : FrozenEncoder M E) (c : Context n) (t : ℕ) (hn : 0 < n)
    (draft : PrefixKernel n) (h : ∀ j w, ProbVec n (draft j w)) (K : ℕ) (w : Fin K → Fin n) :
    specJointLaw (frozenVerifierOf M a c t) draft K w = targetJointLaw (frozenVerifierOf M a c t) K w :=
  jointLaw _ _ (fun j u => by
    have z := frozenProb M a c t hn j u
    exact ⟨fun i => (z.1 i).le,z.2⟩) h K w
/-- Verification at any anchor includes exact suffix logits, both dense bounds,
deduplicated pool price and preservation of the fixed verifier. -/
def VerifyLaw (d : ℕ) : Prop :=
  PoolLaw d ∧
  (∀ {E : Cell → ℝ} {L : NodeLayout} {k v : Stream d} {T m} {s : MixedBank d},
    MixedValid s k v T m L E → 0 < T+m →
    UniformReadResidual k v (T+m) (frozenCover (wholeGroups 0 T) T m) s E) ∧
  (∀ {n g} {E : Cell → ℝ} (M : Net d n g) (a : FrozenEncoder M E) c t, 0 < n → ∀ D : PrefixKernel n,
    (∀ j w, ProbVec n (D j w)) → ∀ K w,
    specJointLaw (frozenVerifierOf M a c t) D K w = targetJointLaw (frozenVerifierOf M a c t) K w) ∧
  ∀ {T g K m : ℕ} {G : Cells} (c : Cover G (range T) g), 0 < T → m ≤ K → K < 16 →
    ∀ (q : Vec d) (k : ℕ → Vec d) (L : NodeLayout),
    let F := frozenCover G T m
    let R := groups firstNine 0 (T+m)
    let y := frozenScores G T m q k
    let U := physPool (fun _ : Fin (K+1) => G)
    Cover F (range (T+m)) F.card ∧ U = G ∧ nodeRecordBytes L*U.card = nodeRecordBytes L*g ∧
    (∀ i : Fin (T+m), {i.val} ∈ G ∨ T ≤ i.val →
      {i.val} ∈ F ∧ tightWidth q k 0 {i.val} = 0 ∧ y i = inner ℝ q (k i)) ∧
    (∀ w, RowLaw (frozenRow c m q k w)) ∧ Budget (scores q k) y (tightCharge (T+m) F q k) ∧
    (∑ i, |softmaxVec y i - softmaxVec (tightScores R q k) i|)/2 ≤
      tightCharge (T+m) F q k + tightCharge (T+m) R q k
/-- Proof for arbitrary query and value dimensions. -/
theorem verifyCert (d : ℕ) : VerifyLaw d := by
  refine ⟨poolCert d,fun h ht => uniformReadResidual h ht,fun M a c t hn => frozenLossless M a c t hn,?_⟩
  intro T g K m G c ht _ _ q k L
  have e := (frozenPool G K L c.size.le).1
  have b : 0 < T+m := by omega
  exact ⟨frozenCover_valid c m,e,by rw [e,c.size],frozenExact c q k,
    fun w => (frozenRowLaw c b q k w).1,frozenBudget c b q k,affineComparison c b q k⟩
/-- For the same frozen bank, each column error bound can also be lifted to a
uniform vector certificate. The radius here bounds all queries simultaneously. -/
def UniformRead (k v : Stream d) (T : ℕ) (F : Cells) (s : MixedBank d) : Prop :=
  ∀ q : Vec d, ∀ M : ℝ, (∀ i : Fin T, ‖keys v i‖ ≤ M) →
    ‖WithLp.toLp 2 (evalMixedBank s q) - readout (scores (T := T) q (keys k))
      (fun i => keys v i)‖ ≤ 2*tightCharge T F q (keys k)*M
/-- Lift the actual normalized lane identities using the perturbed row mass. -/
theorem uniformRead (c : Cover G (range T) g) (ht : 0 < T) (k v : Stream d) (s : MixedBank d)
    (e : ∀ q j, evalMixedBank s q j =
      readout (tightScores (T := T) G q (keys k)) (fun i => v i j)) : UniformRead k v T G s := by
  intro q M h
  let x : RVec T := scores q (keys k)
  let y : RVec T := tightScores G q (keys k)
  let w := fun i : Fin T => keys v i
  have a : WithLp.toLp 2 (evalMixedBank s q) = readout y w := by
    ext j
    change evalMixedBank s q j = _
    rw [e]
    simp only [readout,WithLp.ofLp_sum,Finset.sum_apply,WithLp.ofLp_smul,Pi.smul_apply]
    rfl
  rw [a]
  have b := route ht x y w w M 0 h (by simp)
  rw [zero_add] at b
  exact b.trans (mul_le_mul_of_nonneg_right (by linarith [(tightBudget c ht q (keys k)).2.2.1])
    ((norm_nonneg _).trans (h ⟨0,ht⟩)))
/-- Repeat each deployed cell's mean-key score over its tokens. -/
def coarseScore (R : Cells) (q : Vec d) (k : Stream d) (i : ℕ) :=
  ∑ u ∈ R, if i ∈ u then dot q.ofLp (meanCell k u) else 0
private theorem coarsePoint (c : Cover G (range T) g) (q : Vec d) (k : Stream d)
    (u : Cell) (hu : u ∈ G) (i : ℕ) (hi : i ∈ u) :
    coarseScore G q k i = dot q.ofLp (meanCell k u) := by
  rw [coarseScore,sum_eq_single_of_mem u hu,ite_eq_left hi]
  exact fun v hv ne => ite_eq_right fun hj => ne (c.unique v hv u hu i hj hi)
/-- Repeated scores cancel the value deviations from each cell mean exactly. -/
theorem coarseReadout (c : Cover G (range T) g) (q : Vec d) (k y : Stream d) :
    WithLp.toLp 2 (coarse G q.ofLp k y) =
      readout (fun i : Fin T => coarseScore G q k i) (fun i => keys y i) := by
  let f := coarseScore G q k
  have z : (∑ i : Fin T, exp (f i)) = ∑ u ∈ G, massCell q.ofLp k u := by
    rw [Fin.sum_univ_eq_sum_range (fun i => exp (f i)),← sumCells c]
    refine sum_congr rfl fun u hu => ?_
    rw [massCell,← nsmul_eq_mul,← sum_const]
    exact sum_congr rfl fun i hi => congrArg exp (coarsePoint c q k u hu i hi)
  ext j
  simp only [readout,WithLp.ofLp_sum,WithLp.ofLp_smul,Finset.sum_apply,Pi.smul_apply,
    smul_eq_mul,softmaxVec,keys,coarse,probCell,meanCell]
  rw [z,Fin.sum_univ_eq_sum_range (fun i => exp (f i) / (∑ u ∈ G, massCell q.ofLp k u) * y i j),← sumCells c]
  refine sum_congr rfl fun u hu => ?_
  have p : (u.card : ℝ) ≠ 0 := (Nat.cast_pos.mpr (card_pos.mpr (c.live u hu))).ne'
  rw [massCell,mul_div_assoc,mul_comm (u.card : ℝ),mul_assoc,mul_inv_cancel_left₀ p,mul_sum]
  exact sum_congr rfl fun i hi => by rw [show f i = _ from coarsePoint c q k u hu i hi]
/-- Charge the mean-score displacement against both endpoint masses. -/
def coarseCharge (T : ℕ) (R : Cells) (q : Vec d) (k : Stream d) :=
  weighted R (fun u => max (cellMass (T := T) (scores q (keys k)) u)
    (cellMass (fun i : Fin T => coarseScore R q k i) u)) (tightWidth q (keys k) 0)
/-- Dense comparison for the deployed grouped operator. -/
theorem coarseDense (c : Cover G (range T) g) (ht : 0 < T) (q : Vec d) (k y : Stream d)
    {M : ℝ} (h : ∀ i : Fin T, ‖keys y i‖ ≤ M) :
    ‖WithLp.toLp 2 (coarse G q.ofLp k y) - readout (scores (T := T) q (keys k))
      (fun i => keys y i)‖ ≤ 2*coarseCharge T G q k*M := by
  let x : RVec T := scores q (keys k)
  let z : RVec T := fun i => coarseScore G q k i
  have b : Budget x z (coarseCharge T G q k) := by
    refine massWeighted c ht x z _ _ ?_ (fun _ _ => ⟨le_max_left _ _,le_max_right _ _⟩)
    intro u hu i hi
    have e : dot q.ofLp (meanCell k u) = meanLogit (fun j => inner ℝ q (keys k j)) u := by
      rw [← mean_inner_eq_meanLogit]
      simp [keys,meanCell,dot,EuclideanSpace.inner_eq_star_dotProduct,dotProduct,mul_comm]
    have a := tightBounds c q (keys k) 0 u hu
    obtain ⟨l,l',r',r⟩ := meanBounds _ u (c.live u hu) _ _ a
    unfold z x scores
    rw [coarsePoint c q k u hu i hi,e]
    exact abs_le.mpr ⟨by linarith [(a i hi).2],by linarith [(a i hi).1]⟩
  rw [coarseReadout c]
  have t := route ht x z _ (fun i => keys y i) M 0 h (by simp)
  rw [zero_add] at t
  exact t.trans (mul_le_mul_of_nonneg_right (by linarith [b.2.2.1]) ((norm_nonneg _).trans (h ⟨0,ht⟩)))
/-- Compare a physical frozen read with any recomputed grouped frontier. -/
theorem frozenComparison {R : Cells} {r : ℕ} (c : Cover R (range (T+m)) r) (ht : 0 < T+m)
    (s : MixedBank d) (q : Vec d) (k y : Stream d) {M : ℝ} (h : ∀ i : Fin (T+m), ‖keys y i‖ ≤ M)
    (hf : MixedValid s k y T m L E) :
    ‖WithLp.toLp 2 (evalMixedBank s q) - WithLp.toLp 2 (coarse R q.ofLp k y)‖ ≤
      2*tightCharge (T+m) (frozenCover (wholeGroups 0 T) T m) q (keys k)*M + remoteFactorCharge s q E +
      2*coarseCharge (T+m) R q k*M :=
  (norm_sub_le_norm_sub_add_norm_sub _ _ _).trans
    (add_le_add (uniformReadResidual hf ht q M h) (by rw [norm_sub_rev]; exact coarseDense c ht q k y h))
/-- A common linear projection transports read error into logits and vocabulary TV. -/
theorem projectedBudget {v : ℕ} (hv : 0 < v) (W : Proj d v) {σ E : ℝ} (hs : 0 ≤ σ)
    (hW : Controls W σ) {x y : Vec d} (h : ‖x-y‖ ≤ E) :
    ‖W x - W y‖ ≤ σ*E ∧ Budget (W y).ofLp (W x).ofLp (σ*E) := by
  have b : ‖W x - W y‖ ≤ σ*E := by
    rw [← map_sub]
    exact (hW _).trans (mul_le_mul_of_nonneg_left h hs)
  have c : Cover {range v} (range v) 1 := ⟨by simp,by simp [hv.ne'],by simp,by simp,by simp⟩
  have a (z : RVec v) : cellMass z (range v) = 1 := by
    unfold cellMass
    rw [← Fin.sum_univ_eq_sum_range]
    simpa only [dite_eq_left (Fin.isLt _)] using sum_softmaxVec_eq_one hv z
  refine ⟨b,budgetOf c hv _ _ (fun _ => 1) (fun _ => σ*E) ?_ ?_ (by simp [weighted])⟩
  · intro _ _ i _
    simpa only [WithLp.ofLp_sub,Pi.sub_apply,Real.norm_eq_abs] using (PiLp.norm_apply_le (W x-W y) i).trans b
  · intro u hu
    rw [mem_singleton.mp hu,a,a]
    exact ⟨le_rfl,le_rfl⟩
/-- The singleton cover also gives a displacement budget specific to each vocabulary item. -/
def atomCharge (x y : RVec n) :=
  weighted (atoms (range n)) (fun u => max (cellMass x u) (cellMass y u))
    (fun u => ∑ i ∈ u, if h : i < n then |y ⟨i,h⟩ - x ⟨i,h⟩| else 0)
/-- Propagate the uniform frozen certificate to vocabulary TV. Use the better of
the unit-mass uniform bound and the per-token bound on the singleton cover. -/
theorem frozenVocabulary {R : Cells} {r v : ℕ} (c : Cover R (range (T+m)) r) (ht : 0 < T+m)
    (s : MixedBank d) (q : Vec d) (k y : Stream d) {M : ℝ} (h : ∀ i : Fin (T+m), ‖keys y i‖ ≤ M)
    (hf : MixedValid s k y T m L E) (hv : 0 < v) (W : Proj d v) {σ : ℝ} (hs : 0 ≤ σ) (hW : Controls W σ) :
    let a := (W (WithLp.toLp 2 (evalMixedBank s q))).ofLp
    let b := (W (WithLp.toLp 2 (coarse R q.ofLp k y))).ofLp
    let B := 2*tightCharge (T+m) (frozenCover (wholeGroups 0 T) T m) q (keys k)*M +
      remoteFactorCharge s q E + 2*coarseCharge (T+m) R q k*M
    (∑ i, |softmaxVec a i - softmaxVec b i|)/2 ≤ min (σ*B) (atomCharge b a) := by
  intro a b B
  have e := frozenComparison c ht s q k y h hf
  refine le_min (projectedBudget hv W hs hW e).2.2.2.1 ?_
  have p : Budget b a (atomCharge b a) := by
    refine massWeighted (atoms_cover _) hv b a _ _ ?_ (fun _ _ => ⟨le_max_left _ _,le_max_right _ _⟩)
    intro u hu i hi
    obtain ⟨j,_,rfl⟩ := mem_image.mp hu
    rw [← mem_singleton.mp hi]
    simp [i.isLt]
  exact p.2.2.1
/-- A single frozen read contract for the actual bank and its tentative extension. -/
def BankRun (k v x y : Stream d) (a : Fin d) (L : NodeLayout) (role : HeadRole) (T m : ℕ) : Prop :=
  let z := spliceKV T k x
  let w := spliceKV T v y
  let G := wholeGroups 0 T
  let F := frozenCover G T m
  let s := frozenBank T m z w a
  TreeValid z w s.1 ∧
  (pages T = pages (T+1) → runTree z w (T+1) = {s.1 with len := T+1}) ∧
  (∀ u ∈ G, pack z w a u = pack k v a u) ∧
  role = retrieval ∧ MixedValid s.2 z w T m L 0 ∧
  ReuseOn T G (keys k) ∧ SmoothOn T m z w ∧ UniformRead z w (T+m) F s.2 ∧
  ∀ q : Vec d, AsymOn (T+m) d F q (keys z) ∧
    Budget (scores q (keys z)) (frozenScores G T m q (keys z)) (tightCharge (T+m) F q (keys z)) ∧
    (∀ (M : ℝ), (∀ i : Fin (T+m), ‖keys w i‖ ≤ M) → ∀ {n}, 0 < n → ∀ (W : Proj d n) (σ : ℝ),
      0 ≤ σ → Controls W σ →
      let R := groups firstNine 0 (T+m)
      let a := (W (WithLp.toLp 2 (evalMixedBank s.2 q))).ofLp
      let b := (W (WithLp.toLp 2 (coarse R q.ofLp z w))).ofLp
      (∑ i, |softmaxVec a i - softmaxVec b i|)/2 ≤
        σ*(2*tightCharge (T+m) F q (keys z)*M + 2*coarseCharge (T+m) R q z*M)) ∧
    ∀ j, RowLaw (frozenRow (prefillCover T) m q (keys z) (fun i => w i j)) ∧
      evalMixedBank s.2 q j = readout (frozenScores G T m q (keys z)) (fun i => w i j)
/-- The actual committed and speculative cache streams satisfy the same rank invariant. -/
theorem bankRunCert {H : HubSpec} (M : HubModel H) (a : Fin H.d) (c u : Context H.vocab)
    (s r : Stream H.d) (b : Fin (rankModel M).net.banks) (ht : 0 < T) (m : ℕ) :
    let z := cache (rankModel M).net c s b
    let w := cache (rankModel M).net u r b
    BankRun z.1 z.2 w.1 w.2 a (layout H.d 1 1) retrieval T m := by
  intro z w
  let k := spliceKV T z.1 w.1
  let v := spliceKV T z.2 w.2
  have g := prefillCover T
  have f := frozenCover_valid g m
  have p : 0 < T+m := by omega
  have valid : MixedValid (frozenBank T m k v a).2 k v T m (layout H.d 1 1) 0 :=
    (rankFrozenBank M a).valid b c u s r T m
  have e := mixedReadExact valid p
  exact ⟨(runTree_valid k v T).1,idleRun k v T,packStable g _ _ _ _ a,
    rfl,valid,cachedReuseCert _ g ht _,smoothCert _ _ T m k v,uniformRead f p k v _ e,
    fun q => ⟨asymmetricReadoutCert _ f p q _,frozenBudget g p q _,
      fun _ hv _ hn W _ hs hw => by
        simpa only [remoteFactorZero,add_zero] using!
          (frozenVocabulary (EX01.2 _) p _ q k v hv valid hn W hs hw).trans (min_le_left _ _),fun j =>
      ⟨(frozenRowLaw g p q (keys k) (fun i => v i j)).1,
        e q j⟩⟩⟩
/-- Configuration of a deployment. Every derived price is computed by planLedger. -/
structure OptimizedPlan (H : HubSpec) where
  /-- Executable weights, stages and routing. -/
  model : HubModel H
  /-- Storage and read format. -/
  layout : NodeLayout
  /-- Positive precision. -/
  precision : 0 < layout.factorHalfBytes
  /-- Chosen physical roles. -/
  roles : Fin H.banks → HeadRole
  /-- Early exit. -/
  draftDepth : ℕ
  /-- Exit exists. -/
  depthOK : draftDepth ≤ H.ops.length
  /-- Q/K/V/O rank. -/
  projRank : ℕ
  /-- Smaller factor pair. -/
  rankOK : projRank*(2*H.d) < H.d*H.d
  /-- Coordinate for the shared scalar representation. -/
  axis : Fin H.d
  /-- Executed verifier with exact factors. -/
  encoder : FrozenEncoder model.net 0
/-- One aligned byte ledger. The projection-only counterfactual and the actual
replacement of both projections and query reads have separate entries. -/
structure PlanLedger where
  /-- Committed raw rows and persistent ten-group nodes. -/
  sharedKV : ℕ
  /-- Factor and enclosure sidecars. -/
  residentTree : ℕ
  /-- One record read. -/
  readRecord : ℕ
  /-- Original active scan. -/
  base : ℕ
  /-- Prefix scan including the head. -/
  draft : ℕ
  /-- Projection replacement alone. -/
  projected : ℕ
  /-- Joint decode reads including the exact fringe. -/
  traffic : ℕ
  /-- Joint analytical floor with original compute. -/
  ns : ℕ
  /-- Once per block across all physical retrieval banks. -/
  verifyPool : ℕ
  /-- Once per block including exact and tentative rows. -/
  verifyKV : ℕ
variable {H : HubSpec}
/-- Number of physical retrieval stores. -/
def stores (P : OptimizedPlan H) := (univ.filter fun i => P.roles i = retrieval).card
/-- Replace the upstream query term while retaining the other traffic. -/
def jointBytes (H : HubSpec) (r b record : ℕ) :=
  projTraffic H r - queryBytes H + b*(272*rowBytes (l4AlignedPolicy H) + 25*record)
/-- Layout accounting at 32K. The fixed verifier uses all retrieval banks, and
reuses the committed pool over the entire block. The tree reservation includes
both upstream summaries and the sidecar. -/
def planLedger (P : OptimizedPlan H) (K : ℕ) : PlanLedger :=
  let p := l4AlignedPolicy H
  let U := rowBytes p
  let b := stores P
  let B := nodeRecordBytes P.layout
  let A := jointBytes H P.projRank b B
  let V := b*(B*(physPool (fun _ : Fin (K+1) => remoteCut p.seqLen)).card)
  ⟨U*(H.banks*p.seqLen + b*p.dyadicNodeGroups*slotCount p.seqLen),
   b*crossSlots p.seqLen 16 0*B,B,(ledger H).activeWeightBytes,prefixActiveBytes H p P.draftDepth,
   projTraffic H P.projRank,A,floorNs l4Profile (ledger H).decodeOps A,V,V+H.banks*(272+K)*U⟩
/-- Real shared bank contents and the upstream cache saving. -/
def Sharing (M : HubModel H) : Prop :=
  H.banks < nt H →
    (∃ b, 1 < bankUseCount M.net b ∧ ∀ c s u, cache M.net c s b = cache M.net c u b) ∧
    (ledger H).kvCacheBytes < (deriveLedger (unshared H) (l4AlignedPolicy H) l4Profile).kvCacheBytes
/-- The model's actual proposal versus the plan's fixed verification kernel. -/
def SpecRun (P : OptimizedPlan H) (c : Context H.vocab) (t K : ℕ) : Prop :=
  let M := P.model.net
  let j := P.draftDepth
  let V := frozenVerifierOf M P.encoder c t
  let D := proposeAt M c t j
  let E := selfSeqEmitted M c t j K V
  (∀ k w, ProbVec H.vocab (D k w)) ∧
  (∀ w, specJointLaw V D K w = targetJointLaw V K w) ∧
  (0 < K → 1 < E ∧ ∃ a : ℝ, 0 < a ∧ a < 1 ∧ (∀ i < K, a ≤ condAt M c t j V i) ∧
    (1-a^(K+1))/(1-a) ≤ E) ∧
  (SelfPrefixKL M c t j K V → (1-(9/10)^(K+1))/(1-9/10) ≤ E)
/-- Positive survival does not depend on a legacy draft-head count. -/
theorem specRunCert (P : OptimizedPlan H) (c : Context H.vocab) (t K : ℕ) : SpecRun P c t K := by
  unfold SpecRun
  intro M j V D E
  have hn : 0 < H.vocab := by have := (dimensions P.model.ok).2.2.1; omega
  have hp := frozenProb M P.encoder c t hn
  have h : ∀ k w, ProbVec H.vocab (D k w) := by
    intro k w
    have z := selfDraftNormalized M (extendCtx c t k w) (t+k) j hn
    exact ⟨fun i => (z.1 i).le,z.2⟩
  exact ⟨h,frozenLossless M P.encoder c t hn D h K,fun hk =>
    ⟨nontrivialAt M c t j V hp hn hk,positiveRatio M c t j V hp hn hk⟩,
    geometricAt M c t j V hp hn⟩
/-- Exact prices and strict model-specific improvements for the selected layout. -/
def Charges (P : OptimizedPlan H) (K : ℕ) : Prop :=
  let p := l4AlignedPolicy H
  let D := ledger H
  let A := planLedger P K
  A.sharedKV = rowBytes p*(H.banks*p.seqLen + H.banks*p.dyadicNodeGroups*slotCount p.seqLen) ∧
  A.residentTree = H.banks*crossSlots p.seqLen 16 0*A.readRecord ∧
  A.readRecord = nodeRecordBytes P.layout ∧ A.base = D.activeWeightBytes ∧
  A.draft = prefixActiveBytes H p P.draftDepth ∧ A.draft ≤ A.base ∧
  A.verifyPool = H.banks*(A.readRecord*25) ∧
  A.verifyKV = A.verifyPool+H.banks*(272+K)*rowBytes p ∧
  (∀ k v : Stream H.d,
    A.verifyKV = H.banks*mixedReadBytes P.layout (frozenBank 32768 K k v P.axis).2 ∧
    A.traffic = A.projected-queryBytes H + H.banks*mixedReadBytes P.layout (frozenBank 32768 0 k v P.axis).2) ∧
  queryBytes H ≤ A.projected ∧ A.projected < D.decodeTrafficBytes ∧
  floorNs l4Profile D.decodeOps A.projected < D.rooflineNs ∧
  A.traffic ≤ A.projected ∧ A.ns < D.rooflineNs
/-- Actual bank indices are transported through the verified shape equality. -/
def roleAt (P : OptimizedPlan H) (b : Fin P.model.net.banks) :=
  P.roles (Fin.cast (congrArg HubSpec.banks P.model.shape) b)
/-- The execution, proposal, read semantics and prices are attached to this one model. -/
def PlanCertified (H : HubSpec) (P : OptimizedPlan H) : Prop :=
  let M := P.model.net
  let p := l4AlignedPolicy H
  Valid p l4Profile ∧ Aligned p H ∧ P.layout = layout H.d 1 1 ∧ P.projRank = 1 ∧
  P.encoder.fmt = P.layout ∧ (∀ b k v T m,
    mixedView (P.encoder.encode b) T m k v = (frozenBank T m k v P.axis).2) ∧
  (∀ b, P.roles b = retrieval) ∧
  (∀ b, (M.pool b).key = rankMat H.d ∧ (M.pool b).val = rankMat H.d) ∧
  (∀ i b R, M.stages i = .readKV b R → R.query = rankMat H.d ∧ R.out = rankMat H.d) ∧
  Sharing P.model ∧ selfDraftExtraParams M P.draftDepth p = 0 ∧
  (∀ K, K < 16 → Charges P K ∧ ∀ c t, SpecRun P c t K) ∧
  (∀ b c u s r T m, 0 < T → m < 16 →
    let z := cache M c s b
    let w := cache M u r b
    BankRun z.1 z.2 w.1 w.2 P.axis P.layout (roleAt P b) T m) ∧
  (∀ b, ((range 16).filter fun i => pages (260+16*b+i) = pages (260+16*b+i+1)) = range 15) ∧
  VerifyLaw H.d
/-- The family has enough stages and width. Its original query term pays for
both exact rows and factor records without saturating natural subtraction. -/
def fitsPlan (H : HubSpec) : Prop :=
  7 ≤ H.ops.length ∧ 1*(2*H.d) < H.d*H.d ∧ queryBytes H ≤ projTraffic H 1 ∧
  jointBytes H 1 H.banks (nodeRecordBytes (layout H.d 1 1)) ≤ projTraffic H 1
/-- Family checks use exact integer ledgers. -/
theorem fitsSeven (H : HubSpec) (h : H ∈ family) : fitsPlan H := by
  simp only [family,List.mem_cons,List.not_mem_nil,or_false] at h
  rcases h with rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> unfold fitsPlan <;> decide
/-- Construct the same rank-one deployment for any family model. -/
def familyPlan (M : HubModel H) (h : H ∈ family) : OptimizedPlan H :=
  ⟨rankModel M,layout H.d 1 1,Nat.zero_lt_one,fun _ => retrieval,7,(fitsSeven H h).1,1,
    (fitsSeven H h).2.1,⟨0,(dimensions M.ok).2.1⟩,rankFrozenBank M ⟨0,(dimensions M.ok).2.1⟩⟩
/-- All ledger fields refer to the actual banks of the constructed plan. -/
theorem chargeCert (M : HubModel H) (h : H ∈ family) (K : ℕ) : Charges (familyPlan M h) K := by
  have s : stores (familyPlan M h) = H.banks := by simp [stores,familyPlan]
  have e := (frozenPool _ K (familyPlan M h).layout cutSize.le).1
  obtain ⟨_,r,b,u⟩ := fitsSeven H h
  have w := sevenProjectionStrict H h 1 r
  have mono {x y : ℕ} (a : x ≤ y) :
      floorNs l4Profile (ledger H).decodeOps x ≤ floorNs l4Profile (ledger H).decodeOps y :=
    max_le_max le_rfl (Nat.div_le_div_right
      (Nat.sub_le_sub_right (Nat.add_le_add_right (Nat.mul_le_mul_left _ a) _) _))
  unfold Charges planLedger
  simp only [s,show (l4AlignedPolicy H).seqLen = 32768 by rfl,e,cutSize]
  refine ⟨trivial,trivial,trivial,trivial,trivial,prefixActiveBytes_le H _ _ _,trivial,trivial,
    fun k v => ?_,b,w.1,w.2,u,(mono u).trans_lt w.2⟩
  rw [mixedPrice,mixedPrice]
  simp only [jointBytes,rowBytes,l4AlignedPolicy]
  constructor <;> ring
/-- The actual program and its derived execution contract. -/
theorem familyPlanCertified (M : HubModel H) (h : H ∈ family) : PlanCertified H (familyPlan M h) := by
  have v := validAlignedL4 H h
  refine ⟨v.1,v.2,rfl,rfl,rfl,fun _ _ _ _ _ => rfl,fun _ => rfl,fun _ => ⟨rfl,rfl⟩,rank_read M,
    fun b => ?_,noExtra _ _ _,fun K _ => ⟨chargeCert M h K,fun c t => specRunCert _ c t K⟩,
    fun b c u s r T m ht _ => bankRunCert M _ c u s r b ht m,cadence16,verifyCert _⟩
  have z := bankLedger (rankModel M) b v.1
  exact ⟨z.1,z.2.1⟩
/-- A certified deployment and the reusable architecture-indexed laws. -/
def DecodeRegimeOptimized (H : HubSpec) : Prop :=
  Nonempty { P : OptimizedPlan H // PlanCertified H P } ∧ LowLaw H.d ∧
  SplitLaw H ∧
  (∀ P b : ℕ, 0 < P → ((range P).filter fun i => (P*b+i)/P = (P*b+i+1)/P) = range (P-1)) ∧
  (∀ b, ((range 16).filter fun i => pages (260+16*b+i) = pages (260+16*b+i+1)) = range 15) ∧
  (∀ (k y : Stream H.d) t, (pages t = pages (t+1) →
    runTree k y (t+1) = {runTree k y t with len := t+1}) ∧
    (runTree k y t).buildWrites ≤ 20*(t/16)) ∧
  CacheLaw H.d ∧ AsymLaw H.d ∧ SelfLaw H ∧ ProjectionLaw H.d ∧
  (∀ r, r*(2*H.d) < H.d*H.d →
    projTraffic H r < (ledger H).decodeTrafficBytes ∧
    floorNs l4Profile (ledger H).decodeOps (projTraffic H r) < (ledger H).rooflineNs) ∧
  SmoothLaw H.d ∧ VerifyLaw H.d ∧ ∀ M : HubModel H, Sharing M
/-- The upstream tail theorem is inherited once. -/
theorem sevenDecodeBridge :
    ∀ H ∈ family, Certified H ∧ Nonempty (HubModel H) ∧ TailTightened H ∧ DecodeRegimeOptimized H := by
  intro H h
  obtain ⟨c,⟨M⟩,t⟩ := sevenTailBridge H h
  refine ⟨c,⟨M⟩,t,⟨familyPlan M h,familyPlanCertified M h⟩,lowCert _,
    splitLedger _,cadence,cadence16,?_,cachedReuseCert _,asymmetricReadoutCert _,selfLaw _,
    projectionsCert _,sevenProjectionStrict H h,smoothCert _,verifyCert _,?_⟩
  · intro k y n
    obtain ⟨e,l,_⟩ := buildBound k y n
    exact ⟨idleRun k y n,by omega⟩
  · intro N b
    have z := bankLedger N b (validAlignedL4 H h).1
    exact ⟨z.1,z.2.1⟩

end
end Chord.V80.DecodeRegimeOptimization
