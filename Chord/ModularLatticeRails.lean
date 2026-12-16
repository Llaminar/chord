/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Chord.Prelude
import Mathlib.Algebra.Order.Round
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Data.BitVec
import Mathlib.Data.Nat.Fib.Basic

/-!
# Bitwise modular-lattice rails, reversible hyper-connections, and residual audits

Formalizes the Chord v6.3 reversible residual-stream architecture and the
structural findings of the Astra 6.3 residual-stream audit:

1. **Bitwise-exact `BitVec 64` modular-lattice reversibility**: arbitrary
   deterministic (possibly quantized, nonlinear, or input-dependent) two-rail
   updates over any additive commutative group—and explicitly over
   `Fin d → BitVec 64` with two's-complement wraparound—form exact two-sided
   bijections at arbitrary depth `L`, including constant-depth (`O(1)` memory)
   `ResFormer`-style `V_0` anchor conditioning.
2. **Generalized bitwise-reversible Hyper-Connections (`AB = 0`) and direct
   cross-rail shear (`rHC-Shear`)**: any dynamic update `x ↦ x + B (h (A x))`
   with `A ∘ B = 0` is an exact tape-free bijection; direct cross-rail shear
   with per-channel LayerScale is an instance of `latticeStep`, reduces to
   standard leapfrog at zero coupling, and breaks parity-rail isolation at
   nonzero coupling.
3. **Exact residual attenuation, Fibonacci path count, and RMSNorm scale
   invariance**: exact mean-readout telescoping, `L = 6` attenuation constants
   (`α / 2 = 1 / (2 * √6)`, `α ^ 2 / 2 = 1 / 12`), the exact Jacobian path set
   cardinality `Nat.fib (2 * L + 3) - 1` (`609` vs `4096` at `L = 6`), and
   `rmsNorm ε (x / 2) = rmsNorm (4 * ε) x`.
4. **Exact bounded `SO(2)` 3-shear lifting and four formal audit witnesses**:
   exact rational/hyperbolic `SO(2)` factorization with `|Real.tanh r| < 1`,
   exact integer 3-shear non-isometry counterexample `(1, 0) ↦ (1, 1)`,
   12-rotation identity-shortcut annihilation at `θ = π / 24`, and the `(e, 0)`
   dead first-branch witness.
-/

noncomputable section

namespace Chord

open Finset

/-!
## 1. Bitwise-Exact `BitVec 64` Modular-Lattice Reversibility
-/

section ModularLattice

/-- A two-rail modular-lattice layer over an additive group `A`.
The branch increments `f` and `g` are arbitrary deterministic maps: they may be
nonlinear, discontinuous, FP16-rounded, quantized, or input-dependent. -/
structure LatticeLayer (A : Type*) where
  /-- Increment added to the first rail as a function of the second rail. -/
  f : A → A
  /-- Increment added to the second rail as a function of the updated first rail. -/
  g : A → A

/-- Forward two-rail modular-lattice step `(u, v) ↦ (u + f v, v + g (u + f v))`. -/
def latticeStep {A : Type*} [AddCommGroup A] (layer : LatticeLayer A) (x : A × A) : A × A :=
  let u' := x.1 + layer.f x.2
  (u', x.2 + layer.g u')

/-- Exact inverse two-rail modular-lattice step. -/
def latticeUnstep {A : Type*} [AddCommGroup A] (layer : LatticeLayer A) (x : A × A) : A × A :=
  let v := x.2 - layer.g x.1
  (x.1 - layer.f v, v)

/-- Forward pass through an arbitrary list of modular-lattice layers. -/
def latticeForward {A : Type*} [AddCommGroup A]
    (layers : List (LatticeLayer A)) (x : A × A) : A × A :=
  layers.foldl (fun state layer => latticeStep layer state) x

/-- Reverse pass through an arbitrary list of modular-lattice layers. -/
def latticeReverse {A : Type*} [AddCommGroup A]
    (layers : List (LatticeLayer A)) (x : A × A) : A × A :=
  layers.foldr latticeUnstep x

/-- Single-layer left inverse over any additive commutative group. -/
theorem latticeUnstep_latticeStep {A : Type*} [AddCommGroup A]
    (layer : LatticeLayer A) (x : A × A) :
    latticeUnstep layer (latticeStep layer x) = x := by
  simp [latticeStep, latticeUnstep]

/-- Single-layer right inverse over any additive commutative group. -/
theorem latticeStep_latticeUnstep {A : Type*} [AddCommGroup A]
    (layer : LatticeLayer A) (x : A × A) :
    latticeStep layer (latticeUnstep layer x) = x := by
  simp [latticeStep, latticeUnstep]

/-- Arbitrary-depth exact left inverse: `latticeReverse L ∘ latticeForward L = id`. -/
theorem latticeReverse_comp_forward {A : Type*} [AddCommGroup A]
    (layers : List (LatticeLayer A)) :
    latticeReverse layers ∘ latticeForward layers = id := by
  funext x
  induction layers generalizing x with
  | nil => simp [latticeForward, latticeReverse]
  | cons layer rest ih =>
    change latticeUnstep layer (latticeReverse rest (latticeForward rest (latticeStep layer x))) = x
    simp only [Function.comp_apply, id_eq] at ih
    rw [ih]
    exact latticeUnstep_latticeStep layer x

/-- Arbitrary-depth exact right inverse: `latticeForward L ∘ latticeReverse L = id`. -/
theorem latticeForward_comp_reverse {A : Type*} [AddCommGroup A]
    (layers : List (LatticeLayer A)) :
    latticeForward layers ∘ latticeReverse layers = id := by
  funext x
  induction layers generalizing x with
  | nil => simp [latticeForward, latticeReverse]
  | cons layer rest ih =>
    change latticeForward rest (latticeStep layer (latticeUnstep layer (latticeReverse rest x))) = x
    rw [latticeStep_latticeUnstep]
    exact ih x

/-- Arbitrary-depth `latticeForward` is a bijection on `A × A`. -/
theorem latticeForward_bijective {A : Type*} [AddCommGroup A]
    (layers : List (LatticeLayer A)) :
    Function.Bijective (latticeForward layers) := by
  refine Function.bijective_iff_has_inverse.mpr ⟨latticeReverse layers, ?_, ?_⟩
  · intro x
    exact congrFun (latticeReverse_comp_forward layers) x
  · intro x
    exact congrFun (latticeForward_comp_reverse layers) x

/-- Exact two-sided bijection on `Fin d → BitVec 64` (two's-complement 64-bit
modular arithmetic): zero bit flips at arbitrary depth `L`, even under
signed or unsigned 64-bit wraparound overflow. -/
theorem bitvec64_lattice_exact_bijection {d : ℕ}
    (layers : List (LatticeLayer (Fin d → BitVec 64))) :
    latticeReverse layers ∘ latticeForward layers = id ∧
    latticeForward layers ∘ latticeReverse layers = id ∧
    Function.Bijective (latticeForward layers) :=
  ⟨latticeReverse_comp_forward layers,
   latticeForward_comp_reverse layers,
   latticeForward_bijective layers⟩

/-- Concrete 64-bit overflow wraparound witness: adding `1#64` to `INT64_MAX`
(`0x7fffffffffffffff#64`) wraps to `INT64_MIN` (`0x8000000000000000#64`), and
adding `1#64` to `UINT64_MAX` (`0xffffffffffffffff#64`) wraps to `0#64`, yet
`latticeUnstep` recovers the original bitvector pair with zero bit flips. -/
theorem bitvec64_wraparound_zero_bit_flips :
    let u₀ : BitVec 64 := 0x7fffffffffffffff#64
    let v₀ : BitVec 64 := 0xffffffffffffffff#64
    let layer : LatticeLayer (BitVec 64) := ⟨fun _ => 1#64, fun _ => 1#64⟩
    latticeStep layer (u₀, v₀) = (0x8000000000000000#64, 0#64) ∧
    latticeUnstep layer (latticeStep layer (u₀, v₀)) = (u₀, v₀) := by
  constructor
  · decide
  · exact latticeUnstep_latticeStep _ _

/-- A modular-lattice layer conditioned on a fixed constant-depth auxiliary anchor
`c : C` (such as ResFormer's initial value tensor `V_0`). -/
structure AnchoredLatticeLayer (C A : Type*) where
  /-- First half-step increment reading the fixed anchor `c` and the second rail. -/
  f : C → A → A
  /-- Second half-step increment reading the fixed anchor `c` and the updated first rail. -/
  g : C → A → A

/-- Specialize an anchor-conditioned layer to a fixed anchor `c : C`. -/
def AnchoredLatticeLayer.bind {C A : Type*} (c : C)
    (layer : AnchoredLatticeLayer C A) : LatticeLayer A :=
  ⟨layer.f c, layer.g c⟩

/-- Forward pass threading a single fixed anchor `c : C` into every layer. -/
def anchoredForward {C A : Type*} [AddCommGroup A] (c : C)
    (layers : List (AnchoredLatticeLayer C A)) (x : A × A) : A × A :=
  latticeForward (layers.map (AnchoredLatticeLayer.bind c)) x

/-- Reverse pass threading the same single fixed anchor `c : C` into every inverse layer. -/
def anchoredReverse {C A : Type*} [AddCommGroup A] (c : C)
    (layers : List (AnchoredLatticeLayer C A)) (x : A × A) : A × A :=
  latticeReverse (layers.map (AnchoredLatticeLayer.bind c)) x

/-- Exact left inverse for constant-depth anchor-conditioned layers. -/
theorem anchoredReverse_comp_forward {C A : Type*} [AddCommGroup A] (c : C)
    (layers : List (AnchoredLatticeLayer C A)) :
    anchoredReverse c layers ∘ anchoredForward c layers = id :=
  latticeReverse_comp_forward (layers.map (AnchoredLatticeLayer.bind c))

/-- Exact right inverse for constant-depth anchor-conditioned layers. -/
theorem anchoredForward_comp_reverse {C A : Type*} [AddCommGroup A] (c : C)
    (layers : List (AnchoredLatticeLayer C A)) :
    anchoredForward c layers ∘ anchoredReverse c layers = id :=
  latticeForward_comp_reverse (layers.map (AnchoredLatticeLayer.bind c))

/-- Instrumented reverse replay carrying a single fixed anchor `c : C`: records
`(recovered rails, inverse layer count, peak anchor count)`. -/
def anchoredReplay {C A : Type*} [AddCommGroup A] (c : C)
    (layers : List (AnchoredLatticeLayer C A)) (x : A × A) : (A × A) × ℕ × ℕ :=
  layers.foldr
    (fun layer s => (latticeUnstep (layer.bind c) s.1, s.2.1 + 1, max 1 s.2.2))
    (x, 0, 1)

/-- Anchor-conditioned replay recovers `x` exactly in `L` steps while holding
only `1` anchor slot (`O(1)` in depth `L`), instantiated explicitly for
`BitVec 64` vectors. -/
theorem bitvec64_anchored_exact_bijection {C : Type*} {d : ℕ} (c : C)
    (layers : List (AnchoredLatticeLayer C (Fin d → BitVec 64)))
    (x : (Fin d → BitVec 64) × (Fin d → BitVec 64)) :
    anchoredReverse c layers (anchoredForward c layers x) = x ∧
    anchoredForward c layers (anchoredReverse c layers x) = x ∧
    anchoredReplay c layers (anchoredForward c layers x) = (x, layers.length, 1) := by
  refine ⟨congrFun (anchoredReverse_comp_forward c layers) x,
          congrFun (anchoredForward_comp_reverse c layers) x, ?_⟩
  induction layers generalizing x with
  | nil => simp [anchoredReplay, anchoredForward, latticeForward]
  | cons layer rest ih =>
    simp only [anchoredReplay, anchoredForward, latticeForward, List.map_cons,
      List.foldl_cons, List.foldr_cons, List.length_cons] at *
    rw [ih]
    simp [latticeUnstep_latticeStep]

end ModularLattice

/-!
## 2. General Bitwise-Reversible Hyper-Connections (`AB = 0`) & Direct Cross-Rail Shear
-/

section ReversibleHyperConnections

/-- A single generalized dynamic Hyper-Connection residual update
`x ↦ x + B (h (A x))` with additive projection `A`, additive injection `B`,
and arbitrary (possibly nonlinear, quantized, or input-dependent) map `h`. -/
def hcStep {X Y Z : Type*} [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (A : X →+ Y) (B : Z →+ X) (h : Y → Z) (x : X) : X :=
  x + B (h (A x))

/-- Exact tape-free inverse `x' ↦ x' - B (h (A x'))` when `A ∘ B = 0`. -/
def hcUnstep {X Y Z : Type*} [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (A : X →+ Y) (B : Z →+ X) (h : Y → Z) (x' : X) : X :=
  x' - B (h (A x'))

/-- Invariance of the read subspace under `hcStep` whenever `A ∘ B = 0`. -/
theorem ab_zero_hc_invariant {X Y Z : Type*} [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (A : X →+ Y) (B : Z →+ X) (hAB : ∀ z, A (B z) = 0) (h : Y → Z) (x : X) :
    A (hcStep A B h x) = A x := by
  simp [hcStep, map_add, hAB]

/-- Invariance of the read subspace under `hcUnstep` whenever `A ∘ B = 0`. -/
theorem ab_zero_hc_unstep_invariant {X Y Z : Type*}
    [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (A : X →+ Y) (B : Z →+ X) (hAB : ∀ z, A (B z) = 0) (h : Y → Z) (x' : X) :
    A (hcUnstep A B h x') = A x' := by
  simp [hcUnstep, map_sub, hAB]

/-- General `AB = 0` Dynamic Reversible Hyper-Connections theorem (left inverse):
for ANY function `h : Y → Z` (nonlinear, dynamic, or quantized), `hcUnstep`
recovers `x` exactly with zero routing tape. -/
theorem ab_zero_hc_leftInverse {X Y Z : Type*}
    [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (A : X →+ Y) (B : Z →+ X) (hAB : ∀ z, A (B z) = 0) (h : Y → Z) :
    Function.LeftInverse (hcUnstep A B h) (hcStep A B h) := by
  intro x
  unfold hcUnstep
  rw [ab_zero_hc_invariant A B hAB h x]
  simp [hcStep]

/-- General `AB = 0` Dynamic Reversible Hyper-Connections theorem (right inverse):
`hcStep ∘ hcUnstep = id` for ANY function `h : Y → Z`. -/
theorem ab_zero_hc_rightInverse {X Y Z : Type*}
    [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (A : X →+ Y) (B : Z →+ X) (hAB : ∀ z, A (B z) = 0) (h : Y → Z) :
    Function.RightInverse (hcUnstep A B h) (hcStep A B h) := by
  intro x'
  unfold hcStep
  rw [ab_zero_hc_unstep_invariant A B hAB h x']
  simp [hcUnstep]

/-- Every `AB = 0` dynamic Hyper-Connection step is a bijection on `X`. -/
theorem ab_zero_hc_bijective {X Y Z : Type*}
    [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (A : X →+ Y) (B : Z →+ X) (hAB : ∀ z, A (B z) = 0) (h : Y → Z) :
    Function.Bijective (hcStep A B h) :=
  Function.bijective_iff_has_inverse.mpr
    ⟨hcUnstep A B h, ab_zero_hc_leftInverse A B hAB h, ab_zero_hc_rightInverse A B hAB h⟩

/-- A single `AB = 0` reversible Hyper-Connection block with fixed intermediate
groups `Y, Z` and proof `A (B z) = 0`. -/
structure HCLayer (X Y Z : Type*) [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z] where
  /-- Read homomorphism `A : X →+ Y`. -/
  A : X →+ Y
  /-- Write homomorphism `B : Z →+ X`. -/
  B : Z →+ X
  /-- Orthogonality condition `A ∘ B = 0`. -/
  ab_zero : ∀ z, A (B z) = 0
  /-- Arbitrary deterministic branch map `h : Y → Z`. -/
  h : Y → Z

/-- Forward composition of an arbitrary sequence of `AB = 0` HC blocks. -/
def hcForward {X Y Z : Type*} [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (layers : List (HCLayer X Y Z)) (x : X) : X :=
  layers.foldl (fun s l => hcStep l.A l.B l.h s) x

/-- Reverse composition of an arbitrary sequence of `AB = 0` HC blocks. -/
def hcReverse {X Y Z : Type*} [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (layers : List (HCLayer X Y Z)) (x : X) : X :=
  layers.foldr (fun l s => hcUnstep l.A l.B l.h s) x

/-- Arbitrary-depth exact two-sided bijection for composed `AB = 0` HC blocks
(e.g., `n`-rail multi-stream Hyper-Connections on `Fin n → Fin d → BitVec 64`). -/
theorem hcReverse_comp_hcForward {X Y Z : Type*}
    [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (layers : List (HCLayer X Y Z)) :
    hcReverse layers ∘ hcForward layers = id := by
  funext x
  induction layers generalizing x with
  | nil => simp [hcForward, hcReverse]
  | cons l rest ih =>
    change hcUnstep l.A l.B l.h (hcReverse rest (hcForward rest (hcStep l.A l.B l.h x))) = x
    simp only [Function.comp_apply, id_eq] at ih
    rw [ih]
    exact ab_zero_hc_leftInverse l.A l.B l.ab_zero l.h x

/-- Arbitrary-depth right inverse for composed `AB = 0` HC blocks. -/
theorem hcForward_comp_hcReverse {X Y Z : Type*}
    [AddCommGroup X] [AddCommGroup Y] [AddCommGroup Z]
    (layers : List (HCLayer X Y Z)) :
    hcForward layers ∘ hcReverse layers = id := by
  funext x
  induction layers generalizing x with
  | nil => simp [hcForward, hcReverse]
  | cons l rest ih =>
    change hcForward rest (hcStep l.A l.B l.h (hcUnstep l.A l.B l.h (hcReverse rest x))) = x
    rw [ab_zero_hc_rightInverse l.A l.B l.ab_zero l.h]
    exact ih x

/-- Two-rail `latticeStep` is the composition of two `AB = 0` HC steps:
read rail `v` and write rail `u`, then read rail `u` and write rail `v`. -/
theorem latticeStep_eq_two_ab_zero_hc {A : Type*} [AddCommGroup A]
    (layer : LatticeLayer A) (x : A × A) :
    let A₁ : A × A →+ A := AddMonoidHom.snd A A
    let B₁ : A →+ A × A := AddMonoidHom.inl A A
    let A₂ : A × A →+ A := AddMonoidHom.fst A A
    let B₂ : A →+ A × A := AddMonoidHom.inr A A
    (∀ z, A₁ (B₁ z) = 0) ∧
    (∀ z, A₂ (B₂ z) = 0) ∧
    latticeStep layer x = hcStep A₂ B₂ layer.g (hcStep A₁ B₁ layer.f x) := by
  refine ⟨fun _ => rfl, fun _ => rfl, ?_⟩
  apply Prod.ext <;> simp [latticeStep, hcStep]

/-- Parameters for a quantized direct cross-rail shear layer (`rHC-Shear`, Astra
Section 6) on `Fin d → BitVec 64` with per-channel LayerScale `αf, αg` and
direct cross-rail weights `γf, γg`. -/
structure CrossRailLayer (d : ℕ) where
  /-- Dequantizer mapping 64-bit modular-lattice rails to real channel vectors. -/
  D : (Fin d → BitVec 64) → (Fin d → ℝ)
  /-- Quantizer mapping real updates back to 64-bit modular-lattice increments. -/
  Q : (Fin d → ℝ) → (Fin d → BitVec 64)
  /-- First sublayer branch (e.g., attention). -/
  F : (Fin d → ℝ) → (Fin d → ℝ)
  /-- Second sublayer branch (e.g., FFN / MoE). -/
  G : (Fin d → ℝ) → (Fin d → ℝ)
  /-- Per-channel LayerScale for the first branch. -/
  αf : Fin d → ℝ
  /-- Per-channel LayerScale for the second branch. -/
  αg : Fin d → ℝ
  /-- Per-channel direct cross-rail coupling weight from `v` to `u`. -/
  γf : Fin d → ℝ
  /-- Per-channel direct cross-rail coupling weight from `u'` to `v`. -/
  γg : Fin d → ℝ

/-- Realize a `CrossRailLayer` as a `LatticeLayer (Fin d → BitVec 64)`. -/
def CrossRailLayer.toLattice {d : ℕ} (layer : CrossRailLayer d) :
    LatticeLayer (Fin d → BitVec 64) where
  f v := layer.Q (fun i => layer.αf i * layer.F (layer.D v) i + layer.γf i * layer.D v i)
  g u' := layer.Q (fun i => layer.αg i * layer.G (layer.D u') i + layer.γg i * layer.D u' i)

/-- Forward `rHC-Shear` step on `BitVec 64` rails:
`(u, v) ↦ (u + Q(αf ⊙ F(D v) + γf ⊙ D v), v + Q(αg ⊙ G(D u') + γg ⊙ D u'))`. -/
def crossRailStep {d : ℕ} (layer : CrossRailLayer d)
    (x : (Fin d → BitVec 64) × (Fin d → BitVec 64)) :
    (Fin d → BitVec 64) × (Fin d → BitVec 64) :=
  latticeStep layer.toLattice x

/-- Exact inverse `rHC-Shear` step on `BitVec 64` rails. -/
def crossRailUnstep {d : ℕ} (layer : CrossRailLayer d)
    (x : (Fin d → BitVec 64) × (Fin d → BitVec 64)) :
    (Fin d → BitVec 64) × (Fin d → BitVec 64) :=
  latticeUnstep layer.toLattice x

/-- `rHC-Shear` is an exact two-sided bijection on `BitVec 64` vectors for any
quantizer `Q`, dequantizer `D`, branches `F, G`, LayerScale `αf, αg`, and
direct cross-rail weights `γf, γg`. -/
theorem crossRail_bitvec64_exact_bijection {d : ℕ} (layer : CrossRailLayer d) :
    crossRailUnstep layer ∘ crossRailStep layer = id ∧
    crossRailStep layer ∘ crossRailUnstep layer = id := by
  constructor
  · funext x
    exact latticeUnstep_latticeStep layer.toLattice x
  · funext x
    exact latticeStep_latticeUnstep layer.toLattice x

/-- Standard quantized LayerScale leapfrog step (`γf = γg = 0`). -/
def leapfrogStep {d : ℕ}
    (D : (Fin d → BitVec 64) → (Fin d → ℝ))
    (Q : (Fin d → ℝ) → (Fin d → BitVec 64))
    (F G : (Fin d → ℝ) → (Fin d → ℝ))
    (αf αg : Fin d → ℝ)
    (x : (Fin d → BitVec 64) × (Fin d → BitVec 64)) :
    (Fin d → BitVec 64) × (Fin d → BitVec 64) :=
  let u' := x.1 + Q (fun i => αf i * F (D x.2) i)
  (u', x.2 + Q (fun i => αg i * G (D u') i))

/-- Setting direct cross-rail weights `γf = γg = 0` reduces `crossRailStep`
identically to standard LayerScale leapfrog. -/
theorem crossRailStep_zero_coupling {d : ℕ} (layer : CrossRailLayer d)
    (hγf : layer.γf = 0) (hγg : layer.γg = 0) :
    crossRailStep layer = leapfrogStep layer.D layer.Q layer.F layer.G layer.αf layer.αg := by
  funext x
  simp [crossRailStep, latticeStep, CrossRailLayer.toLattice, leapfrogStep, hγf, hγg]

/-- Continuous (real-valued) `rHC-Shear` step for Jacobian and cross-rail
coupling analysis:
`u' = u + αf ⊙ F(v) + γf ⊙ v`, `v' = v + αg ⊙ G(u') + γg ⊙ u'`. -/
def crossRailRealStep {d : ℕ}
    (αf αg γf γg : Fin d → ℝ)
    (F G : (Fin d → ℝ) → (Fin d → ℝ))
    (x : (Fin d → ℝ) × (Fin d → ℝ)) : (Fin d → ℝ) × (Fin d → ℝ) :=
  let u' : Fin d → ℝ := fun i => x.1 i + (αf i * F x.2 i + γf i * x.2 i)
  (u', fun i => x.2 i + (αg i * G u' i + γg i * u' i))

/-- Continuous `rHC-Shear` breaks parity-rail isolation whenever `γf ≠ 0` (and
`γg ≠ 0`): even when the sublayer branches are identically zero (`F = 0, G = 0`),
`crossRailRealStep` applies a channelwise unit-determinant linear shear coupling
`v` directly into `u'` with sensitivity `γf i` and `u` directly into `v'` with
sensitivity `γg i`. -/
theorem crossRail_breaks_parity_isolation {d : ℕ}
    (αf αg γf γg : Fin d → ℝ) (u v : Fin d → ℝ) (i : Fin d) :
    let res := crossRailRealStep αf αg γf γg (fun _ => 0) (fun _ => 0) (u, v)
    res.1 i = u i + γf i * v i ∧
    res.2 i = γg i * u i + (1 + γf i * γg i) * v i ∧
    1 * (1 + γf i * γg i) - γf i * γg i = 1 := by
  refine ⟨?_, ?_, by ring⟩
  · simp [crossRailRealStep]
  · simp only [crossRailRealStep, Pi.zero_apply, mul_zero, zero_add]
    ring

/-- Explicit sensitivity separation: for any constant (e.g. saturated/zero) first
branch `F`, perturbing rail `v` at channel `i` by `δ ≠ 0` shifts `u' i` by
`γf i * δ`—which is strictly nonzero whenever `γf i ≠ 0`, whereas standard
leapfrog (`γf = 0`) has zero direct cross-rail sensitivity. -/
theorem crossRail_direct_sensitivity {d : ℕ}
    (αf αg γf γg : Fin d → ℝ) (F G : (Fin d → ℝ) → (Fin d → ℝ))
    (hFconst : ∀ v₁ v₂, F v₁ = F v₂)
    (u v₁ v₂ : Fin d → ℝ) (i : Fin d) :
    (crossRailRealStep αf αg γf γg F G (u, v₂)).1 i -
      (crossRailRealStep αf αg γf γg F G (u, v₁)).1 i =
    γf i * (v₂ i - v₁ i) := by
  simp only [crossRailRealStep, hFconst v₂ v₁]
  ring

end ReversibleHyperConnections

/-!
## 3. Exact Residual Attenuation, Fibonacci Path Count, & RMSNorm Scale Invariance
-/

section ResidualStreamAudit

/-- Flattened two-rail leapfrog trajectory `y_k` initialized with `y_{-1} = y_0 = e`:
`revSeq α e H 0 = e`, `revSeq α e H 1 = e + α * H 0 e`, and
`revSeq α e H (j + 2) = revSeq α e H j + α * H (j + 1) (revSeq α e H (j + 1))`. -/
def revSeq (α e : ℝ) (H : ℕ → ℝ → ℝ) : ℕ → ℝ
  | 0 => e
  | 1 => e + α * H 0 e
  | j + 2 => revSeq α e H j + α * H (j + 1) (revSeq α e H (j + 1))

/-- Exact telescoping sum of any two adjacent rails `revSeq (n + 1) + revSeq n`. -/
theorem rev_sum_telescoping (α e : ℝ) (H : ℕ → ℝ → ℝ) (n : ℕ) :
    revSeq α e H (n + 1) + revSeq α e H n =
      2 * e + α * ∑ j ∈ range (n + 1), H j (revSeq α e H j) := by
  induction n with
  | zero =>
    simp [revSeq]
    ring
  | succ n ih =>
    have hstep : revSeq α e H (n + 2) =
        revSeq α e H n + α * H (n + 1) (revSeq α e H (n + 1)) := rfl
    rw [hstep, sum_range_succ, mul_add]
    linarith

/-- Exact mean-readout telescoping identity (Astra Section 1): for every depth
`L ≥ 1`, averaging the two terminal rails divides every sublayer increment by `2`,
yielding effective branch gain `α / 2`. -/
theorem rev_mean_readout_exact (α e : ℝ) (H : ℕ → ℝ → ℝ) {L : ℕ} (hL : 1 ≤ L) :
    (revSeq α e H (2 * L) + revSeq α e H (2 * L - 1)) / 2 =
      e + (α / 2) * ∑ j ∈ range (2 * L), H j (revSeq α e H j) := by
  have hsub : 2 * L - 1 + 1 = 2 * L := by omega
  have hsum := rev_sum_telescoping α e H (2 * L - 1)
  rw [hsub] at hsum
  linarith

/-- Parity-rail isolation for the even rail (`v_L = revSeq (2 * L)`): it accumulates
ONLY the odd-indexed sublayers `H 1, H 3, ..., H (2L - 1)`. -/
theorem rev_even_rail_exact (α e : ℝ) (H : ℕ → ℝ → ℝ) (L : ℕ) :
    revSeq α e H (2 * L) =
      e + α * ∑ k ∈ range L, H (2 * k + 1) (revSeq α e H (2 * k + 1)) := by
  induction L with
  | zero => simp [revSeq]
  | succ L ih =>
    have h2 : 2 * (L + 1) = 2 * L + 2 := by omega
    rw [h2, sum_range_succ, mul_add]
    have hstep : revSeq α e H (2 * L + 2) =
        revSeq α e H (2 * L) + α * H (2 * L + 1) (revSeq α e H (2 * L + 1)) := rfl
    rw [hstep, ih]
    ring

/-- Parity-rail isolation for the odd rail (`u_{L+1} = revSeq (2 * L + 1)`): it
accumulates ONLY the even-indexed sublayers `H 0, H 2, ..., H (2L)`. -/
theorem rev_odd_rail_exact (α e : ℝ) (H : ℕ → ℝ → ℝ) (L : ℕ) :
    revSeq α e H (2 * L + 1) =
      e + α * ∑ k ∈ range (L + 1), H (2 * k) (revSeq α e H (2 * k)) := by
  induction L with
  | zero => simp [revSeq]
  | succ L ih =>
    have h2 : 2 * (L + 1) + 1 = (2 * L + 1) + 2 := by omega
    rw [h2, sum_range_succ, mul_add]
    have hstep : revSeq α e H ((2 * L + 1) + 2) =
        revSeq α e H (2 * L + 1) + α * H (2 * L + 2) (revSeq α e H (2 * L + 2)) := rfl
    rw [hstep, ih]
    have heq : 2 * (L + 1) = 2 * L + 2 := by omega
    rw [heq]
    ring

/-- Exact `L = 6` attenuation constants (Astra Section 1): at `α = 1 / √6`,
the mean-readout branch amplitude is `α / 2 = 1 / (2 * √6)` and the per-layer
variance factor is `α ^ 2 / 2 = 1 / 12` (whereas `α = 1` gives `1 / 2` and
`1 / 2`, an exact `√6`× amplitude increase and `6`× variance increase). -/
theorem attenuation_L6_exact :
    let α : ℝ := 1 / √6
    α / 2 = 1 / (2 * √6) ∧
    α ^ 2 / 2 = 1 / 12 ∧
    (α / 2) ^ 2 = 1 / 24 ∧
    ((1 : ℝ) / 2) / (α / 2) = √6 ∧
    ((1 : ℝ) / 2) / (α ^ 2 / 2) = 6 := by
  have hsq : (√6) ^ 2 = 6 := Real.sq_sqrt (by norm_num)
  have hpos : (0 : ℝ) < √6 := Real.sqrt_pos.mpr (by norm_num)
  have hne : √6 ≠ 0 := hpos.ne'
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · field_simp [hne]
  · rw [div_pow, one_pow, hsq]
    norm_num
  · rw [div_pow, div_pow, one_pow, hsq]
    norm_num
  · field_simp [hne]
  · rw [div_pow, one_pow, hsq]
    norm_num

/-- Set of distinct compositional Jacobian paths reaching rail index `m`
(`m = 0` for `y_{-1} = e`, `m = 1` for `y_0 = e`, and `m = k + 1` for
`revSeq α e H k`). Each path is the set of sublayer indices traversed. -/
def railPaths : ℕ → Finset (Finset ℕ)
  | 0 => {∅}
  | 1 => {∅}
  | m + 2 => railPaths m ∪ (railPaths (m + 1)).image (insert m)

/-- Set of distinct compositional Jacobian paths reaching the mean readout
`(revSeq α e H n + revSeq α e H (n - 1)) / 2` after `n` sublayers. -/
def meanPaths (n : ℕ) : Finset (Finset ℕ) :=
  railPaths (n + 1) ∪ railPaths n

/-- Number of distinct compositional Jacobian paths reaching the mean readout
after `n` sublayers. -/
def revPathCount (n : ℕ) : ℕ :=
  (meanPaths n).card

/-- The identity path `∅` belongs to every rail's path set. -/
theorem empty_mem_railPaths (m : ℕ) : ∅ ∈ railPaths m := by
  induction m using Nat.strongRecOn with
  | ind m ih =>
    match m with
    | 0 => simp [railPaths]
    | 1 => simp [railPaths]
    | m + 2 =>
      exact Finset.mem_union_left _ (ih m (by omega))

/-- Every sublayer index occurring in a path of `railPaths m` satisfies `x + 1 < m`. -/
theorem railPaths_lt (m : ℕ) : ∀ s ∈ railPaths m, ∀ x ∈ s, x + 1 < m := by
  induction m using Nat.strongRecOn with
  | ind m ih =>
    match m with
    | 0 =>
      intro s hs x hx
      simp [railPaths] at hs
      subst hs
      simp at hx
    | 1 =>
      intro s hs x hx
      simp [railPaths] at hs
      subst hs
      simp at hx
    | m + 2 =>
      intro s hs x hx
      simp only [railPaths, Finset.mem_union, Finset.mem_image] at hs
      rcases hs with hs | ⟨t, ht, rfl⟩
      · have h := ih m (by omega) s hs x hx
        omega
      · rcases Finset.mem_insert.mp hx with rfl | hxt
        · omega
        · have h := ih (m + 1) (by omega) t ht x hxt
          omega

/-- Every nonempty path in `railPaths m` has its maximum sublayer index
congruent to `m (mod 2)`—reflecting exact parity-rail alternation. -/
theorem railPaths_max_parity (m : ℕ) :
    ∀ s ∈ railPaths m, ∀ hs : s.Nonempty, s.max' hs % 2 = m % 2 := by
  induction m using Nat.strongRecOn with
  | ind m ih =>
    match m with
    | 0 =>
      intro s hs hne
      simp [railPaths] at hs
      subst hs
      exact absurd hne (by simp)
    | 1 =>
      intro s hs hne
      simp [railPaths] at hs
      subst hs
      exact absurd hne (by simp)
    | m + 2 =>
      intro s hs hne
      simp only [railPaths, Finset.mem_union, Finset.mem_image] at hs
      rcases hs with hs | ⟨t, ht, rfl⟩
      · have h := ih m (by omega) s hs hne
        omega
      · have hmax : (insert m t).max' hne = m := by
          apply le_antisymm
          · rw [Finset.max'_le_iff]
            intro x hx
            rcases Finset.mem_insert.mp hx with rfl | hxt
            · exact le_rfl
            · have hlt := railPaths_lt (m + 1) t ht x hxt
              omega
          · exact Finset.le_max' (insert m t) m (Finset.mem_insert_self m t)
        rw [hmax]
        omega

/-- Exact Fibonacci cardinality of each rail's compositional path set:
`(railPaths m).card = Nat.fib (m + 1)`. -/
theorem railPaths_card (m : ℕ) : (railPaths m).card = Nat.fib (m + 1) := by
  induction m using Nat.strongRecOn with
  | ind m ih =>
    match m with
    | 0 => simp [railPaths]
    | 1 => simp [railPaths]
    | m + 2 =>
      have hdisj : Disjoint (railPaths m) ((railPaths (m + 1)).image (insert m)) := by
        rw [Finset.disjoint_left]
        intro s hsm hsim
        rcases Finset.mem_image.mp hsim with ⟨t, _, rfl⟩
        have hlt := railPaths_lt m (insert m t) hsm m (Finset.mem_insert_self m t)
        omega
      have hinj : Set.InjOn (insert m) (railPaths (m + 1) : Set (Finset ℕ)) := by
        intro t₁ ht₁ t₂ ht₂ heq
        have hm₁ : m ∉ t₁ := fun h => by
          have := railPaths_lt (m + 1) t₁ (Finset.mem_coe.mp ht₁) m h
          omega
        have hm₂ : m ∉ t₂ := fun h => by
          have := railPaths_lt (m + 1) t₂ (Finset.mem_coe.mp ht₂) m h
          omega
        have h1 := congrArg (Finset.erase · m) heq
        simpa [Finset.erase_insert hm₁, Finset.erase_insert hm₂] using h1
      rw [railPaths, Finset.card_union_of_disjoint hdisj, Finset.card_image_of_injOn hinj,
        ih m (by omega), ih (m + 1) (by omega)]
      simp [Nat.fib_add_two]

/-- Adjacent rails share ONLY the identity path `∅`:
`railPaths (n + 1) ∩ railPaths n = {∅}`. -/
theorem railPaths_inter_eq_singleton_empty (n : ℕ) :
    railPaths (n + 1) ∩ railPaths n = {∅} := by
  ext s
  simp only [Finset.mem_inter, Finset.mem_singleton]
  constructor
  · rintro ⟨h1, h0⟩
    by_contra hne
    have hpos : s.Nonempty := Finset.nonempty_iff_ne_empty.mpr hne
    have hp1 := railPaths_max_parity (n + 1) s h1 hpos
    have hp0 := railPaths_max_parity n s h0 hpos
    omega
  · rintro rfl
    exact ⟨empty_mem_railPaths (n + 1), empty_mem_railPaths n⟩

/-- Exact Fibonacci compositional path count for the mean readout after `n`
sublayers: `revPathCount n = Nat.fib (n + 3) - 1`. -/
theorem revPathCount_eq_fib (n : ℕ) : revPathCount n = Nat.fib (n + 3) - 1 := by
  unfold revPathCount meanPaths
  have hunion := Finset.card_union_add_card_inter (railPaths (n + 1)) (railPaths n)
  rw [railPaths_inter_eq_singleton_empty, Finset.card_singleton,
    railPaths_card (n + 1), railPaths_card n] at hunion
  have hfib : Nat.fib (n + 3) = Nat.fib (n + 1) + Nat.fib (n + 1 + 1) :=
    Nat.fib_add_two
  omega

/-- Exact Fibonacci compositional path count at depth `L` (`2 * L` sublayers):
`revPathCount (2 * L) = Nat.fib (2 * L + 3) - 1`. -/
theorem revPathCount_depth (L : ℕ) :
    revPathCount (2 * L) = Nat.fib (2 * L + 3) - 1 :=
  revPathCount_eq_fib (2 * L)

/-- Every reversible compositional path after `n` sublayers is a subset of
`Finset.range n` (the `2 ^ n` compositional paths of a standard dense residual
stream). -/
theorem meanPaths_subset_powerset (n : ℕ) :
    meanPaths n ⊆ (Finset.range n).powerset := by
  intro s hs
  rw [Finset.mem_powerset]
  intro x hx
  rw [Finset.mem_range]
  simp only [meanPaths, Finset.mem_union] at hs
  rcases hs with h1 | h0
  · have hlt := railPaths_lt (n + 1) s h1 x hx
    omega
  · have hlt := railPaths_lt n s h0 x hx
    omega

/-- Exact `L = 6` (`12` sublayers) separation (Astra Section 1): the reversible
leapfrog mean readout realizes exactly `609` distinct Jacobian paths versus
`4096 = 2 ^ 12` for a standard residual stream. -/
theorem revPathCount_L6_exact :
    revPathCount (2 * 6) = 609 ∧ (Finset.range (2 * 6)).powerset.card = 4096 := by
  constructor
  · rw [revPathCount_depth]
    decide
  · rw [Finset.card_powerset, Finset.card_range]
    norm_num

/-- RMSNorm applied to a `d`-dimensional vector with stabilization constant `ε`. -/
def rmsNorm {d : ℕ} (ε : ℝ) (x : Fin d → ℝ) (i : Fin d) : ℝ :=
  x i / √((∑ j : Fin d, (x j) ^ 2) / (d : ℝ) + ε)

/-- For `ε > 0`, the RMSNorm denominator is strictly positive on every input. -/
theorem rmsNorm_denom_pos {d : ℕ} {ε : ℝ} (hε : 0 < ε) (x : Fin d → ℝ) :
    0 < √((∑ j : Fin d, (x j) ^ 2) / (d : ℝ) + ε) := by
  apply Real.sqrt_pos.mpr
  have hsum : 0 ≤ ∑ j : Fin d, (x j) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg (x j)
  have hdiv : 0 ≤ (∑ j : Fin d, (x j) ^ 2) / (d : ℝ) := div_nonneg hsum (Nat.cast_nonneg d)
  linarith

/-- Positive scaling law for RMSNorm: scaling the input by any `c > 0` is
exact-equivalent to dividing `ε` by `c ^ 2`. -/
theorem rmsnorm_pos_scale {d : ℕ} (ε : ℝ) {c : ℝ} (hc : 0 < c) (x : Fin d → ℝ) :
    rmsNorm ε (fun j => c * x j) = rmsNorm (ε / c ^ 2) x := by
  funext i
  unfold rmsNorm
  have hcne : c ≠ 0 := hc.ne'
  have hsum : ∑ j : Fin d, (c * x j) ^ 2 = c ^ 2 * ∑ j : Fin d, (x j) ^ 2 := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  have hrad :
      (∑ j : Fin d, (c * x j) ^ 2) / (d : ℝ) + ε =
        c ^ 2 * ((∑ j : Fin d, (x j) ^ 2) / (d : ℝ) + ε / c ^ 2) := by
    rw [hsum]
    field_simp [hcne]
  rw [hrad, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le, mul_div_mul_left _ _ hcne]

/-- Exact RMSNorm scale invariance (Astra Section 1): halving the residual
stream gives `rmsNorm ε (x / 2) = rmsNorm (4 * ε) x`, proving that replacing
`(u + v) / 2` with `u + v` before RMSNorm does not cure sublayer attenuation. -/
theorem rmsnorm_half_eq_four_eps {d : ℕ} (ε : ℝ) (x : Fin d → ℝ) :
    rmsNorm ε (fun i => x i / 2) = rmsNorm (4 * ε) x := by
  have hfun : (fun i => x i / 2) = (fun i => (1 / 2 : ℝ) * x i) := by
    funext i
    ring
  rw [hfun, rmsnorm_pos_scale ε (by norm_num : (0 : ℝ) < 1 / 2)]
  have h4 : ε / (1 / 2 : ℝ) ^ 2 = 4 * ε := by ring
  rw [h4]

/-- Direct corollary for mean readout vs sum readout before RMSNorm:
`rmsNorm ε ((u + v) / 2) = rmsNorm (4 * ε) (u + v)`. -/
theorem rmsnorm_mean_vs_sum {d : ℕ} (ε : ℝ) (u v : Fin d → ℝ) :
    rmsNorm ε (fun i => (u i + v i) / 2) = rmsNorm (4 * ε) (fun i => u i + v i) :=
  rmsnorm_half_eq_four_eps ε (fun i => u i + v i)

end ResidualStreamAudit

/-!
## 4. Exact `SO(2)` 3-Shear Lifting & Four Formal Astra Critique Witnesses
-/

section SO2ThreeShearAndCritiques

/-- Horizontal shear on `ℝ × ℝ`: `(u, v) ↦ (u - t * v, v)`. -/
def shearU (t : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (p.1 - t * p.2, p.2)

/-- Vertical shear on `ℝ × ℝ`: `(u, v) ↦ (u, v + s * u)`. -/
def shearV (s : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (p.1, p.2 + s * p.1)

/-- Planar rotation matrix action `(u, v) ↦ (c * u - s * v, s * u + c * v)`. -/
def rot2D (c s : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (c * p.1 - s * p.2, s * p.1 + c * p.2)

/-- Hyperbolic tangent is strictly bounded in `(-1, 1)` for every real `r`. -/
theorem abs_tanh_lt_one (r : ℝ) : |Real.tanh r| < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, abs_div, abs_of_pos (Real.cosh_pos r),
    div_lt_one (Real.cosh_pos r), abs_lt, Real.sinh_eq, Real.cosh_eq]
  constructor <;> linarith [Real.exp_pos r, Real.exp_pos (-r)]

/-- Exact bounded hyperbolic/rational `SO(2)` 3-shear lifting factorization
(Astra Section 2): for ANY `t : ℝ`, setting `c = (1 - t ^ 2) / (1 + t ^ 2)` and
`s = 2 * t / (1 + t ^ 2)` yields:
(i) exact `SO(2)` unit circle `c ^ 2 + s ^ 2 = 1`,
(ii) exact 3-shear equality `shearU t (shearV s (shearU t (u, v))) = rot2D c s (u, v)`,
(iii) exact Euclidean energy conservation `‖rot2D c s (u, v)‖^2 = u^2 + v^2`, and
(iv) when `t = Real.tanh r`, `|t| < 1` (eliminating `tan(θ / 2)` blow-up). -/
theorem three_shear_eq_rot_bounded (t u v r : ℝ) :
    let c : ℝ := (1 - t ^ 2) / (1 + t ^ 2)
    let s : ℝ := 2 * t / (1 + t ^ 2)
    c ^ 2 + s ^ 2 = 1 ∧
    shearU t (shearV s (shearU t (u, v))) = rot2D c s (u, v) ∧
    (rot2D c s (u, v)).1 ^ 2 + (rot2D c s (u, v)).2 ^ 2 = u ^ 2 + v ^ 2 ∧
    |Real.tanh r| < 1 := by
  have hden : 1 + t ^ 2 ≠ 0 := by positivity
  refine ⟨?_, ?_, ?_, abs_tanh_lt_one r⟩
  · field_simp [hden]
    ring
  · apply Prod.ext <;> simp only [shearU, shearV, rot2D] <;> field_simp [hden] <;> ring
  · simp only [rot2D]
    field_simp [hden]
    ring

/-- Rounded integer horizontal shear `(u, v) ↦ (u - round (t * v), v)`. -/
def intShearU (t : ℝ) (p : ℤ × ℤ) : ℤ × ℤ :=
  (p.1 - round (t * (p.2 : ℝ)), p.2)

/-- Rounded integer vertical shear `(u, v) ↦ (u, v + round (s * u))`. -/
def intShearV (s : ℝ) (p : ℤ × ℤ) : ℤ × ℤ :=
  (p.1, p.2 + round (s * (p.1 : ℝ)))

/-- Exact inverse of `intShearU`. -/
def intInvShearU (t : ℝ) (p : ℤ × ℤ) : ℤ × ℤ :=
  (p.1 + round (t * (p.2 : ℝ)), p.2)

/-- Exact inverse of `intShearV`. -/
def intInvShearV (s : ℝ) (p : ℤ × ℤ) : ℤ × ℤ :=
  (p.1, p.2 - round (s * (p.1 : ℝ)))

/-- Rounded integer 3-shear lifting map on `ℤ × ℤ`. -/
def intThreeShear (t s : ℝ) (p : ℤ × ℤ) : ℤ × ℤ :=
  intShearU t (intShearV s (intShearU t p))

/-- Exact integer inverse of `intThreeShear`. -/
def intInvThreeShear (t s : ℝ) (p : ℤ × ℤ) : ℤ × ℤ :=
  intInvShearU t (intInvShearV s (intInvShearU t p))

/-- Rounded integer 3-shear lifting is always an exact two-sided bijection on `ℤ × ℤ`. -/
theorem intThreeShear_exact_bijection (t s : ℝ) (p : ℤ × ℤ) :
    intInvThreeShear t s (intThreeShear t s p) = p ∧
    intThreeShear t s (intInvThreeShear t s p) = p := by
  constructor <;> simp [intThreeShear, intInvThreeShear, intShearU, intShearV,
    intInvShearU, intInvShearV]

/-- Formal witness of Astra Critique 2 (integer 3-shear non-isometry):
at exact `θ = π / 4` (`t = √2 - 1`, `s = √2 / 2`), the rounded integer 3-shear
maps `(1, 0) ↦ (1, 1)` with exact integer inverse `(1, 1) ↦ (1, 0)`, yet the
squared Euclidean norm doubles from `1 ^ 2 + 0 ^ 2 = 1` to `1 ^ 2 + 1 ^ 2 = 2`. -/
theorem int_three_shear_not_isometry :
    let t : ℝ := √2 - 1
    let s : ℝ := √2 / 2
    intThreeShear t s (1, 0) = (1, 1) ∧
    intInvThreeShear t s (1, 1) = (1, 0) ∧
    ((1 : ℤ) ^ 2 + 0 ^ 2 ≠ (1 : ℤ) ^ 2 + 1 ^ 2) := by
  have hsq2 : (√2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  have hlt2 : (1 : ℝ) < √2 := by
    nlinarith [Real.sqrt_nonneg 2]
  have hgt2 : √2 < 3 / 2 := by
    nlinarith [Real.sqrt_nonneg 2]
  have hround_t : round (√2 - 1) = 0 := by
    rw [round_eq, Int.floor_eq_iff]
    norm_num
    constructor <;> linarith
  have hround_s : round (√2 / 2) = 1 := by
    rw [round_eq, Int.floor_eq_iff]
    norm_num
    constructor <;> linarith
  refine ⟨?_, ?_, by decide⟩
  · simp [intThreeShear, intShearU, intShearV, hround_t, hround_s]
  · simp [intInvThreeShear, intInvShearU, intInvShearV, hround_t, hround_s]

/-- Planar rotation by angle `θ`. -/
def rotAngle (θ : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  rot2D (Real.cos θ) (Real.sin θ) p

/-- Composition of planar rotations adds angles. -/
theorem rotAngle_comp (θ₁ θ₂ : ℝ) (p : ℝ × ℝ) :
    rotAngle θ₁ (rotAngle θ₂ p) = rotAngle (θ₁ + θ₂) p := by
  apply Prod.ext <;> simp only [rotAngle, rot2D, Real.cos_add, Real.sin_add] <;> ring

/-- Iterating a rotation by `θ` exactly `n` times rotates by `n * θ`. -/
theorem rotAngle_iterate (θ : ℝ) (n : ℕ) (p : ℝ × ℝ) :
    (rotAngle θ)^[n] p = rotAngle ((n : ℝ) * θ) p := by
  induction n with
  | zero => simp [rotAngle, rot2D]
  | succ n ih =>
    rw [Function.iterate_succ_apply', ih, rotAngle_comp]
    have hadd : θ + (n : ℝ) * θ = ((n + 1 : ℕ) : ℝ) * θ := by
      push_cast
      ring
    rw [hadd]

/-- Formal witness of Astra Critique 3 (identity-shortcut annihilation):
at `θ = π / 24` (`7.5°`), `Real.cos (12 * θ) = 0`, so `12` rotations rotate
`(u, v) ↦ (-v, u)`—zeroing out the diagonal identity shortcut and annihilating
the mean readout of a symmetric embedding `(e, e)`. -/
theorem twelve_rotations_cancel_shortcut (u v e : ℝ) :
    let θ : ℝ := Real.pi / 24
    Real.cos (12 * θ) = 0 ∧
    (rotAngle θ)^[12] (u, v) = (-v, u) ∧
    (((rotAngle θ)^[12] (e, e)).1 + ((rotAngle θ)^[12] (e, e)).2) / 2 = 0 := by
  have h12 : (12 : ℝ) * (Real.pi / 24) = Real.pi / 2 := by ring
  have hcos : Real.cos (12 * (Real.pi / 24)) = 0 := by
    rw [h12, Real.cos_pi_div_two]
  have hsin : Real.sin (12 * (Real.pi / 24)) = 1 := by
    rw [h12, Real.sin_pi_div_two]
  have hrot : ∀ a b : ℝ, (rotAngle (Real.pi / 24))^[12] (a, b) = (-b, a) := by
    intro a b
    rw [rotAngle_iterate]
    norm_num [rotAngle, rot2D, hcos, hsin]
  refine ⟨hcos, hrot u v, ?_⟩
  rw [hrot e e]
  ring

/-- Formal witness of Astra Critique 4 (`(e, 0)` dead first-branch):
for any zero-preserving first branch (`layer.f 0 = 0`), initializing the two
rails asymmetrically as `(e, 0)` yields a dead first branch at Layer 0, leaving
rail `u` completely unchanged. -/
theorem asymmetric_zero_rail_dead_branch {A : Type*} [AddCommGroup A]
    (layer : LatticeLayer A) (hF0 : layer.f 0 = 0) (e : A) :
    latticeStep layer (e, 0) = (e, layer.g e) ∧
    (latticeStep layer (e, 0)).1 = e := by
  simp [latticeStep, hF0]

/-- Even with arbitrary direct cross-rail coupling `γf`, initializing at `(e, 0)`
with a zero-preserving branch `F 0 = 0` still leaves rail `u` untouched at Layer 0. -/
theorem asymmetric_zero_rail_crossRail_dead {d : ℕ}
    (αf αg γf γg : Fin d → ℝ) (F G : (Fin d → ℝ) → (Fin d → ℝ))
    (hF0 : F 0 = 0) (e : Fin d → ℝ) :
    (crossRailRealStep αf αg γf γg F G (e, 0)).1 = e := by
  funext i
  simp [crossRailRealStep, hF0]

end SO2ThreeShearAndCritiques

end Chord

end
