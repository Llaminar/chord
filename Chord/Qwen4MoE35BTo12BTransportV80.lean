-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.NGramMoEResidentMegakernelV80

/-!
# Chord v8.0 Module #60 — `Qwen4-35B-A3B` → `12B` L4-Resident Chord MoE + Tiered PLE Transport

Exact parameter/memory ledgers, `2:1` GDN V:K fiber & gauge-contraction transport,
logical-256 router-preserving MoE expert merging with coactivation variance decomposition,
Lagrange dual non-uniform allocation dominance, QSA key-box Dyadic pruning soundness,
tiered PLE cold-row and prefetch-capacity bounds with lossless BF16 storage accounting,
and expanded nine-member Hub bridge for
`Qwen/Qwen4-35B-A3B` → `12B` Option C (`34×72 + 6×64 + MTP 64`) L4-resident Chord MoE.

## Main results

* **Exact HF checkpoint, Option C student & L4/A100 admission ledgers (`ledger`, `admissionLedgers`).**
  Preserves all Part X scalar/byte counts verbatim (`56,823,261,843` total scalars,
  `56,823,261,808` learned BF16 params, `113,646,523,896 B` payload, `35,037,607,040` text
  backbone incl. PLE injection, `3,323,430,016` active text params, `11,988,699,008` Option C
  student core params excluding the external PLE table, `13,210,120,472 B` packed mixed-W8
  weights, `21,452,729,720 B ≤ 22 GB` L4 32K resident admission, `40,960,917,504 B ≤ 53 GB`
  lossless BF16 host PLE table, `44,853,231,616 B ≤ 53 GB` bounded host arena,
  `14,142,755,480 B` L4 streaming construction plan, `19,827,290,392 B` L4 selective `O6`
  healing plan, `20,763,635,992 B` rollback-safe `14 N` O6 plan, and `57,478,665,592 B` /
  `70,154,914,072 B` single-A100 reference plans).
* **PLE hash prime sieve (`sieve`, `primes`).** First 16 primes above `10,000,000`, global
  `512`-row alignment to `160,003,584` rows (`128 × 1,250,028`), and mathematical primality
  of every selected head vocabulary.
* **`2:1` GDN V:K fiber, gauge & contraction (`twoToOne`, `gdn`, `gdnContract`, `gdnUnroll`).**
  Exact 2-preimage V:K pairing, exact `128 × 128` recurrence/readout gauge covariance
  (`deltaGauge`), Householder-like non-expansive transition (`deltaContract`), and multi-step
  recurrence error unrolling (`deltaDefectBudget`).
* **Tiered PLE cold-row & prefetch-capacity bounds (`ple`).** At most 16 cold PLE rows per
  token and exact one-layer `V72.Port` overlap equivalence (`ple_j1_prefetch_iff`).
* **Logical-256 router-preserving merge & coactivation (`merge`, `mergeDeployedSupport`,
  `coactivationVariance`, `coactivationJensen`, `coactivationBound`, `routerMarginStable`).**
  Logical mass conservation, `≤ 8` mapped-image physical support (and deployed-support bound
  when `p` vanishes outside `T.image r`), exact hidden perturbation bound, conditional
  forward-KL upper bound, exact within-cluster coactivation variance decomposition, Jensen
  and combined coactivation-aware routed-output upper bounds, and 8th-vs-9th router-margin
  support stability.
* **Non-uniform Lagrange allocation (`dual`).** Exact dominance over feasible 40-layer
  comparator allocations (certifying global optimality once incumbent feasibility
  `∀ i, 8 ≤ (x i).val` is supplied).
* **Real-valued QSA key-box Dyadic pruning (`qsaBoxSound`, `qsaPruneExact`).** Sound
  axis-aligned coordinate-box upper bound for the 4-head ReLU QSA indexer score and exact
  top-`k` threshold exclusion (floating-point rounding enclosures remain a kernel-level
  implementation obligation).
* **Expanded 9-member Hub bridge (`pairReady`, `certify`, `bridge`, `expandedFamilyDistinct`).**
  Readiness, structural certification, realizable `HubModel`, deterministic 4-token suffix
  stability, and `Merge` across both Qwen4 source/student `HubSpec` witnesses and all 7
  concrete members of `DenseAttentionBridge.family` (`9` pairwise distinct Hub specs).

## Interpretation contract

* All memory, byte, and parameter results are exact integer identities over declared ledger
  formulas; no physical GPU allocator peak, Nsight roofline measurement, or trained
  checkpoint quality is claimed.
* `qsaBoxSound` and `qsaPruneExact` hold over exact real arithmetic (`ℝ`); deployed BF16/FP32
  kernels must add explicit rounding enclosures and preserve exact fallback.
* `DenseAttentionBridge.Certified` models generic summary costs rather than the specialized
  QSA box tree, so its asymptotic cost clause does not transfer directly to native QSA
  traversal.
-/

namespace Chord.V80.Qwen4MoE35BTo12BTransport
open Finset Chord Chord.V67 Chord.V70 Chord.V73 Chord.V73.DeepSeekV41
open ParetoHub DenseAttentionBridge ExecutableHub NGramMoEResident

/-! ## 1. Exact checkpoint, Option C student, and L4/A100 admission ledgers -/

/-- Total aligned PLE rows `128 * 1,250,028 = 160,003,584`. -/
def rows := 128 * 1250028

/-- Parameters of one routed SwiGLU expert `3 * 2048 * 512 = 3,145,728`. -/
def ex := 3 * 2048 * 512

/-- Parameters of one untied vocabulary table `248,320 * 2048`. -/
def emb := 248320 * 2048

/-- Non-expert parameters of one GDN sublayer (`30` main layers). -/
def gd := 2048 * (8192 + 2*4096 + 64) + 4*8192 + 192

/-- Non-expert parameters of one QSA attention + indexer sublayer (`10` main + `1` MTP). -/
def qa := 2048 * (3*4096 + 1024 + 640) + 768

/-- Hyper-Connection (HC) read/mix block parameters `8192 * 513`. -/
def rd := 8192 * 513

/-- Full HC rail group `rd + 4 * 8192`. -/
def gr := rd + 4*8192

/-- Shared expert + logical 256-way router + scalar gate parameters per MoE layer. -/
def sr := ex + 257*2048

/-- Non-table PLE injection parameters (`2048 * (8192 + 2048) + 7 * 8192`). -/
def inj := 2048 * (8192+2048) + 7*8192

/-- Fixed main text backbone parameters excluding routed experts and PLE injection. -/
def base := 2*emb + 30*gd + 10*qa + 80*gr + rd + 40*sr

/-- Fixed native MTP draft block parameters excluding its routed experts. -/
def draft := qa + 2*gr + rd + sr + 2*2048*2048 + 10240

/-- Full 40-layer main text trunk (`base + 40 * 256 * ex`). -/
def trunk := base + 40*256*ex

/-- Total learned BF16 parameters across text trunk, PLE injection/table, MTP, and vision (`446,571,248`). -/
def total := trunk + inj + rows*128 + draft + 256*ex + 446571248

/-- Learned core parameters of a compressed text + MTP student with `n` physical routed
experts (excludes the external `20,480,458,752`-param PLE table). -/
def student (n : ℕ) := base + inj + draft + n*ex

/-- Option C physical routed-expert count: `34×72 + 6×64 + MTP 64 = 2,896`. -/
def slots := 34*72 + 6*64 + 64

/-- Active text-only learned parameters per decoded token (`top-8` routed experts/layer). -/
def active := base + inj - emb + 4096 + 40*8*ex

/-- Declared mixed-W8 + protected-BF16 packed weight bytes for the Option C student, including
per-row BF16 scales, `280 B` I64 addressing buffers, and `41 * 256 B` logical alias maps. -/
def packed :=
  let n := 2*emb + 84*8192*512 + 11*13312*2048 + 2*2048*2048
  let s := 2*248320 + 84*(8192+256) + 11*11264 + 4096
  2*student 0 - n + 2*s + slots*(ex+6144) + 280 + 41*256

/-- Single version of recurrent/history state across `30` GDN layers and `11` QSA layers. -/
def hist := 30*(32*128*128*4 + 3*8192*2) + 9*8192*2 + 11*4*256*2 + 16

/-- Total declared L4 32K resident inference bytes: packed weights, `2²⁴` BF16 hot PLE rows,
`4 B`/row directory, 11-layer 32K BF16 KV + compressed keys, 6 history versions, 11 QSA
box trees (`1023` nodes × `256` FP32 coords), and `2 GiB` graph/scratch reservation. -/
def resident := packed + 16777216*256 + rows*4 + 11*2112*32768 + 6*hist + 11*1023*256*4 + 2147483648

/-- **Core checkpoint & Option C L4 admission ledger (Part X verbatim).** Verifies all 10
exact parameter/byte totals, the `2,899`/`2,900` 12B expert breakpoint, L4 `22 GB` / `24 GB`
inference admission, and `rows * 130 ≤ 53 GB` scaled-INT8 PLE host fit. -/
theorem ledger :
    [trunk, trunk + inj - 8192*2048 + 35, total, total+35, 2*total+280, active,
     student slots, packed, resident, rows*130] =
    [35016578176,35020829859,56823261808,56823261843,113646523896,3323430016,
     11988699008,13210120472,21452729720,20800465920] ∧
    student 2899 ≤ 12000000000 ∧ 12000000000 < student 2900 ∧
    resident ≤ 22000000000 ∧ 22000000000 ≤ 24000000000 ∧ rows*130 ≤ 53000000000 :=
  ⟨rfl, by decide, by decide, by decide, by decide, by decide⟩

/-- Main text backbone parameters including PLE injection, excluding PLE table (`35,037,607,040`). -/
def textBackbone := trunk + inj

/-- Lossless BF16 host PLE table payload `rows * 256 = 40,960,917,504 B`. -/
def hostPleBF16 := rows * 256

/-- Conservative L4 streaming construction GPU reservation (§21): `4p + 4F + 96d² + 10 GiB`
plus largest main layer (`1,744,392,856 B`, layer 1 incl. non-table PLE + `280 B` I64) and
72-expert BF16 output bank (`452,984,832 B`). -/
def l4Construct :=
  let GiB := 2^30
  let p := 134217728
  let F := 2 * 4096 * 2048 * 4
  let maxLayer := 2 * (gd + 2*gr + sr + 256*ex + inj) + 280
  4*p + 4*F + 96*2048*2048 + 10*GiB + maxLayer + 72*ex*2

/-- Selective main-arm trainable parameter count (§23.1): 40 routers, 40 shared gates,
80 HC injection matrices, 40 shared experts, and 8 rank-8 down adapters/layer (`156,057,600`). -/
def selectiveMainParams :=
  40*256*2048 + 40*2048 + 80*(8192*4) + 40*ex + 40*8*8*(2048+512)

/-- L4 selective `O6` (`8 N`) main-arm healing plan with `5 GiB` workspace (`19,827,290,392 B`). -/
def l4HealO6 := packed + 5 * 2^30 + 8 * selectiveMainParams

/-- Rollback-safe `14 N` `O6` main-arm healing plan on L4 (`20,763,635,992 B`). -/
def l4HealO6Rollback := packed + 5 * 2^30 + 14 * selectiveMainParams

/-- Single-A100 32K reference inference bytes with full BF16 PLE resident on GPU (`57,478,665,592 B`). -/
def a100Infer :=
  packed + hostPleBF16 + 11*2112*32768 + 6*hist + 11*1023*256*4 + 2147483648

/-- Single-A100 selective `O6` healing plan with full BF16 PLE + `10 GiB` workspace (`70,154,914,072 B`). -/
def a100Heal := packed + hostPleBF16 + 10 * 2^30 + 8 * 655807232

/-- **Extended streaming, O6 healing, and lossless BF16 PLE admission ledgers (§§21, 23, 26).**
Verifies exact text-backbone count, `40.96 GB ≤ 53 GB` lossless BF16 host PLE fit (plus
bounded host arena `44.85 GB ≤ 53 GB` decimal and `≤ 53 GiB` binary), `14.14 GB ≤ 22 GB` L4
streaming construction,
`19.83 GB` / `20.76 GB ≤ 22 GB` L4 selective `O6` healing (standard and rollback-safe),
full `8 N` student O6 overflow above `76 GB` A100 cap, and A100 reference inference/healing fits. -/
theorem admissionLedgers :
    textBackbone = 35037607040 ∧
    hostPleBF16 = 40960917504 ∧
    hostPleBF16 ≤ 53000000000 ∧
    (4*134217728 + 2*(2*4096*2048*4) + 3*2^30) + hostPleBF16 = 44853231616 ∧
    44853231616 ≤ 53000000000 ∧
    44853231616 ≤ 53 * 2^30 ∧
    l4Construct = 14142755480 ∧ l4Construct ≤ 22000000000 ∧
    selectiveMainParams = 156057600 ∧
    l4HealO6 = 19827290392 ∧ l4HealO6 ≤ 22000000000 ∧
    l4HealO6Rollback = 20763635992 ∧ l4HealO6Rollback ≤ 22000000000 ∧
    8 * student slots = 95909592064 ∧ 76000000000 < 8 * student slots ∧
    a100Infer = 57478665592 ∧ a100Infer ≤ 76000000000 ∧
    a100Heal = 70154914072 ∧ a100Heal ≤ 76000000000 := by decide

/-! ## 2. PLE prime sieve and exact primality -/

/-- First 16 prime offsets `j` such that `10,000,000 + j` is prime (16 PLE hash heads). -/
def offsets := [19,79,103,121,139,141,169,189,223,229,247,253,261,271,303,339]

/-- Exact sieve verification of `offsets` and `512`-row alignment to `rows = 160,003,584`. -/
theorem sieve :
    ((List.range 340).filter fun j => Qwen38FlashNext.trial (10000000+j) 12 2) = offsets ∧
    (160000000 + offsets.foldl Nat.add 0 + 511) / 512 * 512 = rows := ⟨by decide, rfl⟩

/-- Every selected PLE head vocabulary `10,000,000 + j` (`j ∈ offsets`) is mathematically prime. -/
theorem primes (j : ℕ) (h : j ∈ offsets) : Nat.Prime (10000000+j) := by
  rw [← sieve.1, List.mem_filter, List.mem_range, Qwen38FlashNext.trial_spec] at h
  rw [Nat.prime_def_lt']
  refine ⟨by omega, fun m hm lt dvd => ?_⟩
  by_cases small : m < 2 + 2^12
  · exact h.2 m hm small (Nat.mod_eq_zero_of_dvd dvd)
  obtain ⟨k,hk⟩ := dvd
  have lo : 2 ≤ k := by
    by_contra! bad
    interval_cases k <;> omega
  have hi : k < 2 + 2^12 := by nlinarith [h.1]
  exact h.2 k lo hi (Nat.mod_eq_zero_of_dvd ⟨m, hk.trans (Nat.mul_comm _ _)⟩)

/-! ## 3. `2:1` GDN V:K fiber, gauge covariance, contraction, and tiered PLE prefetch -/

noncomputable section

/-- **2:1 GDN V:K head pairing.** Each of the 16 key heads `j : Fin 16` has exactly two
value-head preimages `{2j, 2j+1}` among `Fin 32`. -/
theorem twoToOne (j : Fin 16) : (univ.filter fun i : Fin 32 => i.val / 2 = j.val).card = 2 := by
  have h : (univ.filter fun i : Fin 32 => i.val / 2 = j.val) =
      ({⟨2*j.val, by omega⟩, ⟨2*j.val + 1, by omega⟩} : Finset (Fin 32)) := by
    ext i
    simp only [mem_filter, mem_univ, true_and, mem_insert, mem_singleton, Fin.ext_iff]
    omega
  rw [h]
  simp [Fin.ext_iff]

/-- **Exact `128 × 128` GDN recurrence and readout gauge covariance** (`deltaGauge`): under
orthogonal key map `Vᵀ V = I` and value map `U`, the updated state transforms as `U Y Vᵀ`
and the readout as `U (Y q)`. -/
theorem gdn (S U V : Rect 128 128) (hV : V.transpose * V = 1)
    (q k v : Fin 128 → ℝ) (a b : ℝ) :
    let step := Qwen38FlashNext.gdnNext (dv := 128) (dk := 128)
    let Y := step S k v a b
    let Y' := step (U * S * V.transpose) (V.mulVec k) (U.mulVec v) a b
    Y' = U * Y * V.transpose ∧ Y'.mulVec (V.mulVec q) = U.mulVec (Y.mulVec q) :=
  Qwen38FlashNext.deltaGauge S U V hV q k v a b

/-- **128-dim GDN Householder-like non-expansive transition** (`deltaContract`): whenever
`0 ≤ β * normSq k ≤ 2` (with Euclidean `normSq k = ∑ i, (k i)²`, not Lean's function sup
norm), the transition operator `I - β k kᵀ` satisfies `opNormRect ≤ 1`. -/
theorem gdnContract (k : Fin 128 → ℝ) (β : ℝ)
    (hlo : 0 ≤ β * normSq k) (hhi : β * normSq k ≤ 2) :
    opNormRect (1 - Matrix.of fun i j => β * k i * k j) ≤ 1 :=
  Qwen38FlashNext.deltaContract k β hlo hhi

/-- **Multi-step GDN recurrent perturbation unrolling** (`deltaDefectBudget`): any scalar
error sequence obeying `e 0 ≤ e0` and `e (t+1) ≤ α t * e t + b t` with `0 ≤ α t` stays
bounded by `transportBudget α b e0 T`. -/
theorem gdnUnroll (e α b : ℕ → ℝ) (e0 : ℝ) (T : ℕ)
    (hα : ∀ t, 0 ≤ α t) (h0 : e 0 ≤ e0) (hstep : ∀ t, e (t + 1) ≤ α t * e t + b t) :
    e T ≤ V70.transportBudget α b e0 T :=
  Qwen38FlashNext.deltaDefectBudget e α b e0 T hα h0 hstep

/-- **Tiered PLE cold-row and prefetch-capacity bound.** Any 16-head PLE lookup minus the
resident `hot` set triggers at most 16 cold row fetches, and one-layer prefetch feasibility
equals port capacity (`ple_j1_prefetch_iff`). Lookup-value equivalence under tiering
additionally requires matching hot/backing table contents (`Qwen38FlashNext.pleLossless`). -/
theorem ple (key : Fin 16 → Fin 128 × Fin 1250028) (hot : Finset (Fin 128 × Fin 1250028))
    (A Q τ g : ℕ) (hq : 0 < Q) (ht : 0 < τ) (hg : 0 < g) :
    let k := (univ.image key \ hot).card
    let s : V72.Port := ⟨1,1,A,k,Q,τ,g,hq,ht,hg⟩
    k ≤ 16 ∧ (V72.fits s ↔ V72.cap s) := by
  intro k s
  refine ⟨(card_le_card sdiff_subset).trans (card_image_le.trans ?_), ?_⟩
  · simp
  · exact Qwen38FlashNext.ple_j1_prefetch_iff A k Q τ g hq ht hg

/-! ## 4. Logical-256 router-preserving merge, coactivation variance, and Lagrange dual -/

/-- Logical-256 router-preserving MoE merge contract for a hub `H`: for every top-8 active
set `T`, physical map `r : Fin 256 → Fin E`, weights `w, p`, and expert outputs `f, g`,
the mapped image of the selected logical experts satisfies `(T.image r).card ≤ 8`, logical
mass is conserved (`∑ m = ∑ w`), hidden defect is bounded by `B`, and any `L`-Lipschitz
oscillation yields the conditional forward-KL upper bound `klSoftmax z (z + u) ≤ (L B)² / 8`
(deployed support of `p` is bounded separately by `mergeDeployedSupport` when `p` vanishes
outside `T.image r`). -/
def Merge (H : HubSpec) (hv : 0 < H.vocab) : Prop :=
  ∀ (E : ℕ) (T : Finset (Fin 256)) (r : Fin 256 → Fin E)
    (w : Fin 256 → ℝ) (p : Fin E → ℝ) (f : Fin 256 → Vec H.d) (g : Fin E → Vec H.d)
    (z u : Fin H.vocab → ℝ) (L : ℝ), T.card = 8 → 0 ≤ L →
    let m := fun j => ∑ i ∈ T with r i = j, w i
    let d := (∑ i ∈ T, w i • f i) - ∑ j, p j • g j
    let B := (∑ i ∈ T, |w i| * ‖f i - g (r i)‖) + ∑ j, |m j - p j| * ‖g j‖
    (T.image r).card ≤ 8 ∧ (∑ j, m j) = ∑ i ∈ T, w i ∧ ‖d‖ ≤ B ∧
    (osc hv u ≤ L * ‖d‖ → klSoftmax z (z + u) ≤ (L * B)^2 / 8)

/-- Every hub specification with positive vocabulary satisfies `Merge H hv`. -/
theorem merge (H : HubSpec) (hv : 0 < H.vocab) : Merge H hv := by
  intro E T r w p f g z u L hT hL m d B
  have eq : (∑ j, m j • g j) = ∑ i ∈ T, w i • g (r i) := by
    rw [← sum_fiberwise T r (fun i => w i • g (r i))]
    refine sum_congr rfl fun j _ => ?_
    unfold m
    rw [sum_smul]
    exact sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]
  have hd : ‖d‖ ≤ B := by
    have he : d = (∑ i ∈ T, w i • (f i - g (r i))) + ∑ j, (m j - p j) • g j := by
      simp only [d, smul_sub, sub_smul, sum_sub_distrib, eq, sub_add_sub_cancel]
    rw [he]
    refine (norm_add_le _ _).trans ?_
    unfold B
    apply add_le_add <;> refine (norm_sum_le _ _).trans ?_ <;> simp only [norm_smul, Real.norm_eq_abs, le_refl]
  refine ⟨card_image_le.trans hT.le, sum_fiberwise T r w, hd, fun ho => ?_⟩
  refine ((fisher_hoeffding_sandwich hv z u).2.trans (min_le_right _ _)).trans ?_
  exact div_le_div_of_nonneg_right
    (pow_le_pow_left₀ (osc_nonneg hv u) (ho.trans (mul_le_mul_of_nonneg_left hd hL)) 2) (by norm_num)

/-- **Exact coactivation variance decomposition (§9.2).** For any finite routing cluster map
`r : Fin 256 → Fin E`, nonnegative weights `α` on `T`, and conditional aggregate target
`μ c = (∑_{i ∈ T, r i = c} α i)⁻¹ • ∑_{i ∈ T, r i = c} α i • y i` (zero on zero-mass
clusters), the weighted representative distortion equals the cluster-aggregate error plus the
within-cluster coactivation variance. -/
theorem coactivationVariance {d E : ℕ} (T : Finset (Fin 256)) (r : Fin 256 → Fin E)
    (α : Fin 256 → ℝ) (hα : ∀ i ∈ T, 0 ≤ α i)
    (y : Fin 256 → Vec d) (yHat : Fin E → Vec d) :
    let β := fun c : Fin E => ∑ i ∈ T with r i = c, α i
    let μ := fun c : Fin E => (β c)⁻¹ • ∑ i ∈ T with r i = c, α i • y i
    (∑ i ∈ T, α i * ‖y i - yHat (r i)‖ ^ 2) =
      (∑ c : Fin E, β c * ‖μ c - yHat c‖ ^ 2) +
      (∑ i ∈ T, α i * ‖y i - μ (r i)‖ ^ 2) := by
  intro β μ
  rw [← sum_fiberwise T r (fun i => α i * ‖y i - yHat (r i)‖ ^ 2),
      ← sum_fiberwise T r (fun i => α i * ‖y i - μ (r i)‖ ^ 2),
      ← sum_add_distrib]
  refine sum_congr rfl fun c _ => ?_
  have h1 : (∑ i ∈ T with r i = c, α i * ‖y i - yHat (r i)‖ ^ 2) =
      ∑ i ∈ T with r i = c, α i * ‖y i - yHat c‖ ^ 2 :=
    sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]
  have h2 : (∑ i ∈ T with r i = c, α i * ‖y i - μ (r i)‖ ^ 2) =
      ∑ i ∈ T with r i = c, α i * ‖y i - μ c‖ ^ 2 :=
    sum_congr rfl fun i hi => by rw [(mem_filter.mp hi).2]
  rw [h1, h2]
  let S : Finset (Fin 256) := T.filter fun i => r i = c
  rcases eq_or_lt_of_le (sum_nonneg (s := S) fun i hi => hα i (mem_filter.mp hi).1) with h0 | hpos
  · have hzero : ∀ i ∈ S, α i = 0 :=
      (sum_eq_zero_iff_of_nonneg fun i hi => hα i (mem_filter.mp hi).1).mp h0.symm
    have hs1 : (∑ i ∈ T with r i = c, α i * ‖y i - yHat c‖ ^ 2) = 0 :=
      sum_eq_zero fun i hi => by rw [hzero i hi, zero_mul]
    have hs2 : (∑ i ∈ T with r i = c, α i * ‖y i - μ c‖ ^ 2) = 0 :=
      sum_eq_zero fun i hi => by rw [hzero i hi, zero_mul]
    have hβ0 : β c = 0 := h0.symm
    rw [hs1, hs2, hβ0, zero_mul, add_zero]
  · have hproj := (V71.ssd_fiber_projection S α y
      (fun i hi => hα i (mem_filter.mp hi).1) hpos (yHat c)).1
    change _ = β c * ‖μ c - yHat c‖ ^ 2 + _
    linarith

/-- **Normalized coactivation Jensen bound (§9.2).** For nonnegative cluster weights `β`
summing to `1`, the squared norm of the aggregate routed error is at most the weighted sum
of per-cluster squared norms `∑ β c * ‖μ c - yHat c‖²`. -/
theorem coactivationJensen {d E : ℕ} (β : Fin E → ℝ) (hβ : ∀ c, 0 ≤ β c)
    (hsum : ∑ c, β c = 1) (μ yHat : Fin E → Vec d) :
    ‖∑ c, β c • (μ c - yHat c)‖ ^ 2 ≤ ∑ c, β c * ‖μ c - yHat c‖ ^ 2 := by
  let u : Fin E → Vec d := fun c => μ c - yHat c
  have hnorm : ‖∑ c, β c • u c‖ ≤ ∑ c, β c * ‖u c‖ := by
    refine (norm_sum_le _ _).trans ?_
    refine sum_le_sum fun c _ => ?_
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hβ c)]
  have hsq : ‖∑ c, β c • u c‖ ^ 2 ≤ (∑ c, β c * ‖u c‖) ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hnorm 2
  refine hsq.trans ?_
  have hcs := sum_mul_sq_le_sq_mul_sq (univ : Finset (Fin E))
    (fun c => Real.sqrt (β c)) (fun c => Real.sqrt (β c) * ‖u c‖)
  have hl : (∑ c : Fin E, Real.sqrt (β c) * (Real.sqrt (β c) * ‖u c‖)) =
      ∑ c : Fin E, β c * ‖u c‖ := by
    refine sum_congr rfl fun c _ => ?_
    rw [← mul_assoc, Real.mul_self_sqrt (hβ c)]
  have hr1 : (∑ c : Fin E, Real.sqrt (β c) ^ 2) = 1 := by
    rw [← hsum]
    exact sum_congr rfl fun c _ => Real.sq_sqrt (hβ c)
  have hr2 : (∑ c : Fin E, (Real.sqrt (β c) * ‖u c‖) ^ 2) =
      ∑ c : Fin E, β c * ‖u c‖ ^ 2 := by
    refine sum_congr rfl fun c _ => ?_
    rw [mul_pow, Real.sq_sqrt (hβ c)]
  rw [hl, hr1, hr2, one_mul] at hcs
  exact hcs

/-- **Deployed-support corollary for `Merge`.** Whenever the deployed physical weights `p`
vanish outside the mapped image `T.image r` of an 8-expert logical support `T`, the active
deployed support `{j | p j ≠ 0}` has cardinality at most `8`. -/
theorem mergeDeployedSupport {E : ℕ} (T : Finset (Fin 256)) (r : Fin 256 → Fin E)
    (p : Fin E → ℝ) (hT : T.card = 8) (hsupp : ∀ j ∉ T.image r, p j = 0) :
    (univ.filter fun j : Fin E => p j ≠ 0).card ≤ 8 := by
  have hsub : (univ.filter fun j : Fin E => p j ≠ 0) ⊆ T.image r := by
    intro j hj
    by_contra hnot
    exact (mem_filter.mp hj).2 (hsupp j hnot)
  exact (card_le_card hsub).trans (card_image_le.trans hT.le)

/-- **Combined coactivation-aware routed error bound (§9.2).** For normalized nonnegative
weights `α` on `T` (`∑_{i ∈ T} α i = 1`), the squared norm of the aggregate routed error
is at most the weighted representative distortion minus the within-cluster coactivation
variance. -/
theorem coactivationBound {d E : ℕ} (T : Finset (Fin 256)) (r : Fin 256 → Fin E)
    (α : Fin 256 → ℝ) (hα : ∀ i ∈ T, 0 ≤ α i) (hsum : ∑ i ∈ T, α i = 1)
    (y : Fin 256 → Vec d) (yHat : Fin E → Vec d) :
    let β := fun c : Fin E => ∑ i ∈ T with r i = c, α i
    let μ := fun c : Fin E => (β c)⁻¹ • ∑ i ∈ T with r i = c, α i • y i
    ‖∑ c, β c • (μ c - yHat c)‖ ^ 2 ≤
      (∑ i ∈ T, α i * ‖y i - yHat (r i)‖ ^ 2) -
      (∑ i ∈ T, α i * ‖y i - μ (r i)‖ ^ 2) := by
  intro β μ
  have hβ : ∀ c : Fin E, 0 ≤ β c :=
    fun c => sum_nonneg fun i hi => hα i (mem_filter.mp hi).1
  have hβsum : ∑ c : Fin E, β c = 1 := (sum_fiberwise T r α).trans hsum
  have hvar := coactivationVariance T r α hα y yHat
  have hjen := coactivationJensen β hβ hβsum μ yHat
  linarith

/-- **Router-margin support stability (§14).** Whenever every selected expert `i ∈ T` beats
every unselected expert `j ∉ T` in teacher router logits `s` by strictly more than `2 δ`,
any perturbed router logits `s'` within `ℓ∞` radius `δ` preserve strict separation of `T`. -/
theorem routerMarginStable {n : ℕ} (T : Finset (Fin n)) (s s' : Fin n → ℝ) (δ : ℝ)
    (hpert : ∀ k, |s' k - s k| ≤ δ)
    (hgap : ∀ i ∈ T, ∀ j ∉ T, 2 * δ < s i - s j) :
    ∀ i ∈ T, ∀ j ∉ T, s' j < s' i := by
  intro i hi j hj
  have hi' := (abs_le.mp (hpert i)).1
  have hj' := (abs_le.mp (hpert j)).2
  linarith [hgap i hi j hj]

/-- **Lagrange dual non-uniform allocation dominance (Part X verbatim).** Any 40-layer
expert allocation `x` minimizing the Lagrangian `loss i + p * slots` (`p ≥ 0`) over
`j ≥ 8` dominates every comparator `y` with `≥ 8` experts/layer and total budget `≤ ∑ x`
(incumbent feasibility `∀ i, 8 ≤ (x i).val` is supplied separately when certifying global
optimality over feasible allocations). -/
theorem dual (x y : Fin 40 → Fin 257) (loss : Fin 40 → Fin 257 → ℝ) (p : ℝ) (hp : 0 ≤ p)
    (hy : ∀ i, 8 ≤ (y i).val) (budget : (∑ i, (y i).val) ≤ ∑ i, (x i).val)
    (opt : ∀ i j, 8 ≤ j.val → loss i (x i) + p * (x i).val ≤ loss i j + p * j.val) :
    (∑ i, loss i (x i)) ≤ ∑ i, loss i (y i) := by
  have s := sum_le_sum (s := univ) fun i _ => opt i (y i) (hy i)
  simp only [sum_add_distrib, ← mul_sum, ← Nat.cast_sum] at s
  exact le_of_add_le_add_right (s.trans (add_le_add le_rfl
    (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr budget) hp)))

/-! ## 5. Exact real-valued QSA key-box Dyadic pruning soundness (§13.1) -/

/-- Exact 4-head ReLU QSA indexer score `(1 / √128) ∑_h max 0 (q_h · k)` over `ℝ`. -/
def qsaScore (q : Fin 4 → Fin 128 → ℝ) (k : Fin 128 → ℝ) : ℝ :=
  (Real.sqrt 128)⁻¹ * ∑ h : Fin 4, max 0 (∑ j : Fin 128, q h j * k j)

/-- Axis-aligned box upper bound `(1 / √128) ∑_h max 0 (∑_j (q⁺_hj u_j + q⁻_hj l_j))` over `ℝ`
(exact real arithmetic; deployed floating-point kernels must separately supply explicit
rounding enclosures and exact fallback). -/
def qsaBoxBound (q : Fin 4 → Fin 128 → ℝ) (l u : Fin 128 → ℝ) : ℝ :=
  (Real.sqrt 128)⁻¹ *
    ∑ h : Fin 4, max 0 (∑ j : Fin 128, (max (q h j) 0 * u j + min (q h j) 0 * l j))

/-- **QSA box-bound soundness (§13.1).** For every key `k` inside the axis-aligned box
`l j ≤ k j ≤ u j`, the exact 4-head ReLU QSA indexer score is bounded above by `qsaBoxBound`. -/
theorem qsaBoxSound (q : Fin 4 → Fin 128 → ℝ) (l u k : Fin 128 → ℝ)
    (hlo : ∀ j, l j ≤ k j) (hhi : ∀ j, k j ≤ u j) :
    qsaScore q k ≤ qsaBoxBound q l u := by
  unfold qsaScore qsaBoxBound
  refine mul_le_mul_of_nonneg_left (sum_le_sum fun h _ => ?_) (inv_nonneg.mpr (Real.sqrt_nonneg _))
  refine max_le_max le_rfl (sum_le_sum fun j _ => ?_)
  rcases le_total 0 (q h j) with hq | hq
  · rw [max_eq_left hq, min_eq_right hq, zero_mul, add_zero]
    exact mul_le_mul_of_nonneg_left (hhi j) hq
  · rw [max_eq_right hq, min_eq_left hq, zero_mul, zero_add]
    exact mul_le_mul_of_nonpos_left (hlo j) hq

/-- **Sound QSA box-tree pruning (§13.1).** If a node's box upper bound lies strictly below
threshold `τ`, then every key `k` enclosed in the node scores strictly below `τ` and can
never displace a top-`k` element scoring `≥ τ` (over exact real arithmetic). -/
theorem qsaPruneExact (q : Fin 4 → Fin 128 → ℝ) (l u k : Fin 128 → ℝ) (τ : ℝ)
    (hlo : ∀ j, l j ≤ k j) (hhi : ∀ j, k j ≤ u j) (hprune : qsaBoxBound q l u < τ) :
    qsaScore q k < τ :=
  lt_of_le_of_lt (qsaBoxSound q l u k hlo hhi) hprune

/-! ## 6. Qwen4 HubSpec witnesses and expanded nine-member Hub bridge -/

open AdaptiveRetrieval Filter Asymptotics

/-- Concrete `HubSpec` witnesses for Qwen4-35B source (`src = true`, 256 routed experts,
`.qsa` attention) and Option C 12B student (`src = false`, `6×64 + 34×72` routed experts,
`.dyadic` attention), both with 4 HC rails, `d = 2048`, `vocab = 248,320`, 30 GDN + 10
attention layers, and the `160,003,584`-row PLE external table. -/
def hub (src : Bool) : HubSpec :=
  ⟨4,2048,248320,10, (List.range 40).flatMap fun i =>
    [if i%4 = 3 then .readKV (if src then .qsa else .dyadic) else .delta 1 32 128 128,
     .feature ⟨if src then 256 else if i < 6 then 64 else 72,8,1,2048,512,false⟩],
    [⟨1,rows,128,128,rows⟩],false,248320,[],1,4096,true⟩

/-- **Both Qwen4 Hub witnesses are ready** with exact main-body private FFN counts
(`40 * 256 * ex` source, `(slots - 64) * ex` student) and student shape `[30, 10, 62914560, 20480458752]`. -/
theorem pairReady :
    ready (hub true) = true ∧ ready (hub false) = true ∧
    privateFF (hub true) false = 40*256*ex ∧ privateFF (hub false) false = (slots-64)*ex ∧
    shape (hub false) = [30,10,62914560,20480458752] :=
  ⟨by decide, by decide, by decide, by decide, by decide⟩

/-- **General ready-Hub structural certification.** Every ready `HubSpec` satisfies
`DenseAttentionBridge.Certified H` (generic transport, ledger, and asymptotic subquadratic
package; note that native QSA box-tree traversal has separate summary costs). -/
theorem certify (H : HubSpec) (ok : ready H = true) : Certified H := by
  refine ⟨transport H ok, ?_, fun _ => bytesBound _ _ _ _, fun B b k hb => ?_⟩
  · intro p h v
    refine ⟨fun b acc hb hl hu hm => (DL04 H p h v ok b acc hb hl hu hm).1,
      (DL04 H p h v ok (fun _ => 0) (fun _ => 0) (fun _ _ => le_rfl) (fun _ _ => le_rfl)
        (fun _ _ => zero_le_one) (fun _ _ _ => rfl)).2,
      fun _ _ => (DL03 p h v _ _ _).mp le_rfl⟩
  · have h : (fun _t : ℕ => (B : ℝ)) =o[atTop] (fun t => (t : ℝ)) :=
      (isLittleO_const_id_atTop (B : ℝ)).natCast_atTop
    exact (eventuallyFaster (fun _ => B) b k hb h).1.const_mul_left _

/-- **Expanded nine-member Hub bridge (Part X verbatim).** Extends readiness, structural
`Certified H`, realizable `HubModel H`, deterministic 4-token suffix `stable H`, and the
logical-256 `Merge H hv` contract across both Qwen4 source/student witnesses and all 7
members of `DenseAttentionBridge.family` (leaving `family` itself unchanged). -/
theorem bridge : ∀ H ∈ hub true :: hub false :: family, ready H = true ∧
    Certified H ∧ Nonempty (HubModel H) ∧ stable H ∧ ∃ hv, Merge H hv := by
  intro H h
  have ext (G : HubSpec) (ok : ready G = true) :
      ready G = true ∧ Certified G ∧ Nonempty (HubModel G) ∧ stable G :=
    ⟨ok, certify G ok, readyRealizable G ok, stableHub G⟩
  have b : ready H = true ∧ Certified H ∧ Nonempty (HubModel H) ∧ stable H := by
    rcases List.mem_cons.mp h with rfl|h
    · exact ext _ pairReady.1
    rcases List.mem_cons.mp h with rfl|h
    · exact ext _ pairReady.2.1
    obtain ⟨o,c,_,m,s,_⟩ := sevenUnifiedNGramHealBridge H h
    exact ⟨o,c,m,s⟩
  obtain ⟨o,c,m,s⟩ := b
  exact ⟨o,c,m,s,_,merge H (lt_trans zero_lt_one (dimensions o).2.2.1)⟩

/-- **Nine-member distinctness.** The expanded list `hub true :: hub false :: family` has
exact length `9` with pairwise distinct `HubSpec` records. -/
theorem expandedFamilyDistinct :
    (hub true :: hub false :: family).length = 9 ∧
    (hub true :: hub false :: family).Nodup := by
  refine ⟨rfl, List.Nodup.of_map
    (fun H : HubSpec => (H.d, H.banks, H.head, privateFF H false)) ?_⟩
  decide

end
end Chord.V80.Qwen4MoE35BTo12BTransport
