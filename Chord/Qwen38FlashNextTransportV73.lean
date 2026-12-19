-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.SubquadraticGroupedPagedV73
import Chord.DeepSeekAndHealingBoundsV71
import Chord.NGramTrainingBoundsV72
import Chord.Sub5PctCompressionOptimalityV73
import Chord.VocabCompressionOptimalityV73
import Chord.ATGWeightTransportV70
import Chord.CompileTimeSwiGLUOptimalityV73

/-!
# Chord v7.3 — Qwen3.8-Flash-Next (`qwen4_exp`) ATG Transport, Compression & Certified Bounds

This standalone module formalizes the exact-real, spectral, combinatorial, and exact-integer
mathematical contracts for compiling and transpiling `Qwen/Qwen3.8-Flash-Next`
(`model_type = "qwen4_exp"`) into Chord v7.3 (`trustLevel = 0`, zero unproved placeholders,
standard Lean/Mathlib axioms only; the four computational ledgers `ledger`, `primeLedger`,
`flopsLedger`, and `macroblock_schedule_exact` are kernel-checked via `decide` with ZERO axiom
dependencies):

1. **§1. Exact Architecture, Prime-Offset, Parameter, Cache & FLOP Ledgers (`ledger`, `primeLedger`,
   `trial_spec`, `offsets_all_prime`, `flopsLedger`, `macroblock_schedule_exact`):**
   - Axiom-free integer verification of the arithmetic parameter, byte, active-parameter, MAC,
     KV-cache, and Convention B FLOP formulas (`179,999,981,424` total parameters,
     `359,999,963,128` BF16 + 35×Int64 bytes, `125,710,814,080` backbone, `51,200,245,760`
     128-shard PLE table + `32,839,680` PLE injection, `2,607,150,848` MTP, `448,931,056` Vision,
     `6,671,300,480` active parameters, `6,670,254,080` MACs, and `12 × (3 + 1)` layer counts).
   - Axiom-free sieve check `primeLedger` plus formal proof `trial_spec` & `offsets_all_prime`
     establishing `Nat.Prime (20000000 + δ)` for all `16` listed offsets `δ ∈ offsets`.
2. **§2. Gated DeltaNet (`36` Layers) Structural Transport, 3:1 Broadcast, State Gauge & Contraction
   (`broadcast`, `broadcast_fiber`, `deltaGauge`, `deltaContract`, `deltaDefectBudget`):**
   - Exact `3:1` V:K head broadcast (`16` key heads → `48` value heads, exact 3-element fibers).
   - State-space gauge equivariance `S' = U S Vᵀ` under `Vᵀ V = I` (`q' = V q, k' = V k, v' = U v`).
   - Operator-norm contraction `‖I - β k kᵀ‖_op ≤ 1` for `0 ≤ β ‖k‖² ≤ 2` and conditional scalar
     recurrent perturbation unrolling via `Chord.V70.transportBudget_unroll_and_ATG_drift`.
3. **§3. Qwen Sparse Attention (`12` Layers) → Chord v7.3 `O(T log T)` Dyadic `grouped_paged`
   (`aligned`, `pairSum`, `qsaMaskCard`, `qsaOmissionTV`, `qsaOmissionKL`, `qsaIndexMassBound`,
   `qsaGroupedCert`, `cutBound`, `gate`, `qsaGroupedGate`):**
   - Relative `4`-token microblock alignment (`aligned`), exact causal indexer pair sum (`pairSum`),
     and arithmetic selected-token bound `4 * min 512 (t / 4) + t % 4 ≤ 2051` (`qsaMaskCard`).
   - Exact QSA sparse-vs-dense omission identities `TV(p, p^A) = η` (for nonnegative normalized `p`
     with strictly positive retained mass `∑_{i ∈ A} p_i > 0`) and `KL(p^A ‖ p) = -log(1 - η) ≥ 0`
     (for nonnegative normalized `p`, nonempty `A`, and strictly positive retained entries
     `∀ i ∈ A, 0 < p_i`), `V71.index_mass_bound` specialization, triangle composition with
     `Subquadratic.ratio_bridge` (`qsaGroupedCert`), `hierPolicy` cover bound (`cutBound`), sigmoid
     output-gate contraction (`gate`), and multi-head output-projection norm bound (`qsaGroupedGate`).
4. **§4. Four-Stream Gated Residual (`hc_count = 4, hc_lowrank = 320`) Multi-Rail Transport
   (`grReadNorm`, `grWriteReadNorm`, `grIdentityMixing`, `grMajorant`, `residualProjection`):**
   - Exact frozen-gate read norm with attainment (`grReadNorm`), exact rank-one operator-norm
     equality `opNormRect ((1/4) p aᵀ) = ‖p‖₂ ‖a‖₂ / 4` (`grWriteReadNorm`), exact Birkhoff
     `opNormRect (1 : Rect 4 4) = 1` (`grIdentityMixing`), conditional 96-sublayer multi-rail
     majorant (`grMajorant`), and Frobenius operator-norm bound (`residualProjection`).
5. **§5. `512`-Expert SwiGLU MoE (`top-10 + 1 shared`, `f = 640`) Transport (`route10`,
   `expertClusterBound`, `expertCapacityFloor`):**
   - Exact top-10 router set preservation among `Fin 512` experts (`V71.topk_margin`),
     router-weighted cluster merge bound (`V71.router_merge`), and fractional-capacity tail floor
     (`V71.expert_energy_tail`).
6. **§6. Layer-2 (0-Based `layers.1`) PLE N-Gram Table → SSD-Backed N-Gram Memory (`pref`,
   `ple_j1_prefetch_iff`, `pleTopCPinning`, `pleLossless`, `pleRailEquivariance`):**
   - Exact asynchronous NVMe prefetch zero-stall equivalence `V72.fits s ↔ V72.cap s` plus explicit
     `j = 1` instantiation (`ple_j1_prefetch_iff`), global static top-`C` Zipf RAM pinning
     optimality (`pleTopCPinning`), conditional lossless RAM+NVMe lookup (`pleLossless`), and
     algebraic rail-permutation equivariance & norm invariance of gated 4-stream PLE injection
     (`pleRailEquivariance`).
7. **§7. Untied `V = 248,320` Vocabulary Transport (`independentInputEY`, `independentOutputBias`,
   `untiedFeasibleDominance`):**
   - Independent frequency-weighted input Eckart–Young optimality (`V73.Vocab.weightedEY`),
     independent head-preserving output tail marginal bias KL non-increase with nonnegative
     `D_coarse` drop (`V73.Sub5.tail_marginal_bias_kl_drop`), and non-tautological `IsLeast`
     feasible-set dominance of decoupled untied pairs over tied vocabularies (`untiedFeasibleDominance`).
8. **§8. Sharp Fisher Sandwich, Pinsker, MTP Acceptance, Observable KL Floor, Vision Gauge &
   Conditional End-to-End Upper Certificates (`cMinus`, `cPlus`, `cMinus_ge_half_exp_neg`,
   `cPlus_le_half_exp_pos`, `fisherSharpSandwich`, `pinskerFinite`, `mtpAcceptance`,
   `observableFloor`, `visionProjectorGauge`, `propagate`, `terminal`, `absorb`, `postBiasCert`,
   `onlyQSA`, `exactTransportZero`):**
   - Exact closed-form Fisher sandwich `cMinus R * Var_p(u) ≤ klSoftmax z (z + u) ≤ cPlus R * Var_p(u)`
     (tightening `exp(±R) / 2` for `R ≥ 0`, with equality at `R = 0`), finite Pinsker inequality
     `2 * TV(p, q)^2 ≤ KL(p ‖ q)` and single-token overlap bound `1 - √(KL / 2) ≤ ∑ min(p_v, q_v)`
     for strictly positive normalized finite distributions `p, q`, conditional observable
     internal-to-KL floor, affine projector gauge identity, and conditional 96-sublayer scalar
     propagation, post-bias aggregate certificate, 12-QSA defect reduction, and zero-defect
     specialization (`exactTransportZero`, whose hypotheses directly force `s = z`).
-/

namespace Chord.V73.Qwen38FlashNext

open Finset Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V71 Chord.V72 Chord.V73.GroupedPaged
open Chord.V73.GroupedPaged.Subquadratic Chord.V73.Vocab Chord.V73.Sub5

/-! ## §1. Axiom-Free Exact Architecture, Prime-Offset, Parameter, Cache & FLOP Ledgers -/

/-- Hidden text width `d = 2560`. -/
def d : ℕ := 2560
/-- Flattened 4-stream residual width `4 * d = 10240`. -/
def h : ℕ := 4 * d
/-- Single SwiGLU expert parameter count `3 * d * 640 = 4,915,200`. -/
def e : ℕ := 3 * d * 640
/-- Single vocabulary matrix (`E_in` or `E_out`) parameter count `248320 * d = 635,699,200`. -/
def emb : ℕ := 248320 * d
/-- Single Gated DeltaNet mixer parameter count `57,958,624`. -/
def gd : ℕ := d * (10240 + 2 * 6144 + 96) + 4 * 10240 + 96 + 128
/-- Single QSA compressed-key indexer parameter count `1,638,656`. -/
def ix : ℕ := d * 640 + 256
/-- Single QSA mixer (main attention + indexer) parameter count `51,446,528`. -/
def qa : ℕ := d * (3 * 6144 + 1024) + 512 + ix
/-- Single 512-expert + 1-shared MoE block parameter count `2,522,810,880`. -/
def moe : ℕ := 513 * (e + d)
/-- Active MoE parameters per token per layer (`10` routed + `1` shared + routers) `55,380,480`. -/
def live : ℕ := 11 * e + 513 * d
/-- Final 4-stream GR read mixer parameter count `6,563,840`. -/
def rd : ℕ := h * (2 * 320 + 1)
/-- Per-sublayer 4-stream GR block parameter count `6,604,800`. -/
def gr : ℕ := rd + 4 * h
/-- Text backbone parameter subtotal `125,710,814,080`. -/
def trunk : ℕ := 2 * emb + 36 * gd + 12 * qa + 48 * moe + 96 * gr + rd

/-- Consecutive prime offsets `δ_j` such that `20,000,000 + δ_j` are the 16 PLE head vocab sizes. -/
def offsets : List ℕ :=
  [3, 23, 33, 47, 59, 63, 69, 77, 81, 93, 107, 147, 153, 159, 161, 171]

/-- Global 128-aligned physical PLE embedding table row count `320,001,536`. -/
def rows : ℕ := ((offsets.map (20000000 + ·)).foldl Nat.add 0 + 127) / 128 * 128
/-- Physical 128-shard PLE embedding table parameter count `51,200,245,760`. -/
def tab : ℕ := rows * (d / 16)
/-- PLE injection projections, norms, and dilated depthwise conv4 parameter count `32,839,680`. -/
def ple : ℕ := d * (h + d) + 7 * h
/-- Incremental 1-layer hybrid MTP parameter count `2,607,150,848`. -/
def mtp : ℕ := qa + moe + 2 * gr + rd + 2 * d * d + h + d
/-- Single Vision Encoder transformer block parameter count `15,239,504`. -/
def vb : ℕ := 4 * 1152 * 1152 + 2 * 1152 * 4304 + 9 * 1152 + 4304
/-- Complete 27-layer Vision Encoder + spatial merger parameter count `448,931,056`. -/
def vis : ℕ := 1152 * (1537 + 2304) + 27 * vb + 2304 + (4608 + d) * 4609
/-- Total learned parameter count `179,999,981,424`. -/
def total : ℕ := trunk + tab + ple + mtp + vis
/-- Complete active learned parameters participating in one text-token forward pass `6,671,300,480`. -/
def active : ℕ := trunk - emb + 2 * d - 48 * 502 * e + ple
/-- Active text projection + convolution MAC count per token `6,670,254,080`. -/
def mac : ℕ :=
  36 * (gd - 224) + 12 * (qa - 768) + 48 * live + 96 * (gr - h) + (rd - h) + (ple - 3 * h) + emb
/-- Logical persistent BF16 QSA KV + compressed index-key cache bytes across all 12 QSA layers. -/
def cache (t : ℕ) : ℕ := 12 * (2048 * t + 256 * (t / 4))

/-- Axiom-free kernel verification of the complete `Qwen/Qwen3.8-Flash-Next` architecture,
parameter (`179,999,981,424`), exact BF16 + 35×Int64 checkpoint byte (`359,999,963,128`),
active-parameter, MAC, and KV-cache ledger. -/
theorem ledger :
    [12 * 4, 12 * 3, 2 * 48, 16 * 3, 2 * 12,
     16 * 128, 48 * 128, 2 * 2048 + 6144,
     256 / 4, 256 - 64, 2 * (11 + 11 + 10), 2048 / 4,
     4 * d, 2 * h, 48 * 128 * 128, 36 * 4 * 48 * 128 * 128,
     emb, 2 * emb, gd, 36 * gd, ix, qa, 12 * qa,
     e, 512 * e, 48 * 512 * e, 512 * d, moe, 48 * moe,
     live, 48 * live, rd, gr, 96 * gr, trunk,
     rows, rows / 128, tab, tab / 128, 2 * tab, ple,
     mtp, vb, vis, total, 2 * total + 8 * (3 + 16 + 16),
     active, mac,
     cache 4096, cache 32768, cache 262144] =
    ([48, 36, 96, 48, 24,
      2048, 6144, 10240,
      64, 192, 64, 512,
      10240, 20480, 786432, 113246208,
      635699200, 1271398400,
      57958624, 2086510464,
      1638656, 51446528, 617358336,
      4915200, 2516582400, 120795955200,
      1310720, 2522810880, 121094922240,
      55380480, 2658263040,
      6563840, 6604800, 634060800,
      125710814080,
      320001536, 2500012, 51200245760,
      400001920, 102400491520, 32839680,
      2607150848, 15239504, 448931056,
      179999981424, 359999963128,
      6671300480, 6670254080,
      103809024, 830472192, 6643777536] : List ℕ) := by decide

/-- Binary-tree trial-division sieve checking `n % j ≠ 0` across `[a, a + Nat.pow 2 l)`.
Uses `Nat.pow` directly so `primeLedger` is kernel-checked with zero axiom dependencies. -/
def trial (n : ℕ) : ℕ → ℕ → Bool
  | 0, a => n % a != 0
  | l + 1, a => trial n l a && trial n l (a + Nat.pow 2 l)

/-- Exact filtered list of offsets `j ∈ [0, 172)` passing trial division up to `2 + 2^13 - 1 = 8193`. -/
def primeOffsets : List ℕ :=
  (List.range 172).filter fun j => trial (20000000 + j) 13 2

/-- Axiom-free kernel verification that the binary-tree trial-division sieve output `primeOffsets`
equals `offsets` (primality of each `20,000,000 + δ` for `δ ∈ offsets` is proved in `offsets_all_prime`). -/
theorem primeLedger : primeOffsets = offsets := by decide

/-- Exact specification of the binary-tree trial-division sieve over `[a, a + 2^l)`. -/
theorem trial_spec (n l a : ℕ) :
    trial n l a = true ↔ ∀ j, a ≤ j → j < a + 2 ^ l → n % j ≠ 0 := by
  induction l generalizing a with
  | zero =>
    simp only [trial, bne_iff_ne, ne_eq, Nat.pow_zero]
    constructor
    · intro h j h1 h2
      have hj : j = a := by omega
      subst hj
      exact h
    · intro h
      exact h a le_rfl (by omega)
  | succ l ih =>
    simp only [trial, Bool.and_eq_true, ih]
    have hnat : Nat.pow 2 l = 2 ^ l := rfl
    rw [hnat]
    constructor
    · rintro ⟨hl, hr⟩ j h1 h2
      by_cases hmid : j < a + 2 ^ l
      · exact hl j h1 hmid
      · apply hr j (by omega)
        have hpow : 2 ^ (l + 1) = 2 ^ l + 2 ^ l := by ring
        omega
    · intro h
      have hpow : 2 ^ (l + 1) = 2 ^ l + 2 ^ l := by ring
      refine ⟨fun j h1 h2 => h j h1 (by omega), fun j h1 h2 => h j (by omega) (by omega)⟩

/-- Formal proof that every PLE head vocabulary size `20,000,000 + δ` (`δ ∈ offsets`) is prime. -/
theorem offsets_all_prime : ∀ δ ∈ offsets, Nat.Prime (20000000 + δ) := by
  intro δ hδ
  rw [← primeLedger, primeOffsets, List.mem_filter] at hδ
  obtain ⟨hrange, ht⟩ := hδ
  rw [List.mem_range] at hrange
  rw [trial_spec] at ht
  rw [Nat.prime_def_lt']
  refine ⟨by omega, fun m hm hmlt hdvd => ?_⟩
  have hmod : (20000000 + δ) % m = 0 := Nat.mod_eq_zero_of_dvd hdvd
  by_cases hsm : m < 2 + 2 ^ 13
  · exact ht m hm hsm hmod
  · obtain ⟨k, hk⟩ := hdvd
    have hk2 : 2 ≤ k := by
      by_contra hlt
      have hk1 : k ≤ 1 := by omega
      rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hk1 with rfl | rfl <;> omega
    have hklt : k < 2 + 2 ^ 13 := by nlinarith
    exact ht k hk2 hklt (Nat.mod_eq_zero_of_dvd ⟨m, by linarith⟩)

/-- Convention B RMSNorm scalar arithmetic count `4n + 2`. -/
def rms (n : ℕ) : ℕ := 4 * n + 2
/-- Convention B GDN extra arithmetic per layer. -/
def gextra : ℕ := 10240 + 96 + 16 * (2 * (3 * 128 + 1) + 128) + 48 * (rms 128 + 128)
/-- Convention B GR read extra arithmetic. -/
def rextra : ℕ := 4 * rms d + 640 + 2 * h
/-- Convention B MoE extra arithmetic per layer. -/
def mextra : ℕ := 2 * 11 * 640 + 3 * 512 + 20 + 2 * 11 * d
/-- Convention B PLE injection extra arithmetic. -/
def pextra : ℕ := 12 * rms d + 4 * (2 * d + 2) + 4 * h
/-- Convention B QSA extra arithmetic per layer. -/
def qextra : ℕ := 26 * (rms 256 + 192) + 4 * (rms 128 + 192) + 6144
/-- Convention B index-group completion arithmetic. -/
def done : ℕ := 4 * 128 + rms 128 + 192
/-- Convention B fixed per-token arithmetic `13,553,245,368`. -/
def core : ℕ :=
  2 * mac + 36 * (gextra + 48 * (7 * 128 * 128 + 256)) +
  96 * (rextra + 8 + 2 * h) + rextra + 48 * mextra + pextra + 12 * qextra
/-- Exact causal indexer block-pair count `2 m^2 - m` for `T = 4 m`. -/
def idxPairs (m : ℕ) : ℕ := 2 * m * m - m
/-- Exact selected main-attention token count across `T = 4 m` (`m ≥ 512`). -/
def used (m : ℕ) : ℕ := 4 * (4 * (512 * 511 / 2) + 512 * (4 * m - 4 * 512 + 1)) + 6 * m
/-- Convention B integer-floored average prefill FLOPs/token for `T = 4 m` (`m ≥ 512`; divides
exactly at the three ledger lengths `m ∈ {1024, 8192, 65536}`). -/
def pre (m : ℕ) : ℕ := core + 12 * (done * m + 1028 * idxPairs m + 24672 * used m) / (4 * m)
/-- Convention B decode FLOPs at final token `T = 4 m` (`m ≥ 512`). -/
def dec (m : ℕ) : ℕ := core + 12 * (done + 1028 * m + 24672 * 2048)

/-- Axiom-free verification of the Convention B prefill and decode FLOP ledger at
`T ∈ {4096, 32768, 262144}`. -/
theorem flopsLedger :
    [core, idxPairs 65536, used 65536,
     pre 1024, pre 8192, pre 65536,
     dec 1024, dec 8192, dec 65536] =
    ([13553245368, 8589869056, 535164928,
      14014612338, 14191590762, 14561884329,
      14172231120, 14260655568, 14968051152] : List ℕ) := by decide

/-- Axiom-free verification of the exact `12 × (3 + 1)` macroblock schedule across `48` decoder
layers and `96` GR sublayers, including the `12` QSA attention sublayers `j % 8 = 6`. -/
theorem macroblock_schedule_exact :
    ((List.range 48).filter (fun l => l % 4 != 3)).length = 36 ∧
    ((List.range 48).filter (fun l => l % 4 == 3)).length = 12 ∧
    ((List.range 96).filter (fun j => j % 8 == 6)).length = 12 := by decide

noncomputable section

/-! ## §2. Gated DeltaNet (`36` Layers) Structural Transport, 3:1 Broadcast & Contraction -/

/-- Exact `3:1` value-to-key head broadcast for Gated DeltaNet (`16` key heads → `48` value heads). -/
theorem broadcast (i : Fin 48) :
    i.val / 3 < 16 ∧ 3 * (i.val / 3) + i.val % 3 = i.val := by omega

/-- Every key/query head `h : Fin 16` has a fiber of cardinality exactly `3` in `Fin 48`. -/
theorem broadcast_fiber (kh : Fin 16) :
    (Finset.univ.filter fun vh : Fin 48 => vh.val / 3 = kh.val).card = 3 := by
  have heq : (Finset.univ.filter fun vh : Fin 48 => vh.val / 3 = kh.val) =
      ({⟨3 * kh.val, by omega⟩, ⟨3 * kh.val + 1, by omega⟩,
        ⟨3 * kh.val + 2, by omega⟩} : Finset (Fin 48)) := by
    ext vh
    simp only [mem_filter, mem_univ, true_and, mem_insert, mem_singleton, Fin.ext_iff]
    omega
  rw [heq]
  have h01 : (⟨3 * kh.val, by omega⟩ : Fin 48) ≠ ⟨3 * kh.val + 1, by omega⟩ := by
    intro h; simp [Fin.ext_iff] at h
  have h02 : (⟨3 * kh.val, by omega⟩ : Fin 48) ≠ ⟨3 * kh.val + 2, by omega⟩ := by
    intro h; simp [Fin.ext_iff] at h
  have h12 : (⟨3 * kh.val + 1, by omega⟩ : Fin 48) ≠ ⟨3 * kh.val + 2, by omega⟩ := by
    intro h; simp [Fin.ext_iff] at h
  simp [card_insert_of_notMem, h01, h02, h12]

/-- Single exact Gated DeltaNet recurrent state update `S⁺ = α S + β (v - α S k) kᵀ`. -/
def gdnNext {dv dk : ℕ} (S : Rect dv dk) (k : Fin dk → ℝ) (v : Fin dv → ℝ) (α β : ℝ) :
    Rect dv dk :=
  fun i j => α * S i j + β * (v i - (α • S).mulVec k i) * k j

/-- Exact orthogonal state-space gauge invariance of the Gated DeltaNet recurrence:
under `Uᵀ U = I`, `Vᵀ V = I`, `S' = U S Vᵀ`, `q' = V q`, `k' = V k`, `v' = U v`,
the updated state transforms as `U S⁺ Vᵀ` and the readout transforms as `U (S⁺ q)`. -/
theorem deltaGauge {dv dk : ℕ} (S : Rect dv dk) (U : Rect dv dv) (V : Rect dk dk)
    (hV : V.transpose * V = 1) (q k : Fin dk → ℝ) (v : Fin dv → ℝ) (α β : ℝ) :
    let S' := U * S * V.transpose
    let k' := V.mulVec k
    let q' := V.mulVec q
    let v' := U.mulVec v
    let next := gdnNext S k v α β
    let next' := gdnNext S' k' v' α β
    next' = U * next * V.transpose ∧ next'.mulVec q' = U.mulVec (next.mulVec q) := by
  intro S' k' q' v' next next'
  have hS'k' : (α • S').mulVec k' = U.mulVec ((α • S).mulVec k) := by
    change (α • (U * S * V.transpose)).mulVec (V.mulVec k) = U.mulVec ((α • S).mulVec k)
    rw [Matrix.smul_mulVec, Matrix.smul_mulVec, Matrix.mulVec_smul]
    congr 1
    rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc (U * S), hV, Matrix.mul_one]
  have hnext : next' = U * next * V.transpose := by
    ext i j
    have hmul : ∀ (A : Rect dv dk),
        (U * A * V.transpose) i j = ∑ a, ∑ b, U i a * A a b * V j b := by
      intro A
      simp only [Matrix.mul_apply, Matrix.transpose_apply, sum_mul]
      rw [sum_comm]
    let w : Fin dv → ℝ := (α • S).mulVec k
    change α * S' i j + β * (v' i - ((α • S').mulVec k') i) * k' j =
      (U * next * V.transpose) i j
    rw [hS'k']
    change α * (U * S * V.transpose) i j + β * (U.mulVec v i - U.mulVec w i) * V.mulVec k j =
      (U * next * V.transpose) i j
    rw [hmul S, hmul next]
    have h1 : α * ∑ a, ∑ b, U i a * S a b * V j b =
        ∑ a, ∑ b, U i a * (α * S a b) * V j b := by
      rw [mul_sum]; refine sum_congr rfl fun a _ => ?_
      rw [mul_sum]; exact sum_congr rfl fun b _ => by ring
    have h2 : β * (U.mulVec v i - U.mulVec w i) * V.mulVec k j =
        ∑ a, ∑ b, U i a * (β * (v a - w a) * k b) * V j b := by
      simp only [Matrix.mulVec, dotProduct]
      rw [← sum_sub_distrib, mul_sum (a := β), sum_mul]
      refine sum_congr rfl fun a _ => ?_
      rw [mul_sum]
      exact sum_congr rfl fun b _ => by ring
    have h3 : ∑ a, ∑ b, U i a * next a b * V j b =
        (∑ a, ∑ b, U i a * (α * S a b) * V j b) +
          ∑ a, ∑ b, U i a * (β * (v a - w a) * k b) * V j b := by
      rw [← sum_add_distrib]
      refine sum_congr rfl fun a _ => ?_
      rw [← sum_add_distrib]
      refine sum_congr rfl fun b _ => ?_
      dsimp only [next, gdnNext, w]; ring
    rw [h1, h2, h3]
  refine ⟨hnext, ?_⟩
  change next'.mulVec (V.mulVec q) = U.mulVec (next.mulVec q)
  rw [hnext, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc (U * next), hV,
    Matrix.mul_one]

/-- Exact operator-norm contraction of the DeltaNet Householder-like transition operator
`I - β k kᵀ`: whenever `0 ≤ β * ‖k‖² ≤ 2`, `opNormRect (1 - β • outer k k) ≤ 1`. -/
theorem deltaContract {dk : ℕ} (k : Fin dk → ℝ) (β : ℝ)
    (hlo : 0 ≤ β * normSq k) (hhi : β * normSq k ≤ 2) :
    opNormRect (1 - Matrix.of fun i j => β * k i * k j) ≤ 1 := by
  rw [opNormRect_le_iff zero_le_one]
  intro x
  rw [one_mul, ← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _),
    vec_norm_sq_eq_normSq, vec_norm_sq_eq_normSq]
  have he : ((1 - Matrix.of fun i j => β * k i * k j).toEuclideanLin x).ofLp =
      fun i => x.ofLp i - (β * vecDot k x.ofLp) * k i := by
    ext i
    rw [toEuclideanLin_ofLp, Matrix.sub_mulVec, Matrix.one_mulVec]
    simp only [Pi.sub_apply, Matrix.mulVec, dotProduct, Matrix.of_apply, vecDot]
    have hsum : ∑ j, β * k i * k j * x.ofLp j = β * (∑ j, k j * x.ofLp j) * k i := by
      rw [mul_sum, sum_mul]
      exact sum_congr rfl fun j _ => by ring
    rw [hsum]
  rw [he]
  unfold normSq
  have hexp : ∑ i, (x.ofLp i - β * vecDot k x.ofLp * k i) ^ 2 =
      (∑ i, x.ofLp i ^ 2) - β * (2 - β * normSq k) * (vecDot k x.ofLp) ^ 2 := by
    have hterm : ∀ i, (x.ofLp i - β * vecDot k x.ofLp * k i) ^ 2 =
        x.ofLp i ^ 2 - 2 * (β * vecDot k x.ofLp) * (k i * x.ofLp i) +
        (β * vecDot k x.ofLp) ^ 2 * k i ^ 2 := fun i => by ring
    simp only [hterm, sum_add_distrib, sum_sub_distrib, ← mul_sum]
    change (∑ i, x.ofLp i ^ 2) - 2 * (β * vecDot k x.ofLp) * vecDot k x.ofLp +
        (β * vecDot k x.ofLp) ^ 2 * normSq k = _
    ring
  rw [hexp]
  have hnonneg : 0 ≤ β * (2 - β * normSq k) * (vecDot k x.ofLp) ^ 2 := by
    rcases eq_or_lt_of_le (sq_nonneg (vecDot k x.ofLp)) with h0 | _
    · rw [← h0, mul_zero]
    · by_cases hk : normSq k = 0
      · have hkz : ∀ i, k i = 0 := fun i => by
          have hle : k i ^ 2 ≤ normSq k :=
            single_le_sum (fun j _ => sq_nonneg (k j)) (mem_univ i)
          rw [hk] at hle
          exact sq_eq_zero_iff.mp (le_antisymm hle (sq_nonneg _))
        have hd : vecDot k x.ofLp = 0 := by simp [vecDot, hkz]
        rw [hd]; norm_num
      · have hkpos : 0 < normSq k := lt_of_le_of_ne (sum_nonneg fun i _ => sq_nonneg _) (Ne.symm hk)
        have hβ : 0 ≤ β := by nlinarith
        exact mul_nonneg (mul_nonneg hβ (by linarith)) (sq_nonneg _)
  linarith

/-- Scalar Gated DeltaNet recurrent state-perturbation budget across `T` steps via
`Chord.V70.transportBudget_unroll_and_ATG_drift`. -/
theorem deltaDefectBudget (e α b : ℕ → ℝ) (e0 : ℝ) (T : ℕ)
    (hα : ∀ t, 0 ≤ α t) (h0 : e 0 ≤ e0) (hstep : ∀ t, e (t + 1) ≤ α t * e t + b t) :
    e T ≤ V70.transportBudget α b e0 T :=
  V70.transportBudget_unroll_and_ATG_drift.1 e α b e0 hα h0 hstep T

/-! ## §3. Qwen Sparse Attention (`12` Layers) → Chord v7.3 `O(T log T)` Dyadic `grouped_paged` -/

/-- Exact microblock alignment: every Chord v7.3 `S = 4, P = 16` dyadic block boundary
`s + 4 + 16 * 2^l * j` aligns on a `4`-token QSA microblock boundary (`indexer_compress_ratio = 4`). -/
theorem aligned (s j l : ℕ) :
    s + 4 + 16 * 2 ^ l * j = s + 4 * (1 + 4 * 2 ^ l * j) := by ring

/-- Exact causal QSA indexer block-pair count over `T = 4 m` tokens:
`(∑_{i < 4m} (i + 1) / 4) + m = 2 m^2`. -/
theorem pairSum (m : ℕ) :
    (∑ i ∈ Finset.range (4 * m), (i + 1) / 4) + m = 2 * m * m := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Nat.mul_succ 4 m, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ]
    rw [show (4 * m + 1) / 4 = m by omega,
      show (4 * m + 1 + 1) / 4 = m by omega,
      show (4 * m + 1 + 1 + 1) / 4 = m by omega,
      show (4 * m + 1 + 1 + 1 + 1) / 4 = m + 1 by omega]
    nlinarith

/-- Exact QSA active mask token cardinality `4 * min 512 (t / 4) + t % 4` never exceeds `2051`
(`2048` complete-group tokens + up to `3` incomplete-group tail tokens) and never exceeds `t`. -/
theorem qsaMaskCard (t : ℕ) :
    4 * min 512 (t / 4) + t % 4 ≤ 2051 ∧ 4 * min 512 (t / 4) + t % 4 ≤ t := by
  constructor <;> omega

/-- Exact QSA omission Total Variation identity: restricting a normalized distribution `p` to a
retained set `A` with positive mass `1 - η > 0` (`η = ∑_{i ∉ A} p_i`) yields
`TV(p, p^A) = (1/2) ∑ |p_i - p^A_i| = η`. -/
theorem qsaOmissionTV {n : ℕ} (p : Fin n → ℝ) (A : Finset (Fin n))
    (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) (hA : 0 < ∑ i ∈ A, p i) :
    let η := ∑ i ∈ Aᶜ, p i
    let pA : Fin n → ℝ := fun i => if i ∈ A then p i / (∑ j ∈ A, p j) else 0
    (1 / 2 : ℝ) * ∑ i, |p i - pA i| = η := by
  intro η pA
  have hsplit : (∑ i ∈ A, p i) + η = 1 := by
    dsimp only [η]
    rw [Finset.sum_add_sum_compl, hsum]
  have h1m : ∑ i ∈ A, p i = 1 - η := by linarith
  have hη_nn : 0 ≤ η := sum_nonneg fun i _ => hp i
  have hle1 : ∑ i ∈ A, p i ≤ 1 := by linarith
  have h_in : ∀ i ∈ A, |p i - pA i| = pA i - p i := by
    intro i hi
    have hge : p i ≤ pA i := by
      dsimp only [pA]; rw [ite_eq_left hi]
      exact (le_div_iff₀ hA).mpr (mul_le_of_le_one_right (hp i) hle1)
    rw [abs_of_nonpos (by linarith)]; ring
  have h_out : ∀ i ∈ Aᶜ, |p i - pA i| = p i := by
    intro i hi
    have hnot : i ∉ A := mem_compl.mp hi
    dsimp only [pA]; rw [ite_eq_right hnot, sub_zero, abs_of_nonneg (hp i)]
  rw [← Finset.sum_add_sum_compl A, Finset.sum_congr rfl h_in, Finset.sum_congr rfl h_out]
  have hsum_pA : ∑ i ∈ A, pA i = 1 := by
    have h1 : ∑ i ∈ A, pA i = ∑ i ∈ A, p i / (∑ j ∈ A, p j) :=
      sum_congr rfl fun i hi => ite_eq_left hi
    rw [h1, ← Finset.sum_div, div_self hA.ne']
  rw [Finset.sum_sub_distrib, hsum_pA]
  change (1 / 2 : ℝ) * ((1 - ∑ i ∈ A, p i) + η) = η
  linarith

/-- Exact QSA sparse-to-dense forward KL identity for a probability distribution `p` (`∀ i, 0 ≤ p i`,
`∑ p = 1`, `∀ i ∈ A, 0 < p i`, `A.Nonempty`):
`∑_{i ∈ A} p^A_i log(p^A_i / p_i) = -log(1 - η)` and `0 ≤ -log(1 - η)`. -/
theorem qsaOmissionKL {n : ℕ} (p : Fin n → ℝ) (A : Finset (Fin n))
    (hnn : ∀ i, 0 ≤ p i) (hp : ∀ i ∈ A, 0 < p i) (hsum : ∑ i, p i = 1) (hAne : A.Nonempty) :
    let η := ∑ i ∈ Aᶜ, p i
    let pA : Fin n → ℝ := fun i => if i ∈ A then p i / (∑ j ∈ A, p j) else 0
    ∑ i ∈ A, pA i * Real.log (pA i / p i) = -Real.log (1 - η) ∧ 0 ≤ -Real.log (1 - η) := by
  intro η pA
  have hA : 0 < ∑ i ∈ A, p i := sum_pos hp hAne
  have hη_nn : 0 ≤ η := sum_nonneg fun i _ => hnn i
  have hsplit : (∑ i ∈ A, p i) + η = 1 := by
    dsimp only [η]
    rw [Finset.sum_add_sum_compl, hsum]
  have h1m : ∑ i ∈ A, p i = 1 - η := by linarith
  have hterm : ∀ i ∈ A, pA i * Real.log (pA i / p i) = pA i * (-Real.log (∑ j ∈ A, p j)) := by
    intro i hi
    dsimp only [pA]
    rw [ite_eq_left hi, div_right_comm, div_self (hp i hi).ne', one_div, Real.log_inv]
  have heq : ∑ i ∈ A, pA i * Real.log (pA i / p i) = -Real.log (1 - η) := by
    rw [Finset.sum_congr rfl hterm, ← Finset.sum_mul]
    have hsum_pA : ∑ i ∈ A, pA i = 1 := by
      have h1 : ∑ i ∈ A, pA i = ∑ i ∈ A, p i / (∑ j ∈ A, p j) :=
        sum_congr rfl fun i hi => ite_eq_left hi
      rw [h1, ← Finset.sum_div, div_self hA.ne']
    rw [hsum_pA, one_mul, h1m]
  have hnonneg : 0 ≤ -Real.log (1 - η) := by
    have hpos : 0 < 1 - η := by linarith
    have hle1 : 1 - η ≤ 1 := by linarith
    have hlog := Real.log_nonpos hpos.le hle1
    linarith
  exact ⟨heq, hnonneg⟩

/-- Direct QSA omission-mass upper bound specializing `Chord.V71.index_mass_bound`. -/
theorem qsaIndexMassBound {P : Type*} (D : Finset P) (z : P → ℝ)
    {ZA l a : ℝ} (hl : 0 < l) (hZA : l ≤ ZA)
    (hz : ∀ i ∈ D, 0 ≤ z i) (hu : ∀ i ∈ D, z i ≤ Real.exp a) :
    (∑ i ∈ D, z i) / (ZA + ∑ i ∈ D, z i) ≤
      (D.card : ℝ) * Real.exp a / (l + (D.card : ℝ) * Real.exp a) :=
  V71.index_mass_bound D z hl hZA hz hu

/-- Composed QSA-to-Chord-Dyadic output certificate: for any QSA output `yA` within `2 M η` of
dense attention `denseY q k v`, the Chord v7.3 dyadic grouped estimator obeys
`‖yA - grouped I a v‖ ≤ 2 M η + ratioBound I q k v a (grouped I a v)`. -/
theorem qsaGroupedCert {K E : Type*} [NormedAddCommGroup K] [InnerProductSpace ℝ K]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p : Finset ℕ → Finset ℕ} {m : ℕ} (hp : Nine p) (s : ℕ) (hm : 0 < m)
    (q : K) (k : Fin m → K) (v : Fin m → E) (a : Fin (cost m) → ℝ)
    (yA : E) (M η : ℝ) (hskip : ‖yA - denseY q k v‖ ≤ 2 * M * η) :
    let I := route hp s m
    ‖yA - grouped I a v‖ ≤ 2 * M * η + ratioBound I q k v a (grouped I a v) := by
  intro I
  have hr : ‖denseY q k v - grouped I a v‖ ≤ ratioBound I q k v a (grouped I a v) := by
    rw [norm_sub_rev]
    exact ratio_bridge hp s hm q k v a
  calc ‖yA - grouped I a v‖
      = ‖(yA - denseY q k v) + (denseY q k v - grouped I a v)‖ := by abel_nf
    _ ≤ ‖yA - denseY q k v‖ + ‖denseY q k v - grouped I a v‖ := norm_add_le _ _
    _ ≤ 2 * M * η + ratioBound I q k v a (grouped I a v) := add_le_add hskip hr

/-- Specialization of Chord v7.3's constructive `hierPolicy` dyadic cover to Qwen3.8-Flash-Next's
QSA layers (`S = 4`, `P = 16`, `K = 9` promoted + `1` residual centroid, `≤ G T` total groups). -/
theorem cutBound (F : Fin 9 → ℕ → ℝ) {s t T : ℕ} (hs : s ≤ t) (ht : t < T) :
    Cover (groups (hierPolicy F (s + 4)) s (t + 1 - s)) (Finset.Icc s t) (cost (t + 1 - s)) ∧
    (groups (hierPolicy F (s + 4)) s (t + 1 - s)).card ≤ G T :=
  at_query (hierPolicy_spec F (s + 4)).1 hs ht

/-- Scalar sigmoid output-gate contraction: `g ∈ [0, 1] → |g x - g y| ≤ |x - y|`. -/
theorem gate (g x y : ℝ) (hg : 0 ≤ g) (hu : g ≤ 1) :
    |g * x - g * y| ≤ |x - y| := by
  rw [← mul_sub, abs_mul, abs_of_nonneg hg]
  exact mul_le_of_le_one_left (abs_nonneg _) hu

/-- Multi-head gated QSA output-projection error bound: if each head `h : Fin H` has output error
`‖yA h - yG h‖_2 ≤ e h` and gate entries in `[0, gmax h]`, then passing the concatenated gated
head errors through `W_o` incurs Euclidean norm at most `opNormRect W_o * √(∑_h (gmax h * e h)^2)`. -/
theorem qsaGroupedGate {H dh dOut : ℕ} (Wo : Rect dOut (H * dh))
    (g : Fin (H * dh) → ℝ) (δ : Fin (H * dh) → ℝ) (gmax e : Fin H → ℝ)
    (hgmax : ∀ h, 0 ≤ gmax h)
    (hg : ∀ h : Fin H, ∀ c : Fin dh, |g (finProdFinEquiv (h, c))| ≤ gmax h)
    (hδ : ∀ h : Fin H, ∑ c : Fin dh, δ (finProdFinEquiv (h, c)) ^ 2 ≤ e h ^ 2) :
    Real.sqrt (normSq (Wo.mulVec (fun idx => g idx * δ idx))) ≤
      opNormRect Wo * Real.sqrt (∑ h : Fin H, (gmax h * e h) ^ 2) := by
  let u : Vec (H * dh) := WithLp.toLp 2 (fun idx => g idx * δ idx)
  have hop : ‖Wo.toEuclideanLin u‖ ≤ opNormRect Wo * ‖u‖ := opNormRect_mulVec_le Wo u
  have hnorm_lhs : ‖Wo.toEuclideanLin u‖ = Real.sqrt (normSq (Wo.mulVec (fun idx => g idx * δ idx))) := by
    have hsq := vec_norm_sq_eq_normSq (Wo.toEuclideanLin u)
    have hof : (Wo.toEuclideanLin u).ofLp = Wo.mulVec (fun idx => g idx * δ idx) :=
      funext (toEuclideanLin_ofLp Wo u)
    rw [hof] at hsq
    rw [← hsq, Real.sqrt_sq (norm_nonneg _)]
  have hnorm_u : ‖u‖ ≤ Real.sqrt (∑ h : Fin H, (gmax h * e h) ^ 2) := by
    have hsq := vec_norm_sq_eq_normSq u
    rw [← Real.sqrt_sq (norm_nonneg u), hsq]
    apply Real.sqrt_le_sqrt
    change ∑ idx : Fin (H * dh), (g idx * δ idx) ^ 2 ≤ ∑ h : Fin H, (gmax h * e h) ^ 2
    rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
    refine sum_le_sum fun h _ => ?_
    calc ∑ c : Fin dh, (g (finProdFinEquiv (h, c)) * δ (finProdFinEquiv (h, c))) ^ 2
        ≤ ∑ c : Fin dh, gmax h ^ 2 * δ (finProdFinEquiv (h, c)) ^ 2 := by
          refine sum_le_sum fun c _ => ?_
          rw [mul_pow]
          have hgsq : g (finProdFinEquiv (h, c)) ^ 2 ≤ gmax h ^ 2 := by
            rw [← sq_abs (g _)]
            exact sq_le_sq' (by linarith [abs_nonneg (g (finProdFinEquiv (h, c))), hgmax h]) (hg h c)
          exact mul_le_mul_of_nonneg_right hgsq (sq_nonneg _)
      _ = gmax h ^ 2 * ∑ c : Fin dh, δ (finProdFinEquiv (h, c)) ^ 2 := by rw [← mul_sum]
      _ ≤ gmax h ^ 2 * e h ^ 2 := mul_le_mul_of_nonneg_left (hδ h) (sq_nonneg _)
      _ = (gmax h * e h) ^ 2 := by ring
  rw [← hnorm_lhs]
  exact hop.trans (mul_le_mul_of_nonneg_left hnorm_u (opNormRect_nonneg Wo))

/-! ## §4. Four-Stream Gated Residual (`hc_count = 4, hc_lowrank = 320`) Multi-Rail Transport -/

/-- Exact Euclidean norm of the frozen 4-stream GR read functional `x ↦ (1/4) ⟨a, x⟩`:
`|(1/4) ⟨a, x⟩| ≤ (‖a‖₂ / 4) ‖x‖₂`, attained when `x = a`. -/
theorem grReadNorm (a x : Fin 4 → ℝ) :
    |(1 / 4 : ℝ) * vecDot a x| ≤ (Real.sqrt (normSq a) / 4) * Real.sqrt (normSq x) ∧
    (1 / 4 : ℝ) * vecDot a a = (Real.sqrt (normSq a) / 4) * Real.sqrt (normSq a) := by
  have ha : 0 ≤ normSq a := sum_nonneg fun i _ => sq_nonneg (a i)
  constructor
  · rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 4)]
    have hcs : |vecDot a x| ≤ Real.sqrt (normSq a) * Real.sqrt (normSq x) := by
      have hsq : vecDot a x ^ 2 ≤ normSq a * normSq x := by
        unfold vecDot normSq
        exact Finset.sum_mul_sq_le_sq_mul_sq univ a x
      rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul ha]
      exact Real.sqrt_le_sqrt hsq
    linarith
  · have hd : vecDot a a = normSq a := by
      unfold vecDot normSq
      exact sum_congr rfl fun i _ => by ring
    rw [hd]
    nlinarith [Real.mul_self_sqrt ha]

/-- Exact rank-one operator norm of the frozen 4-stream GR write-read matrix `M = (1/4) p aᵀ`:
pointwise upper bound, attainment at `x = a`, and exact operator-norm equality
`opNormRect M = ‖p‖₂ ‖a‖₂ / 4` (including the zero-vector cases). -/
theorem grWriteReadNorm (p a : Fin 4 → ℝ) :
    let M : Rect 4 4 := Matrix.of fun i j => (1 / 4 : ℝ) * p i * a j
    (∀ x : Fin 4 → ℝ,
      Real.sqrt (normSq (M.mulVec x)) ≤
        (Real.sqrt (normSq p) * Real.sqrt (normSq a) / 4) * Real.sqrt (normSq x)) ∧
    Real.sqrt (normSq (M.mulVec a)) =
      (Real.sqrt (normSq p) * Real.sqrt (normSq a) / 4) * Real.sqrt (normSq a) ∧
    opNormRect M = Real.sqrt (normSq p) * Real.sqrt (normSq a) / 4 := by
  intro M
  have hmul : ∀ x : Fin 4 → ℝ, M.mulVec x = fun i => (1 / 4 : ℝ) * p i * vecDot a x := by
    intro x; ext i
    simp only [M, Matrix.mulVec, dotProduct, Matrix.of_apply, vecDot]
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by ring
  have hfac : ∀ x : Fin 4 → ℝ, normSq (M.mulVec x) = ((1 / 4 : ℝ) * vecDot a x) ^ 2 * normSq p := by
    intro x
    rw [hmul x]
    unfold normSq
    rw [mul_sum]
    exact sum_congr rfl fun i _ => by ring
  have hpt : ∀ x : Fin 4 → ℝ,
      Real.sqrt (normSq (M.mulVec x)) ≤
        (Real.sqrt (normSq p) * Real.sqrt (normSq a) / 4) * Real.sqrt (normSq x) := by
    intro x
    rw [hfac x, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]
    have hr := (grReadNorm a x).1
    have hp : 0 ≤ Real.sqrt (normSq p) := Real.sqrt_nonneg _
    nlinarith
  have hatt : Real.sqrt (normSq (M.mulVec a)) =
      (Real.sqrt (normSq p) * Real.sqrt (normSq a) / 4) * Real.sqrt (normSq a) := by
    rw [hfac a, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]
    have ha : 0 ≤ normSq a := sum_nonneg fun i _ => sq_nonneg (a i)
    have hd : vecDot a a = normSq a := by
      unfold vecDot normSq; exact sum_congr rfl fun i _ => by ring
    rw [hd, abs_of_nonneg (by positivity)]
    calc (1 / 4 : ℝ) * normSq a * Real.sqrt (normSq p)
        = Real.sqrt (normSq p) * (Real.sqrt (normSq a) * Real.sqrt (normSq a)) / 4 := by
          rw [Real.mul_self_sqrt ha]; ring
      _ = Real.sqrt (normSq p) * Real.sqrt (normSq a) / 4 * Real.sqrt (normSq a) := by ring
  have hle : opNormRect M ≤ Real.sqrt (normSq p) * Real.sqrt (normSq a) / 4 := by
    rw [opNormRect_le_iff (by positivity)]
    intro x
    have h1 : ‖M.toEuclideanLin x‖ = Real.sqrt (normSq (M.mulVec x.ofLp)) := by
      have hsq := vec_norm_sq_eq_normSq (M.toEuclideanLin x)
      have hof : (M.toEuclideanLin x).ofLp = M.mulVec x.ofLp := funext (toEuclideanLin_ofLp M x)
      rw [hof] at hsq
      rw [← hsq, Real.sqrt_sq (norm_nonneg _)]
    have h2 : ‖x‖ = Real.sqrt (normSq x.ofLp) := by
      rw [← Real.sqrt_sq (norm_nonneg x), vec_norm_sq_eq_normSq]
    rw [h1, h2]
    exact hpt x.ofLp
  have hge : Real.sqrt (normSq p) * Real.sqrt (normSq a) / 4 ≤ opNormRect M := by
    by_cases ha0 : normSq a = 0
    · rw [ha0, Real.sqrt_zero, mul_zero, zero_div]
      exact opNormRect_nonneg M
    · have ha_pos : 0 < Real.sqrt (normSq a) :=
        Real.sqrt_pos.mpr (lt_of_le_of_ne (sum_nonneg fun i _ => sq_nonneg (a i)) (Ne.symm ha0))
      let av : Vec 4 := WithLp.toLp 2 a
      have hop := opNormRect_mulVec_le M av
      have h1 : ‖M.toEuclideanLin av‖ = Real.sqrt (normSq (M.mulVec a)) := by
        have hsq := vec_norm_sq_eq_normSq (M.toEuclideanLin av)
        have hof : (M.toEuclideanLin av).ofLp = M.mulVec a := funext (toEuclideanLin_ofLp M av)
        rw [hof] at hsq
        rw [← hsq, Real.sqrt_sq (norm_nonneg _)]
      have h2 : ‖av‖ = Real.sqrt (normSq a) := by
        rw [← Real.sqrt_sq (norm_nonneg av), vec_norm_sq_eq_normSq]
      rw [h1, h2, hatt] at hop
      exact le_of_mul_le_mul_right hop ha_pos
  exact ⟨hpt, hatt, le_antisymm hle hge⟩

/-- Flash-Next's 4-stream GR uses identity residual mixing `H_res = I_4`, which is doubly
stochastic (`birkhoff_op_eq_one`) with exact spectral norm `1` (zero residual amplification). -/
theorem grIdentityMixing : opNormRect (1 : Rect 4 4) = 1 := by
  refine V71.birkhoff_op_eq_one (by decide : 0 < 4) ⟨?_, ?_⟩ ?_
  · intro i j
    by_cases h : i = j <;> simp [Matrix.one_apply, h]
  · intro i
    simp [Matrix.one_apply]
  · intro j
    simp [Matrix.one_apply]

/-- Four-stream multi-rail error majorant across all `96` sublayers specializing `V71.rail_majorant`. -/
theorem grMajorant (A : ℕ → Rect 4 4) (b e : ℕ → Fin 4 → ℝ) (a : Fin 4 → ℝ)
    (ha : ∀ i, e 0 i ≤ a i)
    (hA : ∀ t < 96, ∀ i j, 0 ≤ A t i j)
    (hs : ∀ t < 96, ∀ i, e (t + 1) i ≤ (A t).mulVec (e t) i + b t i) :
    ∀ i, e 96 i ≤ V71.railBudget A b a 96 i :=
  V71.rail_majorant A b e a 96 ha hA hs

/-- Frobenius error bound when optionally projecting a general 4-stream rail mixer `H` onto a
Birkhoff doubly-stochastic projector `P`: `frobSqRect ((H - P) * X) ≤ opNormRect (H - P)^2 * frobSqRect X`. -/
theorem residualProjection {c dW : ℕ} (H P : Rect c c) (X : Rect c dW) :
    frobSqRect ((H - P) * X) ≤ opNormRect (H - P) ^ 2 * frobSqRect X := by
  have hcol : ∀ j : Fin dW,
      normSq (fun i => ((H - P) * X) i j) ≤ opNormRect (H - P) ^ 2 * normSq (fun i => X i j) := by
    intro j
    let xv : Vec c := WithLp.toLp 2 (fun i => X i j)
    have hop := opNormRect_mulVec_le (H - P) xv
    have hsq := (sq_le_sq₀ (norm_nonneg _)
      (mul_nonneg (opNormRect_nonneg (H - P)) (norm_nonneg xv))).mpr hop
    rw [mul_pow, vec_norm_sq_eq_normSq, vec_norm_sq_eq_normSq] at hsq
    have he : ((H - P).toEuclideanLin xv).ofLp = fun i => ((H - P) * X) i j := by
      ext i
      rw [toEuclideanLin_ofLp]
      simp [Matrix.mulVec, dotProduct, Matrix.mul_apply, xv]
    rwa [he] at hsq
  have hfrob : ∀ (M : Rect c dW), frobSqRect M = ∑ j : Fin dW, normSq (fun i => M i j) := by
    intro M
    unfold frobSqRect frobInner normSq
    rw [sum_comm]
    refine sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring
  rw [hfrob, hfrob, mul_sum]
  exact sum_le_sum fun j _ => hcol j

/-! ## §5. `512`-Expert SwiGLU MoE (`top-10 + 1 shared`, `f = 640`) Transport -/

/-- Exact top-`10` expert routing set preservation among `512` routed experts under router score
perturbation `|t_i - s_i| ≤ δ` whenever `2 δ < s_i - s_j` for all `i ∈ S, j ∉ S`. -/
theorem route10 (S T : Finset (Fin 512)) (s t : Fin 512 → ℝ) (δ : ℝ)
    (hs : S.card = 10) (ht : T.card = 10)
    (herr : ∀ i, |t i - s i| ≤ δ)
    (gap : ∀ i ∈ S, ∀ j ∉ S, 2 * δ < s i - s j)
    (top : ∀ i ∈ T, ∀ j ∉ T, t j ≤ t i) : S = T :=
  V71.topk_margin S T s t (hs.trans ht.symm) herr gap top

/-- Router-weighted SwiGLU expert cluster merge error bound specialized to `Fin 512`. -/
theorem expertClusterBound {dM : ℕ} (C : Finset (Fin 512)) (w : Fin 512 → ℝ)
    (p : ℝ) (A : Fin 512 → Rect dM dM) (g : Fin 512 → Fin dM → ℝ)
    (g₀ : Fin dM → ℝ) (M : Rect dM dM) (x : Fin dM → ℝ) {R : ℝ}
    (hR : 0 ≤ R) (hx : Real.sqrt (normSq x) ≤ R) :
    let F := fun j => ∑ i ∈ C, w i * siluAct (vecDot (g i) x) * (A i).mulVec x j
    let Y := fun j => p * siluAct (vecDot g₀ x) * M.mulVec x j
    Real.sqrt (normSq (vecSub F Y)) ≤ R ^ 2 *
      (11 / 10 * (∑ i ∈ C, |w i| * opNormRect (A i) *
        Real.sqrt (normSq (vecSub (g i) g₀))) +
       opNormRect ((∑ i ∈ C, w i • A i) - p • M) * Real.sqrt (normSq g₀)) :=
  V71.router_merge C w p A g g₀ M x hR hx

/-- Sharp capacity-allocation tail lower bound for reducing `512` routed experts to any
fractional retention vector `l : Fin 512 → [0, 1]` with `∑ l ≤ |S|`, whenever `S` is separated
from its complement by a nonnegative threshold `t ≥ 0` (`∀ i ∈ S, t ≤ p i` and `∀ i ∉ S, p i ≤ t`). -/
theorem expertCapacityFloor (p l : Fin 512 → ℝ) (S : Finset (Fin 512))
    {t : ℝ} (ht : 0 ≤ t) (hi : ∀ i ∈ S, t ≤ p i) (ho : ∀ i ∉ S, p i ≤ t)
    (hl : ∀ i, 0 ≤ l i) (hu : ∀ i, l i ≤ 1) (hb : ∑ i, l i ≤ (S.card : ℝ)) :
    (∑ i ∈ univ \ S, p i) ≤ ∑ i, p i * (1 - l i) :=
  V71.expert_energy_tail p l S ht hi ho hl hu hb

/-! ## §6. Layer-2 (0-Based `layers.1`) PLE N-Gram Table → SSD-Backed N-Gram Memory -/

/-- Exact asynchronous NVMe prefetch zero-stall equivalence `V72.fits s ↔ V72.cap s`
(instantiated at `s.j = 1` for Flash-Next's verified `layers.1` PLE injection after `layers.0`,
and valid for arbitrary overlap depth `s.j`). -/
theorem pref (s : V72.Port) : V72.fits s ↔ V72.cap s :=
  and_congr_right' (V71.ssd_prefetch_iff s.m s.j s.A s.k s.Q s.τ s.g s.hQ s.ht s.hg).2.2

/-- Explicit `j = 1` specialization of `pref` for Flash-Next's single preceding decoder layer
(`layers.0` overlapping asynchronous NVMe prefetch before Layer-2 / 0-based `layers.1` PLE). -/
theorem ple_j1_prefetch_iff (A k Q τ g : ℕ) (hQ : 0 < Q) (ht : 0 < τ) (hg : 0 < g) :
    let s : V72.Port := ⟨1, 1, A, k, Q, τ, g, hQ, ht, hg⟩
    V72.fits s ↔ V72.cap s :=
  pref ⟨1, 1, A, k, Q, τ, g, hQ, ht, hg⟩

/-- Exact global optimality of static top-`C` Zipf RAM pinning over `M` PLE shards/rows (`M = 128`
shards or `M = 320,001,536` rows), specializing `Chord.V71.ssd_static_topC`. -/
theorem pleTopCPinning {α : ℝ} (ha : 0 ≤ α) {C M : ℕ} (hC : 0 < C) (hCM : C ≤ M)
    (S : Finset ℕ) (hs : S ⊆ range M) (hc : S.card ≤ C) :
    let w := fun i : ℕ => ((i : ℝ) + 1) ^ (-α)
    let T := ∑ i ∈ Ico C M, w i
    let Z := ∑ i ∈ range M, w i
    T ≤ ∑ i ∈ range M \ S, w i ∧ T / Z ≤ (∑ i ∈ range M \ S, w i) / Z := by
  have h := V71.ssd_static_topC ha hC hCM S hs hc
  have hZ : 0 ≤ ∑ i ∈ range M, ((i : ℝ) + 1) ^ (-α) :=
    sum_nonneg fun i _ => Real.rpow_nonneg (by positivity) _
  exact ⟨h.2.1, div_le_div_of_nonneg_right h.2.1 hZ⟩

/-- Conditional lossless RAM+NVMe lookup equivalence and orthogonal gauge preservation across
`16` lookup keys (instantiating `Chord.V71.ssd_page_reads` with `H = 16`). -/
theorem pleLossless {ι π E : Type*} [DecidableEq ι] [DecidableEq π]
    {t : ℕ} (key : Fin 16 → ι) (hot : Finset ι) (page : ι → π) (p : ℕ)
    (table ram : ι → E) (disk : π → ι → E)
    (hram : ∀ i ∈ hot, ram i = table i)
    (hdisk : ∀ b ∈ ((univ.image key) \ hot).image page, ∀ i, page i = b → disk b i = table i)
    (hp : ∀ b ∈ ((univ.image key) \ hot).image page,
      (((univ.image key) \ hot).filter fun i => page i = b).card ≤ p)
    (F : (Fin 16 → E) → Fin t → ℝ) {Q : Rect t t}
    (hQ : Q.transpose * Q = 1) :
    let S := (univ.image key) \ hot
    let fetch := fun i => if i ∈ hot then ram i else disk (page i) i
    let ref := F (fun i => table (key i))
    let got := F (fun i => fetch (key i))
    (S.image page).card ≤ S.card ∧ S.card ≤ p * (S.image page).card ∧
    got = ref ∧ normSq (Q.mulVec got) = normSq ref := by
  have h1 : (1 : Rect t t).transpose * (1 : Rect t t) = 1 := by simp
  have h := V71.ssd_page_reads key hot page p table ram disk hram hdisk hp F hQ h1
  exact ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1⟩

/-- Per-rail inner-product-gated PLE injection operator:
`X_r ↦ X_r + σ(s * ⟨X_r, K_r⟩) • V_r` where `σ(t) = (1 + exp(-t))⁻¹`. -/
def pleGatedInject {dW : ℕ} (s : ℝ) (X K V : Fin 4 → Fin dW → ℝ) : Fin 4 → Fin dW → ℝ :=
  fun r j => X r j + (1 + Real.exp (-(s * vecDot (X r) (K r))))⁻¹ * V r j

/-- Algebraic rail-permutation equivariance and Frobenius-energy invariance of inner-product-gated
4-stream PLE injection (including orthogonal channel gauge `Qᵀ Q = I` inside the gate dot product):
permuting rails by `σ` and transforming channels by `Q` commutes with `pleGatedInject` and
preserves total squared 4-rail Frobenius norm identically. -/
theorem pleRailEquivariance {dW : ℕ} (σ : Equiv.Perm (Fin 4)) (Q : Rect dW dW)
    (hQ : Q.transpose * Q = 1) (s : ℝ) (X K V : Fin 4 → Fin dW → ℝ) :
    (∀ r : Fin 4,
      pleGatedInject s (fun i => Q.mulVec (X (σ i))) (fun i => Q.mulVec (K (σ i)))
        (fun i => Q.mulVec (V (σ i))) r =
      Q.mulVec (pleGatedInject s X K V (σ r))) ∧
    (∑ r : Fin 4, normSq (pleGatedInject s (fun i => Q.mulVec (X (σ i)))
      (fun i => Q.mulVec (K (σ i))) (fun i => Q.mulVec (V (σ i))) r)) =
      ∑ r : Fin 4, normSq (pleGatedInject s X K V r) := by
  have hdot : ∀ a b : Fin dW → ℝ, vecDot (Q.mulVec a) (Q.mulVec b) = vecDot a b := by
    intro a b
    have hq1 : vecDot (Q.mulVec a) (Q.mulVec b) =
        dotProduct (Q.mulVec a) (Q.mulVec b) := rfl
    rw [hq1, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec,
      hQ, Matrix.one_mulVec]
    rfl
  have heq : ∀ r : Fin 4,
      pleGatedInject s (fun i => Q.mulVec (X (σ i))) (fun i => Q.mulVec (K (σ i)))
        (fun i => Q.mulVec (V (σ i))) r =
      Q.mulVec (pleGatedInject s X K V (σ r)) := by
    intro r
    ext j
    unfold pleGatedInject
    rw [hdot]
    simp only [Matrix.mulVec, dotProduct, mul_add, sum_add_distrib]
    congr 1
    rw [mul_sum]
    exact sum_congr rfl fun c _ => by ring
  refine ⟨heq, ?_⟩
  have hsum : (∑ r : Fin 4, normSq (pleGatedInject s (fun i => Q.mulVec (X (σ i)))
      (fun i => Q.mulVec (K (σ i))) (fun i => Q.mulVec (V (σ i))) r)) =
      ∑ r : Fin 4, normSq (pleGatedInject s X K V (σ r)) := by
    refine sum_congr rfl fun r _ => ?_
    rw [heq r, normSq_mulVec_isometry hQ]
  rw [hsum]
  exact Equiv.sum_comp σ (fun r => normSq (pleGatedInject s X K V r))

/-! ## §7. Untied `V = 248,320` Vocabulary Transport (`tie_word_embeddings = false`) -/

/-- Exact frequency-weighted independent input-embedding Eckart–Young optimality (decoupled from
`E_out` because `tie_word_embeddings = false`), specializing `Chord.V73.Vocab.weightedEY`. -/
theorem independentInputEY {V dW : ℕ} (Ein : Rect V dW) (L Li : Rect V V) (R Ri : Rect dW dW)
    (hl : L * Li = 1) (hr : Ri * R = 1) (S : Finset (Fin dW)) (τ : ℝ) (ht : 0 ≤ τ)
    (hi : ∀ i ∈ S, τ ≤ svdSingVal (L * Ein * R) i ^ 2)
    (ho : ∀ i ∉ S, svdSingVal (L * Ein * R) i ^ 2 ≤ τ) :
    let A := L * Ein * R
    let X := Li * svdTruncateSet A S * Ri
    X.rank ≤ S.card ∧
      frobSqRect (L * (Ein - X) * R) = ∑ i ∈ Sᶜ, svdSingVal A i ^ 2 ∧
      IsLeast {q : ℝ | ∃ Y : Rect V dW, Y.rank ≤ S.card ∧ q = frobSqRect (L * (Ein - Y) * R)}
        (frobSqRect (L * (Ein - X) * R)) :=
  V73.Vocab.weightedEY Ein L Li R Ri hl hr S τ ht hi ho

/-- Exact certified KL non-increase (with nonnegative drop lower bound `Dcoarse ≥ 0`, which may
be `0` when coarse marginals already match) for head-preserving closed-form tail marginal logit
bias on the untied output head `E_out` (zero effect on `E_in`), specializing
`Chord.V73.Sub5.tail_marginal_bias_kl_drop`. -/
theorem independentOutputBias {N V : ℕ} (hV : 0 < V)
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1)
    (z s : Fin N → Fin V → ℝ) (H : Finset (Fin V)) (hH : H.Nonempty) :
    let P : Fin V → ℝ := fun v => ∑ i : Fin N, w i * softmaxVec (z i) v
    let Q : Fin V → ℝ := fun v => ∑ i : Fin N, w i * softmaxVec (s i) v
    let PH : ℝ := ∑ v ∈ H, P v
    let QH : ℝ := ∑ v ∈ H, Q v
    let bTail : Fin V → ℝ := fun v =>
      if v ∈ H then 0 else Real.log (P v / Q v) - Real.log (PH / QH)
    let Dcoarse : ℝ :=
      PH * Real.log (PH / QH) + ∑ v ∈ Hᶜ, P v * Real.log (P v / Q v)
    0 ≤ Dcoarse ∧
    (∑ i : Fin N, w i * klSoftmax (z i) (fun v => s i v + bTail v)) ≤
      (∑ i : Fin N, w i * klSoftmax (z i) (s i)) - Dcoarse := by
  have h := V73.Sub5.tail_marginal_bias_kl_drop hV w hw hsw z s H hH
  exact ⟨h.2.1, h.2.2.1⟩

/-- Non-tautological `IsLeast` feasible-set dominance of untied vocabulary compression over tied
compression:
1. Every tied feasible vocabulary `E ∈ S_in ∩ S_out` is feasible as `(E, E) ∈ S_in × S_out`.
2. Whenever the tied feasible set attains a minimum `mTied` and the untied feasible set attains a
   minimum `mUntied`, we have `mUntied ≤ mTied`.
3. If in addition some untied pair `(Ein, Eout) ∈ S_in × S_out` strictly improves on `mTied`, then
   `mUntied < mTied` strictly (ruling out zero-gap infimum pathologies). -/
theorem untiedFeasibleDominance {α : Type*} (Sin Sout : Set α) (loss : α → α → ℝ) :
    let tiedVals : Set ℝ := {v | ∃ E ∈ Sin ∩ Sout, v = loss E E}
    let untiedVals : Set ℝ := {v | ∃ Ein ∈ Sin, ∃ Eout ∈ Sout, v = loss Ein Eout}
    (tiedVals ⊆ untiedVals) ∧
    (∀ mTied mUntied : ℝ, IsLeast tiedVals mTied → IsLeast untiedVals mUntied →
      mUntied ≤ mTied ∧
      ((∃ Ein ∈ Sin, ∃ Eout ∈ Sout, loss Ein Eout < mTied) → mUntied < mTied)) := by
  intro tiedVals untiedVals
  have hsub : tiedVals ⊆ untiedVals := by
    rintro v ⟨E, hE, rfl⟩
    exact ⟨E, hE.1, E, hE.2, rfl⟩
  refine ⟨hsub, fun mTied mUntied hT hU => ⟨hU.2 (hsub hT.1), ?_⟩⟩
  rintro ⟨Ein, hEin, Eout, hEout, hlt⟩
  have hle : mUntied ≤ loss Ein Eout := hU.2 ⟨Ein, hEin, Eout, hEout, rfl⟩
  linarith

/-! ## §8. Sharp Fisher Sandwich, Pinsker, MTP Acceptance, Observable Floor & End-to-End Bounds -/

/-- Sharp lower Fisher sandwich coefficient `c_-(R) = (exp(-R) - 1 + R) / R^2` (`1/2` at `R = 0`). -/
def cMinus (R : ℝ) : ℝ :=
  if R = 0 then 1 / 2 else (Real.exp (-R) - 1 + R) / R ^ 2

/-- Sharp upper Fisher sandwich coefficient `c_+(R) = (exp(R) - 1 - R) / R^2` (`1/2` at `R = 0`). -/
def cPlus (R : ℝ) : ℝ :=
  if R = 0 then 1 / 2 else (Real.exp R - 1 - R) / R ^ 2

private theorem int_one_sub_t_exp_neg (R : ℝ) :
    (∫ t in (0 : ℝ)..1, (1 - t) * Real.exp (-t * R)) = cMinus R := by
  by_cases hR : R = 0
  · subst hR
    simp only [cMinus, ↓reduceIte, mul_zero, Real.exp_zero, mul_one]
    have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun x : ℝ => x - x ^ 2 / 2) (1 - t) t := by
      intro t _
      convert (hasDerivAt_id' t).sub ((hasDerivAt_pow 2 t).div_const 2) using 1
      ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
      ((continuous_const.sub continuous_id).intervalIntegrable 0 1)]
    norm_num
  · simp only [cMinus, hR, ↓reduceIte]
    let F : ℝ → ℝ := fun t => -((1 - t) / R - 1 / R ^ 2) * Real.exp (-t * R)
    have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt F ((1 - t) * Real.exp (-t * R)) t := by
      intro t _
      have h1 : HasDerivAt (fun x : ℝ => -((1 - x) / R - 1 / R ^ 2)) (1 / R) t := by
        have ha : HasDerivAt (fun x : ℝ => 1 - x) (-1) t := by
          simpa using (hasDerivAt_id' t).const_sub (1 : ℝ)
        have hb : HasDerivAt (fun x : ℝ => (1 - x) / R - 1 / R ^ 2) (-1 / R) t := by
          simpa using (ha.div_const R).sub_const (1 / R ^ 2)
        convert hb.neg using 1
        ring
      have h2 : HasDerivAt (fun x : ℝ => Real.exp (-x * R)) (-R * Real.exp (-t * R)) t := by
        have he : HasDerivAt (fun x : ℝ => -x * R) (-R) t := by
          simpa using ((hasDerivAt_id' t).neg).mul_const R
        convert he.exp using 1
        ring
      convert h1.mul h2 using 1
      field_simp [hR]
      ring
    have hc : Continuous (fun t : ℝ => (1 - t) * Real.exp (-t * R)) := by fun_prop
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (hc.intervalIntegrable 0 1)]
    dsimp only [F]
    simp only [sub_self, zero_div, zero_sub, neg_neg, neg_mul, one_mul, zero_mul, neg_zero,
      sub_zero, Real.exp_zero, mul_one]
    field_simp [hR]
    ring

private theorem int_one_sub_t_exp_pos (R : ℝ) :
    (∫ t in (0 : ℝ)..1, (1 - t) * Real.exp (t * R)) = cPlus R := by
  by_cases hR : R = 0
  · subst hR
    simp only [cPlus, ↓reduceIte, mul_zero, Real.exp_zero, mul_one]
    have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun x : ℝ => x - x ^ 2 / 2) (1 - t) t := by
      intro t _
      convert (hasDerivAt_id' t).sub ((hasDerivAt_pow 2 t).div_const 2) using 1
      ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
      ((continuous_const.sub continuous_id).intervalIntegrable 0 1)]
    norm_num
  · simp only [cPlus, hR, ↓reduceIte]
    let F : ℝ → ℝ := fun t => ((1 - t) / R + 1 / R ^ 2) * Real.exp (t * R)
    have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt F ((1 - t) * Real.exp (t * R)) t := by
      intro t _
      have h1 : HasDerivAt (fun x : ℝ => (1 - x) / R + 1 / R ^ 2) (-1 / R) t := by
        have ha : HasDerivAt (fun x : ℝ => 1 - x) (-1) t := by
          simpa using (hasDerivAt_id' t).const_sub (1 : ℝ)
        simpa using (ha.div_const R).add_const (1 / R ^ 2)
      have h2 : HasDerivAt (fun x : ℝ => Real.exp (x * R)) (R * Real.exp (t * R)) t := by
        have he : HasDerivAt (fun x : ℝ => x * R) R t := by
          simpa using (hasDerivAt_id' t).mul_const R
        convert he.exp using 1
        ring
      convert h1.mul h2 using 1
      field_simp [hR]
      ring
    have hc : Continuous (fun t : ℝ => (1 - t) * Real.exp (t * R)) := by fun_prop
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (hc.intervalIntegrable 0 1)]
    dsimp only [F]
    simp only [sub_self, zero_div, zero_add, one_mul, zero_mul, Real.exp_zero, sub_zero, mul_one]
    field_simp [hR]
    ring

/-- Nonnegativity of `cMinus R` for every real `R`. -/
theorem cMinus_nonneg (R : ℝ) : 0 ≤ cMinus R := by
  rw [← int_one_sub_t_exp_neg]
  exact intervalIntegral.integral_nonneg (by norm_num) fun t ht =>
    mul_nonneg (by linarith [ht.2]) (Real.exp_pos _).le

/-- Comparison with the coarser `exp(-R) / 2` bound for all `R ≥ 0` (equality at `R = 0`). -/
theorem cMinus_ge_half_exp_neg {R : ℝ} (hR : 0 ≤ R) : Real.exp (-R) / 2 ≤ cMinus R := by
  rw [← int_one_sub_t_exp_neg]
  have hlhs : Real.exp (-R) / 2 = ∫ t in (0 : ℝ)..1, (1 - t) * Real.exp (-R) := by
    rw [intervalIntegral.integral_mul_const]
    have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun x : ℝ => x - x ^ 2 / 2) (1 - t) t := by
      intro t _
      convert (hasDerivAt_id' t).sub ((hasDerivAt_pow 2 t).div_const 2) using 1
      ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
      ((continuous_const.sub continuous_id).intervalIntegrable 0 1)]
    ring
  rw [hlhs]
  apply intervalIntegral.integral_mono_on (by norm_num)
    (((by fun_prop : Continuous fun t : ℝ => (1 - t) * Real.exp (-R))).intervalIntegrable 0 1)
    (((by fun_prop : Continuous fun t : ℝ => (1 - t) * Real.exp (-t * R))).intervalIntegrable 0 1)
  intro t ht
  exact mul_le_mul_of_nonneg_left
    (Real.exp_le_exp.mpr (by nlinarith [ht.1, ht.2, hR])) (by linarith [ht.2])

/-- Comparison with the coarser `exp(R) / 2` bound for all `R ≥ 0` (equality at `R = 0`). -/
theorem cPlus_le_half_exp_pos {R : ℝ} (hR : 0 ≤ R) : cPlus R ≤ Real.exp R / 2 := by
  rw [← int_one_sub_t_exp_pos]
  have hrhs : Real.exp R / 2 = ∫ t in (0 : ℝ)..1, (1 - t) * Real.exp R := by
    rw [intervalIntegral.integral_mul_const]
    have hd : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (fun x : ℝ => x - x ^ 2 / 2) (1 - t) t := by
      intro t _
      convert (hasDerivAt_id' t).sub ((hasDerivAt_pow 2 t).div_const 2) using 1
      ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
      ((continuous_const.sub continuous_id).intervalIntegrable 0 1)]
    ring
  rw [hrhs]
  apply intervalIntegral.integral_mono_on (by norm_num)
    (((by fun_prop : Continuous fun t : ℝ => (1 - t) * Real.exp (t * R))).intervalIntegrable 0 1)
    (((by fun_prop : Continuous fun t : ℝ => (1 - t) * Real.exp R)).intervalIntegrable 0 1)
  intro t ht
  exact mul_le_mul_of_nonneg_left
    (Real.exp_le_exp.mpr (by nlinarith [ht.1, ht.2, hR])) (by linarith [ht.2])

/-- Exact closed-form Fisher sandwich (`0 < V`):
`cMinus R * softmaxVar z u ≤ klSoftmax z (z + u) ≤ cPlus R * softmaxVar z u`,
matching `exp(±R) / 2` at `R = 0` and improving on `exp(±R) / 2` for `R ≥ 0` (via
`cMinus_ge_half_exp_neg` and `cPlus_le_half_exp_pos`). -/
theorem fisherSharpSandwich {V : ℕ} (hV : 0 < V) (z u : Fin V → ℝ) :
    let hne : (Finset.univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, Finset.mem_univ _⟩
    let R : ℝ := Finset.univ.sup' hne u - Finset.univ.inf' hne u
    cMinus R * softmaxVar z u ≤ klSoftmax z (z + u) ∧
    klSoftmax z (z + u) ≤ cPlus R * softmaxVar z u := by
  intro hne R
  let uMax : ℝ := Finset.univ.sup' hne u
  let uMin : ℝ := Finset.univ.inf' hne u
  have hu_bounds : ∀ v : Fin V, uMin ≤ u v ∧ u v ≤ uMax := fun v =>
    ⟨Finset.inf'_le (f := u) (Finset.mem_univ v), Finset.le_sup' (f := u) (Finset.mem_univ v)⟩
  have hvar_min : ∀ (w : Fin V → ℝ) (c : ℝ),
      softmaxVar w u ≤ ∑ v, softmaxVec w v * (u v - c) ^ 2 := by
    intro w c
    unfold softmaxVar
    have hsum1 : ∑ v : Fin V, softmaxVec w v = 1 := by
      unfold softmaxVec
      rw [← Finset.sum_div, div_self (Finset.sum_pos (fun v _ => Real.exp_pos _) hne).ne']
    have hmean : ∑ v : Fin V, softmaxVec w v * (u v - softmaxMean w u) = 0 := by
      have h1 : ∑ v, softmaxVec w v * (u v - softmaxMean w u) =
          (∑ v, softmaxVec w v * u v) - (∑ v, softmaxVec w v) * softmaxMean w u := by
        rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun v _ => by ring
      rw [h1, hsum1, one_mul]; unfold softmaxMean; ring
    have hexp : ∑ v, softmaxVec w v * (u v - c) ^ 2 =
        (∑ v, softmaxVec w v * (u v - softmaxMean w u) ^ 2) +
        (softmaxMean w u - c) ^ 2 := by
      have ht : ∀ v, softmaxVec w v * (u v - c) ^ 2 =
          softmaxVec w v * (u v - softmaxMean w u) ^ 2 +
          2 * (softmaxMean w u - c) * (softmaxVec w v * (u v - softmaxMean w u)) +
          (softmaxMean w u - c) ^ 2 * softmaxVec w v := fun v => by ring
      simp only [ht, sum_add_distrib, ← mul_sum, hmean, hsum1, mul_zero, add_zero, mul_one]
    linarith [sq_nonneg (softmaxMean w u - c)]
  have hratio : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∀ v : Fin V,
      Real.exp (-t * R) * softmaxVec z v ≤ softmaxVec (z + t • u) v ∧
      softmaxVec (z + t • u) v ≤ Real.exp (t * R) * softmaxVec z v := by
    intro t ht v
    have hZ0 : 0 < ∑ w : Fin V, Real.exp (z w) := Finset.sum_pos (fun w _ => Real.exp_pos _) hne
    have hZt : 0 < ∑ w : Fin V, Real.exp ((z + t • u) w) :=
      Finset.sum_pos (fun w _ => Real.exp_pos _) hne
    have hpt_lo : ∀ w : Fin V, Real.exp (t * uMin) * Real.exp (z w) ≤ Real.exp ((z + t • u) w) := by
      intro w; rw [← Real.exp_add]; apply Real.exp_le_exp.mpr
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      linarith [mul_le_mul_of_nonneg_left (hu_bounds w).1 ht.1]
    have hpt_hi : ∀ w : Fin V, Real.exp ((z + t • u) w) ≤ Real.exp (t * uMax) * Real.exp (z w) := by
      intro w; rw [← Real.exp_add]; apply Real.exp_le_exp.mpr
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      linarith [mul_le_mul_of_nonneg_left (hu_bounds w).2 ht.1]
    have hZ_lo : Real.exp (t * uMin) * (∑ w, Real.exp (z w)) ≤ ∑ w, Real.exp ((z + t • u) w) := by
      rw [Finset.mul_sum]; exact Finset.sum_le_sum fun w _ => hpt_lo w
    have hZ_hi : (∑ w, Real.exp ((z + t • u) w)) ≤ Real.exp (t * uMax) * (∑ w, Real.exp (z w)) := by
      rw [Finset.mul_sum]; exact Finset.sum_le_sum fun w _ => hpt_hi w
    have heq_lo : Real.exp (-t * R) = Real.exp (t * uMin) / Real.exp (t * uMax) := by
      rw [← Real.exp_sub]; congr 1; dsimp only [R]; ring
    have heq_hi : Real.exp (t * R) = Real.exp (t * uMax) / Real.exp (t * uMin) := by
      rw [← Real.exp_sub]; congr 1; dsimp only [R]; ring
    constructor
    · rw [heq_lo]; unfold softmaxVec
      rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos (Real.exp_pos _) hZ0) hZt]
      nlinarith [mul_le_mul (hpt_lo v) hZ_hi hZt.le (Real.exp_pos _).le]
    · rw [heq_hi]; unfold softmaxVec
      rw [div_mul_div_comm, div_le_div_iff₀ hZt (mul_pos (Real.exp_pos _) hZ0)]
      nlinarith [mul_le_mul (hpt_hi v) hZ_lo
        (mul_nonneg (Real.exp_pos _).le hZ0.le) (mul_nonneg (Real.exp_pos _).le (Real.exp_pos _).le)]
  have hvar : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      Real.exp (-t * R) * softmaxVar z u ≤ softmaxVar (z + t • u) u ∧
      softmaxVar (z + t • u) u ≤ Real.exp (t * R) * softmaxVar z u := by
    intro t ht
    constructor
    · calc Real.exp (-t * R) * softmaxVar z u
          ≤ Real.exp (-t * R) * ∑ v, softmaxVec z v * (u v - softmaxMean (z + t • u) u) ^ 2 :=
            mul_le_mul_of_nonneg_left (hvar_min z _) (Real.exp_pos _).le
        _ = ∑ v, (Real.exp (-t * R) * softmaxVec z v) * (u v - softmaxMean (z + t • u) u) ^ 2 := by
            rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun v _ => by ring
        _ ≤ ∑ v, softmaxVec (z + t • u) v * (u v - softmaxMean (z + t • u) u) ^ 2 :=
            Finset.sum_le_sum fun v _ => mul_le_mul_of_nonneg_right (hratio t ht v).1 (sq_nonneg _)
    · calc softmaxVar (z + t • u) u
          ≤ ∑ v, softmaxVec (z + t • u) v * (u v - softmaxMean z u) ^ 2 := hvar_min (z + t • u) _
        _ ≤ ∑ v, (Real.exp (t * R) * softmaxVec z v) * (u v - softmaxMean z u) ^ 2 :=
            Finset.sum_le_sum fun v _ => mul_le_mul_of_nonneg_right (hratio t ht v).2 (sq_nonneg _)
        _ = Real.exp (t * R) * softmaxVar z u := by
            unfold softmaxVar
            rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun v _ => by ring
  have hc_var : Continuous (fun t : ℝ => (1 - t) * softmaxVar (z + t • u) u) := by
    have hp (v : Fin V) : Continuous (fun t : ℝ => softmaxVec (z + t • u) v) := by
      unfold softmaxVec
      refine Continuous.div ?_ ?_ fun t =>
        (Finset.sum_pos (fun w _ => Real.exp_pos _) hne).ne'
      · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; fun_prop
      · simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; fun_prop
    refine (continuous_const.sub continuous_id).mul ?_
    unfold softmaxVar softmaxMean
    exact continuous_finsetSum _ fun v _ => (hp v).mul
      ((continuous_const.sub (continuous_finsetSum _ fun w _ =>
        (hp w).mul continuous_const)).pow 2)
  rw [V73.Vocab.pathIntegral hV z u]
  constructor
  · calc cMinus R * softmaxVar z u
        = (∫ t in (0 : ℝ)..1, (1 - t) * Real.exp (-t * R)) * softmaxVar z u := by
          rw [int_one_sub_t_exp_neg]
      _ = ∫ t in (0 : ℝ)..1, ((1 - t) * Real.exp (-t * R)) * softmaxVar z u := by
          rw [intervalIntegral.integral_mul_const]
      _ ≤ ∫ t in (0 : ℝ)..1, (1 - t) * softmaxVar (z + t • u) u := by
          apply intervalIntegral.integral_mono_on (by norm_num)
            (((by fun_prop : Continuous fun t : ℝ =>
              ((1 - t) * Real.exp (-t * R)) * softmaxVar z u)).intervalIntegrable 0 1)
            (hc_var.intervalIntegrable 0 1)
          intro t ht
          rw [mul_assoc]
          exact mul_le_mul_of_nonneg_left (hvar t ht).1 (by linarith [ht.2])
  · calc (∫ t in (0 : ℝ)..1, (1 - t) * softmaxVar (z + t • u) u)
        ≤ ∫ t in (0 : ℝ)..1, ((1 - t) * Real.exp (t * R)) * softmaxVar z u := by
          apply intervalIntegral.integral_mono_on (by norm_num)
            (hc_var.intervalIntegrable 0 1)
            (((by fun_prop : Continuous fun t : ℝ =>
              ((1 - t) * Real.exp (t * R)) * softmaxVar z u)).intervalIntegrable 0 1)
          intro t ht
          rw [mul_assoc]
          exact mul_le_mul_of_nonneg_left (hvar t ht).2 (by linarith [ht.2])
      _ = (∫ t in (0 : ℝ)..1, (1 - t) * Real.exp (t * R)) * softmaxVar z u := by
          rw [intervalIntegral.integral_mul_const]
      _ = cPlus R * softmaxVar z u := by rw [int_one_sub_t_exp_pos]

private theorem log_sum_ineq {ι : Type*} (S : Finset ι) (p q : ι → ℝ)
    (hp : ∀ i ∈ S, 0 < p i) (hq : ∀ i ∈ S, 0 < q i) (hSne : S.Nonempty) :
    (∑ i ∈ S, p i) * Real.log ((∑ i ∈ S, p i) / (∑ i ∈ S, q i)) ≤
      ∑ i ∈ S, p i * Real.log (p i / q i) := by
  have hP : 0 < ∑ i ∈ S, p i := sum_pos hp hSne
  have hQ : 0 < ∑ i ∈ S, q i := sum_pos hq hSne
  have hterm : ∀ i ∈ S, p i * (1 - (q i / p i) * ((∑ j ∈ S, p j) / (∑ j ∈ S, q j))) ≤
      p i * Real.log ((p i / q i) * ((∑ j ∈ S, q j) / (∑ j ∈ S, p j))) := by
    intro i hi
    have hr : 0 < (q i / p i) * ((∑ j ∈ S, p j) / (∑ j ∈ S, q j)) :=
      mul_pos (div_pos (hq i hi) (hp i hi)) (div_pos hP hQ)
    have hlog := Real.log_le_sub_one_of_pos hr
    have hinv : ((q i / p i) * ((∑ j ∈ S, p j) / (∑ j ∈ S, q j)))⁻¹ =
        (p i / q i) * ((∑ j ∈ S, q j) / (∑ j ∈ S, p j)) := by
      field_simp [(hp i hi).ne', (hq i hi).ne', hP.ne', hQ.ne']
    rw [← hinv, Real.log_inv]
    exact mul_le_mul_of_nonneg_left (by linarith) (hp i hi).le
  have hsum_le := sum_le_sum hterm
  have hlhs : ∑ i ∈ S, p i * (1 - (q i / p i) * ((∑ j ∈ S, p j) / (∑ j ∈ S, q j))) = 0 := by
    have h1 : ∀ i ∈ S, p i * (1 - (q i / p i) * ((∑ j ∈ S, p j) / (∑ j ∈ S, q j))) =
        p i - q i * ((∑ j ∈ S, p j) / (∑ j ∈ S, q j)) := by
      intro i hi; field_simp [(hp i hi).ne']
    rw [sum_congr rfl h1, sum_sub_distrib, ← sum_mul, mul_div_cancel₀ _ hQ.ne', sub_self]
  have hrhs : ∑ i ∈ S, p i * Real.log ((p i / q i) * ((∑ j ∈ S, q j) / (∑ j ∈ S, p j))) =
      (∑ i ∈ S, p i * Real.log (p i / q i)) -
        (∑ i ∈ S, p i) * Real.log ((∑ i ∈ S, p i) / (∑ i ∈ S, q i)) := by
    have h1 : ∀ i ∈ S, p i * Real.log ((p i / q i) * ((∑ j ∈ S, q j) / (∑ j ∈ S, p j))) =
        p i * Real.log (p i / q i) - p i * Real.log ((∑ j ∈ S, p j) / (∑ j ∈ S, q j)) := by
      intro i hi
      have hflip : Real.log ((∑ j ∈ S, q j) / (∑ j ∈ S, p j)) =
          -Real.log ((∑ j ∈ S, p j) / (∑ j ∈ S, q j)) := by
        rw [Real.log_div hQ.ne' hP.ne', Real.log_div hP.ne' hQ.ne']; ring
      rw [Real.log_mul (div_pos (hp i hi) (hq i hi)).ne' (div_pos hQ hP).ne', hflip]
      ring
    rw [sum_congr rfl h1, sum_sub_distrib, ← sum_mul]
  rw [hlhs, hrhs] at hsum_le
  linarith

private theorem binary_pinsker {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb0 : 0 < b) (hb1 : b < 1) :
    2 * (a - b) ^ 2 ≤ a * Real.log (a / b) + (1 - a) * Real.log ((1 - a) / (1 - b)) := by
  let g : ℝ → ℝ := fun x =>
    x * Real.log (x / b) + (1 - x) * Real.log ((1 - x) / (1 - b)) - 2 * (x - b) ^ 2
  let g' : ℝ → ℝ := fun x =>
    Real.log (x / b) - Real.log ((1 - x) / (1 - b)) - 4 * (x - b)
  have hg' : ∀ x ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt g (g' x) x := by
    intro x hx
    have hx0 : x ≠ 0 := hx.1.ne'
    have h1x : 1 - x ≠ 0 := (sub_pos.mpr hx.2).ne'
    have h1 : HasDerivAt (fun t => t * Real.log (t / b)) (Real.log (x / b) + 1) x := by
      have hl : HasDerivAt (fun t => Real.log (t / b)) (x⁻¹) x := by
        have hd := (hasDerivAt_id' x).div_const b
        convert hd.log (div_pos hx.1 hb0).ne' using 1
        field_simp [hx0, hb0.ne']
      convert (hasDerivAt_id' x).mul hl using 1
      field_simp [hx0]
    have h2 : HasDerivAt (fun t => (1 - t) * Real.log ((1 - t) / (1 - b)))
        (-Real.log ((1 - x) / (1 - b)) - 1) x := by
      have h1t : HasDerivAt (fun t => 1 - t) (-1) x := by
        simpa using (hasDerivAt_id' x).const_sub (1 : ℝ)
      have hl : HasDerivAt (fun t => Real.log ((1 - t) / (1 - b))) (-(1 - x)⁻¹) x := by
        have hd := h1t.div_const (1 - b)
        convert hd.log (div_pos (sub_pos.mpr hx.2) (sub_pos.mpr hb1)).ne' using 1
        field_simp [h1x, (sub_pos.mpr hb1).ne']
      convert h1t.mul hl using 1
      field_simp [h1x]
      ring
    have h3 : HasDerivAt (fun t => 2 * (t - b) ^ 2) (4 * (x - b)) x := by
      have hs := ((hasDerivAt_id' x).sub_const b).pow 2
      convert hs.const_mul 2 using 1
      ring
    convert (h1.add h2).sub h3 using 1
    dsimp only [g']; ring
  have hg'' : ∀ x ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt g' (1 / (x * (1 - x)) - 4) x := by
    intro x hx
    have hx0 : x ≠ 0 := hx.1.ne'
    have h1x : 1 - x ≠ 0 := (sub_pos.mpr hx.2).ne'
    have h1 : HasDerivAt (fun t => Real.log (t / b)) (x⁻¹) x := by
      have hd := (hasDerivAt_id' x).div_const b
      convert hd.log (div_pos hx.1 hb0).ne' using 1
      field_simp [hx0, hb0.ne']
    have h2 : HasDerivAt (fun t => Real.log ((1 - t) / (1 - b))) (-(1 - x)⁻¹) x := by
      have h1t : HasDerivAt (fun t => 1 - t) (-1) x := by
        simpa using (hasDerivAt_id' x).const_sub (1 : ℝ)
      have hd := h1t.div_const (1 - b)
      convert hd.log (div_pos (sub_pos.mpr hx.2) (sub_pos.mpr hb1)).ne' using 1
      field_simp [h1x, (sub_pos.mpr hb1).ne']
    have h3 : HasDerivAt (fun t => 4 * (t - b)) 4 x := by
      convert ((hasDerivAt_id' x).sub_const b).const_mul 4 using 1
      ring
    convert (h1.sub h2).sub h3 using 1
    field_simp [hx0, h1x]
    ring
  have hconv : MonotoneOn g' (Set.Ioo 0 1) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ioo 0 1)
      (fun x hx => (hg'' x hx).continuousAt.continuousWithinAt)
      (fun x hx => (hg'' x (interior_subset hx)).differentiableAt.differentiableWithinAt) ?_
    intro x hx
    have hx' : x ∈ Set.Ioo (0 : ℝ) 1 := interior_subset hx
    rw [(hg'' x hx').deriv]
    have hprod : 0 < x * (1 - x) := mul_pos hx'.1 (sub_pos.mpr hx'.2)
    have hle : x * (1 - x) ≤ 1 / 4 := by nlinarith [sq_nonneg (x - 1 / 2)]
    have hge : 4 ≤ 1 / (x * (1 - x)) := by
      rw [le_div_iff₀ hprod]; linarith
    linarith
  have hgb : g b = 0 := by
    dsimp only [g]
    rw [div_self hb0.ne', div_self (sub_pos.mpr hb1).ne', Real.log_one, sub_self]
    ring
  have hg'b : g' b = 0 := by
    dsimp only [g']
    rw [div_self hb0.ne', div_self (sub_pos.mpr hb1).ne', Real.log_one, sub_self]
    ring
  suffices h0 : 0 ≤ g a by dsimp only [g] at h0; linarith
  rcases le_total b a with hba | hab
  · have hmon : MonotoneOn g (Set.Icc b a) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc b a)
        (fun x hx => (hg' x ⟨lt_of_lt_of_le hb0 hx.1, lt_of_le_of_lt hx.2 ha1⟩).continuousAt.continuousWithinAt)
        (fun x hx => (hg' x ⟨lt_of_lt_of_le hb0 (interior_subset hx).1,
          lt_of_le_of_lt (interior_subset hx).2 ha1⟩).differentiableAt.differentiableWithinAt) ?_
      intro x hx
      have hx' : x ∈ Set.Ioo (0 : ℝ) 1 :=
        ⟨lt_of_lt_of_le hb0 (interior_subset hx).1, lt_of_le_of_lt (interior_subset hx).2 ha1⟩
      rw [(hg' x hx').deriv, ← hg'b]
      exact hconv ⟨hb0, hb1⟩ hx' (interior_subset hx).1
    rw [← hgb]
    exact hmon ⟨le_rfl, hba⟩ ⟨hba, le_rfl⟩ hba
  · have hanti : AntitoneOn g (Set.Icc a b) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc a b)
        (fun x hx => (hg' x ⟨lt_of_lt_of_le ha0 hx.1, lt_of_le_of_lt hx.2 hb1⟩).continuousAt.continuousWithinAt)
        (fun x hx => (hg' x ⟨lt_of_lt_of_le ha0 (interior_subset hx).1,
          lt_of_le_of_lt (interior_subset hx).2 hb1⟩).differentiableAt.differentiableWithinAt) ?_
      intro x hx
      have hx' : x ∈ Set.Ioo (0 : ℝ) 1 :=
        ⟨lt_of_lt_of_le ha0 (interior_subset hx).1, lt_of_le_of_lt (interior_subset hx).2 hb1⟩
      rw [(hg' x hx').deriv, ← hg'b]
      exact hconv hx' ⟨hb0, hb1⟩ (interior_subset hx).2
    rw [← hgb]
    exact hanti ⟨le_rfl, hab⟩ ⟨hab, le_rfl⟩ hab

/-- Exact finite Pinsker inequality: for any positive normalized distributions `p, q : Fin V → ℝ`,
`2 * TV(p, q)^2 ≤ ∑_v p_v log(p_v / q_v)` where `TV(p, q) = (1/2) ∑_v |p_v - q_v|`. -/
theorem pinskerFinite {V : ℕ} (p q : Fin V → ℝ)
    (hp : ∀ v, 0 < p v) (hq : ∀ v, 0 < q v)
    (hsp : ∑ v, p v = 1) (hsq : ∑ v, q v = 1) :
    let tv := (1 / 2 : ℝ) * ∑ v, |p v - q v|
    2 * tv ^ 2 ≤ ∑ v, p v * Real.log (p v / q v) := by
  intro tv
  let A : Finset (Fin V) := Finset.univ.filter fun v => q v ≤ p v
  have htv_eq : tv = (∑ v ∈ A, p v) - (∑ v ∈ A, q v) := by
    have hsplit : ∑ v, |p v - q v| = (∑ v ∈ A, (p v - q v)) + (∑ v ∈ Aᶜ, (q v - p v)) := by
      rw [← Finset.sum_add_sum_compl A]
      congr 1
      · refine sum_congr rfl fun v hv => abs_of_nonneg (sub_nonneg.mpr (mem_filter.mp hv).2)
      · refine sum_congr rfl fun v hv => ?_
        have hlt : p v < q v := not_le.mp fun hle => (mem_compl.mp hv) (mem_filter.mpr ⟨mem_univ v, hle⟩)
        rw [abs_of_neg (by linarith)]; ring
    have hbal : ∑ v ∈ Aᶜ, (q v - p v) = ∑ v ∈ A, (p v - q v) := by
      have hp1 : (∑ v ∈ A, p v) + (∑ v ∈ Aᶜ, p v) = 1 := by rw [Finset.sum_add_sum_compl, hsp]
      have hq1 : (∑ v ∈ A, q v) + (∑ v ∈ Aᶜ, q v) = 1 := by rw [Finset.sum_add_sum_compl, hsq]
      rw [sum_sub_distrib, sum_sub_distrib]; linarith
    dsimp only [tv]
    rw [hsplit, hbal, sum_sub_distrib]; ring
  have hkl_nonneg : 0 ≤ ∑ v, p v * Real.log (p v / q v) := by
    have h1 : ∀ v : Fin V, p v - q v ≤ p v * Real.log (p v / q v) := by
      intro v
      have hlog := Real.log_le_sub_one_of_pos (div_pos (hq v) (hp v))
      have hflip : Real.log (q v / p v) = -Real.log (p v / q v) := by
        rw [Real.log_div (hq v).ne' (hp v).ne', Real.log_div (hp v).ne' (hq v).ne']; ring
      rw [hflip] at hlog
      have hm := mul_le_mul_of_nonneg_left (by linarith : 1 - q v / p v ≤ Real.log (p v / q v)) (hp v).le
      have heq : p v * (1 - q v / p v) = p v - q v := by field_simp [(hp v).ne']
      linarith
    have hs := sum_le_sum (s := univ) fun v _ => h1 v
    rw [sum_sub_distrib, hsp, hsq, sub_self] at hs
    exact hs
  by_cases hAempty : A = ∅
  · have htv0 : tv = 0 := by rw [htv_eq, hAempty]; simp
    rw [htv0]; norm_num; exact hkl_nonneg
  · by_cases hAcempty : Aᶜ = ∅
    · have hAuniv : A = univ := by
        ext v
        simp only [mem_univ, iff_true]
        by_contra hv
        exact (Finset.eq_empty_iff_forall_notMem.mp hAcempty v) (mem_compl.mpr hv)
      have htv0 : tv = 0 := by rw [htv_eq, hAuniv, hsp, hsq, sub_self]
      rw [htv0]; norm_num; exact hkl_nonneg
    · have hAne : A.Nonempty := nonempty_iff_ne_empty.mpr hAempty
      have hAcne : Aᶜ.Nonempty := nonempty_iff_ne_empty.mpr hAcempty
      let a := ∑ v ∈ A, p v
      let b := ∑ v ∈ A, q v
      have ha0 : 0 < a := sum_pos (fun v _ => hp v) hAne
      have hb0 : 0 < b := sum_pos (fun v _ => hq v) hAne
      have ha_c : ∑ v ∈ Aᶜ, p v = 1 - a := by
        have := Finset.sum_add_sum_compl A p; linarith
      have hb_c : ∑ v ∈ Aᶜ, q v = 1 - b := by
        have := Finset.sum_add_sum_compl A q; linarith
      have ha1 : a < 1 := by
        have : 0 < ∑ v ∈ Aᶜ, p v := sum_pos (fun v _ => hp v) hAcne
        linarith
      have hb1 : b < 1 := by
        have : 0 < ∑ v ∈ Aᶜ, q v := sum_pos (fun v _ => hq v) hAcne
        linarith
      have hls1 := log_sum_ineq A p q (fun v _ => hp v) (fun v _ => hq v) hAne
      have hls2 := log_sum_ineq Aᶜ p q (fun v _ => hp v) (fun v _ => hq v) hAcne
      rw [ha_c, hb_c] at hls2
      have hbp := binary_pinsker ha0 ha1 hb0 hb1
      rw [htv_eq]
      calc 2 * (a - b) ^ 2
          ≤ a * Real.log (a / b) + (1 - a) * Real.log ((1 - a) / (1 - b)) := hbp
        _ ≤ (∑ v ∈ A, p v * Real.log (p v / q v)) + (∑ v ∈ Aᶜ, p v * Real.log (p v / q v)) :=
            add_le_add hls1 hls2
        _ = ∑ v, p v * Real.log (p v / q v) := Finset.sum_add_sum_compl A _

/-- Speculative single-token MTP acceptance-rate lower bound: for strictly positive normalized
distributions `p, q : Fin V → ℝ` (`∀ v, 0 < p v`, `∀ v, 0 < q v`, `∑ p = 1`, `∑ q = 1`), the
single-token rejection-sampling overlap `∑ min(p_v, q_v) = 1 - TV(p, q)` satisfies
`1 - √(KL(p ‖ q) / 2) ≤ ∑ min(p_v, q_v)`. -/
theorem mtpAcceptance {V : ℕ} (p q : Fin V → ℝ)
    (hp : ∀ v, 0 < p v) (hq : ∀ v, 0 < q v)
    (hsp : ∑ v, p v = 1) (hsq : ∑ v, q v = 1) :
    1 - Real.sqrt ((∑ v, p v * Real.log (p v / q v)) / 2) ≤ ∑ v, min (p v) (q v) := by
  have hmin : ∑ v, min (p v) (q v) = 1 - (1 / 2 : ℝ) * ∑ v, |p v - q v| := by
    have hpt : ∀ v, min (p v) (q v) = (p v + q v - |p v - q v|) / 2 := fun v => by
      rcases le_total (p v) (q v) with hle | hle
      · rw [min_eq_left hle, abs_of_nonpos (by linarith)]; ring
      · rw [min_eq_right hle, abs_of_nonneg (by linarith)]; ring
    simp only [hpt, ← Finset.sum_div, sum_sub_distrib, sum_add_distrib, hsp, hsq]
    ring
  rw [hmin]
  have hpin := pinskerFinite p q hp hq hsp hsq
  have htv_nn : 0 ≤ (1 / 2 : ℝ) * ∑ v, |p v - q v| :=
    mul_nonneg (by norm_num) (sum_nonneg fun v _ => abs_nonneg _)
  have hsq_le : ((1 / 2 : ℝ) * ∑ v, |p v - q v|) ^ 2 ≤ (∑ v, p v * Real.log (p v / q v)) / 2 := by
    linarith
  have htv_le : (1 / 2 : ℝ) * ∑ v, |p v - q v| ≤
      Real.sqrt ((∑ v, p v * Real.log (p v / q v)) / 2) := by
    rw [← Real.sqrt_sq htv_nn]
    exact Real.sqrt_le_sqrt hsq_le
  linarith

/-- Observable internal-error-to-KL lower floor: whenever the weighted Fisher variance satisfies
`√(∑ w_t Var_{z_t}(u_t)) ≥ μ √E - ξ` and every context logit oscillation is bounded by `R⋆ ≥ 0`
(with `cMinus R⋆ ≤ cMinus R_t`), the weighted forward KL obeys
`cMinus R⋆ * (max 0 (μ √E - ξ))^2 ≤ ∑ w_t klSoftmax (z_t) (z_t + u_t)`. -/
theorem observableFloor {N V : ℕ} (hV : 0 < V)
    (w : Fin N → ℝ) (hw : ∀ t, 0 ≤ w t) (z u : Fin N → Fin V → ℝ)
    (Rstar μ E ξ : ℝ)
    (hc : ∀ t : Fin N,
      let hne : (Finset.univ : Finset (Fin V)).Nonempty := ⟨⟨0, hV⟩, Finset.mem_univ _⟩
      cMinus Rstar ≤ cMinus (Finset.univ.sup' hne (u t) - Finset.univ.inf' hne (u t)))
    (hobs : μ * Real.sqrt E - ξ ≤ Real.sqrt (∑ t, w t * softmaxVar (z t) (u t))) :
    cMinus Rstar * (max 0 (μ * Real.sqrt E - ξ)) ^ 2 ≤
      ∑ t, w t * klSoftmax (z t) (z t + u t) := by
  have hvar_nn : ∀ t, 0 ≤ softmaxVar (z t) (u t) := fun t =>
    sum_nonneg fun v _ => mul_nonneg
      (div_nonneg (Real.exp_pos _).le (sum_pos (fun w' _ => Real.exp_pos _) ⟨⟨0, hV⟩, mem_univ _⟩).le)
      (sq_nonneg _)
  have hsum_nn : 0 ≤ ∑ t, w t * softmaxVar (z t) (u t) :=
    sum_nonneg fun t _ => mul_nonneg (hw t) (hvar_nn t)
  have hmax_le : max 0 (μ * Real.sqrt E - ξ) ≤ Real.sqrt (∑ t, w t * softmaxVar (z t) (u t)) :=
    max_le (Real.sqrt_nonneg _) hobs
  have hsq : (max 0 (μ * Real.sqrt E - ξ)) ^ 2 ≤ ∑ t, w t * softmaxVar (z t) (u t) := by
    have h1 := sq_le_sq₀ (le_max_left 0 _) (Real.sqrt_nonneg _) |>.mpr hmax_le
    rwa [Real.sq_sqrt hsum_nn] at h1
  calc cMinus Rstar * (max 0 (μ * Real.sqrt E - ξ)) ^ 2
      ≤ cMinus Rstar * (∑ t, w t * softmaxVar (z t) (u t)) :=
        mul_le_mul_of_nonneg_left hsq (cMinus_nonneg Rstar)
    _ = ∑ t, w t * (cMinus Rstar * softmaxVar (z t) (u t)) := by
        rw [Finset.mul_sum]; exact sum_congr rfl fun t _ => by ring
    _ ≤ ∑ t, w t * klSoftmax (z t) (z t + u t) := by
        refine sum_le_sum fun t _ => mul_le_mul_of_nonneg_left ?_ (hw t)
        exact (mul_le_mul_of_nonneg_right (hc t) (hvar_nn t)).trans
          (fisherSharpSandwich hV (z t) (u t)).1

/-- Exact affine Vision-Encoder merger projector gauge transport: under an orthogonal text-space
gauge `Q`, transforming the Vision merger output layer `(W_merge, b_merge) ↦ (Q W_merge, Q b_merge)`
maps every merged visual patch vector `y = W_merge x + b_merge` identically to `Q y`. -/
theorem visionProjectorGauge {dV dT : ℕ} (Q : Rect dT dT) (W : Rect dT dV)
    (b : Fin dT → ℝ) (x : Fin dV → ℝ) :
    (Q * W).mulVec x + Q.mulVec b = Q.mulVec (W.mulVec x + b) := by
  rw [Matrix.mulVec_add, Matrix.mulVec_mulVec]

/-- Propagation of scalar hidden-state perturbation radii across all `96` Flash-Next residual
sublayers (`48` layers × `2` GR sublayers/layer). -/
theorem propagate (x L b : ℕ → ℝ) (u : ℝ)
    (hl : ∀ i, 0 ≤ L i) (hx : x 0 ≤ u) (hs : ∀ i, x (i + 1) ≤ L i * x i + b i) :
    x 96 ≤ V70.transportBudget L b u 96 :=
  V70.transportBudget_unroll_and_ATG_drift.1 x L b u hl hx hs 96

/-- Terminal global Hoeffding KL upper bound from uniform logit radius `|s_i - z_i| ≤ a`:
`klSoftmax z s ≤ a^2 / 2`. -/
theorem terminal {n : ℕ} (hn : 0 < n) (z s : Fin n → ℝ) (a : ℝ)
    (ha : ∀ i, |s i - z i| ≤ a) :
    V70.klSoftmax z s ≤ a ^ 2 / 2 := by
  obtain ⟨hnn, hb, _, _, _, hk, _⟩ := V70.logit_oscillation_ce_tv_kl_cert hn z s
  nlinarith [pow_le_pow_left₀ hnn (hb ha) 2]

/-- End-to-end 96-sublayer certified KL upper bound composing initial input radius `u`, sublayer
Lipschitz factors `L`, local sublayer defects `b`, output head defect `c`, and output-head
Lipschitz constant `k`: `klSoftmax z s ≤ (c + k * transportBudget L b u 96)^2 / 2`. -/
theorem absorb {n : ℕ} (hn : 0 < n) (z s : Fin n → ℝ) (a : ℝ)
    (ha : ∀ i, |s i - z i| ≤ a) (x L b : ℕ → ℝ) (u c k : ℝ)
    (hk : 0 ≤ k) (hc : a ≤ c + k * x 96)
    (hl : ∀ i, 0 ≤ L i) (hx : x 0 ≤ u) (hs : ∀ i, x (i + 1) ≤ L i * x i + b i) :
    V70.klSoftmax z s ≤ (c + k * V70.transportBudget L b u 96) ^ 2 / 2 := by
  apply terminal hn z s
  exact fun i => (ha i).trans (hc.trans
    (add_le_add_right (mul_le_mul_of_nonneg_left (propagate x L b u hl hx hs) hk) _))

/-- Post-tail-bias certified aggregate KL upper bound combining any per-context upper certificate
`cert_i ≥ klSoftmax (z_i) (s_i)` with the closed-form head-preserving tail bias drop `D_coarse`. -/
theorem postBiasCert {N V : ℕ} (hV : 0 < V)
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (hsw : ∑ i, w i = 1)
    (z s : Fin N → Fin V → ℝ) (cert : Fin N → ℝ)
    (hcert : ∀ i, klSoftmax (z i) (s i) ≤ cert i)
    (H : Finset (Fin V)) (hH : H.Nonempty) :
    let P : Fin V → ℝ := fun v => ∑ i : Fin N, w i * softmaxVec (z i) v
    let Q : Fin V → ℝ := fun v => ∑ i : Fin N, w i * softmaxVec (s i) v
    let PH : ℝ := ∑ v ∈ H, P v
    let QH : ℝ := ∑ v ∈ H, Q v
    let bTail : Fin V → ℝ := fun v =>
      if v ∈ H then 0 else Real.log (P v / Q v) - Real.log (PH / QH)
    let Dcoarse : ℝ :=
      PH * Real.log (PH / QH) + ∑ v ∈ Hᶜ, P v * Real.log (P v / Q v)
    (∑ i : Fin N, w i * klSoftmax (z i) (fun v => s i v + bTail v)) ≤
      (∑ i : Fin N, w i * cert i) - Dcoarse := by
  intro P Q PH QH bTail Dcoarse
  have hbias := (independentOutputBias hV w hw hsw z s H hH).2
  have hpre : (∑ i : Fin N, w i * klSoftmax (z i) (s i)) ≤ ∑ i : Fin N, w i * cert i :=
    sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hcert i) (hw i)
  linarith

/-- Twelve-QSA defect reduction: when the initial defect is `0` and every non-QSA sublayer
`j < 96` (`j % 8 ≠ 6`) has `b j = 0`, the 96-sublayer transport budget collapses to the sum over
ONLY the `12` QSA attention sublayers `j ∈ {6, 14, …, 94}`. -/
theorem onlyQSA (L b : ℕ → ℝ) (hzero : ∀ j < 96, j % 8 ≠ 6 → b j = 0) :
    V70.transportBudget L b 0 96 =
      ∑ j ∈ (Finset.range 96).filter (fun j => j % 8 = 6),
        (∏ i ∈ Finset.Ico (j + 1) 96, L i) * b j := by
  rw [V70.transportBudget_unroll_and_ATG_drift.2.1, mul_zero, zero_add, Finset.sum_filter]
  refine Finset.sum_congr rfl fun j hjmem => ?_
  have hj96 : j < 96 := Finset.mem_range.mp hjmem
  by_cases hj : j % 8 = 6
  · rw [ite_eq_left hj]
  · rw [ite_eq_right hj, hzero j hj96 hj, mul_zero]

/-- Conditional zero-defect specialization of `absorb`: whenever the initial radius, all `96`
sublayer defects, and the output-head defect vanish under the recurrence hypotheses, `klSoftmax z s = 0`
(indeed the scalar hypotheses force `a = 0` and `s = z`). -/
theorem exactTransportZero {n : ℕ} (hn : 0 < n) (z s : Fin n → ℝ) (a : ℝ)
    (ha : ∀ i, |s i - z i| ≤ a) (x L : ℕ → ℝ) (k : ℝ)
    (hk : 0 ≤ k) (hc : a ≤ k * x 96)
    (hl : ∀ i, 0 ≤ L i) (hx : x 0 ≤ 0) (hs : ∀ i, x (i + 1) ≤ L i * x i) :
    V70.klSoftmax z s = 0 := by
  have hbud : V70.transportBudget L (fun _ => 0) 0 96 = 0 := by
    rw [V70.transportBudget_unroll_and_ATG_drift.2.1]
    simp
  have hle : V70.klSoftmax z s ≤ 0 := by
    have habs := absorb hn z s a ha x L (fun _ => 0) 0 0 k hk (by simpa using hc) hl hx
      (fun i => by simpa using hs i)
    rw [hbud] at habs
    simpa using habs
  have hge : 0 ≤ V70.klSoftmax z s := by
    have hfs := (fisherSharpSandwich hn z (s - z)).1
    have hadd : z + (s - z) = s := by ext v; simp
    rw [hadd] at hfs
    have hvar_nn : 0 ≤ softmaxVar z (s - z) :=
      sum_nonneg fun v _ => mul_nonneg
        (div_nonneg (Real.exp_pos _).le (sum_pos (fun w' _ => Real.exp_pos _) ⟨⟨0, hn⟩, mem_univ _⟩).le)
        (sq_nonneg _)
    exact (mul_nonneg (cMinus_nonneg _) hvar_nn).trans hfs
  linarith

end

end Chord.V73.Qwen38FlashNext
