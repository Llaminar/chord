-- Copyright (c) 2026 David Sanftenberg. All rights reserved.
-- Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Source: https://github.com/Llaminar/chord

import Chord.UniversalParetoHubV80
namespace Chord.V80.ExecutableHub
open Finset Chord Chord.V67 Chord.V70 Chord.V70.ZeroBackprop Chord.V71 Chord.V73
open Chord.V73.GroupedPaged.Subquadratic Chord.V73.OneShotQwen35 Chord.V73.UnifiedRep
open Chord.V80.ParetoHub

/-- Deployment policy parameters separating precision, batching, context length, and budget ceilings from architecture and hardware. -/
structure DeploymentPolicy where
  /-- Bytes per resident weight parameter. -/
  weightBytes : ℕ
  /-- Bytes per recurrent state element. -/
  stateBytesPerElem : ℕ
  /-- Bytes per KV-cache element. -/
  kvBytesPerElem : ℕ
  /-- Batch size `M`. -/
  batchSize : ℕ
  /-- Sequence length `T`. -/
  seqLen : ℕ
  /-- KV vector dimension per shared bank (key + value). -/
  kvDimPerBank : ℕ
  /-- Number of dyadic node groups stored per tree bank (`10` in the standard layout). -/
  dyadicNodeGroups : ℕ
  /-- Compute cost multiplier per attention group. -/
  groupPrice : ℕ
  /-- Dyadic tree build charge multiplier per closure. -/
  buildCharge : ℕ
  /-- Whether external lookup tables are offloaded from VRAM. -/
  offloadExternalTables : Bool
  /-- Whether AdamW maintains an extra 4-byte FP32 master weight copy. -/
  adamMaster : Bool
  /-- Deployment memory ceiling in bytes. -/
  memBudgetBytes : ℕ
  /-- Deployment latency ceiling in nanoseconds. -/
  latencyCeilingNs : ℕ
  /-- Maximum permitted KL divergence ceiling. -/
  klCeiling : ℝ

/-- Target hardware profile specifying capacity, memory bandwidth, peak compute, roofline efficiencies, and IO port. -/
structure HardwareProfile where
  /-- Device VRAM capacity in bytes. -/
  vramBytes : ℕ
  /-- Peak device HBM bandwidth in bytes per second. -/
  hbmBytesPerSec : ℕ
  /-- Peak device arithmetic throughput in operations per second. -/
  peakFlopsPerSec : ℕ
  /-- Achievable compute roofline efficiency percentage (`1..100`). -/
  computeEffPct : ℕ
  /-- Achievable memory bandwidth roofline efficiency percentage (`1..100`). -/
  bwEffPct : ℕ
  /-- External asynchronous IO port parameters. -/
  ioPort : V72.Port

/-- Well-formedness predicate for a `(DeploymentPolicy, HardwareProfile)` pair. -/
structure Valid (p : DeploymentPolicy) (h : HardwareProfile) : Prop where
  wt : 0 < p.weightBytes
  st : 0 < p.stateBytesPerElem
  kv : 0 < p.kvBytesPerElem
  batch : 0 < p.batchSize
  len : 0 < p.seqLen
  dim : 0 < p.kvDimPerBank
  evenDim : 2 ∣ p.kvDimPerBank
  groups : p.dyadicNodeGroups = 10
  price : 0 < p.groupPrice
  eps : 0 ≤ p.klCeiling
  flops : 0 < h.peakFlopsPerSec * h.computeEffPct
  bw : 0 < h.hbmBytesPerSec * h.bwEffPct
  pct : h.computeEffPct ≤ 100 ∧ h.bwEffPct ≤ 100

/-- Shared-basis vocabulary parameter count `head * d + d * r_0 + ∑ n_k * r_k`. -/
def lexiconParams (H : HubSpec) : ℕ :=
  H.head * H.d + H.d * (H.tails.headD (0,0)).2 + tally (fun z => z.1 * z.2) H.tails

/-- Total parameter count of a single `Bank` feature block at hidden width `d`. -/
def featureParams (d : ℕ) (b : Bank) : ℕ :=
  (if b.experts = 1 then 0 else d * b.experts) +
    (if b.latent = d then 0 else 2 * d * b.latent) +
    (if b.square then 2 else 3) * b.width * (b.experts * b.latent + b.shared * d)

/-- Sum of recurrent `delta` and low-rank `feature` projection parameters across `H.ops`. -/
def projectionBase (H : HubSpec) : ℕ :=
  tally (fun x : Op => match x with
    | .delta p n a b => n * H.d * ((p + 1) * (a + b))
    | .feature b => if b.latent = H.d then 0 else 2 * H.d * b.latent
    | .readKV _ => 0) H.ops

/-- Total attention, recurrent, and feature projection parameters including shared KV banks. -/
def projections (H : HubSpec) (p : DeploymentPolicy) : ℕ :=
  projectionBase H + (nt H + H.banks) * H.d * p.kvDimPerBank

/-- Sum of all recurrent `delta` and `feature` parameters across `H.ops`. -/
def coreParams (H : HubSpec) : ℕ :=
  tally (fun x : Op => match x with
    | .delta p n a b => n * H.d * ((p + 1) * (a + b))
    | .feature b => featureParams H.d b
    | .readKV _ => 0) H.ops

/-- Total non-lexicon backbone parameter count (`coreParams + KV bank projections`). -/
def backboneParams (H : HubSpec) (p : DeploymentPolicy) : ℕ :=
  coreParams H + (nt H + H.banks) * H.d * p.kvDimPerBank

/-- Total trainable parameters charging `1×` lexicon when `H.tied = true` and `2×` when untied. -/
def trainableParams (H : HubSpec) (p : DeploymentPolicy) : ℕ :=
  backboneParams H p + (if H.tied then 1 else 2) * lexiconParams H

/-- Active parameters touched per decoded token. -/
def activeParams (H : HubSpec) (p : DeploymentPolicy) :=
  let ff := tally (fun x : Op => match x with
    | .delta .. => 0
    | .readKV _ => 0
    | .feature b =>
      (if b.experts = 1 then 0 else H.d * b.experts) +
      (if b.square then 2 else 3) * b.width * (b.live * b.latent + b.shared * H.d)) H.ops
  lexiconParams H + projections H p + ff

/-- Number of full-attention `readKV .full` operations in `H.ops`. -/
def fullReads (H : HubSpec) : ℕ :=
  tally (fun x : Op => match x with
    | .delta .. => 0
    | .feature _ => 0
    | .readKV k => match k with
      | .full => 1
      | .qsa | .dsa | .dyadic | .ced => 0) H.ops

/-- Number of non-full (dyadic/compressed) `readKV` operations in `H.ops`. -/
def treeReads (H : HubSpec) := nt H - fullReads H

/-- Number of KV banks equipped with dyadic summary trees (`min H.banks (treeReads H)`). -/
def treeBanks (H : HubSpec) := if H.banks ≤ treeReads H then H.banks else treeReads H

/-- KV storage bytes per token per shared bank. -/
def rowBytes (p : DeploymentPolicy) := p.kvDimPerBank * p.kvBytesPerElem
/-- Reserved dyadic summary slot count at sequence length `t`. -/
def slotCount (t : ℕ) := slots (depth t) (t / 16)
/-- Incremental dyadic tree closures triggered at position `t - 1`. -/
def closes (t : ℕ) := closures (depth t) (t - 1)
/-- Per-step dyadic decode cost combining query reads and amortized tree closures. -/
def stepCost (p : DeploymentPolicy) := cost p.seqLen + p.buildCharge * closes p.seqLen
/-- Base fixed plus projection operations per token. -/
def baseOps (H : HubSpec) (p : DeploymentPolicy) := fixedOps H + 2 * projections H p
/-- Optimizer state bytes per trainable parameter (`4` for O6, `12` for master-copy AdamW, `8` otherwise). -/
def optRate (H : HubSpec) (p : DeploymentPolicy) :=
  if H.o6 then 4 else if p.adamMaster then 12 else 8

/-- Exact integer ceiling latency in nanoseconds for workload `x` at scaled rate `ratePct`. -/
def ceilNs (x ratePct : ℕ) := (10^11 * x + ratePct - 1) / ratePct
/-- Exact integer hardware roofline lower bound `max(computeNs, bandwidthNs)`. -/
def floorNs (h : HardwareProfile) (ops bytes : ℕ) :=
  max (ceilNs ops (h.peakFlopsPerSec * h.computeEffPct))
    (ceilNs bytes (h.hbmBytesPerSec * h.bwEffPct))

/-- Architecture-specific resource ledger derived purely from `(HubSpec, DeploymentPolicy, HardwareProfile)`. -/
structure DerivedResourceLedger where
  /-- Lexicon (embedding/unembedding) parameter count. -/
  lexiconParams : ℕ
  /-- Backbone parameter count excluding lexicon. -/
  backboneParams : ℕ
  /-- Total trainable parameter count. -/
  trainableParams : ℕ
  /-- Total external table storage bytes. -/
  externalTableBytes : ℕ
  /-- External table bytes kept resident in VRAM. -/
  residentTableBytes : ℕ
  /-- Hot external table bytes pinned in host RAM when offloaded. -/
  pinnedRamBytes : ℕ
  /-- Total VRAM-resident weight and resident-table bytes. -/
  residentWeightBytes : ℕ
  /-- Active weight bytes read per decode step. -/
  activeWeightBytes : ℕ
  /-- Optimizer state memory in bytes. -/
  optimizerStateBytes : ℕ
  /-- Recurrent DeltaProduct state memory in bytes. -/
  recurrentStateBytes : ℕ
  /-- KV-cache plus dyadic tree storage in bytes. -/
  kvCacheBytes : ℕ
  /-- KV-cache bytes read per decode step. -/
  decodeKVReadBytes : ℕ
  /-- Total decode memory traffic in bytes (active weights, KV reads/writes, recurrent state). -/
  decodeTrafficBytes : ℕ
  /-- Total prefill operations across batch `M` and sequence length `T`. -/
  prefillOps : ℕ
  /-- Total single-step decode operations across batch `M`. -/
  decodeOps : ℕ
  /-- Peak inference VRAM bytes (weights, recurrent state, KV cache, logit tile). -/
  inferenceMemBytes : ℕ
  /-- Peak training memory bytes (weights, gradients, optimizer state, logit tile). -/
  trainMemBytes : ℕ
  /-- Hardware roofline decode latency floor in nanoseconds. -/
  rooflineNs : ℕ
  deriving DecidableEq, Repr

/-- Compute the exact `DerivedResourceLedger` from `(H, p, h)`. -/
def deriveLedger (H : HubSpec) (p : DeploymentPolicy) (h : HardwareProfile) :
    DerivedResourceLedger :=
  let N := trainableParams H p
  let M := p.batchSize
  let T := p.seqLen
  let w := p.weightBytes
  let ext := tableParams H * w
  let v := if p.offloadExternalTables then 0 else ext
  let ram := if p.offloadExternalTables then tally (fun t => t.hot * t.width) H.tables * w else 0
  let W := N * w + v
  let S := M * p.stateBytesPerElem * (state H / 4)
  let U := M * rowBytes p
  let B := treeBanks H * p.dyadicNodeGroups
  let K := U * (H.banks * T + B * slotCount T)
  let R := U * (fullReads H * T + treeReads H * cost T)
  let active := activeParams H p * w
  let D := active + (R + U * (H.banks + B * closes T) + 2 * S)
  let tile := 4 * M * H.chunk
  let F := baseOps H p
  let pre := M * (T * F + p.groupPrice *
    (fullReads H * dense T + treeReads H * chargedWith p.buildCharge T))
  let dec := M * (F + p.groupPrice * (fullReads H * T + treeReads H * stepCost p))
  ⟨lexiconParams H, backboneParams H p, N, ext, v, ram, W, active, optRate H p * N,
    S, K, R, D, pre, dec, W + S + K + tile, W + N * w + optRate H p * N + tile,
    floorNs h dec D⟩

/-- Abbreviation for `v80ParetoHubCanonical`. -/
abbrev C := v80ParetoHubCanonical
/-- Abbreviation for `ablateDenseAttn v80ParetoHubCanonical`. -/
abbrev A := ablateDenseAttn C
/-- Abbreviation for `ablateDenseFFN v80ParetoHubCanonical`. -/
abbrev F := ablateDenseFFN C
/-- Abbreviation for `ablateAdamW v80ParetoHubCanonical`. -/
abbrev O := ablateAdamW C

theorem DL01 :
    [C,A,F,O,ablateRank1 C,ablateNoRetrieval C,ablateTiedVocab C].map
      (fun H => [lexiconParams H,coreParams H,projectionBase H,nt H,fullReads H,treeBanks H,fixedOps H]) =
    [[293834240,125624647680,4529848320,12,0,12,6332608576],
     [293834240,125624647680,4529848320,12,12,0,6332608576],
     [293834240,125325803520,4529848320,12,0,12,242608238656],
     [293834240,125624647680,4529848320,12,0,12,6332608576],
     [293834240,123359723520,2264924160,12,0,12,6102572032],
     [293834240,125624647680,4529848320,0,0,0,6332608576],
     [293834240,125624647680,4529848320,12,0,12,6332608576]] := by decide

variable (H : HubSpec) (p : DeploymentPolicy) (h : HardwareProfile)

theorem DL02 (hu : H.tied = false) :
    let x := deriveLedger H p h
    let y := deriveLedger (ablateTiedVocab H) p h
    let l := lexiconParams H
    x.trainableParams = y.trainableParams + l ∧
    x.residentWeightBytes = y.residentWeightBytes + l * p.weightBytes ∧
    x.optimizerStateBytes = y.optimizerStateBytes + optRate H p * l ∧
    x.trainMemBytes = y.trainMemBytes + (2 * p.weightBytes + optRate H p) * l := by
  have e : trainableParams H p = trainableParams (ablateTiedVocab H) p + lexiconParams H := by
    change backboneParams H p + (if H.tied then 1 else 2) * lexiconParams H =
      backboneParams H p + 1 * lexiconParams H + lexiconParams H
    rw [hu]
    simp only [Bool.false_eq_true, ↓reduceIte]
    ring
  intro x y l
  refine ⟨e, ?_, ?_, ?_⟩ <;>
    simp only [x, y, l, deriveLedger, e, optRate, tableParams, ablateTiedVocab] <;> ring_nf

theorem DL03 (v : Valid p h) (ops bytes ns : ℕ) :
    floorNs h ops bytes ≤ ns ↔
    10^11 * ops ≤ ns * (h.peakFlopsPerSec * h.computeEffPct) ∧
    10^11 * bytes ≤ ns * (h.hbmBytesPerSec * h.bwEffPct) := by
  unfold floorNs ceilNs
  rw [max_le_iff, Nat.div_le_iff_le_mul v.flops, Nat.div_le_iff_le_mul v.bw]
  have := v.flops
  have := v.bw
  omega

/-- Construct a Module #38 `ParetoHub.Meter` derived directly from `(H, p, h)`. -/
def deriveMeter : Meter :=
  let U := p.batchSize * rowBytes p
  let n := U * p.dyadicNodeGroups
  let uniform := treeBanks H = H.banks
  ⟨2 * projections H p, p.groupPrice - 1, p.buildCharge, U, if uniform then n else 0,
    4 * p.batchSize * H.chunk +
      (if uniform then 0 else treeBanks H * slotCount p.seqLen * n),
    (deriveLedger H p h).residentWeightBytes, trainableParams H p, h.ioPort⟩

/-- Module #38 legacy training-memory accounting formula at batch size `M`. -/
def legacyTrain (H : HubSpec) (q : Meter) (M : ℕ) :=
  (if H.o6 then atgStateBytes q.params else adamStateBytes q.params) +
    4 * q.params + 4 * M * H.chunk

/-- Exact four-way reconciliation identities bridging `deriveLedger` to `deriveMeter` and `ResourceBounds`. -/
def Balances : Prop :=
  let q := deriveMeter H p h
  let x := deriveLedger H p h
  let M := p.batchSize
  let T := p.seqLen
  let a := nt H * (q.group + 1)
  let f := fixedOps H + q.other
  let k := q.build
  let sub := M * p.groupPrice * fullReads H
  let master := if H.o6 then 0 else if p.adamMaster then 4 else 0
  x.prefillOps + sub * chargedWith k T =
    M * (T * f + a * chargedWith k T) + sub * dense T ∧
  x.decodeOps + sub * stepCost p =
    M * (f + a * stepCost p) + sub * T ∧
  x.inferenceMemBytes + state H =
    state H + q.extra + q.weights + H.banks * memory T q.row q.node + x.recurrentStateBytes ∧
  x.trainMemBytes + 4 * q.params = legacyTrain H q M +
    (2 * p.weightBytes + master) * q.params + x.residentTableBytes

private theorem full_le : fullReads H ≤ nt H := by
  unfold fullReads nt tally
  induction H.ops with
  | nil => exact le_rfl
  | cons x xs ih =>
    apply Nat.add_le_add _ ih
    cases x with
    | readKV k => cases k <;> decide
    | _ => exact le_rfl

theorem DL04 (v : Valid p h) (ok : ready H = true) :
    ResourceBounds H (deriveMeter H p h) (p.seqLen - 1) p.batchSize (fun _ => 0) (fun _ => 0) ∧
    Balances H p h := by
  refine ⟨resourceEnvelope _ _ _ _ _ _ ok v.batch (fun _ _ => le_rfl)
    (fun _ _ => le_rfl) (fun _ _ => zero_le_one), ?_⟩
  have e := Nat.sub_add_cancel (show 1 ≤ p.groupPrice from v.price)
  have s : nt H = fullReads H + treeReads H := (Nat.add_sub_of_le (full_le H)).symm
  unfold Balances
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [deriveMeter, deriveLedger, e, baseOps, s]
    ring
  · simp only [deriveMeter, deriveLedger, e, baseOps, s]
    ring
  · simp only [deriveMeter, deriveLedger, memory, slotCount]
    by_cases b : treeBanks H = H.banks
    · simp only [b, ↓reduceIte]
      ring
    · simp only [b, ↓reduceIte]
      ring
  · simp only [legacyTrain, deriveMeter, deriveLedger, optRate, atgStateBytes, adamStateBytes]
    split_ifs <;> ring

private theorem step_lt (ht : 4096 ≤ p.seqLen) (hk : p.buildCharge = 24) :
    stepCost p < p.seqLen := by
  have large : ∀ j : ℕ, 12 ≤ j → 275 + 54 * (j + 1) < 2^j := by
    intro j hj
    induction j, hj using Nat.le_induction with
    | base => norm_num
    | succ j _ ih => rw [pow_succ]; omega
  have hj : 12 ≤ Nat.log 2 p.seqLen :=
    (Nat.log_pow (by decide : 1 < 2) 12).symm.le.trans (Nat.log_mono_right ht)
  have h₁ := (large _ hj).trans_le (Nat.pow_log_le_self 2 (by omega : p.seqLen ≠ 0))
  have h₂ := Nat.log_mono_right (b := 2) (show p.seqLen / 16 ≤ p.seqLen by omega)
  have h₃ := decodeWith_bound 24 (show p.seqLen - 1 < p.seqLen by omega)
  rw [Nat.sub_add_cancel (by omega : 1 ≤ p.seqLen)] at h₃
  unfold stepCost closes
  rw [hk]
  unfold depth at *
  omega

theorem DL05 (v : Valid p h) (ht : 4096 ≤ p.seqLen) (hk : p.buildCharge = 24) :
    let x := deriveLedger C p h
    let y := deriveLedger A p h
    x.prefillOps < y.prefillOps ∧ x.decodeOps < y.decodeOps ∧
    x.decodeKVReadBytes < y.decodeKVReadBytes ∧ x.decodeTrafficBytes < y.decodeTrafficBytes ∧
    y.kvCacheBytes < x.kvCacheBytes := by
  have f : baseOps A p = baseOps C p := by
    unfold baseOps projections
    rw [show fixedOps A = fixedOps C by decide, show projectionBase A = projectionBase C by decide,
      show nt A = nt C by decide]
    rfl
  have act : activeParams A p = activeParams C p := by
    have e : projections A p = projections C p := by
      unfold projections
      rw [show projectionBase A = projectionBase C by decide, show nt A = nt C by decide]
      rfl
    unfold activeParams
    rw [e, show lexiconParams A = lexiconParams C by decide]
    apply congrArg (lexiconParams C + projections C p + ·)
    decide
  have hc := step_lt p ht hk
  have hp := (chargedWith_crossover p.buildCharge p.seqLen (by omega) ht).2.2
  have hu := Nat.mul_pos v.batch (Nat.mul_pos v.dim v.kv)
  have hs : 0 < slotCount p.seqLen := by
    unfold slotCount depth
    rw [slots]
    omega
  have hr : cost p.seqLen + 10 * closes p.seqLen < p.seqLen := by
    unfold stepCost at hc
    rw [hk] at hc
    omega
  intro x y
  simp only [x,y,deriveLedger,act,f,show fullReads C = 0 by decide,show treeReads C = 12 by decide,
    show fullReads A = 12 by decide,show treeReads A = 0 by decide,
    show treeBanks A = 0 by decide,show treeBanks C = 12 by decide,
    show state A = state C by decide, show A.banks = C.banks by rfl, v.groups,
    zero_mul, zero_add, add_zero]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · exact Nat.mul_lt_mul_of_pos_left (Nat.add_lt_add_left (Nat.mul_lt_mul_of_pos_left
      (Nat.mul_lt_mul_of_pos_left hp (by decide : 0 < 12)) v.price) _) v.batch
  · exact Nat.mul_lt_mul_of_pos_left (Nat.add_lt_add_left (Nat.mul_lt_mul_of_pos_left
      (Nat.mul_lt_mul_of_pos_left hc (by decide : 0 < 12)) v.price) _) v.batch
  · exact Nat.mul_lt_mul_of_pos_left (by omega) hu
  · apply Nat.add_lt_add_left
    apply Nat.add_lt_add_right
    rw [← Nat.mul_add, ← Nat.mul_add]
    exact Nat.mul_lt_mul_of_pos_left (by omega) hu
  · exact Nat.mul_lt_mul_of_pos_left (by omega) hu

theorem DL06 (v : Valid p h) :
    let x := deriveLedger C p h
    let y := deriveLedger F p h
    x.prefillOps < y.prefillOps ∧ x.decodeOps < y.decodeOps ∧
    y.trainableParams + 298844160 = x.trainableParams ∧
    x.trainMemBytes < (deriveLedger O p h).trainMemBytes := by
  have hf : baseOps C p < baseOps F p := by
    have e : projections F p = projections C p := by
      unfold projections
      rw [show projectionBase F = projectionBase C by decide, show nt F = nt C by decide]
      rfl
    unfold baseOps
    rw [e]
    exact Nat.add_lt_add_right (by decide) _
  have hn : trainableParams F p + 298844160 = trainableParams C p := by
    unfold trainableParams backboneParams
    rw [show coreParams C = coreParams F + 298844160 by decide, show nt F = nt C by decide]
    rw [add_right_comm (coreParams F + _), add_right_comm (coreParams F)]
    rfl
  have hN : 0 < trainableParams C p := by omega
  intro x y
  refine ⟨?_, ?_, hn, ?_⟩
  · apply Nat.mul_lt_mul_of_pos_left _ v.batch
    exact Nat.add_lt_add_right (Nat.mul_lt_mul_of_pos_left hf v.len) _
  · apply Nat.mul_lt_mul_of_pos_left _ v.batch
    exact Nat.add_lt_add_right hf _
  · change _ + 4 * trainableParams C p + 4 * p.batchSize * C.chunk <
      _ + (if p.adamMaster then 12 else 8) * trainableParams C p + 4 * p.batchSize * C.chunk
    apply Nat.add_lt_add_right
    apply Nat.add_lt_add_left
    exact Nat.mul_lt_mul_of_pos_right (by split <;> decide) hN

/-- Tie embeddings of `H` and reinvest `u` extra rank dimensions into the first tail tier. -/
def invest (H : HubSpec) (u : ℕ) : HubSpec :=
  { H with tied := true, tails := match H.tails with
    | [] => []
    | (n,r) :: xs => (n,r+u) :: xs }

theorem DL07 (hu : H.tied = false) (n r u : ℕ) (xs : List (ℕ × ℕ))
    (ht : H.tails = (n,r) :: xs) (hw : 0 < p.weightBytes) :
    let x := (deriveLedger H p h).residentWeightBytes
    let y := (deriveLedger (invest H u) p h).residentWeightBytes
    let a := H.d + n
    y + lexiconParams H * p.weightBytes = x + a * u * p.weightBytes ∧
    (y ≤ x ↔ a * u ≤ lexiconParams H) ∧
    (y = x ↔ a * u = lexiconParams H) := by
  intro x y a
  have el : lexiconParams (invest H u) = lexiconParams H + a * u := by
    simp only [lexiconParams, invest, ht, List.headD, tally, List.foldr, a]
    ring
  have et : trainableParams (invest H u) p + lexiconParams H = trainableParams H p + a * u := by
    unfold trainableParams
    rw [el, hu]
    change backboneParams H p + 1 * (lexiconParams H + a * u) + lexiconParams H =
      backboneParams H p + 2 * lexiconParams H + a * u
    ring
  have e : y + lexiconParams H * p.weightBytes = x + a * u * p.weightBytes := by
    let b := (deriveLedger H p h).residentTableBytes
    change trainableParams (invest H u) p * p.weightBytes + b + _ =
      trainableParams H p * p.weightBytes + b + _
    rw [add_right_comm, add_right_comm (trainableParams H p * _), ← add_mul, ← add_mul, et]
  have le := Nat.mul_le_mul_right_iff hw (n := a * u) (m := lexiconParams H)
  have eq := Nat.mul_left_inj hw.ne' (b := a * u) (c := lexiconParams H)
  exact ⟨e, by rw [← le]; omega, by rw [← eq]; omega⟩

theorem DL08 (ku kt kr : ℝ) :
    ready (invest C 960) = true ∧
    (deriveLedger (invest C 960) p h).residentWeightBytes ≤ (deriveLedger C p h).residentWeightBytes ∧
    (ku < kr ↔ kt - kr < kt - ku) ∧
    (ku = kr ↔ kt - kr = kt - ku) ∧
    (kr < ku ↔ kt - ku < kt - kr) := by
  have e : trainableParams (invest C 960) p ≤ trainableParams C p := by
    change coreParams C + _ + 1 * lexiconParams (invest C 960) ≤
      coreParams C + _ + 2 * lexiconParams C
    exact Nat.add_le_add_left (by decide) _
  exact ⟨by decide, Nat.add_le_add_right (Nat.mul_le_mul_right _ e) _,
    by constructor <;> intro <;> linarith, by constructor <;> intro <;> linarith,
    by constructor <;> intro <;> linarith⟩


/-- Widen the first `feature` block in an operation list by `+48` hidden channels. -/
def widenFirst : List Op → List Op
  | [] => []
  | .feature b :: xs => .feature { b with width := b.width + 48 } :: xs
  | .delta r n a b :: xs => .delta r n a b :: widenFirst xs
  | .readKV k :: xs => .readKV k :: widenFirst xs

/-- Canonical tied iso-storage reinvestment spec matching `v80ParetoHubCanonical` at `0`-byte weight difference. -/
def reinvested : HubSpec :=
  { C with tied := true, ops := widenFirst C.ops, tails := [(26944,2512),(40416,2304),(67360,1152),(80832,864)] }

theorem isoLedger :
    ready reinvested = true ∧
    coreParams reinvested = coreParams C + 189112320 ∧
    lexiconParams reinvested = lexiconParams C + 104721920 ∧
    189112320 + 104721920 = lexiconParams C ∧ nt reinvested = nt C := by decide

theorem exactReinvestment :
    let x := deriveLedger C p h
    let y := deriveLedger reinvested p h
    x.residentWeightBytes = y.residentWeightBytes ∧
    x.trainableParams = y.trainableParams ∧ x.trainMemBytes = y.trainMemBytes := by
  obtain ⟨_,hc,hl,_,hn⟩ := isoLedger
  have he : trainableParams reinvested p = trainableParams C p := by
    unfold trainableParams backboneParams
    rw [hc,hl,hn]
    change coreParams C + 189112320 + (nt C + C.banks) * C.d * p.kvDimPerBank +
      1 * (lexiconParams C + 104721920) =
      coreParams C + (nt C + C.banks) * C.d * p.kvDimPerBank + 2 * lexiconParams C
    rw [show lexiconParams C = 293834240 by decide]
    ring
  simp only [deriveLedger,he]
  exact ⟨rfl,trivial,rfl⟩

/-- Five-coordinate Pareto objective vector `(kl, prefillOps, decodeOps, inferenceMemBytes, trainMemBytes)`. -/
noncomputable def obj (p : DeploymentPolicy) (h : HardwareProfile) (H : HubSpec) (k : ℝ) : Objective :=
  let x := deriveLedger H p h
  ![k, (x.prefillOps : ℝ), (x.decodeOps : ℝ), (x.inferenceMemBytes : ℝ), (x.trainMemBytes : ℝ)]

/-- DL09. -/
theorem derivedCanonicalAblationPareto (v : Valid p h) (ht : 4096 ≤ p.seqLen)
    (hk : p.buildCharge = 24) (k n a r t f o : ℝ) (hn : k < n) (hr : k < r) (htie : k < t) :
    let z := obj p h
    ParetoOptimal {z C k,z (ablateNoRetrieval C) n,z A a,z (ablateRank1 C) r,
      z (ablateTiedVocab C) t,z F f,z O o} (z C k) := by
  intro z
  have ha : z C k 1 < z A a 1 := Nat.cast_lt.mpr (DL05 p h v ht hk).1
  have hf : z C k 1 < z F f 1 := Nat.cast_lt.mpr (DL06 p h v).1
  have ho : z C k 4 < z O o 4 := Nat.cast_lt.mpr (DL06 p h v).2.2.2
  refine ⟨by simp, fun y hy => ?_⟩
  rcases hy with rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · rintro ⟨_,i,hi⟩
    exact lt_irrefl _ hi
  · exact (separated 0 hn).2
  · exact (separated 1 ha).2
  · exact (separated 0 hr).2
  · exact (separated 0 htie).2
  · exact (separated 1 hf).2
  · exact (separated 4 ho).2

/-- Linear scalarization `∑ i, w i * x i` of a 5-coordinate objective vector. -/
noncomputable def price (w x : Objective) := ∑ i, w i * x i

/-- Exact linear-price dominance inequality `price w x ≤ price w y` rearranged across coordinates. -/
def clears (w x y : Objective) : Prop :=
  w 3 * (x 3 - y 3) + w 4 * (x 4 - y 4) ≤
    w 0 * (y 0 - x 0) + w 1 * (y 1 - x 1) + w 2 * (y 2 - x 2)

private theorem price_iff (w x y : Objective) : price w x ≤ price w y ↔ clears w x y := by
  simp only [price, clears, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty]
  constructor <;> intro hx <;> norm_num at * <;> linarith

private theorem sameAdam (k : ℝ) (i : Fin 5) (hi : i ≠ 4) :
    obj p h H k i = obj p h (ablateAdamW H) k i := by
  have eq (a b c d e f : ℝ) :
      ![a,b,c,d,e] i = ![a,b,c,d,f] i := by
    fin_cases i <;> first | rfl | exact (hi rfl).elim
  simp only [obj, deriveLedger]
  apply eq

/-- DL10. -/
theorem derivedCanonicalPositivePrice (v : Valid p h) (k : ℝ) :
    let x := obj p h C k
    let y := obj p h A k
    let z := obj p h F k
    let a := obj p h O k
    let D : Set Objective := {x,y,z,a}
    ParetoDominates x a ∧
    ∀ w : Objective, (∀ i, 0 < w i) →
      ((∀ q ∈ D, price w x ≤ price w q) ↔ clears w x y ∧ clears w x z) ∧
      (clears w x y → clears w x z → ParetoOptimal D x) := by
  intro x y z a D
  have ha : x 4 < a 4 := Nat.cast_lt.mpr (DL06 p h v).2.2.2
  have hd : ParetoDominates x a := by
    refine ⟨fun i => ?_, ⟨4, ha⟩⟩
    by_cases hi : i = 4
    · rw [hi]
      exact ha.le
    · exact (sameAdam C p h k i hi).le
  refine ⟨hd, fun w hw => ?_⟩
  have eq : (∀ q ∈ D, price w x ≤ price w q) ↔ clears w x y ∧ clears w x z := by
    constructor
    · intro g
      exact ⟨(price_iff ..).mp (g y (by simp [D])), (price_iff ..).mp (g z (by simp [D]))⟩
    · rintro ⟨hy,hz⟩ q hq
      rcases hq with rfl | rfl | rfl | rfl
      · exact le_rfl
      · exact (price_iff ..).mpr hy
      · exact (price_iff ..).mpr hz
      · exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hd.1 i) (hw i).le
  exact ⟨eq, fun hy hz => positivePrice D x (by simp [D]) w hw (eq.mpr ⟨hy,hz⟩)⟩


private theorem supportTwo (x y z : Objective) (hy : x 1 < y 1) (hz : x 1 < z 1) :
    ∃ w : Objective, (∀ i, 0 < w i) ∧ clears w x y ∧ clears w x z := by
  let bill := fun q : Objective =>
    (x 3 - q 3 + (x 4 - q 4) - (q 0 - x 0) - (q 2 - x 2)) / (q 1 - x 1)
  let u := 1 + max 0 (max (bill y) (bill z))
  have hu : 0 < u := add_pos_of_pos_of_nonneg zero_lt_one (le_max_left ..)
  let w : Objective := ![1,u,1,1,1]
  have ok (q : Objective) (hq : x 1 < q 1) (he : bill q ≤ max (bill y) (bill z)) :
      clears w x q := by
    have e : bill q ≤ u :=
      le_trans (he.trans (le_max_right ..)) (le_add_of_nonneg_left zero_le_one)
    have l := (div_le_iff₀ (sub_pos.mpr hq)).mp e
    change 1 * (x 3 - q 3) + 1 * (x 4 - q 4) ≤
      1 * (q 0 - x 0) + u * (q 1 - x 1) + 1 * (q 2 - x 2)
    linarith
  refine ⟨w,?_,ok y hy (le_max_left ..),ok z hz (le_max_right ..)⟩
  intro i
  fin_cases i <;> first | exact zero_lt_one | exact hu

theorem supported (v : Valid p h) (ht : 4096 ≤ p.seqLen) (hk : p.buildCharge = 24) (k : ℝ) :
    let x := obj p h C k
    let D : Set Objective := {x,obj p h A k,obj p h F k,obj p h O k}
    ∃ w : Objective, (∀ i, 0 < w i) ∧ (∀ q ∈ D, price w x ≤ price w q) ∧ ParetoOptimal D x := by
  intro x D
  obtain ⟨w,hw,ha,hf⟩ := supportTwo x (obj p h A k) (obj p h F k)
    (Nat.cast_lt.mpr (DL05 p h v ht hk).1) (Nat.cast_lt.mpr (DL06 p h v).1)
  obtain ⟨e,g⟩ := (derivedCanonicalPositivePrice p h v k).2 w hw
  exact ⟨w,hw,e.mpr ⟨ha,hf⟩,g ha hf⟩

alias DL09 := derivedCanonicalAblationPareto
alias DL10 := derivedCanonicalPositivePrice

noncomputable section
variable {d v L n : ℕ}

/-- Additive endomorphism on `RVec d` representing a linearized layer Jacobian. -/
abbrev EndH (d : ℕ) := RVec d →+ RVec d
/-- Token-indexed hidden-state stream `ℕ → RVec d`. -/
abbrev Stream (d : ℕ) := ℕ → RVec d
/-- Token-indexed discrete prompt context `ℕ → Fin v`. -/
abbrev Context (v : ℕ) := ℕ → Fin v
/-- Linear map `RVec b →+ RVec a` induced by matrix-vector multiplication `B.mulVec`. -/
def lin {a b : ℕ} (B : Rect a b) : RVec b →+ RVec a := B.mulVecLin.toAddMonoidHom

/-- Executable rank-`p` recurrent `Delta` stage parameters at hidden dimension `d`. -/
structure Delta (d p : ℕ) where
  /-- Rank-`p` key projection matrices. -/
  key : Fin p → Rect d d
  /-- Rank-`p` value projection matrices. -/
  val : Fin p → Rect d d
  /-- Per-write scalar step sizes `β_i`. -/
  beta : Fin p → ℝ
  /-- Recurrent state decay factor. -/
  decay : ℝ
  /-- Query projection matrix. -/
  query : Rect d d
  /-- Output projection matrix. -/
  out : Rect d d

/-- Single-token rank-`r` recurrent state update applying `r` sequential `deltaStep` writes. -/
def write {r : ℕ} (D : Delta d r) (S : Rect d d) (x : RVec d) : Rect d d :=
  (List.finRange r).foldl (fun B i =>
    Matrix.of (deltaStep 1 (D.beta i) (lin (D.key i) x) (lin (D.val i) x) B))
    (D.decay • S)

/-- Recurrent state prefix immediately prior to step `t` along stream `s`. -/
def prior {r : ℕ} (D : Delta d r) (s : Stream d) : ℕ → Rect d d
  | 0 => 0
  | t+1 => write D (prior D s t) (s t)

/-- Linear readout endomorphism of a `Delta` stage at token `t`. -/
def deltaMap {r : ℕ} (D : Delta d r) (s : Stream d) (t : ℕ) (x : RVec d) : EndH d :=
  (lin D.out).comp ((lin (write D (prior D s t) x)).comp (lin D.query))

/-- Executable `Read` (attention/retrieval) stage parameters at hidden dimension `d`. -/
structure Read (d : ℕ) where
  /-- Flag selecting dyadic coarse retrieval (`true`) versus exact causal attention (`false`). -/
  tree : Bool
  /-- Query projection matrix. -/
  query : Rect d d
  /-- Key projection matrix. -/
  key : Rect d d
  /-- Value projection matrix. -/
  val : Rect d d
  /-- Output projection matrix. -/
  out : Rect d d

/-- Deterministic selector picking the first nine sorted elements of a finite set. -/
def firstNine (P : Finset ℕ) := ((P.sort (· ≤ ·)).take 9).toFinset

theorem EX01 : Nine firstNine ∧ ∀ T, Cover (groups firstNine 0 T) (range T) (cost T) := by
  have a : Nine firstNine := by
    constructor
    · intro P _ i hi
      exact (mem_sort _).mp (List.mem_of_mem_take (List.mem_toFinset.mp hi))
    · intro P hp
      have hnd := (List.take_sublist 9 (P.sort (· ≤ ·))).nodup (sort_nodup ..)
      rw [firstNine, List.toFinset_card_of_nodup hnd, List.length_take, length_sort, min_eq_left (show 9 ≤ P.card by omega)]
  refine ⟨a, fun T => ?_⟩
  have eq : Ico 0 (0+T) = range T := by ext; simp
  rw [← eq]
  exact partition a 0 T

/-- Empirical mean vector of stream `s` over index cell `g`. -/
def meanCell (s : Stream d) (g : Finset ℕ) : RVec d :=
  (g.card : ℝ)⁻¹ • ∑ i ∈ g, s i

/-- Unnormalized Boltzmann mass of cell `g` under query `q` and key stream `k`. -/
def massCell (q : RVec d) (k : Stream d) (g : Finset ℕ) :=
  (g.card : ℝ) * Real.exp (dot q (meanCell k g))

/-- Normalized coarse attention probability assigned to cell `g` within cover `B`. -/
def probCell (B : Cells) (q : RVec d) (k : Stream d) (g : Finset ℕ) :=
  massCell q k g / ∑ a ∈ B, massCell q k a

/-- Coarse cell-averaged retrieval readout over cover `B`. -/
def coarse (B : Cells) (q : RVec d) (k y : Stream d) : RVec d :=
  ∑ g ∈ B, probCell B q k g • meanCell y g

/-- Exact causal softmax attention weight on position `i < T`. -/
def alpha (T : ℕ) (q : RVec d) (k : Stream d) (i : ℕ) :=
  Real.exp (dot q (k i)) / ∑ j ∈ range T, Real.exp (dot q (k j))

/-- Exact causal softmax attention readout over prefix `range T`. -/
def exactRead (T : ℕ) (q : RVec d) (k y : Stream d) : RVec d :=
  ∑ i ∈ range T, alpha T q k i • y i

theorem EX02 (T : ℕ) (q : RVec d) (k y : Stream d) :
    let B := groups firstNine 0 T
    coarse B q k y - exactRead T q k y =
      ∑ g ∈ B, ∑ i ∈ g, (probCell B q k g / (g.card : ℝ) - alpha T q k i) • y i := by
  intro B
  have hB : Cover B (range T) (cost T) := EX01.2 T
  have hu : B.biUnion id = range T := by
    ext i
    rw [mem_biUnion]
    exact ⟨fun ⟨g,hg,hi⟩ => hB.inside g hg hi, hB.total i⟩
  have hd : (B : Set (Finset ℕ)).PairwiseDisjoint id := by
    intro g hg a ha hne
    exact disjoint_left.mpr fun i hi hj => hne (hB.unique g hg a ha i hi hj)
  unfold coarse exactRead
  conv_lhs =>
    rhs
    rw [← hu, sum_biUnion hd]
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun g _ => ?_
  simp only [meanCell, sub_smul, sum_sub_distrib, div_eq_mul_inv, id_eq, smul_smul, smul_sum]

/-- Residual readout of a `Read` stage using either `coarse` (`R.tree = true`) or `exactRead`. -/
def readMap (R : Read d) (s : Stream d) (t : ℕ) (x : RVec d) : RVec d :=
  let z := fun i => if i = t then x else s i
  let q := lin R.query x
  let k := fun i => lin R.key (z i)
  let y := fun i => lin R.val (z i)
  lin R.out (if R.tree then coarse (groups firstNine 0 (t+1)) q k y else exactRead (t+1) q k y)

/-- Executable bilinear gated `Feature` stage parameters at hidden dimension `d` and width `w`. -/
structure Feature (d w : ℕ) where
  /-- Up-projection matrix `Rect w d`. -/
  up : Rect w d
  /-- Gate-projection matrix `Rect w d`. -/
  gate : Rect w d
  /-- Down-projection matrix `Rect d w`. -/
  down : Rect d w

/-- Bilinear gated map `down ((up x) ⊙ (gate y))`. -/
def bil {w : ℕ} (B : Feature d w) (x y : RVec d) :=
  lin B.down (lin B.up x * lin B.gate y)

/-- Exact directional tangent endomorphism of `bil B x x` at basepoint `x`. -/
def tangent {w : ℕ} (B : Feature d w) (x : RVec d) : EndH d where
  toFun e := bil B x e + bil B e x
  map_zero' := by simp [bil]
  map_add' u v := by simp only [bil, map_add, mul_add, add_mul]; abel

/-- Concrete executable layer stage: recurrent `delta`, retrieval `readKV`, or bilinear `feature`. -/
inductive Stage (d : ℕ) where
  | delta (r : ℕ) (D : Delta d r)
  | readKV (R : Read d)
  | feature (w : ℕ) (B : Feature d w)

/-- Erase concrete stage weights to its symbolic `ParetoHub.Op` descriptor. -/
def tag : Stage d → Op
  | .delta r _ => .delta r 1 d d
  | .readKV R => .readKV (if R.tree then .dyadic else .full)
  | .feature w _ => denseFF d w

/-- Concrete residual step update `x + stage(s, t, x)`. -/
def step (s : Stream d) (t : ℕ) (x : RVec d) : Stage d → RVec d
  | .delta _ D => x + deltaMap D s t x x
  | .readKV R => x + readMap R s t x
  | .feature _ B => x + bil B x x

/-- Exact first-order Jacobian endomorphism of a stage at basepoint `(s, t, x)`. -/
def linearPart (s : Stream d) (t : ℕ) (x : RVec d) : Stage d → EndH d
  | .delta _ D => AddMonoidHom.id _ + deltaMap D s t x
  | .readKV _ => AddMonoidHom.id _
  | .feature _ B => AddMonoidHom.id _ + tangent B x

/-- Exact higher-order nonlinear remainder `step(s, t, y) - step(s, t, x) - linearPart(s, t, x)(y - x)`. -/
def nonlinear (s : Stream d) (t : ℕ) (x y : RVec d) : Stage d → RVec d
  | .delta _ D => (deltaMap D s t y - deltaMap D s t x) y
  | .readKV R => readMap R s t y - readMap R s t x
  | .feature _ B => bil B (y-x) (y-x)

theorem EX03 (s : Stream d) (t : ℕ) (x y : RVec d) (a : Stage d) :
    step s t y a - step s t x a = linearPart s t x a (y-x) + nonlinear s t x y a := by
  cases a with
  | delta r D =>
    simp only [step, linearPart, nonlinear, AddMonoidHom.add_apply, AddMonoidHom.sub_apply,
      AddMonoidHom.id_apply, map_sub]
    abel
  | readKV R => simp only [step, linearPart, nonlinear, AddMonoidHom.id_apply]; abel
  | feature w B =>
    change y + bil B y y - (x + bil B x x) =
      y - x + (bil B x (y-x) + bil B (y-x) x) + bil B (y-x) (y-x)
    simp only [bil, map_sub, sub_mul, mul_sub]
    abel

/-- Concrete executable `L`-stage network at hidden width `d` and vocabulary size `v`. -/
structure Net (d v L : ℕ) where
  /-- Input token embedding table `Rect v d`. -/
  embed : Rect v d
  /-- Indexed sequence of `L` executable stages. -/
  stages : Fin L → Stage d
  /-- Terminal linear vocabulary readout head `Rect v d`. -/
  head : Rect v d
  /-- Terminal logit bias vector `RVec v`. -/
  bias : RVec v
  /-- Vocabulary streaming tile size. -/
  chunk : ℕ
  /-- Optimizer flag (`true` for O6). -/
  o6 : Bool

/-- Project an executable `Net` to its corresponding `ParetoHub.HubSpec`. -/
def Net.spec (M : Net d v L) : HubSpec :=
  let ops := List.ofFn (fun i => tag (M.stages i))
  let H : HubSpec := ⟨1,d,v,0,ops,[],false,v,[],0,M.chunk,M.o6⟩
  { H with banks := nt H }

/-- Certified executable model realizing a structurally ready `HubSpec`. -/
structure HubModel (H : HubSpec) where
  /-- Underlying concrete network `Net H.d H.vocab H.ops.length`. -/
  net : Net H.d H.vocab H.ops.length
  shape : net.spec = H
  ok : ready H = true

/-- Forward hidden-state trajectory of `M` on context `c` after `j` stages. -/
def evalHidden (M : Net d v L) (c : Context v) : ℕ → Stream d
  | 0 => fun t => M.embed (c t)
  | j+1 =>
    let s := evalHidden M c j
    if hj : j < L then fun t => step s t (s t) (M.stages ⟨j,hj⟩) else s

/-- Terminal output logits `M.head (evalHidden M c L t) + M.bias` at position `t`. -/
def evalLogits (M : Net d v L) (c : Context v) (t : ℕ) : RVec v :=
  lin M.head (evalHidden M c L t) + M.bias

/-- Next-token probability distribution `softmaxVec (evalLogits M c t)`. -/
def semantics (M : Net d v L) (c : Context v) (t : ℕ) := softmaxVec (evalLogits M c t)

theorem normalized (M : Net d v L) (c : Context v) (t : ℕ) (hv : 0 < v) :
    (∀ i, 0 < semantics M c t i) ∧ ∑ i, semantics M c t i = 1 :=
  ⟨softmaxVec_pos hv _, sum_softmaxVec_eq_one hv _⟩

variable (T S : Net d v L) (c : Context v) (t : ℕ)

/-- Stage-`j` hidden-state discrepancy `evalHidden S c j t - evalHidden T c j t`. -/
def err (j : ℕ) := evalHidden S c j t - evalHidden T c j t

/-- Stage-`j` student propagation Jacobian endomorphism. -/
def J (j : ℕ) : EndH d :=
  if hj : j < L then linearPart (evalHidden S c j) t (evalHidden T c j t) (S.stages ⟨j,hj⟩)
  else AddMonoidHom.id _

/-- Stage-`j` local operator defect evaluated on teacher hidden state and history. -/
def defect (j : ℕ) : RVec d :=
  if hj : j < L then
    step (evalHidden T c j) t (evalHidden T c j t) (S.stages ⟨j,hj⟩) -
      step (evalHidden T c j) t (evalHidden T c j t) (T.stages ⟨j,hj⟩)
  else 0

/-- Stage-`j` recurrent/KV history-change discrepancy under student vs teacher prefix stream. -/
def historyChange (j : ℕ) : RVec d :=
  if hj : j < L then
    step (evalHidden S c j) t (evalHidden T c j t) (S.stages ⟨j,hj⟩) -
      step (evalHidden T c j) t (evalHidden T c j t) (S.stages ⟨j,hj⟩)
  else 0

/-- Stage-`j` combined remainder `historyChange + nonlinear`. -/
def remVec (j : ℕ) : RVec d :=
  if hj : j < L then historyChange T S c t j + nonlinear (evalHidden S c j) t
    (evalHidden T c j t) (evalHidden S c j t) (S.stages ⟨j,hj⟩) else 0

theorem EX04 (j : ℕ) (hj : j < L) :
    err T S c t (j+1) = J T S c t j (err T S c t j) + defect T S c t j + remVec T S c t j := by
  simp only [err, evalHidden, J, defect, remVec, historyChange, dite_eq_left hj]
  have e := EX03 (evalHidden S c j) t (evalHidden T c j t) (evalHidden S c j t) (S.stages ⟨j,hj⟩)
  rw [add_comm _ (nonlinear _ _ _ _ _),add_add_add_comm,← e]
  abel

/-- Composed propagation operator chaining `n` consecutive stage endomorphisms starting at `j`. -/
def chain (f : ℕ → EndH d) : ℕ → ℕ → EndH d
  | 0, _ => AddMonoidHom.id _
  | n+1, j => (chain f n (j+1)).comp (f j)

/-- Suffix propagation operator transporting stage-`j` perturbations to terminal stage `L`. -/
def suffixMap (j : ℕ) := chain (J T S c t) (L-j) j

theorem EX05 :
    (∀ j, j < L → ∀ x, suffixMap T S c t j x = suffixMap T S c t (j+1) (J T S c t j x)) ∧
    ∀ x, suffixMap T S c t L x = x := by
  constructor
  · intro j hj x
    unfold suffixMap
    rw [show L-j = (L-(j+1))+1 by omega, chain]
    rfl
  · simp [suffixMap, chain]

/-- Terminal readout head and bias defect `(S.head - T.head) h_S + (S.bias - T.bias)`. -/
def outputDefect :=
  (lin S.head - lin T.head) (evalHidden S c L t) + (S.bias - T.bias)

/-- Propagated terminal-logit error source vector across all `L + 1` stages. -/
def src := sources L (suffixMap T S c t) (err T S c t) (defect T S c t) (remVec T S c t) (lin T.head)

/-- Exact total terminal logit difference `lin T.head (err L) + outputDefect`. -/
def total := lin T.head (err T S c t L) + outputDefect T S c t

theorem EX06 :
    evalLogits S c t = evalLogits T c t + total T S c t ∧
    total T S c t = (∑ j, src T S c t j) + outputDefect T S c t := by
  constructor
  · simp only [evalLogits, total, err, outputDefect, AddMonoidHom.sub_apply, map_sub]
    abel
  · obtain ⟨hp,hi⟩ := EX05 T S c t
    unfold total
    congr 1
    rw [terminalUnroll L _ _ _ _ _ (EX04 T S c t) hp hi, map_add, map_sum, Fin.sum_univ_succ]
    simp only [src, sources, Fin.cases_zero, Fin.cases_succ]
    congr 1
    exact (Fin.sum_univ_eq_sum_range
      (fun j => lin T.head (suffixMap T S c t (j+1) (defect T S c t j + remVec T S c t j))) L).symm

/-- Positive oscillation diameter enclosure `max (1/1024) (max u - min u)`. -/
def radius (u : RVec v) :=
  if hv : 0 < v then
    let e : (univ : Finset (Fin v)).Nonempty := ⟨⟨0,hv⟩,mem_univ _⟩
    max (1/1024 : ℝ) (univ.sup' e u - univ.inf' e u)
  else 1

theorem EX07 (u : RVec v) : 0 < radius u ∧ diamLe u (radius u) := by
  unfold radius
  split
  · refine ⟨lt_of_lt_of_le (by norm_num : (0:ℝ) < 1/1024) (le_max_left ..), fun i j => ?_⟩
    exact le_trans (sub_le_sub (le_sup' u (mem_univ i)) (inf'_le u (mem_univ j))) (le_max_right ..)
  · exact ⟨zero_lt_one, fun i => by have := i.isLt; omega⟩

/-- Finite probability-weighted sample of `n + 1` discrete evaluation contexts. -/
structure Sample (v n : ℕ) where
  /-- Indexed prompt contexts `Fin (n + 1) → Context v`. -/
  ctx : Fin (n+1) → Context v
  /-- Nonnegative simplex weights over the `n + 1` contexts. -/
  weight : RVec (n+1)
  nonneg : ∀ i, 0 ≤ weight i
  unitMass : ∑ i, weight i = 1

variable (D : Sample v n)

/-- Sample-weighted forward KL divergence between teacher `T` and student `S` at position `t`. -/
def loss := ∑ i, D.weight i * klSoftmax (evalLogits T (D.ctx i) t) (evalLogits S (D.ctx i) t)

/-- Pairwise Fisher covariance Gram quadratic form `∑ j, ∑ k, covar z (a j) (a k)`. -/
def gram (z : RVec v) (a : Fin (L+1) → RVec v) := ∑ j, ∑ k, covar z (a j) (a k)

/-- Derived lower bound on sample-weighted KL via `phi (-radius)` and Fisher variance. -/
def lower := ∑ i, D.weight i *
  (phi (-radius (total T S (D.ctx i) t)) *
    softmaxVar (evalLogits T (D.ctx i) t) (total T S (D.ctx i) t))

/-- Derived upper bound on sample-weighted KL combining sharp sandwich and propagated Gram bounds. -/
def upper :=
  let Z := fun i => evalLogits T (D.ctx i) t
  let u := fun i => total T S (D.ctx i) t
  let a := fun i => src T S (D.ctx i) t
  let R := fun i => radius (u i)
  let ρ := fun i => Real.sqrt (softmaxVar (Z i) (outputDefect T S (D.ctx i) t))
  min (∑ i, D.weight i * min (phi (R i) * softmaxVar (Z i) (u i))
      (Real.log ((Real.exp (R i)-1)/R i) - 1 + R i/(Real.exp (R i)-1)))
    (∑ i, D.weight i * (phi (R i) * (Real.sqrt (gram (Z i) (a i)) + ρ i)^2))

variable {H : HubSpec} (p : DeploymentPolicy) (h : HardwareProfile)

/-- Policy-to-spec alignment predicate (`kvDimPerBank = 2 * H.d` and `draft = 0`). -/
def Aligned (H : HubSpec) : Prop :=
  p.kvDimPerBank = 2 * H.d ∧ H.draft = 0

theorem EX08 (teacher : Net H.d H.vocab H.ops.length) (student : HubModel H)
    (data : Sample H.vocab n) (vld : Valid p h) (align : Aligned p H) :
    let t₀ := p.seqLen - 1
    let s := student.net
    ResourceBounds H (deriveMeter H p h) t₀ p.batchSize (fun _ => 0) (fun _ => 0) ∧
    Balances H p h ∧
    (∀ i, softmaxVar (evalLogits teacher (data.ctx i) t₀)
      (lin teacher.head (err teacher s (data.ctx i) t₀ H.ops.length)) =
        gram (evalLogits teacher (data.ctx i) t₀) (src teacher s (data.ctx i) t₀)) ∧
    lower teacher s t₀ data ≤ loss teacher s t₀ data ∧
    loss teacher s t₀ data ≤ upper teacher s t₀ data := by
  intro t₀ s
  have hd := align.2
  have m := masterHub (E := RVec H.d) (m := n) H (deriveMeter H p h) t₀ p.batchSize
    (fun _ => 0) (fun _ => 0) student.ok vld.batch
    (fun _ hi => by omega) (fun _ hi => by omega) (fun _ hi => by omega)
    (fun i => J teacher s (data.ctx i) t₀)
    (fun i => suffixMap teacher s (data.ctx i) t₀)
    (fun i => err teacher s (data.ctx i) t₀)
    (fun i => defect teacher s (data.ctx i) t₀)
    (fun i => remVec teacher s (data.ctx i) t₀)
    (lin teacher.head) (Matrix.of fun i => evalLogits teacher (data.ctx i) t₀)
    data.weight (fun i => radius (total teacher s (data.ctx i) t₀))
    (fun i => Real.sqrt (softmaxVar (evalLogits teacher (data.ctx i) t₀)
      (outputDefect teacher s (data.ctx i) t₀)))
    (fun i => outputDefect teacher s (data.ctx i) t₀)
    (fun i => EX04 teacher s (data.ctx i) t₀)
    (fun i => (EX05 teacher s (data.ctx i) t₀).1) (fun i => (EX05 teacher s (data.ctx i) t₀).2)
    data.nonneg (fun i => (EX07 _).1) (fun i => (EX07 _).2) (fun _ => le_rfl)
  refine ⟨m.1, (DL04 H p h vld student.ok).2, m.2.1, ?_⟩
  unfold loss
  simp_rw [fun i => (EX06 teacher s (data.ctx i) t₀).1]
  exact m.2.2

theorem EX09 (teacher : Net H.d H.vocab H.ops.length) (student : HubModel H)
    (data : Sample H.vocab n) (vld : Valid p h) (align : Aligned p H)
    (pass : upper teacher student.net (p.seqLen-1) data ≤ p.klCeiling) :
    ResourceBounds H (deriveMeter H p h) (p.seqLen-1) p.batchSize (fun _ => 0) (fun _ => 0) ∧
    Balances H p h ∧ loss teacher student.net (p.seqLen-1) data ≤ p.klCeiling := by
  obtain ⟨a,b,_,_,e⟩ := EX08 p h teacher student data vld align
  exact ⟨a,b,e.trans pass⟩

/-- Shift a network's terminal logit bias uniformly by constant `b`. -/
def addBias (b : ℝ) : Net d v L := { T with bias := (fun _ => b) + T.bias }

private theorem hiddenBias (b : ℝ) (j : ℕ) :
    evalHidden (addBias T b) c j = evalHidden T c j := by
  induction j with
  | zero => rfl
  | succ j ih => rw [evalHidden, evalHidden, ih]; rfl

/-- Joint linear readout map `(h, bias) ↦ T.head h + bias`. -/
def jointRead (T : Net d v L) : (RVec d × RVec v) →+ RVec v where
  toFun x := lin T.head x.1 + x.2
  map_zero' := by simp
  map_add' x y := by simp only [Prod.fst_add, Prod.snd_add, map_add]; abel

theorem EX10 (hv : 0 < v) :
    (klSoftmax (evalLogits T c t) (evalLogits S c t) = 0 ↔
      ∃ b : ℝ, ∀ i, (outputDefect T S c t + ∑ j, src T S c t j) i = b) ∧
    (klSoftmax (evalLogits T c t) (evalLogits S c t) = 0 ↔ semantics T c t = semantics S c t) ∧
    (∀ b, semantics T c t = semantics (addBias T b) c t ∧
      klSoftmax (evalLogits T c t) (evalLogits (addBias T b) c t) = 0) := by
  have same (U : Net d v L) : klSoftmax (evalLogits T c t) (evalLogits U c t) = 0 ↔
      semantics T c t = semantics U c t := by
    constructor
    · intro h0
      obtain ⟨a,ha⟩ := (zeroKLIffShift hv _ _).mp h0
      unfold semantics
      rw [show evalLogits U c t = fun i => a + evalLogits T c t i from funext ha, Sub5.gauge]
    · intro hs
      have hs' : softmaxVec (evalLogits T c t) = softmaxVec (evalLogits U c t) := hs
      unfold klSoftmax
      rw [← hs']
      exact (zeroKLIffShift hv _ _).mpr (shiftEquivalence.refl _)
  refine ⟨?_, same S, fun b => ?_⟩
  · let x := (evalHidden S c L t, T.bias)
    let y := (evalHidden T c L t, T.bias)
    let u := outputDefect T S c t
    have a : jointRead T x + u = evalLogits S c t := by
      change lin T.head _ + T.bias + outputDefect T S c t = _
      simp only [evalLogits, outputDefect, AddMonoidHom.sub_apply]
      abel
    have b : jointRead T (x-y) = ∑ j, src T S c t j := by
      have e := add_right_cancel (EX06 T S c t).2
      change lin T.head (evalHidden S c L t - evalHidden T c L t) + (T.bias - T.bias) = _
      rw [sub_self, add_zero]
      exact e
    have g := twoHopZero hv (fun _ => y) id (fun z => z + u) id (jointRead T) x
    simp only [id_eq, b] at g
    rw [a, show evalLogits S c t - jointRead T x = u by rw [← a]; abel] at g
    exact g
  · have hz : klSoftmax (evalLogits T c t) (evalLogits (addBias T b) c t) = 0 := by
      apply (zeroKLIffShift hv _ _).mpr
      refine ⟨b, fun i => ?_⟩
      unfold evalLogits
      rw [hiddenBias]
      simp only [addBias, Pi.add_apply]
      ring
    exact ⟨(same _).mp hz, hz⟩

/-- Exact complete negative-covariance cancellation witness predicate for logit perturbations `(a, b)`. -/
def fisherPair (z a b : RVec v) : Prop :=
  0 < softmaxVar z a ∧ 0 < softmaxVar z b ∧ 2 * covar z a b < 0 ∧
  softmaxVar z (a+b) < softmaxVar z a + softmaxVar z b ∧
  softmaxVar z (a+b) = 0 ∧
  0 < klSoftmax z (z+a) ∧ 0 < klSoftmax z (z+b) ∧
  klSoftmax z (z+(a+b)) < klSoftmax z (z+a) + klSoftmax z (z+b) ∧
  klSoftmax z (z+(a+b)) = 0

private theorem posPhi (r : ℝ) : 0 < phi r := by
  unfold phi
  refine intervalIntegral.integral_pos zero_lt_one ?_ ?_ ⟨0, ⟨le_rfl, zero_le_one⟩, ?_⟩
  · exact ((continuous_const.sub continuous_id).mul
      (Real.continuous_exp.comp (continuous_id.mul continuous_const))).continuousOn
  · intro u hu
    exact mul_nonneg (sub_nonneg.mpr hu.2) (Real.exp_pos _).le
  · simp

theorem EX11 (hv : 0 < v) (z a : RVec v) (ha : 0 < softmaxVar z a) :
    fisherPair z a (-a) := by
  have mean : softmaxMean z (-a) = -softmaxMean z a := by
    simp [softmaxMean, sum_neg_distrib]
  have neg : softmaxVar z (-a) = softmaxVar z a := by
    unfold softmaxVar
    rw [mean]
    exact sum_congr rfl fun i _ => by simp only [Pi.neg_apply]; ring
  have cv : covar z a (-a) = -softmaxVar z a := by
    unfold covar softmaxVar
    rw [mean, ← sum_neg_distrib]
    exact sum_congr rfl fun i _ => by simp only [Pi.neg_apply]; ring
  have pos (u : RVec v) (hu : 0 < softmaxVar z u) : 0 < klSoftmax z (z+u) :=
    (mul_pos (posPhi _) hu).trans_le (sharpSandwich hv z u _ (EX07 u).2).1
  have hb := neg.symm ▸ ha
  have h1 := pos a ha
  have h2 := pos (-a) hb
  have h0 : klSoftmax z z = 0 := (zeroKLIffShift hv _ _).mpr (shiftEquivalence.refl _)
  have v0 : softmaxVar z 0 = 0 := by simp [softmaxVar, softmaxMean]
  refine ⟨ha,hb,by linarith,?_,?_,h1,h2,?_,?_⟩ <;>
    rw [add_neg_cancel] <;> simp only [v0, add_zero, h0] <;> linarith

/-- Construct a `1 × 1` scalar matrix. -/
def scalar (a : ℝ) : Rect 1 1 := Matrix.of fun _ _ => a

/-- Concrete `1 × 1` rank-1 `Delta` witness block. -/
def tinyD : Delta 1 1 := ⟨fun _ => 1,fun _ => 1,fun _ => 1,1,1,1⟩
/-- Concrete `1 × 1` exact `Read` witness block. -/
def tinyR : Read 1 := ⟨false,1,1,1,1⟩
/-- Concrete `1 × 1` bilinear `Feature` witness block scaled by `a`. -/
def tinyFeature (a : ℝ) : Feature 1 1 := ⟨1,1,scalar a⟩

/-- Two-parameter `3`-stage executable witness network (`Delta + Read + Feature`) on `d = 1, v = 2`. -/
def tiny (a b : ℝ) : Net 1 2 3 :=
  ⟨Matrix.of (fun _ _ => 1),
    ![Stage.delta 1 tinyD, Stage.readKV tinyR, Stage.feature 1 (tinyFeature a)],
    Matrix.of (fun i _ => ![(1:ℝ),-1] i),![-20+b,20-b],1,true⟩

/-- Structurally ready `HubSpec` realized by `tiny a b`. -/
def tinySpec : HubSpec := ⟨1,1,2,1,[.delta 1 1 1 1,.readKV .full,denseFF 1 1],[],
  false,2,[],0,1,true⟩

/-- Certified `HubModel tinySpec` packaging `tiny a b`. -/
def tinyModel (a b : ℝ) : HubModel tinySpec := ⟨tiny a b,rfl,by decide⟩

/-- Constant-zero context on vocabulary size `2`. -/
def prompt : Context 2 := fun _ => 0
/-- Evaluated logits of `tiny a b` at position `0` on `prompt`. -/
def tinyLogits (a b : ℝ) := evalLogits (tiny a b) prompt 0
/-- Symmetric two-logit perturbation vector `![x, -x]`. -/
def noise (x : ℝ) : RVec 2 := ![x,-x]

private theorem tinyStep (a b : ℝ) : evalHidden (tiny a b) prompt 3 0 0 = 4 + 16 * a := by
  have d1 : evalHidden (tiny a b) prompt 1 0 0 = 2 := by
    norm_num [evalHidden, tiny, step, deltaMap, prior, write, tinyD, deltaStep, matVec, lin,
      Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have d2 : evalHidden (tiny a b) prompt 2 0 0 = 4 := by
    rw [evalHidden]
    simp only [show (1:ℕ) < 3 by decide, dite_eq_left]
    change evalHidden (tiny a b) prompt 1 0 0 +
      readMap tinyR (evalHidden (tiny a b) prompt 1) 0 (evalHidden (tiny a b) prompt 1 0) 0 = 4
    norm_num [readMap, tinyR, lin, exactRead, range_one, alpha, d1, (Real.exp_pos _).ne']
  rw [evalHidden]
  simp only [show (2:ℕ) < 3 by decide, dite_eq_left]
  let x := evalHidden (tiny a b) prompt 2 0
  change x 0 + bil (tinyFeature a) x x 0 = _
  simp [bil, tinyFeature, scalar, lin, Matrix.mulVec, dotProduct, x, d2]
  ring

theorem tinyFormula (a b : ℝ) : tinyLogits a b = noise (16 * (a-1) + b) := by
  let x := evalHidden (tiny a b) prompt 3 0
  have hx : x 0 = 4 + 16 * a := tinyStep a b
  change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + ![-20+b,20-b] = _
  funext i
  fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx, noise] <;> ring

theorem tinySources (a b : ℝ) :
    src (tiny 1 0) (tiny a b) prompt 0 = ![0,0,0,noise (16*(a-1))] ∧
    outputDefect (tiny 1 0) (tiny a b) prompt 0 = noise b := by
  let U := tiny 1 0
  let V := tiny a b
  have ho : outputDefect U V prompt 0 = noise b := by
    unfold outputDefect
    rw [show V.head = U.head from rfl, sub_self, AddMonoidHom.zero_apply, zero_add]
    change ![-20+b,20-b] - ![(-20:ℝ)+0,20-0] = noise b
    funext i
    fin_cases i <;> simp [noise]
  have e0 : err U V prompt 0 0 = 0 := sub_self _
  have e1 : err U V prompt 0 1 = 0 := sub_self _
  have e2 : err U V prompt 0 2 = 0 := sub_self _
  have gone (j : Fin 3) (a0 : err U V prompt 0 j.val = 0)
      (a1 : err U V prompt 0 (j.val+1) = 0) : src U V prompt 0 j.succ = 0 := by
    have r := EX04 U V prompt 0 _ j.isLt
    rw [a0, a1, map_zero, zero_add] at r
    simp only [src,sources,Fin.cases_succ,← r,map_zero]
  have s0 : src U V prompt 0 0 = 0 := by
    simp only [src,sources,Fin.cases_zero,e0,map_zero]
  have s1 : src U V prompt 0 1 = 0 := gone 0 e0 e1
  have s2 : src U V prompt 0 2 = 0 := gone 1 e1 e2
  have s3 : src U V prompt 0 3 = noise (16*(a-1)) := by
    have eq := (EX06 U V prompt 0).1
    rw [(EX06 U V prompt 0).2, ho] at eq
    change tinyLogits a b = tinyLogits 1 0 + ((∑ j, src U V prompt 0 j) + noise b) at eq
    rw [tinyFormula, tinyFormula] at eq
    have sum4 (f : Fin 4 → RVec 2) : (∑ i, f i) = f 0 + (f 1 + (f 2 + f 3)) := by
      simp [Fin.sum_univ_succ]
    rw [sum4,s0,s1,s2,zero_add,zero_add,zero_add] at eq
    funext i
    have he := congrFun eq i
    fin_cases i <;> simp [noise] at he ⊢ <;> linarith!
  refine ⟨?_,ho⟩
  change src U V prompt 0 = _
  funext i
  fin_cases i
  · exact s0
  · exact s1
  · exact s2
  · exact s3

/-- Unit-weight single-context sample on `prompt`. -/
def tinyData : Sample 2 0 := ⟨fun _ => prompt,fun _ => 1,fun _ => zero_le_one,by simp⟩

theorem EX12 (vld : Valid p h) (hd : p.kvDimPerBank = 2) (ht : p.seqLen = 1) :
    let U := tiny 1 0
    let V := tiny (17/16) (-1)
    let z := tinyLogits 1 0
    let a := src U V prompt 0 3
    let b := outputDefect U V prompt 0
    z = 0 ∧ a = noise 1 ∧ b = -a ∧
    tinyLogits (17/16) 0 = z+a ∧ tinyLogits 1 (-1) = z+b ∧
    softmaxVar z a = 1 ∧ softmaxVar z b = 1 ∧ covar z a b = -1 ∧
    fisherPair z a b ∧ semantics U prompt 0 = semantics V prompt 0 ∧
    loss U V 0 tinyData = 0 ∧ loss U V 0 tinyData ≤ p.klCeiling ∧
    ResourceBounds tinySpec (deriveMeter tinySpec p h) 0 p.batchSize (fun _ => 0) (fun _ => 0) ∧
    Balances tinySpec p h := by
  intro U V z a b
  obtain ⟨rs,rb,_⟩ := EX08 p h U (tinyModel (17/16) (-1)) tinyData vld ⟨hd,rfl⟩
  rw [ht, Nat.sub_self] at rs
  have hz : z = 0 := by
    unfold z
    rw [tinyFormula]
    funext i
    fin_cases i <;> norm_num [noise]
  have ha : a = noise 1 := by
    unfold a U V
    rw [(tinySources ..).1]
    norm_num
  have hb : b = -a := by
    unfold b U V
    rw [(tinySources ..).2, ha]
    funext i
    fin_cases i <;> norm_num [noise]
  have eq : evalLogits U prompt 0 = evalLogits V prompt 0 := by
    change tinyLogits 1 0 = tinyLogits (17/16) (-1)
    rw [tinyFormula, tinyFormula]
    norm_num
  have var : softmaxVar z a = 1 := by
    rw [hz,ha]
    norm_num [softmaxVar,softmaxMean,softmaxVec,Fin.sum_univ_two,noise]
  have h0 : loss U V 0 tinyData = 0 := by
    have kl := (EX10 U V prompt 0 (by decide)).2.1.mpr (congrArg softmaxVec eq)
    simp [loss,tinyData,kl]
  refine ⟨hz,ha,hb,?_,?_,var,?_,?_,?_,congrArg softmaxVec eq,h0,h0.le.trans vld.eps,rs,rb⟩
  · rw [hz,ha,zero_add,tinyFormula]
    norm_num
  · rw [hz,hb,ha,zero_add,tinyFormula]
    funext i
    fin_cases i <;> norm_num [noise]
  · rw [hz,hb,ha]
    norm_num [softmaxVar,softmaxMean,softmaxVec,Fin.sum_univ_two,noise]
  · rw [hz,hb,ha]
    norm_num [covar,softmaxMean,softmaxVec,Fin.sum_univ_two,noise]
  · rw [hb]
    exact EX11 (by decide) z a (by rw [var]; norm_num)

private theorem flipNoise (a : ℝ) :
    klSoftmax 0 (noise a) = klSoftmax 0 (noise (-a)) := by
  simp [klSoftmax, softmaxVec, noise, Fin.sum_univ_two, add_comm]

theorem partialCancellation :
    let z := tinyLogits 1 0
    let a := tinyLogits (17/16) 0
    let b := tinyLogits 1 (-1/2)
    let q := tinyLogits (17/16) (-1/2)
    q = z + ((a-z) + (b-z)) ∧
    softmaxVar z (a-z) = 1 ∧ softmaxVar z (b-z) = 1/4 ∧
    covar z (a-z) (b-z) = -1/2 ∧ softmaxVar z (q-z) = 1/4 ∧
    0 < klSoftmax z a ∧ 0 < klSoftmax z b ∧
    0 < klSoftmax z q ∧ klSoftmax z q < klSoftmax z a + klSoftmax z b := by
  intro z a b q
  have hz : z = 0 := by
    unfold z
    rw [tinyFormula]
    funext i
    fin_cases i <;> norm_num [noise]
  have ha : a = noise 1 := by unfold a; rw [tinyFormula]; norm_num
  have hb : b = noise (-(1/2)) := by unfold b; rw [tinyFormula]; norm_num
  have hq : q = noise (1/2) := by unfold q; rw [tinyFormula]; norm_num
  rw [hz,ha,hb,hq]
  have pos (x : ℝ) (hx : 0 < x) : 0 < klSoftmax 0 (noise x) := by
    have v0 : 0 < softmaxVar 0 (noise x) := by
      norm_num [softmaxVar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]
      positivity
    have e := (EX11 (by decide) 0 (noise x) v0).2.2.2.2.2.1
    rwa [zero_add] at e
  have p1 := pos 1 zero_lt_one
  have p2 := pos (1/2) (by norm_num)
  rw [← flipNoise]
  refine ⟨?_,?_,?_,?_,?_,p1,p2,p2,by linarith⟩
  · funext i
    fin_cases i <;> norm_num [noise]
  all_goals norm_num [softmaxVar, covar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]

theorem tinyCompileFamily (vld : Valid p h) (hd : p.kvDimPerBank = 2) (ht : p.seqLen = 1)
    (a b : ℝ) :
    let U := tiny 1 0
    let V := tiny a b
    let g := 16 * (a-1) + b
    ResourceBounds tinySpec (deriveMeter tinySpec p h) 0 p.batchSize (fun _ => 0) (fun _ => 0) ∧
    Balances tinySpec p h ∧
    lower U V 0 tinyData ≤ loss U V 0 tinyData ∧
    loss U V 0 tinyData ≤ min (upper U V 0 tinyData) (g^2 / 2) := by
  intro U V g
  obtain ⟨rs,rb,_,lo,hi⟩ := EX08 p h U (tinyModel a b) tinyData vld ⟨hd,rfl⟩
  rw [ht, Nat.sub_self] at rs lo hi
  refine ⟨rs,rb,lo,le_min hi ?_⟩
  have hz : tinyLogits 1 0 = 0 := by
    rw [tinyFormula]
    funext i
    fin_cases i <;> norm_num [noise]
  have hk : loss U V 0 tinyData = klSoftmax 0 (noise g) := by
    simp [loss,tinyData]
    change klSoftmax (tinyLogits 1 0) (tinyLogits a b) = _
    rw [hz,tinyFormula]
  rw [hk]
  obtain ⟨nn,bd,_,_,_,kl,_⟩ := logit_oscillation_ce_tv_kl_cert (V := 2) (by decide) 0 (noise g)
  have bound := bd (ε := |g|) (by intro i; fin_cases i <;> simp [noise])
  have sqb := pow_le_pow_left₀ nn bound 2
  rw [mul_pow, sq_abs] at sqb
  linarith

/-- Rank-1 `Delta` stage with configurable output scale `s` for multi-stage propagation witnesses. -/
def tinyDeltaOut (s : ℝ) : Delta 1 1 := ⟨fun _ => 1, fun _ => 1, fun _ => 1, 1, 1, scalar s⟩

/-- Two-parameter executable witness network realizing multi-stage propagated Gram cancellation. -/
def tinyProp (s f : ℝ) : Net 1 2 3 :=
  ⟨Matrix.of (fun _ _ => 1),
    ![Stage.delta 1 (tinyDeltaOut s), Stage.readKV tinyR, Stage.feature 1 (tinyFeature f)],
    Matrix.of (fun i _ => ![(1:ℝ),-1] i), ![-20, 20], 1, true⟩

/-- Certified `HubModel tinySpec` packaging `tinyProp s f`. -/
def tinyPropModel (s f : ℝ) : HubModel tinySpec := ⟨tinyProp s f, rfl, by decide⟩

private theorem tinyPropHidden (s f : ℝ) :
    evalHidden (tinyProp s f) prompt 1 0 0 = 1 + s ∧
    evalHidden (tinyProp s f) prompt 2 0 0 = 2 * (1 + s) ∧
    evalHidden (tinyProp s f) prompt 3 0 0 = 2 * (1 + s) + 4 * (1 + s)^2 * f := by
  have d1 : evalHidden (tinyProp s f) prompt 1 0 0 = 1 + s := by
    norm_num [evalHidden, tinyProp, step, deltaMap, prior, write, tinyDeltaOut, scalar, deltaStep,
      matVec, lin, Matrix.mulVec, Matrix.mul_apply, dotProduct, Fin.sum_univ_one, List.finRange]
  have d2 : evalHidden (tinyProp s f) prompt 2 0 0 = 2 * (1 + s) := by
    rw [evalHidden]
    simp only [show (1:ℕ) < 3 by decide, dite_eq_left]
    change evalHidden (tinyProp s f) prompt 1 0 0 +
      readMap tinyR (evalHidden (tinyProp s f) prompt 1) 0
        (evalHidden (tinyProp s f) prompt 1 0) 0 = 2 * (1 + s)
    simp [readMap, tinyR, lin, exactRead, range_one, alpha, d1, (Real.exp_pos _).ne']
    ring
  refine ⟨d1, d2, ?_⟩
  rw [evalHidden]
  simp only [show (2:ℕ) < 3 by decide, dite_eq_left]
  let x := evalHidden (tinyProp s f) prompt 2 0
  change x 0 + bil (tinyFeature f) x x 0 = _
  simp [bil, tinyFeature, scalar, lin, Matrix.mulVec, dotProduct, x, d2]
  ring

theorem propagatedGramCancellation :
    let U := tinyProp 1 1
    let V := tinyProp (1/2) (17/9)
    let z := evalLogits U prompt 0
    let a := src U V prompt 0
    z = 0 ∧ outputDefect U V prompt 0 = 0 ∧
    a 0 = 0 ∧ a 1 = noise (-(145/18)) ∧ a 2 = noise (-(145/18)) ∧ a 3 = noise (145/9) ∧
    0 < softmaxVar z (a 1) ∧ 0 < softmaxVar z (a 2) ∧ 0 < softmaxVar z (a 3) ∧
    covar z (a 1) (a 3) < 0 ∧ covar z (a 2) (a 3) < 0 ∧
    gram z a = 0 ∧
    gram z a < ∑ j, softmaxVar z (a j) ∧
    upper U V 0 tinyData = 0 ∧ loss U V 0 tinyData = 0 := by
  intro U V z a
  obtain ⟨u1, u2, u3⟩ := tinyPropHidden 1 1
  obtain ⟨v1, v2, v3⟩ := tinyPropHidden (1/2) (17/9)
  have hu2 : evalHidden U prompt 2 0 0 = 4 := by linarith
  have hu3 : evalHidden U prompt 3 0 0 = 20 := by linarith
  have hv3 : evalHidden V prompt 3 0 0 = 20 := by linarith
  have hz : z = 0 := by
    let x := evalHidden U prompt 3 0
    have hx : x 0 = 20 := hu3
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + ![-20, 20] = 0
    funext i
    fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx]
  have hzv : evalLogits V prompt 0 = 0 := by
    let x := evalHidden V prompt 3 0
    have hx : x 0 = 20 := hv3
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + ![-20, 20] = 0
    funext i
    fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx]
  have ho : outputDefect U V prompt 0 = 0 := by
    unfold outputDefect
    rw [show V.head = U.head from rfl, show V.bias = U.bias from rfl, sub_self, sub_self,
      AddMonoidHom.zero_apply, add_zero]
  have e0 : err U V prompt 0 0 = 0 := sub_self _
  have ha0 : a 0 = 0 := by simp only [a, src, sources, Fin.cases_zero, e0, map_zero]
  have he1 : err U V prompt 0 1 0 = -(1/2) := by
    change evalHidden V prompt 1 0 0 - evalHidden U prompt 1 0 0 = -(1/2); linarith
  have he2 : err U V prompt 0 2 0 = -1 := by
    change evalHidden V prompt 2 0 0 - evalHidden U prompt 2 0 0 = -1; linarith
  have he3 : err U V prompt 0 3 = 0 := by
    funext i; fin_cases i
    change evalHidden V prompt 3 0 0 - evalHidden U prompt 3 0 0 = 0; linarith
  have hJ2 : ∀ x : RVec 1, J U V prompt 0 2 x 0 = (145 / 9) * x 0 := by
    intro x
    let y := evalHidden U prompt 2 0
    have hstage : V.stages ⟨2, by decide⟩ = Stage.feature 1 (tinyFeature (17/9)) := rfl
    change (if hj : 2 < 3 then linearPart (evalHidden V prompt 2) 0 y (V.stages ⟨2, hj⟩)
      else AddMonoidHom.id _) x 0 = (145 / 9) * x 0
    simp only [show (2:ℕ) < 3 by decide, dite_eq_left]
    rw [hstage]
    simp [linearPart, tangent, bil, tinyFeature, scalar, lin, Matrix.mulVec, dotProduct, y, hu2]
    ring
  have hS2 : ∀ x : RVec 1, suffixMap U V prompt 0 2 x 0 = (145 / 9) * x 0 := by
    intro x
    rw [(EX05 U V prompt 0).1 2 (by decide), (EX05 U V prompt 0).2]
    exact hJ2 x
  have hS1 : ∀ x : RVec 1, suffixMap U V prompt 0 1 x 0 = (145 / 9) * x 0 := by
    intro x
    rw [(EX05 U V prompt 0).1 1 (by decide)]
    have hJ1 : J U V prompt 0 1 x = x := by
      simp [J, show (1:ℕ) < 3 by decide, V, tinyProp, linearPart]
    rw [hJ1]
    exact hS2 x
  have hdr0 : (defect U V prompt 0 0 + remVec U V prompt 0 0) 0 = -(1/2) := by
    have r := EX04 U V prompt 0 0 (by decide)
    rw [e0, map_zero] at r
    have h0 := congrFun r 0
    simp only [Pi.add_apply, zero_add] at h0 ⊢
    linarith
  have hdr1 : (defect U V prompt 0 1 + remVec U V prompt 0 1) 0 = -(1/2) := by
    have r := EX04 U V prompt 0 1 (by decide)
    have hJ1 : J U V prompt 0 1 (err U V prompt 0 1) = err U V prompt 0 1 := by
      simp [J, show (1:ℕ) < 3 by decide, V, tinyProp, linearPart]
    rw [hJ1] at r
    have h0 := congrFun r 0
    simp only [Pi.add_apply] at h0 ⊢
    linarith
  have headNoise : ∀ x : RVec 1, lin U.head x = noise (x 0) := by
    intro x; funext i
    fin_cases i <;> simp [U, tinyProp, lin, Matrix.mulVec, dotProduct, noise]
  have ha1 : a 1 = noise (-(145/18)) := by
    change lin U.head (suffixMap U V prompt 0 1 (defect U V prompt 0 0 + remVec U V prompt 0 0)) = _
    rw [headNoise, hS1, hdr0]
    norm_num
  have ha2 : a 2 = noise (-(145/18)) := by
    change lin U.head (suffixMap U V prompt 0 2 (defect U V prompt 0 1 + remVec U V prompt 0 1)) = _
    rw [headNoise, hS2, hdr1]
    norm_num
  have ha3 : a 3 = noise (145/9) := by
    have eq := (EX06 U V prompt 0).2
    rw [ho, add_zero] at eq
    have ht0 : total U V prompt 0 = 0 := by
      unfold total; rw [he3, map_zero, ho, add_zero]
    rw [ht0] at eq
    have sum4 : (∑ j, a j) = a 0 + (a 1 + (a 2 + a 3)) := by simp [Fin.sum_univ_succ]
    change 0 = ∑ j, a j at eq
    rw [sum4, ha0, ha1, ha2, zero_add] at eq
    funext i
    have hi := congrFun eq i
    fin_cases i <;> simp [noise] at hi ⊢ <;> linarith!
  have hgram : gram z a = 0 := by
    unfold gram
    simp only [Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, hz, ha0]
    norm_num [covar, softmaxMean, softmaxVec, Fin.sum_univ_two, ha1, ha2, ha3, noise]
  have hloss : loss U V 0 tinyData = 0 := by
    simp only [loss, tinyData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul]
    change klSoftmax z (evalLogits V prompt 0) = 0
    rw [hz, hzv]
    exact (zeroKLIffShift (by decide : 0 < 2) 0 0).mpr (shiftEquivalence.refl _)
  have hup : upper U V 0 tinyData = 0 := by
    have ht0 : total U V prompt 0 = 0 := by
      unfold total; rw [he3, map_zero, ho, add_zero]
    have hle0 : upper U V 0 tinyData ≤ 0 := by
      unfold upper
      apply le_trans (min_le_right _ _)
      simp only [tinyData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul]
      change phi (radius (total U V prompt 0)) *
        (Real.sqrt (gram z a) + Real.sqrt (softmaxVar z (outputDefect U V prompt 0)))^2 ≤ 0
      rw [hgram, ho]
      simp [softmaxVar, softmaxMean]
    have hge0 : 0 ≤ upper U V 0 tinyData := by
      unfold upper
      simp only [tinyData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul]
      apply le_min
      · apply le_min
        · change 0 ≤ phi (radius (total U V prompt 0)) * softmaxVar z (total U V prompt 0)
          rw [ht0]; simp [softmaxVar, softmaxMean]
        · rw [ht0]
          have hr : (0 : ℝ) < radius (0 : RVec 2) := (EX07 _).1
          have hx : 0 < (Real.exp (radius (0 : RVec 2)) - 1) / radius (0 : RVec 2) :=
            div_pos (by linarith [Real.add_one_lt_exp hr.ne']) hr
          have hinv := Real.log_le_sub_one_of_pos (inv_pos.mpr hx)
          rw [Real.log_inv, inv_div] at hinv
          linarith
      · change 0 ≤ phi (radius (total U V prompt 0)) *
          (Real.sqrt (gram z a) + Real.sqrt (softmaxVar z (outputDefect U V prompt 0)))^2
        rw [hgram, ho]
        simp [softmaxVar, softmaxMean]
    linarith
  have hv1 : softmaxVar z (a 1) = (145 / 18)^2 := by
    rw [hz, ha1]; norm_num [softmaxVar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]
  have hv2 : softmaxVar z (a 2) = (145 / 18)^2 := by
    rw [hz, ha2]; norm_num [softmaxVar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]
  have hv3 : softmaxVar z (a 3) = (145 / 9)^2 := by
    rw [hz, ha3]; norm_num [softmaxVar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]
  have hc13 : covar z (a 1) (a 3) = -(145 / 18) * (145 / 9) := by
    rw [hz, ha1, ha3]; norm_num [covar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]
  have hc23 : covar z (a 2) (a 3) = -(145 / 18) * (145 / 9) := by
    rw [hz, ha2, ha3]; norm_num [covar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]
  have hsumv : (∑ j, softmaxVar z (a j)) = (145 / 18)^2 + (145 / 18)^2 + (145 / 9)^2 := by
    have sum4 : (∑ j, softmaxVar z (a j)) =
      softmaxVar z (a 0) + (softmaxVar z (a 1) + (softmaxVar z (a 2) + softmaxVar z (a 3))) := by
      simp [Fin.sum_univ_succ]
    rw [sum4, ha0, hv1, hv2, hv3]
    have hv0 : softmaxVar z 0 = 0 := by simp [softmaxVar, softmaxMean]
    rw [hv0]; ring
  refine ⟨hz, ho, ha0, ha1, ha2, ha3, ?_, ?_, ?_, ?_, ?_, hgram, ?_, hup, hloss⟩
  · rw [hv1]; positivity
  · rw [hv2]; positivity
  · rw [hv3]; positivity
  · rw [hc13]; norm_num
  · rw [hc23]; norm_num
  · rw [hgram, hsumv]; positivity

/-- Five-tier provenance lattice ranking constraint evidence from `proved` to `unavailable`. -/
inductive ConstraintProvenance where
  | proved
  | measured_hw
  | sampled_eval
  | analytical_estimate
  | unavailable
  deriving DecidableEq, Repr

open ConstraintProvenance

/-- Monotone integer provenance loss rank (`0 = proved` through `4 = unavailable`). -/
def strengthLoss : ConstraintProvenance → ℕ
  | proved => 0
  | measured_hw => 1
  | sampled_eval => 2
  | analytical_estimate => 3
  | unavailable => 4

/-- Join (weakest provenance) of two `ConstraintProvenance` tags. -/
def worst (a b : ConstraintProvenance) : ConstraintProvenance :=
  if strengthLoss a ≤ strengthLoss b then b else a

theorem strengthLoss_worst (a b : ConstraintProvenance) :
    strengthLoss (worst a b) = max (strengthLoss a) (strengthLoss b) := by
  unfold worst
  split_ifs <;> omega

/-- Numeric constraint value paired with its ceiling and `ConstraintProvenance` tag. -/
structure TaggedConstraint (α : Type) where
  /-- Observed or certified constraint value. -/
  value : α
  /-- Permitted constraint upper bound. -/
  ceiling : α
  /-- Provenance tag certifying how `value` was obtained. -/
  tag : ConstraintProvenance

/-- Predicate stating that a `TaggedConstraint` meets its ceiling (`value ≤ ceiling`). -/
def TaggedConstraint.passes {α : Type} [LE α] (c : TaggedConstraint α) : Prop :=
  c.value ≤ c.ceiling

/-- Dependent dimension cast on `Net` along definitional equalities. -/
def Net.cast {d₁ v₁ L₁ d₂ v₂ L₂ : ℕ} (hd : d₁ = d₂) (hv : v₁ = v₂) (hL : L₁ = L₂)
    (M : Net d₁ v₁ L₁) : Net d₂ v₂ L₂ :=
  hd ▸ hv ▸ hL ▸ M

/-- Common deployment & evaluation contract fixing teacher, observable vocabulary,
    context sample, evaluation position (`policy.seqLen - 1`), policy, and hardware. -/
structure EvalRequest (d v L n : ℕ) where
  /-- Shared deployment policy fixed across all candidates. -/
  policy : DeploymentPolicy
  /-- Shared target hardware profile fixed across all candidates. -/
  hardware : HardwareProfile
  /-- Shared reference teacher network fixed across all candidates. -/
  teacher : Net d v L
  /-- Shared evaluation sample fixed across all candidates. -/
  data : Sample v n
  hv : 0 < v

/-- Empirical sampled-evaluation quality record tied to a specific `EvalRequest` and `HubSpec`. -/
structure SampledQuality {d v L n : ℕ} (req : EvalRequest d v L n) (H : HubSpec) where
  /-- Measured empirical loss on the evaluation sample. -/
  empiricalLoss : ℝ
  nonneg : 0 ≤ empiricalLoss
  /-- Number of evaluated samples. -/
  sampleCount : ℕ
  samplePos : 0 < sampleCount
  /-- Opaque identifier for the empirical evaluation run. -/
  evalTag : String
  evalTagNonempty : evalTag ≠ ""

/-- Execution identity bound to a specific student model (or sampled evaluation tag)
    under a fixed `EvalRequest`. -/
inductive ExecutionIdentity {d v L n : ℕ} (req : EvalRequest d v L n) (H : HubSpec) : Type where
  | executable
      (hd : H.d = d)
      (hv : H.vocab = v)
      (hL : H.ops.length = L)
      (student : HubModel H)
  | sampledModel (modelTag : String) (nonempty : modelTag ≠ "")

/-- Explicit external hardware-measurement trust boundary (no global axiom):
    `attested H id measuredNs samples deviceTag` represents an independently supplied
    hardware benchmark receipt for the exact execution identity `id` under `req`. -/
structure HardwareOracle {d v L n : ℕ} (req : EvalRequest d v L n) where
  /-- External oracle attestation predicate binding `(H, execId, measuredNs, samples, deviceTag)`. -/
  attested : ∀ (H : HubSpec), ExecutionIdentity req H → ℕ → ℕ → String → Prop

/-- Empty oracle representing an environment with no external hardware measurements. -/
def noHardwareOracle {d v L n : ℕ} (req : EvalRequest d v L n) : HardwareOracle req :=
  ⟨fun _ _ _ _ _ => False⟩

/-- Quality evidence indexed by the common `EvalRequest` so every certified candidate
    is evaluated against the exact shared `req.teacher`, `req.data`, and `req.policy.seqLen - 1`. -/
inductive QualityEvidence {d v L n : ℕ} (req : EvalRequest d v L n) (H : HubSpec) : Type where
  | certified
      (hd : H.d = d)
      (hv : H.vocab = v)
      (hL : H.ops.length = L)
      (student : HubModel H)
      (align : Aligned req.policy H)
  | sampled
      (hv : H.vocab = v)
      (rec : SampledQuality req H)

/-- Extract the student `ExecutionIdentity` bound to a `QualityEvidence` witness. -/
def QualityEvidence.execId {d v L n : ℕ} {req : EvalRequest d v L n} {H : HubSpec} :
    QualityEvidence req H → ExecutionIdentity req H
  | .certified hd hv hL student _ => .executable hd hv hL student
  | .sampled _ rec => .sampledModel rec.evalTag rec.evalTagNonempty

/-- Extract the true or empirically measured loss associated with a `QualityEvidence` witness. -/
def QualityEvidence.loss {d v L n : ℕ} {req : EvalRequest d v L n} {H : HubSpec} :
    QualityEvidence req H → ℝ
  | .certified hd hv hL student _ =>
      Chord.V80.ExecutableHub.loss req.teacher (student.net.cast hd hv hL) (req.policy.seqLen - 1) req.data
  | .sampled _ rec => rec.empiricalLoss

/-- Extract the certified loss value compared against `req.policy.klCeiling`. -/
def QualityEvidence.certifiedValue {d v L n : ℕ} {req : EvalRequest d v L n} {H : HubSpec} :
    QualityEvidence req H → ℝ
  | .certified hd hv hL student _ =>
      upper req.teacher (student.net.cast hd hv hL) (req.policy.seqLen - 1) req.data
  | .sampled _ rec => rec.empiricalLoss

/-- Extract the `ConstraintProvenance` tag of a `QualityEvidence` witness. -/
def QualityEvidence.tag {d v L n : ℕ} {req : EvalRequest d v L n} {H : HubSpec} :
    QualityEvidence req H → ConstraintProvenance
  | .certified .. => proved
  | .sampled .. => sampled_eval

/-- Convert a `QualityEvidence` witness into a `TaggedConstraint ℝ` against `klCeiling`. -/
def QualityEvidence.test {d v L n : ℕ} {req : EvalRequest d v L n} {H : HubSpec}
    (q : QualityEvidence req H) : TaggedConstraint ℝ :=
  ⟨q.certifiedValue, req.policy.klCeiling, q.tag⟩

theorem QualityEvidence.loss_le_certifiedValue {d v L n : ℕ} {req : EvalRequest d v L n}
    {H : HubSpec} (vld : Valid req.policy req.hardware) (q : QualityEvidence req H) :
    q.loss ≤ q.certifiedValue := by
  cases q with
  | certified hd hv hL student align =>
    cases hd
    cases hv
    cases hL
    exact (EX08 req.policy req.hardware req.teacher student req.data vld align).2.2.2.2
  | sampled _ _ =>
    exact le_rfl

/-- Hardware latency measurement bound to the exact `(req, H, id)` execution identity,
    requiring both physical roofline consistency and external oracle attestation. -/
structure HardwareMeasurement {d v L n : ℕ} (req : EvalRequest d v L n)
    (oracle : HardwareOracle req) (H : HubSpec) (id : ExecutionIdentity req H) where
  /-- Measured wall-clock latency in nanoseconds. -/
  measuredNs : ℕ
  /-- Number of timed hardware measurement samples. -/
  samples : ℕ
  samplesPos : 0 < samples
  physicallyConsistent : (deriveLedger H req.policy req.hardware).rooflineNs ≤ measuredNs
  /-- Device identifier recorded by the hardware profiler. -/
  deviceTag : String
  deviceNonempty : deviceTag ≠ ""
  externalAttestation : oracle.attested H id measuredNs samples deviceTag

/-- Latency evidence attached to a candidate: either oracle-attested hardware measurement or analytical floor only. -/
inductive LatencyEvidence {d v L n : ℕ} (req : EvalRequest d v L n)
    (oracle : HardwareOracle req) (H : HubSpec) (id : ExecutionIdentity req H) where
  | measured (m : HardwareMeasurement req oracle H id)
  | analyticalOnly
  | unavailable

/-- Complete multi-constraint compliance audit record combining quality, memory, and latency constraints. -/
structure Audit where
  /-- Quality constraint audit against `klCeiling`. -/
  quality : TaggedConstraint ℝ
  /-- Memory constraint audit against `min memBudgetBytes vramBytes`. -/
  memory : TaggedConstraint ℕ
  /-- Analytical roofline latency constraint against `latencyCeilingNs`. -/
  analyticalLatency : TaggedConstraint ℕ
  /-- Optional attested hardware latency constraint against `latencyCeilingNs`. -/
  hardwareLatency : Option (TaggedConstraint ℕ)
  /-- Provenance tag of the candidate's latency claim. -/
  latencyTag : ConstraintProvenance

/-- Weakest `ConstraintProvenance` across quality, memory, and latency. -/
def Audit.weakest (a : Audit) : ConstraintProvenance :=
  worst a.quality.tag (worst a.memory.tag (worst a.analyticalLatency.tag a.latencyTag))

/-- Predicate asserting quality, memory, and analytical latency constraints all pass. -/
def Audit.passesAnalytical (a : Audit) : Prop :=
  a.quality.passes ∧ a.memory.passes ∧ a.analyticalLatency.passes

/-- Predicate asserting analytical pass plus attested hardware latency pass. -/
def Audit.passes (a : Audit) : Prop :=
  a.passesAnalytical ∧ ∃ c, a.hardwareLatency = some c ∧ c.passes

/-- Compiler candidate coupling a `HubSpec` with aligned quality and hardware-attested latency evidence. -/
structure Candidate {d v L n : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req) where
  /-- Candidate `HubSpec`. -/
  spec : HubSpec
  /-- Quality evidence bound to `req` and `spec`. -/
  quality : QualityEvidence req spec
  /-- Latency evidence bound to `req`, `oracle`, `spec`, and `quality.execId`. -/
  latency : LatencyEvidence req oracle spec quality.execId

/-- Underlying loss value of a `Candidate`. -/
def Candidate.loss {d v L n : ℕ} {req : EvalRequest d v L n} {oracle : HardwareOracle req}
    (c : Candidate req oracle) : ℝ :=
  c.quality.loss

/-- Construct a formally certified `Candidate` from an executable `HubModel` and `LatencyEvidence`. -/
def certifiedCandidate {d v L n : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
    (H : HubSpec) (hd : H.d = d) (hv : H.vocab = v) (hL : H.ops.length = L)
    (student : HubModel H) (align : Aligned req.policy H)
    (timing : LatencyEvidence req oracle H (.executable hd hv hL student)) :
    Candidate req oracle :=
  ⟨H, .certified hd hv hL student align, timing⟩

/-- Assemble the full `Audit` record of a `Candidate` under `req` and `oracle`. -/
def report {d v L n : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
    (c : Candidate req oracle) : Audit :=
  let x := deriveLedger c.spec req.policy req.hardware
  let mem : TaggedConstraint ℕ :=
    ⟨x.inferenceMemBytes, min req.policy.memBudgetBytes req.hardware.vramBytes, proved⟩
  let ana : TaggedConstraint ℕ := ⟨x.rooflineNs, req.policy.latencyCeilingNs, proved⟩
  let hw : Option (TaggedConstraint ℕ) := match c.latency with
    | .measured m => some ⟨m.measuredNs, req.policy.latencyCeilingNs, measured_hw⟩
    | .analyticalOnly => none
    | .unavailable => none
  let ltag : ConstraintProvenance := match c.latency with
    | .measured _ => measured_hw
    | .analyticalOnly => analytical_estimate
    | .unavailable => unavailable
  ⟨c.quality.test, mem, ana, hw, ltag⟩

/-- Eligibility predicate requiring valid policy/hardware, ready spec, and passing full `Audit`. -/
def Eligible {d v L n : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
    (c : Candidate req oracle) : Prop :=
  Valid req.policy req.hardware ∧ ready c.spec = true ∧ (report req oracle c).passes

/-- Soundness guarantee established by `DL11` for any eligible `Candidate`. -/
def Guarantee {d v L n : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
    (c : Candidate req oracle) : Prop :=
  let x := deriveLedger c.spec req.policy req.hardware
  Valid req.policy req.hardware ∧ ready c.spec = true ∧ c.loss ≤ req.policy.klCeiling ∧
  (∀ hd hv hL student align,
    c.quality = .certified hd hv hL student align →
    loss req.teacher (student.net.cast hd hv hL) (req.policy.seqLen - 1) req.data ≤
      req.policy.klCeiling) ∧
  x.inferenceMemBytes ≤ req.policy.memBudgetBytes ∧
  x.inferenceMemBytes ≤ req.hardware.vramBytes ∧
  x.rooflineNs ≤ req.policy.latencyCeilingNs ∧
  (∃ m : HardwareMeasurement req oracle c.spec c.quality.execId,
    c.latency = .measured m ∧
    oracle.attested c.spec c.quality.execId m.measuredNs m.samples m.deviceTag ∧
    x.rooflineNs ≤ m.measuredNs ∧
    m.measuredNs ≤ req.policy.latencyCeilingNs) ∧
  strengthLoss (report req oracle c).weakest = max (strengthLoss c.quality.tag) 1

theorem DL11 {d v L n : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
    (vld : Valid req.policy req.hardware) (c : Candidate req oracle)
    (hc : Eligible req oracle c) : Guarantee req oracle c := by
  obtain ⟨_, r, ⟨q, m, a⟩, tc, htc, htcp⟩ := hc
  cases hl : c.latency with
  | analyticalOnly =>
    simp [report, hl] at htc
  | unavailable =>
    simp [report, hl] at htc
  | measured hm =>
    simp only [report, hl, Option.some.injEq] at htc
    subst htc
    have hloss : c.loss ≤ req.policy.klCeiling :=
      (c.quality.loss_le_certifiedValue vld).trans q
    refine ⟨vld, r, hloss, ?_, (le_min_iff.mp m).1, (le_min_iff.mp m).2, a,
      ⟨hm, hl, hm.externalAttestation, hm.physicallyConsistent, htcp⟩, ?_⟩
    · intro hd hv hL student align hq
      have hloss' : c.quality.loss ≤ req.policy.klCeiling := hloss
      rw [hq] at hloss'
      exact hloss'
    · simp only [report, hl, Audit.weakest, strengthLoss_worst]
      change max (strengthLoss c.quality.tag) (max 0 (max 0 1)) = max (strengthLoss c.quality.tag) 1
      omega

/-- Predicate picking the eligible candidates from a finite `m`-element candidate pool. -/
def feasible {d v L n m : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
    (c : Fin m → Candidate req oracle) : Finset (Fin m) := by
  classical
  exact univ.filter fun i => Eligible req oracle (c i)

/-- Set of 5-coordinate Pareto objectives realized by all eligible candidates in the pool. -/
def ConstrainedFeasibleSet {d v L n m : ℕ} (req : EvalRequest d v L n)
    (oracle : HardwareOracle req) (c : Fin m → Candidate req oracle) : Set Objective :=
  (fun i => obj req.policy req.hardware (c i).spec (c i).loss) ''
    (feasible req oracle c : Set (Fin m))

theorem DL12 {d v L n m : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
    (c : Fin m → Candidate req oracle) (vld : Valid req.policy req.hardware)
    (hne : (feasible req oracle c).Nonempty) (w : Objective) (hw : ∀ j, 0 < w j) :
    let f := fun i => obj req.policy req.hardware (c i).spec (c i).loss
    ∃ i ∈ feasible req oracle c,
      Guarantee req oracle (c i) ∧ Balances (c i).spec req.policy req.hardware ∧
      (∀ j ∈ feasible req oracle c, price w (f i) ≤ price w (f j)) ∧
      ParetoOptimal (ConstrainedFeasibleSet req oracle c) (f i) := by
  classical
  intro f
  obtain ⟨i, hi, hmin⟩ := exists_min_image _ (fun j => price w (f j)) hne
  have he : Eligible req oracle (c i) := (mem_filter.mp hi).2
  refine ⟨i, hi, DL11 req oracle vld _ he, (DL04 _ req.policy req.hardware vld he.2.1).2, hmin,
    positivePrice _ _ ⟨i, hi, rfl⟩ w hw ?_⟩
  rintro _ ⟨j, hj, rfl⟩
  exact hmin j hj

/-- Single-layer `Delta` witness spec for two-token regression tests. -/
def twoTokSpec : HubSpec :=
  ⟨1, 1, 2, 0, [.delta 1 1 1 1], [], false, 2, [], 0, 1, true⟩

/-- Concrete single-layer teacher network for two-token workload-mismatch regression tests. -/
def twoTokTeacher : Net 1 2 1 :=
  ⟨Matrix.of (fun _ _ => 0), ![Stage.delta 1 tinyD],
    Matrix.of (fun i _ => ![(1:ℝ), -1] i), 0, 1, true⟩

/-- Concrete single-layer student network for two-token workload-mismatch regression tests. -/
def twoTokStudentNet : Net 1 2 1 :=
  ⟨Matrix.of (fun i _ => ![(0:ℝ), 1] i), ![Stage.delta 1 tinyD],
    Matrix.of (fun i _ => ![(1:ℝ), -1] i), 0, 1, true⟩

/-- Certified `HubModel twoTokSpec` packaging `twoTokStudentNet`. -/
def twoTokStudent : HubModel twoTokSpec := ⟨twoTokStudentNet, rfl, by decide⟩

/-- Single-layer rank-2 `Delta` spec for cross-student hardware receipt rejection tests. -/
def twoTokRank2Spec : HubSpec :=
  ⟨1, 1, 2, 0, [.delta 2 1 1 1], [], false, 2, [], 0, 1, true⟩

/-- Concrete rank-2 `Delta` stage for cross-student regression tests. -/
def twoTokRank2Delta : Delta 1 2 := ⟨fun _ => 1, fun _ => 1, fun _ => 1, 1, 1, 1⟩

/-- Concrete rank-2 student network for cross-student regression tests. -/
def twoTokRank2Net : Net 1 2 1 :=
  ⟨Matrix.of (fun _ _ => 0), ![Stage.delta 2 twoTokRank2Delta],
    Matrix.of (fun i _ => ![(1:ℝ), -1] i), 0, 1, true⟩

/-- Certified `HubModel twoTokRank2Spec` packaging `twoTokRank2Net`. -/
def twoTokRank2Student : HubModel twoTokRank2Spec := ⟨twoTokRank2Net, rfl, by decide⟩

/-- Two-token prompt alternating token `0` and token `1`. -/
def twoTokPrompt : Context 2 := fun t => if t = 0 then ⟨0, by decide⟩ else ⟨1, by decide⟩

/-- Unit-weight sample over `twoTokPrompt`. -/
def twoTokData : Sample 2 0 := ⟨fun _ => twoTokPrompt, fun _ => 1, fun _ => zero_le_one, by simp⟩

theorem workloadMismatchRejected (p1 p2 : DeploymentPolicy) (h : HardwareProfile)
    (v1 : Valid p1 h) (v2 : Valid p2 h)
    (hd1 : p1.kvDimPerBank = 2) (hd2 : p2.kvDimPerBank = 2)
    (ht1 : p1.seqLen = 1) (ht2 : p2.seqLen = 2)
    (heps1 : p1.klCeiling = 0) (heps2 : p2.klCeiling = 0)
    (hmem1 : (deriveLedger twoTokSpec p1 h).inferenceMemBytes ≤ min p1.memBudgetBytes h.vramBytes)
    (oracle1 : HardwareOracle ⟨p1, h, twoTokTeacher, twoTokData, by decide⟩)
    (oracle2 : HardwareOracle ⟨p2, h, twoTokTeacher, twoTokData, by decide⟩)
    (m1 : HardwareMeasurement ⟨p1, h, twoTokTeacher, twoTokData, by decide⟩ oracle1
      twoTokSpec (.executable rfl rfl rfl twoTokStudent))
    (hlat1 : m1.measuredNs ≤ p1.latencyCeilingNs)
    (timing2 : LatencyEvidence ⟨p2, h, twoTokTeacher, twoTokData, by decide⟩ oracle2
      twoTokSpec (.executable rfl rfl rfl twoTokStudent)) :
    let req1 : EvalRequest 1 2 1 0 := ⟨p1, h, twoTokTeacher, twoTokData, by decide⟩
    let req2 : EvalRequest 1 2 1 0 := ⟨p2, h, twoTokTeacher, twoTokData, by decide⟩
    let c1 := certifiedCandidate req1 oracle1 twoTokSpec rfl rfl rfl twoTokStudent ⟨hd1, rfl⟩ (.measured m1)
    let c2 := certifiedCandidate req2 oracle2 twoTokSpec rfl rfl rfl twoTokStudent ⟨hd2, rfl⟩ timing2
    c1.loss = 0 ∧ Eligible req1 oracle1 c1 ∧ Guarantee req1 oracle1 c1 ∧
    0 < c2.loss ∧ ¬ Eligible req2 oracle2 c2 := by
  intro req1 req2 c1 c2
  have ht0 : evalHidden twoTokTeacher twoTokPrompt 1 0 0 = 0 := by
    norm_num [evalHidden, twoTokTeacher, twoTokPrompt, step, deltaMap, prior, write, tinyD,
      deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have hs0 : evalHidden twoTokStudentNet twoTokPrompt 1 0 0 = 0 := by
    norm_num [evalHidden, twoTokStudentNet, twoTokPrompt, step, deltaMap, prior, write, tinyD,
      deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have ht1' : evalHidden twoTokTeacher twoTokPrompt 1 1 0 = 0 := by
    norm_num [evalHidden, twoTokTeacher, twoTokPrompt, step, deltaMap, prior, write, tinyD,
      deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have hs1' : evalHidden twoTokStudentNet twoTokPrompt 1 1 0 = 2 := by
    norm_num [evalHidden, twoTokStudentNet, twoTokPrompt, step, deltaMap, prior, write, tinyD,
      deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have hlt0 : evalLogits twoTokTeacher twoTokPrompt 0 = 0 := by
    let x := evalHidden twoTokTeacher twoTokPrompt 1 0
    have hx : x 0 = 0 := ht0
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + 0 = 0
    funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx]
  have hls0 : evalLogits twoTokStudentNet twoTokPrompt 0 = 0 := by
    let x := evalHidden twoTokStudentNet twoTokPrompt 1 0
    have hx : x 0 = 0 := hs0
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + 0 = 0
    funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx]
  have hlt1 : evalLogits twoTokTeacher twoTokPrompt 1 = 0 := by
    let x := evalHidden twoTokTeacher twoTokPrompt 1 1
    have hx : x 0 = 0 := ht1'
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + 0 = 0
    funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx]
  have hls1 : evalLogits twoTokStudentNet twoTokPrompt 1 = noise 2 := by
    let x := evalHidden twoTokStudentNet twoTokPrompt 1 1
    have hx : x 0 = 2 := hs1'
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + 0 = noise 2
    funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx, noise]
  have hloss1 : c1.loss = 0 := by
    change loss twoTokTeacher twoTokStudentNet (p1.seqLen - 1) twoTokData = 0
    rw [ht1]
    simp only [loss, twoTokData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero,
      one_mul, Nat.sub_self, hlt0, hls0]
    exact (zeroKLIffShift (by decide : 0 < 2) 0 0).mpr (shiftEquivalence.refl _)
  have hup1 : upper twoTokTeacher twoTokStudentNet 0 twoTokData ≤ 0 := by
    have he0 : err twoTokTeacher twoTokStudentNet twoTokPrompt 0 1 = 0 := by
      funext i; fin_cases i
      change evalHidden twoTokStudentNet twoTokPrompt 1 0 0 -
        evalHidden twoTokTeacher twoTokPrompt 1 0 0 = 0
      linarith
    have ho0 : outputDefect twoTokTeacher twoTokStudentNet twoTokPrompt 0 = 0 := by
      unfold outputDefect
      rw [show twoTokStudentNet.head = twoTokTeacher.head from rfl,
        show twoTokStudentNet.bias = twoTokTeacher.bias from rfl,
        sub_self, sub_self, AddMonoidHom.zero_apply, add_zero]
    have htot0 : total twoTokTeacher twoTokStudentNet twoTokPrompt 0 = 0 := by
      unfold total; rw [he0, map_zero, ho0, add_zero]
    unfold upper
    apply le_trans (min_le_left _ _)
    simp only [twoTokData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul]
    apply le_trans (min_le_left _ _)
    rw [htot0]
    simp [softmaxVar, softmaxMean]
  have helig1 : Eligible req1 oracle1 c1 := by
    refine ⟨v1, show ready twoTokSpec = true by decide,
      ⟨?_, hmem1, m1.physicallyConsistent.trans hlat1⟩,
      ⟨m1.measuredNs, p1.latencyCeilingNs, measured_hw⟩, rfl, hlat1⟩
    change upper twoTokTeacher twoTokStudentNet (p1.seqLen - 1) twoTokData ≤ p1.klCeiling
    rw [ht1, heps1]
    exact hup1
  have hloss2 : 0 < c2.loss := by
    change 0 < loss twoTokTeacher twoTokStudentNet (p2.seqLen - 1) twoTokData
    rw [ht2]
    simp only [loss, twoTokData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero,
      one_mul, show 2 - 1 = 1 by decide, hlt1, hls1]
    have hv : 0 < softmaxVar 0 (noise 2) := by
      norm_num [softmaxVar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]
    have hpos := (EX11 (by decide : 0 < 2) 0 (noise 2) hv).2.2.2.2.2.1
    rwa [zero_add] at hpos
  have hnot2 : ¬ Eligible req2 oracle2 c2 := by
    intro hel
    have hg := (DL11 req2 oracle2 v2 c2 hel).2.2.1
    linarith
  exact ⟨hloss1, helig1, DL11 req1 oracle1 v1 c1 helig1, hloss2, hnot2⟩

/-- Fixed-length F01 regression: under a common `EvalRequest` at `seqLen = 2, klCeiling = 0`,
    neither teacher substitution nor sample substitution is representable in `Candidate req oracle`,
    so the bad rank-1 student is rejected while the honest rank-2 alternative is uniquely selected
    by `DL12` for every strictly positive price vector. -/
theorem fixedLengthSubstitutionBlocked (p2 : DeploymentPolicy) (h : HardwareProfile)
    (v2 : Valid p2 h) (hd2 : p2.kvDimPerBank = 2) (ht2 : p2.seqLen = 2) (heps2 : p2.klCeiling = 0)
    (hmem2 : (deriveLedger twoTokRank2Spec p2 h).inferenceMemBytes ≤ min p2.memBudgetBytes h.vramBytes)
    (oracle : HardwareOracle ⟨p2, h, twoTokTeacher, twoTokData, by decide⟩)
    (timing0 : LatencyEvidence ⟨p2, h, twoTokTeacher, twoTokData, by decide⟩ oracle
      twoTokSpec (.executable rfl rfl rfl twoTokStudent))
    (m1 : HardwareMeasurement ⟨p2, h, twoTokTeacher, twoTokData, by decide⟩ oracle
      twoTokRank2Spec (.executable rfl rfl rfl twoTokRank2Student))
    (hlat1 : m1.measuredNs ≤ p2.latencyCeilingNs)
    (w : Objective) (hw : ∀ j, 0 < w j) :
    let req : EvalRequest 1 2 1 0 := ⟨p2, h, twoTokTeacher, twoTokData, by decide⟩
    let c0 := certifiedCandidate req oracle twoTokSpec rfl rfl rfl twoTokStudent ⟨hd2, rfl⟩ timing0
    let c1 := certifiedCandidate req oracle twoTokRank2Spec rfl rfl rfl twoTokRank2Student ⟨hd2, rfl⟩ (.measured m1)
    let pool : Fin 2 → Candidate req oracle := ![c0, c1]
    0 < c0.loss ∧ ¬ Eligible req oracle c0 ∧
    c1.loss = 0 ∧ Eligible req oracle c1 ∧
    feasible req oracle pool = {1} ∧
    (∀ i ∈ feasible req oracle pool, i = 1) ∧
    (Guarantee req oracle c1 ∧ Balances twoTokRank2Spec p2 h ∧
      ParetoOptimal (ConstrainedFeasibleSet req oracle pool) (obj p2 h twoTokRank2Spec 0)) := by
  intro req c0 c1 pool
  have ht1' : evalHidden twoTokTeacher twoTokPrompt 1 1 0 = 0 := by
    norm_num [evalHidden, twoTokTeacher, twoTokPrompt, step, deltaMap, prior, write, tinyD,
      deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have hs0' : evalHidden twoTokStudentNet twoTokPrompt 1 1 0 = 2 := by
    norm_num [evalHidden, twoTokStudentNet, twoTokPrompt, step, deltaMap, prior, write, tinyD,
      deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have hs1' : evalHidden twoTokRank2Net twoTokPrompt 1 1 0 = 0 := by
    norm_num [evalHidden, twoTokRank2Net, twoTokPrompt, step, deltaMap, prior, write,
      twoTokRank2Delta, deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one,
      List.finRange]
  have hlt1 : evalLogits twoTokTeacher twoTokPrompt 1 = 0 := by
    let x := evalHidden twoTokTeacher twoTokPrompt 1 1
    have hx : x 0 = 0 := ht1'
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + 0 = 0
    funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx]
  have hls0 : evalLogits twoTokStudentNet twoTokPrompt 1 = noise 2 := by
    let x := evalHidden twoTokStudentNet twoTokPrompt 1 1
    have hx : x 0 = 2 := hs0'
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + 0 = noise 2
    funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx, noise]
  have hls1 : evalLogits twoTokRank2Net twoTokPrompt 1 = 0 := by
    let x := evalHidden twoTokRank2Net twoTokPrompt 1 1
    have hx : x 0 = 0 := hs1'
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + 0 = 0
    funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx]
  have hloss0 : 0 < c0.loss := by
    change 0 < loss twoTokTeacher twoTokStudentNet (p2.seqLen - 1) twoTokData
    rw [ht2]
    simp only [loss, twoTokData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero,
      one_mul, show 2 - 1 = 1 by decide, hlt1, hls0]
    have hv : 0 < softmaxVar 0 (noise 2) := by
      norm_num [softmaxVar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]
    have hpos := (EX11 (by decide : 0 < 2) 0 (noise 2) hv).2.2.2.2.2.1
    rwa [zero_add] at hpos
  have hnot0 : ¬ Eligible req oracle c0 := by
    intro hel
    have hg := (DL11 req oracle v2 c0 hel).2.2.1
    linarith
  have hloss1 : c1.loss = 0 := by
    change loss twoTokTeacher twoTokRank2Net (p2.seqLen - 1) twoTokData = 0
    rw [ht2]
    simp only [loss, twoTokData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero,
      one_mul, show 2 - 1 = 1 by decide, hlt1, hls1]
    exact (zeroKLIffShift (by decide : 0 < 2) 0 0).mpr (shiftEquivalence.refl _)
  have hup1 : upper twoTokTeacher twoTokRank2Net 1 twoTokData ≤ 0 := by
    have he1 : err twoTokTeacher twoTokRank2Net twoTokPrompt 1 1 = 0 := by
      funext i; fin_cases i
      change evalHidden twoTokRank2Net twoTokPrompt 1 1 0 -
        evalHidden twoTokTeacher twoTokPrompt 1 1 0 = 0
      linarith
    have ho1 : outputDefect twoTokTeacher twoTokRank2Net twoTokPrompt 1 = 0 := by
      unfold outputDefect
      rw [show twoTokRank2Net.head = twoTokTeacher.head from rfl,
        show twoTokRank2Net.bias = twoTokTeacher.bias from rfl,
        sub_self, sub_self, AddMonoidHom.zero_apply, add_zero]
    have htot1 : total twoTokTeacher twoTokRank2Net twoTokPrompt 1 = 0 := by
      unfold total; rw [he1, map_zero, ho1, add_zero]
    unfold upper
    apply le_trans (min_le_left _ _)
    simp only [twoTokData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul]
    apply le_trans (min_le_left _ _)
    rw [htot1]
    simp [softmaxVar, softmaxMean]
  have helig1 : Eligible req oracle c1 := by
    refine ⟨v2, show ready twoTokRank2Spec = true by decide,
      ⟨?_, hmem2, m1.physicallyConsistent.trans hlat1⟩,
      ⟨m1.measuredNs, p2.latencyCeilingNs, measured_hw⟩, rfl, hlat1⟩
    change upper twoTokTeacher twoTokRank2Net (p2.seqLen - 1) twoTokData ≤ p2.klCeiling
    rw [ht2, heps2]
    exact hup1
  have hfeas : feasible req oracle pool = {1} := by
    ext i
    simp only [feasible, mem_filter, mem_univ, true_and, mem_singleton]
    fin_cases i
    · change Eligible req oracle c0 ↔ (0 : Fin 2) = 1
      exact ⟨fun h0 => (hnot0 h0).elim, fun h0 => by cases h0⟩
    · change Eligible req oracle c1 ↔ (1 : Fin 2) = 1
      exact ⟨fun _ => rfl, fun _ => helig1⟩
  have hne : (feasible req oracle pool).Nonempty := by rw [hfeas]; exact singleton_nonempty 1
  obtain ⟨i, hi, hg, hb, _, hpo⟩ := DL12 req oracle pool v2 hne w hw
  have hi1 : i = 1 := by rw [hfeas, mem_singleton] at hi; exact hi
  subst hi1
  refine ⟨hloss0, hnot0, hloss1, helig1, hfeas, fun j hj => by rw [hfeas, mem_singleton] at hj; exact hj,
    hg, hb, ?_⟩
  rw [← hloss1]
  exact hpo

/-- F02 regression (part 1): analytical-only / unavailable timing and unattested environments
    cannot manufacture `measured_hw` provenance or pass deployment eligibility. -/
theorem timingEvidenceSoundness {d v L n : ℕ} (req : EvalRequest d v L n)
    (oracle : HardwareOracle req) (H : HubSpec) (q : QualityEvidence req H) :
    (0 < (deriveLedger H req.policy req.hardware).rooflineNs →
      ∀ m : HardwareMeasurement req oracle H q.execId, 0 < m.measuredNs) ∧
    (report req oracle ⟨H, q, .analyticalOnly⟩).latencyTag = analytical_estimate ∧
    (report req oracle ⟨H, q, .analyticalOnly⟩).latencyTag ≠ measured_hw ∧
    ¬ Eligible req oracle ⟨H, q, .analyticalOnly⟩ ∧
    (report req oracle ⟨H, q, .unavailable⟩).latencyTag = unavailable ∧
    ¬ Eligible req oracle ⟨H, q, .unavailable⟩ ∧
    IsEmpty (HardwareMeasurement req (noHardwareOracle req) H q.execId) ∧
    (∀ c : Candidate req (noHardwareOracle req),
      ¬ Eligible req (noHardwareOracle req) c ∧
      (report req (noHardwareOracle req) c).latencyTag ≠ measured_hw) := by
  refine ⟨fun hr m => lt_of_lt_of_le hr m.physicallyConsistent,
    rfl, by simp [report], ?_, rfl, ?_, ⟨fun m => m.externalAttestation⟩, ?_⟩
  · rintro ⟨_, _, _, _, hc, _⟩
    simp [report] at hc
  · rintro ⟨_, _, _, _, hc, _⟩
    simp [report] at hc
  · intro c
    cases hl : c.latency with
    | measured m => exact m.externalAttestation.elim
    | analyticalOnly =>
      refine ⟨?_, by simp [report, hl]⟩
      rintro ⟨_, _, _, _, hc, _⟩
      simp [report, hl] at hc
    | unavailable =>
      refine ⟨?_, by simp [report, hl]⟩
      rintro ⟨_, _, _, _, hc, _⟩
      simp [report, hl] at hc

/-- F02 regression (part 2): a hardware measurement attested exclusively for student `S₁`
    cannot be reused to certify a distinct student `S₂` on the exact same `HubSpec` and `EvalRequest`. -/
theorem crossStudentMeasurementRejected (p : DeploymentPolicy) (h : HardwareProfile)
    (hd : p.kvDimPerBank = 2) :
    let req : EvalRequest 1 2 3 0 := ⟨p, h, tiny 1 0, tinyData, by decide⟩
    let id1 : ExecutionIdentity req tinySpec := .executable rfl rfl rfl (tinyModel 1 0)
    let id2 : ExecutionIdentity req tinySpec := .executable rfl rfl rfl (tinyModel (17/16) 0)
    let oracle : HardwareOracle req :=
      ⟨fun H id ns s tag => H = tinySpec ∧ HEq id id1 ∧
        (deriveLedger tinySpec p h).rooflineNs ≤ ns ∧ 0 < s ∧ tag = "NVIDIA_L4"⟩
    Nonempty (HardwareMeasurement req oracle tinySpec id1) ∧
    IsEmpty (HardwareMeasurement req oracle tinySpec id2) ∧
    ∀ t2 : LatencyEvidence req oracle tinySpec id2,
      ¬ Eligible req oracle (certifiedCandidate req oracle tinySpec rfl rfl rfl
        (tinyModel (17/16) 0) ⟨hd, rfl⟩ t2) := by
  intro req id1 id2 oracle
  have hne : id2 ≠ id1 := by
    intro heq
    dsimp only [id1, id2] at heq
    injection heq with hmod
    have hnet : tiny (17/16) 0 = tiny 1 0 := congrArg HubModel.net hmod
    have hval := congrArg (fun M : Net 1 2 3 => evalHidden M prompt 3 0 0) hnet
    rw [tinyStep, tinyStep] at hval
    norm_num at hval
  have hempty : IsEmpty (HardwareMeasurement req oracle tinySpec id2) := by
    refine ⟨fun m => ?_⟩
    exact hne (eq_of_heq m.externalAttestation.2.1)
  refine ⟨⟨⟨(deriveLedger tinySpec p h).rooflineNs, 1, by decide, le_rfl, "NVIDIA_L4",
      by decide, ⟨rfl, HEq.rfl, le_rfl, by decide, rfl⟩⟩⟩, hempty, ?_⟩
  intro t2
  cases t2 with
  | measured m => exact (hempty.false m).elim
  | analyticalOnly =>
    rintro ⟨_, _, _, _, hc, _⟩
    simp [report, certifiedCandidate] at hc
  | unavailable =>
    rintro ⟨_, _, _, _, hc, _⟩
    simp [report, certifiedCandidate] at hc

end

end Chord.V80.ExecutableHub
