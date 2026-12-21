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
  /-- Whether speculative MTP draft heads are executed on every processed token. -/
  enableDraft : Bool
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
  /-- Positive parameter storage. -/
  wt : 0 < p.weightBytes
  /-- Positive state storage. -/
  st : 0 < p.stateBytesPerElem
  /-- Positive cache precision. -/
  kv : 0 < p.kvBytesPerElem
  /-- Nonempty batch. -/
  batch : 0 < p.batchSize
  /-- Positive sequence length. -/
  len : 0 < p.seqLen
  /-- Positive bank width. -/
  dim : 0 < p.kvDimPerBank
  /-- Paired keys and values. -/
  evenDim : 2 ∣ p.kvDimPerBank
  /-- Standard tree layout. -/
  groups : p.dyadicNodeGroups = 10
  /-- Positive unit price. -/
  price : 0 < p.groupPrice
  /-- Nonnegative loss ceiling. -/
  eps : 0 ≤ p.klCeiling
  /-- Positive effective compute. -/
  flops : 0 < h.peakFlopsPerSec * h.computeEffPct
  /-- Positive effective bandwidth. -/
  bw : 0 < h.hbmBytesPerSec * h.bwEffPct
  /-- Efficiencies do not exceed one hundred percent. -/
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
/-- Resident storage parameters for external table injection projections `∑ H.d * t.width`. -/
def tableProjParams (H : HubSpec) : ℕ :=
  tally (fun t : Table => H.d * t.width) H.tables
/-- Resident scalar parameters (`p` step sizes `beta` plus `decay`) per DeltaProduct head. -/
def deltaScalarParams (H : HubSpec) : ℕ :=
  tally (fun x : Op => match x with | .delta p n _ _ => n * (p + 1) | _ => 0) H.ops
/-- Resident terminal output bias vector length `H.vocab`. -/
def biasParams (H : HubSpec) : ℕ := H.vocab
/-- Resident storage parameters for `H.draft` speculative projection heads (`H.draft * H.d * H.d`). -/
def draftParams (H : HubSpec) : ℕ :=
  H.draft * H.d * H.d
/-- Resident storage parameters for multi-rail mixing links (`0` when `H.rails ≤ 1`). -/
def railParams (H : HubSpec) : ℕ :=
  if 1 < H.rails then H.ops.length * (H.rails * H.rails + 2 * H.rails) else 0
/-- Per-token arithmetic operations for multi-rail mixing links (`0` when `H.rails ≤ 1`). -/
def railOps (H : HubSpec) : ℕ :=
  if 1 < H.rails then 2 * H.ops.length * H.d * (H.rails * H.rails + 2 * H.rails) else 0
/-- Active parameters read per token by speculative draft projections and readouts when enabled. -/
def draftActiveParams (H : HubSpec) (p : DeploymentPolicy) : ℕ :=
  if p.enableDraft then draftParams H + H.draft * lexiconParams H else 0
/-- Per-token arithmetic operations for enabled speculative draft projections, readouts, bias, and softmax. -/
def draftTokenOps (H : HubSpec) (p : DeploymentPolicy) : ℕ :=
  if p.enableDraft then H.draft * (2 * (H.d * H.d + lexiconParams H) + 5 * H.vocab) else 0
/-- Total non-lexicon backbone parameter count covering core, KV bank, draft, multi-rail,
external-table injection projection, Delta scalar, and terminal bias parameters. -/
def backboneParams (H : HubSpec) (p : DeploymentPolicy) : ℕ :=
  coreParams H + (nt H + H.banks) * H.d * p.kvDimPerBank + draftParams H + railParams H +
    tableProjParams H + deltaScalarParams H + biasParams H
/-- Total trainable parameters charging `1×` lexicon when `H.tied = true` and `2×` when untied. -/
def trainableParams (H : HubSpec) (p : DeploymentPolicy) : ℕ :=
  backboneParams H p + (if H.tied then 1 else 2) * lexiconParams H
/-- Active external-table row parameters read per decode step across batch `p.batchSize`
(`0` when offloaded to external IO; `∑ min t.rows p.batchSize * t.width` when VRAM-resident). -/
def residentTableReadParams (H : HubSpec) (p : DeploymentPolicy) : ℕ :=
  if p.offloadExternalTables then 0
  else tally (fun t : Table => min t.rows p.batchSize * t.width) H.tables
/-- Active independent input-embedding parameters read per decode step when untied (`0` when tied). -/
def untiedEmbedReadParams (H : HubSpec) (p : DeploymentPolicy) : ℕ :=
  if H.tied then 0
  else if H.tails.isEmpty then min H.vocab p.batchSize * H.d else lexiconParams H
/-- Active parameters touched per decode step across batch `p.batchSize` (charging output lexicon,
untied input embeddings, projections, batch-wide MoE expert union `min b.experts (p.batchSize * b.live)`,
multi-rail links, table projections, VRAM-resident table row reads, Delta scalars, terminal bias,
and enabled draft heads). -/
def activeParams (H : HubSpec) (p : DeploymentPolicy) :=
  let ff := tally (fun x : Op => match x with
    | .delta .. => 0
    | .readKV _ => 0
    | .feature b =>
      (if b.experts = 1 then 0 else H.d * b.experts) +
      (if b.square then 2 else 3) * b.width *
        (min b.experts (p.batchSize * b.live) * b.latent + b.shared * H.d)) H.ops
  lexiconParams H + untiedEmbedReadParams H p + projections H p + ff + railParams H +
    tableProjParams H + residentTableReadParams H p + deltaScalarParams H + biasParams H +
    draftActiveParams H p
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
/-- Worst-case per-token arithmetic operations to reconstruct a factorized input embedding row. -/
def inputLexOps (H : HubSpec) : ℕ := 2 * H.d * H.tails.foldr (fun z m => max z.2 m) 0
/-- Per-token terminal softmax probability normalization ops (`4 * H.vocab`; with `2 * lex + bias`, covers full shifted softmax). -/
def softmaxOps (H : HubSpec) : ℕ := 4 * H.vocab
/-- Per-token auxiliary feature-stage arithmetic covering elementwise activations (Clamped-ReLU²
/ SwiGLU), routed-expert weighting and summation, shared-expert accumulation, and MoE routing. -/
def featureAuxOps (H : HubSpec) : ℕ :=
  tally (fun x : Op => match x with
    | .delta .. | .readKV _ => 0
    | .feature b => 5 * (b.live + b.shared) * b.width +
        2 * b.live * b.latent + b.shared * H.d + (if b.experts = 1 then 0 else 4 * b.experts)) H.ops
/-- Base fixed, factorized-input, feature-aux, projection, rail, table, Delta-scalar, bias, softmax, and draft ops/token. -/
def baseOps (H : HubSpec) (p : DeploymentPolicy) :=
  fixedOps H + inputLexOps H + featureAuxOps H + 2 * projections H p + railOps H +
    2 * tableProjParams H + deltaScalarParams H + biasParams H + softmaxOps H + draftTokenOps H p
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
  let R := U * (fullReads H * T + treeReads H * cost T +
    treeBanks H * max 16 (2 * p.dyadicNodeGroups) * closes T)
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
/-- Exact parameter and operation counts of the seven ablation cases. -/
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
/-- Untying adds one complete lexicon to storage and training. -/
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
    rw [hu]; simp only [Bool.false_eq_true, ↓reduceIte]; ring
  intro x y l
  refine ⟨e, ?_, ?_, ?_⟩ <;> simp only [x, y, l, deriveLedger, e, optRate, tableParams, ablateTiedVocab] <;> ring_nf
/-- The integer roofline is equivalent to both throughput inequalities. -/
theorem DL03 (v : Valid p h) (ops bytes ns : ℕ) :
    floorNs h ops bytes ≤ ns ↔
    10^11 * ops ≤ ns * (h.peakFlopsPerSec * h.computeEffPct) ∧
    10^11 * bytes ≤ ns * (h.hbmBytesPerSec * h.bwEffPct) := by
  unfold floorNs ceilNs
  rw [max_le_iff, Nat.div_le_iff_le_mul v.flops, Nat.div_le_iff_le_mul v.bw]
  have := v.flops; have := v.bw; omega
/-- Construct a Module #38 `ParetoHub.Meter` derived directly from `(H, p, h)`. -/
def deriveMeter : Meter :=
  let U := p.batchSize * rowBytes p
  let n := U * p.dyadicNodeGroups
  let uniform := treeBanks H = H.banks
  ⟨inputLexOps H + featureAuxOps H + 2 * projections H p + railOps H + 2 * tableProjParams H +
      deltaScalarParams H + biasParams H + softmaxOps H + draftTokenOps H p, p.groupPrice - 1, p.buildCharge, U,
    if uniform then n else 0,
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
/-- The derived meter satisfies resource bounds (with mode-consistent draft acceptance bounds)
and exact ledger balances. -/
theorem DL04 (v : Valid p h) (ok : ready H = true) (b acc : ℕ → ℝ)
    (hb : ∀ i < H.draft, 0 ≤ b i) (hl : ∀ i < H.draft, b i ≤ acc i)
    (hu : ∀ i < H.draft, acc i ≤ 1)
    (_hmode : p.enableDraft = false → ∀ i < H.draft, acc i = 0) :
    ResourceBounds H (deriveMeter H p h) (p.seqLen - 1) p.batchSize acc b ∧
    Balances H p h := by
  refine ⟨resourceEnvelope _ _ _ _ acc b ok v.batch hb hl hu, ?_⟩
  have e := Nat.sub_add_cancel (show 1 ≤ p.groupPrice from v.price)
  have s : nt H = fullReads H + treeReads H := (Nat.add_sub_of_le (full_le H)).symm
  unfold Balances
  refine ⟨by simp only [deriveMeter, deriveLedger, e, baseOps, s]; ring,
    by simp only [deriveMeter, deriveLedger, e, baseOps, s]; ring,
    by simp only [deriveMeter, deriveLedger, memory, slotCount]; by_cases hb : treeBanks H = H.banks <;> simp only [hb, ↓reduceIte] <;> ring,
    by simp only [legacyTrain, deriveMeter, deriveLedger, optRate, atgStateBytes, adamStateBytes]; split_ifs <;> ring⟩
private theorem step_lt (ht : 4096 ≤ p.seqLen) (hk : p.buildCharge = 24) :
    stepCost p < p.seqLen ∧ cost p.seqLen + 30 * closes p.seqLen < p.seqLen := by
  have large : ∀ j : ℕ, 12 ≤ j → 275 + 60 * (j + 1) < 2^j := fun j hj => by
    induction j, hj using Nat.le_induction with
    | base => norm_num
    | succ j _ ih => rw [pow_succ]; omega
  have hj : 12 ≤ Nat.log 2 p.seqLen :=
    (Nat.log_pow (by decide : 1 < 2) 12).symm.le.trans (Nat.log_mono_right ht)
  have h₁ := (large _ hj).trans_le (Nat.pow_log_le_self 2 (by omega : p.seqLen ≠ 0))
  have h₂ := Nat.log_mono_right (b := 2) (show p.seqLen / 16 ≤ p.seqLen by omega)
  have h₃ := decodeWith_bound 30 (show p.seqLen - 1 < p.seqLen by omega)
  rw [Nat.sub_add_cancel (by omega : 1 ≤ p.seqLen)] at h₃
  unfold stepCost closes; rw [hk]; unfold depth at *; omega
private theorem tally_ablateDenseAttn (H : HubSpec) (f : Bank → ℕ) :
    tally (fun x : Op => match x with | .delta .. => 0 | .readKV _ => 0 | .feature b => f b)
      (ablateDenseAttn H).ops =
    tally (fun x : Op => match x with | .delta .. => 0 | .readKV _ => 0 | .feature b => f b) H.ops := by
  unfold ablateDenseAttn; simp only [tally]
  induction H.ops with | nil => rfl | cons x xs ih => cases x <;> simp [ih]
/-- Long-context arithmetic and traffic savings trade off against tree storage. -/
theorem DL05 (v : Valid p h) (ht : 4096 ≤ p.seqLen) (hk : p.buildCharge = 24) :
    let x := deriveLedger C p h
    let y := deriveLedger A p h
    x.prefillOps < y.prefillOps ∧ x.decodeOps < y.decodeOps ∧
    x.decodeKVReadBytes < y.decodeKVReadBytes ∧ x.decodeTrafficBytes < y.decodeTrafficBytes ∧
    y.kvCacheBytes < x.kvCacheBytes := by
  have f : baseOps A p = baseOps C p := by
    unfold baseOps projections railOps draftTokenOps
    rw [show fixedOps A = fixedOps C by decide, show inputLexOps A = inputLexOps C by decide,
      show featureAuxOps A = featureAuxOps C by decide, show projectionBase A = projectionBase C by decide,
      show nt A = nt C by decide, show A.ops.length = C.ops.length by decide,
      show tableProjParams A = tableProjParams C by decide,
      show deltaScalarParams A = deltaScalarParams C by decide,
      show lexiconParams A = lexiconParams C by decide]; rfl
  have act : activeParams A p = activeParams C p := by
    have e : projections A p = projections C p := by
      unfold projections; rw [show projectionBase A = projectionBase C by decide, show nt A = nt C by decide]; rfl
    have ed : draftActiveParams A p = draftActiveParams C p := by
      unfold draftActiveParams; rw [show draftParams A = draftParams C by decide, show lexiconParams A = lexiconParams C by decide]; rfl
    unfold activeParams
    rw [e, show untiedEmbedReadParams A p = untiedEmbedReadParams C p by
        unfold untiedEmbedReadParams; rw [show lexiconParams A = lexiconParams C by decide]; rfl,
      show railParams A = railParams C by decide, show tableProjParams A = tableProjParams C by decide,
      show residentTableReadParams A p = residentTableReadParams C p from rfl,
      show deltaScalarParams A = deltaScalarParams C by decide, ed, show lexiconParams A = lexiconParams C by decide]
    let ff (b : Bank) : ℕ :=
      (if b.experts = 1 then 0 else C.d * b.experts) + (if b.square then 2 else 3) * b.width *
        (min b.experts (p.batchSize * b.live) * b.latent + b.shared * C.d)
    have hff : tally (fun x : Op => match x with | .delta .. => 0 | .readKV _ => 0 | .feature b => ff b) A.ops =
        tally (fun x : Op => match x with | .delta .. => 0 | .readKV _ => 0 | .feature b => ff b) C.ops :=
      tally_ablateDenseAttn C ff
    rw [show A.d = C.d from rfl]; exact congrArg (fun t => lexiconParams C + untiedEmbedReadParams C p +
      projections C p + t + railParams C + tableProjParams C + residentTableReadParams C p +
      deltaScalarParams C + biasParams C + draftActiveParams C p) hff
  obtain ⟨hc, htr30⟩ := step_lt p ht hk
  have hp := (chargedWith_crossover p.buildCharge p.seqLen (by omega) ht).2.2
  have hu := Nat.mul_pos v.batch (Nat.mul_pos v.dim v.kv)
  have hs : 0 < slotCount p.seqLen := by unfold slotCount depth; rw [slots]; omega
  intro x y
  simp only [x,y,deriveLedger,act,f,show fullReads C = 0 by decide,show treeReads C = 12 by decide,
    show fullReads A = 12 by decide,show treeReads A = 0 by decide,
    show treeBanks A = 0 by decide,show treeBanks C = 12 by decide,
    show state A = state C by decide, show A.banks = C.banks by rfl, v.groups,
    show max 16 (2 * 10) = 20 by decide, zero_mul, zero_add, add_zero]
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
/-- Sparse activation saves work, and O6 reduces training memory. -/
theorem DL06 (v : Valid p h) :
    let x := deriveLedger C p h; let y := deriveLedger F p h
    x.prefillOps < y.prefillOps ∧ x.decodeOps < y.decodeOps ∧
    y.trainableParams + 298844160 = x.trainableParams ∧ x.trainMemBytes < (deriveLedger O p h).trainMemBytes := by
  have hf : baseOps C p < baseOps F p := by
    have e : projections F p = projections C p := by unfold projections; rw [show projectionBase F = projectionBase C by decide, show nt F = nt C by decide]; rfl
    have ed : draftTokenOps F p = draftTokenOps C p := by unfold draftTokenOps; rw [show lexiconParams F = lexiconParams C by decide]; rfl
    unfold baseOps; rw [e, show inputLexOps F = inputLexOps C by decide,
      show railOps F = railOps C by decide, show tableProjParams F = tableProjParams C by decide,
      show deltaScalarParams F = deltaScalarParams C by decide, show biasParams F = biasParams C by decide,
      show softmaxOps F = softmaxOps C from rfl, ed]
    have hfix : fixedOps C + featureAuxOps C < fixedOps F + featureAuxOps F := by decide
    omega
  have hn : trainableParams F p + 298844160 = trainableParams C p := by
    unfold trainableParams backboneParams
    rw [show coreParams C = coreParams F + 298844160 by decide, show nt F = nt C by decide, show draftParams F = draftParams C by decide,
      show railParams F = railParams C by decide, show tableProjParams F = tableProjParams C by decide,
      show deltaScalarParams F = deltaScalarParams C by decide, show biasParams F = biasParams C by decide]
    change coreParams F + (nt C + C.banks) * C.d * p.kvDimPerBank + draftParams C + railParams C + tableProjParams C +
        deltaScalarParams C + biasParams C + 2 * lexiconParams C + 298844160 =
      coreParams F + 298844160 + (nt C + C.banks) * C.d * p.kvDimPerBank + draftParams C + railParams C +
        tableProjParams C + deltaScalarParams C + biasParams C + 2 * lexiconParams C; ring
  have hN : 0 < trainableParams C p := by omega
  intro x y
  refine ⟨Nat.mul_lt_mul_of_pos_left (Nat.add_lt_add_right (Nat.mul_lt_mul_of_pos_left hf v.len) _) v.batch,
    Nat.mul_lt_mul_of_pos_left (Nat.add_lt_add_right hf _) v.batch, hn, ?_⟩
  change _ + 4 * trainableParams C p + 4 * p.batchSize * C.chunk <
    _ + (if p.adamMaster then 12 else 8) * trainableParams C p + 4 * p.batchSize * C.chunk
  exact Nat.add_lt_add_right (Nat.add_lt_add_left (Nat.mul_lt_mul_of_pos_right (by split <;> decide) hN) _) _
/-- Tie embeddings of `H` and reinvest `u` extra rank dimensions into the first tail tier. -/
def invest (H : HubSpec) (u : ℕ) : HubSpec :=
  { H with tied := true, tails := match H.tails with
    | [] => []
    | (n,r) :: xs => (n,r+u) :: xs }
/-- Characterize the feasible and exact break-even ranks after tying. -/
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
    simp only [lexiconParams, invest, ht, List.headD, tally, List.foldr, a]; ring
  have et : trainableParams (invest H u) p + lexiconParams H = trainableParams H p + a * u := by
    unfold trainableParams; rw [el, hu]
    change backboneParams H p + 1 * (lexiconParams H + a * u) + lexiconParams H =
      backboneParams H p + 2 * lexiconParams H + a * u; ring
  have e : y + lexiconParams H * p.weightBytes = x + a * u * p.weightBytes := by
    let b := (deriveLedger H p h).residentTableBytes
    change trainableParams (invest H u) p * p.weightBytes + b + _ =
      trainableParams H p * p.weightBytes + b + _
    rw [add_right_comm, add_right_comm (trainableParams H p * _), ← add_mul, ← add_mul, et]
  have le := Nat.mul_le_mul_right_iff hw (n := a * u) (m := lexiconParams H)
  have eq := Nat.mul_left_inj hw.ne' (b := a * u) (c := lexiconParams H)
  exact ⟨e, by rw [← le]; omega, by rw [← eq]; omega⟩
/-- The canonical rank investment is feasible and preserves the loss ordering test. -/
theorem DL08 (ku kt kr : ℝ) :
    ready (invest C 960) = true ∧
    (deriveLedger (invest C 960) p h).residentWeightBytes ≤ (deriveLedger C p h).residentWeightBytes ∧
    (ku < kr ↔ kt - kr < kt - ku) ∧ (ku = kr ↔ kt - kr = kt - ku) ∧ (kr < ku ↔ kt - ku < kt - kr) := by
  have e : trainableParams (invest C 960) p ≤ trainableParams C p := by
    unfold trainableParams backboneParams
    have hl : 1 * lexiconParams (invest C 960) ≤ 2 * lexiconParams C := by decide
    change coreParams C + (nt C + C.banks) * C.d * p.kvDimPerBank + draftParams C + railParams C +
        tableProjParams C + deltaScalarParams C + biasParams C + 1 * lexiconParams (invest C 960) ≤
      coreParams C + (nt C + C.banks) * C.d * p.kvDimPerBank + draftParams C + railParams C +
        tableProjParams C + deltaScalarParams C + biasParams C + 2 * lexiconParams C
    exact Nat.add_le_add_left hl _
  exact ⟨by decide, Nat.add_le_add_right (Nat.mul_le_mul_right _ e) _,
    ⟨by intro; linarith, by intro; linarith⟩, ⟨by intro; linarith, by intro; linarith⟩,
    ⟨by intro; linarith, by intro; linarith⟩⟩
/-- Widen the first `feature` block in an operation list by `+48` hidden channels. -/
def widenFirst : List Op → List Op
  | [] => []
  | .feature b :: xs => .feature { b with width := b.width + 48 } :: xs
  | .delta r n a b :: xs => .delta r n a b :: widenFirst xs
  | .readKV k :: xs => .readKV k :: widenFirst xs
/-- Canonical tied iso-storage reinvestment spec matching `v80ParetoHubCanonical` at `0`-byte weight difference. -/
def reinvested : HubSpec :=
  { C with tied := true, ops := widenFirst C.ops, tails := [(26944,2512),(40416,2304),(67360,1152),(80832,864)] }
/-- Readiness and complementary capacity increments of the tied reinvestment. -/
theorem isoLedger :
    ready reinvested = true ∧
    coreParams reinvested = coreParams C + 189112320 ∧
    lexiconParams reinvested = lexiconParams C + 104721920 ∧
    189112320 + 104721920 = lexiconParams C ∧ nt reinvested = nt C := by decide
/-- Tying and widening exactly preserve parameter and memory totals. -/
theorem exactReinvestment :
    let x := deriveLedger C p h; let y := deriveLedger reinvested p h
    x.residentWeightBytes = y.residentWeightBytes ∧ x.trainableParams = y.trainableParams ∧ x.trainMemBytes = y.trainMemBytes := by
  obtain ⟨_, hc, hl, _, hn⟩ := isoLedger
  have he : trainableParams reinvested p = trainableParams C p := by
    unfold trainableParams backboneParams
    rw [hc, hl, hn, show draftParams reinvested = draftParams C by decide, show railParams reinvested = railParams C by decide,
      show tableProjParams reinvested = tableProjParams C by decide, show deltaScalarParams reinvested = deltaScalarParams C by decide,
      show biasParams reinvested = biasParams C by decide]
    change coreParams C + 189112320 + (nt C + C.banks) * C.d * p.kvDimPerBank + draftParams C + railParams C +
        tableProjParams C + deltaScalarParams C + biasParams C + 1 * (lexiconParams C + 104721920) =
      coreParams C + (nt C + C.banks) * C.d * p.kvDimPerBank + draftParams C + railParams C + tableProjParams C +
        deltaScalarParams C + biasParams C + 2 * lexiconParams C
    rw [show lexiconParams C = 293834240 by decide]; ring
  simp only [deriveLedger, he]; exact ⟨rfl, trivial, rfl⟩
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
  · rintro ⟨_, i, hi⟩; exact lt_irrefl _ hi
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
  w 3 * (x 3 - y 3) + w 4 * (x 4 - y 4) ≤ w 0 * (y 0 - x 0) + w 1 * (y 1 - x 1) + w 2 * (y 2 - x 2)
private theorem price_iff (w x y : Objective) : price w x ≤ price w y ↔ clears w x y := by
  simp only [price, clears, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty]
  constructor <;> intro hx <;> norm_num at * <;> linarith
private theorem sameAdam (k : ℝ) (i : Fin 5) (hi : i ≠ 4) :
    obj p h H k i = obj p h (ablateAdamW H) k i := by
  have eq (a b c d e f : ℝ) : ![a,b,c,d,e] i = ![a,b,c,d,f] i := by
    fin_cases i <;> first | rfl | exact (hi rfl).elim
  simp only [obj, deriveLedger]; apply eq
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
  have hd : ParetoDominates x a :=
    ⟨fun i => if hi : i = 4 then hi ▸ ha.le else (sameAdam C p h k i hi).le, ⟨4, ha⟩⟩
  refine ⟨hd, fun w hw => ?_⟩
  have eq : (∀ q ∈ D, price w x ≤ price w q) ↔ clears w x y ∧ clears w x z := by
    refine ⟨fun g => ⟨(price_iff ..).mp (g y (by simp [D])), (price_iff ..).mp (g z (by simp [D]))⟩, fun ⟨hy, hz⟩ q hq => ?_⟩
    rcases hq with rfl | rfl | rfl | rfl
    · exact le_rfl
    · exact (price_iff ..).mpr hy
    · exact (price_iff ..).mpr hz
    · exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hd.1 i) (hw i).le
  exact ⟨eq, fun hy hz => positivePrice D x (by simp [D]) w hw (eq.mpr ⟨hy,hz⟩)⟩
private theorem supportTwo (x y z : Objective) (hy : x 1 < y 1) (hz : x 1 < z 1) :
    ∃ w : Objective, (∀ i, 0 < w i) ∧ clears w x y ∧ clears w x z := by
  let bill := fun q : Objective => (x 3 - q 3 + (x 4 - q 4) - (q 0 - x 0) - (q 2 - x 2)) / (q 1 - x 1)
  let u := 1 + max 0 (max (bill y) (bill z))
  have hu : 0 < u := add_pos_of_pos_of_nonneg zero_lt_one (le_max_left ..)
  let w : Objective := ![1,u,1,1,1]
  have ok (q : Objective) (hq : x 1 < q 1) (he : bill q ≤ max (bill y) (bill z)) : clears w x q := by
    have e : bill q ≤ u := le_trans (he.trans (le_max_right ..)) (le_add_of_nonneg_left zero_le_one)
    have l := (div_le_iff₀ (sub_pos.mpr hq)).mp e
    change 1 * (x 3 - q 3) + 1 * (x 4 - q 4) ≤ 1 * (q 0 - x 0) + u * (q 1 - x 1) + 1 * (q 2 - x 2); linarith
  exact ⟨w, fun i => by fin_cases i <;> first | exact zero_lt_one | exact hu, ok y hy (le_max_left ..), ok z hz (le_max_right ..)⟩
/-- A positive scalarization supports the canonical objective under the stated regime. -/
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
structure Delta (d p : ℕ) (dk : ℕ := d) (dv : ℕ := d) where
  /-- Rank-`p` key projection matrices. -/
  key : Fin p → Rect dk d
  /-- Rank-`p` value projection matrices. -/
  val : Fin p → Rect dv d
  /-- Per-write scalar step sizes `β_i`. -/
  beta : Fin p → ℝ
  /-- Recurrent state decay factor. -/
  decay : ℝ
  /-- Query projection matrix. -/
  query : Rect dk d
  /-- Output projection matrix. -/
  out : Rect d dv
/-- Single-token rank-`r` recurrent state update applying `r` sequential `deltaStep` writes. -/
def write {r a b : ℕ} (D : Delta d r a b) (S : Rect b a) (x : RVec d) : Rect b a :=
  (List.finRange r).foldl (fun B i =>
    Matrix.of (deltaStep 1 (D.beta i) (lin (D.key i) x) (lin (D.val i) x) B))
    (D.decay • S)
/-- Recurrent state prefix immediately prior to step `t` along stream `s`. -/
def prior {r a b : ℕ} (D : Delta d r a b) (s : Stream d) : ℕ → Rect b a
  | 0 => 0
  | t+1 => write D (prior D s t) (s t)
/-- Linear readout endomorphism of a `Delta` stage at token `t`. -/
def deltaMap {r a b : ℕ} (D : Delta d r a b) (s : Stream d) (t : ℕ) (x : RVec d) : EndH d :=
  (lin D.out).comp ((lin (write D (prior D s t) x)).comp (lin D.query))
/-- A bank owns the two projections, independently of its consumers. -/
structure KV (d : ℕ) where
  /-- Cached key projection. -/
  key : Rect d d
  /-- Cached value projection. -/
  val : Rect d d
/-- Query and output projections for a single consumer. -/
structure Read (d : ℕ) where
  /-- Causal retrieval algorithm. -/
  kind : ParetoHub.Path
  /-- Query projection. -/
  query : Rect d d
  /-- Output projection. -/
  out : Rect d d
/-- Deterministic selector picking the first nine sorted elements of a finite set. -/
def firstNine (P : Finset ℕ) := ((P.sort (· ≤ ·)).take 9).toFinset
/-- The first-nine selector gives a certified dyadic cover. -/
theorem EX01 : Nine firstNine ∧ ∀ T, Cover (groups firstNine 0 T) (range T) (cost T) := by
  have a : Nine firstNine :=
    ⟨fun P _ i hi => (mem_sort _).mp (List.mem_of_mem_take (List.mem_toFinset.mp hi)),
     fun P hp => by
      have hnd := (List.take_sublist 9 (P.sort (· ≤ ·))).nodup (sort_nodup ..)
      rw [firstNine, List.toFinset_card_of_nodup hnd, List.length_take, length_sort, min_eq_left (show 9 ≤ P.card by omega)]⟩
  refine ⟨a, fun T => ?_⟩
  have eq : Ico 0 (0+T) = range T := by ext; simp
  rw [← eq]; exact partition a 0 T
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
/-- The coarse read error equals a signed sum of per-token weight discrepancies. -/
theorem EX02 (T : ℕ) (q : RVec d) (k y : Stream d) :
    let B := groups firstNine 0 T
    coarse B q k y - exactRead T q k y =
      ∑ g ∈ B, ∑ i ∈ g, (probCell B q k g / (g.card : ℝ) - alpha T q k i) • y i := by
  intro B
  have hB : Cover B (range T) (cost T) := EX01.2 T
  have hu : B.biUnion id = range T := by
    ext i; rw [mem_biUnion]; exact ⟨fun ⟨g,hg,hi⟩ => hB.inside g hg hi, hB.total i⟩
  have hd : (B : Set (Finset ℕ)).PairwiseDisjoint id := fun g hg a ha hne =>
    disjoint_left.mpr fun i hi hj => hne (hB.unique g hg a ha i hi hj)
  unfold coarse exactRead
  conv_lhs => rhs; rw [← hu, sum_biUnion hd]
  rw [← sum_sub_distrib]; refine sum_congr rfl fun g _ => ?_
  simp only [meanCell, sub_smul, sum_sub_distrib, div_eq_mul_inv, id_eq, smul_smul, smul_sum]
/-- Materialized bank views indexed by causal position. -/
abbrev Cache (d b : ℕ) := Fin b → Stream d × Stream d
/-- Full attention and four grouped deployments. The sparse tags use the
static grouped deployment of Module 38, with no proprietary routing assumed. -/
def readMap (R : Read d) (kv : Stream d × Stream d) (t : ℕ) (x : RVec d) : RVec d :=
  let q := lin R.query x
  lin R.out (match R.kind with
    | .full => exactRead (t+1) q kv.1 kv.2
    | .dyadic | .qsa | .dsa | .ced => coarse (groups firstNine 0 (t+1)) q kv.1 kv.2)
/-- Executable gated `Feature` stage parameters at hidden dimension `d` and width `w`. -/
structure Feature (d w : ℕ) where
  /-- Up-projection matrix `Rect w d`. -/
  up : Rect w d
  /-- Gate-projection matrix `Rect w d`. -/
  gate : Rect w d
  /-- Down-projection matrix `Rect d w`. -/
  down : Rect d w
/-- Authentic SwiGLU map `down (silu(gate x) ⊙ up x)` matching `denseFF`. -/
def swigluOut {w : ℕ} (B : Feature d w) (x : RVec d) : RVec d :=
  let g := lin B.gate x; let u := lin B.up x; lin B.down fun i => V67.swigluScalar (g i) (u i)
/-- Frozen-gate additive tangent endomorphism `e ↦ down (silu(gate x) ⊙ up e)` at basepoint `x`. -/
def tangent {w : ℕ} (B : Feature d w) (x : RVec d) : EndH d where
  toFun e := lin B.down fun i => V67.siluAct (lin B.gate x i) * lin B.up e i
  map_zero' := by simp only [map_zero, Pi.zero_apply, mul_zero]; change lin B.down 0 = 0; exact map_zero _
  map_add' u v := by rw [← map_add]; congr 1; funext i; simp only [map_add, Pi.add_apply, mul_add]
/-- Re-index a coordinate vector along a provable dimension equality. -/
def castVec {m n : ℕ} (h : m = n) (x : RVec m) : RVec n :=
  fun i => x ⟨i.val, h ▸ i.isLt⟩
/-- A square expert stores no separate gate. -/
structure Expert (d w : ℕ) (sq : Bool) where
  /-- Expansion. -/
  up : Rect w d
  /-- Second factor only for gated activations. -/
  gate : sq = false → Rect w d
  /-- Contraction. -/
  down : Rect d w
/-- Execute a two-matrix Clamped-ReLU² (`C = 16`) or three-matrix SwiGLU expert. -/
def Expert.run {w : ℕ} {sq : Bool} (F : Expert d w sq) (x : RVec d) :=
  let y := lin F.up x
  lin F.down (if h : sq = false then let g := lin (F.gate h) x; fun i => V67.swigluScalar (g i) (y i)
    else fun i => NemoChonkNano.clampedReLUSq 16 (y i))
/-- Insert index `e` into a descending score-sorted list (ties favor smaller index). -/
def insertScore {n : ℕ} (sc : RVec n) (e : Fin n) : List (Fin n) → List (Fin n)
  | [] => [e]
  | x :: xs => if sc x ≤ sc e then e :: x :: xs else x :: insertScore sc e xs
/-- Rank all `n` expert indices in descending order of router score `sc`. -/
def rankByScore {n : ℕ} (sc : RVec n) : List (Fin n) :=
  (List.finRange n).foldr (insertScore sc) []
private theorem mem_insertScore {n : ℕ} (sc : RVec n) (e y : Fin n) (l : List (Fin n)) :
    y ∈ insertScore sc e l ↔ y = e ∨ y ∈ l := by
  induction l with
  | nil => simp [insertScore]
  | cons x xs ih =>
    unfold insertScore; split_ifs
    · simp [List.mem_cons]
    · simp only [List.mem_cons, ih]; tauto
private theorem len_insertScore {n : ℕ} (sc : RVec n) (e : Fin n) (l : List (Fin n)) :
    (insertScore sc e l).length = l.length + 1 := by
  induction l with
  | nil => rfl
  | cons x xs ih => unfold insertScore; split_ifs <;> simp [ih]
private theorem nodup_insertScore {n : ℕ} (sc : RVec n) (e : Fin n) {l : List (Fin n)}
    (he : e ∉ l) (hl : l.Nodup) : (insertScore sc e l).Nodup := by
  induction l with
  | nil => simp [insertScore]
  | cons x xs ih =>
    rw [List.nodup_cons] at hl; simp only [List.mem_cons, not_or] at he; unfold insertScore; split_ifs
    · exact List.nodup_cons.mpr ⟨by simp [he.1, he.2], List.nodup_cons.mpr hl⟩
    · exact List.nodup_cons.mpr ⟨fun hm => ((mem_insertScore sc e x xs).mp hm).elim (fun h => he.1 h.symm) hl.1,
        ih he.2 hl.2⟩
private theorem pairwise_insertScore {n : ℕ} (sc : RVec n) (e : Fin n) {l : List (Fin n)}
    (hl : l.Pairwise (fun a b => sc b ≤ sc a)) :
    (insertScore sc e l).Pairwise (fun a b => sc b ≤ sc a) := by
  induction l with
  | nil => simp [insertScore]
  | cons x xs ih =>
    rw [List.pairwise_cons] at hl; unfold insertScore; split_ifs with h
    · exact List.pairwise_cons.mpr ⟨fun y hy => (List.mem_cons.mp hy).elim (fun r => r ▸ h)
        (fun hy => (hl.1 y hy).trans h), List.pairwise_cons.mpr hl⟩
    · exact List.pairwise_cons.mpr ⟨fun y hy => ((mem_insertScore sc e y xs).mp hy).elim
        (fun r => r ▸ le_of_lt (not_le.mp h)) (hl.1 y), ih hl.2⟩
/-- Structural properties of `rankByScore`: exact length `n`, exhaustiveness, nodup, and descending score order. -/
theorem rankByScore_props {n : ℕ} (sc : RVec n) :
    (rankByScore sc).length = n ∧ (∀ y : Fin n, y ∈ rankByScore sc) ∧
    (rankByScore sc).Nodup ∧ (rankByScore sc).Pairwise (fun a b => sc b ≤ sc a) := by
  suffices ∀ l : List (Fin n), l.Nodup →
      (l.foldr (insertScore sc) []).length = l.length ∧
      (∀ y, y ∈ l.foldr (insertScore sc) [] ↔ y ∈ l) ∧
      (l.foldr (insertScore sc) []).Nodup ∧
      (l.foldr (insertScore sc) []).Pairwise (fun a b => sc b ≤ sc a) by
    obtain ⟨hl, hm, hn, hp⟩ := this (List.finRange n) (List.nodup_finRange n)
    unfold rankByScore
    exact ⟨by simpa using hl, fun y => (hm y).mpr (List.mem_finRange y), hn, hp⟩
  intro l; induction l with
  | nil => intro _; exact ⟨rfl, fun _ => Iff.rfl, List.nodup_nil, List.Pairwise.nil⟩
  | cons a xs ih =>
    intro hnd; rw [List.nodup_cons] at hnd; obtain ⟨hl, hm, hn, hp⟩ := ih hnd.2
    exact ⟨by simp [List.foldr_cons, len_insertScore, hl],
      fun y => by simp [List.foldr_cons, mem_insertScore, hm],
      nodup_insertScore sc a (fun h => hnd.1 ((hm a).mp h)) hn, pairwise_insertScore sc a hp⟩
/-- Deterministic top-`k` expert selection embedding derived from router scores `sc`. -/
def topKEmb {k n : ℕ} (h : k ≤ n) (sc : RVec n) : Fin k ↪ Fin n :=
  ⟨fun i => (rankByScore sc)[i.val]'(by rw [(rankByScore_props sc).1]; omega), fun i j hij => by
    have hnd := List.nodup_iff_injective_get.mp (rankByScore_props sc).2.2.1
    have hfin : (⟨i.val, by rw [(rankByScore_props sc).1]; omega⟩ : Fin (rankByScore sc).length) =
        ⟨j.val, by rw [(rankByScore_props sc).1]; omega⟩ := hnd hij
    exact Fin.ext (congrArg (fun x : Fin (rankByScore sc).length => x.val) hfin)⟩
/-- Strictly positive monotone sigmoid routing gate `(1 + exp (-u))⁻¹`. -/
def routeGate (u : ℝ) : ℝ := (1 + Real.exp (-u))⁻¹
/-- Parametric sparse MoE bank: latent `enc`/`dec` exist only when `b.latent ≠ d`, and the linear
`router` matrix exists only when `b.experts ≠ 1` (matching `featureParams` with zero uncharged hooks). -/
structure Experts (d : ℕ) (b : Bank) where
  /-- Latent encoder, present only when `b.latent ≠ d`. -/
  enc : b.latent ≠ d → Rect b.latent d
  /-- Latent decoder, present only when `b.latent ≠ d`. -/
  dec : b.latent ≠ d → Rect d b.latent
  /-- Active expert count fits within declared expert count. -/
  liveLe : b.live ≤ b.experts
  /-- Linear router matrix, present only when `b.experts ≠ 1`. -/
  router : b.experts ≠ 1 → Rect b.experts d
  /-- Routed projections. -/
  routed : Fin b.experts → Expert b.latent b.width b.square
  /-- Always active projections. -/
  shared : Fin b.shared → Expert d b.width b.square
/-- Token-dependent top-`b.live` selection derived purely from the charged `router` matrix
(fixed to `Fin.castLEEmb` when `b.experts = 1`). -/
def Experts.route {b : Bank} (B : Experts d b) (x : RVec d) : Fin b.live ↪ Fin b.experts :=
  if h : b.experts = 1 then Fin.castLEEmb B.liveLe else topKEmb B.liveLe (lin (B.router h) x)
/-- Sigmoid routing coefficients derived purely from the charged `router` matrix
(fixed to `1` when `b.experts = 1`). -/
def Experts.weight {b : Bank} (B : Experts d b) (x : RVec d) : RVec b.live :=
  if h : b.experts = 1 then fun _ => 1 else fun i => routeGate (lin (B.router h) x (B.route x i))
/-- Execute the selected experts (directly at width `d` when `b.latent = d`, or via
charged `enc`/`dec` when `b.latent ≠ d`) and add the shared stream. -/
def Experts.run {b : Bank} (B : Experts d b) (x : RVec d) : RVec d :=
  (if h : b.latent = d then
    castVec h (∑ i, B.weight x i • (B.routed (B.route x i)).run (castVec h.symm x))
  else
    lin (B.dec h) (∑ i, B.weight x i • (B.routed (B.route x i)).run (lin (B.enc h) x))) +
    ∑ i, (B.shared i).run x
variable {b : ℕ}
/-- Indexed stages, including efficient single-head and dense specializations. -/
inductive Stage (d b : ℕ) where
  | delta (r : ℕ) (D : Delta d r)
  | multi (p h a z : ℕ) (D : Fin h → Delta d p a z)
  | readKV (bank : Fin b) (R : Read d)
  | feature (w : ℕ) (B : Feature d w)
  | experts (spec : Bank) (B : Experts d spec)
/-- Exact shape erasure. -/
def tag : Stage d b → Op
  | .delta r _ => .delta r 1 d d
  | .multi p h a z _ => .delta p h a z
  | .readKV _ R => .readKV R.kind
  | .feature w _ => denseFF d w
  | .experts spec _ => .feature spec
/-- Branch output before residual mixing. -/
def branch (K : Cache d b) (s : Stream d) (t : ℕ) (x : RVec d) : Stage d b → RVec d
  | .delta _ D => deltaMap D s t x x
  | .multi _ _ _ _ D => ∑ i, deltaMap (D i) s t x x
  | .readKV i R => readMap R (K i) t x
  | .feature _ B => swigluOut B x
  | .experts _ B => B.run x
/-- Residual update at a fixed bank snapshot. -/
def step (K : Cache d b) (s : Stream d) (t : ℕ) (x : RVec d) (a : Stage d b) :=
  x + branch K s t x a
/-- Additive propagator with frozen recurrent writes and a dense tangent. -/
def linearPart (s : Stream d) (t : ℕ) (x : RVec d) : Stage d b → EndH d
  | .delta _ D => AddMonoidHom.id _ + deltaMap D s t x
  | .multi _ _ _ _ D => AddMonoidHom.id _ + ∑ i, deltaMap (D i) s t x
  | .feature _ B => AddMonoidHom.id _ + tangent B x
  | _ => AddMonoidHom.id _
/-- Residual after subtracting the frozen propagation of the input difference. -/
def nonlinear (K : Cache d b) (s : Stream d) (t : ℕ) (x y : RVec d) (a : Stage d b) :=
  branch K s t y a - branch K s t x a - (linearPart s t x a - AddMonoidHom.id (RVec d) : EndH d) (y-x)
/-- The frozen propagator and nonlinear correction exactly reconstruct the step difference. -/
theorem EX03 (K : Cache d b) (s : Stream d) (t : ℕ) (x y : RVec d) (a : Stage d b) :
    step K s t y a - step K s t x a =
      linearPart s t x a (y-x) + nonlinear K s t x y a := by
  simp only [step, nonlinear, AddMonoidHom.sub_apply, AddMonoidHom.id_apply]
  abel
/-- Exactly one coefficient matrix per tail tier. -/
def Factors : List (ℕ × ℕ) → Type
  | [] => Unit
  | (m,r)::xs => Rect m r × Factors xs
/-- Locate a tail row by subtracting tier sizes and use a prefix of the common basis. -/
def factorRow {r : ℕ} (B : Rect r d) : (xs : List (ℕ × ℕ)) → Factors xs → ℕ → RVec d
  | [], _, _ => 0
  | (m,k)::xs, F, i =>
    if h : i < m then fun j =>
      ∑ a : Fin k, F.1 ⟨i,h⟩ a * (if ha : a.val < r then B ⟨a,ha⟩ j else 0)
    else factorRow B xs F.2 (i-m)
/-- Full head, nested shared basis and rectangular tail factors. -/
structure Lexicon (d v head : ℕ) (tails : List (ℕ × ℕ)) where
  /-- Exact head rows. -/
  rows : Rect head d
  /-- Shared basis. -/
  basis : Rect (tails.headD (0,0)).2 d
  /-- Per-tier expansion. -/
  factors : Factors tails
  /-- Exhaustive row layout. -/
  size : head + tally Prod.fst tails = v
  /-- Each rank fits the preceding basis. -/
  ranks : ranksOK d tails = true
/-- Effective vocabulary matrix with a direct dense specialization. -/
def Lexicon.mat {m : ℕ} {xs : List (ℕ × ℕ)} (X : Lexicon d v m xs) : Rect v d :=
  Matrix.of fun i =>
    if e : xs = [] then X.rows (Fin.cast (by simpa [e, tally] using X.size.symm) i)
    else if h : i.val < m then X.rows ⟨i.val,h⟩ else factorRow X.basis xs X.factors (i.val-m)
/-- Dense vocabulary with no low-rank tiers. -/
def fullLex (A : Rect v d) : Lexicon d v v [] := ⟨A,0,(),rfl,rfl⟩
/-- Parallel residual streams. -/
abbrev RailState (r d : ℕ) := Fin r → RVec d
/-- Birkhoff skip matrix and branch read/write coefficients. -/
structure Mixing (r : ℕ) where
  /-- Residual transport. -/
  mix : Rect r r
  /-- Nonnegative transport. -/
  pos : ∀ i j, 0 ≤ mix i j
  /-- Row normalization. -/
  rows : ∀ i, ∑ j, mix i j = 1
  /-- Column normalization. -/
  cols : ∀ j, ∑ i, mix i j = 1
  /-- Pre-branch pooling. -/
  input : RVec r
  /-- Post-branch distribution. -/
  output : RVec r
/-- Fixed zero-parameter causal prefix hash for external table addressing. -/
def causalHash {v : ℕ} (c : Context v) (t : ℕ) : ℕ :=
  ∑ j : Fin (t + 1), (j.val + 1) * (c j.val).val
/-- Row stores distinguish pinned rows from exact-capacity striped cold storage (zero uncharged hooks). -/
structure Memory (d v : ℕ) where
  /-- Injection and storage metadata. -/
  spec : Table
  /-- Positive row count. -/
  rows : 0 < spec.rows
  /-- Positive stripe count. -/
  shards : 0 < spec.shards
  /-- RAM-resident rows. -/
  pinned : Rect spec.hot spec.width
  /-- Exact-capacity per-shard cold rows (`∑_s capacity(s) = spec.rows`). -/
  cold : (s : Fin spec.shards) → Fin ((spec.rows + spec.shards - 1 - s.val) / spec.shards) → RVec spec.width
  /-- Injection projection. -/
  proj : Rect d spec.width
private theorem coldSlotLt {i r k : ℕ} (hi : i < r) (hk : 0 < k) :
    i / k < (r + k - 1 - i % k) / k := by
  have hmod := Nat.div_add_mod i k
  have hlt := Nat.mod_lt i hk
  have hmul : (i / k + 1) * k ≤ r + k - 1 - i % k := by
    have : (i / k + 1) * k = k * (i / k) + k := by ring
    omega
  exact (Nat.le_div_iff_mul_le hk).mpr hmul
/-- Lookup in a causal prefix via fixed `causalHash`, then project to model width. -/
def Memory.lookup (A : Memory d v) (c : Context v) (t : ℕ) :=
  let i := causalHash c t % A.spec.rows
  lin A.proj (if h : i < A.spec.hot then A.pinned ⟨i, h⟩ else
    A.cold ⟨i % A.spec.shards, Nat.mod_lt _ A.shards⟩
      ⟨i / A.spec.shards, coldSlotLt (Nat.mod_lt _ A.rows) A.shards⟩)
/-- Whether an operation advances the mixer clock. -/
def tick : Op → ℕ
  | .feature _ => 0
  | _ => 1
/-- Sum only rows scheduled at this mixer. -/
def injection (xs : List (Memory d v)) (j : ℕ) (c : Context v) (t : ℕ) :=
  (xs.map fun A => if A.spec.layer = j then A.lookup c t else 0).sum
/-- An executable network with shape-indexed storage and canonically fixed primary rail `0`. -/
structure Net (d v L : ℕ) where
  /-- Number of residual streams. -/
  rails : ℕ
  /-- At least one residual stream (canonical output rail is `⟨0, railsPos⟩`, zero uncharged bits). -/
  railsPos : 0 < rails
  /-- Number of KV stores. -/
  banks : ℕ
  /-- Shared bank parameters. -/
  pool : Fin banks → KV d
  /-- Layer operators with checked bank references. -/
  stages : Fin L → Stage d banks
  /-- Mandatory hyper-connections on every stage when `1 < rails` (enforcing single pooled branch execution). -/
  links : 1 < rails → Fin L → Mixing rails
  /-- External stores. -/
  tables : List (Memory d v)
  /-- Vocabulary tying. -/
  tied : Bool
  /-- Full vocabulary rows. -/
  dense : ℕ
  /-- Tail tier shapes. -/
  tails : List (ℕ × ℕ)
  /-- Embedding. -/
  embed : Lexicon d v dense tails
  /-- Output storage is available only for untied models. -/
  headLex : tied = false → Lexicon d v dense tails
  /-- Output offset. -/
  bias : RVec v
  /-- Number of speculative predictions. -/
  draft : ℕ
  /-- Hidden projections preceding the shared vocabulary readout. -/
  draftHeads : Fin draft → Rect d d
  /-- Streamed vocabulary tile. -/
  chunk : ℕ
  /-- Optimizer selection used by the training ledger. -/
  o6 : Bool
/-- Canonical distinguished output rail (`0`), eliminating uncharged selector bits. -/
def Net.primary (M : Net d v L) : Fin M.rails := ⟨0, M.railsPos⟩
/-- Linear output matrix, sharing storage exactly in the tied case. -/
def Net.head (M : Net d v L) : Rect v d :=
  if e : M.tied = false then (M.headLex e).mat else M.embed.mat
/-- Tied readout cannot select any independent parameters. -/
theorem tiedHeadEqEmbed (M : Net d v L) (e : M.tied = true) : M.head = M.embed.mat := by
  exact dite_eq_right (by simp [e])
/-- Direct single-stream dense constructor for finite regression witnesses. -/
def directNet (b : ℕ) (E : Rect v d) (a : Fin L → Stage d b) (W : Rect v d)
    (z : RVec v) (k : ℕ) (o : Bool) : Net d v L :=
  ⟨1, Nat.zero_lt_one, b, fun _ => ⟨1, 1⟩, a, fun h => False.elim (Nat.lt_irrefl 1 h), [], false, v, [],
    fullLex E, fun _ => fullLex W, z, 0, Fin.elim0, k, o⟩
/-- Exact shape erasure, retaining bank counts and all optional storage shapes. -/
def Net.spec (M : Net d v L) : HubSpec :=
  ⟨M.rails,d,v,M.banks,List.ofFn (fun i => tag (M.stages i)),M.tables.map Memory.spec,
    M.tied,M.dense,M.tails,M.draft,M.chunk,M.o6⟩
private def readIndex : Stage d b → Option (Fin b)
  | .readKV i _ => some i
  | _ => none
/-- KV indices in read occurrence order, excluding recurrent and feature stages. -/
def readBanks (M : Net d v L) :=
  (List.ofFn M.stages).filterMap readIndex
/-- Number of `.readKV` stages in `M` routed to physical bank `i`. -/
def bankUseCount (M : Net d v L) (i : Fin M.banks) : ℕ :=
  (readBanks M).count i
/-- Canonical round-robin physical KV bank schedule (`k`-th read routes to bank `k % b`). -/
def canonicalBankSchedule (b m : ℕ) : List (Fin b) :=
  if hb : 0 < b then (List.range m).map fun k => ⟨k % b, Nat.mod_lt k hb⟩ else []
/-- Structurally certified executable instance with canonically fixed round-robin physical KV routing. -/
structure HubModel (H : HubSpec) where
  /-- Underlying program. -/
  net : Net H.d H.vocab H.ops.length
  /-- Exact erasure. -/
  shape : net.spec = H
  /-- All structural checks pass. -/
  ok : ready H = true
  /-- Canonically fixed round-robin physical KV connectivity (`k`-th read accesses bank `k % banks`). -/
  bankRouting : readBanks net = canonicalBankSchedule net.banks (nt H)
/-- Every allocated physical KV bank in a certified `HubModel` is accessed by at least one read stage. -/
theorem HubModel.banksUsed {H : HubSpec} (M : HubModel H) :
    ∀ i : Fin M.net.banks, i ∈ readBanks M.net := by
  intro i; rw [M.bankRouting]
  have hb : 0 < M.net.banks := Nat.zero_lt_of_lt i.isLt
  have hle : M.net.banks ≤ nt H := by
    have hok := M.ok; simp only [ready, Bool.and_eq_true, decide_eq_true_eq] at hok
    have heq : M.net.banks = H.banks := congrArg HubSpec.banks M.shape
    rw [heq]; exact hok.1.1.1.2.2.2.1
  unfold canonicalBankSchedule; rw [dite_eq_left hb]
  exact List.mem_map.mpr ⟨i.val, List.mem_range.mpr (lt_of_lt_of_le i.isLt hle),
    Fin.ext (Nat.mod_eq_of_lt i.isLt)⟩
/-- Asymmetric doubly stochastic mixing matrix `(1/2) I + (1/(2r)) 1 1^T` with uniform
branch pooling and distinct per-rail output gains `(k + 1)`. -/
def asymMix {r : ℕ} (h : 0 < r) : Mixing r :=
  let w := (2 * (r : ℝ))⁻¹
  have hs : ∀ i : Fin r, ∑ j : Fin r, ((if i = j then (1 / 2 : ℝ) else 0) + w) = 1 := fun i => by
    rw [sum_add_distrib, sum_ite_eq, ite_eq_left (mem_univ i), sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hr : (r : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr h.ne'; dsimp only [w]; field_simp; ring
  have hc : ∀ j : Fin r, ∑ i : Fin r, ((if i = j then (1 / 2 : ℝ) else 0) + w) = 1 := fun j => by
    rw [sum_add_distrib, sum_ite_eq', ite_eq_left (mem_univ j), sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hr : (r : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr h.ne'; dsimp only [w]; field_simp; ring
  ⟨Matrix.of fun i j => (if i = j then (1 / 2 : ℝ) else 0) + w,
    fun i j => by change 0 ≤ (if i = j then (1 / 2 : ℝ) else 0) + w; dsimp only [w]; split_ifs <;> positivity,
    hs, hc, fun _ => (r : ℝ)⁻¹, fun k => (k.val + 1 : ℝ)⟩
/-- Per-bank cache: shared banks (`1 < bankUseCount M i`) read from the shared embedding stream;
private banks (`bankUseCount M i ≤ 1`) read from the consuming layer's input stream `s`. -/
def cache (M : Net d v L) (c : Context v) (s : Stream d) : Cache d M.banks :=
  fun i =>
    let z := if 1 < bankUseCount M i then fun t => M.embed.mat (c t) else s
    (fun t => lin (M.pool i).key (z t), fun t => lin (M.pool i).val (z t))
/-- Readout of the projected branch for a given layer input. -/
def localStep (M : Net d v L) (c : Context v) (i : Fin L) (s : Stream d) (t : ℕ) (x : RVec d) :=
  step (cache M c s) s t x (M.stages i)
/-- Pre-injection layer step applying mandatory doubly stochastic pooling when `1 < M.rails`. -/
def mixStep (M : Net d v L) (c : Context v) (i : Fin L)
    (s : ℕ → RailState M.rails d) (t : ℕ) : RailState M.rails d :=
  let a := M.stages i
  if hr : 1 < M.rails then
    let P := M.links hr i
    let u := fun j => ∑ r, P.input r • s j r
    let z := branch (cache M c u) u t (u t) a
    fun r => (∑ k, P.mix r k • s t k) + P.output r • z
  else
    fun r => localStep M c i (fun u => s u r) t (s t r)
/-- Execute a layer with optional doubly stochastic mixing and scheduled external table injection. -/
def advance (M : Net d v L) (c : Context v) (i : Fin L)
    (s : ℕ → RailState M.rails d) (t : ℕ) : RailState M.rails d :=
  let y := mixStep M c i s t
  if tick (tag (M.stages i)) = 1 ∧ M.tables.isEmpty = false then
    let z := injection M.tables (tally tick (M.spec.ops.take i.val)) c t; fun r => y r + z
  else y
/-- Execution trace on all rails starting from an arbitrary initial multi-rail state `init`. -/
def evalRailsFrom (M : Net d v L) (c : Context v) (init : ℕ → RailState M.rails d) :
    ℕ → ℕ → RailState M.rails d
  | 0 => init
  | j+1 =>
    let s := evalRailsFrom M c init j
    if h : j < L then advance M c ⟨j,h⟩ s else s
/-- Full execution trace on all rails initialized from the token embeddings. -/
def evalRails (M : Net d v L) (c : Context v) : ℕ → ℕ → RailState M.rails d
  | 0 => fun t => let x := M.embed.mat (c t); fun _ => x
  | j+1 =>
    let s := evalRails M c j
    if h : j < L then advance M c ⟨j,h⟩ s else s
/-- `evalRailsFrom` initialized with token embeddings coincides with `evalRails`. -/
theorem evalRailsFrom_embed (M : Net d v L) (c : Context v) (j : ℕ) :
    evalRailsFrom M c (fun t _ => M.embed.mat (c t)) j = evalRails M c j := by
  induction j with
  | zero => rfl
  | succ j ih => simp only [evalRailsFrom, evalRails, ih]
/-- The distinguished rail used by the shared-width propagation interface. -/
def evalHidden (M : Net d v L) (c : Context v) (j : ℕ) : Stream d :=
  fun t => evalRails M c j t M.primary
/-- Logits of a speculative prediction at depth i. -/
def evalDraft (M : Net d v L) (c : Context v) (t : ℕ) (i : Fin M.draft) : RVec v :=
  lin M.head (lin (M.draftHeads i) (evalHidden M c L t)) + M.bias
/-- Every speculative readout defines a strictly positive probability distribution. -/
theorem draftNormalized (M : Net d v L) (c : Context v) (t : ℕ) (i : Fin M.draft) (hv : 0 < v) :
    let q := softmaxVec (evalDraft M c t i)
    (∀ j, 0 < q j) ∧ ∑ j, q j = 1 :=
  ⟨softmaxVec_pos hv _, sum_softmaxVec_eq_one hv _⟩
private theorem nextRails (M : Net d v L) (c : Context v) (j : ℕ) (h : j < L) :
    evalRails M c (j+1) = advance M c ⟨j,h⟩ (evalRails M c j) := by
  rw [evalRails]
  exact dite_eq_left h
private theorem stopRails (M : Net d v L) (c : Context v) (j : ℕ) (h : ¬j < L) :
    evalRails M c (j+1) = evalRails M c j := by
  rw [evalRails]
  exact dite_eq_right h
/-- Terminal output logits `M.head (evalHidden M c L t) + M.bias` at position `t`. -/
def evalLogits (M : Net d v L) (c : Context v) (t : ℕ) : RVec v :=
  lin M.head (evalHidden M c L t) + M.bias
/-- Next-token probability distribution `softmaxVec (evalLogits M c t)`. -/
def semantics (M : Net d v L) (c : Context v) (t : ℕ) := softmaxVec (evalLogits M c t)
/-- Next-token probabilities are positive and sum to one. -/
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
/-- Stage defect on the common teacher stream. -/
def defect (j : ℕ) : RVec d :=
  let s := evalHidden T c j
  if h : j < L then localStep S c ⟨j,h⟩ s t (s t) - localStep T c ⟨j,h⟩ s t (s t) else 0
/-- Difference between the full rail step and the isolated primary-rail step. -/
def coupling (M : Net d v L) (i : Fin L) :=
  let s := evalHidden M c i.val
  evalHidden M c (i.val+1) t - localStep M c i s t (s t)
/-- Changed histories, including cross-rail and external injection effects. -/
def historyChange (j : ℕ) : RVec d :=
  let s := evalHidden S c j
  let u := evalHidden T c j
  if h : j < L then
    localStep S c ⟨j,h⟩ s t (u t) - localStep S c ⟨j,h⟩ u t (u t) +
      (coupling c t S ⟨j,h⟩ - coupling c t T ⟨j,h⟩)
  else 0
/-- Accumulated history correction and local nonlinear term. -/
def remVec (j : ℕ) : RVec d :=
  let s := evalHidden S c j
  if h : j < L then historyChange T S c t j + nonlinear (cache S c s) s t
    (evalHidden T c j t) (s t) (S.stages ⟨j,h⟩) else 0
/-- The execution discrepancy obeys the exact inhomogeneous recurrence. -/
theorem EX04 (j : ℕ) (hj : j < L) :
    err T S c t (j+1) = J T S c t j (err T S c t j) + defect T S c t j + remVec T S c t j := by
  simp only [err, J, defect, remVec, historyChange, coupling, localStep, dite_eq_left hj]
  have e := EX03 (cache S c (evalHidden S c j)) (evalHidden S c j) t
    (evalHidden T c j t) (evalHidden S c j t) (S.stages ⟨j,hj⟩)
  rw [add_comm _ (nonlinear _ _ _ _ _ _),add_add_add_comm,← e]
  abel
/-- Composed propagation operator chaining `n` consecutive stage endomorphisms starting at `j`. -/
def chain (f : ℕ → EndH d) : ℕ → ℕ → EndH d
  | 0, _ => AddMonoidHom.id _
  | n+1, j => (chain f n (j+1)).comp (f j)
/-- Suffix propagation operator transporting stage-`j` perturbations to terminal stage `L`. -/
def suffixMap (j : ℕ) := chain (J T S c t) (L-j) j
/-- The suffix maps compose backward and end at the identity. -/
theorem EX05 :
    (∀ j, j < L → ∀ x, suffixMap T S c t j x = suffixMap T S c t (j+1) (J T S c t j x)) ∧
    ∀ x, suffixMap T S c t L x = x := by
  constructor
  · intro j hj x; unfold suffixMap; rw [show L - j = (L - (j + 1)) + 1 by omega, chain]; rfl
  · simp [suffixMap, chain]
/-- Terminal readout head and bias defect `(S.head - T.head) h_S + (S.bias - T.bias)`. -/
def outputDefect :=
  (lin S.head - lin T.head) (evalHidden S c L t) + (S.bias - T.bias)
/-- Propagated terminal-logit error source vector across all `L + 1` stages. -/
def src := sources L (suffixMap T S c t) (err T S c t) (defect T S c t) (remVec T S c t) (lin T.head)
/-- Exact total terminal logit difference `lin T.head (err L) + outputDefect`. -/
def total := lin T.head (err T S c t L) + outputDefect T S c t
/-- Total logit error equals the propagated sources plus terminal defect. -/
theorem EX06 :
    evalLogits S c t = evalLogits T c t + total T S c t ∧
    total T S c t = (∑ j, src T S c t j) + outputDefect T S c t := by
  constructor
  · simp only [evalLogits, total, err, outputDefect, AddMonoidHom.sub_apply, map_sub]
    abel
  · obtain ⟨hp,hi⟩ := EX05 T S c t; unfold total; congr 1
    rw [terminalUnroll L _ _ _ _ _ (EX04 T S c t) hp hi, map_add, map_sum, Fin.sum_univ_succ]
    simp only [src, sources, Fin.cases_zero, Fin.cases_succ]; congr 1
    exact (Fin.sum_univ_eq_sum_range (fun j => lin T.head (suffixMap T S c t (j+1) (defect T S c t j + remVec T S c t j))) L).symm
/-- Positive oscillation diameter enclosure `max (1/1024) (max u - min u)`. -/
def radius (u : RVec v) :=
  if hv : 0 < v then
    let e : (univ : Finset (Fin v)).Nonempty := ⟨⟨0,hv⟩,mem_univ _⟩
    max (1/1024 : ℝ) (univ.sup' e u - univ.inf' e u)
  else 1
/-- The empirical oscillation radius is positive and bounds every difference. -/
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
  /-- Nonnegative weights or evaluation loss. -/
  nonneg : ∀ i, 0 ≤ weight i
  /-- The sample is normalized. -/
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
/-- Policy-to-spec alignment predicate: full key+value bank width (`2 * H.d`), complete per-group
attention arithmetic pricing (`4 * H.d + 4 ≤ groupPrice` when `0 < nt H`), and complete dyadic node
closure build pricing (`max 16 (2 * dyadicNodeGroups) ≤ buildCharge` when `0 < treeReads H`). -/
def Aligned (H : HubSpec) : Prop :=
  p.kvDimPerBank = 2 * H.d ∧ (0 < nt H → 4 * H.d + 4 ≤ p.groupPrice) ∧
    (0 < treeReads H → max 16 (2 * p.dyadicNodeGroups) ≤ p.buildCharge)
/-- Actual traces certify resources (with mode-consistent speculative acceptance bounds),
balances, signed Fisher covariance and both KL bounds. -/
theorem EX08 (teacher : Net H.d H.vocab H.ops.length) (student : HubModel H)
    (data : Sample H.vocab n) (vld : Valid p h) (_align : Aligned p H)
    (b acc : ℕ → ℝ) (hb : ∀ i < H.draft, 0 ≤ b i)
    (hl : ∀ i < H.draft, b i ≤ acc i) (hu : ∀ i < H.draft, acc i ≤ 1)
    (hmode : p.enableDraft = false → ∀ i < H.draft, acc i = 0) :
    let t₀ := p.seqLen - 1
    let s := student.net
    ResourceBounds H (deriveMeter H p h) t₀ p.batchSize acc b ∧
    Balances H p h ∧
    (∀ i, softmaxVar (evalLogits teacher (data.ctx i) t₀)
      (lin teacher.head (err teacher s (data.ctx i) t₀ H.ops.length)) =
        gram (evalLogits teacher (data.ctx i) t₀) (src teacher s (data.ctx i) t₀)) ∧
    lower teacher s t₀ data ≤ loss teacher s t₀ data ∧
    loss teacher s t₀ data ≤ upper teacher s t₀ data := by
  intro t₀ s
  have m := masterHub (E := RVec H.d) (m := n) H (deriveMeter H p h) t₀ p.batchSize
    acc b student.ok vld.batch hb hl hu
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
  refine ⟨m.1, (DL04 H p h vld student.ok b acc hb hl hu hmode).2, m.2.1, ?_⟩
  unfold loss
  simp_rw [fun i => (EX06 teacher s (data.ctx i) t₀).1]
  exact m.2.2
/-- Passing the upper certificate suffices for the policy loss ceiling. -/
theorem EX09 (teacher : Net H.d H.vocab H.ops.length) (student : HubModel H)
    (data : Sample H.vocab n) (vld : Valid p h) (align : Aligned p H)
    (b acc : ℕ → ℝ) (hb : ∀ i < H.draft, 0 ≤ b i)
    (hl : ∀ i < H.draft, b i ≤ acc i) (hu : ∀ i < H.draft, acc i ≤ 1)
    (hmode : p.enableDraft = false → ∀ i < H.draft, acc i = 0)
    (pass : upper teacher student.net (p.seqLen-1) data ≤ p.klCeiling) :
    ResourceBounds H (deriveMeter H p h) (p.seqLen-1) p.batchSize acc b ∧
    Balances H p h ∧ loss teacher student.net (p.seqLen-1) data ≤ p.klCeiling := by
  obtain ⟨a,b',_,_,e⟩ := EX08 p h teacher student data vld align b acc hb hl hu hmode
  exact ⟨a,b',e.trans pass⟩
/-- Shift a network's terminal logit bias uniformly by constant `b`. -/
def addBias (b : ℝ) : Net d v L := { T with bias := (fun _ => b) + T.bias }
private theorem hiddenBias (b : ℝ) (j : ℕ) : evalHidden (addBias T b) c j = evalHidden T c j := by
  have e : evalRails (addBias T b) c j = evalRails T c j := by
    induction j with
    | zero => rfl
    | succ j ih =>
      by_cases h : j < L
      · rw [nextRails _ _ _ h, nextRails T _ _ h, ih]; funext u
        have hmix : mixStep (addBias T b) c ⟨j, h⟩ (evalRails T c j) u = mixStep T c ⟨j, h⟩ (evalRails T c j) u := by
          unfold mixStep; by_cases hr : 1 < T.rails
          · rw [dite_eq_left (show 1 < (addBias T b).rails from hr), dite_eq_left hr]; rfl
          · rw [dite_eq_right (show ¬ 1 < (addBias T b).rails from hr), dite_eq_right hr]; rfl
        have hsp : (addBias T b).spec = T.spec := rfl; simp only [advance, hmix, hsp]; rfl
      · rw [stopRails _ _ _ h, stopRails T _ _ h, ih]
  unfold evalHidden; rw [e]; rfl
/-- Joint linear readout map `(h, bias) ↦ T.head h + bias`. -/
def jointRead (T : Net d v L) : (RVec d × RVec v) →+ RVec v where
  toFun x := lin T.head x.1 + x.2
  map_zero' := by simp
  map_add' x y := by simp only [Prod.fst_add, Prod.snd_add, map_add]; abel
/-- Zero KL is equivalent to constant total shift and equality of token distributions. -/
theorem EX10 (hv : 0 < v) :
    (klSoftmax (evalLogits T c t) (evalLogits S c t) = 0 ↔
      ∃ b : ℝ, ∀ i, (outputDefect T S c t + ∑ j, src T S c t j) i = b) ∧
    (klSoftmax (evalLogits T c t) (evalLogits S c t) = 0 ↔ semantics T c t = semantics S c t) ∧
    (∀ b, semantics T c t = semantics (addBias T b) c t ∧
      klSoftmax (evalLogits T c t) (evalLogits (addBias T b) c t) = 0) := by
  have same (U : Net d v L) : klSoftmax (evalLogits T c t) (evalLogits U c t) = 0 ↔
      semantics T c t = semantics U c t := by
    refine ⟨fun h0 => ?_, fun hs => ?_⟩
    · obtain ⟨a, ha⟩ := (zeroKLIffShift hv _ _).mp h0
      unfold semantics; rw [show evalLogits U c t = fun i => a + evalLogits T c t i from funext ha, Sub5.gauge]
    · have hs' : softmaxVec (evalLogits T c t) = softmaxVec (evalLogits U c t) := hs
      unfold klSoftmax; rw [← hs']; exact (zeroKLIffShift hv _ _).mpr (shiftEquivalence.refl _)
  refine ⟨?_, same S, fun b => ?_⟩
  · let x := (evalHidden S c L t, T.bias); let y := (evalHidden T c L t, T.bias); let u := outputDefect T S c t
    have a : jointRead T x + u = evalLogits S c t := by
      change lin T.head _ + T.bias + outputDefect T S c t = _; simp only [evalLogits, outputDefect, AddMonoidHom.sub_apply]; abel
    have b : jointRead T (x-y) = ∑ j, src T S c t j := by
      have e := add_right_cancel (EX06 T S c t).2
      change lin T.head (evalHidden S c L t - evalHidden T c L t) + (T.bias - T.bias) = _; rw [sub_self, add_zero]; exact e
    have g := twoHopZero hv (fun _ => y) id (fun z => z + u) id (jointRead T) x
    simp only [id_eq, b] at g; rw [a, show evalLogits S c t - jointRead T x = u by rw [← a]; abel] at g; exact g
  · have hz : klSoftmax (evalLogits T c t) (evalLogits (addBias T b) c t) = 0 := by
      apply (zeroKLIffShift hv _ _).mpr; refine ⟨b, fun i => ?_⟩
      unfold evalLogits; rw [hiddenBias, show (addBias T b).head = T.head by by_cases h : T.tied = false <;> simp [Net.head, addBias, h]]
      simp only [addBias, Pi.add_apply]; ring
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
/-- Opposite Fisher directions cancel while duplication amplifies error. -/
theorem EX11 (hv : 0 < v) (z a : RVec v) (ha : 0 < softmaxVar z a) :
    fisherPair z a (-a) := by
  have mean : softmaxMean z (-a) = -softmaxMean z a := by simp [softmaxMean, sum_neg_distrib]
  have neg : softmaxVar z (-a) = softmaxVar z a := by
    unfold softmaxVar; rw [mean]; exact sum_congr rfl fun i _ => by simp only [Pi.neg_apply]; ring
  have cv : covar z a (-a) = -softmaxVar z a := by
    unfold covar softmaxVar; rw [mean, ← sum_neg_distrib]
    exact sum_congr rfl fun i _ => by simp only [Pi.neg_apply]; ring
  have pos (u : RVec v) (hu : 0 < softmaxVar z u) : 0 < klSoftmax z (z+u) :=
    (mul_pos (posPhi _) hu).trans_le (sharpSandwich hv z u _ (EX07 u).2).1
  have hb := neg.symm ▸ ha; have h1 := pos a ha; have h2 := pos (-a) hb
  have h0 : klSoftmax z z = 0 := (zeroKLIffShift hv _ _).mpr (shiftEquivalence.refl _)
  have v0 : softmaxVar z 0 = 0 := by simp [softmaxVar, softmaxMean]
  refine ⟨ha,hb,by linarith,?_,?_,h1,h2,?_,?_⟩ <;> rw [add_neg_cancel] <;> simp only [v0, add_zero, h0] <;> linarith
/-- Construct a `1 × 1` scalar matrix. -/
def scalar (a : ℝ) : Rect 1 1 := Matrix.of fun _ _ => a
/-- Concrete `1 × 1` rank-1 `Delta` witness block. -/
def tinyD : Delta 1 1 := ⟨fun _ => 1,fun _ => 1,fun _ => 1,1,1,1⟩
/-- Concrete `1 × 1` exact `Read` witness block. -/
def tinyR : Read 1 := ⟨.full,1,1⟩
/-- Concrete `1 × 1` SwiGLU `Feature` witness block calibrated so `swigluOut` at `4` equals `16 * a`. -/
def tinyFeature (a : ℝ) : Feature 1 1 := ⟨1, 1, scalar (4 * a / V67.siluAct 4)⟩
/-- Two-parameter `3`-stage executable witness network (`Delta + Read + Feature`) on `d = 1, v = 2`. -/
def tiny (a b : ℝ) : Net 1 2 3 :=
  directNet 1 (Matrix.of (fun _ _ => 1))
    ![Stage.delta 1 tinyD, Stage.readKV 0 tinyR, Stage.feature 1 (tinyFeature a)]
    (Matrix.of (fun i _ => ![(1:ℝ),-1] i)) ![-20+b,20-b] 1 true
/-- Structurally ready `HubSpec` realized by `tiny a b`. -/
def tinySpec : HubSpec := ⟨1,1,2,1,[.delta 1 1 1 1,.readKV .full,denseFF 1 1],[],
  false,2,[],0,1,true⟩
/-- Certified `HubModel tinySpec` packaging `tiny a b`. -/
def tinyModel (a b : ℝ) : HubModel tinySpec := ⟨tiny a b, rfl, by decide, rfl⟩
/-- Constant-zero context on vocabulary size `2`. -/
def prompt : Context 2 := fun _ => 0
/-- Evaluated logits of `tiny a b` at position `0` on `prompt`. -/
def tinyLogits (a b : ℝ) := evalLogits (tiny a b) prompt 0
/-- Symmetric two-logit perturbation vector `![x, -x]`. -/
def noise (x : ℝ) : RVec 2 := ![x,-x]
private theorem tinyStep (a b : ℝ) : evalHidden (tiny a b) prompt 3 0 0 = 4 + 16 * a := by
  have d1 : evalHidden (tiny a b) prompt 1 0 0 = 2 := by
    let u : Stream 1 := fun _ _ => 1
    change u 0 0 + deltaMap tinyD u 0 (u 0) (u 0) 0 = _
    norm_num [u, deltaMap, prior, write, tinyD, deltaStep, matVec, lin,
      Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have d2 : evalHidden (tiny a b) prompt 2 0 0 = 4 := by
    let u := evalHidden (tiny a b) prompt 1
    let z := fun i => lin (1 : Rect 1 1) (u i)
    change u 0 0 + readMap tinyR (z,z) 0 (u 0) 0 = 4
    norm_num [u, z, readMap, tinyR, lin, exactRead, range_one, alpha, d1, (Real.exp_pos _).ne']
  have hs4 : V67.siluAct 4 ≠ 0 := by unfold V67.siluAct; positivity
  let x := evalHidden (tiny a b) prompt 2 0
  change x 0 + swigluOut (tinyFeature a) x 0 = _
  simp [swigluOut, tinyFeature, scalar, lin, Matrix.mulVec, dotProduct, x, d2, V67.swigluScalar]
  field_simp [hs4]; ring
/-- Closed form of the three-stage witness logits. -/
theorem tinyFormula (a b : ℝ) : tinyLogits a b = noise (16 * (a-1) + b) := by
  let x := evalHidden (tiny a b) prompt 3 0
  have hx : x 0 = 4 + 16 * a := tinyStep a b
  change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + ![-20+b,20-b] = _
  funext i
  fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx, noise] <;> ring
/-- Separate the witness feature contribution from its output bias. -/
theorem tinySources (a b : ℝ) :
    src (tiny 1 0) (tiny a b) prompt 0 = ![0,0,0,noise (16*(a-1))] ∧
    outputDefect (tiny 1 0) (tiny a b) prompt 0 = noise b := by
  let U := tiny 1 0
  let V := tiny a b
  have ho : outputDefect U V prompt 0 = noise b := by
    unfold outputDefect; rw [show V.head = U.head from rfl, sub_self, AddMonoidHom.zero_apply, zero_add]
    change ![-20+b,20-b] - ![(-20:ℝ)+0,20-0] = noise b; funext i; fin_cases i <;> simp [noise]
  have e0 : err U V prompt 0 0 = 0 := sub_self _
  have e1 : err U V prompt 0 1 = 0 := sub_self _
  have e2 : err U V prompt 0 2 = 0 := sub_self _
  have gone (j : Fin 3) (a0 : err U V prompt 0 j.val = 0)
      (a1 : err U V prompt 0 (j.val+1) = 0) : src U V prompt 0 j.succ = 0 := by
    have r := EX04 U V prompt 0 _ j.isLt; rw [a0, a1, map_zero, zero_add] at r
    simp only [src,sources,Fin.cases_succ,← r,map_zero]
  have s0 : src U V prompt 0 0 = 0 := by simp only [src,sources,Fin.cases_zero,e0,map_zero]
  have s1 : src U V prompt 0 1 = 0 := gone 0 e0 e1
  have s2 : src U V prompt 0 2 = 0 := gone 1 e1 e2
  have s3 : src U V prompt 0 3 = noise (16*(a-1)) := by
    have eq := (EX06 U V prompt 0).1; rw [(EX06 U V prompt 0).2, ho] at eq
    change tinyLogits a b = tinyLogits 1 0 + ((∑ j, src U V prompt 0 j) + noise b) at eq
    rw [tinyFormula, tinyFormula] at eq
    have sum4 (f : Fin 4 → RVec 2) : (∑ i, f i) = f 0 + (f 1 + (f 2 + f 3)) := by simp [Fin.sum_univ_succ]
    rw [sum4,s0,s1,s2,zero_add,zero_add,zero_add] at eq
    funext i; have he := congrFun eq i; fin_cases i <;> simp [noise] at he ⊢ <;> linarith!
  refine ⟨?_,ho⟩; change src U V prompt 0 = _; funext i; fin_cases i <;> first | exact s0 | exact s1 | exact s2 | exact s3
/-- Unit-weight single-context sample on `prompt`. -/
def tinyData : Sample 2 0 := ⟨fun _ => prompt,fun _ => 1,fun _ => zero_le_one,by simp⟩
/-- An exact algebraic cancellation in the witness satisfies the resource and accuracy conditions. -/
theorem EX12 (vld : Valid p h) (hd : p.kvDimPerBank = 2) (hgp : 8 ≤ p.groupPrice) (ht : p.seqLen = 1) :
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
  obtain ⟨rs,rb,_⟩ := EX08 p h U (tinyModel (17/16) (-1)) tinyData vld ⟨hd, fun _ => hgp, fun h0 => absurd h0 (by decide)⟩
    (fun _ => 0) (fun _ => 0) (fun _ _ => le_rfl) (fun _ _ => le_rfl) (fun _ _ => zero_le_one) (fun _ _ _ => rfl)
  rw [ht, Nat.sub_self] at rs
  have hz : z = 0 := by unfold z; rw [tinyFormula]; funext i; fin_cases i <;> norm_num [noise]
  have ha : a = noise 1 := by unfold a U V; rw [(tinySources ..).1]; norm_num
  have hb : b = -a := by unfold b U V; rw [(tinySources ..).2, ha]; funext i; fin_cases i <;> norm_num [noise]
  have eq : evalLogits U prompt 0 = evalLogits V prompt 0 := by
    change tinyLogits 1 0 = tinyLogits (17/16) (-1); rw [tinyFormula, tinyFormula]; norm_num
  have var : softmaxVar z a = 1 := by rw [hz,ha]; norm_num [softmaxVar,softmaxMean,softmaxVec,Fin.sum_univ_two,noise]
  have h0 : loss U V 0 tinyData = 0 := by
    have kl := (EX10 U V prompt 0 (by decide)).2.1.mpr (congrArg softmaxVec eq); simp [loss,tinyData,kl]
  refine ⟨hz, ha, hb, by rw [hz, ha, zero_add, tinyFormula]; norm_num,
    by rw [hz, hb, ha, zero_add, tinyFormula]; funext i; fin_cases i <;> norm_num [noise],
    var, by rw [hz, hb, ha]; norm_num [softmaxVar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise],
    by rw [hz, hb, ha]; norm_num [covar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise],
    by rw [hb]; exact EX11 (by decide) z a (by rw [var]; norm_num),
    congrArg softmaxVec eq, h0, h0.le.trans vld.eps, rs, rb⟩
private theorem flipNoise (a : ℝ) :
    klSoftmax 0 (noise a) = klSoftmax 0 (noise (-a)) := by
  simp [klSoftmax, softmaxVec, noise, Fin.sum_univ_two, add_comm]
/-- Partial cancellation leaves a strictly positive residual variance. -/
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
  have hz : z = 0 := by unfold z; rw [tinyFormula]; funext i; fin_cases i <;> norm_num [noise]
  have ha : a = noise 1 := by unfold a; rw [tinyFormula]; norm_num
  have hb : b = noise (-(1/2)) := by unfold b; rw [tinyFormula]; norm_num
  have hq : q = noise (1/2) := by unfold q; rw [tinyFormula]; norm_num
  rw [hz, ha, hb, hq]
  have pos (x : ℝ) (hx : 0 < x) : 0 < klSoftmax 0 (noise x) := by
    have v0 : 0 < softmaxVar 0 (noise x) := by
      norm_num [softmaxVar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]; positivity
    simpa [zero_add] using (EX11 (by decide) 0 (noise x) v0).2.2.2.2.2.1
  have p1 := pos 1 zero_lt_one; have p2 := pos (1/2) (by norm_num)
  rw [← flipNoise]
  refine ⟨by funext i; fin_cases i <;> norm_num [noise], ?_, ?_, ?_, ?_, p1, p2, p2, by linarith⟩
  all_goals norm_num [softmaxVar, covar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]
/-- Uniform execution certificate for the two-parameter family. -/
theorem tinyCompileFamily (vld : Valid p h) (hd : p.kvDimPerBank = 2) (hgp : 8 ≤ p.groupPrice)
    (ht : p.seqLen = 1) (a b : ℝ) :
    let U := tiny 1 0
    let V := tiny a b
    let g := 16 * (a-1) + b
    ResourceBounds tinySpec (deriveMeter tinySpec p h) 0 p.batchSize (fun _ => 0) (fun _ => 0) ∧
    Balances tinySpec p h ∧
    lower U V 0 tinyData ≤ loss U V 0 tinyData ∧
    loss U V 0 tinyData ≤ min (upper U V 0 tinyData) (g^2 / 2) := by
  intro U V g
  obtain ⟨rs,rb,_,lo,hi⟩ := EX08 p h U (tinyModel a b) tinyData vld ⟨hd, fun _ => hgp, fun h0 => absurd h0 (by decide)⟩
    (fun _ => 0) (fun _ => 0) (fun _ _ => le_rfl) (fun _ _ => le_rfl) (fun _ _ => zero_le_one) (fun _ _ _ => rfl)
  rw [ht, Nat.sub_self] at rs lo hi
  refine ⟨rs, rb, lo, le_min hi ?_⟩
  have hz : tinyLogits 1 0 = 0 := by rw [tinyFormula]; funext i; fin_cases i <;> norm_num [noise]
  have hk : loss U V 0 tinyData = klSoftmax 0 (noise g) := by
    simp [loss, tinyData]; change klSoftmax (tinyLogits 1 0) (tinyLogits a b) = _; rw [hz, tinyFormula]
  rw [hk]
  obtain ⟨nn, bd, _, _, _, kl, _⟩ := logit_oscillation_ce_tv_kl_cert (V := 2) (by decide) 0 (noise g)
  have sqb := pow_le_pow_left₀ nn (bd (ε := |g|) (by intro i; fin_cases i <;> simp [noise])) 2
  rw [mul_pow, sq_abs] at sqb; linarith
/-- Rank-1 `Delta` stage with configurable output scale `s` for multi-stage propagation witnesses. -/
def tinyDeltaOut (s : ℝ) : Delta 1 1 := ⟨fun _ => 1, fun _ => 1, fun _ => 1, 1, 1, scalar s⟩
/-- Two-parameter executable witness network realizing multi-stage propagated Gram cancellation. -/
def tinyProp (s f : ℝ) : Net 1 2 3 :=
  directNet 1 (Matrix.of (fun _ _ => 1))
    ![Stage.delta 1 (tinyDeltaOut s), Stage.readKV 0 tinyR, Stage.feature 1 (tinyFeature f)]
    (Matrix.of (fun i _ => ![(1:ℝ),-1] i)) ![-20, 20] 1 true
/-- Certified `HubModel tinySpec` packaging `tinyProp s f`. -/
def tinyPropModel (s f : ℝ) : HubModel tinySpec := ⟨tinyProp s f, rfl, by decide, rfl⟩
private theorem tinyPropHidden (s f : ℝ) :
    evalHidden (tinyProp s f) prompt 1 0 0 = 1 + s ∧
    evalHidden (tinyProp s f) prompt 2 0 0 = 2 * (1 + s) ∧
    evalHidden (tinyProp s f) prompt 3 0 0 =
      2 * (1 + s) + (4 * f / V67.siluAct 4) * (V67.siluAct (2 * (1 + s)) * (2 * (1 + s))) := by
  have d1 : evalHidden (tinyProp s f) prompt 1 0 0 = 1 + s := by
    let u : Stream 1 := fun _ _ => 1
    change u 0 0 + deltaMap (tinyDeltaOut s) u 0 (u 0) (u 0) 0 = _
    norm_num [u, deltaMap, prior, write, tinyDeltaOut, scalar, deltaStep,
      matVec, lin, Matrix.mulVec, Matrix.mul_apply, dotProduct, Fin.sum_univ_one, List.finRange]
  have d2 : evalHidden (tinyProp s f) prompt 2 0 0 = 2 * (1 + s) := by
    let u := evalHidden (tinyProp s f) prompt 1
    let z := fun i => lin (1 : Rect 1 1) (u i)
    change u 0 0 + readMap tinyR (z,z) 0 (u 0) 0 = 2 * (1 + s)
    simp [u, z, readMap, tinyR, lin, exactRead, range_one, alpha, d1, (Real.exp_pos _).ne']; ring
  refine ⟨d1, d2, ?_⟩
  let x := evalHidden (tinyProp s f) prompt 2 0
  change x 0 + swigluOut (tinyFeature f) x 0 = _
  simp [swigluOut, tinyFeature, scalar, lin, Matrix.mulVec, dotProduct, x, d2, V67.swigluScalar]
/-- Three nonzero propagated sources under authentic SwiGLU cancel in the full signed Gram sum. -/
theorem propagatedGramCancellation :
    let r := V67.siluAct 4 / V67.siluAct 3
    let κ := 1 + (17 / 3 : ℝ) * r
    let U := tinyProp 1 1
    let V := tinyProp (1/2) ((17 / 12 : ℝ) * r)
    let z := evalLogits U prompt 0
    let a := src U V prompt 0
    z = 0 ∧ outputDefect U V prompt 0 = 0 ∧
    a 0 = 0 ∧ a 1 = noise (-(κ / 2)) ∧ a 2 = noise (-(κ / 2)) ∧ a 3 = noise κ ∧
    0 < softmaxVar z (a 1) ∧ 0 < softmaxVar z (a 2) ∧ 0 < softmaxVar z (a 3) ∧
    covar z (a 1) (a 3) < 0 ∧ covar z (a 2) (a 3) < 0 ∧
    gram z a = 0 ∧ gram z a < ∑ j, softmaxVar z (a j) ∧
    upper U V 0 tinyData = 0 ∧ loss U V 0 tinyData = 0 := by
  intro r κ U V z a
  have hs3 : 0 < V67.siluAct 3 := by unfold V67.siluAct; positivity
  have hs4 : 0 < V67.siluAct 4 := by unfold V67.siluAct; positivity
  have hκ : 0 < κ := by dsimp only [κ, r]; positivity
  obtain ⟨u1, u2, u3⟩ := tinyPropHidden 1 1
  obtain ⟨v1, v2, v3⟩ := tinyPropHidden (1/2) ((17 / 12 : ℝ) * r)
  have hu2 : evalHidden U prompt 2 0 0 = 4 := by linarith
  have hu3 : evalHidden U prompt 3 0 0 = 20 := by rw [u3]; norm_num; field_simp [hs4.ne']; ring
  have hv3 : evalHidden V prompt 3 0 0 = 20 := by rw [v3]; dsimp only [r]; norm_num; field_simp [hs3.ne', hs4.ne']; ring
  have hz : z = 0 := by
    let x := evalHidden U prompt 3 0; have hx : x 0 = 20 := hu3
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + ![-20, 20] = 0
    funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx]
  have hzv : evalLogits V prompt 0 = 0 := by
    let x := evalHidden V prompt 3 0; have hx : x 0 = 20 := hv3
    change lin (Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i)) x + ![-20, 20] = 0
    funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hx]
  have ho : outputDefect U V prompt 0 = 0 := by
    unfold outputDefect; rw [show V.head = U.head from rfl, show V.bias = U.bias from rfl, sub_self, sub_self, AddMonoidHom.zero_apply, add_zero]
  have e0 : err U V prompt 0 0 = 0 := sub_self _
  have ha0 : a 0 = 0 := by simp only [a, src, sources, Fin.cases_zero, e0, map_zero]
  have he1 : err U V prompt 0 1 0 = -(1/2) := by change evalHidden V prompt 1 0 0 - evalHidden U prompt 1 0 0 = -(1/2); linarith
  have he2 : err U V prompt 0 2 0 = -1 := by change evalHidden V prompt 2 0 0 - evalHidden U prompt 2 0 0 = -1; linarith
  have he3 : err U V prompt 0 3 = 0 := by funext i; fin_cases i; change evalHidden V prompt 3 0 0 - evalHidden U prompt 3 0 0 = 0; linarith
  have hJ2 : ∀ x : RVec 1, J U V prompt 0 2 x 0 = κ * x 0 := fun x => by
    let y := evalHidden U prompt 2 0
    have hstage : V.stages ⟨2, by decide⟩ = Stage.feature 1 (tinyFeature ((17/12) * r)) := rfl
    change (if hj : 2 < 3 then linearPart (evalHidden V prompt 2) 0 y (V.stages ⟨2, hj⟩) else AddMonoidHom.id _) x 0 = κ * x 0
    simp only [show (2:ℕ) < 3 by decide, dite_eq_left]; rw [hstage]
    simp [linearPart, tangent, tinyFeature, scalar, lin, Matrix.mulVec, dotProduct, y, hu2]
    dsimp only [κ]; field_simp [hs4.ne']; ring
  have hS2 : ∀ x : RVec 1, suffixMap U V prompt 0 2 x 0 = κ * x 0 := fun x => by rw [(EX05 U V prompt 0).1 2 (by decide), (EX05 U V prompt 0).2]; exact hJ2 x
  have hS1 : ∀ x : RVec 1, suffixMap U V prompt 0 1 x 0 = κ * x 0 := fun x => by
    rw [(EX05 U V prompt 0).1 1 (by decide), show J U V prompt 0 1 x = x by simp [J, show (1:ℕ) < 3 by decide, V, tinyProp, directNet, linearPart]]; exact hS2 x
  have hdr0 : (defect U V prompt 0 0 + remVec U V prompt 0 0) 0 = -(1/2) := by
    have r0 := EX04 U V prompt 0 0 (by decide); rw [e0, map_zero] at r0
    have h0 := congrFun r0 0; simp only [Pi.add_apply, zero_add] at h0 ⊢; linarith
  have hdr1 : (defect U V prompt 0 1 + remVec U V prompt 0 1) 0 = -(1/2) := by
    have r1 := EX04 U V prompt 0 1 (by decide)
    rw [show J U V prompt 0 1 (err U V prompt 0 1) = err U V prompt 0 1 by simp [J, show (1:ℕ) < 3 by decide, V, tinyProp, directNet, linearPart]] at r1
    have h1 := congrFun r1 0; simp only [Pi.add_apply] at h1 ⊢; linarith
  have headNoise : ∀ x : RVec 1, lin U.head x = noise (x 0) := fun x => by
    funext i; fin_cases i <;> simp [U, tinyProp, Net.head, directNet, fullLex, Lexicon.mat, lin, Matrix.mulVec, dotProduct, noise]
  have ha1 : a 1 = noise (-(κ / 2)) := by change lin U.head (suffixMap U V prompt 0 1 (defect U V prompt 0 0 + remVec U V prompt 0 0)) = _; rw [headNoise, hS1, hdr0]; congr 1; ring
  have ha2 : a 2 = noise (-(κ / 2)) := by change lin U.head (suffixMap U V prompt 0 2 (defect U V prompt 0 1 + remVec U V prompt 0 1)) = _; rw [headNoise, hS2, hdr1]; congr 1; ring
  have ha3 : a 3 = noise κ := by
    have eq := (EX06 U V prompt 0).2; rw [ho, add_zero] at eq
    have ht0 : total U V prompt 0 = 0 := by unfold total; rw [he3, map_zero, ho, add_zero]
    rw [ht0] at eq
    have sum4 : (∑ j, a j) = a 0 + (a 1 + (a 2 + a 3)) := by simp [Fin.sum_univ_succ]
    change 0 = ∑ j, a j at eq; rw [sum4, ha0, ha1, ha2, zero_add] at eq
    funext i; have hi := congrFun eq i; fin_cases i <;> simp [noise] at hi ⊢ <;> linarith! only [hi]
  have hcov (x y : ℝ) : covar 0 (noise x) (noise y) = x * y := by
    simp only [covar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise, Matrix.cons_val_zero,
      Matrix.cons_val_one, Pi.zero_apply, Real.exp_zero]; ring
  have hvar (x : ℝ) : softmaxVar 0 (noise x) = x ^ 2 := by
    simp only [softmaxVar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise, Matrix.cons_val_zero,
      Matrix.cons_val_one, Pi.zero_apply, Real.exp_zero]; ring
  have ha0' : a 0 = noise 0 := ha0.trans (by funext i; fin_cases i <;> simp [noise])
  have hf4 (f : Fin (3 + 1) → ℝ) : (∑ j, f j) = f 0 + f 1 + f 2 + f 3 := by
    simpa [add_assoc] using Fin.sum_univ_four f
  have hgram : gram z a = 0 := by
    unfold gram; simp only [hf4, hz, ha0', ha1, ha2, ha3, hcov]; ring
  have hloss : loss U V 0 tinyData = 0 := by
    simp only [loss, tinyData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul]
    change klSoftmax z (evalLogits V prompt 0) = 0; rw [hz, hzv]
    exact (zeroKLIffShift (by decide : 0 < 2) 0 0).mpr (shiftEquivalence.refl _)
  have hup : upper U V 0 tinyData = 0 := by
    have ht0 : total U V prompt 0 = 0 := by unfold total; rw [he3, map_zero, ho, add_zero]
    have hle0 : upper U V 0 tinyData ≤ 0 := by
      unfold upper; apply le_trans (min_le_right _ _)
      simp only [tinyData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul]
      change phi (radius (total U V prompt 0)) * (Real.sqrt (gram z a) + Real.sqrt (softmaxVar z (outputDefect U V prompt 0)))^2 ≤ 0
      rw [hgram, ho]; simp [softmaxVar, softmaxMean]
    have hge0 : 0 ≤ upper U V 0 tinyData := by
      unfold upper; simp only [tinyData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul]
      refine le_min (le_min (by change 0 ≤ phi (radius (total U V prompt 0)) * softmaxVar z (total U V prompt 0); rw [ht0]; simp [softmaxVar, softmaxMean]) ?_)
        (by change 0 ≤ phi (radius (total U V prompt 0)) * (Real.sqrt (gram z a) + Real.sqrt (softmaxVar z (outputDefect U V prompt 0)))^2; rw [hgram, ho]; simp [softmaxVar, softmaxMean])
      rw [ht0]; have hr : (0 : ℝ) < radius (0 : RVec 2) := (EX07 _).1
      have hx : 0 < (Real.exp (radius (0 : RVec 2)) - 1) / radius (0 : RVec 2) := div_pos (by linarith [Real.add_one_lt_exp hr.ne']) hr
      have hinv := Real.log_le_sub_one_of_pos (inv_pos.mpr hx); rw [Real.log_inv, inv_div] at hinv; linarith
    linarith
  have hsumv : (∑ j, softmaxVar z (a j)) = (κ / 2)^2 + (κ / 2)^2 + κ^2 := by simp only [hf4, hz, ha0', ha1, ha2, ha3, hvar]; ring
  refine ⟨hz, ho, ha0, ha1, ha2, ha3, by rw [hz, ha1, hvar, neg_sq]; positivity,
    by rw [hz, ha2, hvar, neg_sq]; positivity, by rw [hz, ha3, hvar]; positivity,
    by rw [hz, ha1, ha3, hcov]; nlinarith, by rw [hz, ha2, ha3, hcov]; nlinarith,
    hgram, by rw [hgram, hsumv]; positivity, hup, hloss⟩
/-- Five-tier provenance lattice ranking constraint evidence from `proved` to `unavailable`. -/
inductive ConstraintProvenance where
  | proved
  | measured_hw
  | sampled_eval
  | analytical_estimate
  | unavailable
  deriving DecidableEq, Repr
/-- Reconstruct a provenance label from its constructor index. -/
add_decl_doc ConstraintProvenance.ofNat_ctorIdx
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
/-- Combining evidence takes the maximum provenance loss. -/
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
  /-- The vocabulary is nonempty. -/
  hv : 0 < v
/-- Empirical sampled-evaluation quality record tied to a specific `EvalRequest` and `HubSpec`. -/
structure SampledQuality {d v L n : ℕ} (req : EvalRequest d v L n) (H : HubSpec) where
  /-- Measured empirical loss on the evaluation sample. -/
  empiricalLoss : ℝ
  /-- Nonnegative weights or evaluation loss. -/
  nonneg : 0 ≤ empiricalLoss
  /-- Number of evaluated samples. -/
  sampleCount : ℕ
  /-- At least one evaluation. -/
  samplePos : 0 < sampleCount
  /-- Opaque identifier for the empirical evaluation run. -/
  evalTag : String
  /-- A nonempty evaluation identifier. -/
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
      (align : Aligned req.policy H)
/-- Extract the student `ExecutionIdentity` bound to a `QualityEvidence` witness. -/
def QualityEvidence.execId {d v L n : ℕ} {req : EvalRequest d v L n} {H : HubSpec} :
    QualityEvidence req H → ExecutionIdentity req H
  | .certified hd hv hL student _ => .executable hd hv hL student
  | .sampled _ rec _ => .sampledModel rec.evalTag rec.evalTagNonempty
/-- Extract the true or empirically measured loss associated with a `QualityEvidence` witness. -/
def QualityEvidence.loss {d v L n : ℕ} {req : EvalRequest d v L n} {H : HubSpec} :
    QualityEvidence req H → ℝ
  | .certified hd hv hL student _ =>
      Chord.V80.ExecutableHub.loss req.teacher (student.net.cast hd hv hL) (req.policy.seqLen - 1) req.data
  | .sampled _ rec _ => rec.empiricalLoss
/-- Extract the certified loss value compared against `req.policy.klCeiling`. -/
def QualityEvidence.certifiedValue {d v L n : ℕ} {req : EvalRequest d v L n} {H : HubSpec} :
    QualityEvidence req H → ℝ
  | .certified hd hv hL student _ =>
      upper req.teacher (student.net.cast hd hv hL) (req.policy.seqLen - 1) req.data
  | .sampled _ rec _ => rec.empiricalLoss
/-- Extract the `ConstraintProvenance` tag of a `QualityEvidence` witness. -/
def QualityEvidence.tag {d v L n : ℕ} {req : EvalRequest d v L n} {H : HubSpec} :
    QualityEvidence req H → ConstraintProvenance
  | .certified .. => proved
  | .sampled .. => sampled_eval
/-- Convert a `QualityEvidence` witness into a `TaggedConstraint ℝ` against `klCeiling`. -/
def QualityEvidence.test {d v L n : ℕ} {req : EvalRequest d v L n} {H : HubSpec}
    (q : QualityEvidence req H) : TaggedConstraint ℝ :=
  ⟨q.certifiedValue, req.policy.klCeiling, q.tag⟩
/-- The certified value bounds the loss under a valid deployment. -/
theorem QualityEvidence.loss_le_certifiedValue {d v L n : ℕ} {req : EvalRequest d v L n}
    {H : HubSpec} (vld : Valid req.policy req.hardware) (q : QualityEvidence req H) :
    q.loss ≤ q.certifiedValue := by
  cases q with
  | certified hd hv hL student align =>
    cases hd; cases hv; cases hL
    exact (EX08 req.policy req.hardware req.teacher student req.data vld align
      (fun _ => 0) (fun _ => 0) (fun _ _ => le_rfl) (fun _ _ => le_rfl)
      (fun _ _ => zero_le_one) (fun _ _ _ => rfl)).2.2.2.2
  | sampled _ _ _ => exact le_rfl
/-- Hardware latency measurement bound to the exact `(req, H, id)` execution identity,
    requiring both physical roofline consistency and external oracle attestation. -/
structure HardwareMeasurement {d v L n : ℕ} (req : EvalRequest d v L n)
    (oracle : HardwareOracle req) (H : HubSpec) (id : ExecutionIdentity req H) where
  /-- Measured wall-clock latency in nanoseconds. -/
  measuredNs : ℕ
  /-- Number of timed hardware measurement samples. -/
  samples : ℕ
  /-- At least one observation. -/
  samplesPos : 0 < samples
  /-- Latency respects both throughput floors. -/
  physicallyConsistent : (deriveLedger H req.policy req.hardware).rooflineNs ≤ measuredNs
  /-- Device identifier recorded by the hardware profiler. -/
  deviceTag : String
  /-- A nonempty device identifier. -/
  deviceNonempty : deviceTag ≠ ""
  /-- The oracle attests to this exact execution. -/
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
/-- Eligibility implies the complete workload and measurement guarantee. -/
theorem DL11 {d v L n : ℕ} (req : EvalRequest d v L n) (oracle : HardwareOracle req)
    (vld : Valid req.policy req.hardware) (c : Candidate req oracle) (hc : Eligible req oracle c) :
    Guarantee req oracle c := by
  obtain ⟨_, r, ⟨q, m, a⟩, tc, htc, htcp⟩ := hc
  cases hl : c.latency with
  | analyticalOnly => simp [report, hl] at htc
  | unavailable => simp [report, hl] at htc
  | measured hm =>
    simp only [report, hl, Option.some.injEq] at htc; subst htc
    have hloss : c.loss ≤ req.policy.klCeiling := (c.quality.loss_le_certifiedValue vld).trans q
    refine ⟨vld, r, hloss, fun hd hv hL student align hq => by
        have hloss' : c.quality.loss ≤ req.policy.klCeiling := hloss; rwa [hq] at hloss',
      (le_min_iff.mp m).1, (le_min_iff.mp m).2, a,
      ⟨hm, hl, hm.externalAttestation, hm.physicallyConsistent, htcp⟩, by
        simp only [report, hl, Audit.weakest, strengthLoss_worst]
        change max (strengthLoss c.quality.tag) (max 0 (max 0 1)) = max (strengthLoss c.quality.tag) 1; omega⟩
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
/-- A minimum positive price over feasible candidates is Pareto optimal. -/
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
  refine ⟨i, hi, DL11 req oracle vld _ he,
    (DL04 _ req.policy req.hardware vld he.2.1 (fun _ => 0) (fun _ => 0)
      (fun _ _ => le_rfl) (fun _ _ => le_rfl) (fun _ _ => zero_le_one) (fun _ _ _ => rfl)).2, hmin,
    positivePrice _ _ ⟨i, hi, rfl⟩ w hw ?_⟩
  rintro _ ⟨j, hj, rfl⟩
  exact hmin j hj
/-- Single-layer `Delta` witness spec for two-token regression tests. -/
def twoTokSpec : HubSpec :=
  ⟨1, 1, 2, 0, [.delta 1 1 1 1], [], false, 2, [], 0, 1, true⟩
/-- Concrete single-layer teacher network for two-token workload-mismatch regression tests. -/
def twoTokTeacher : Net 1 2 1 :=
  directNet 0 (Matrix.of (fun _ _ => 0)) ![Stage.delta 1 tinyD]
    (Matrix.of (fun i _ => ![(1:ℝ),-1] i)) 0 1 true
/-- Concrete single-layer student network for two-token workload-mismatch regression tests. -/
def twoTokStudentNet : Net 1 2 1 :=
  directNet 0 (Matrix.of (fun i _ => ![(0:ℝ), 1] i)) ![Stage.delta 1 tinyD]
    (Matrix.of (fun i _ => ![(1:ℝ),-1] i)) 0 1 true
/-- Certified `HubModel twoTokSpec` packaging `twoTokStudentNet`. -/
def twoTokStudent : HubModel twoTokSpec := ⟨twoTokStudentNet, rfl, by decide, rfl⟩
/-- Single-layer rank-2 `Delta` spec for cross-student hardware receipt rejection tests. -/
def twoTokRank2Spec : HubSpec :=
  ⟨1, 1, 2, 0, [.delta 2 1 1 1], [], false, 2, [], 0, 1, true⟩
/-- Concrete rank-2 `Delta` stage for cross-student regression tests. -/
def twoTokRank2Delta : Delta 1 2 := ⟨fun _ => 1, fun _ => 1, fun _ => 1, 1, 1, 1⟩
/-- Concrete rank-2 student network for cross-student regression tests. -/
def twoTokRank2Net : Net 1 2 1 :=
  directNet 0 (Matrix.of (fun _ _ => 0)) ![Stage.delta 2 twoTokRank2Delta]
    (Matrix.of (fun i _ => ![(1:ℝ),-1] i)) 0 1 true
/-- Certified `HubModel twoTokRank2Spec` packaging `twoTokRank2Net`. -/
def twoTokRank2Student : HubModel twoTokRank2Spec := ⟨twoTokRank2Net, rfl, by decide, rfl⟩
/-- Two-token prompt alternating token `0` and token `1`. -/
def twoTokPrompt : Context 2 := fun t => if t = 0 then ⟨0, by decide⟩ else ⟨1, by decide⟩
/-- Unit-weight sample over `twoTokPrompt`. -/
def twoTokData : Sample 2 0 := ⟨fun _ => twoTokPrompt, fun _ => 1, fun _ => zero_le_one, by simp⟩
private theorem twoTokEval :
    evalHidden twoTokTeacher twoTokPrompt 1 0 0 = 0 ∧
    evalHidden twoTokStudentNet twoTokPrompt 1 0 0 = 0 ∧
    evalHidden twoTokTeacher twoTokPrompt 1 1 0 = 0 ∧
    evalHidden twoTokStudentNet twoTokPrompt 1 1 0 = 2 ∧
    evalHidden twoTokRank2Net twoTokPrompt 1 1 0 = 0 := by
  have h1 : evalHidden twoTokTeacher twoTokPrompt 1 0 0 = 0 := by
    let u : Stream 1 := fun _ _ => 0; change u 0 0 + deltaMap tinyD u 0 (u 0) (u 0) 0 = _
    norm_num [u, deltaMap, prior, write, tinyD, deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have h2 : evalHidden twoTokStudentNet twoTokPrompt 1 0 0 = 0 := by
    let u : Stream 1 := fun j _ => if j = 0 then 0 else 1; change u 0 0 + deltaMap tinyD u 0 (u 0) (u 0) 0 = _
    norm_num [u, deltaMap, prior, write, tinyD, deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have h3 : evalHidden twoTokTeacher twoTokPrompt 1 1 0 = 0 := by
    let u : Stream 1 := fun _ _ => 0; change u 1 0 + deltaMap tinyD u 1 (u 1) (u 1) 0 = _
    norm_num [u, deltaMap, prior, write, tinyD, deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have h4 : evalHidden twoTokStudentNet twoTokPrompt 1 1 0 = 2 := by
    let u : Stream 1 := fun j _ => if j = 0 then 0 else 1; change u 1 0 + deltaMap tinyD u 1 (u 1) (u 1) 0 = _
    norm_num [u, deltaMap, prior, write, tinyD, deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  have h5 : evalHidden twoTokRank2Net twoTokPrompt 1 1 0 = 0 := by
    let u : Stream 1 := fun _ _ => 0; change u 1 0 + deltaMap twoTokRank2Delta u 1 (u 1) (u 1) 0 = _
    norm_num [u, deltaMap, prior, write, twoTokRank2Delta, deltaStep, matVec, lin, Matrix.mulVec, dotProduct, Fin.sum_univ_one, List.finRange]
  exact ⟨h1, h2, h3, h4, h5⟩
private theorem twoTokHead {M : Net 1 2 1} (hh : M.head = Matrix.of (fun i (_ : Fin 1) => ![(1:ℝ),-1] i))
    (hb : M.bias = 0) {t : ℕ} {x : ℝ} (hv : evalHidden M twoTokPrompt 1 t 0 = x) :
    evalLogits M twoTokPrompt t = noise x := by
  unfold evalLogits; rw [hh, hb, add_zero]
  funext i; fin_cases i <;> simp [lin, Matrix.mulVec, dotProduct, hv, noise]
private theorem twoTokZero {S : Net 1 2 1} (hh : S.head = twoTokTeacher.head) (hb : S.bias = twoTokTeacher.bias)
    {t : ℕ} (heq : evalHidden S twoTokPrompt 1 t 0 = evalHidden twoTokTeacher twoTokPrompt 1 t 0) :
    loss twoTokTeacher S t twoTokData = 0 ∧ upper twoTokTeacher S t twoTokData ≤ 0 := by
  have he : err twoTokTeacher S twoTokPrompt t 1 = 0 := by
    funext i; fin_cases i; change evalHidden S twoTokPrompt 1 t 0 - evalHidden twoTokTeacher twoTokPrompt 1 t 0 = 0; linarith
  have ho : outputDefect twoTokTeacher S twoTokPrompt t = 0 := by
    unfold outputDefect; rw [hh, hb, sub_self, sub_self, AddMonoidHom.zero_apply, add_zero]
  have htot : total twoTokTeacher S twoTokPrompt t = 0 := by unfold total; rw [he, map_zero, ho, add_zero]
  have hl : evalLogits S twoTokPrompt t = evalLogits twoTokTeacher twoTokPrompt t := by
    rw [(EX06 twoTokTeacher S twoTokPrompt t).1, htot, add_zero]
  constructor
  · simp only [loss, twoTokData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul, hl]
    exact (zeroKLIffShift (by decide : 0 < 2) _ _).mpr (shiftEquivalence.refl _)
  · unfold upper; apply le_trans (min_le_left _ _)
    simp only [twoTokData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul]
    apply le_trans (min_le_left _ _); rw [htot]; simp [softmaxVar, softmaxMean]
private theorem twoTokBadPos : 0 < loss twoTokTeacher twoTokStudentNet 1 twoTokData := by
  have hlt1 : evalLogits twoTokTeacher twoTokPrompt 1 = 0 := by
    rw [twoTokHead rfl rfl twoTokEval.2.2.1]; funext i; fin_cases i <;> simp [noise]
  have hls1 : evalLogits twoTokStudentNet twoTokPrompt 1 = noise 2 := twoTokHead rfl rfl twoTokEval.2.2.2.1
  simp only [loss, twoTokData, Fin.sum_univ_succ, Finset.univ_eq_empty, sum_empty, add_zero, one_mul, hlt1, hls1]
  have hv : 0 < softmaxVar 0 (noise 2) := by norm_num [softmaxVar, softmaxMean, softmaxVec, Fin.sum_univ_two, noise]
  simpa [zero_add] using (EX11 (by decide : 0 < 2) 0 (noise 2) hv).2.2.2.2.2.1
/-- Changing the sequence length can invalidate the very same student. -/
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
    let c1 := certifiedCandidate req1 oracle1 twoTokSpec rfl rfl rfl twoTokStudent
      ⟨hd1, fun h0 => absurd h0 (by decide), fun h0 => absurd h0 (by decide)⟩ (.measured m1)
    let c2 := certifiedCandidate req2 oracle2 twoTokSpec rfl rfl rfl twoTokStudent
      ⟨hd2, fun h0 => absurd h0 (by decide), fun h0 => absurd h0 (by decide)⟩ timing2
    c1.loss = 0 ∧ Eligible req1 oracle1 c1 ∧ Guarantee req1 oracle1 c1 ∧
    0 < c2.loss ∧ ¬ Eligible req2 oracle2 c2 := by
  intro req1 req2 c1 c2
  obtain ⟨hl0, hu0⟩ := twoTokZero (S := twoTokStudentNet) rfl rfl (by rw [twoTokEval.1, twoTokEval.2.1])
  have hloss1 : c1.loss = 0 := by change loss _ _ (p1.seqLen - 1) _ = 0; rw [ht1, Nat.sub_self]; exact hl0
  have helig1 : Eligible req1 oracle1 c1 :=
    ⟨v1, show ready twoTokSpec = true by decide,
      ⟨by change upper _ _ (p1.seqLen - 1) _ ≤ p1.klCeiling; rw [ht1, Nat.sub_self, heps1]; exact hu0,
      hmem1, m1.physicallyConsistent.trans hlat1⟩, ⟨m1.measuredNs, p1.latencyCeilingNs, measured_hw⟩, rfl, hlat1⟩
  have hloss2 : 0 < c2.loss := by change 0 < loss _ _ (p2.seqLen - 1) _; rw [ht2]; exact twoTokBadPos
  have hnot2 : ¬ Eligible req2 oracle2 c2 := fun hel => by linarith [(DL11 req2 oracle2 v2 c2 hel).2.2.1]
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
    let c0 := certifiedCandidate req oracle twoTokSpec rfl rfl rfl twoTokStudent
      ⟨hd2, fun h0 => absurd h0 (by decide), fun h0 => absurd h0 (by decide)⟩ timing0
    let c1 := certifiedCandidate req oracle twoTokRank2Spec rfl rfl rfl twoTokRank2Student
      ⟨hd2, fun h0 => absurd h0 (by decide), fun h0 => absurd h0 (by decide)⟩ (.measured m1)
    let pool : Fin 2 → Candidate req oracle := ![c0, c1]
    0 < c0.loss ∧ ¬ Eligible req oracle c0 ∧
    c1.loss = 0 ∧ Eligible req oracle c1 ∧
    feasible req oracle pool = {1} ∧
    (∀ i ∈ feasible req oracle pool, i = 1) ∧
    (Guarantee req oracle c1 ∧ Balances twoTokRank2Spec p2 h ∧
      ParetoOptimal (ConstrainedFeasibleSet req oracle pool) (obj p2 h twoTokRank2Spec 0)) := by
  intro req c0 c1 pool
  obtain ⟨hl1, hu1⟩ := twoTokZero (S := twoTokRank2Net) rfl rfl (by rw [twoTokEval.2.2.1, twoTokEval.2.2.2.2])
  have hloss0 : 0 < c0.loss := by change 0 < loss _ _ (p2.seqLen - 1) _; rw [ht2]; exact twoTokBadPos
  have hnot0 : ¬ Eligible req oracle c0 := fun hel => by linarith [(DL11 req oracle v2 c0 hel).2.2.1]
  have hloss1 : c1.loss = 0 := by change loss _ _ (p2.seqLen - 1) _ = 0; rw [ht2]; exact hl1
  have helig1 : Eligible req oracle c1 :=
    ⟨v2, show ready twoTokRank2Spec = true by decide,
      ⟨by change upper _ _ (p2.seqLen - 1) _ ≤ p2.klCeiling; rw [ht2, heps2]; exact hu1,
      hmem2, m1.physicallyConsistent.trans hlat1⟩, ⟨m1.measuredNs, p2.latencyCeilingNs, measured_hw⟩, rfl, hlat1⟩
  have hfeas : feasible req oracle pool = {1} := by
    ext i; simp only [feasible, mem_filter, mem_univ, true_and, mem_singleton]
    fin_cases i
    · exact ⟨fun h0 => (hnot0 h0).elim, fun h0 => by cases h0⟩
    · exact ⟨fun _ => rfl, fun _ => helig1⟩
  obtain ⟨i, hi, hg, hb, _, hpo⟩ := DL12 req oracle pool v2 (by rw [hfeas]; exact singleton_nonempty 1) w hw
  have hi1 : i = 1 := by rw [hfeas, mem_singleton] at hi; exact hi
  subst hi1
  refine ⟨hloss0, hnot0, hloss1, helig1, hfeas, fun j hj => by rw [hfeas, mem_singleton] at hj; exact hj,
    hg, hb, ?_⟩
  rw [← hloss1]; exact hpo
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
  · rintro ⟨_, _, _, _, hc, _⟩; simp [report] at hc
  · rintro ⟨_, _, _, _, hc, _⟩; simp [report] at hc
  · intro c; cases hl : c.latency with
    | measured m => exact m.externalAttestation.elim
    | analyticalOnly => exact ⟨fun ⟨_, _, _, _, hc, _⟩ => by simp [report, hl] at hc, by simp [report, hl]⟩
    | unavailable => exact ⟨fun ⟨_, _, _, _, hc, _⟩ => by simp [report, hl] at hc, by simp [report, hl]⟩
/-- F02 regression (part 2): a hardware measurement attested exclusively for student `S₁`
    cannot be reused to certify a distinct student `S₂` on the exact same `HubSpec` and `EvalRequest`. -/
theorem crossStudentMeasurementRejected (p : DeploymentPolicy) (h : HardwareProfile)
    (hd : p.kvDimPerBank = 2) (hgp : 8 ≤ p.groupPrice) :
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
        (tinyModel (17/16) 0) ⟨hd, fun _ => hgp, fun h0 => absurd h0 (by decide)⟩ t2) := by
  intro req id1 id2 oracle
  have hne : id2 ≠ id1 := fun heq => by
    dsimp only [id1, id2] at heq; injection heq with hmod
    have hval := congrArg (fun M : Net 1 2 3 => evalHidden M prompt 3 0 0) (congrArg HubModel.net hmod)
    change evalHidden (tiny (17/16) 0) prompt 3 0 0 = evalHidden (tiny 1 0) prompt 3 0 0 at hval
    rw [tinyStep, tinyStep] at hval; norm_num at hval
  have hempty : IsEmpty (HardwareMeasurement req oracle tinySpec id2) :=
    ⟨fun m => hne (eq_of_heq m.externalAttestation.2.1)⟩
  refine ⟨⟨⟨(deriveLedger tinySpec p h).rooflineNs, 1, by decide, le_rfl, "NVIDIA_L4",
      by decide, ⟨rfl, HEq.rfl, le_rfl, by decide, rfl⟩⟩⟩, hempty, fun t2 => ?_⟩
  cases t2 with
  | measured m => exact (hempty.false m).elim
  | analyticalOnly => rintro ⟨_, _, _, _, hc, _⟩; simp [report, certifiedCandidate] at hc
  | unavailable => rintro ⟨_, _, _, _, hc, _⟩; simp [report, certifiedCandidate] at hc
/-- The structural facts used by the executable constructor. -/
theorem dimensions {G : HubSpec} (ok : ready G = true) :
    0 < G.rails ∧ 0 < G.d ∧ 1 < G.vocab ∧ (nt G = 0 ∨ 0 < G.banks) ∧
    G.head + tally Prod.fst G.tails = G.vocab ∧ ranksOK G.d G.tails = true := by
  simp only [ready, Bool.and_eq_true, decide_eq_true_eq] at ok
  exact ⟨ok.1.1.1.1,ok.1.1.1.2.1,by omega,ok.1.1.1.2.2.2.2.1,ok.1.1.1.2.2.2.2.2.2.2,ok.1.1.2⟩
private def codes (off : ℕ) : (xs : List (ℕ × ℕ)) → Factors xs
  | [] => ()
  | (m, _) :: xs => (Matrix.of fun i j => if j.val = 0 then ((2 * (off + i.val + 1) : ℕ) : ℝ) else 0,
    codes (off + m) xs)
private def ones (m n : ℕ) : Rect m n := Matrix.of fun _ _ => 1
private def vocabCode (G : HubSpec) (ok : ready G = true) : Lexicon G.d G.vocab G.head G.tails :=
  ⟨Matrix.of fun i q => ((2 * (i.val + 1) : ℕ) : ℝ) + if q.val = i.val % G.d then 1 else 0,
   ones _ _, codes G.head G.tails, (dimensions ok).2.2.2.2.1, (dimensions ok).2.2.2.2.2⟩
private theorem codeRow {r k : ℕ} (xs : List (ℕ × ℕ)) (off i : ℕ)
    (h : ranksOK k xs = true) (hi : i < tally Prod.fst xs) (hr : 0 < r) :
    factorRow (ones r d) xs (codes off xs) i = fun _ => ((2 * (off + i + 1) : ℕ) : ℝ) := by
  induction xs generalizing k off i with
  | nil => simp [tally] at hi
  | cons x xs ih =>
    obtain ⟨m, a⟩ := x; simp only [ranksOK, Bool.and_eq_true, decide_eq_true_eq] at h
    change i < m + tally Prod.fst xs at hi; rw [factorRow]; split
    · funext j; rw [sum_eq_single_of_mem (⟨0, h.1.2.1⟩ : Fin a) (mem_univ _)]
      · simp [codes, ones, hr]
      · intro x _ hx; simp [codes, show x.val ≠ 0 from fun e => hx (Fin.ext e)]
    · rw [show (codes off ((m, a) :: xs)).2 = codes (off + m) xs from rfl,
          ih _ _ h.2 (by omega), show off + m + (i - m) = off + i by omega]
private theorem vocabRow (G : HubSpec) (ok : ready G = true) (i : Fin G.vocab) :
    (vocabCode G ok).mat i = fun q =>
      ((2 * (i.val + 1) : ℕ) : ℝ) + if i.val < G.head ∧ q.val = i.val % G.d then 1 else 0 := by
  unfold Lexicon.mat; funext j; rw [Matrix.of_apply]; split
  · rename_i he
    have hh : G.head = G.vocab := by simpa [he, tally] using (dimensions ok).2.2.2.2.1
    have hi : i.val < G.head := by have := i.isLt; omega
    simp [vocabCode, hi]
  · rename_i h; split
    · rename_i hi; simp [vocabCode, hi]
    · rename_i hi; have e := (dimensions ok).2.2.2.2
      have hr : 0 < (G.tails.headD (0, 0)).2 := by
        have a := e.2; cases hx : G.tails with
        | nil => contradiction
        | cons x xs =>
          rcases x with ⟨m, r⟩; rw [hx] at a
          simp only [ranksOK, Bool.and_eq_true, decide_eq_true_eq] at a; exact a.1.2.1
      change factorRow (ones (G.tails.headD (0, 0)).2 G.d) G.tails (codes G.head G.tails) (i.val - G.head) j = _
      rw [codeRow _ _ _ e.2 (by omega) hr, show G.head + (i.val - G.head) = i.val by omega]; simp [hi]
/-- Rank-1 orthogonal coordinate key matrix selecting coordinate `i` when `i < a`. -/
def orthoKey (d a i : ℕ) : Rect a d :=
  Matrix.of fun r _ => if r.val = i then 1 else 0
/-- Canonical rank-`p` DeltaProduct head with orthogonal coordinate keys/values (full diagonal rank-`p`
state), distinct per-head decays `(hIdx + 1) / (hIdx + 2)`, and non-collinear query/output projections. -/
def seedDelta (d p a z hIdx : ℕ) : Delta d p a z :=
  ⟨fun i => orthoKey d a i.val,
   fun i => (((hIdx + 1) * (i.val + 1) : ℕ) : ℝ) • orthoKey d z i.val,
   fun i => if i.val < a then 1 else 0,
   ((hIdx + 1 : ℕ) : ℝ) / ((hIdx + 2 : ℕ) : ℝ),
   Matrix.of fun j q => if j.val = q.val then 2 else 1,
   Matrix.of fun q r => if q.val = r.val then ((hIdx + 2 : ℕ) : ℝ) else 1⟩
/-- Canonical shared expert block with unit expansion/gate and positive output scale `c`. -/
def seedExpert (d w : ℕ) (sq : Bool) (c : ℝ) : Expert d w sq :=
  ⟨ones _ _, fun _ => ones _ _, c • ones _ _⟩
/-- Coordinate-preserving nonnegative latent encoder selecting coordinate `r % d`. -/
def seedEnc (m d : ℕ) : Rect m d := Matrix.of fun r j => if j.val = r.val % d then 1 else 0
/-- Charged nonnegative linear router selecting coordinate `(e % m) % d` for expert `e`. -/
def seedRouter (d m n : ℕ) : Rect n d := Matrix.of fun e j => if j.val = (e.val % m) % d then 1 else 0
/-- Distinct per-expert routed block reading coordinate `e % m` of its latent input. -/
def seedRoutedExpert (m w : ℕ) (sq : Bool) (e : ℕ) : Expert m w sq :=
  ⟨Matrix.of fun _ j => if j.val = e % m then 1 else 0,
   fun _ => Matrix.of fun _ j => if j.val = e % m then 1 else 0, ones m w⟩
/-- Canonical MoE bank with charged linear router, distinct routed experts, and structural latent guard. -/
def seedBank (d : ℕ) (f : Bank) (h : f.live ≤ f.experts) : Experts d f :=
  ⟨fun _ => seedEnc f.latent d, fun _ => ones _ _, h, fun _ => seedRouter d f.latent f.experts,
    fun e => seedRoutedExpert f.latent f.width f.square e.val,
    fun e => seedExpert _ _ _ ((e.val + 1 : ℕ) : ℝ)⟩
private theorem readPos {k : ParetoHub.Path} {xs : List Op} (h : Op.readKV k ∈ xs) :
    0 < tally (fun x : Op => match x with | .delta .. => 0 | .readKV _ => 1 | .feature _ => 0) xs := by
  induction xs with
  | nil => contradiction
  | cons a xs ih =>
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.add_pos_left Nat.one_pos _
    · exact Nat.add_pos_right _ (ih h)
private def seed (G : HubSpec) (ok : ready G = true) (ord : ℕ)
    (o : Op) (ho : o ∈ G.ops) : Stage G.d G.banks :=
  match o with
  | .delta p n a z => .multi p n a z fun h => seedDelta _ _ _ _ h.val
  | .readKV k => .readKV ⟨ord % G.banks, Nat.mod_lt _ (by
      rcases (dimensions ok).2.2.2.1 with e | e
      · exact False.elim ((readPos ho).ne' e)
      · exact e)⟩ ⟨k,1,1⟩
  | .feature f => .experts f (seedBank _ f (by
      simp only [ready, Bool.and_eq_true] at ok
      exact (of_decide_eq_true (List.all_eq_true.mp ok.1.2 _ ho)).2.1))
private def external (G : HubSpec) (ok : ready G = true) (a : {t // t ∈ G.tables}) :
    Memory G.d G.vocab := by
  simp only [ready, Bool.and_eq_true] at ok
  have e := of_decide_eq_true (List.all_eq_true.mp ok.2 _ a.property)
  exact ⟨a.val, e.2.1, e.2.2.2.1, ones _ _, fun _ _ _ => 1, ones _ _⟩
private def before (G : HubSpec) (i : Fin G.ops.length) :=
  nt { G with ops := G.ops.take i.val }
private def opReadIndex (ord b : ℕ) (hb : 0 < b) : Op → Option (Fin b)
  | .readKV _ => some ⟨ord % b, Nat.mod_lt ord hb⟩ | _ => none
private theorem readIndex_seed (G : HubSpec) (ok : ready G = true) (hb : 0 < G.banks)
    (ord : ℕ) (o : Op) (ho : o ∈ G.ops) :
    readIndex (seed G ok ord o ho) = opReadIndex ord G.banks hb o := by cases o <;> rfl
private theorem tally_append {α : Type} (f : α → ℕ) (xs ys : List α) :
    tally f (xs ++ ys) = tally f xs + tally f ys := by
  induction xs with
  | nil => simp [tally]
  | cons a tl ih => show f a + tally f (tl ++ ys) = f a + tally f tl + tally f ys; rw [ih, Nat.add_assoc]
private theorem filterMap_seed (G : HubSpec) (ok : ready G = true) (hb : 0 < G.banks) :
    ∀ (pre suf : List Op) (h : pre ++ suf = G.ops),
    ((List.finRange suf.length).map fun j =>
      seed G ok (nt { G with ops := pre ++ suf.take j.val }) (suf.get j)
        (h ▸ List.mem_append_right pre (suf.get_mem j))).filterMap readIndex =
    (List.range (nt { G with ops := suf })).map fun k =>
      ⟨(nt { G with ops := pre } + k) % G.banks, Nat.mod_lt _ hb⟩ := by
  intro pre suf; induction suf generalizing pre with
  | nil => intro _; rfl
  | cons a tl ih =>
    intro h; have hpre : (pre ++ [a]) ++ tl = G.ops := by simpa [List.append_assoc] using h
    have htl := ih (pre ++ [a]) hpre
    have hmap : ((List.finRange tl.length).map fun j =>
          seed G ok (nt { G with ops := pre ++ (a :: tl).take j.succ.val }) ((a :: tl).get j.succ)
            (h ▸ List.mem_append_right pre ((a :: tl).get_mem j.succ))).filterMap readIndex =
        ((List.finRange tl.length).map fun j =>
          seed G ok (nt { G with ops := (pre ++ [a]) ++ tl.take j.val }) (tl.get j)
            (hpre ▸ List.mem_append_right (pre ++ [a]) (tl.get_mem j))).filterMap readIndex := by
      congr 1; apply List.map_congr_left; intro j _
      have hst : pre ++ (a :: tl).take (j.val + 1) = (pre ++ [a]) ++ tl.take j.val := by simp [List.append_assoc]
      simp only [List.get_eq_getElem, Fin.val_succ, List.getElem_cons_succ, hst]
    change ((List.finRange (tl.length + 1)).map fun j : Fin (tl.length + 1) =>
        seed G ok (nt { G with ops := pre ++ (a :: tl).take j.val }) ((a :: tl).get j)
          (h ▸ List.mem_append_right pre ((a :: tl).get_mem j))).filterMap readIndex = _
    rw [List.finRange_succ, List.map_cons, List.map_map, List.filterMap_cons, readIndex_seed G ok hb]
    have h0 : pre ++ (a :: tl).take (0 : Fin (tl.length + 1)).val = pre := by simp
    rw [h0]; cases a with
    | delta p n x y =>
      have hnt : nt { G with ops := pre ++ [.delta p n x y] } = nt { G with ops := pre } := by simp [nt, tally]
      have hnt2 : nt { G with ops := .delta p n x y :: tl } = nt { G with ops := tl } := by simp [nt, tally]
      rw [hnt2]; exact hmap.trans (htl.trans (by simp [hnt]))
    | feature f =>
      have hnt : nt { G with ops := pre ++ [.feature f] } = nt { G with ops := pre } := by simp [nt, tally]
      have hnt2 : nt { G with ops := .feature f :: tl } = nt { G with ops := tl } := by simp [nt, tally]
      rw [hnt2]; exact hmap.trans (htl.trans (by simp [hnt]))
    | readKV k =>
      have hnt : nt { G with ops := pre ++ [.readKV k] } = nt { G with ops := pre } + 1 := by
        simp only [nt, tally_append]; rfl
      have hnt2 : nt { G with ops := .readKV k :: tl } = nt { G with ops := tl } + 1 := by simp [nt, tally, add_comm]
      have hhead : (Op.readKV k :: tl).get 0 = Op.readKV k := rfl
      rw [hhead, hnt2, List.range_succ_eq_map, List.map_cons, List.map_map]; dsimp only [opReadIndex]
      simp only [add_zero]; congr 1
      refine hmap.trans (htl.trans ?_)
      apply List.map_congr_left; intro x _; exact Fin.ext (by simp [hnt, add_assoc, add_comm])
/-- Explicit weights, asymmetric multi-rail links, and canonical round-robin bank routing for every ready program. -/
def canonicalModel (G : HubSpec) (ok : ready G = true) : HubModel G := by
  let a := fun i => seed G ok (before G i) (G.ops.get i) (G.ops.get_mem i)
  let E := vocabCode G ok
  let net : Net G.d G.vocab G.ops.length :=
    ⟨G.rails, (dimensions ok).1, G.banks, fun i => ⟨(i.val+1 : ℝ) • (1 : Rect G.d G.d), 1⟩,
      a, fun hr _ => asymMix (Nat.zero_lt_of_lt hr),
      G.tables.attach.map (external G ok), G.tied, G.head, G.tails, E, fun _ => E,
      0, G.draft, fun i => (i.val+2 : ℝ) • (1 : Rect G.d G.d), G.chunk, G.o6⟩
  have hshape : net.spec = G := by
    have ea : (fun i => tag (a i)) = G.ops.get := by
      funext i
      suffices ∀ o (h : o ∈ G.ops), tag (seed G ok (before G i) o h) = o from this _ _
      intro o h; cases o <;> rfl
    have et : Memory.spec ∘ external G ok = Subtype.val := rfl
    simp only [net, Net.spec, ea, List.ofFn_get, List.map_map, et]
    rw [List.attach_map_subtype_val]
  refine ⟨net, hshape, ok, ?_⟩
  by_cases hb : 0 < G.banks
  · unfold readBanks canonicalBankSchedule; rw [dite_eq_left hb, List.ofFn_eq_map]
    simpa [net, a, before, nt, tally] using filterMap_seed G ok hb [] G.ops rfl
  · have hnt0 : nt G = 0 := by rcases (dimensions ok).2.2.2.1 with e | e <;> [exact e; exact (hb e).elim]
    unfold canonicalBankSchedule; rw [dite_eq_right hb]
    have hlen : (readBanks net).length = 0 := by
      unfold readBanks; change ((List.ofFn a).filterMap readIndex).length = 0
      have hcnt : (readBanks net).length = nt net.spec := by
        unfold readBanks nt; change _ = tally _ (List.ofFn (tag ∘ net.stages)); rw [← List.map_ofFn]
        induction List.ofFn net.stages with
        | nil => rfl
        | cons x xs ih => cases x <;> simp [tag, denseFF, tally, List.filterMap_cons, readIndex] at ih ⊢ <;> omega
      rw [hshape, hnt0] at hcnt; exact hcnt
    exact List.eq_nil_of_length_eq_zero hlen
/-- Constructive realizability without architecture-specific cases. -/
theorem readyRealizable (G : HubSpec) (ok : ready G = true) : Nonempty (HubModel G) :=
  ⟨canonicalModel G ok⟩
/-- Both sides of the exact reinvestment comparison are inhabited. -/
theorem reinvestmentRealizable : Nonempty (HubModel C) ∧ Nonempty (HubModel reinvested) :=
  ⟨readyRealizable C (by decide), readyRealizable _ isoLedger.1⟩
private def Inc (x y : RVec d) := 0 ≤ x ∧ x ≤ y
private theorem incProj {x y : RVec d} (h : Inc x y) (n : ℕ) :
    Inc (lin (ones n d) x) (lin (ones n d) y) := by
  have e (z : RVec d) (i : Fin n) : lin (ones n d) z i = ∑ j, z j := by
    simp [lin, ones, Matrix.mulVec, dotProduct]
  exact ⟨fun i => by rw [e]; exact sum_nonneg fun j _ => h.1 j,
    fun i => by rw [e,e]; exact sum_le_sum fun j _ => h.2 j⟩
private theorem incSum {f g : Fin n → RVec d} (h : ∀ i, Inc (f i) (g i)) :
    Inc (∑ i, f i) (∑ i, g i) :=
  ⟨sum_nonneg fun i _ => (h i).1, sum_le_sum fun i _ => (h i).2⟩
private theorem tanh_alt (x : ℝ) : Real.tanh x = 1 - 2 / (Real.exp (2 * x) + 1) := by
  rw [Real.tanh_eq]
  have h1 : Real.exp x + Real.exp (-x) ≠ 0 := by positivity
  have h2 : Real.exp (2 * x) + 1 ≠ 0 := by positivity
  rw [show (2 * x : ℝ) = x + x by ring, Real.exp_add]; field_simp
  have h3 : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  nlinarith [Real.exp_pos x, Real.exp_pos (-x)]
private theorem tanh_mono_le {x y : ℝ} (h : x ≤ y) : Real.tanh x ≤ Real.tanh y := by
  rw [tanh_alt, tanh_alt]
  have hle : Real.exp (2 * x) + 1 ≤ Real.exp (2 * y) + 1 := by
    linarith [Real.exp_le_exp.mpr (show 2 * x ≤ 2 * y by linarith)]
  linarith [div_le_div_of_nonneg_left (by norm_num : (0 : ℝ) ≤ 2) (by positivity) hle]
private theorem tanh_pos_of_pos {x : ℝ} (h : 0 < x) : 0 < Real.tanh x := by
  rw [tanh_alt]
  have h1 : (1 : ℝ) < Real.exp (2 * x) := Real.one_lt_exp_iff.mpr (by linarith)
  linarith [(div_lt_one (by positivity)).mpr (show (2 : ℝ) < Real.exp (2 * x) + 1 by linarith)]
private theorem silu_mono_nonneg {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
    V67.siluAct x ≤ V67.siluAct y :=
  div_le_div₀ (hx.trans hxy) hxy (by positivity)
    (by linarith [Real.exp_le_exp.mpr (neg_le_neg hxy)])
private def actVal (sq : Bool) (u : ℝ) : ℝ :=
  if sq = false then V67.swigluScalar u u else NemoChonkNano.clampedReLUSq 16 u
private theorem actVal_mono (sq : Bool) {u v : ℝ} (hu : 0 ≤ u) (huv : u ≤ v) :
    0 ≤ actVal sq u ∧ actVal sq u ≤ actVal sq v := by
  cases sq
  · exact ⟨mul_nonneg (div_nonneg hu (by positivity)) hu,
      mul_le_mul (silu_mono_nonneg hu huv) huv hu (div_nonneg (hu.trans huv) (by positivity))⟩
  · refine ⟨sq_nonneg _, ?_⟩
    have ht : 0 ≤ Real.tanh (max u 0 / 16) := by
      simpa using tanh_mono_le (show (0 : ℝ) ≤ max u 0 / 16 by positivity)
    have hm : 16 * Real.tanh (max u 0 / 16) ≤ 16 * Real.tanh (max v 0 / 16) :=
      mul_le_mul_of_nonneg_left (tanh_mono_le (div_le_div_of_nonneg_right (max_le_max_right 0 huv) (by norm_num))) (by norm_num)
    simp only [actVal, Bool.true_eq_false, ↓reduceIte, NemoChonkNano.clampedReLUSq]; nlinarith
private theorem actVal_pos (sq : Bool) {u : ℝ} (hu : 0 < u) : 0 < actVal sq u := by
  cases sq
  · simp only [actVal, ↓reduceIte, V67.swigluScalar, V67.siluAct]; positivity
  · simp only [actVal, Bool.true_eq_false, ↓reduceIte, NemoChonkNano.clampedReLUSq, max_eq_left hu.le]
    exact sq_pos_of_pos (mul_pos (by norm_num) (tanh_pos_of_pos (by positivity)))
private theorem incExpert {x y : RVec d} (h : Inc x y) (w : ℕ) (sq : Bool) {c₁ c₂ : ℝ}
    (hc1 : 0 ≤ c₁) (hc : c₁ ≤ c₂) :
    Inc ((seedExpert d w sq c₁).run x) ((seedExpert d w sq c₂).run y) := by
  have a := incProj h w
  have ha (u : RVec d) (c : ℝ) : (seedExpert d w sq c).run u =
      c • lin (ones d w) (fun i => actVal sq (lin (ones w d) u i)) := by
    cases sq <;> simp [Expert.run, seedExpert, actVal, lin]
  rw [ha, ha]
  have hp := incProj (x := fun i => actVal sq (lin (ones w d) x i))
    (y := fun i => actVal sq (lin (ones w d) y i))
    ⟨fun i => (actVal_mono sq (a.1 i) (a.2 i)).1, fun i => (actVal_mono sq (a.1 i) (a.2 i)).2⟩ d
  exact ⟨fun i => mul_nonneg hc1 (hp.1 i), fun i => mul_le_mul hc (hp.2 i) (hp.1 i) (hc1.trans hc)⟩
private theorem topK_sum_max {k n : ℕ} (h : k ≤ n) (sc : RVec n) (f : Fin k ↪ Fin n)
    {g : ℝ → ℝ} (hnn : ∀ e, 0 ≤ sc e) (hg : ∀ x y, 0 ≤ x → x ≤ y → g x ≤ g y) :
    ∑ i : Fin k, g (sc (f i)) ≤ ∑ i : Fin k, g (sc (topKEmb h sc i)) := by
  classical
  obtain ⟨hlen, hmem, _, hpw⟩ := rankByScore_props sc
  let A : Finset (Fin n) := univ.image f; let B : Finset (Fin n) := univ.image (topKEmb h sc)
  have hAf : ∑ i : Fin k, g (sc (f i)) = ∑ e ∈ A, g (sc e) :=
    (sum_image (f := fun e => g (sc e)) (g := f) (fun x _ y _ hxy => f.injective hxy)).symm
  have hBr : ∑ i : Fin k, g (sc (topKEmb h sc i)) = ∑ e ∈ B, g (sc e) :=
    (sum_image (f := fun e => g (sc e)) (g := topKEmb h sc) (fun x _ y _ hxy => (topKEmb h sc).injective hxy)).symm
  have hsplit (X Y : Finset (Fin n)) :
      ∑ e ∈ X, g (sc e) = (∑ e ∈ X \ Y, g (sc e)) + ∑ e ∈ X ∩ Y, g (sc e) := by
    rw [← sum_union (disjoint_sdiff_inter X Y), sdiff_union_inter]
  rw [hAf, hBr, hsplit A B, hsplit B A, inter_comm B A]; refine add_le_add ?_ le_rfl
  have hcard : (A \ B).card = (B \ A).card := by
    have hA : A.card = k := by rw [card_image_of_injective _ f.injective, card_univ, Fintype.card_fin]
    have hB : B.card = k := by rw [card_image_of_injective _ (topKEmb h sc).injective, card_univ, Fintype.card_fin]
    have h1 := card_sdiff_add_card_inter A B; have h2 := card_sdiff_add_card_inter B A
    rw [inter_comm B A] at h2; omega
  have hsep : ∀ a ∈ A \ B, ∀ b ∈ B \ A, g (sc a) ≤ g (sc b) := fun a ha b hb => by
    obtain ⟨ib, _, rfl⟩ := mem_image.mp (mem_sdiff.mp hb).1
    obtain ⟨ia, hia, haeq⟩ := List.getElem_of_mem (hmem a)
    have hlt : ib.val < ia := by
      by_contra hge; exact (mem_sdiff.mp ha).2 (mem_image.mpr ⟨⟨ia, by omega⟩, mem_univ _, haeq⟩)
    have hle := (List.pairwise_iff_getElem.mp hpw) ib.val ia (by rw [hlen]; omega) hia hlt
    rw [haeq] at hle; exact hg _ _ (hnn a) hle
  by_cases hne : (A \ B).Nonempty
  · let M := (A \ B).sup' hne (fun e => g (sc e))
    have h1 := sum_le_card_nsmul (A \ B) (fun e => g (sc e)) M fun a ha => le_sup' (f := fun e => g (sc e)) ha
    have h2 := card_nsmul_le_sum (B \ A) (fun e => g (sc e)) M fun b hb => sup'_le _ _ fun a ha => hsep a ha b hb
    rw [hcard] at h1; exact h1.trans h2
  · have hA0 : A \ B = ∅ := not_nonempty_iff_eq_empty.mp hne
    have hB0 : B \ A = ∅ := card_eq_zero.mp (by rw [← hcard, hA0, card_empty])
    simp [hA0, hB0]
private theorem routeGate_pos (u : ℝ) : 0 < routeGate u := by unfold routeGate; positivity
private theorem routeGate_mono {u v : ℝ} (h : u ≤ v) : routeGate u ≤ routeGate v :=
  inv_anti₀ (by positivity) (by linarith [Real.exp_le_exp.mpr (neg_le_neg h)])
private theorem seedRouted_eval (d : ℕ) (hd : 0 < d) (f : Bank) (hlat : 0 < f.latent)
    (e : f.live ≤ f.experts) (z : RVec d) (q : Fin f.experts) (r : Fin f.latent) :
    let u : RVec f.latent := if hl : f.latent = d then castVec hl.symm z else lin (seedEnc f.latent d) z
    ((seedBank d f e).routed q).run u r =
      (f.width : ℝ) * actVal f.square (z ⟨(q.val % f.latent) % d, Nat.mod_lt _ hd⟩) := by
  intro u
  have hu (k : Fin f.latent) : u k = z ⟨k.val % d, Nat.mod_lt _ hd⟩ := by
    dsimp only [u]; split_ifs with hl
    · simp only [castVec]; congr 1; exact Fin.ext (Nat.mod_eq_of_lt (by omega)).symm
    · change ∑ j : Fin d, (if j.val = k.val % d then (1 : ℝ) else 0) * z j = _
      rw [sum_eq_single_of_mem (⟨k.val % d, Nat.mod_lt _ hd⟩ : Fin d) (mem_univ _)]
      · simp
      · intro j _ hj; simp [show j.val ≠ k.val % d from fun h => hj (Fin.ext h)]
  have hlin (i : Fin f.width) :
      lin (Matrix.of fun (_ : Fin f.width) (j : Fin f.latent) =>
        if j.val = q.val % f.latent then (1 : ℝ) else 0) u i =
        z ⟨(q.val % f.latent) % d, Nat.mod_lt _ hd⟩ := by
    change ∑ j : Fin f.latent, (if j.val = q.val % f.latent then (1 : ℝ) else 0) * u j = _
    rw [sum_eq_single_of_mem (⟨q.val % f.latent, Nat.mod_lt _ hlat⟩ : Fin f.latent) (mem_univ _)]
    · simp [hu]
    · intro j _ hj; simp [show j.val ≠ q.val % f.latent from fun h => hj (Fin.ext h)]
  unfold Expert.run; by_cases hsq : f.square = false
  · rw [dite_eq_left hsq]
    change ∑ i : Fin f.width, (1 : ℝ) * V67.swigluScalar (lin _ u i) (lin _ u i) = _
    simp only [one_mul, seedBank, seedRoutedExpert, hlin, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, actVal, ite_eq_left hsq]
  · rw [dite_eq_right hsq]
    change ∑ i : Fin f.width, (1 : ℝ) * NemoChonkNano.clampedReLUSq 16 (lin _ u i) = _
    simp only [one_mul, seedBank, seedRoutedExpert, hlin, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, actVal, ite_eq_right hsq]
private theorem seedRouter_eval (d : ℕ) (hd : 0 < d) (m n : ℕ) (z : RVec d) (q : Fin n) :
    lin (seedRouter d m n) z q = z ⟨(q.val % m) % d, Nat.mod_lt _ hd⟩ := by
  change ∑ j : Fin d, (if j.val = (q.val % m) % d then (1 : ℝ) else 0) * z j = _
  rw [sum_eq_single_of_mem (⟨(q.val % m) % d, Nat.mod_lt _ hd⟩ : Fin d) (mem_univ _)]
  · simp
  · intro j _ hj; simp [show j.val ≠ (q.val % m) % d from fun h => hj (Fin.ext h)]
private theorem incBank {x y : RVec d} (h : Inc x y) (f : Bank) (e : f.live ≤ f.experts) :
    Inc ((seedBank d f e).run x) ((seedBank d f e).run y) := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · exact ⟨fun i => Fin.elim0 i, fun i => Fin.elim0 i⟩
  have hsh := incSum fun i : Fin f.shared =>
    incExpert h f.width f.square (c₁ := ((i.val + 1 : ℕ) : ℝ)) (c₂ := ((i.val + 1 : ℕ) : ℝ))
      (Nat.cast_nonneg _) le_rfl
  rcases Nat.eq_zero_or_pos f.latent with hl0 | hlat
  · have hne : f.latent ≠ d := by omega
    have h0 (z : RVec f.latent) (q : Fin d) : lin (ones d f.latent) z q = 0 := by
      simp [lin, ones, Matrix.mulVec, dotProduct, hl0]
    simp only [Experts.run, dite_eq_right hne]
    exact ⟨fun q => by simp only [Pi.add_apply, seedBank, h0, zero_add]; exact hsh.1 q,
      fun q => by simp only [Pi.add_apply, seedBank, h0, zero_add]; exact hsh.2 q⟩
  let sc (z : RVec d) (q : Fin f.experts) : ℝ := z ⟨(q.val % f.latent) % d, Nat.mod_lt _ hd⟩
  let g (u : ℝ) : ℝ := (if f.experts = 1 then (1 : ℝ) else routeGate u) * ((f.width : ℝ) * actVal f.square u)
  have hg_nn (u : ℝ) (hu : 0 ≤ u) : 0 ≤ g u := mul_nonneg
    (by split_ifs <;> [exact zero_le_one; exact (routeGate_pos u).le])
    (mul_nonneg (Nat.cast_nonneg _) (actVal_mono f.square hu le_rfl).1)
  have hg_mono (u v : ℝ) (hu : 0 ≤ u) (huv : u ≤ v) : g u ≤ g v :=
    mul_le_mul (by split_ifs <;> [exact le_rfl; exact routeGate_mono huv])
      (mul_le_mul_of_nonneg_left (actVal_mono f.square hu huv).2 (Nat.cast_nonneg _))
      (mul_nonneg (Nat.cast_nonneg _) (actVal_mono f.square hu le_rfl).1)
      (by split_ifs <;> [exact zero_le_one; exact (routeGate_pos v).le])
  have hsum (z : RVec d) (r : Fin f.latent) :
      (∑ i : Fin f.live, (seedBank d f e).weight z i •
        ((seedBank d f e).routed ((seedBank d f e).route z i)).run
          (if hl : f.latent = d then castVec hl.symm z else lin (seedEnc f.latent d) z)) r =
        ∑ i : Fin f.live, g (sc z ((seedBank d f e).route z i)) := by
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, seedRouted_eval d hd f hlat e]
    refine sum_congr rfl fun i _ => ?_
    by_cases h1 : f.experts = 1
    · simp only [Experts.weight, h1, ↓reduceDIte, g, sc, ↓reduceIte, one_mul]
    · simp only [Experts.weight, h1, ↓reduceDIte, seedBank, seedRouter_eval d hd, g]; rfl
  have hS : 0 ≤ ∑ i : Fin f.live, g (sc x ((seedBank d f e).route x i)) ∧
      ∑ i : Fin f.live, g (sc x ((seedBank d f e).route x i)) ≤
        ∑ i : Fin f.live, g (sc y ((seedBank d f e).route y i)) := by
    refine ⟨sum_nonneg fun i _ => hg_nn _ (h.1 _), ?_⟩
    by_cases h1 : f.experts = 1
    · simp only [Experts.route, h1, ↓reduceDIte]; exact sum_le_sum fun i _ => hg_mono _ _ (h.1 _) (h.2 _)
    · have hrt (z : RVec d) : (seedBank d f e).route z = topKEmb e (sc z) := by
        simp only [Experts.route, h1, ↓reduceDIte, seedBank]
        exact congrArg (topKEmb e) (funext (seedRouter_eval d hd f.latent f.experts z))
      rw [hrt x, hrt y]
      exact (sum_le_sum fun i _ => hg_mono _ _ (h.1 _) (h.2 _)).trans
        (topK_sum_max e (sc y) (topKEmb e (sc x)) (fun q => (h.1 _).trans (h.2 _)) hg_mono)
  simp only [Experts.run]; split_ifs with hl
  · have hro (z : RVec d) (q : Fin d) :
        castVec hl (∑ i : Fin f.live, (seedBank d f e).weight z i •
          ((seedBank d f e).routed ((seedBank d f e).route z i)).run (castVec hl.symm z)) q =
          ∑ i : Fin f.live, g (sc z ((seedBank d f e).route z i)) := by
      simpa [castVec, dite_eq_left hl] using hsum z ⟨q.val, hl.symm ▸ q.isLt⟩
    exact ⟨fun q => by simp only [Pi.add_apply, hro]; exact add_nonneg hS.1 (hsh.1 q),
      fun q => by simp only [Pi.add_apply, hro]; exact add_le_add hS.2 (hsh.2 q)⟩
  · have hro_inc : Inc (∑ i : Fin f.live, (seedBank d f e).weight x i •
        ((seedBank d f e).routed ((seedBank d f e).route x i)).run (lin (seedEnc f.latent d) x))
        (∑ i : Fin f.live, (seedBank d f e).weight y i •
        ((seedBank d f e).routed ((seedBank d f e).route y i)).run (lin (seedEnc f.latent d) y)) := by
      have hx' (r : Fin f.latent) := hsum x r; have hy' (r : Fin f.latent) := hsum y r
      simp only [dite_eq_right hl] at hx' hy'
      exact ⟨fun r => by rw [hx']; exact hS.1, fun r => by rw [hx', hy']; exact hS.2⟩
    have hp := incProj hro_inc d
    exact ⟨add_nonneg hp.1 hsh.1, add_le_add hp.2 hsh.2⟩
/-- Closed-form diagonal rank-`p` state matrix of `seedDelta` after all orthogonal writes. -/
theorem seedDeltaWrite (d p a z hIdx : ℕ) (x : RVec d) (r : Fin z) (j : Fin a) :
    write (seedDelta d p a z hIdx) 0 x r j =
      if r.val = j.val ∧ j.val < p then (((hIdx + 1) * (j.val + 1) : ℕ) : ℝ) * (∑ q, x q) ^ 2 else 0 := by
  let tgt (m : ℕ) : Rect z a := Matrix.of fun r j =>
    if r.val = j.val ∧ j.val < m then (((hIdx + 1) * (j.val + 1) : ℕ) : ℝ) * (∑ q, x q) ^ 2 else 0
  have hstep : ∀ k ≤ p,
      ((List.finRange p).take k).foldl (fun B i =>
        Matrix.of (deltaStep 1 ((seedDelta d p a z hIdx).beta i)
          (lin ((seedDelta d p a z hIdx).key i) x)
          (lin ((seedDelta d p a z hIdx).val i) x) B)) (0 : Rect z a) = tgt k := by
    intro k hk; induction k with
    | zero => ext r j; simp [tgt]
    | succ k ih =>
      have htk : (List.finRange p).take (k + 1) = (List.finRange p).take k ++ [⟨k, hk⟩] := by
        rw [List.take_succ_eq_append_getElem (by simp; omega)]; simp [List.getElem_finRange]
      rw [htk, List.foldl_append, ih (by omega), List.foldl_cons, List.foldl_nil]; ext r j
      by_cases hka : k < a
      · have hmv : matVec (tgt k) (lin (orthoKey d a k) x) r = 0 := by
          unfold matVec; rw [sum_eq_single_of_mem (⟨k, hka⟩ : Fin a) (mem_univ _)]
          · simp [tgt]
          · intro l _ hl; simp [lin, orthoKey, Matrix.mulVec, dotProduct, show l.val ≠ k from fun e => hl (Fin.ext e)]
        have hlin : ∀ l : Fin a, lin (orthoKey d a k) x l = if l.val = k then ∑ q, x q else 0 :=
          fun l => by simp [lin, orthoKey, Matrix.mulVec, dotProduct]
        have hval : lin ((((hIdx + 1) * (k + 1) : ℕ) : ℝ) • orthoKey d z k) x r =
            if r.val = k then (((hIdx + 1) * (k + 1) : ℕ) : ℝ) * ∑ q, x q else 0 := by
          simp [lin, orthoKey, Matrix.mulVec, dotProduct, mul_sum]
        simp only [seedDelta, hka, ↓reduceIte, Matrix.of_apply, deltaStep, hmv, hlin, hval, one_mul]
        by_cases hjk : j.val < k
        · simp [tgt, hjk, show j.val ≠ k by omega, show j.val < k + 1 by omega]
        · by_cases hje : j.val = k
          · by_cases hrk : r.val = k
            · simp [tgt, hje, hrk]; ring
            · simp [tgt, hje, hrk]
          · simp [tgt, hjk, hje, show ¬ j.val < k + 1 by omega]
      · simp only [seedDelta, hka, ↓reduceIte, Matrix.of_apply, deltaStep, zero_mul, add_zero, one_mul]
        simp [tgt, show j.val < k by omega, show j.val < k + 1 by omega]
  have hfull := congrFun (congrFun (hstep p le_rfl) r) j
  rw [show (List.finRange p).take p = List.finRange p by simp] at hfull
  simpa [write, tgt] using hfull
private theorem incMat {m n : ℕ} {A B : Rect m n} {x y : RVec n}
    (hA : ∀ i j, 0 ≤ A i j) (hAB : ∀ i j, A i j ≤ B i j) (h : Inc x y) :
    Inc (lin A x) (lin B y) :=
  ⟨fun i => by change 0 ≤ ∑ j, A i j * x j; exact sum_nonneg fun j _ => mul_nonneg (hA i j) (h.1 j),
   fun i => by change ∑ j, A i j * x j ≤ ∑ j, B i j * y j
               exact sum_le_sum fun j _ => mul_le_mul (hAB i j) (h.2 j) (h.1 j) ((hA i j).trans (hAB i j))⟩
private theorem incDelta {x y : RVec d} (h : Inc x y) (p a z hIdx : ℕ) (s u : Stream d) :
    Inc (deltaMap (seedDelta d p a z hIdx) s 0 x x) (deltaMap (seedDelta d p a z hIdx) u 0 y y) := by
  have hsx : 0 ≤ ∑ q, x q := sum_nonneg fun q _ => h.1 q
  have hxy : ∑ q, x q ≤ ∑ q, y q := sum_le_sum fun q _ => h.2 q
  have hq : Inc (lin (seedDelta d p a z hIdx).query x) (lin (seedDelta d p a z hIdx).query y) :=
    incMat (fun j q => by simp [seedDelta]; split_ifs <;> norm_num) (fun _ _ => le_rfl) h
  have hw : Inc (lin (write (seedDelta d p a z hIdx) 0 x) (lin (seedDelta d p a z hIdx).query x))
      (lin (write (seedDelta d p a z hIdx) 0 y) (lin (seedDelta d p a z hIdx).query y)) :=
    incMat (fun r j => by rw [seedDeltaWrite]; split_ifs <;> positivity)
      (fun r j => by rw [seedDeltaWrite, seedDeltaWrite]; split_ifs
                     · exact mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
                     · exact le_rfl) hq
  exact incMat (fun q r => by simp [seedDelta]; split_ifs <;> positivity) (fun _ _ => le_rfl) hw
private theorem firstRead (k : ParetoHub.Path) (kv : Stream d × Stream d) (x : RVec d) :
    readMap ⟨k,1,1⟩ kv 0 x = kv.2 0 := by
  have e : groups firstNine 0 1 = {{0}} := by decide
  cases k <;> simp [readMap, e, exactRead, alpha, coarse, probCell, massCell, meanCell,
    range_one, (Real.exp_pos _).ne', lin]
variable {G : HubSpec}
private theorem lookupCode (ok : ready G = true) (a : {t // t ∈ G.tables})
    (c : Context G.vocab) (t : ℕ) (j : Fin G.d) :
    (external G ok a).lookup c t j = a.val.width := by
  unfold Memory.lookup
  split <;> change lin (ones G.d a.val.width) (fun _ => 1) j = _ <;>
    simp [ones, lin, Matrix.mulVec, dotProduct]
/-- The canonical table sum is the sum of widths at the selected layer. -/
theorem injectionCode (ok : ready G = true) (k : ℕ) (c : Context G.vocab) (t : ℕ) :
    injection (canonicalModel G ok).net.tables k c t =
      fun _ => (G.tables.map fun a => if a.layer = k then (a.width : ℝ) else 0).sum := by
  change injection (G.tables.attach.map (external G ok)) _ _ _ = _
  unfold injection; rw [List.map_map]
  have e : (fun A : Memory G.d G.vocab => if A.spec.layer = k then A.lookup c t else 0) ∘
      external G ok = fun a _ => if a.val.layer = k then (a.val.width : ℝ) else 0 := by
    funext a j; simp only [Function.comp_apply, show (external G ok a).spec = a.val from rfl]
    split
    · exact lookupCode ok a c t j
    · rfl
  rw [e, List.attach_map_val (f := fun (a : Table) (_ : Fin G.d) => if a.layer = k then (a.width : ℝ) else 0)]
  induction G.tables with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, List.sum_cons, ih]; rfl
private theorem firstBranch (ok : ready G = true) (c u : Context G.vocab) (s z : Stream G.d)
    (h : Inc (s 0) (z 0)) (he : Inc ((vocabCode G ok).mat (c 0)) ((vocabCode G ok).mat (u 0)))
    (ord : ℕ) (o : Op) (ho : o ∈ G.ops) :
    let M := (canonicalModel G ok).net
    Inc (branch (cache M c s) s 0 (s 0) (seed G ok ord o ho))
      (branch (cache M u z) z 0 (z 0) (seed G ok ord o ho)) := by
  intro M
  cases o with
  | delta p n k v => exact incSum fun hi : Fin n => incDelta h p k v hi.val s z
  | feature f => exact incBank h f _
  | readKV k =>
    simp only [seed, branch, firstRead, cache]
    have h1 (v : RVec G.d) : lin (1 : Rect G.d G.d) v = v := Matrix.one_mulVec v
    change Inc (lin (1 : Rect G.d G.d) _) (lin (1 : Rect G.d G.d) _)
    rw [h1, h1]; split_ifs <;> first | exact he | exact h
/-- Every stage of `canonicalModel` is nonnegative and coordinatewise monotone on nonnegative streams at `t = 0`. -/
theorem canonicalStageMono (ok : ready G = true) (c : Context G.vocab) (i : Fin G.ops.length)
    (s z : Stream G.d) (hs : 0 ≤ s 0) (hle : s 0 ≤ z 0) :
    let M := (canonicalModel G ok).net
    0 ≤ branch (cache M c s) s 0 (s 0) (M.stages i) ∧
    branch (cache M c s) s 0 (s 0) (M.stages i) ≤ branch (cache M c z) z 0 (z 0) (M.stages i) :=
  firstBranch ok c c s z ⟨hs, hle⟩ ⟨fun q => by rw [vocabRow]; positivity, le_rfl⟩
    (before G i) (G.ops.get i) (G.ops.get_mem i)
private theorem posBranch (ok : ready G = true) (c : Context G.vocab) (s : Stream G.d)
    (hs : ∀ q, 0 < s 0 q) (ord : ℕ) (o : Op) (ho : o ∈ G.ops) (q : Fin G.d) :
    0 < branch (cache (canonicalModel G ok).net c s) s 0 (s 0) (seed G ok ord o ho) q := by
  have hd : (univ : Finset (Fin G.d)).Nonempty := ⟨⟨0, (dimensions ok).2.1⟩, mem_univ _⟩
  have hsum : 0 < ∑ j, s 0 j := sum_pos (fun j _ => hs j) hd
  cases o with
  | delta p n a z =>
    have hop : 0 < p ∧ 0 < n ∧ 0 < a ∧ 0 < z := by
      simp only [ready, Bool.and_eq_true] at ok; exact of_decide_eq_true (List.all_eq_true.mp ok.1.2 _ ho)
    change 0 < (∑ hi : Fin n, deltaMap (seedDelta G.d p a z hi.val) s 0 (s 0) (s 0)) q
    rw [Finset.sum_apply]
    apply sum_pos' (fun (hi : Fin n) _ => (incDelta ⟨fun j => (hs j).le, le_rfl⟩ p a z hi.val s s).1 q)
    refine ⟨⟨0, hop.2.1⟩, mem_univ _, ?_⟩
    let D := seedDelta G.d p a z 0
    have hq_nn (j : Fin a) : 0 ≤ lin D.query (s 0) j := by
      change 0 ≤ ∑ t : Fin G.d, (if j.val = t.val then (2 : ℝ) else 1) * s 0 t
      exact sum_nonneg fun t _ => mul_nonneg (by split_ifs <;> norm_num) (hs t).le
    have hq0 : 0 < lin D.query (s 0) ⟨0, hop.2.2.1⟩ := by
      change 0 < ∑ t : Fin G.d, (if (0 : ℕ) = t.val then (2 : ℝ) else 1) * s 0 t
      exact sum_pos (fun t _ => mul_pos (by split_ifs <;> norm_num) (hs t)) hd
    have hw_nn (r : Fin z) : 0 ≤ lin (write D 0 (s 0)) (lin D.query (s 0)) r := by
      change 0 ≤ ∑ j : Fin a, write D 0 (s 0) r j * lin D.query (s 0) j
      exact sum_nonneg fun j _ => mul_nonneg (by rw [seedDeltaWrite]; split_ifs <;> positivity) (hq_nn j)
    have hw0 : 0 < lin (write D 0 (s 0)) (lin D.query (s 0)) ⟨0, hop.2.2.2⟩ := by
      change 0 < ∑ j : Fin a, write D 0 (s 0) ⟨0, hop.2.2.2⟩ j * lin D.query (s 0) j
      exact sum_pos' (fun j _ => mul_nonneg (by rw [seedDeltaWrite]; split_ifs <;> positivity) (hq_nn j))
        ⟨⟨0, hop.2.2.1⟩, mem_univ _, mul_pos (by rw [seedDeltaWrite]; simp [hop.1]; positivity) hq0⟩
    change 0 < ∑ r : Fin z, (if q.val = r.val then ((0 + 2 : ℕ) : ℝ) else 1) *
      lin (write D 0 (s 0)) (lin D.query (s 0)) r
    exact sum_pos' (fun r _ => mul_nonneg (by split_ifs <;> positivity) (hw_nn r))
      ⟨⟨0, hop.2.2.2⟩, mem_univ _, mul_pos (by split_ifs <;> positivity) hw0⟩
  | readKV k =>
    simp only [seed, branch, firstRead, cache]
    have h1 (v : RVec G.d) : lin (1 : Rect G.d G.d) v = v := Matrix.one_mulVec v
    change 0 < lin (1 : Rect G.d G.d) _ q; rw [h1]
    split_ifs
    · change 0 < (vocabCode G ok).mat (c 0) q; rw [vocabRow]; positivity
    · exact hs q
  | feature f =>
    have hop : 0 < f.live ∧ f.live ≤ f.experts ∧ 0 < f.latent ∧ 0 < f.width := by
      simp only [ready, Bool.and_eq_true] at ok; exact of_decide_eq_true (List.all_eq_true.mp ok.1.2 _ ho)
    have hsh : 0 ≤ (∑ i : Fin f.shared, (seedExpert G.d f.width f.square ((i.val + 1 : ℕ) : ℝ)).run (s 0)) q :=
      (incSum fun i : Fin f.shared => incExpert ⟨fun j => (hs j).le, le_rfl⟩ f.width f.square
        (c₁ := ((i.val + 1 : ℕ) : ℝ)) (c₂ := ((i.val + 1 : ℕ) : ℝ)) (Nat.cast_nonneg _) le_rfl).1 q
    have hterm (r : Fin f.latent) :
        0 < (∑ i : Fin f.live, (seedBank G.d f hop.2.1).weight (s 0) i •
          ((seedBank G.d f hop.2.1).routed ((seedBank G.d f hop.2.1).route (s 0) i)).run
            (if hl : f.latent = G.d then castVec hl.symm (s 0) else lin (seedEnc f.latent G.d) (s 0))) r := by
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, seedRouted_eval G.d (dimensions ok).2.1 f hop.2.2.1 hop.2.1]
      refine sum_pos (fun i _ => mul_pos ?_ (mul_pos (Nat.cast_pos.mpr hop.2.2.2) (actVal_pos _ (hs _))))
        ⟨⟨0, hop.1⟩, mem_univ _⟩
      by_cases h1 : f.experts = 1
      · simp [Experts.weight, h1]
      · simp [Experts.weight, h1, routeGate_pos]
    simp only [seed, branch, Experts.run, Pi.add_apply]; refine add_pos_of_pos_of_nonneg ?_ hsh
    split_ifs with hl
    · simpa [castVec, dite_eq_left hl] using hterm ⟨q.val, hl.symm ▸ q.isLt⟩
    · change 0 < ∑ j : Fin f.latent, (1 : ℝ) * _
      exact sum_pos (fun j _ => by
        rw [one_mul]; have hj := hterm j; simp only [dite_eq_right hl] at hj; exact hj) ⟨⟨0, hop.2.2.1⟩, mem_univ _⟩
private theorem injNonneg (G : HubSpec) (k : ℕ) :
    0 ≤ (G.tables.map fun a => if a.layer = k then (a.width : ℝ) else 0).sum := by
  apply List.sum_nonneg; simp only [List.forall_mem_map]; intro a _; split_ifs <;> positivity
private theorem opsPos (ok : ready G = true) : 0 < G.ops.length := by
  have h0 : 0 < nr G + nt G := by
    simp only [ready, Bool.and_eq_true, decide_eq_true_eq] at ok; exact ok.1.1.1.2.2.1
  cases hxs : G.ops with | nil => simp [hxs, nr, nt, tally] at h0 | cons _ _ => simp
private def Grows (x y : RVec d) := ∀ i, 0 < x i ∧ x i < y i
private theorem growsInc {x y : RVec d} (h : Grows x y) : Inc x y := ⟨fun i => (h i).1.le, fun i => (h i).2.le⟩
private theorem initCode (ok : ready G = true) (c u : Context G.vocab) (lt : c 0 < u 0) :
    Grows ((vocabCode G ok).mat (c 0)) ((vocabCode G ok).mat (u 0)) := by
  rw [vocabRow, vocabRow]; intro q; dsimp only
  have hlt : 2 * ((c 0).val + 1) + 1 < 2 * ((u 0).val + 1) := by have : (c 0).val < (u 0).val := lt; omega
  have hcast : ((2 * ((c 0).val + 1) : ℕ) : ℝ) + 1 < ((2 * ((u 0).val + 1) : ℕ) : ℝ) := by exact_mod_cast hlt
  refine ⟨by split_ifs <;> positivity, ?_⟩; split_ifs <;> linarith
private theorem mixAt (ok : ready G = true) (hr : 1 < G.rails) (c : Context G.vocab)
    (i : Fin G.ops.length) (s : ℕ → RailState G.rails G.d) (r : Fin G.rails) (q : Fin G.d) :
    let M := (canonicalModel G ok).net
    let P := asymMix (Nat.zero_lt_of_lt hr)
    mixStep M c i s 0 r q = (∑ k, P.mix r k • s 0 k) q +
      P.output r * branch (cache M c (fun j => ∑ a, P.input a • s j a))
        (fun j => ∑ a, P.input a • s j a) 0 (∑ a, P.input a • s 0 a) (M.stages i) q := by
  intro M P; unfold mixStep; rw [dite_eq_left (show 1 < M.rails from hr)]; rfl
private theorem mixAt1 (ok : ready G = true) (hr : ¬ 1 < G.rails) (c : Context G.vocab)
    (i : Fin G.ops.length) (s : ℕ → RailState G.rails G.d) (r : Fin G.rails) (q : Fin G.d) :
    let M := (canonicalModel G ok).net
    mixStep M c i s 0 r q = s 0 r q +
      branch (cache M c (fun j => s j r)) (fun j => s j r) 0 (s 0 r) (M.stages i) q := by
  intro M; unfold mixStep; rw [dite_eq_right (show ¬ 1 < M.rails from hr)]; rfl
private theorem advMono (ok : ready G = true) (c u : Context G.vocab)
    (he : Inc ((vocabCode G ok).mat (c 0)) ((vocabCode G ok).mat (u 0)))
    (i : Fin G.ops.length) (s z : ℕ → RailState G.rails G.d) (h : ∀ r, Grows (s 0 r) (z 0 r))
    (r : Fin G.rails) :
    Grows (advance (canonicalModel G ok).net c i s 0 r) (advance (canonicalModel G ok).net u i z 0 r) := by
  let M := (canonicalModel G ok).net
  have hmix : Grows (mixStep M c i s 0 r) (mixStep M u i z 0 r) := by
    by_cases hr : 1 < G.rails
    · let P := asymMix (Nat.zero_lt_of_lt hr)
      have hne : (univ : Finset (Fin G.rails)).Nonempty := ⟨r, mem_univ _⟩
      have hu : Grows (∑ a, P.input a • s 0 a) (∑ a, P.input a • z 0 a) := fun q => by
        simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
        have hp (a : Fin G.rails) : 0 < P.input a := by change 0 < (G.rails : ℝ)⁻¹; positivity
        exact ⟨sum_pos (fun a _ => mul_pos (hp a) (h a q).1) hne,
          sum_lt_sum_of_nonempty hne fun a _ => mul_lt_mul_of_pos_left (h a q).2 (hp a)⟩
      have hbr := firstBranch ok c u (fun j => ∑ a, P.input a • s j a)
        (fun j => ∑ a, P.input a • z j a) (growsInc hu) he (before G i) (G.ops.get i) (G.ops.get_mem i)
      have hm : Grows (∑ k, P.mix r k • s 0 k) (∑ k, P.mix r k • z 0 k) := fun q => by
        simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
        have hp (k : Fin G.rails) : 0 < P.mix r k := by
          change 0 < (if r = k then (1 / 2 : ℝ) else 0) + (2 * (G.rails : ℝ))⁻¹; split_ifs <;> positivity
        exact ⟨sum_pos (fun k _ => mul_pos (hp k) (h k q).1) hne,
          sum_lt_sum_of_nonempty hne fun k _ => mul_lt_mul_of_pos_left (h k q).2 (hp k)⟩
      have ho : 0 < P.output r := by change 0 < (r.val + 1 : ℝ); positivity
      intro q; rw [mixAt ok hr c i s r q, mixAt ok hr u i z r q]
      exact ⟨add_pos_of_pos_of_nonneg (hm q).1 (mul_nonneg ho.le (hbr.1 q)),
        add_lt_add_of_lt_of_le (hm q).2 (mul_le_mul_of_nonneg_left (hbr.2 q) ho.le)⟩
    · have hbr := firstBranch ok c u (fun j => s j r) (fun j => z j r)
        (growsInc (h r)) he (before G i) (G.ops.get i) (G.ops.get_mem i)
      intro q; rw [mixAt1 ok hr c i s r q, mixAt1 ok hr u i z r q]
      exact ⟨add_pos_of_pos_of_nonneg (h r q).1 (hbr.1 q), add_lt_add_of_lt_of_le (h r q).2 (hbr.2 q)⟩
  unfold advance; split_ifs
  · let k := tally tick (M.spec.ops.take i.val)
    change Grows (mixStep M c i s 0 r + injection M.tables k c 0) (mixStep M u i z 0 r + injection M.tables k u 0)
    rw [injectionCode ok k c 0, injectionCode ok k u 0]
    exact fun q => ⟨add_pos_of_pos_of_nonneg (hmix q).1 (injNonneg G k), add_lt_add_left (hmix q).2 _⟩
  · exact hmix
private theorem traceCode (ok : ready G = true) (c u : Context G.vocab) (lt : c 0 < u 0)
    (j : ℕ) (r : Fin G.rails) :
    Grows (evalRails (canonicalModel G ok).net c j 0 r) (evalRails (canonicalModel G ok).net u j 0 r) := by
  induction j generalizing r with
  | zero => exact initCode ok c u lt
  | succ j ih =>
    by_cases hj : j < G.ops.length
    · rw [nextRails _ _ _ hj, nextRails _ _ _ hj]
      exact advMono ok c u (growsInc (initCode ok c u lt)) ⟨j, hj⟩ _ _ ih r
    · rw [stopRails _ _ _ hj, stopRails _ _ _ hj]; exact ih r
/-- Every coordinate on every rail of `canonicalModel` stays strictly positive at every depth. -/
theorem canonicalPosTrace (ok : ready G = true) (c : Context G.vocab) (j : ℕ) (r : Fin G.rails) (q : Fin G.d) :
    0 < evalRails (canonicalModel G ok).net c j 0 r q := by
  let M := (canonicalModel G ok).net
  induction j generalizing r q with
  | zero => change 0 < (vocabCode G ok).mat (c 0) q; rw [vocabRow]; positivity
  | succ j ih =>
    by_cases hj : j < G.ops.length
    · rw [nextRails _ _ _ hj]; have hne : (univ : Finset (Fin G.rails)).Nonempty := ⟨r, mem_univ _⟩
      have hmix : 0 < mixStep M c ⟨j, hj⟩ (evalRails M c j) 0 r q := by
        by_cases hr : 1 < G.rails
        · let P := asymMix (Nat.zero_lt_of_lt hr)
          have hu : ∀ l, 0 < (∑ a, P.input a • evalRails M c j 0 a) l := fun l => by
            simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
            exact sum_pos (fun a _ => mul_pos (by change 0 < (G.rails : ℝ)⁻¹; positivity) (ih a l)) hne
          have hbr := posBranch ok c (fun t => ∑ a, P.input a • evalRails M c j t a) hu (before G ⟨j, hj⟩) (G.ops.get ⟨j, hj⟩) (G.ops.get_mem ⟨j, hj⟩) q
          have hm : 0 < (∑ k, P.mix r k • evalRails M c j 0 k) q := by
            simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
            exact sum_pos (fun k _ => mul_pos (by change 0 < (if r = k then (1/2 : ℝ) else 0) + (2 * (G.rails : ℝ))⁻¹; split_ifs <;> positivity) (ih k q)) hne
          rw [mixAt ok hr c ⟨j, hj⟩ (evalRails M c j) r q]; exact add_pos hm (mul_pos (by change 0 < (r.val + 1 : ℝ); positivity) hbr)
        · have hbr := posBranch ok c (fun t => evalRails M c j t r) (fun l => ih r l) (before G ⟨j, hj⟩) (G.ops.get ⟨j, hj⟩) (G.ops.get_mem ⟨j, hj⟩) q
          rw [mixAt1 ok hr c ⟨j, hj⟩ (evalRails M c j) r q]; exact add_pos (ih r q) hbr
      unfold advance; split_ifs
      · change 0 < mixStep M c ⟨j, hj⟩ (evalRails M c j) 0 r q + injection M.tables _ c 0 q
        rw [injectionCode]; exact add_pos_of_pos_of_nonneg hmix (injNonneg G _)
      · exact hmix
    · rw [stopRails _ _ _ hj]; exact ih r q
private theorem railOrder (ok : ready G = true) (hr : 1 < G.rails) (c : Context G.vocab)
    (j : ℕ) (hj : 1 ≤ j) (r₁ r₂ : Fin G.rails) (hlt : r₁.val < r₂.val) (q : Fin G.d) :
    evalRails (canonicalModel G ok).net c j 0 r₁ q < evalRails (canonicalModel G ok).net c j 0 r₂ q := by
  let M := (canonicalModel G ok).net; have hL := opsPos ok
  induction j with
  | zero => omega
  | succ k ih =>
    by_cases hk : k < G.ops.length
    · rw [nextRails _ _ _ hk]
      let P := asymMix (Nat.zero_lt_of_lt hr)
      have hne : (univ : Finset (Fin G.rails)).Nonempty := ⟨r₁, mem_univ _⟩
      have hu : ∀ l, 0 < (∑ a, P.input a • evalRails M c k 0 a) l := fun l => by
        simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
        exact sum_pos (fun a _ => mul_pos (by change 0 < (G.rails : ℝ)⁻¹; positivity) (canonicalPosTrace ok c k a l)) hne
      have hbr : 0 < branch (cache M c (fun t => ∑ a, P.input a • evalRails M c k t a))
          (fun t => ∑ a, P.input a • evalRails M c k t a) 0
          (∑ a, P.input a • evalRails M c k 0 a) (M.stages ⟨k, hk⟩) q :=
        posBranch ok c (fun t => ∑ a, P.input a • evalRails M c k t a) hu
          (before G ⟨k, hk⟩) (G.ops.get ⟨k, hk⟩) (G.ops.get_mem ⟨k, hk⟩) q
      have hmix_eq (r : Fin G.rails) :
          (∑ a, P.mix r a • evalRails M c k 0 a) q =
            (1 / 2 : ℝ) * evalRails M c k 0 r q + (2 * (G.rails : ℝ))⁻¹ * ∑ a, evalRails M c k 0 a q := by
        simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, P, asymMix, Matrix.of_apply,
          add_mul, sum_add_distrib, ← mul_sum]
        congr 1; rw [sum_eq_single_of_mem r (mem_univ _)]
        · simp
        · intro a _ ha; simp [ha.symm]
      have hle : evalRails M c k 0 r₁ q ≤ evalRails M c k 0 r₂ q := by
        cases k with
        | zero => exact le_rfl
        | succ m => exact (ih (Nat.succ_le_succ (Nat.zero_le _))).le
      have hout : P.output r₁ < P.output r₂ := by
        change (r₁.val + 1 : ℝ) < (r₂.val + 1 : ℝ); exact_mod_cast Nat.succ_lt_succ hlt
      have hstep : mixStep M c ⟨k, hk⟩ (evalRails M c k) 0 r₁ q < mixStep M c ⟨k, hk⟩ (evalRails M c k) 0 r₂ q := by
        rw [mixAt ok hr c ⟨k, hk⟩ (evalRails M c k) r₁ q, mixAt ok hr c ⟨k, hk⟩ (evalRails M c k) r₂ q, hmix_eq r₁, hmix_eq r₂]
        linarith [mul_le_mul_of_nonneg_left hle (by norm_num : (0 : ℝ) ≤ 1 / 2), mul_lt_mul_of_pos_right hout hbr]
      unfold advance; split_ifs
      · exact add_lt_add_left hstep _
      · exact hstep
    · rw [stopRails _ _ _ hk]; exact ih (by omega)
private theorem countBanks (M : Net d v L) : (readBanks M).length = nt M.spec := by
  unfold readBanks nt; change _ = tally _ (List.ofFn (tag ∘ M.stages)); rw [← List.map_ofFn]
  induction List.ofFn M.stages with
  | nil => rfl
  | cons a l ih => cases a <;> simp [tag, denseFF, tally, List.filterMap_cons, readIndex] at ih ⊢ <;> omega
/-- Two different read occurrences access the same physical bank. -/
theorem sharedBankCollision (M : HubModel G) (h : G.banks < nt G) :
    ∃ i j : Fin (readBanks M.net).length, i ≠ j ∧
      (readBanks M.net).get i = (readBanks M.net).get j := by
  apply Fintype.exists_ne_map_eq_of_card_lt
  rw [Fintype.card_fin, Fintype.card_fin, countBanks]
  change M.net.spec.banks < _; rw [M.shape]; exact h
private theorem ticks (xs : List Op) : tally tick xs =
    tally (fun x : Op => match x with | .delta .. => 1 | .readKV _ => 0 | .feature _ => 0) xs +
    tally (fun x : Op => match x with | .delta .. => 0 | .readKV _ => 1 | .feature _ => 0) xs := by
  induction xs with
  | nil => rfl
  | cons a l ih => cases a <;> simp [tick, tally] at ih ⊢ <;> omega
private theorem reach (xs : List Op) (k : ℕ) (h : k < tally tick xs) :
    ∃ i : Fin xs.length, tick (xs.get i) = 1 ∧ tally tick (xs.take i.val) = k := by
  induction xs generalizing k with
  | nil => exact False.elim (Nat.not_lt_zero _ h)
  | cons a l ih =>
    change k < tick a + tally tick l at h
    by_cases hk : k < tick a
    · have p : tick a ≤ 1 := by cases a <;> simp [tick]
      exact ⟨⟨0,by simp⟩,show tick a = 1 by omega,show 0 = k by omega⟩
    · obtain ⟨i,hi,he⟩ := ih (k-tick a) (by omega)
      exact ⟨i.succ,hi,show tick a + tally tick (l.take i.val) = k by omega⟩
/-- Every declared table reaches its mixer, where the full mixed residual update
includes a strictly positive lookup sum on every rail and coordinate. -/
theorem tableInjection (ok : ready G = true) (a : Table) (ha : a ∈ G.tables) :
    let M := (canonicalModel G ok).net
    ∃ i : Fin G.ops.length, tick (tag (M.stages i)) = 1 ∧
      tally tick (G.ops.take i.val) = a.layer ∧
      ∀ c t r, evalRails M c (i.val+1) t r = mixStep M c i (evalRails M c i.val) t r +
        injection M.tables a.layer c t ∧ ∀ q, 0 < injection M.tables a.layer c t q := by
  intro M
  have ht := ok; simp only [ready, Bool.and_eq_true] at ht
  have hp := of_decide_eq_true (List.all_eq_true.mp ht.2 _ ha)
  obtain ⟨i,hi,he⟩ := reach G.ops a.layer (by rw [ticks]; exact hp.1)
  have eq : M.spec.ops = G.ops := congrArg HubSpec.ops (canonicalModel G ok).shape
  have e : tag (M.stages i) = G.ops.get i := by
    suffices ∀ o (h : o ∈ G.ops), tag (seed G ok (before G i) o h) = o from this _ _
    intro o h; cases o <;> rfl
  have ne : M.tables.isEmpty = false := by
    have et : M.tables.map Memory.spec = G.tables := congrArg HubSpec.tables (canonicalModel G ok).shape
    cases hx : M.tables with
    | nil => rw [← et,hx] at ha; contradiction
    | cons => rfl
  refine ⟨i, e ▸ hi, he, fun c t r => ?_⟩
  constructor
  · rw [nextRails _ _ _ i.isLt]
    have hfi : (⟨i.val, i.isLt⟩ : Fin G.ops.length) = i := rfl
    rw [hfi]; unfold advance
    rw [ite_eq_left ⟨by rw [e, hi], ne⟩, eq, he]
  · intro q
    change 0 < injection (canonicalModel G ok).net.tables _ _ _ _
    rw [injectionCode]
    let f (x : Table) := if x.layer = a.layer then (x.width : ℝ) else 0
    have lb := List.single_le_sum (l := G.tables.map f)
      (by simpa only [List.forall_mem_map] using fun x (_ : x ∈ G.tables) => show 0 ≤ f x by dsimp [f]; split_ifs <;> positivity)
      (f a) (List.mem_map_of_mem ha)
    exact lt_of_lt_of_le (by simpa [f] using (Nat.cast_pos (α := ℝ)).mpr hp.2.2.1) lb
/-- Strict token separation survives arbitrary depth and the factored readout. -/
theorem canonicalModel_nontrivial (ok : ready G = true) (c u : Context G.vocab) (lt : c 0 < u 0) :
    let M := (canonicalModel G ok).net
    (∀ j r i, 0 < evalRails M c j 0 r i ∧ evalRails M c j 0 r i < evalRails M u j 0 r i) ∧
    ∀ i, 0 < evalLogits M c 0 i ∧ evalLogits M c 0 i < evalLogits M u 0 i := by
  intro M; refine ⟨traceCode ok c u lt, fun i => ?_⟩
  have e : M.head = (vocabCode G ok).mat := by unfold Net.head; split <;> rfl
  have hpos (j : Fin G.d) : 0 < (vocabCode G ok).mat i j := by rw [vocabRow]; dsimp only; split_ifs <;> positivity
  have f (w : Context G.vocab) : evalLogits M w 0 i =
      ∑ j, (vocabCode G ok).mat i j * evalHidden M w G.ops.length 0 j := by
    unfold evalLogits; rw [e, show M.bias = 0 from rfl, add_zero]; rfl
  rw [f, f]; have hd : (univ : Finset (Fin G.d)).Nonempty := ⟨⟨0, (dimensions ok).2.1⟩, mem_univ _⟩
  have g := traceCode ok c u lt G.ops.length M.primary
  exact ⟨sum_pos (fun j _ => mul_pos (hpos j) (g j).1) hd,
    sum_lt_sum_of_nonempty hd fun j _ => mul_lt_mul_of_pos_left (g j).2 (hpos j)⟩
/-- In multi-rail models two distinct streams have strictly separated positive terminal coordinates. -/
theorem multipleRails (ok : ready G = true) (h : 1 < G.rails) :
    let M := (canonicalModel G ok).net
    ∃ c r s, r ≠ s ∧ ∀ j, 0 < evalRails M c G.ops.length 0 r j ∧
      evalRails M c G.ops.length 0 r j < evalRails M c G.ops.length 0 s j := by
  have hv := (dimensions ok).2.2.1; let c : Context G.vocab := fun _ => ⟨0, by omega⟩
  exact ⟨c, ⟨0, (dimensions ok).1⟩, ⟨1, h⟩, fun e => Nat.zero_ne_one (congrArg Fin.val e),
    fun j => ⟨canonicalPosTrace ok c G.ops.length ⟨0, (dimensions ok).1⟩ j,
      railOrder ok h c G.ops.length (opsPos ok) ⟨0, (dimensions ok).1⟩ ⟨1, h⟩ Nat.zero_lt_one j⟩⟩
/-- Each canonical output row has its own positive coordinate-distinguishing code. -/
theorem canonicalRow (ok : ready G = true) (i : Fin G.vocab) :
    let M := (canonicalModel G ok).net
    M.head = M.embed.mat ∧ M.head i = fun q =>
      ((2 * (i.val + 1) : ℕ) : ℝ) + if i.val < G.head ∧ q.val = i.val % G.d then 1 else 0 := by
  intro M; have e : M.head = M.embed.mat := by unfold Net.head; split <;> rfl
  exact ⟨e, by rw [e]; exact vocabRow G ok i⟩
/-- Per-bank cache semantics: shared banks (`1 < bankUseCount M i`) are independent of the
consuming layer stream, while private banks (`bankUseCount M i ≤ 1`) use the consuming layer stream. -/
theorem sharedCache (M : Net d v L) (c : Context v) (s u : Stream d) (i : Fin M.banks) :
    (1 < bankUseCount M i → cache M c s i = cache M c u i) ∧
    (bankUseCount M i ≤ 1 → cache M c s i =
      (fun t => lin (M.pool i).key (s t), fun t => lin (M.pool i).val (s t))) :=
  ⟨fun h => by simp only [cache, ite_eq_left h],
   fun h => by simp only [cache, ite_eq_right (show ¬ 1 < bankUseCount M i by omega)]⟩
end
end Chord.V80.ExecutableHub
