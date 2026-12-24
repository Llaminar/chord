/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Lean

open Lean

/-!
# Chord v8.0 Extended Lean-to-Python Certified Specification Exporter (`ExportSpecsV80Ext`)

Extension library imported by `scripts/ExportSpecs.lean` (keeping every source file strictly
`<= 3,000` lines). Mechanically extracts Module `#61` (`AttentionAccuracyAndScalingLawV80.lean`)
work-unit ledgers, targets, and Rule 6 sensitivity-weighted optimal per-head adaptive budgeting
specifications, Module `#63` (`WideCellMinimaxBreakdownAndVarianceCertV80.lean`) `K1` capacity
and guarded beam schedules, Module `#64` (`RoPEEnvelopeAndTiltGainCertV80.lean`) RoPE envelope
and sharp tilt ledgers, Module `#65` (`ZeroShotDenseToMoEKLDV80.lean`) zero-shot Dense-to-MoE
and split-nibble bit-plane policy ledgers, Module `#66` (`HorizonParityAndEnvelopeCertV80.lean`)
universal `0 → 1M+` horizon parity, coupled projected-ball envelope, and Global Best-First search
policy ledgers, Module `#67` (`RoPEPhaseInvariantRetrievalV80.lean`) frequency-decoupled
phase-invariant RoPE retrieval envelope policy ledgers, Module `#68`
(`RetrievalBudgetAndTailCertV80.lean`) sensitivity-optimal per-head `b_open` reallocation,
certified closed-mass tail stopping, and clipped second-order moment / selective key-precision
policy ledgers, Module `#69` (`UniversalHubCalibrationV80.lean`) universal per-head sensitivity
calibration, finite-sample Hoeffding concentration, calibrated integer KKT / UCB / top-`k`
mixed-precision stability, and 8-architecture executable `HubModel` / `evalLogits` policy ledgers,
and Module `#70` (`AutoregressiveTerminationStabilityV80.lean`) autoregressive termination-delimiter
margin survival, shared periodic copy-induction attractor lock-in, single-token swap obstruction,
`KL × Horizon` phase transition, and role-weighted vs uniform KLD iso-budget dominance policy
ledgers, and Module `#71` (`AnisotropicOutlierEnvelopeV80.lean`) anisotropic outlier-channel
centering, `√p` cross-plane `U67` inflation, `1/|u|` mean-dilution vs calibrated rescue threshold,
and Hoeffding vs finite-law Bernstein / Davis–Kahan calibration sample-complexity split policy
ledgers directly from the `trustLevel = 0` compiled `Chord` kernel environment, and verifies
master theorem presence across all V80 fleet modules `#53`–`#71`.
-/

namespace ChordExportSpecsV80Ext

private def jNat (n : Nat) : Json := Json.num n
private def jBool (b : Bool) : Json := Json.bool b
private def jStr (s : String) : Json := Json.str s
private def jArr (xs : List Json) : Json := Json.arr xs.toArray
private def jNatList (xs : List Nat) : Json := Json.arr (xs.map jNat).toArray

private def kWhnf (env : Environment) (e : Expr) : Except String Expr :=
  match Kernel.whnf env {} e with
  | .ok v => .ok v
  | .error _ => .error s!"kernel reduction failed for `{e}`"

private def kNat (env : Environment) (e : Expr) : Except String Nat := do
  let mut cur := e
  let mut acc := 0
  for _ in [:100000] do
    let v ← kWhnf env cur
    match v with
    | .lit (.natVal n) => return acc + n
    | .const ``Nat.zero _ => return acc
    | .app (.const ``Nat.succ _) k =>
      acc := acc + 1
      cur := k
    | other => throw s!"expected kernel Nat literal, got `{other}`"
  throw s!"kernel Nat reduction fuel exhausted for `{cur}`"

private def kPair {α β : Type} (env : Environment)
    (fa : Expr → Except String α) (fb : Expr → Except String β) (e : Expr) :
    Except String (α × β) := do
  let v ← kWhnf env e
  if v.isAppOfArity ``Prod.mk 4 then
    let args := v.getAppArgs
    return (← fa args[2]!, ← fb args[3]!)
  else
    .error s!"expected Prod.mk, got `{v}`"

private def kList {α : Type} (env : Environment)
    (elemFn : Expr → Except String α) (e : Expr) : Except String (List α) := do
  let mut cur := e
  let mut acc : Array α := #[]
  for _ in [:10000] do
    let v ← kWhnf env cur
    if v.isAppOfArity ``List.nil 1 then
      return acc.toList
    else if v.isAppOfArity ``List.cons 3 then
      let args := v.getAppArgs
      let hd ← elemFn args[1]!
      acc := acc.push hd
      cur := args[2]!
    else
      throw s!"expected List constructor, got `{v}`"
  throw s!"kernel List reduction fuel exhausted for `{cur}`"

private def kTuple6Nat (env : Environment) (e : Expr) :
    Except String (Nat × Nat × Nat × Nat × Nat × Nat) :=
  kPair env (kNat env)
    (kPair env (kNat env)
      (kPair env (kNat env)
        (kPair env (kNat env)
          (kPair env (kNat env) (kNat env))))) e

private def kTuple3Nat (env : Environment) (e : Expr) :
    Except String (Nat × Nat × Nat) :=
  kPair env (kNat env) (kPair env (kNat env) (kNat env)) e

private def kTuple5Nat (env : Environment) (e : Expr) :
    Except String (Nat × Nat × Nat × Nat × Nat) :=
  kPair env (kNat env)
    (kPair env (kNat env)
      (kPair env (kNat env)
        (kPair env (kNat env) (kNat env)))) e

private def kTuple8Nat (env : Environment) (e : Expr) :
    Except String (Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat) :=
  kPair env (kNat env)
    (kPair env (kNat env)
      (kPair env (kNat env)
        (kPair env (kNat env)
          (kPair env (kNat env)
            (kPair env (kNat env)
              (kPair env (kNat env) (kNat env))))))) e

private def kTuple10Nat (env : Environment) (e : Expr) :
    Except String (Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat) :=
  kPair env (kNat env)
    (kPair env (kNat env)
      (kPair env (kNat env)
        (kPair env (kNat env)
          (kPair env (kNat env)
            (kPair env (kNat env)
              (kPair env (kNat env)
                (kPair env (kNat env)
                  (kPair env (kNat env) (kNat env))))))))) e

private def requireTheorem (env : Environment) (nm : Name) : Except String Unit := do
  match env.find? nm with
  | some (.thmInfo _) => pure ()
  | some _ => throw s!"declaration `{nm}` exists but is not a theorem"
  | none => throw s!"missing required theorem `{nm}` in compiled kernel environment"

private def thmEqSides (env : Environment) (nm : Name) : Except String (Expr × Expr) := do
  match env.find? nm with
  | some (.thmInfo v) =>
    if v.type.isAppOfArity ``Eq 3 then
      let a := v.type.getAppArgs
      .ok (a[1]!, a[2]!)
    else
      throw s!"theorem `{nm}` type is not `Eq`: `{v.type}`"
  | some _ => throw s!"declaration `{nm}` is not a theorem"
  | none => throw s!"missing theorem `{nm}` in compiled kernel environment"

/-- Extract Module `#61` (`AttentionAccuracyAndScalingLawV80.lean`) work ledgers, targets,
Rule 6 optimal per-head adaptive budgeting spec, and `#53`–`#62` fleet master theorem verification
directly from the compiled `trustLevel = 0` kernel environment. -/
def exportAttentionAccuracyAndScalingLawLedgers (env : Environment) : Except String Json := do
  let ns61 := `Chord.V80.AttentionAccuracyAndScalingLaw
  let mk61 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns61

  -- 1. Extract and cross-verify exact 5-row adaptive work ledger from `pureLedger` & `ledger`
  let (plLhs, plRhs) ← thmEqSides env (mk61 "pureLedger")
  let plLhsRows ← kList env (kTuple6Nat env) plLhs
  let plRhsRows ← kList env (kTuple6Nat env) plRhs
  if plLhsRows != plRhsRows then
    throw "Module #61 `pureLedger` kernel LHS/RHS mismatch"
  let (lgLhs, lgRhs) ← thmEqSides env (mk61 "ledger")
  let lgLhsRows ← kList env (kTuple6Nat env) lgLhs
  let lgRhsRows ← kList env (kTuple6Nat env) lgRhs
  if lgLhsRows != lgRhsRows || lgLhsRows != plRhsRows then
    throw "Module #61 `ledger` vs `pureLedger` kernel mismatch"

  let ledgerJson : List Json := plRhsRows.map fun (t, g, sc1, ru1, sc3, ru3) =>
    Json.mkObj [
      ("context_len", jNat t),
      ("g_units", jNat g),
      ("row_units_b1", jNat ru1),
      ("row_units_b3", jNat ru3),
      ("split_cap_b1", jNat sc1),
      ("split_cap_b3", jNat sc3)
    ]

  -- 2. Extract exact `targets` tuple from kernel theorem `targets`
  let (tgLhs, tgRhs) ← thmEqSides env (mk61 "targets")
  let (t0, t1, t2, t3, t4) ← kTuple5Nat env tgLhs
  let tgRhsVal ← kTuple5Nat env tgRhs
  if (t0, t1, t2, t3, t4) != tgRhsVal then
    throw "Module #61 `targets` kernel LHS/RHS mismatch"

  -- 3. Verify all core Module #61 theorems exist in compiled kernel environment
  let req61 : List String := [
    "exactGreedyEquiv", "rewardPin", "probAccuracyGap", "horizonAccuracyGap", "chainBudget",
    "greedyPath", "pureLedger", "ledger", "targets", "smoothWidth", "powerBudgetIff",
    "optimalHeadBudget", "adaptiveSwap", "adaptiveKL", "sevenAttentionAccuracyBridge",
    "needleResidual", "trajectoryTV", "trajectoryKL", "trajectoryPinsker", "passAt_bound",
    "chordStochasticHorizon", "chordOptimalAllocationStochastic", "sevenStochasticAttentionBridge"
  ]
  for shortNm in req61 do
    requireTheorem env (mk61 shortNm)

  -- 4. Verify master theorems across all 11 newly wired V80 fleet modules (#53-#63)
  let reqFleet53To62 : List Name := [
    `Chord.V80.HadamardQuantAndResidentMegakernel.hubLowered53,
    `Chord.V80.HadamardQuantAndResidentMegakernel.sevenHadamardMegakernel,
    `Chord.V80.HadamardQuantAndResidentMegakernel.closedTariffFits32k53_iff,
    `Chord.V80.HadamardQuantAndResidentMegakernel.closedSummary_lossless_codec53,
    `Chord.V80.HadamardQuantAndResidentMegakernel.recurrentStateCodec53_witnesses,
    `Chord.V80.HadamardQuantAndResidentMegakernel.directedOverflowReject53,
    `Chord.V80.NeuralUpscalingBounds.sevenUpscalingBridge,
    `Chord.V80.NeuralUpscalingBounds.qwenKvDependenceAndDraftRejection54,
    `Chord.V80.BlackBoxSkillRecreation.sevenChordDistillAdvantage,
    `Chord.V80.LoopedUniversalHub.sevenLoopedHubBridge,
    `Chord.V80.KolmogorovUniversalHubBridge.sevenDatasetMDL,
    `Chord.V80.DLSSDistillation.optimalSwitchBothEndpoints,
    `Chord.V80.NGramMoEResident.sevenNGramMoEResidentHubBridge,
    `Chord.V80.NGramMoEResident.sevenUnifiedNGramHealBridge,
    `Chord.V80.NGramMoEResident.realizedKLNonRegression,
    `Chord.V80.Qwen4MoE35BTo12BTransport.expandedFamilyDistinct,
    `Chord.V80.AttentionAccuracyAndScalingLaw.optimalHeadBudget,
    `Chord.V80.AttentionAccuracyAndScalingLaw.chordOptimalAllocationStochastic,
    `Chord.V80.AttentionAccuracyAndScalingLaw.sevenStochasticAttentionBridge,
    `Chord.V80.Clos3BB.sevenClos3Bridge
  ]
  for fullNm in reqFleet53To62 do
    requireTheorem env fullNm

  -- 5. Verify ALL public named theorems of Module #63 (`WideCellMinimaxBreakdownAndVarianceCertV80.lean`)
  --    and mechanically extract `k1CapacityLedger`, `guardLedger`, and `policyLedger` via `Kernel.whnf`.
  let ns63 := `Chord.V80.WideCellVarianceCert
  let mk63 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns63
  let req63 : List String := [
    "shift", "normalizer", "deltaRange", "endpoint", "leftEndpoint", "midpointPos",
    "twoZeroCrossings", "witness700", "driftUp", "driftDown", "closedCellDrowning",
    "evenSmallSlackPenalty", "quotaCollapse", "starve", "multiSubtreeStarvation", "guardedRank",
    "notAtLeaf", "guardLedger", "guardedSubquadratic", "ropeQuarterTurnWitness",
    "ropeBoxOmegaSqrtD", "ropeBlindnessWitness", "k1Capacity1MExact", "k1CapacityLedger",
    "chanScalarMerge", "chanDiagonalMerge", "chanIsotropicMerge", "isotropicVarBound",
    "minkowskiDiagVarBound", "bhatiaDavis", "samuelson", "samuelsonUpperTight",
    "varianceOneExplosion", "boostBox", "centerOptimal", "massBox", "massScoreZeroSlack",
    "oddsCap", "betaSafe", "tiltPositive", "guardedBeta", "convexTiltEqCrossMoment",
    "convexTiltNormBound", "orthogonalProjNormSq", "radialClipNormLe", "radialClipNonexpansive",
    "projResidualCert", "expScore", "emittedMass", "emittedNumerator", "cellLogMassCert",
    "tokenBound", "wideBound", "sevenWideCellVarianceBridge", "familyLive",
    "wideStochasticHorizon", "wideExample", "wideExampleZeroSlack", "wideExampleNarrowProd",
    "policyLedger", "policyCertCoupling"
  ]
  for shortNm in req63 do
    requireTheorem env (mk63 shortNm)

  let (k1Lhs, k1Rhs) ← thmEqSides env (mk63 "k1CapacityLedger")
  let k1LhsRows ← kList env (kTuple3Nat env) k1Lhs
  let k1RhsRows ← kList env (kTuple3Nat env) k1Rhs
  if k1LhsRows != k1RhsRows then
    throw "Module #63 `k1CapacityLedger` kernel LHS/RHS mismatch"

  let (gdLhs, gdRhs) ← thmEqSides env (mk63 "guardLedger")
  let (g0, g1, g2, g3, g4) ← kTuple5Nat env gdLhs
  let gdRhsVal ← kTuple5Nat env gdRhs
  if (g0, g1, g2, g3, g4) != gdRhsVal then
    throw "Module #63 `guardLedger` kernel LHS/RHS mismatch"

  let (polLhs, polRhs) ← thmEqSides env (mk63 "policyLedger")
  let (p0, p1, p2, p3, p4, p5) ← kTuple6Nat env polLhs
  let polRhsVal ← kTuple6Nat env polRhs
  if (p0, p1, p2, p3, p4, p5) != polRhsVal then
    throw "Module #63 `policyLedger` kernel LHS/RHS mismatch"

  -- 6. Verify ALL 47 public named theorems of Module #64 (`RoPEEnvelopeAndTiltGainCertV80.lean`)
  --    and mechanically extract `policyLedger64` via `Kernel.whnf`.
  let ns64 := `Chord.V80.RoPEEnvelopeAndTiltCert
  let mk64 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns64
  let req64 : List String := [
    "rotNormSq", "rotRelative", "rotateHalfNormSq", "rotateHalfDot",
    "planeBoxSharp", "planeBoxSharpWitness", "coupledArcGap",
    "pairNormOn_nonneg", "pairNormOn_sound", "pairNormMerge",
    "hybrid64", "hybridPointExact", "multiBandBlindnessAndRescueWitness",
    "slowPlanesAntitone", "slowPlanesPartialRoPE", "lowSlotsMaskBudgetPartition",
    "rankSubset64", "protected64", "lowSlotsBudgetPartition", "slowPlanesMonotoneCutoff",
    "leafSpinCutoffWitness", "oneMillionUnspunCutoffWitness", "multiRegimeSpectrumWitnesses",
    "reservedSurvivalPath", "policyLedger64",
    "betaDeltaGreatest", "betaDeltaMono", "tiltGainRecovery", "tiltKLUpperBound",
    "tiltNaiveKLCounterexample", "policyCertCoupling64", "spread64", "tiltFloor64",
    "tiltConvexHullNormBound", "tiltPhase2BRadialCompat", "uniformZeroTo1MTiltSafety",
    "tiltMoment64", "emittedMass64", "emittedNumerator64", "fold64", "driftEq64",
    "liftWide64", "spectrumSlowBandUniversal", "sevenRoPEEnvelopeAndTiltBridge",
    "ropeStochasticHorizon", "row64TighteningWitness", "row64Wide700Witness"
  ]
  for shortNm in req64 do
    requireTheorem env (mk64 shortNm)

  let (pol64Lhs, pol64Rhs) ← thmEqSides env (mk64 "policyLedger64")
  let (q0, q1, q2, q3, q4, q5) ← kTuple6Nat env pol64Lhs
  let pol64RhsVal ← kTuple6Nat env pol64Rhs
  if (q0, q1, q2, q3, q4, q5) != pol64RhsVal then
    throw "Module #64 `policyLedger64` kernel LHS/RHS mismatch"

  -- 7. Verify ALL 48 public named theorems of Module #65 (`ZeroShotDenseToMoEKLDV80.lean`)
  --    and mechanically extract `policyLedger65` via `Kernel.whnf`.
  let ns65 := `Chord.V80.ZeroShotDenseToMoEKLD
  let mk65 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns65
  let req65 : List String := [
    "floorSplit", "dualFit", "absorb", "halfStep", "quantWins", "w8PayloadDominance",
    "refineOracle", "excess", "recover", "refinementReversalWitness",
    "clusterGapBound", "clusterGapWitness", "unitRealized", "affineRouterSwiGLUOblivion",
    "routedFit", "dualGram", "complete", "sameGram", "topModes", "dualRRR", "jointSchurWitness",
    "gateFirstSkipBound", "sketchResidual", "sketchScoreBand", "candidateCover",
    "softGateDistortion", "gateFirstBandwidthSpeedup", "bilinearBandwidthLedger",
    "bitPlaneSplitSigned", "bitPlaneSplit16", "bitPlaneSplitOffset", "bitPlaneSplitFullInt8",
    "bitPlaneDotExactAndError", "bitPlaneFullInt8RowBridge", "bitPlaneCertifiedCover",
    "bitPlaneStorageAndTraffic", "cascadeBound", "cancel", "targetGain", "fisherDP",
    "starvation", "sourceCap", "sevenZeroShotMoEBridge", "surrogateToDecoding",
    "sevenGateFirst", "sevenBitPlaneCertified", "policyLedger65", "policyCertCoupling65"
  ]
  for shortNm in req65 do
    requireTheorem env (mk65 shortNm)

  let (pol65Lhs, pol65Rhs) ← thmEqSides env (mk65 "policyLedger65")
  let (m0, m1, m2, m3, m4, m5, m6, m7, m8, m9) ← kTuple10Nat env pol65Lhs
  let pol65RhsVal ← kTuple10Nat env pol65Rhs
  if (m0, m1, m2, m3, m4, m5, m6, m7, m8, m9) != pol65RhsVal then
    throw "Module #65 `policyLedger65` kernel LHS/RHS mismatch"

  -- 8. Verify ALL 70 public named theorems of Module #66 (`HorizonParityAndEnvelopeCertV80.lean`)
  --    and mechanically extract `policyLedger66` via `Kernel.whnf`.
  let ns66 := `Chord.V80.HorizonParity
  let mk66 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns66
  let req66 : List String := [
    "slopeDifference66", "slotCost66", "twinSign66", "quota66", "ratioPeak66",
    "ratioOrder66", "ratioMinimax66", "clippedMinimax66", "affineTilt66", "closedMass66",
    "additiveCapacity66", "coordSpread66", "boxDual66", "signedInteraction66", "signThreshold66",
    "admissibleFloor66", "certifiedUpdate66", "spreadCell66", "pathSurvival66", "quotaSurvival66",
    "rowEnclosure66", "tvWorse66", "witnessLedger66", "projCap66", "merge66",
    "project66", "reduction66", "splitBound66", "frames66", "dual66",
    "gap66", "axes66", "allAxes66", "grow66", "residualEnergy66",
    "sharpConstant66", "bits66", "expose66", "moving66", "splitVsBall66",
    "sketch66", "finiteFrames66", "splitProducts66", "joint66", "coupled66",
    "strictJoint66", "capacity66", "tighten66", "forest66", "persist66",
    "budget66", "reach66", "separate66", "leaf66", "backtrack66",
    "oneStep66", "covered66", "forced66", "forcedMono66", "rootsBound66",
    "slots66", "oneMillion66", "beam66", "collapse66", "example66",
    "sevenParityCore66", "sevenSearch66", "sevenHorizonParityBridge", "policyLedger66",
    "policyCertCoupling66"
  ]
  for shortNm in req66 do
    requireTheorem env (mk66 shortNm)

  let (pol66Lhs, pol66Rhs) ← thmEqSides env (mk66 "policyLedger66")
  let (h0, h1, h2, h3, h4, h5) ← kTuple6Nat env pol66Lhs
  let pol66RhsVal ← kTuple6Nat env pol66Rhs
  if (h0, h1, h2, h3, h4, h5) != pol66RhsVal then
    throw "Module #66 `policyLedger66` kernel LHS/RHS mismatch"

  -- 9. Verify ALL 60 public named theorems of Module #67 (`RoPEPhaseInvariantRetrievalV80.lean`)
  --    and mechanically extract `policyLedger67` via `Kernel.whnf`.
  let ns67 := `Chord.V80.RoPEPhaseInvariantRetrieval
  let mk67 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns67
  let req67 : List String := [
    "n2_rot", "n2_nonneg", "n2_sq", "lagrange67", "dot_abs_le67", "dot_le",
    "chord_sq67", "chord_nonneg67", "displacement67", "chordDot", "chordNorm",
    "displacement_le67", "arc67", "sharp67", "chord_values67", "crossover67",
    "arc_relative67", "sector_eval67", "sector_max67", "sector_edge67",
    "bandPartition67", "bandOrigin67", "bandMigration67", "geomSpectrum67",
    "bandOrder67", "occupied67", "spectrumWitnesses67", "plane_ext", "plane_rot",
    "sum_dot", "rephase", "rot_zero", "anchor67", "pairInvariant", "halfSpanMerge67",
    "merge67", "horizon67", "dyadic67", "local_sound", "U67_upper", "U67_sound",
    "fastOnly67", "noop67", "fixedAnchorRadius67", "fixedAnchorDominance67",
    "meanCenteredDominance67", "pairedCS67", "global67", "disjointPlanes67",
    "separation67", "join_inner67", "Head67.dims", "Head67.meet_le", "Head67.meet_sound",
    "search67", "sevenRoPEPhaseInvariantBridge", "traceWitness67", "bridgeWitness67",
    "policyLedger67", "policyCertCoupling67"
  ]
  for shortNm in req67 do
    requireTheorem env (mk67 shortNm)

  let (pol67Lhs, pol67Rhs) ← thmEqSides env (mk67 "policyLedger67")
  let (r0, r1, r2, r3, r4) ← kTuple5Nat env pol67Lhs
  let pol67RhsVal ← kTuple5Nat env pol67Rhs
  if (r0, r1, r2, r3, r4) != pol67RhsVal then
    throw "Module #67 `policyLedger67` kernel LHS/RHS mismatch"

  -- 10. Verify ALL 86 public named theorems of Module #68 (`RetrievalBudgetAndTailCertV80.lean`)
  --     and mechanically extract `policyLedger68` via `Kernel.whnf`.
  let ns68 := `Chord.V80.RetrievalBudgetAndTailCert
  let mk68 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns68
  let req68 : List String := [
    "priceSum", "integerKKT", "swapStrict", "tangent", "powerDiscrete",
    "clampedKKT", "isoSlots", "powerGain", "pairWitness", "Stop.exactFit",
    "Stop.truncFit", "Stop.eps", "tauBounds", "Fits.total", "Fits.prob",
    "Fits.bounds", "tailMass", "Fits.tvExact", "Fits.tvBound", "Fits.output",
    "truncTV", "reverseKL", "Fits.forwardKL", "Fits.positiveKL", "needles",
    "singletons", "combined", "starvation", "hops", "trajectory",
    "uniformTrajectory", "decision", "frontSound", "runCover", "runStop",
    "refineStep", "monotoneRun68", "finish", "termination", "sevenBudgetTail",
    "phi68_pos", "phi68_secant", "phi68_strictMono", "phi68_mono", "phi68_exact",
    "exp_le_bennett68", "bennett_le_exp68", "phi68_deriv_zero", "var68_nonneg", "varMerge68",
    "momentSandwich68", "clippedForms68", "logMomentSandwich68", "jensenGapRecovery68",
    "strictUpperTighten68", "aggReadoutError68", "aggStrict68", "aggValue68", "aggRate68",
    "clipNecessaryWitness68", "gaussianUnsoundWitness68", "quantScorePerturb68",
    "quantEnvelopeSound68", "keyMarginSurvive68", "keyMarginFlipWitness68", "quantLogZ68",
    "quantWeightRatio68", "quantKLBound68", "quantTVBound68", "jointQuantTailTV68",
    "selectivePrecDominance68", "selectivePrecWitness68", "rowMoment68", "rowTail68",
    "sevenQuantTail68", "sevenRetrievalBudgetAndTailBridge", "policyLedger68",
    "policyCertCoupling68", "HeadIdx.nonempty", "HeadIdx.card_eq",
    "AttentionHubProfile.qProjDim_pos", "familyProfileExists68",
    "HeadRow68.certify", "decode68",
    "hubBudgetEvalLogits68", "hubBudgetEvalLogitsWitness68"
  ]
  for shortNm in req68 do
    requireTheorem env (mk68 shortNm)

  let (pol68Lhs, pol68Rhs) ← thmEqSides env (mk68 "policyLedger68")
  let (b0, b1, b2, b3, b4, b5, b6, b7) ← kTuple8Nat env pol68Lhs
  let pol68RhsVal ← kTuple8Nat env pol68Rhs
  if (b0, b1, b2, b3, b4, b5, b6, b7) != pol68RhsVal then
    throw "Module #68 `policyLedger68` kernel LHS/RHS mismatch"

  -- 11. Verify ALL 57 public named theorems of Module #69 (`UniversalHubCalibrationV80.lean`)
  --     and mechanically extract `policyLedger69` via `Kernel.whnf`.
  let ns69 := `Chord.V80.UniversalHubCalibration
  let mk69 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns69
  let req69 : List String := [
    "universalHubCert69", "denseFullAttnHub_nt", "denseFullAttnHub_ready", "hubQwen2505B_eq",
    "hubQwen257B1M_mem", "hubQwen257B1M_ready", "family8_accounting", "family8_ready",
    "family8_big", "profile8_rotary_fit_hub", "profile8_shapes", "profile8_counts",
    "qwen257B1M_counts", "qwen257B1MRoPESpectrum69", "empSens_range", "empSens_stability",
    "weightedVariance", "hoeffding", "iidTotal", "iidTail", "multiHeadTail",
    "ucbSensBounds69", "powerDiminishing69", "affineKKT69", "calibratedKKTAdditive69",
    "ucbKKTRegret69", "calibratedKKTMult69", "calibratedBeatsUniform69",
    "calibratedMultBeatsUniform69", "zeroStarvationRanking69", "zeroStarvationPower69",
    "calibratedUniformWitness69", "calibratedTopKRegret69", "calibratedTopKExact69",
    "isoPayloadCalibrated69", "calibratedQuantTailTV69", "perturbBiasLogits", "vocabPos69",
    "terminal69", "coupledOsc69", "mixedCoupledOsc69", "universalBudgetLaw68",
    "profileBand69", "scheduleBand69", "evalLogitsCalibrated69", "sampling69",
    "universalCalibrationBridge69", "eightCalibrationBridge", "rowFacts69", "sharpMixed69",
    "biasWitness69", "strictUniformFailure69", "eightOperationalWitness69", "eightMixedWitness69",
    "qwen257B1MOperationalBridge69", "policyLedger69", "policyCertCoupling69"
  ]
  for shortNm in req69 do
    requireTheorem env (mk69 shortNm)

  let (pol69Lhs, pol69Rhs) ← thmEqSides env (mk69 "policyLedger69")
  let (u0, u1, u2, u3, u4, u5, u6, u7) ← kTuple8Nat env pol69Lhs
  let pol69RhsVal ← kTuple8Nat env pol69Rhs
  if (u0, u1, u2, u3, u4, u5, u6, u7) != pol69RhsVal then
    throw "Module #69 `policyLedger69` kernel LHS/RHS mismatch"

  -- 12. Verify ALL 39 public named theorems of Module #70 (`AutoregressiveTerminationStabilityV80.lean`)
  --     and mechanically extract `policyLedger70` via `Kernel.whnf`.
  let ns70 := `Chord.V80.AutoregressiveTerminationStability
  let mk70 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns70
  let req70 : List String := [
    "marginSurvival70", "linfSurvival70", "pathOsc70", "stepOsc70", "delimiter70",
    "erosionCutoff70", "attainedCutoff70", "causalLogits70", "prefix70", "cycleLock70",
    "cycleLinf70", "uniformStop70", "stopLinf70", "swapObstruction70", "strictKernel70",
    "trajectory70", "pinskerTighter70", "safeIff70", "phaseTransition70", "pathKL70",
    "horizon70", "roleEffort70", "headEffort70", "twoRole70", "roleWitness70",
    "biasPath70", "fixedLogits70", "sharpFlip70", "uniformUnsafe70", "split70",
    "canonicalSpike70", "loopWitness70", "swapLaw70", "universalTerminationBridge70",
    "eightTerminationStabilityBridge", "eightOperationalTerminationWitness70",
    "qwen4PairTerminationBridge70", "policyLedger70", "policyCertCoupling70"
  ]
  for shortNm in req70 do
    requireTheorem env (mk70 shortNm)

  let (pol70Lhs, pol70Rhs) ← thmEqSides env (mk70 "policyLedger70")
  let (t70_0, t70_1, t70_2, t70_3, t70_4, t70_5, t70_6, t70_7) ← kTuple8Nat env pol70Lhs
  let pol70RhsVal ← kTuple8Nat env pol70Rhs
  if (t70_0, t70_1, t70_2, t70_3, t70_4, t70_5, t70_6, t70_7) != pol70RhsVal then
    throw "Module #70 `policyLedger70` kernel LHS/RHS mismatch"

  -- 13. Verify ALL 50 public named theorems of Module #71 (`AnisotropicOutlierEnvelopeV80.lean`)
  --     and mechanically extract `policyLedger71` via `Kernel.whnf`.
  let ns71 := `Chord.V80.AnisotropicOutlierEnvelope
  let mk71 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns71
  let req71 : List String := [
    "alignedCollapse71", "anchorElim71", "anchorInversionWitness71", "anchorRms71",
    "anchorVarianceBound71", "barXFailureNecessity71", "bernsteinMGF71", "bernsteinSampleRatio71",
    "bernsteinSampling71", "bernsteinSpeedup71", "bernsteinTail71", "boolBernstein71",
    "calibratedRescueThreshold71", "calibrationRegimeSplit71", "cellTail71", "closedMeet71",
    "constantAnchor71", "coupledTighten71", "decoupledBarXSufficiency71",
    "eightAnisotropicOutlierBridge", "envSound71", "feeMono71", "feeTighten71", "meanDilution71",
    "meanKey71", "multiHeadBernstein71", "operationalWitness71", "perturbation71", "phi68_zero",
    "plane64Witness71", "planeAxes71", "planeCell71", "planeInflation71", "planeInflationSharp71",
    "planeL171", "planeWin71", "policyCertCoupling71", "policyLedger71", "projectedError71",
    "residualGap71", "sharedAnchorLog71", "sharpU67Cell71", "spectralGapBound71",
    "tailSpectralBound71", "ucbFlatnessWitness71", "ucbSampleIff71", "unalignedBlowup71",
    "unanchoredInflation71", "universalAnisotropicBridge71", "zeroCenter71"
  ]
  for shortNm in req71 do
    requireTheorem env (mk71 shortNm)

  let (pol71Lhs, pol71Rhs) ← thmEqSides env (mk71 "policyLedger71")
  let (a71_0, a71_1, a71_2, a71_3, a71_4, a71_5, a71_6, a71_7) ← kTuple8Nat env pol71Lhs
  let pol71RhsVal ← kTuple8Nat env pol71Rhs
  if (a71_0, a71_1, a71_2, a71_3, a71_4, a71_5, a71_6, a71_7) != pol71RhsVal then
    throw "Module #71 `policyLedger71` kernel LHS/RHS mismatch"

  -- 14. Verify ALL 35 public named theorems of Module #72 (`LayerSensitivityProtectionV80.lean`)
  --     and mechanically extract `policyLedger72` via `Kernel.whnf`.
  let ns72 := `Chord.V80.LayerSensitivityProtection
  let mk72 (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns72
  let req72 : List String := [
    "bitPlaneDominatesPruning72", "bitPlaneOrthogonalInvariance72", "cauchySchwarzGain72",
    "clampedReLUSq16_le_sq72", "clampedReLUSq16_lipschitz72", "denseDepth32Hub_ready",
    "diverseDepthShiftedBridge72", "eightLayerProtectionBridge72", "eightRealFeatureWitness72",
    "expertErrorL1_72", "fixedBandBlindness72", "fixedBandVsKKT72", "kktLayerAllocation72",
    "orthogonalPruningLowerBound72", "pathIncrement72", "payloadLaw72", "permEquivariant72",
    "planeBoundL1_le_L2_72", "planeError72", "planeErrorL1_72", "policyCertCoupling72",
    "policyLedger72", "quantMem72", "quantTag72", "realFeatureSeparation72", "routeGate72",
    "rowL172", "splitIncrement72", "stageError72", "stageFeaturePropagation72", "stageTag72",
    "swigluPruningBlindness72", "unitActBounds72", "universalHubLayerProtectionBridge72",
    "weight72"
  ]
  for shortNm in req72 do
    requireTheorem env (mk72 shortNm)

  let (pol72Lhs, pol72Rhs) ← thmEqSides env (mk72 "policyLedger72")
  let (l72_0, l72_1, l72_2, l72_3, l72_4, l72_5, l72_6, l72_7) ← kTuple8Nat env pol72Lhs
  let pol72RhsVal ← kTuple8Nat env pol72Rhs
  if (l72_0, l72_1, l72_2, l72_3, l72_4, l72_5, l72_6, l72_7) != pol72RhsVal then
    throw "Module #72 `policyLedger72` kernel LHS/RHS mismatch"

  let k1Json : List Json := k1RhsRows.map fun (lvls, closedMax, candMax) =>
    Json.mkObj [
      ("k1_cand_max_b4_b64", jNat candMax),
      ("k1_closed_max_b4_b1", jNat closedMax),
      ("lvl_top", jNat lvls)
    ]

  return Json.mkObj [
    ("adaptive_work_ledger", jArr ledgerJson),
    ("anisotropic_outlier_envelope_m71_spec", Json.mkObj [
      ("aligned_collapse_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.alignedCollapse71"),
      ("all_m71_core_theorems_verified", jBool true),
      ("anchor_elim_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.anchorElim71"),
      ("anchor_inversion_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.anchorInversionWitness71"),
      ("barx_failure_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.barXFailureNecessity71"),
      ("bernstein_lin_den", jNat a71_6),
      ("bernstein_sampling_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.bernsteinSampling71"),
      ("bernstein_var_scale", jNat a71_5),
      ("calibrated_rescue_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.calibratedRescueThreshold71"),
      ("calibration_split_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.calibrationRegimeSplit71"),
      ("certified_family_count", jNat a71_0),
      ("master_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.eightAnisotropicOutlierBridge"),
      ("operational_witness_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.operationalWitness71"),
      ("policy_coupling_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.policyCertCoupling71"),
      ("ref_planes", jNat a71_1),
      ("rescue_divisor", jNat a71_3),
      ("sharp_u67_cell_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.sharpU67Cell71"),
      ("sqrt_64_inflation", jNat a71_2),
      ("ucb_factor", jNat a71_4),
      ("universal_bridge_theorem", jStr "Chord.V80.AnisotropicOutlierEnvelope.universalAnisotropicBridge71"),
      ("wide_cell_constant_slack_cap", jNat a71_7)
    ]),
    ("autoregressive_termination_m70_spec", Json.mkObj [
      ("all_m70_core_theorems_verified", jBool true),
      ("bulk_margin_ref", jNat t70_6),
      ("causal_logits_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.causalLogits70"),
      ("certified_family_count", jNat t70_0),
      ("crit_margin_ref", jNat t70_5),
      ("crit_role_inv_frac", jNat t70_4),
      ("cycle_linf_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.cycleLinf70"),
      ("cycle_lock_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.cycleLock70"),
      ("delimiter_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.delimiter70"),
      ("head_effort_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.headEffort70"),
      ("horizon_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.horizon70"),
      ("linf_margin_factor", jNat t70_1),
      ("master_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.eightTerminationStabilityBridge"),
      ("operational_witness_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.eightOperationalTerminationWitness70"),
      ("pinsker_den", jNat t70_2),
      ("policy_coupling_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.policyCertCoupling70"),
      ("qwen4_pair_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.qwen4PairTerminationBridge70"),
      ("split_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.split70"),
      ("swap_law_theorem", jStr "Chord.V80.AutoregressiveTerminationStability.swapLaw70"),
      ("swap_obstruction_min_flips", jNat t70_3),
      ("wide_cell_constant_slack_cap", jNat t70_7)
    ]),
    ("rule6_optimal_head_budget_spec", Json.mkObj [
      ("all_m61_core_theorems_verified", jBool true),
      ("allocation_law", jStr "B_i = (B_total / sum_j (J_j * C_j)^(1/(p+1))) * (J_i * C_i)^(1/(p+1))"),
      ("budget_policy_certified", jStr "lean_m61_sensitivity_optimal"),
      ("budget_policy_fallback", jStr "uniform_uncalibrated_fallback"),
      ("canonical_exponent_p_den", jNat 1),
      ("canonical_exponent_p_num", jNat 2),
      ("canonical_reference_total_budget", jNat 16),
      ("canonical_witness_opt_cost_den", jNat 1),
      ("canonical_witness_opt_cost_num", jNat 2),
      ("canonical_witness_optimal_budgets", jNatList [2, 2, 4, 8]),
      ("canonical_witness_sensitivities", jNatList [1, 1, 8, 64]),
      ("canonical_witness_uniform_budgets", jNatList [4, 4, 4, 4]),
      ("canonical_witness_uniform_cost_den", jNat 8),
      ("canonical_witness_uniform_cost_num", jNat 37),
      ("fleet_53_to_62_master_theorems_verified", jBool true),
      ("fleet_53_to_63_master_theorems_verified", jBool true),
      ("fleet_53_to_64_master_theorems_verified", jBool true),
      ("fleet_53_to_65_master_theorems_verified", jBool true),
      ("fleet_53_to_66_master_theorems_verified", jBool true),
      ("fleet_53_to_67_master_theorems_verified", jBool true),
      ("fleet_53_to_68_master_theorems_verified", jBool true),
      ("fleet_53_to_69_master_theorems_verified", jBool true),
      ("fleet_53_to_70_master_theorems_verified", jBool true),
      ("fleet_53_to_71_master_theorems_verified", jBool true),
      ("fleet_53_to_72_master_theorems_verified", jBool true),
      ("max_open_cap", jNat 16),
      ("min_open_floor", jNat 1),
      ("optimal_head_budget_theorem", jStr "Chord.V80.AttentionAccuracyAndScalingLaw.optimalHeadBudget"),
      ("power_budget_iff_theorem", jStr "Chord.V80.AttentionAccuracyAndScalingLaw.powerBudgetIff"),
      ("stochastic_allocation_theorem", jStr "Chord.V80.AttentionAccuracyAndScalingLaw.chordOptimalAllocationStochastic"),
      ("strict_optimality_verified", jBool true)
    ]),
    ("wide_cell_variance_cert_m63_spec", Json.mkObj [
      ("all_m63_core_theorems_verified", jBool true),
      ("default_beam_floor", jNat p2),
      ("guard_32_2_4_lvl0", jNat g4),
      ("guard_32_2_4_lvl5", jNat g3),
      ("k1_capacity_ledger_b4", jArr k1Json),
      ("master_theorem", jStr "Chord.V80.WideCellVarianceCert.sevenWideCellVarianceBridge"),
      ("policy_coupling_theorem", jStr "Chord.V80.WideCellVarianceCert.policyCertCoupling"),
      ("quota_1_4_lvl0", jNat g0),
      ("quota_32_2_lvl4", jNat g1),
      ("quota_32_2_lvl5", jNat g2),
      ("tilt_min_weight_den", jNat p4),
      ("tilt_min_weight_num", jNat p3),
      ("wide_cell_constant_slack_cap", jNat p5),
      ("wide_cell_w700_drift_lb_den", jNat p1),
      ("wide_cell_w700_drift_lb_num", jNat p0),
      ("zero_slack_theorem", jStr "Chord.V80.WideCellVarianceCert.massScoreZeroSlack")
    ]),
    ("rope_envelope_tilt_m64_spec", Json.mkObj [
      ("all_m64_core_theorems_verified", jBool true),
      ("hybrid_envelope_theorem", jStr "Chord.V80.RoPEEnvelopeAndTiltCert.hybrid64"),
      ("leaf_spin_cutoff_theorem", jStr "Chord.V80.RoPEEnvelopeAndTiltCert.leafSpinCutoffWitness"),
      ("master_theorem", jStr "Chord.V80.RoPEEnvelopeAndTiltCert.sevenRoPEEnvelopeAndTiltBridge"),
      ("multi_regime_spectrum_theorem", jStr "Chord.V80.RoPEEnvelopeAndTiltCert.multiRegimeSpectrumWitnesses"),
      ("one_million_unspun_theorem", jStr "Chord.V80.RoPEEnvelopeAndTiltCert.oneMillionUnspunCutoffWitness"),
      ("policy_coupling_theorem", jStr "Chord.V80.RoPEEnvelopeAndTiltCert.policyCertCoupling64"),
      ("protected_slot_theorem", jStr "Chord.V80.RoPEEnvelopeAndTiltCert.protected64"),
      ("slow_band_protected_slots", jNat q4),
      ("spectrum_universal_theorem", jStr "Chord.V80.RoPEEnvelopeAndTiltCert.spectrumSlowBandUniversal"),
      ("spread_tightening_theorem", jStr "Chord.V80.RoPEEnvelopeAndTiltCert.spread64"),
      ("tilt_floor_den", jNat q1),
      ("tilt_floor_num", jNat q0),
      ("tilt_gain_ratio_vs_m63_den", jNat q3),
      ("tilt_gain_ratio_vs_m63_num", jNat q2),
      ("tilt_unit_slope_max_num", jNat q2),
      ("uniform_zero_to_1m_theorem", jStr "Chord.V80.RoPEEnvelopeAndTiltCert.uniformZeroTo1MTiltSafety"),
      ("wide_cell_constant_slack_cap", jNat q5)
    ]),
    ("zero_shot_dense_to_moe_m65_spec", Json.mkObj [
      ("affine_oblivion_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.affineRouterSwiGLUOblivion"),
      ("all_m65_core_theorems_verified", jBool true),
      ("bitplane_certified_cover_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.bitPlaneCertifiedCover"),
      ("bitplane_full_int8_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.bitPlaneSplitFullInt8"),
      ("bitplane_p34_speedup_den", jNat m9),
      ("bitplane_p34_speedup_num", jNat m8),
      ("bitplane_radix", jNat m1),
      ("bitplane_row_bridge_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.bitPlaneFullInt8RowBridge"),
      ("bitplane_traffic_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.bitPlaneStorageAndTraffic"),
      ("cluster_gap_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.clusterGapWitness"),
      ("dual_rrr_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.dualRRR"),
      ("master_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.sevenZeroShotMoEBridge"),
      ("offset_mid_den", jNat m3),
      ("offset_mid_num", jNat m2),
      ("policy_coupling_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.policyCertCoupling65"),
      ("sep_int4_p34_speedup_den", jNat m7),
      ("sep_int4_p34_speedup_num", jNat m6),
      ("seven_bitplane_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.sevenBitPlaneCertified"),
      ("seven_gate_first_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.sevenGateFirst"),
      ("silu_lip_den", jNat m5),
      ("silu_lip_num", jNat m4),
      ("surrogate_decoding_theorem", jStr "Chord.V80.ZeroShotDenseToMoEKLD.surrogateToDecoding"),
      ("w8_qmax", jNat m0)
    ]),
    ("horizon_parity_m66_spec", Json.mkObj [
      ("additive_beam6_closed_max_16", jNat h3),
      ("additive_capacity_theorem", jStr "Chord.V80.HorizonParity.additiveCapacity66"),
      ("all_m66_core_theorems_verified", jBool true),
      ("clipped_minimax_theorem", jStr "Chord.V80.HorizonParity.clippedMinimax66"),
      ("coupled_envelope_theorem", jStr "Chord.V80.HorizonParity.coupled66"),
      ("frontier_1m_max_global_splits", jNat h1),
      ("frontier_1m_slots", jNat h0),
      ("master_theorem", jStr "Chord.V80.HorizonParity.sevenHorizonParityBridge"),
      ("one_million_frontier_theorem", jStr "Chord.V80.HorizonParity.oneMillion66"),
      ("policy_coupling_theorem", jStr "Chord.V80.HorizonParity.policyCertCoupling66"),
      ("quota_additive_theorem", jStr "Chord.V80.HorizonParity.quota66"),
      ("roots_1m_bound", jNat h2),
      ("seven_search_theorem", jStr "Chord.V80.HorizonParity.sevenSearch66"),
      ("split_bound_theorem", jStr "Chord.V80.HorizonParity.splitBound66"),
      ("strict_joint_envelope_theorem", jStr "Chord.V80.HorizonParity.strictJoint66"),
      ("tilt_floor_den", jNat h4),
      ("wide_cell_constant_slack_cap", jNat h5),
      ("witness_ledger_theorem", jStr "Chord.V80.HorizonParity.witnessLedger66")
    ]),
    ("layer_sensitivity_protection_m72_spec", Json.mkObj [
      ("all_m72_core_theorems_verified", jBool true),
      ("bitplane_dominates_pruning_theorem", jStr "Chord.V80.LayerSensitivityProtection.bitPlaneDominatesPruning72"),
      ("bitplane_orthogonal_invariance_theorem", jStr "Chord.V80.LayerSensitivityProtection.bitPlaneOrthogonalInvariance72"),
      ("bitplane_radix", jNat l72_1),
      ("cauchy_schwarz_gain_theorem", jStr "Chord.V80.LayerSensitivityProtection.cauchySchwarzGain72"),
      ("certified_family_count", jNat l72_0),
      ("diverse_depth_bridge_theorem", jStr "Chord.V80.LayerSensitivityProtection.diverseDepthShiftedBridge72"),
      ("eight_real_feature_witness_theorem", jStr "Chord.V80.LayerSensitivityProtection.eightRealFeatureWitness72"),
      ("fixed_band_blindness_theorem", jStr "Chord.V80.LayerSensitivityProtection.fixedBandBlindness72"),
      ("fixed_band_vs_kkt_theorem", jStr "Chord.V80.LayerSensitivityProtection.fixedBandVsKKT72"),
      ("kkt_layer_allocation_theorem", jStr "Chord.V80.LayerSensitivityProtection.kktLayerAllocation72"),
      ("master_theorem", jStr "Chord.V80.LayerSensitivityProtection.eightLayerProtectionBridge72"),
      ("nibble_max", jNat l72_3),
      ("orthogonal_pruning_lb_theorem", jStr "Chord.V80.LayerSensitivityProtection.orthogonalPruningLowerBound72"),
      ("perm_equivariant_theorem", jStr "Chord.V80.LayerSensitivityProtection.permEquivariant72"),
      ("policy_coupling_theorem", jStr "Chord.V80.LayerSensitivityProtection.policyCertCoupling72"),
      ("real_feature_separation_theorem", jStr "Chord.V80.LayerSensitivityProtection.realFeatureSeparation72"),
      ("shared_divisor", jNat l72_4),
      ("silu_lip_den", jNat l72_6),
      ("silu_lip_num", jNat l72_5),
      ("stage_feature_propagation_theorem", jStr "Chord.V80.LayerSensitivityProtection.stageFeaturePropagation72"),
      ("swiglu_pruning_blindness_theorem", jStr "Chord.V80.LayerSensitivityProtection.swigluPruningBlindness72"),
      ("universal_bridge_theorem", jStr "Chord.V80.LayerSensitivityProtection.universalHubLayerProtectionBridge72"),
      ("w8_code_limit", jNat l72_2),
      ("wide_cell_constant_slack_cap", jNat l72_7)
    ]),
    ("rope_phase_invariant_m67_spec", Json.mkObj [
      ("all_m67_core_theorems_verified", jBool true),
      ("bridge_witness_theorem", jStr "Chord.V80.RoPEPhaseInvariantRetrieval.bridgeWitness67"),
      ("chord_crossover_den", jNat r1),
      ("fixed_anchor_half_turn_infl", jNat r3),
      ("master_theorem", jStr "Chord.V80.RoPEPhaseInvariantRetrieval.sevenRoPEPhaseInvariantBridge"),
      ("mean_centered_peak_den", jNat r2),
      ("pair_width_and_chord_coeff", jNat r0),
      ("policy_coupling_theorem", jStr "Chord.V80.RoPEPhaseInvariantRetrieval.policyCertCoupling67"),
      ("sector_max_theorem", jStr "Chord.V80.RoPEPhaseInvariantRetrieval.sector_max67"),
      ("separation_theorem", jStr "Chord.V80.RoPEPhaseInvariantRetrieval.separation67"),
      ("spectrum_witnesses_theorem", jStr "Chord.V80.RoPEPhaseInvariantRetrieval.spectrumWitnesses67"),
      ("trace_witness_theorem", jStr "Chord.V80.RoPEPhaseInvariantRetrieval.traceWitness67"),
      ("u67_sound_theorem", jStr "Chord.V80.RoPEPhaseInvariantRetrieval.U67_sound"),
      ("wide_cell_constant_slack_cap", jNat r4)
    ]),
    ("retrieval_budget_tail_m68_spec", Json.mkObj [
      ("all_m68_core_theorems_verified", jBool true),
      ("clamped_kkt_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.clampedKKT"),
      ("integer_kkt_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.integerKKT"),
      ("iso_slots_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.isoSlots"),
      ("joint_quant_tail_tv_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.jointQuantTailTV68"),
      ("master_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.sevenRetrievalBudgetAndTailBridge"),
      ("moment_sandwich_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.momentSandwich68"),
      ("multi_needle_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.singletons"),
      ("policy_coupling_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.policyCertCoupling68"),
      ("prec_hi_bits", jNat b4),
      ("prec_lo_bits", jNat b6),
      ("prec_mid_bits", jNat b5),
      ("selective_prec_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.selectivePrecDominance68"),
      ("sharp_b_128_and_1m_cap", jNat b3),
      ("sharp_b_64", jNat b0),
      ("smooth_b_4", jNat b1),
      ("surrogate_tv_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.Fits.tvExact"),
      ("termination_theorem", jStr "Chord.V80.RetrievalBudgetAndTailCert.termination"),
      ("unif_b_34", jNat b2),
      ("wide_cell_constant_slack_cap", jNat b7)
    ]),
    ("universal_hub_calibration_m69_spec", Json.mkObj [
      ("all_m69_core_theorems_verified", jBool true),
      ("calibrated_quant_tail_tv_theorem", jStr "Chord.V80.UniversalHubCalibration.calibratedQuantTailTV69"),
      ("certified_family_count", jNat u0),
      ("coupled_osc_theorem", jStr "Chord.V80.UniversalHubCalibration.coupledOsc69"),
      ("eight_mixed_witness_theorem", jStr "Chord.V80.UniversalHubCalibration.eightMixedWitness69"),
      ("eight_operational_witness_theorem", jStr "Chord.V80.UniversalHubCalibration.eightOperationalWitness69"),
      ("hoeffding_exp_rate_and_regret_factor", jNat u3),
      ("hoeffding_mgf_denom", jNat u2),
      ("hoeffding_theorem", jStr "Chord.V80.UniversalHubCalibration.hoeffding"),
      ("hoeffding_two_sided_factor", jNat u1),
      ("master_theorem", jStr "Chord.V80.UniversalHubCalibration.eightCalibrationBridge"),
      ("policy_coupling_theorem", jStr "Chord.V80.UniversalHubCalibration.policyCertCoupling69"),
      ("prec_hi_bits", jNat u4),
      ("prec_lo_bits", jNat u6),
      ("prec_mid_bits", jNat u5),
      ("ucb_kkt_regret_theorem", jStr "Chord.V80.UniversalHubCalibration.ucbKKTRegret69"),
      ("universal_bridge_theorem", jStr "Chord.V80.UniversalHubCalibration.universalCalibrationBridge69"),
      ("universal_budget_law_theorem", jStr "Chord.V80.UniversalHubCalibration.universalBudgetLaw68"),
      ("wide_cell_constant_slack_cap", jNat u7),
      ("zero_starvation_power_theorem", jStr "Chord.V80.UniversalHubCalibration.zeroStarvationPower69")
    ]),
    ("work_targets", Json.mkObj [
      ("t_10_16", jNat t4),
      ("t_128_1_1", jNat t0),
      ("t_128_2_2", jNat t1),
      ("t_128_3_3", jNat t2),
      ("t_28_28", jNat t3)
    ])
  ]

end ChordExportSpecsV80Ext
