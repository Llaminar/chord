/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Lean
import Lake
import ExportSpecsV80Ext

open Lean

/-!
# Chord v8.0 Lean-to-Python Certified Specification Exporter (`chord_export_specs`)

Loads the compiled `Chord` environment at `trustLevel = 0` (`loadExts = false`) without pulling
Mathlib C object compilations into the executable, **mechanically verifies source-to-`.olean.trace`
build provenance (`B01`)**, extracts authoritative ledger values directly from compiled kernel
theorem types and computable `Chord.*` definitions via `Lean.Kernel.whnf` (`B02`, zero independently
maintained ledger formulas), aligns canonical adaptive defaults with production (`B07`), and emits
deterministic strict RFC-8259 JSON (`schema_version = "chord.v8_0.lean_certified_specs.v1"`).
-/

namespace ChordExportSpecs

/-! ## §1. Pure-Lean FIPS 180-4 SHA-256 -/

private def sha256K : Array UInt32 := #[
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
]

private def rotr32 (x : UInt32) (n : UInt32) : UInt32 :=
  (x >>> n) ||| (x <<< (32 - n))

private def hexDigit (n : UInt32) : Char :=
  let v := (n &&& 0xf).toNat
  if v < 10 then Char.ofNat ('0'.toNat + v)
  else Char.ofNat ('a'.toNat + (v - 10))

private def u32ToHex (x : UInt32) : String :=
  String.ofList [
    hexDigit (x >>> 28), hexDigit (x >>> 24), hexDigit (x >>> 20), hexDigit (x >>> 16),
    hexDigit (x >>> 12), hexDigit (x >>> 8), hexDigit (x >>> 4), hexDigit x
  ]

private def sha256Hex (data : ByteArray) : String := Id.run do
  let bitLen : UInt64 := data.size.toUInt64 * 8
  let rem := (data.size + 1) % 64
  let padZeros := if rem <= 56 then 56 - rem else 64 + 56 - rem
  let totalLen := data.size + 1 + padZeros + 8
  let mut padded := ByteArray.emptyWithCapacity totalLen
  padded := padded ++ data
  padded := padded.push 0x80
  for _ in [:padZeros] do
    padded := padded.push 0x00
  for shift in [56, 48, 40, 32, 24, 16, 8, 0] do
    padded := padded.push ((bitLen >>> shift.toUInt64).toUInt8)

  let mut h0 : UInt32 := 0x6a09e667
  let mut h1 : UInt32 := 0xbb67ae85
  let mut h2 : UInt32 := 0x3c6ef372
  let mut h3 : UInt32 := 0xa54ff53a
  let mut h4 : UInt32 := 0x510e527f
  let mut h5 : UInt32 := 0x9b05688c
  let mut h6 : UInt32 := 0x1f83d9ab
  let mut h7 : UInt32 := 0x5be0cd19

  let numBlocks := padded.size / 64
  for blk in [:numBlocks] do
    let base := blk * 64
    let mut w : Array UInt32 := Array.replicate 64 0
    for i in [:16] do
      let idx := base + i * 4
      let b0 := (padded.get! idx).toUInt32
      let b1 := (padded.get! (idx + 1)).toUInt32
      let b2 := (padded.get! (idx + 2)).toUInt32
      let b3 := (padded.get! (idx + 3)).toUInt32
      w := w.set! i ((b0 <<< 24) ||| (b1 <<< 16) ||| (b2 <<< 8) ||| b3)
    for i in [16:64] do
      let w15 := w[i - 15]!
      let w2 := w[i - 2]!
      let s0 := (rotr32 w15 7) ^^^ (rotr32 w15 18) ^^^ (w15 >>> 3)
      let s1 := (rotr32 w2 17) ^^^ (rotr32 w2 19) ^^^ (w2 >>> 10)
      w := w.set! i (w[i - 16]! + s0 + w[i - 7]! + s1)

    let mut a := h0
    let mut b := h1
    let mut c := h2
    let mut d := h3
    let mut e := h4
    let mut f := h5
    let mut g := h6
    let mut h := h7

    for i in [:64] do
      let s1 := (rotr32 e 6) ^^^ (rotr32 e 11) ^^^ (rotr32 e 25)
      let ch := (e &&& f) ^^^ ((~~~e) &&& g)
      let temp1 := h + s1 + ch + sha256K[i]! + w[i]!
      let s0 := (rotr32 a 2) ^^^ (rotr32 a 13) ^^^ (rotr32 a 22)
      let maj := (a &&& b) ^^^ (a &&& c) ^^^ (b &&& c)
      let temp2 := s0 + maj
      h := g
      g := f
      f := e
      e := d + temp1
      d := c
      c := b
      b := a
      a := temp1 + temp2

    h0 := h0 + a
    h1 := h1 + b
    h2 := h2 + c
    h3 := h3 + d
    h4 := h4 + e
    h5 := h5 + f
    h6 := h6 + g
    h7 := h7 + h

  return u32ToHex h0 ++ u32ToHex h1 ++ u32ToHex h2 ++ u32ToHex h3 ++
    u32ToHex h4 ++ u32ToHex h5 ++ u32ToHex h6 ++ u32ToHex h7

/-! ## §2. Deterministic JSON & Trusted Kernel (`Kernel.whnf`) Helpers -/

private def jNat (n : Nat) : Json := Json.num n
private def jBool (b : Bool) : Json := Json.bool b
private def jStr (s : String) : Json := Json.str s
private def jArr (xs : List Json) : Json := Json.arr xs.toArray
private def jNatList (xs : List Nat) : Json := Json.arr (xs.map jNat).toArray

private partial def canonicalizeJson : Json → Json
  | .obj m =>
    let pairs := m.toList.mergeSort (fun a b => a.1 ≤ b.1)
    Json.mkObj (pairs.map fun (k, v) => (k, canonicalizeJson v))
  | .arr xs => Json.arr (xs.map canonicalizeJson)
  | other => other

private def litNat (n : Nat) : Expr := Expr.lit (.natVal n)

private def litBool (b : Bool) : Expr :=
  if b then mkConst ``Bool.true else mkConst ``Bool.false

private def kWhnf (env : Environment) (e : Expr) : Except String Expr :=
  match Kernel.whnf env {} e with
  | .ok v => .ok v
  | .error _ => .error s!"kernel reduction failed for `{e}`"

private partial def kNat (env : Environment) (e : Expr) : Except String Nat := do
  let v ← kWhnf env e
  match v with
  | .lit (.natVal n) => .ok n
  | .const ``Nat.zero _ => .ok 0
  | .app (.const ``Nat.succ _) k => return (← kNat env k) + 1
  | other => .error s!"expected kernel Nat literal, got `{other}`"

private def kBool (env : Environment) (e : Expr) : Except String Bool := do
  let v ← kWhnf env e
  match v with
  | .const ``Bool.true _ => .ok true
  | .const ``Bool.false _ => .ok false
  | other => .error s!"expected kernel Bool, got `{other}`"

private def kPair {α β : Type} (env : Environment)
    (fa : Expr → Except String α) (fb : Expr → Except String β) (e : Expr) :
    Except String (α × β) := do
  let v ← kWhnf env e
  if v.isAppOfArity ``Prod.mk 4 then
    let args := v.getAppArgs
    return (← fa args[2]!, ← fb args[3]!)
  else
    .error s!"expected Prod.mk, got `{v}`"

private partial def kList {α : Type} (env : Environment)
    (elemFn : Expr → Except String α) (e : Expr) : Except String (List α) := do
  let v ← kWhnf env e
  if v.isAppOfArity ``List.nil 1 then
    .ok []
  else if v.isAppOfArity ``List.cons 3 then
    let args := v.getAppArgs
    let hd ← elemFn args[1]!
    let tl ← kList env elemFn args[2]!
    .ok (hd :: tl)
  else
    .error s!"expected List constructor, got `{v}`"

private def kNatConst (env : Environment) (nm : Name) : Except String Nat :=
  kNat env (mkConst nm)

private def kAppNat (env : Environment) (nm : Name) (args : Array Expr) : Except String Nat :=
  kNat env (mkAppN (mkConst nm) args)

private def kAppBool (env : Environment) (nm : Name) (args : Array Expr) : Except String Bool :=
  kBool env (mkAppN (mkConst nm) args)

/-! ## §3. Direct Theorem-Type Extraction Helpers (`B02` Zero-Duplicate-Formula Guarantee) -/

/-- Unfold outer `let` bindings and split `And` conjuncts of a kernel-verified theorem type. -/
private partial def collectConj (e : Expr) : List Expr :=
  match e with
  | .letE _ _ v b _ => collectConj (b.instantiate1 v)
  | _ =>
    if e.isAppOfArity ``And 2 then
      let a := e.getAppArgs
      collectConj a[0]! ++ collectConj a[1]!
    else [e]

private def thmConjuncts (env : Environment) (nm : Name) : Except String (Array Expr) :=
  match env.find? nm with
  | some (.thmInfo v) => .ok (collectConj v.type).toArray
  | some _ => .error s!"declaration `{nm}` is not a theorem"
  | none => .error s!"missing theorem `{nm}` in compiled environment"

private def getConj (cs : Array Expr) (nm : Name) (idx : Nat) : Except String Expr :=
  if h : idx < cs.size then .ok cs[idx]
  else .error s!"theorem `{nm}` has {cs.size} conjuncts, expected index {idx}"

/-- Extract `(lhs, rhs)` of a kernel-checked `Eq` conjunct `idx` in theorem `nm`. -/
private def thmEqSides (env : Environment) (nm : Name) (idx : Nat) : Except String (Expr × Expr) := do
  let cs ← thmConjuncts env nm
  let c ← getConj cs nm idx
  if c.isAppOfArity ``Eq 3 then
    let a := c.getAppArgs
    .ok (a[1]!, a[2]!)
  else
    .error s!"theorem `{nm}` conjunct [{idx}] is not an `Eq`: `{c}`"

/-- Extract and cross-verify a `Nat` equality `lhs = rhs` directly from theorem `nm` conjunct `idx`. -/
private def thmEqNat (env : Environment) (nm : Name) (idx : Nat) : Except String Nat := do
  let (lhs, rhs) ← thmEqSides env nm idx
  let lv ← kNat env lhs
  let rv ← kNat env rhs
  if lv != rv then
    throw s!"theorem `{nm}` conjunct [{idx}] Nat mismatch: lhs={lv} != rhs={rv}"
  return lv

/-- Extract and cross-verify a `List Nat` equality `lhs = rhs` directly from theorem `nm` conjunct `idx`. -/
private def thmEqNatList (env : Environment) (nm : Name) (idx : Nat) : Except String (List Nat) := do
  let (lhs, rhs) ← thmEqSides env nm idx
  let lv ← kList env (kNat env) lhs
  let rv ← kList env (kNat env) rhs
  if lv != rv then
    throw s!"theorem `{nm}` conjunct [{idx}] List Nat mismatch: lhs={lv} != rhs={rv}"
  return lv

/-- Extract left-associated `HAdd.hAdd` / `Nat.add` summands from an expression (used to pull exact
cluster/head/tail/rank vectors directly from `MV45`/`MV46` without repeating literals). -/
private partial def extractAddTerms (env : Environment) (e : Expr) : Except String (List Nat) := do
  if e.isAppOfArity ``HAdd.hAdd 6 then
    let a := e.getAppArgs
    return (← extractAddTerms env a[4]!) ++ (← extractAddTerms env a[5]!)
  else if e.isAppOfArity ``Nat.add 2 then
    let a := e.getAppArgs
    return (← extractAddTerms env a[0]!) ++ (← extractAddTerms env a[1]!)
  else
    return [← kNat env e]

/-- Extract the exact `HAdd` summands from the LHS of `nm` conjunct `idx` and verify their sum equals RHS. -/
private def thmAddTerms (env : Environment) (nm : Name) (idx : Nat) : Except String (List Nat × Nat) := do
  let (lhs, rhs) ← thmEqSides env nm idx
  let terms ← extractAddTerms env lhs
  let total ← kNat env rhs
  if terms.foldl (· + ·) 0 != total then
    throw s!"theorem `{nm}` conjunct [{idx}] summand sum != rhs ({total})"
  return (terms, total)

/-- Extract the two factors `(a, b)` from a `HMul.hMul` expression `a * b`. -/
private def extractMulPair (env : Environment) (e : Expr) : Except String (Nat × Nat) := do
  if e.isAppOfArity ``HMul.hMul 6 then
    let a := e.getAppArgs
    return (← kNat env a[4]!, ← kNat env a[5]!)
  else if e.isAppOfArity ``Nat.mul 2 then
    let a := e.getAppArgs
    return (← kNat env a[0]!, ← kNat env a[1]!)
  else
    .error s!"expected multiplication expression, got `{e}`"

/-- Extract exact `q35` / `flash` family bridge numbers directly from `Chord.V80.ParetoHub.laneBridge`
without hardcoding model arguments (`B02`). -/
private def extractLaneBridgeQwen4B (env : Environment) : Except String Nat := do
  let (lhs1, _) ← thmEqSides env `Chord.V80.ParetoHub.laneBridge 1
  let summands ← extractAddTerms env lhs1
  match summands with
  | q4b :: _ => pure q4b
  | [] => throw "unexpected empty LHS in `laneBridge` conjunct [1]"

/-- Extract ordered `(head, tail, localRank, residualRank)` rows directly from the compiled body of
`Chord.V80.MinimaxVocab.multi08` instantiated at `uExpr` (`B02`). -/
private partial def collectBlock08Calls (env : Environment) (e : Expr) :
    Except String (List (Nat × Nat × Nat × Nat)) := do
  if e.isAppOfArity ``HAdd.hAdd 6 then
    let a := e.getAppArgs
    return (← collectBlock08Calls env a[4]!) ++ (← collectBlock08Calls env a[5]!)
  else if e.isAppOfArity `Chord.V80.MinimaxVocab.block08 4 then
    let a := e.getAppArgs
    return [(← kNat env a[0]!, ← kNat env a[1]!, ← kNat env a[2]!, ← kNat env a[3]!)]
  else
    throw s!"expected `block08` summand in `multi08`, got `{e}`"

private def extractMulti08Rows (env : Environment) (uExpr : Expr) :
    Except String (List (Nat × Nat × Nat × Nat)) := do
  match env.find? `Chord.V80.MinimaxVocab.multi08 with
  | some (.defnInfo v) =>
    match v.value with
    | .lam _ _ body _ => collectBlock08Calls env (body.instantiate1 uExpr)
    | other => throw s!"expected lambda body for `multi08`, got `{other}`"
  | _ => throw "missing definition `Chord.V80.MinimaxVocab.multi08`"

/-- Extract the `host_cache_cap_bytes` (`ramCap - h`) expression directly from the 10th element
(`reads w 1 (ramCap - h)`) of the compiled definition body of `Chord.V80.OutOfCoreStreaming.record`
instantiated with the exact arguments from `OOC36`..`OOC41` (`B02`). -/
private partial def unfoldLets (e : Expr) : Expr :=
  match e with
  | .letE _ _ v b _ => unfoldLets (b.instantiate1 v)
  | other => other

private partial def listExprNth (e : Expr) : Nat → Except String Expr
  | 0 =>
    if e.isAppOfArity ``List.cons 3 then .ok e.getAppArgs[1]!
    else .error s!"expected List.cons at index 0, got `{e}`"
  | n + 1 =>
    if e.isAppOfArity ``List.cons 3 then listExprNth e.getAppArgs[2]! n
    else .error s!"expected List.cons at index {n + 1}, got `{e}`"

private def extractRecordCacheCap (env : Environment) (paramsE pE dE railsE : Expr) :
    Except String Nat := do
  match env.find? `Chord.V80.OutOfCoreStreaming.record with
  | some (.defnInfo v) =>
    let body := v.value.beta #[paramsE, pE, dE, railsE]
    let listE := unfoldLets body
    let readsCall ← listExprNth listE 9
    if readsCall.isAppOfArity `Chord.V80.OutOfCoreStreaming.reads 3 then
      kNat env readsCall.getAppArgs[2]!
    else
      throw s!"expected `OutOfCoreStreaming.reads` as 10th element of `record`, got `{readsCall}`"
  | _ => throw "missing definition `Chord.V80.OutOfCoreStreaming.record`"

/-- Verify a kernel-proved `LE.le` conjunct `idx` in theorem `nm` matches expected `(lhsVal, rhsVal)`. -/
private def verifyThmLeNat (env : Environment) (nm : Name) (idx : Nat)
    (expectLhs expectRhs : Nat) : Except String Bool := do
  let cs ← thmConjuncts env nm
  let c ← getConj cs nm idx
  if c.isAppOfArity ``LE.le 4 then
    let a := c.getAppArgs
    let lv ← kNat env a[2]!
    let rv ← kNat env a[3]!
    if lv != expectLhs || rv != expectRhs then
      throw s!"theorem `{nm}` LE conjunct [{idx}] mismatch: ({lv} ≤ {rv}) != ({expectLhs} ≤ {expectRhs})"
    return true
  else
    throw s!"theorem `{nm}` conjunct [{idx}] is not `LE.le`: `{c}`"

/-- Extract `(sinkTokens, windowSize, pageSize)` directly from the compiled definition bodies of
`Chord.V73.GroupedPaged.Subquadratic.sinks` and `Chord.V73.GroupedPaged.Subquadratic.pages` (`B02`). -/
private def extractSubquadraticGeometry (env : Environment) : Except String (Nat × Nat × Nat) := do
  let (sinkTokens, windowSize) ←
    match env.find? `Chord.V73.GroupedPaged.Subquadratic.sinks with
    | some (.defnInfo v) =>
      match v.value with
      | .lam _ _ body _ =>
        -- `Min.min Nat instMinNat 4 (HSub m 256)`
        if body.isAppOfArity ``Min.min 4 then
          let ma := body.getAppArgs
          let sVal ← kNat env ma[2]!
          let subE := ma[3]!
          if subE.isAppOfArity ``HSub.hSub 6 then
            let wVal ← kNat env subE.getAppArgs[5]!
            pure (sVal, wVal)
          else
            throw s!"unexpected `HSub` inside `Subquadratic.sinks`: `{subE}`"
        else
          throw s!"unexpected body of `Subquadratic.sinks`: `{body}`"
      | other => throw s!"expected lambda for `Subquadratic.sinks`, got `{other}`"
    | _ => throw "missing definition `Chord.V73.GroupedPaged.Subquadratic.sinks`"
  let (cutoff, pageSize) ←
    match env.find? `Chord.V73.GroupedPaged.Subquadratic.pages with
    | some (.defnInfo v) =>
      match v.value with
      | .lam _ _ body _ =>
        -- `HDiv (HSub m 260) 16`
        if body.isAppOfArity ``HDiv.hDiv 6 then
          let da := body.getAppArgs
          let subE := da[4]!
          let pVal ← kNat env da[5]!
          if subE.isAppOfArity ``HSub.hSub 6 then
            let cVal ← kNat env subE.getAppArgs[5]!
            pure (cVal, pVal)
          else
            throw s!"unexpected `HSub` inside `Subquadratic.pages`: `{subE}`"
        else
          throw s!"unexpected body of `Subquadratic.pages`: `{body}`"
      | other => throw s!"expected lambda for `Subquadratic.pages`, got `{other}`"
    | _ => throw "missing definition `Chord.V73.GroupedPaged.Subquadratic.pages`"
  if cutoff != windowSize + sinkTokens then
    throw s!"Subquadratic cutoff {cutoff} != windowSize ({windowSize}) + sinkTokens ({sinkTokens})"
  return (sinkTokens, windowSize, pageSize)

/-- Extract level width for level `ℓ` directly from the RHS of theorem
`Chord.V73.GroupedPaged.Subquadratic.dyadicBlock_card` (`16 * 2^ℓ`) (`B02`). -/
private def extractDyadicWidth (env : Environment) (ell : Nat) : Except String Nat := do
  match env.find? `Chord.V73.GroupedPaged.Subquadratic.dyadicBlock_card with
  | some (.thmInfo v) =>
    match v.type with
    | .forallE _ _ (.forallE _ _ (.forallE _ _ eqE _) _) _ =>
      if eqE.isAppOfArity ``Eq 3 then
        let rhs := eqE.getAppArgs[2]!
        -- Bound variables: #0 = j, #1 = ℓ, #2 = base
        let inst := rhs.instantiateRev #[litNat 0, litNat ell, litNat 0]
        kNat env inst
      else
        throw s!"expected `Eq` in `dyadicBlock_card`, got `{eqE}`"
    | other => throw s!"unexpected `dyadicBlock_card` type: `{other}`"
  | _ => throw "missing theorem `Chord.V73.GroupedPaged.Subquadratic.dyadicBlock_card`"

/-- Extract `full_quota_opens` directly from `Chord.V80.AdaptiveRetrieval.fullQuota_opens`,
verifying both premises (`1 ≤ b` and `avail n L = 0`) and reducing both LHS & RHS in the kernel (`B02`). -/
private def extractFullQuotaOpens (env : Environment) (n B b L : Nat) : Except String Nat := do
  if b < 1 then
    throw s!"`fullQuota_opens` requires `1 ≤ b`, got b={b}"
  let avL ← kAppNat env `Chord.V80.AdaptiveRetrieval.avail #[litNat n, litNat L]
  if avL != 0 then
    throw s!"`fullQuota_opens` requires `avail {n} {L} = 0`, got {avL}"
  match env.find? `Chord.V80.AdaptiveRetrieval.fullQuota_opens with
  | some (.thmInfo v) =>
    match v.type with
    | .forallE _ _ (.forallE _ _ (.forallE _ _ (.forallE _ _ (.forallE _ _ (.forallE _ _ eqE _) _) _) _) _) _ =>
      if eqE.isAppOfArity ``Eq 3 then
        -- Bound vars (outermost to innermost): n, B, b, L, hb, hL
        let dummyProof := litNat 0
        let args := #[litNat n, litNat B, litNat b, litNat L, dummyProof, dummyProof]
        let lhs := (eqE.getAppArgs[1]!).instantiateRev args
        let rhs := (eqE.getAppArgs[2]!).instantiateRev args
        let lv ← kNat env lhs
        let rv ← kNat env rhs
        if lv != rv then
          throw s!"`fullQuota_opens` kernel mismatch: lhs={lv} != rhs={rv}"
        return lv
      else
        throw s!"expected `Eq` in `fullQuota_opens`, got `{eqE}`"
    | other => throw s!"unexpected `fullQuota_opens` type: `{other}`"
  | _ => throw "missing theorem `Chord.V80.AdaptiveRetrieval.fullQuota_opens`"

/-! ## §4. HubSpec Serialization (`Chord.V80.ParetoHub`) -/

private def kPath (env : Environment) (e : Expr) : Except String String := do
  let v ← kWhnf env e
  match v with
  | .const `Chord.V80.ParetoHub.Path.full _ => .ok "full"
  | .const `Chord.V80.ParetoHub.Path.dsa _ => .ok "dsa"
  | .const `Chord.V80.ParetoHub.Path.ced _ => .ok "ced"
  | .const `Chord.V80.ParetoHub.Path.qsa _ => .ok "qsa"
  | .const `Chord.V80.ParetoHub.Path.dyadic _ => .ok "dyadic"
  | other => .error s!"expected ParetoHub.Path, got `{other}`"

private def kOpJson (env : Environment) (e : Expr) : Except String Json := do
  let v ← kWhnf env e
  if v.isAppOfArity `Chord.V80.ParetoHub.Op.delta 4 then
    let a := v.getAppArgs
    return Json.mkObj [
      ("dk", jNat (← kNat env a[2]!)),
      ("dv", jNat (← kNat env a[3]!)),
      ("heads", jNat (← kNat env a[1]!)),
      ("kind", jStr "delta"),
      ("p", jNat (← kNat env a[0]!))
    ]
  else if v.isAppOfArity `Chord.V80.ParetoHub.Op.readKV 1 then
    let a := v.getAppArgs
    return Json.mkObj [
      ("kind", jStr "readKV"),
      ("path", jStr (← kPath env a[0]!))
    ]
  else if v.isAppOfArity `Chord.V80.ParetoHub.Op.feature 1 then
    let bank ← kWhnf env v.getAppArgs[0]!
    if bank.isAppOfArity `Chord.V80.ParetoHub.Bank.mk 6 then
      let b := bank.getAppArgs
      return Json.mkObj [
        ("experts", jNat (← kNat env b[0]!)),
        ("kind", jStr "feature"),
        ("latent", jNat (← kNat env b[3]!)),
        ("live", jNat (← kNat env b[1]!)),
        ("shared", jNat (← kNat env b[2]!)),
        ("square", jBool (← kBool env b[5]!)),
        ("width", jNat (← kNat env b[4]!))
      ]
    else
      .error s!"expected Bank.mk, got `{bank}`"
  else
    .error s!"expected ParetoHub.Op, got `{v}`"

private def kTableJson (env : Environment) (e : Expr) : Except String Json := do
  let v ← kWhnf env e
  if v.isAppOfArity `Chord.V80.ParetoHub.Table.mk 5 then
    let a := v.getAppArgs
    return Json.mkObj [
      ("hot", jNat (← kNat env a[4]!)),
      ("layer", jNat (← kNat env a[0]!)),
      ("rows", jNat (← kNat env a[1]!)),
      ("shards", jNat (← kNat env a[3]!)),
      ("width", jNat (← kNat env a[2]!))
    ]
  else
    .error s!"expected Table.mk, got `{v}`"

private def kHubSpecJson (env : Environment) (hExpr : Expr) : Except String Json := do
  let v ← kWhnf env hExpr
  if !v.isAppOfArity `Chord.V80.ParetoHub.HubSpec.mk 12 then
    throw s!"expected HubSpec.mk, got `{v}`"
  let a := v.getAppArgs
  let rails ← kNat env a[0]!
  let d ← kNat env a[1]!
  let vocab ← kNat env a[2]!
  let banks ← kNat env a[3]!
  let opsJson ← kList env (kOpJson env) a[4]!
  let tablesJson ← kList env (kTableJson env) a[5]!
  let tied ← kBool env a[6]!
  let head ← kNat env a[7]!
  let tails ← kList env (kPair env (kNat env) (kNat env)) a[8]!
  let draft ← kNat env a[9]!
  let chunk ← kNat env a[10]!
  let o6 ← kBool env a[11]!
  let ready ← kAppBool env `Chord.V80.ParetoHub.ready #[hExpr]
  let fixedOps ← kAppNat env `Chord.V80.ParetoHub.fixedOps #[hExpr]
  let nr ← kAppNat env `Chord.V80.ParetoHub.nr #[hExpr]
  let nt ← kAppNat env `Chord.V80.ParetoHub.nt #[hExpr]
  let stateBytes ← kAppNat env `Chord.V80.ParetoHub.state #[hExpr]
  let tableParams ← kAppNat env `Chord.V80.ParetoHub.tableParams #[hExpr]
  let shape ← kList env (kNat env) (mkApp (mkConst `Chord.V80.ParetoHub.shape) hExpr)
  let privTot ← kAppNat env `Chord.V80.ParetoHub.privateFF #[hExpr, litBool false]
  let privAct ← kAppNat env `Chord.V80.ParetoHub.privateFF #[hExpr, litBool true]
  let ranksOk ← kAppBool env `Chord.V80.ParetoHub.ranksOK #[a[1]!, a[8]!]
  return Json.mkObj [
    ("banks", jNat banks),
    ("chunk", jNat chunk),
    ("d", jNat d),
    ("draft", jNat draft),
    ("fixed_ops", jNat fixedOps),
    ("head", jNat head),
    ("nr", jNat nr),
    ("nt", jNat nt),
    ("o6", jBool o6),
    ("ops", jArr opsJson),
    ("ops_length", jNat opsJson.length),
    ("private_ff_active", jNat privAct),
    ("private_ff_total", jNat privTot),
    ("rails", jNat rails),
    ("ranks_ok", jBool ranksOk),
    ("ready", jBool ready),
    ("shape", jNatList shape),
    ("state_bytes", jNat stateBytes),
    ("table_params", jNat tableParams),
    ("tables", jArr tablesJson),
    ("tails", jArr (tails.map fun (cnt, r) => jNatList [cnt, r])),
    ("tied", jBool tied),
    ("vocab", jNat vocab)
  ]

private def exportHubSpecs (env : Environment) : Except String Json := do
  let c0 := mkConst `Chord.V80.ParetoHub.v80ParetoHubCanonical
  let canonicalSpecs : List (String × Expr) := [
    ("hubDeepSeekV41", mkConst `Chord.V80.ParetoHub.hubDeepSeekV41),
    ("hubNemoChonk95B", mkConst `Chord.V80.ParetoHub.hubNemoChonk95B),
    ("hubQwen2505B", mkConst `Chord.V80.ParetoHub.hubQwen2505B),
    ("hubQwen3508B", mkConst `Chord.V80.ParetoHub.hubQwen3508B),
    ("hubQwen354B", mkConst `Chord.V80.ParetoHub.hubQwen354B),
    ("hubQwen38Flash180B", mkConst `Chord.V80.ParetoHub.hubQwen38Flash180B),
    ("v80ParetoHubCanonical", c0)
  ]
  let ablationSpecs : List (String × Expr) := [
    ("ablateAdamW", mkApp (mkConst `Chord.V80.ParetoHub.ablateAdamW) c0),
    ("ablateDenseAttn", mkApp (mkConst `Chord.V80.ParetoHub.ablateDenseAttn) c0),
    ("ablateDenseFFN", mkApp (mkConst `Chord.V80.ParetoHub.ablateDenseFFN) c0),
    ("ablateNoRetrieval", mkApp (mkConst `Chord.V80.ParetoHub.ablateNoRetrieval) c0),
    ("ablateRank1", mkApp (mkConst `Chord.V80.ParetoHub.ablateRank1) c0),
    ("ablateTiedVocab", mkApp (mkConst `Chord.V80.ParetoHub.ablateTiedVocab) c0)
  ]
  let canonPairs ← canonicalSpecs.mapM fun (k, e) => do pure (k, ← kHubSpecJson env e)
  let ablatPairs ← ablationSpecs.mapM fun (k, e) => do pure (k, ← kHubSpecJson env e)

  -- Extract canonical ops coefficients directly from `Chord.V80.ParetoHub.canonicalOpsWitness`
  let cow := `Chord.V80.ParetoHub.canonicalOpsWitness
  let fixedC0 ← thmEqNat env cow 0
  let prefillCoeff ← thmEqNat env cow 1
  let prefillLogCoeff ← thmEqNat env cow 2
  let decodeCoeff ← thmEqNat env cow 3
  let decodeLogCoeff ← thmEqNat env cow 4
  -- Extract crossover context `Nat.pow 2 16` from conjunct [5] RHS `48 * 24576 * Nat.pow 2 16`
  let cowConj ← thmConjuncts env cow
  let c5 ← getConj cowConj cow 5
  let crossoverPow ←
    if c5.isAppOfArity ``LT.lt 4 then
      let rhs := c5.getAppArgs[3]!
      let (_, p2) ← extractMulPair env rhs
      pure p2
    else
      throw s!"expected LT.lt in `{cow}` conjunct [5]"

  let tiers4 ← kList env (kPair env (kNat env) (kNat env)) (mkConst `Chord.V80.ParetoHub.tiers4)
  -- Extract ALL family bridge numbers directly from `Chord.V80.ParetoHub.laneBridge` (`B02`)
  let lb := `Chord.V80.ParetoHub.laneBridge
  let q35_08 ← thmEqNat env lb 0
  let q35_4b ← extractLaneBridgeQwen4B env
  let q4A ← thmEqNat env lb 2
  let q25_05 ← thmEqNat env lb 5
  let nemoTot ← thmEqNat env lb 9
  let nemoAct ← thmEqNat env lb 10
  let flashTot ← thmEqNat env lb 17
  let flashAct ← thmEqNat env lb 18

  return Json.mkObj [
    ("ablations", Json.mkObj ablatPairs),
    ("canonical", Json.mkObj canonPairs),
    ("canonical_ops_witness", Json.mkObj [
      ("canonical_tiers4", jArr (tiers4.map fun (cnt, r) => jNatList [cnt, r])),
      ("crossover_context_pow2_16", jNat crossoverPow),
      ("decode_base_coeff", jNat decodeCoeff),
      ("decode_log_coeff", jNat decodeLogCoeff),
      ("fixed_ops_canonical", jNat fixedC0),
      ("prefill_base_coeff", jNat prefillCoeff),
      ("prefill_log_coeff", jNat prefillLogCoeff)
    ]),
    ("family_bridges", Json.mkObj [
      ("flash_active", jNat flashAct),
      ("flash_total", jNat flashTot),
      ("nemo_active", jNat nemoAct),
      ("nemo_total", jNat nemoTot),
      ("q25_0p5b", jNat q25_05),
      ("q35_0p8b_teacher", jNat q35_08),
      ("q35_4b_cand_4a", jNat q4A),
      ("q35_4b_teacher", jNat q35_4b)
    ])
  ]

/-! ## §5. Out-of-Core Streaming Ledgers (`Chord.V80.OutOfCoreStreaming` `OOC05`/`OOC18`/`OOC35`–`OOC43`/`OOC63`) -/

/-- Extract a complete model ledger directly from its authoritative theorem `OOC36`..`OOC41`
(extracting `tile_bytes`, `record`, and `(d, rails)` directly from the theorem's `record` call). -/
private def oocModelFromTheorem (env : Environment) (thmLabel : String) (thmName : Name)
    (hasDenseExtra : Bool) (gpuCap ramCap : Nat) : Except String Json := do
  let tileBytes ← thmEqNatList env thmName 0
  let (recIdx, extraFields) ←
    if hasDenseExtra then do
      let blk ← thmEqNat env thmName 1
      let ffn2p ← thmEqNat env thmName 2
      pure (3, [("dense_block_bytes", jNat blk), ("ffn_2pass_bytes", jNat ffn2p)])
    else
      pure (1, [])
  let (recLhs, _) ← thmEqSides env thmName recIdx
  let recVec ← thmEqNatList env thmName recIdx
  if !recLhs.isAppOfArity `Chord.V80.OutOfCoreStreaming.record 4 then
    throw s!"expected `record` call on LHS of `{thmName}` conjunct [{recIdx}]"
  let ra := recLhs.getAppArgs
  let d ← kNat env ra[2]!
  let rails ← kNat env ra[3]!
  if recVec.length == 10 then
    let recArr := recVec.toArray
    let params := recArr[0]!
    let wIn := recArr[1]!
    let twoW := recArr[2]!
    let diskFree := recArr[3]!
    let diskDef := recArr[4]!
    let pSlot := recArr[5]!
    let pinnedBytes := recArr[6]!
    let hostRes := recArr[7]!
    let vramBytes := recArr[8]!
    let twoPassReads := recArr[9]!
    -- B02: Extract `host_cache_cap_bytes` directly from `record`'s compiled kernel body (`reads w 1 (ramCap - h)`)
    let cacheCap ← extractRecordCacheCap env ra[0]! ra[1]! ra[2]! ra[3]!
    let readsCheck ← kAppNat env `Chord.V80.OutOfCoreStreaming.reads #[litNat wIn, litNat 1, litNat cacheCap]
    if readsCheck != twoPassReads then
      throw s!"OOC `{thmName}` kernel `reads` mismatch: {readsCheck} != {twoPassReads}"
    -- B02: Verify `fits_colab_ram` & `fits_l4_vram` directly from the theorem's kernel-proved `≤` conjuncts!
    let fitsRam ← verifyThmLeNat env thmName (recIdx + 1) hostRes ramCap
    let fitsVram ← verifyThmLeNat env thmName (recIdx + 2) vramBytes gpuCap
    let fitsRaw ← kAppBool env ``Nat.ble #[litNat wIn, mkConst `Chord.V80.OutOfCoreStreaming.diskCap]
    if fitsRaw != (diskDef == 0) then
      throw s!"OOC `{thmName}` raw-disk fit predicate disagrees with `disk_deficit_bytes={diskDef}`"
    return Json.mkObj ([
      ("bf16_w_in_bytes", jNat wIn),
      ("disk_deficit_bytes", jNat diskDef),
      ("disk_free_bytes", jNat diskFree),
      ("exact_params", jNat params),
      ("fits_colab_235gib_raw", jBool fitsRaw),
      ("fits_colab_ram", jBool fitsRam),
      ("fits_l4_vram", jBool fitsVram),
      ("hidden_dim", jNat d),
      ("host_cache_cap_bytes", jNat cacheCap),
      ("host_res_bytes", jNat hostRes),
      ("peak_gpu_bytes", jNat vramBytes),
      ("pinned_ram_bytes", jNat pinnedBytes),
      ("rails", jNat rails),
      ("record", jNatList recVec),
      ("slot_p_bytes", jNat pSlot),
      ("theorem", jStr thmLabel),
      ("tile_bytes", jNatList tileBytes),
      ("two_pass_ssd_reads_bytes", jNat twoPassReads),
      ("two_x_w_in_bytes", jNat twoW)
    ] ++ extraFields)
  else
    throw s!"expected 10-element `record` in `{thmName}`, got {recVec.length}"

private def exportOOCLedgers (env : Environment) : Except String Json := do
  let gib ← kNatConst env `Chord.V80.OutOfCoreStreaming.GiB
  let gpuCap ← thmEqNat env `Chord.V80.OutOfCoreStreaming.OOC35 0
  let ramCap ← thmEqNat env `Chord.V80.OutOfCoreStreaming.OOC35 1
  let diskCap ← thmEqNat env `Chord.V80.OutOfCoreStreaming.OOC35 2

  let m14 ← oocModelFromTheorem env "OOC36" `Chord.V80.OutOfCoreStreaming.OOC36 true gpuCap ramCap
  let m32 ← oocModelFromTheorem env "OOC37" `Chord.V80.OutOfCoreStreaming.OOC37 true gpuCap ramCap
  let m72 ← oocModelFromTheorem env "OOC38" `Chord.V80.OutOfCoreStreaming.OOC38 true gpuCap ramCap
  let mNano ← oocModelFromTheorem env "OOC39" `Chord.V80.OutOfCoreStreaming.OOC39 false gpuCap ramCap
  let mFlash ← oocModelFromTheorem env "OOC40" `Chord.V80.OutOfCoreStreaming.OOC40 false gpuCap ramCap
  let mDS ← oocModelFromTheorem env "OOC41" `Chord.V80.OutOfCoreStreaming.OOC41 false gpuCap ramCap

  -- Extract all OOC42 cross-lane values directly from `OOC42`'s 8 equality conjuncts
  let o42 := `Chord.V80.OutOfCoreStreaming.OOC42
  let q38Bf16Plus ← thmEqNat env o42 0
  let nemoQuant ← thmEqNat env o42 1
  let dsVocabBf16 ← thmEqNat env o42 2
  let dsMoeParams ← thmEqNat env o42 3
  let dsEngramParams ← thmEqNat env o42 4
  let dsFourBank ← thmEqNat env o42 5
  let denseFisher ← thmEqNat env o42 6
  let combinedCap ← thmEqNat env o42 7

  -- Extract all OOC43 L4 ridge ceilings directly from `OOC43`'s 4 equality conjuncts
  let o43 := `Chord.V80.OutOfCoreStreaming.OOC43
  let bw1 ← thmEqNat env o43 0
  let bw5 ← thmEqNat env o43 1
  let bw16 ← thmEqNat env o43 2
  let bw32 ← thmEqNat env o43 3

  -- Extract reference witnesses directly from `OOC05`, `OOC18`, `OOC63`
  let ooc05 ← thmEqNat env `Chord.V80.OutOfCoreStreaming.OOC05 0
  let ooc18 ← thmEqNat env `Chord.V80.OutOfCoreStreaming.OOC18 0
  let o63 := `Chord.V80.OutOfCoreStreaming.OOC63
  let rInp1 ← thmEqNat env o63 0
  let rInp2 ← thmEqNat env o63 1
  let rOut1 ← thmEqNat env o63 2
  let rOut2 ← thmEqNat env o63 3

  return Json.mkObj [
    ("capacities", Json.mkObj [
      ("combined_cap_bytes", jNat combinedCap),
      ("disk_cap_bytes", jNat diskCap),
      ("gib", jNat gib),
      ("gpu_cap_bytes", jNat gpuCap),
      ("ram_cap_bytes", jNat ramCap)
    ]),
    ("cross_lane_ooc42", Json.mkObj [
      ("combined_three_tier_cap_bytes", jNat combinedCap),
      ("deepseek_engram_params", jNat dsEngramParams),
      ("deepseek_four_bank_memory_1m_384", jNat dsFourBank),
      ("deepseek_moe_params", jNat dsMoeParams),
      ("deepseek_vocab_bf16_bytes", jNat dsVocabBf16),
      ("dense_fisher_fp64_4096_5120_bytes", jNat denseFisher),
      ("nemochonk_quantized_storage_bytes", jNat nemoQuant),
      ("qwen38_bf16_plus_35_f64", jNat q38Bf16Plus)
    ]),
    ("l4_ridge_ceilings_ooc43", Json.mkObj [
      ("bw_16_gbs", jNat bw16),
      ("bw_1_gbs", jNat bw1),
      ("bw_32_gbs", jNat bw32),
      ("bw_5_gbs", jNat bw5)
    ]),
    ("models", Json.mkObj [
      ("DeepSeek-v4.1-748B", mDS),
      ("NemoChonk-Nano-95B", mNano),
      ("Qwen2.5-14B", m14),
      ("Qwen2.5-32B", m32),
      ("Qwen2.5-72B", m72),
      ("Qwen3.8-Flash-Next-180B", mFlash)
    ]),
    ("reference_witnesses", Json.mkObj [
      ("ooc05_reads_10_1_4", jNat ooc05),
      ("ooc18_nonuniform_makespan", jNat ooc18),
      ("ooc63_input_backpressure_run", jNat rInp1),
      ("ooc63_input_backpressure_run2", jNat rInp2),
      ("ooc63_output_backpressure_run", jNat rOut1),
      ("ooc63_output_backpressure_run2", jNat rOut2)
    ])
  ]

/-! ## §6. Minimax Vocabulary Coverage Ledgers (`Chord.V80.MinimaxVocab` `MV44`–`MV46`) -/

private def exportMinimaxVocabLedgers (env : Environment) : Except String Json := do
  -- Extract every MV44 quantity directly from `Chord.V80.MinimaxVocab.MV44`
  let mv44 := `Chord.V80.MinimaxVocab.MV44
  let (vocabMulLhs, _) ← thmEqSides env mv44 0
  let (vocabSize, hiddenSize) ← extractMulPair env vocabMulLhs
  let teacherVocab ← thmEqNat env mv44 0
  let (tCoreAdd, teacherTotal) ← thmAddTerms env mv44 1
  let teacherCore ←
    match tCoreAdd with
    | [c, _] => pure c
    | _ => throw "unexpected MV44 conjunct [1] sum shape"
  let candACore ← thmEqNat env mv44 2
  let candAVocab ← thmEqNat env mv44 3
  let candATotal ← thmEqNat env mv44 4
  let candACut ← thmEqNat env mv44 5
  let cap80 ← thmEqNat env `Chord.V73.OneShotQwen35.budget08 4

  -- Extract every MV45 cluster/head/tail/M1/M2 quantity directly from `Chord.V80.MinimaxVocab.MV45`
  let mv45 := `Chord.V80.MinimaxVocab.MV45
  let (headSizes, headTotal) ← thmAddTerms env mv45 0
  let (tailSizes, tailTotal) ← thmAddTerms env mv45 1
  let (clusterSizes, _) ← thmAddTerms env mv45 2
  let (m1VocabLhs, _) ← thmEqSides env mv45 4
  let m1Vocab ← thmEqNat env mv45 4
  let (m2VocabLhs, _) ← thmEqSides env mv45 5
  let m2Vocab ← thmEqNat env mv45 5
  let (m2ResLhs, _) ← thmEqSides env mv45 6
  let (_, m2ResRank) ← extractMulPair env m2ResLhs
  let m2ResParams ← thmEqNat env mv45 6
  let (savTerms, _) ← thmAddTerms env mv45 7
  let vocabSavings ←
    match savTerms with
    | [_, s] => pure s
    | _ => throw "unexpected MV45 conjunct [7] sum shape"
  let (m1TotLhs, _) ← thmEqSides env mv45 8
  let m1Total ← thmEqNat env mv45 8
  -- B02: Derive M2 total directly from `MV45` conjunct [8] (`484744000 + multi08 0 = 601662784`)
  -- with `multi08 16` from `MV45` conjunct [5] (`multi08 16 = multi08 0`) reduced in the kernel!
  let m2Total ←
    if m1TotLhs.isAppOfArity ``HAdd.hAdd 6 then
      let a := m1TotLhs.getAppArgs
      let m2SumE := mkApp6 (mkConst ``HAdd.hAdd m1TotLhs.getAppFn.constLevels!) a[0]! a[1]! a[2]! a[3]! a[4]! m2VocabLhs
      let v ← kNat env m2SumE
      if v != m1Total then
        throw s!"MV45 kernel M2 total ({v}) != M1 total ({m1Total})"
      pure v
    else
      throw s!"unexpected `MV45` conjunct [8] LHS shape: `{m1TotLhs}`"

  -- B02: Extract EXACT ordered M1 & M2 per-cluster rank vectors directly from `multi08`'s kernel body
  -- instantiated at the exact `u` arguments of `MV45` conjuncts [4] (`multi08 0`) & [5] (`multi08 16`)!
  if !m1VocabLhs.isAppOfArity `Chord.V80.MinimaxVocab.multi08 1 then
    throw s!"expected `multi08` application in `MV45` conjunct [4], got `{m1VocabLhs}`"
  if !m2VocabLhs.isAppOfArity `Chord.V80.MinimaxVocab.multi08 1 then
    throw s!"expected `multi08` application in `MV45` conjunct [5], got `{m2VocabLhs}`"
  let m1Rows ← extractMulti08Rows env m1VocabLhs.getAppArgs[0]!
  let m2Rows ← extractMulti08Rows env m2VocabLhs.getAppArgs[0]!
  let m1RanksFromDef := m1Rows.map fun (_, _, r, _) => r
  let m2Ranks := m2Rows.map fun (_, _, r, _) => r
  let m1HeadsFromDef := m1Rows.map fun (h, _, _, _) => h
  let m1TailsFromDef := m1Rows.map fun (_, t, _, _) => t
  if m1HeadsFromDef != headSizes || m1TailsFromDef != tailSizes then
    throw "multi08 head/tail rows disagree with MV45 conjuncts [0..1]"
  for (_, _, _, uVal) in m2Rows do
    if uVal != m2ResRank then
      throw s!"multi08 residual rank {uVal} != MV45 conjunct [6] residual rank {m2ResRank}"

  -- Extract every MV46 rank/illustration quantity directly from `Chord.V80.MinimaxVocab.MV46`
  let mv46 := `Chord.V80.MinimaxVocab.MV46
  let (m1Ranks, m1SumRanks) ← thmAddTerms env mv46 0
  if m1Ranks != m1RanksFromDef then
    throw "MV46 conjunct [0] M1 ranks disagree with `multi08 0` definition"
  let m2SumRanks ← thmEqNat env mv46 1
  if m2Ranks.foldl (· + ·) 0 != m2SumRanks then
    throw s!"MV46 M2 rank sum mismatch"
  let maxPooledNoBias ← thmEqNat env mv46 2
  let maxPooledWithBias ← thmEqNat env mv46 3
  let illusMulti ← thmEqNat env mv46 7
  let illusPooled ← thmEqNat env mv46 8
  let illusCap ← thmEqNat env mv46 9

  return Json.mkObj [
    ("qwen35_0p8b_m1_m2_mv45_mv46", Json.mkObj [
      ("cluster_sizes", jNatList clusterSizes),
      ("head_sizes", jNatList headSizes),
      ("head_total", jNat headTotal),
      ("illustration_200k_multi_params", jNat illusMulti),
      ("illustration_200k_pooled_params", jNat illusPooled),
      ("illustration_200k_pooled_rank_cap", jNat illusCap),
      ("m1_sum_tied_ranks", jNat m1SumRanks),
      ("m1_tied_ranks", jNatList m1Ranks),
      ("m1_total_params", jNat m1Total),
      ("m1_vocab_params", jNat m1Vocab),
      ("m2_residual_params", jNat m2ResParams),
      ("m2_residual_rank_per_cluster", jNat m2ResRank),
      ("m2_sum_tied_ranks", jNat m2SumRanks),
      ("m2_tied_ranks", jNatList m2Ranks),
      ("m2_total_params", jNat m2Total),
      ("m2_vocab_params", jNat m2Vocab),
      ("max_pooled_rank_no_bias", jNat maxPooledNoBias),
      ("max_pooled_rank_with_bias", jNat maxPooledWithBias),
      ("tail_sizes", jNatList tailSizes),
      ("tail_total", jNat tailTotal),
      ("vocab_savings_vs_cand_a", jNat vocabSavings)
    ]),
    ("qwen35_0p8b_mv44", Json.mkObj [
      ("cand_a_core_params", jNat candACore),
      ("cand_a_cut_params", jNat candACut),
      ("cand_a_total_params", jNat candATotal),
      ("cand_a_vocab_params", jNat candAVocab),
      ("cap_80pct_params", jNat cap80),
      ("hidden_size", jNat hiddenSize),
      ("teacher_core_params", jNat teacherCore),
      ("teacher_total_params", jNat teacherTotal),
      ("teacher_vocab_params", jNat teacherVocab),
      ("vocab_size", jNat vocabSize)
    ])
  ]

/-! ## §7. Adaptive Dyadic Retrieval Specs (`Chord.V80.AdaptiveRetrieval`, `B07` Aligned Defaults) -/

private def countActiveLevels (env : Environment) (n : Nat) : Except String Nat := do
  let mut cur := n
  let mut lvls := 0
  while cur > 0 do
    lvls := lvls + 1
    let nxt ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.older #[litNat cur]
    if nxt ≥ cur then
      throw s!"non-decreasing `older` step at {cur}"
    cur := nxt
  return lvls

private def exportAdaptiveRetrievalSpecs (env : Environment) : Except String Json := do
  -- B02: Extract canonical Subquadratic geometry `(sinkTokens=4, windowSize=256, pageSize=16)`
  -- directly from the compiled definition bodies of `Subquadratic.sinks` & `Subquadratic.pages`!
  let (sinkTokens, windowSize, pageSize) ← extractSubquadraticGeometry env
  -- Parametric reference-grid query configuration pinned to production `AdaptiveDyadicConfigV80`
  -- (`B=8, b=2`; `AdaptiveRetrieval` theorems quantify over all `B : ℕ, 1 ≤ b`, cross-checked via `quota` & `fullQuota_opens`).
  let defaultBudget := 8
  let defaultBeam := 2
  let q0Check ← kAppNat env `Chord.V80.AdaptiveRetrieval.quota #[litNat defaultBudget, litNat defaultBeam, litNat 0]
  if q0Check != defaultBudget then
    throw s!"kernel `quota {defaultBudget} {defaultBeam} 0` = {q0Check} != {defaultBudget}"

  -- Verify `Subquadratic.witnesses` directly from kernel theorem type
  let sw := `Chord.V73.GroupedPaged.Subquadratic.witnesses
  let g2048 ← thmEqNat env sw 0
  let g8192 ← thmEqNat env sw 1
  let g32768 ← thmEqNat env sw 2
  let g65536 ← thmEqNat env sw 3

  let quotaConfigs : List (Nat × Nat) :=
    [(0, 2), (1, 2), (4, 2), (8, 2), (16, 2), (32, 2), (64, 2), (16, 1), (16, 4)]
  let quotaVectors ← quotaConfigs.mapM fun (B, b) => do
    let qs ← (List.range 12).mapM fun j =>
      kAppNat env `Chord.V80.AdaptiveRetrieval.quota #[litNat B, litNat b, litNat j]
    return Json.mkObj [
      ("beam_width", jNat b),
      ("extra_page_budget", jNat B),
      ("quotas_j0_to_j11", jNatList qs)
    ]
  let splitCounts : List Nat := [0, 1, 2, 16, 100, 495, 2048, 8175]
  let splitVectors ← splitCounts.mapM fun n => do
    return Json.mkObj [
      ("levels", jNat (← kAppNat env `Chord.V80.AdaptiveRetrieval.levels #[litNat n])),
      ("n_pages", jNat n),
      ("split_cap_B16_b2", jNat (← kAppNat env `Chord.V80.AdaptiveRetrieval.splitCap #[litNat n, litNat 16, litNat 2])),
      ("split_cap_B4_b2", jNat (← kAppNat env `Chord.V80.AdaptiveRetrieval.splitCap #[litNat n, litNat 4, litNat 2])),
      ("split_cap_B64_b2", jNat (← kAppNat env `Chord.V80.AdaptiveRetrieval.splitCap #[litNat n, litNat 64, litNat 2])),
      ("split_cap_B8_b2", jNat (← kAppNat env `Chord.V80.AdaptiveRetrieval.splitCap #[litNat n, litNat 8, litNat 2]))
    ]
  let seqLens : List Nat := [0, 16, 256, 260, 276, 512, 1024, 2048, 4096, 8192, 32768, 65536, 131072]
  let layouts ← seqLens.mapM fun seqlen => do
    let p ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.pages #[litNat seqlen]
    let nLevels ← countActiveLevels env p
    let lvls := List.range nLevels
    let basePages := seqlen / pageSize
    -- B02: Extract `level_widths` directly from `Subquadratic.dyadicBlock_card` (`16 * 2^ℓ`)!
    let widths ← lvls.mapM fun j => extractDyadicWidth env j
    -- B02: Extract `level_offsets` & `level_caps` directly from `Subquadratic.slots` (proven by `Subquadratic.slots_sum`)!
    let offsets ← lvls.mapM fun j =>
      kAppNat env `Chord.V73.GroupedPaged.Subquadratic.slots #[litNat j, litNat basePages]
    let caps ← lvls.mapM fun j => do
      let sNext ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.slots #[litNat (j + 1), litNat basePages]
      let sCur ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.slots #[litNat j, litNat basePages]
      return sNext - sCur
    let totalSlots ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.slots
      #[litNat nLevels, litNat basePages]
    if caps.foldl (· + ·) 0 != totalSlots then
      throw s!"slot-sum mismatch at seqlen={seqlen}"
    let quotas ← lvls.mapM fun j =>
      kAppNat env `Chord.V80.AdaptiveRetrieval.quota #[litNat defaultBudget, litNat defaultBeam, litNat j]
    let avails ← lvls.mapM fun j =>
      kAppNat env `Chord.V80.AdaptiveRetrieval.avail #[litNat p, litNat j]
    -- B02: Extract & cross-verify `full_quota_opens` directly from `AdaptiveRetrieval.fullQuota_opens`!
    let opens ← extractFullQuotaOpens env p defaultBudget defaultBeam nLevels
    let d ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.depth #[litNat seqlen]
    let gVal ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.G #[litNat seqlen]
    let nVal ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.nodes #[litNat d, litNat p]
    let sVal ← kAppNat env `Chord.V73.GroupedPaged.Subquadratic.slots #[litNat d, litNat p]
    let ruVal ← kAppNat env `Chord.V80.AdaptiveRetrieval.rowUnits
      #[litNat seqlen, litNat defaultBudget, litNat defaultBeam]
    let lvlBound ← kAppNat env `Chord.V80.AdaptiveRetrieval.levels #[litNat p]
    let scVal ← kAppNat env `Chord.V80.AdaptiveRetrieval.splitCap
      #[litNat p, litNat defaultBudget, litNat defaultBeam]
    return Json.mkObj [
      ("avail_per_level", jNatList avails),
      ("beam_width", jNat defaultBeam),
      ("extra_page_budget", jNat defaultBudget),
      ("full_quota_opens", jNat opens),
      ("lean_G", jNat gVal),
      ("lean_depth", jNat d),
      ("lean_nodes", jNat nVal),
      ("lean_pages", jNat p),
      ("lean_row_units", jNat ruVal),
      ("lean_slots_remote", jNat sVal),
      ("level_caps", jNatList caps),
      ("level_offsets", jNatList offsets),
      ("level_quotas", jNatList quotas),
      ("level_widths", jNatList widths),
      ("levels_log_bound", jNat lvlBound),
      ("n_levels", jNat nLevels),
      ("n_pages_max", jNat p),
      ("page_size", jNat pageSize),
      ("seqlen", jNat seqlen),
      ("sink_tokens", jNat sinkTokens),
      ("split_cap", jNat scVal),
      ("total_slots", jNat totalSlots),
      ("window_size", jNat windowSize)
    ]
  return Json.mkObj [
    ("canonical_constants", Json.mkObj [
      ("default_beam_width", jNat defaultBeam),
      ("default_extra_page_budget", jNat defaultBudget),
      ("page_size", jNat pageSize),
      ("sink_tokens", jNat sinkTokens),
      ("window_size", jNat windowSize)
    ]),
    ("layout_reference_vectors", jArr layouts),
    ("quota_reference_vectors", jArr quotaVectors),
    ("split_cap_reference_vectors", jArr splitVectors),
    ("subquadratic_G_witnesses", Json.mkObj [
      ("G_2048", jNat g2048),
      ("G_32768", jNat g32768),
      ("G_65536", jNat g65536),
      ("G_8192", jNat g8192)
    ])
  ]

/-! ## §8. Five-Lane Ledgers (100% Extracted From Authoritative Lean Theorems) -/

private def exportFiveLaneLedgers (env : Environment) : Except String Json := do
  -- `OneShotQwen35.budget08`
  let b08 := `Chord.V73.OneShotQwen35.budget08
  let teacher08 ← thmEqNat env b08 0
  let twoTier08 ← thmEqNat env b08 1
  let flagship08 ← thmEqNat env b08 2
  let candA08 ← thmEqNat env b08 3
  let cap08 ← thmEqNat env b08 4
  let slack08 ← thmEqNat env b08 5
  let v08 ← thmEqNat env `Chord.V80.MinimaxVocab.MV44 3

  -- `OneShotQwen35.budget4` + `ParetoHub.laneBridge` (`B02`: zero hardcoded `32, 9216`)
  let b4 := `Chord.V73.OneShotQwen35.budget4
  let v4 ← thmEqNat env b4 0
  let cand4A ← thmEqNat env b4 1
  let cand4B ← thmEqNat env b4 2
  let cap4 ← thmEqNat env b4 3
  let slack4 ← thmEqNat env b4 4
  let teacher4 ← extractLaneBridgeQwen4B env

  -- `OneShotQwen25Dense.dense_ledger`, `tier_budget`, `cache_ledger`
  let dl := `Chord.V73.OneShotQwen25Dense.dense_ledger
  let p05 ← thmEqNat env dl 0
  let p15 ← thmEqNat env dl 1
  let p3 ← thmEqNat env dl 2
  let p7 ← thmEqNat env dl 3
  let tb := `Chord.V73.OneShotQwen25Dense.tier_budget
  let tierCost ← thmEqNat env tb 1
  let parity411 ← thmEqNat env tb 4
  let cut395 ← thmEqNat env tb 5
  let above104 ← kAppNat env `Chord.V73.OneShotQwen25Dense.student #[litNat 104]
  let cl := `Chord.V73.OneShotQwen25Dense.cache_ledger
  let g8192 ← thmEqNat env cl 0
  let pages8192 ← thmEqNat env cl 1
  let nodes8192 ← thmEqNat env cl 2
  let dense8192 ← thmEqNat env cl 3
  let live18 ← thmEqNat env cl 4
  let db26 ← kAppNat env `Chord.V73.OneShotQwen25Dense.deltaBytes #[litNat 26]
  let db32 ← kAppNat env `Chord.V73.OneShotQwen25Dense.deltaBytes #[litNat 32]

  -- `UnifiedRep.fiveLaneLedger` + `ParetoHub.laneBridge`
  let fl := `Chord.V73.UnifiedRep.fiveLaneLedger
  let nemo512 ← thmEqNat env fl 6
  let nemo10 ← thmEqNat env fl 7
  let (dsNomTerms, dsNomTotal) ← thmAddTerms env fl 8
  let (dsNomEnc, dsNomDec) ←
    match dsNomTerms with
    | [e, d] => pure (e, d)
    | _ => throw "unexpected fiveLaneLedger conjunct [8] sum shape"
  let dsEngram ← thmEqNat env fl 9
  let dsFourBank ← thmEqNat env fl 10
  let q38Total ← thmEqNat env fl 11
  let q38Active ← thmEqNat env fl 12
  let nemoFull ← thmEqNat env `Chord.V80.ParetoHub.laneBridge 11
  let nemoQuant ← thmEqNat env `Chord.V80.OutOfCoreStreaming.OOC42 1

  return Json.mkObj [
    ("deepseek_v41", Json.mkObj [
      ("engram_params", jNat dsEngram),
      ("four_bank_memory_1m_384", jNat dsFourBank),
      ("nominal_decoder_b", jNat dsNomDec),
      ("nominal_encoder_b", jNat dsNomEnc),
      ("nominal_total_b", jNat dsNomTotal)
    ]),
    ("nemochonk_nano", Json.mkObj [
      ("full_model_total", jNat nemoFull),
      ("quantized_storage_bytes", jNat nemoQuant),
      ("text_active_10", jNat nemo10),
      ("text_total_512", jNat nemo512)
    ]),
    ("qwen25_dense", Json.mkObj [
      ("above_80pct_104_groups", jNat above104),
      ("cache_8192_G", jNat g8192),
      ("cache_8192_d18_live_bytes", jNat live18),
      ("cache_8192_dense_bytes", jNat dense8192),
      ("cache_8192_nodes", jNat nodes8192),
      ("cache_8192_pages", jNat pages8192),
      ("cut_20pct_395m", jNat cut395),
      ("delta_bytes_w26", jNat db26),
      ("delta_bytes_w32", jNat db32),
      ("params_0p5b", jNat p05),
      ("params_1p5b", jNat p15),
      ("params_3b", jNat p3),
      ("params_7b", jNat p7),
      ("parity_411m", jNat parity411),
      ("tier_cost_0p5b", jNat tierCost)
    ]),
    ("qwen35_budget08", Json.mkObj [
      ("cand_a_total", jNat candA08),
      ("cand_a_vocab", jNat v08),
      ("cap_80pct", jNat cap08),
      ("earlier_flagship", jNat flagship08),
      ("slack", jNat slack08),
      ("teacher_total", jNat teacher08),
      ("two_tier_20pct", jNat twoTier08)
    ]),
    ("qwen35_budget4", Json.mkObj [
      ("cand_4a_total", jNat cand4A),
      ("cand_4b_total", jNat cand4B),
      ("cap_80pct", jNat cap4),
      ("four_tier_vocab", jNat v4),
      ("slack", jNat slack4),
      ("teacher_total", jNat teacher4)
    ]),
    ("qwen38_flash_next", Json.mkObj [
      ("active_params", jNat q38Active),
      ("total_params", jNat q38Total)
    ])
  ]

/-! ## §8b. Dense-to-Hybrid Iteration-2 Ledgers & 7-Architecture Bundle (`Chord.V80.DenseToHybridIteration2`, `DHI14`–`DHI17`) -/

private def thmLtSides (env : Environment) (nm : Name) (idx : Nat) : Except String (Expr × Expr) := do
  let cs ← thmConjuncts env nm
  let c ← getConj cs nm idx
  if c.isAppOfArity ``LT.lt 4 then
    let a := c.getAppArgs
    .ok (a[2]!, a[3]!)
  else
    .error s!"theorem `{nm}` conjunct [{idx}] is not `LT.lt`: `{c}`"

private partial def extractConstList (e : Expr) : Except String (List Name) := do
  if e.isAppOfArity ``List.nil 1 then
    .ok []
  else if e.isAppOfArity ``List.cons 3 then
    let a := e.getAppArgs
    match a[1]! with
    | .const nm _ => return nm :: (← extractConstList a[2]!)
    | other => .error s!"expected constant in `List.cons`, got `{other}`"
  else
    .error s!"expected `List.nil`/`List.cons`, got `{e}`"

private def exportDenseToHybridIter2Ledgers (env : Environment) : Except String Json := do
  -- Extract all `DHI16` (`iter2_cache8`) exact O(1) cache byte identities directly from kernel theorem type
  let c8 := `Chord.V80.DenseToHybridIteration2.iter2_cache8
  let affineWinSum ← thmEqNat env c8 0
  let bounded4Het ← thmEqNat env c8 1
  let adaptSlots4_512 ← thmEqNat env c8 2
  let adapt512_4_1 ← thmEqNat env c8 3
  let bounded6Mixed ← thmEqNat env c8 4
  let (_, dense8192) ← thmLtSides env c8 6
  let dense8192Val ← kNat env dense8192
  let bounded4D18Beat ← thmEqNat env c8 7
  let (d18BeatLhs, d18CacheRhs) ← thmLtSides env c8 8
  let d18BeatCheck ← kNat env d18BeatLhs
  let d18HybridCache ← kNat env d18CacheRhs
  if d18BeatCheck != bounded4D18Beat || !(bounded4D18Beat < d18HybridCache) then
    throw s!"`iter2_cache8` conjunct [8] mismatch: {d18BeatCheck} vs {d18HybridCache}"
  let bounded6Full ← thmEqNat env c8 10
  let split12Ab1024 ← thmEqNat env c8 12
  let split12V2Het ← thmEqNat env c8 13

  -- Extract all `DHI17` (`iter2_cache128`) extrapolated 128K lower-bound ratios directly from kernel theorem type
  let c128 := `Chord.V80.DenseToHybridIteration2.iter2_cache128
  let extractRatio := fun (idx : Nat) (expectedBytes : Nat) => do
    let (lhs, rhs) ← thmLtSides env c128 idx
    let (ratio, bytesVal) ← extractMulPair env lhs
    let denseVal ← kNat env rhs
    if bytesVal != expectedBytes then
      throw s!"`iter2_cache128` conjunct [{idx}] bytes {bytesVal} != expected {expectedBytes}"
    return (ratio, denseVal)
  let (ratioD18Beat, dense131072) ← extractRatio 0 bounded4D18Beat
  let (ratioB6Mixed, d128_1) ← extractRatio 1 bounded6Mixed
  let (ratioB4Het, d128_2) ← extractRatio 2 bounded4Het
  let (ratioB6Full, d128_3) ← extractRatio 3 bounded6Full
  let (ratioSplit12V2, d128_4) ← extractRatio 4 split12V2Het
  if !(d128_1 == dense131072 && d128_2 == dense131072 && d128_3 == dense131072 && d128_4 == dense131072) then
    throw "`iter2_cache128` dense 128K byte total mismatch across conjuncts"

  -- Extract 7-architecture transitive bundle (`DHI14` `seven` + `DHI11`–`DHI13` + `DHI15` `qwen25_iter2_bridge`)
  for reqThm in [
    `Chord.V80.DenseToHybridIteration2.inheritReady,
    `Chord.V80.DenseToHybridIteration2.bundle_iff,
    `Chord.V80.DenseToHybridIteration2.family,
    `Chord.V80.DenseToHybridIteration2.seven,
    `Chord.V80.DenseToHybridIteration2.qwen25_iter2_bridge
  ] do
    match env.find? reqThm with
    | some (.thmInfo _) => pure ()
    | _ => throw s!"missing required Module #45 theorem `{reqThm}`"

  let (sevenNames, bundlePredName) ←
    match env.find? `Chord.V80.DenseToHybridIteration2.seven with
    | some (.thmInfo v) =>
      match v.type with
      | .forallE _ _ (.forallE _ memTy concl _) _ =>
        if !memTy.isAppOfArity ``Membership.mem 5 then
          throw s!"unexpected membership hypothesis in `DenseToHybridIteration2.seven`: `{memTy}`"
        let archNames ← extractConstList memTy.getAppArgs[3]!
        let predNm ←
          if concl.isApp then
            match concl.getAppFn with
            | .const nm _ => pure nm
            | other => throw s!"unexpected conclusion head in `DenseToHybridIteration2.seven`: `{other}`"
          else
            throw s!"unexpected conclusion in `DenseToHybridIteration2.seven`: `{concl}`"
        pure (archNames, predNm)
      | other => throw s!"unexpected type for `DenseToHybridIteration2.seven`: `{other}`"
    | _ => throw "missing theorem `Chord.V80.DenseToHybridIteration2.seven`"

  if sevenNames.length != 7 then
    throw s!"expected 7 architectures in `DenseToHybridIteration2.seven`, got {sevenNames.length}"
  let mut archShortNames : List String := []
  for nm in sevenNames do
    let isReady ← kAppBool env `Chord.V80.ParetoHub.ready #[mkConst nm]
    if !isReady then
      throw s!"architecture `{nm}` in `DenseToHybridIteration2.seven` is not `ParetoHub.ready`"
    let shortNm := match nm with
      | .str _ s => s
      | other => other.toString
    archShortNames := archShortNames ++ [shortNm]

  -- Cross-check `DHI15` (`qwen25_iter2_bridge`) byte conjuncts `[1,2,3,5,6]` match `iter2_cache8`!
  let qb := `Chord.V80.DenseToHybridIteration2.qwen25_iter2_bridge
  let qb1 ← thmEqNat env qb 1
  let qb2 ← thmEqNat env qb 2
  let qb3 ← thmEqNat env qb 3
  let qb5 ← thmEqNat env qb 5
  let qb6 ← thmEqNat env qb 6
  if !(qb1 == bounded4Het && qb2 == bounded6Mixed && qb3 == bounded4D18Beat &&
       qb5 == bounded6Full && qb6 == split12V2Het) then
    throw "`qwen25_iter2_bridge` byte conjuncts disagree with `iter2_cache8`"

  return Json.mkObj [
    ("iter2_cache128_dhi17", Json.mkObj [
      ("bounded4_d18_beat_min_ratio", jNat ratioD18Beat),
      ("bounded4_het_min_ratio", jNat ratioB4Het),
      ("bounded6_full_cap_min_ratio", jNat ratioB6Full),
      ("bounded6_mixed_cap_min_ratio", jNat ratioB6Mixed),
      ("dense_131072_bytes", jNat dense131072),
      ("split12_v2_het_min_ratio", jNat ratioSplit12V2)
    ]),
    ("iter2_cache8_dhi16", Json.mkObj [
      ("adaptive_512_4_1_bytes", jNat adapt512_4_1),
      ("adaptive_slots_4_512", jNat adaptSlots4_512),
      ("affine_window_sum_44_w64", jNat affineWinSum),
      ("bounded4_d18_beat_bytes", jNat bounded4D18Beat),
      ("bounded4_het_bytes", jNat bounded4Het),
      ("bounded6_full_cap_bytes", jNat bounded6Full),
      ("bounded6_mixed_cap_bytes", jNat bounded6Mixed),
      ("d18_hybrid_cache_8192_bytes", jNat d18HybridCache),
      ("dense_8192_bytes", jNat dense8192Val),
      ("split12_ab1024_bytes", jNat split12Ab1024),
      ("split12_v2_het_bytes", jNat split12V2Het)
    ]),
    ("seven_arch_bundle_dhi14", Json.mkObj [
      ("all_ready_verified", jBool true),
      ("bundle_predicate", jStr bundlePredName.toString),
      ("qwen25_bridge_verified", jBool true),
      ("seven_architectures", jArr (archShortNames.map jStr))
    ])
  ]

/-! ## §8c. Backbone-vs-Vocabulary Allocation & `E ≈ U V^T + S` Ledgers (`Chord.V80.VocabAllocationSparse`, `VAS07`–`VAS10`) -/

private def thmEqBool (env : Environment) (nm : Name) (idx : Nat) : Except String Bool := do
  let (lhs, rhs) ← thmEqSides env nm idx
  let lv ← kBool env lhs
  let rv ← kBool env rhs
  if lv != rv then
    throw s!"theorem `{nm}` conjunct [{idx}] Bool mismatch: lhs={lv} != rhs={rv}"
  return lv

private def thmAddPair (env : Environment) (nm : Name) (idx : Nat) : Except String (Nat × Nat × Nat) := do
  let (terms, total) ← thmAddTerms env nm idx
  match terms with
  | [a, b] => pure (a, b, total)
  | _ => throw s!"theorem `{nm}` conjunct [{idx}] expected 2 addends, got {terms.length}"

private def exportVocabAllocationSparseLedgers (env : Environment) : Except String Json := do
  -- Extract all `VAS09` (`qwen35_0p8b_pareto_ledger`) exact matched-budget & BF16 byte identities
  let v08 := `Chord.V80.VocabAllocationSparse.qwen35_0p8b_pareto_ledger
  let vocab08 ← thmEqNat env v08 0
  let hidden08 ← thmEqNat env v08 1
  if !(← thmEqBool env v08 2) then
    throw "`qwen35_0p8b_pareto_ledger` conjunct [2] expected `tied = true`"
  let dense08 ← thmEqNat env v08 3
  let tiedVoc08 ← thmEqNat env v08 4
  let (core08, voc08Chk, dense08Chk) ← thmAddPair env v08 5
  if !(voc08Chk == tiedVoc08 && dense08Chk == dense08) then
    throw "`qwen35_0p8b_pareto_ledger` conjunct [5] decomposition mismatch"
  let ffnGrp08 ← thmEqNat env v08 6
  let (armACore, armAVoc, matched08) ← thmAddPair env v08 7
  let (armBCore, armBVoc, matchedB) ← thmAddPair env v08 8
  let (armCCore, armCVoc, matchedC) ← thmAddPair env v08 9
  let (armDCore, armDVoc, matchedD) ← thmAddPair env v08 10
  if !(matchedB == matched08 && matchedC == matched08 && matchedD == matched08) then
    throw "`qwen35_0p8b_pareto_ledger` matched-budget totals disagree across arms A–D"
  let csrR384 ← thmEqNat env v08 13
  let csrR640 ← thmEqNat env v08 16
  let hybH32kR256 ← thmEqNat env v08 19
  let hybH64kR512 ← thmEqNat env v08 22

  -- Extract all `VAS10` (`qwen35_4b_pareto_ledger`) exact matched-budget & BF16 byte identities
  let v4 := `Chord.V80.VocabAllocationSparse.qwen35_4b_pareto_ledger
  let vocab4 ← thmEqNat env v4 0
  let hidden4 ← thmEqNat env v4 1
  if !(← thmEqBool env v4 2) then
    throw "`qwen35_4b_pareto_ledger` conjunct [2] expected `tied = true`"
  let dense4 ← thmEqNat env v4 3
  let q4a ← thmEqNat env v4 4
  let iter5Voc4 ← thmEqNat env v4 5
  let tiedVoc4 ← thmEqNat env v4 8
  let (core4, voc4Chk, dense4Chk) ← thmAddPair env v4 9
  if !(voc4Chk == tiedVoc4 && dense4Chk == dense4) then
    throw "`qwen35_4b_pareto_ledger` conjunct [9] decomposition mismatch"
  let ffnGrp4 ← thmEqNat env v4 10
  let (bal4Core, bal4Voc, bal4Tot) ← thmAddPair env v4 11
  let (full4Core, full4VocChk, full4Tot) ← thmAddPair env v4 13
  if full4VocChk != tiedVoc4 then
    throw "`qwen35_4b_pareto_ledger` conjunct [13] full-vocab mismatch"
  let (ltLhs, ltRhs) ← thmLtSides env v4 16
  let ltLhsVal ← kNat env ltLhs
  let ltRhsVal ← kNat env ltRhs
  if !(ltLhsVal == full4Tot && ltRhsVal == q4a && full4Tot < q4a) then
    throw "`qwen35_4b_pareto_ledger` conjunct [16] strict `< q4A` mismatch"
  let csrR1920 ← thmEqNat env v4 19

  -- Extract 7-architecture transitive bundle (`VAS07` `seven` + `VAS04`–`VAS06` + `VAS08` `qwen35_vas_bridge`)
  for reqThm in [
    `Chord.V80.VocabAllocationSparse.inheritReady,
    `Chord.V80.VocabAllocationSparse.bundle_iff,
    `Chord.V80.VocabAllocationSparse.family,
    `Chord.V80.VocabAllocationSparse.seven,
    `Chord.V80.VocabAllocationSparse.qwen35_vas_bridge
  ] do
    match env.find? reqThm with
    | some (.thmInfo _) => pure ()
    | _ => throw s!"missing required Module #46 theorem `{reqThm}`"

  let (sevenNames, bundlePredName) ←
    match env.find? `Chord.V80.VocabAllocationSparse.seven with
    | some (.thmInfo v) =>
      match v.type with
      | .forallE _ _ (.forallE _ memTy concl _) _ =>
        if !memTy.isAppOfArity ``Membership.mem 5 then
          throw s!"unexpected membership hypothesis in `VocabAllocationSparse.seven`: `{memTy}`"
        let archNames ← extractConstList memTy.getAppArgs[3]!
        let predNm ←
          if concl.isApp then
            match concl.getAppFn with
            | .const nm _ => pure nm
            | other => throw s!"unexpected conclusion head in `VocabAllocationSparse.seven`: `{other}`"
          else
            throw s!"unexpected conclusion in `VocabAllocationSparse.seven`: `{concl}`"
        pure (archNames, predNm)
      | other => throw s!"unexpected type for `VocabAllocationSparse.seven`: `{other}`"
    | _ => throw "missing theorem `Chord.V80.VocabAllocationSparse.seven`"

  if sevenNames.length != 7 then
    throw s!"expected 7 architectures in `VocabAllocationSparse.seven`, got {sevenNames.length}"
  let mut archShortNames : List String := []
  for nm in sevenNames do
    let isReady ← kAppBool env `Chord.V80.ParetoHub.ready #[mkConst nm]
    if !isReady then
      throw s!"architecture `{nm}` in `VocabAllocationSparse.seven` is not `ParetoHub.ready`"
    let shortNm := match nm with
      | .str _ s => s
      | other => other.toString
    archShortNames := archShortNames ++ [shortNm]

  -- Cross-check `VAS08` (`qwen35_vas_bridge`) conjuncts against `VAS09` & `VAS10`
  let vb := `Chord.V80.VocabAllocationSparse.qwen35_vas_bridge
  let vbTied08 ← thmEqBool env vb 2
  let vbDense08 ← thmEqNat env vb 3
  let vbMatched08 ← thmEqNat env vb 4
  let vbCsr08 ← thmEqNat env vb 5
  let vbTied4 ← thmEqBool env vb 6
  let vbDense4 ← thmEqNat env vb 7
  let vbQ4a ← thmEqNat env vb 8
  let vbIter5Voc4 ← thmEqNat env vb 9
  let vbBal4 ← thmEqNat env vb 10
  let vbFull4 ← thmEqNat env vb 11
  let vbCsr4 ← thmEqNat env vb 12
  if !(vbTied08 && vbTied4 && vbDense08 == dense08 && vbMatched08 == matched08 &&
       vbCsr08 == csrR640 && vbDense4 == dense4 && vbQ4a == q4a &&
       vbIter5Voc4 == iter5Voc4 && vbBal4 == bal4Tot && vbFull4 == full4Tot &&
       vbCsr4 == csrR1920) then
    throw "`qwen35_vas_bridge` conjuncts disagree with `VAS09`/`VAS10`"

  return Json.mkObj [
    ("qwen35_0p8b_vas09", Json.mkObj [
      ("arm_a_core_params", jNat armACore),
      ("arm_a_vocab_params", jNat armAVoc),
      ("arm_b_core_params", jNat armBCore),
      ("arm_b_vocab_params", jNat armBVoc),
      ("arm_c_core_params", jNat armCCore),
      ("arm_c_vocab_params", jNat armCVoc),
      ("arm_d_core_params", jNat armDCore),
      ("arm_d_vocab_params", jNat armDVoc),
      ("core_params", jNat core08),
      ("dense_total_params", jNat dense08),
      ("ffn_group_params", jNat ffnGrp08),
      ("hidden_size", jNat hidden08),
      ("lrs_csr_r384_bytes", jNat csrR384),
      ("lrs_csr_r640_bytes", jNat csrR640),
      ("lrs_hybrid_h32k_r256_bytes", jNat hybH32kR256),
      ("lrs_hybrid_h64k_r512_bytes", jNat hybH64kR512),
      ("matched_budget_total_params", jNat matched08),
      ("tied_vocab_params", jNat tiedVoc08),
      ("vocab_size", jNat vocab08)
    ]),
    ("qwen35_4b_vas10", Json.mkObj [
      ("balanced_core_params", jNat bal4Core),
      ("balanced_total_params", jNat bal4Tot),
      ("balanced_vocab_params", jNat bal4Voc),
      ("core_params", jNat core4),
      ("dense_total_params", jNat dense4),
      ("ffn_group_params", jNat ffnGrp4),
      ("full_vocab_core_params", jNat full4Core),
      ("full_vocab_total_params", jNat full4Tot),
      ("hidden_size", jNat hidden4),
      ("iter5_four_tier_vocab_params", jNat iter5Voc4),
      ("iter5_q4a_total_params", jNat q4a),
      ("lrs_csr_r1920_bytes", jNat csrR1920),
      ("tied_vocab_params", jNat tiedVoc4),
      ("vocab_size", jNat vocab4)
    ]),
    ("seven_arch_bundle_vas07", Json.mkObj [
      ("all_ready_verified", jBool true),
      ("bundle_predicate", jStr bundlePredName.toString),
      ("qwen35_bridge_verified", jBool true),
      ("seven_architectures", jArr (archShortNames.map jStr))
    ])
  ]

/-! ## §8d. Derived Resource Ledger & Executable Hub Ledgers (`Chord.V80.ExecutableHub`, `DL01`–`DL12`, `EX01`–`EX12`) -/

private partial def stripForalls (e : Expr) : Expr :=
  match e with
  | .forallE _ _ b _ => stripForalls b
  | other => other

private partial def collectLetsAndBody (e : Expr) : List (Name × Expr) × Expr :=
  match e with
  | .letE nm _ v b _ =>
    let (rest, body) := collectLetsAndBody (b.instantiate1 v)
    ((nm, v) :: rest, body)
  | other => ([], other)

private partial def extractSignedRat (e : Expr) : Except String (Int × Nat) := do
  if e.isAppOfArity ``OfNat.ofNat 3 then
    match e.getAppArgs[1]! with
    | .lit (.natVal n) => .ok (Int.ofNat n, 1)
    | other => .error s!"expected nat literal inside OfNat.ofNat, got `{other}`"
  else if e.isAppOfArity ``Neg.neg 3 then
    let (num, den) ← extractSignedRat e.getAppArgs[2]!
    .ok (-num, den)
  else if e.isAppOfArity ``HDiv.hDiv 6 then
    let a := e.getAppArgs
    let (n1, d1) ← extractSignedRat a[4]!
    let (n2, d2) ← extractSignedRat a[5]!
    if n2 ≤ 0 || d1 != 1 || d2 != 1 then
      .error s!"expected simple fraction p/q with q > 0, got `{e}`"
    else
      .ok (n1, n2.toNat)
  else
    .error s!"expected real rational literal, got `{e}`"

private def eqRhsRat (cs : Array Expr) (nm : Name) (idx : Nat) : Except String (Int × Nat) := do
  let c ← getConj cs nm idx
  if c.isAppOfArity ``Eq 3 then
    extractSignedRat c.getAppArgs[2]!
  else
    .error s!"theorem `{nm}` conjunct [{idx}] is not an `Eq`: `{c}`"

private def extractDerivedLedgerJson (env : Environment) (ledgerExpr : Expr) : Except String Json := do
  let f (fld : Name) : Except String Nat := kNat env (mkApp (mkConst fld) ledgerExpr)
  return Json.mkObj [
    ("active_weight_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.activeWeightBytes)),
    ("backbone_params", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.backboneParams)),
    ("decode_kv_read_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.decodeKVReadBytes)),
    ("decode_ops", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.decodeOps)),
    ("decode_traffic_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.decodeTrafficBytes)),
    ("external_table_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.externalTableBytes)),
    ("inference_mem_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.inferenceMemBytes)),
    ("kv_cache_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.kvCacheBytes)),
    ("lexicon_params", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.lexiconParams)),
    ("optimizer_state_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.optimizerStateBytes)),
    ("pinned_ram_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.pinnedRamBytes)),
    ("prefill_ops", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.prefillOps)),
    ("recurrent_state_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.recurrentStateBytes)),
    ("resident_table_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.residentTableBytes)),
    ("resident_weight_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.residentWeightBytes)),
    ("roofline_ns", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.rooflineNs)),
    ("train_mem_bytes", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.trainMemBytes)),
    ("trainable_params", jNat (← f `Chord.V80.ExecutableHub.DerivedResourceLedger.trainableParams))
  ]

private def mkPolicyExpr (w st kv m t kvDim g gp bc : Nat) (off adam draft : Bool)
    (mem lat : Nat) (klExpr : Expr) : Expr :=
  let b (x : Bool) : Expr := mkConst (if x then ``Bool.true else ``Bool.false)
  mkAppN (mkConst `Chord.V80.ExecutableHub.DeploymentPolicy.mk) #[
    litNat w, litNat st, litNat kv, litNat m, litNat t, litNat kvDim, litNat g,
    litNat gp, litNat bc, b off, b adam, b draft, litNat mem, litNat lat, klExpr
  ]

private def exportDerivedLedgerAndExecutableHubLedgers (env : Environment) : Except String Json := do
  -- 1. Extract all 7 rows of `DL01` directly from the kernel theorem type
  let dl01 := `Chord.V80.ExecutableHub.DL01
  let (dl01Lhs, dl01Rhs) ← thmEqSides env dl01 0
  let lhsRows ← kList env (kList env (kNat env)) dl01Lhs
  let rhsRows ← kList env (kList env (kNat env)) dl01Rhs
  if lhsRows != rhsRows then
    throw "`DL01` LHS and RHS matrices disagree"
  let specOrder : List String := [
    "v80ParetoHubCanonical",
    "ablateDenseAttn",
    "ablateDenseFFN",
    "ablateAdamW",
    "ablateRank1",
    "ablateNoRetrieval",
    "ablateTiedVocab"
  ]
  if lhsRows.length != specOrder.length then
    throw s!"`DL01` row count mismatch: expected {specOrder.length}, got {lhsRows.length}"
  let mut dl01Entries : List (String × Json) := []
  let mut canonLex : Nat := 0
  let mut canonCore : Nat := 0
  let mut ffnCore : Nat := 0
  let mut canonNt : Nat := 0
  for (sname, row) in specOrder.zip lhsRows do
    match row with
    | [lex, core, projBase, ntVal, fullR, treeB, fixOps] =>
      if sname == "v80ParetoHubCanonical" then
        canonLex := lex
        canonCore := core
        canonNt := ntVal
      if sname == "ablateDenseFFN" then
        ffnCore := core
      dl01Entries := dl01Entries ++ [(sname, Json.mkObj [
        ("core_params", jNat core),
        ("fixed_ops", jNat fixOps),
        ("full_reads", jNat fullR),
        ("lexicon_params", jNat lex),
        ("nt", jNat ntVal),
        ("projection_base", jNat projBase),
        ("tree_banks", jNat treeB)
      ])]
    | _ => throw s!"`DL01` row `{sname}` expected 7 columns, got {row.length}"

  -- Cross-check `DL06` FFN parameter delta directly against `DL06` conjunct [2]
  let dl06Delta := canonCore - ffnCore
  match env.find? `Chord.V80.ExecutableHub.DL06 with
  | some (.thmInfo v) =>
    let (_, body) := collectLetsAndBody (stripForalls v.type)
    let cs := (collectConj body).toArray
    let c2 ← getConj cs `Chord.V80.ExecutableHub.DL06 2
    if !c2.isAppOfArity ``Eq 3 then
      throw "`DL06` conjunct [2] is not `Eq`"
    let lhs2 := c2.getAppArgs[1]!
    if !lhs2.isAppOfArity ``HAdd.hAdd 6 then
      throw s!"`DL06` conjunct [2] LHS is not `HAdd.hAdd`: `{lhs2}`"
    let deltaVal ← kNat env lhs2.getAppArgs[5]!
    if deltaVal != dl06Delta then
      throw s!"`DL06` FFN delta {deltaVal} != DL01 diff {dl06Delta}"
  | _ => throw "missing theorem `Chord.V80.ExecutableHub.DL06`"

  -- 2. Extract `isoLedger` (`reinvested` 0-byte iso-storage witness) & `DL08` (`invest C 960`)
  let iso := `Chord.V80.ExecutableHub.isoLedger
  let reinvReady ← thmEqBool env iso 0
  if !reinvReady then
    throw "`isoLedger` conjunct [0] expected `ready reinvested = true`"
  let (isoCoreLhs, isoCoreRhs) ← thmEqSides env iso 1
  let reinvCore ← kNat env isoCoreLhs
  let isoCoreTerms ← extractAddTerms env isoCoreRhs
  let coreGain ←
    match isoCoreTerms with
    | [cBase, cGain] =>
      if cBase != canonCore || cBase + cGain != reinvCore then
        throw "`isoLedger` conjunct [1] core reinvestment mismatch"
      pure cGain
    | _ => throw "`isoLedger` conjunct [1] expected 2 addends"
  let (isoLexLhs, isoLexRhs) ← thmEqSides env iso 2
  let reinvLex ← kNat env isoLexLhs
  let isoLexTerms ← extractAddTerms env isoLexRhs
  let lexGain ←
    match isoLexTerms with
    | [lBase, lGain] =>
      if lBase != canonLex || lBase + lGain != reinvLex then
        throw "`isoLedger` conjunct [2] lexicon reinvestment mismatch"
      pure lGain
    | _ => throw "`isoLedger` conjunct [2] expected 2 addends"
  let (gCoreChk, gLexChk, lexTotChk) ← thmAddPair env iso 3
  if !(gCoreChk == coreGain && gLexChk == lexGain && lexTotChk == canonLex) then
    throw "`isoLedger` conjunct [3] 0-byte conservation mismatch"
  let reinvNt ← thmEqNat env iso 4
  if reinvNt != canonNt then
    throw s!"`isoLedger` conjunct [4] nt mismatch: {reinvNt} != {canonNt}"
  let reinvTied ← kBool env (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.tied)
    (mkConst `Chord.V80.ExecutableHub.reinvested))
  let reinvTails ← kList env (kPair env (kNat env) (kNat env))
    (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.tails) (mkConst `Chord.V80.ExecutableHub.reinvested))
  let investC960 := mkAppN (mkConst `Chord.V80.ExecutableHub.invest)
    #[mkConst `Chord.V80.ExecutableHub.C, litNat 960]
  let investC960Ready ← kAppBool env `Chord.V80.ParetoHub.ready #[investC960]
  if !investC960Ready then
    throw "`invest C 960` is not `ParetoHub.ready`"
  let investC960Lex ← kAppNat env `Chord.V80.ExecutableHub.lexiconParams #[investC960]

  -- 3. Extract 5-tier `ConstraintProvenance` lattice (`strengthLoss`), `tinySpec`, `EX12`, & `partialCancellation`
  let provProved ← kAppNat env `Chord.V80.ExecutableHub.strengthLoss
    #[mkConst `Chord.V80.ExecutableHub.ConstraintProvenance.proved]
  let provMeas ← kAppNat env `Chord.V80.ExecutableHub.strengthLoss
    #[mkConst `Chord.V80.ExecutableHub.ConstraintProvenance.measured_hw]
  let provSamp ← kAppNat env `Chord.V80.ExecutableHub.strengthLoss
    #[mkConst `Chord.V80.ExecutableHub.ConstraintProvenance.sampled_eval]
  let provAnal ← kAppNat env `Chord.V80.ExecutableHub.strengthLoss
    #[mkConst `Chord.V80.ExecutableHub.ConstraintProvenance.analytical_estimate]
  let provUnav ← kAppNat env `Chord.V80.ExecutableHub.strengthLoss
    #[mkConst `Chord.V80.ExecutableHub.ConstraintProvenance.unavailable]

  let tinyC := mkConst `Chord.V80.ExecutableHub.tinySpec
  let tinyReady ← kAppBool env `Chord.V80.ParetoHub.ready #[tinyC]
  let tinyD ← kNat env (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.d) tinyC)
  let tinyV ← kNat env (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.vocab) tinyC)
  let tinyB ← kNat env (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.banks) tinyC)
  let tinyDraft ← kNat env (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.draft) tinyC)
  let tinyOps ← kList env (fun _ => pure ()) (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.ops) tinyC)
  let tinyOpsLen := tinyOps.length

  -- Extract `EX12` complete negative-covariance cancellation constants from kernel theorem type
  let (ex12ANum, ex12ADen, ex12BNeg, ex12VarA, ex12VarB, ex12CovNeg, ex12JointKl) ←
    match env.find? `Chord.V80.ExecutableHub.EX12 with
    | some (.thmInfo v) =>
      let (lets, body) := collectLetsAndBody (stripForalls v.type)
      let vExpr ← match lets.find? fun p => p.1 == `V with
        | some (_, e) => pure e
        | none => throw "missing `let V` in `EX12`"
      if !vExpr.isAppOfArity `Chord.V80.ExecutableHub.tiny 2 then
        throw s!"unexpected `let V` in `EX12`: `{vExpr}`"
      let (aN, aD) ← extractSignedRat vExpr.getAppArgs[0]!
      let (bN, bD) ← extractSignedRat vExpr.getAppArgs[1]!
      if aN ≤ 0 || bN ≥ 0 || bD != 1 then
        throw s!"unexpected `EX12` parameters: a={aN}/{aD}, b={bN}/{bD}"
      let cs := (collectConj body).toArray
      let (vaN, vaD) ← eqRhsRat cs `Chord.V80.ExecutableHub.EX12 5
      let (vbN, vbD) ← eqRhsRat cs `Chord.V80.ExecutableHub.EX12 6
      let (cvN, cvD) ← eqRhsRat cs `Chord.V80.ExecutableHub.EX12 7
      let (klN, klD) ← eqRhsRat cs `Chord.V80.ExecutableHub.EX12 10
      if vaN ≤ 0 || vaD != 1 || vbN ≤ 0 || vbD != 1 || cvN ≥ 0 || cvD != 1 || klN < 0 || klD != 1 then
        throw s!"unexpected `EX12` rational witnesses"
      pure (aN.toNat, aD, (-bN).toNat, vaN.toNat, vbN.toNat, (-cvN).toNat, klN.toNat)
    | _ => throw "missing theorem `Chord.V80.ExecutableHub.EX12`"

  -- Extract `partialCancellation` constants from kernel theorem type
  let (pcANum, pcADen, pcBNegNum, pcBNegDen, pcVarA, pcVarBNum, pcVarBDen,
       pcCovNegNum, pcCovNegDen, pcVarJNum, pcVarJDen) ←
    match env.find? `Chord.V80.ExecutableHub.partialCancellation with
    | some (.thmInfo v) =>
      let (lets, body) := collectLetsAndBody (stripForalls v.type)
      let qExpr ← match lets.find? fun p => p.1 == `q with
        | some (_, e) => pure e
        | none => throw "missing `let q` in `partialCancellation`"
      if !qExpr.isAppOfArity `Chord.V80.ExecutableHub.tinyLogits 2 then
        throw s!"unexpected `let q` in `partialCancellation`: `{qExpr}`"
      let (aN, aD) ← extractSignedRat qExpr.getAppArgs[0]!
      let (bN, bD) ← extractSignedRat qExpr.getAppArgs[1]!
      if aN ≤ 0 || bN ≥ 0 then
        throw s!"unexpected `partialCancellation` parameters"
      let cs := (collectConj body).toArray
      let (vaN, vaD) ← eqRhsRat cs `Chord.V80.ExecutableHub.partialCancellation 1
      let (vbN, vbD) ← eqRhsRat cs `Chord.V80.ExecutableHub.partialCancellation 2
      let (cvN, cvD) ← eqRhsRat cs `Chord.V80.ExecutableHub.partialCancellation 3
      let (vjN, vjD) ← eqRhsRat cs `Chord.V80.ExecutableHub.partialCancellation 4
      if vaN ≤ 0 || vaD != 1 || vbN ≤ 0 || cvN ≥ 0 || vjN ≤ 0 then
        throw s!"unexpected `partialCancellation` rational witnesses"
      pure (aN.toNat, aD, (-bN).toNat, bD, vaN.toNat, vbN.toNat, vbD,
            (-cvN).toNat, cvD, vjN.toNat, vjD)
    | _ => throw "missing theorem `Chord.V80.ExecutableHub.partialCancellation`"

  -- 4. Kernel-evaluated `deriveLedger` reference tables for bit-exact Python parity (7-arch probes + multi-token closures)
  let famNames ←
    match env.find? `Chord.V80.DenseAttentionBridge.family with
    | some (.defnInfo v) => extractConstList v.value
    | _ => throw "missing definition `Chord.V80.DenseAttentionBridge.family`"
  let probeHw := mkConst `Chord.V80.DenseAttentionBridge.probeHardware
  let deriveFn := mkConst `Chord.V80.ExecutableHub.deriveLedger
  let mut probeMainEntries : List (String × Json) := []
  let mut probeMtpEntries : List (String × Json) := []
  for nm in famNames do
    let shortNm := match nm with | .str _ s => s | other => other.toString
    let hExpr := mkConst nm
    let pMain := mkApp (mkConst `Chord.V80.DenseAttentionBridge.probePolicy) hExpr
    let pMtp := mkApp (mkConst `Chord.V80.DenseAttentionBridge.mtpProbePolicy) hExpr
    probeMainEntries := probeMainEntries ++
      [(shortNm, ← extractDerivedLedgerJson env (mkAppN deriveFn #[hExpr, pMain, probeHw]))]
    probeMtpEntries := probeMtpEntries ++
      [(shortNm, ← extractDerivedLedgerJson env (mkAppN deriveFn #[hExpr, pMtp, probeHw]))]

  let klExpr := mkApp (mkConst `Chord.V80.ExecutableHub.DeploymentPolicy.klCeiling)
    (mkApp (mkConst `Chord.V80.DenseAttentionBridge.probePolicy) (mkConst `Chord.V80.ExecutableHub.C))
  let polT324M2 := mkPolicyExpr 2 2 2 2 324 1024 10 24576 24 false true true 24000000000 1000000000 klExpr
  let refT324M2 ← extractDerivedLedgerJson env
    (mkAppN deriveFn #[mkConst `Chord.V80.ExecutableHub.C, polT324M2, probeHw])

  -- Verify ALL 59 public theorems and aliases of Module #47 exist in compiled kernel environment
  for reqThm in [
    `Chord.V80.ExecutableHub.DL01,
    `Chord.V80.ExecutableHub.DL02,
    `Chord.V80.ExecutableHub.DL03,
    `Chord.V80.ExecutableHub.DL04,
    `Chord.V80.ExecutableHub.DL05,
    `Chord.V80.ExecutableHub.DL06,
    `Chord.V80.ExecutableHub.DL07,
    `Chord.V80.ExecutableHub.DL08,
    `Chord.V80.ExecutableHub.isoLedger,
    `Chord.V80.ExecutableHub.exactReinvestment,
    `Chord.V80.ExecutableHub.derivedCanonicalAblationPareto,
    `Chord.V80.ExecutableHub.derivedCanonicalPositivePrice,
    `Chord.V80.ExecutableHub.supported,
    `Chord.V80.ExecutableHub.DL09,
    `Chord.V80.ExecutableHub.DL10,
    `Chord.V80.ExecutableHub.EX01,
    `Chord.V80.ExecutableHub.EX02,
    `Chord.V80.ExecutableHub.rankByScore_props,
    `Chord.V80.ExecutableHub.EX03,
    `Chord.V80.ExecutableHub.tiedHeadEqEmbed,
    `Chord.V80.ExecutableHub.HubModel.banksUsed,
    `Chord.V80.ExecutableHub.evalRailsFrom_embed,
    `Chord.V80.ExecutableHub.draftNormalized,
    `Chord.V80.ExecutableHub.normalized,
    `Chord.V80.ExecutableHub.EX04,
    `Chord.V80.ExecutableHub.EX05,
    `Chord.V80.ExecutableHub.EX06,
    `Chord.V80.ExecutableHub.EX07,
    `Chord.V80.ExecutableHub.EX08,
    `Chord.V80.ExecutableHub.EX09,
    `Chord.V80.ExecutableHub.EX10,
    `Chord.V80.ExecutableHub.EX11,
    `Chord.V80.ExecutableHub.tinyFormula,
    `Chord.V80.ExecutableHub.tinySources,
    `Chord.V80.ExecutableHub.EX12,
    `Chord.V80.ExecutableHub.partialCancellation,
    `Chord.V80.ExecutableHub.tinyCompileFamily,
    `Chord.V80.ExecutableHub.propagatedGramCancellation,
    `Chord.V80.ExecutableHub.strengthLoss_worst,
    `Chord.V80.ExecutableHub.QualityEvidence.loss_le_certifiedValue,
    `Chord.V80.ExecutableHub.DL11,
    `Chord.V80.ExecutableHub.DL12,
    `Chord.V80.ExecutableHub.workloadMismatchRejected,
    `Chord.V80.ExecutableHub.fixedLengthSubstitutionBlocked,
    `Chord.V80.ExecutableHub.timingEvidenceSoundness,
    `Chord.V80.ExecutableHub.crossStudentMeasurementRejected,
    `Chord.V80.ExecutableHub.dimensions,
    `Chord.V80.ExecutableHub.readyRealizable,
    `Chord.V80.ExecutableHub.reinvestmentRealizable,
    `Chord.V80.ExecutableHub.seedDeltaWrite,
    `Chord.V80.ExecutableHub.injectionCode,
    `Chord.V80.ExecutableHub.canonicalStageMono,
    `Chord.V80.ExecutableHub.canonicalPosTrace,
    `Chord.V80.ExecutableHub.sharedBankCollision,
    `Chord.V80.ExecutableHub.tableInjection,
    `Chord.V80.ExecutableHub.canonicalModel_nontrivial,
    `Chord.V80.ExecutableHub.multipleRails,
    `Chord.V80.ExecutableHub.canonicalRow,
    `Chord.V80.ExecutableHub.sharedCache
  ] do
    match env.find? reqThm with
    | some (.thmInfo _) => pure ()
    | _ => throw s!"missing required Module #47 theorem `{reqThm}`"

  return Json.mkObj [
    ("derived_ledger_kernel_reference", Json.mkObj [
      ("canonical_t324_m2_resident_draft", refT324M2),
      ("probe_main_seven_arch", Json.mkObj probeMainEntries),
      ("probe_mtp_seven_arch", Json.mkObj probeMtpEntries)
    ]),
    ("dl01_seven_spec_ledgers", Json.mkObj dl01Entries),
    ("executable_hub_witnesses", Json.mkObj [
      ("all_59_theorems_verified", jBool true),
      ("core_theorems_verified", jBool true),
      ("ex12_complete_cancellation", Json.mkObj [
        ("a_den", jNat ex12ADen),
        ("a_num", jNat ex12ANum),
        ("b_neg", jNat ex12BNeg),
        ("cov_neg", jNat ex12CovNeg),
        ("joint_kl", jNat ex12JointKl),
        ("var_a", jNat ex12VarA),
        ("var_b", jNat ex12VarB)
      ]),
      ("partial_cancellation", Json.mkObj [
        ("a_den", jNat pcADen),
        ("a_num", jNat pcANum),
        ("b_neg_den", jNat pcBNegDen),
        ("b_neg_num", jNat pcBNegNum),
        ("cov_neg_den", jNat pcCovNegDen),
        ("cov_neg_num", jNat pcCovNegNum),
        ("var_a", jNat pcVarA),
        ("var_b_den", jNat pcVarBDen),
        ("var_b_num", jNat pcVarBNum),
        ("var_joint_den", jNat pcVarJDen),
        ("var_joint_num", jNat pcVarJNum)
      ]),
      ("provenance_strength_loss", Json.mkObj [
        ("analytical_estimate", jNat provAnal),
        ("measured_hw", jNat provMeas),
        ("proved", jNat provProved),
        ("sampled_eval", jNat provSamp),
        ("unavailable", jNat provUnav)
      ]),
      ("tiny_spec", Json.mkObj [
        ("banks", jNat tinyB),
        ("d", jNat tinyD),
        ("draft", jNat tinyDraft),
        ("ops_length", jNat tinyOpsLen),
        ("ready", jBool tinyReady),
        ("vocab", jNat tinyV)
      ])
    ]),
    ("iso_storage_reinvestment", Json.mkObj [
      ("canonical_lexicon_params", jNat canonLex),
      ("core_param_gain", jNat coreGain),
      ("dense_ffn_param_delta_dl06", jNat dl06Delta),
      ("invest_c_960_lexicon_params", jNat investC960Lex),
      ("invest_c_960_ready", jBool investC960Ready),
      ("lexicon_param_gain", jNat lexGain),
      ("reinvested_core_params", jNat reinvCore),
      ("reinvested_lexicon_params", jNat reinvLex),
      ("reinvested_nt", jNat reinvNt),
      ("reinvested_ready", jBool reinvReady),
      ("reinvested_tails", jArr (reinvTails.map fun (a, b) => jNatList [a, b])),
      ("reinvested_tied", jBool reinvTied)
    ])
  ]

/-! ## §8e. Dense Softmax Attention Anatomy & Positive Minimax Dyadic Bridge (`Chord.V80.DenseAttentionBridge`) -/

private partial def stripExistsAndMem (e : Expr) : Expr :=
  if e.isAppOfArity ``Exists 2 then
    match e.getAppArgs[1]! with
    | .lam _ _ b _ => stripExistsAndMem b
    | other => other
  else if e.isAppOfArity ``And 2 then
    stripExistsAndMem e.getAppArgs[1]!
  else e

private def extractDivDenomNat (e : Expr) (ctx : String) : Except String Nat := do
  if e.isAppOfArity ``HDiv.hDiv 6 then
    let (n, d) ← extractSignedRat e.getAppArgs[5]!
    if n ≤ 0 || d != 1 then
      throw s!"{ctx}: expected positive integer denominator, got {n}/{d}"
    return n.toNat
  else
    throw s!"{ctx}: expected `HDiv.hDiv`, got `{e}`"

private def extractMulLeftNat (e : Expr) (ctx : String) : Except String Nat := do
  if e.isAppOfArity ``HMul.hMul 6 then
    let (n, d) ← extractSignedRat e.getAppArgs[4]!
    if n ≤ 0 || d != 1 then
      throw s!"{ctx}: expected positive integer left factor, got {n}/{d}"
    return n.toNat
  else
    throw s!"{ctx}: expected `HMul.hMul`, got `{e}`"

private def exportDenseAttentionBridgeLedgers (env : Environment) : Except String Json := do
  -- 1. Extract the 7-architecture `family` list & `accounting` `(nt, banks)` table directly from the kernel
  let famNames ←
    match env.find? `Chord.V80.DenseAttentionBridge.family with
    | some (.defnInfo v) => extractConstList v.value
    | _ => throw "missing definition `Chord.V80.DenseAttentionBridge.family`"
  if famNames.length != 7 then
    throw s!"expected 7 architectures in `DenseAttentionBridge.family`, got {famNames.length}"

  let acc := `Chord.V80.DenseAttentionBridge.accounting
  let (accLhs, accRhs) ← thmEqSides env acc 0
  let lhsPairs ← kList env (kPair env (kNat env) (kNat env)) accLhs
  let rhsPairs ← kList env (kPair env (kNat env) (kNat env)) accRhs
  if lhsPairs != rhsPairs || lhsPairs.length != famNames.length then
    throw "`DenseAttentionBridge.accounting` conjunct [0] mismatch"
  let allReadyVerified ← thmEqBool env acc 1
  if !allReadyVerified then
    throw "`DenseAttentionBridge.accounting` conjunct [1] expected `family.all ready = true`"

  -- Extract `familyAxes` 7x8 axiom-free structural axis table directly from the kernel
  let famAx := `Chord.V80.DenseAttentionBridge.familyAxes
  let (axLhs, axRhs) ← thmEqSides env famAx 0
  let axLhsRows ← kList env (kList env (kNat env)) axLhs
  let axRhsRows ← kList env (kList env (kNat env)) axRhs
  if axLhsRows != axRhsRows || axLhsRows.length != famNames.length then
    throw "`DenseAttentionBridge.familyAxes` matrix mismatch"

  let mut archEntries : List (String × Json) := []
  let mut axesEntries : List (String × Json) := []
  let mut archShortNames : List String := []
  for ((nm, (ntVal, banksVal)), axRow) in (famNames.zip lhsPairs).zip axLhsRows do
    let isReady ← kAppBool env `Chord.V80.ParetoHub.ready #[mkConst nm]
    if !isReady then
      throw s!"architecture `{nm}` in `DenseAttentionBridge.family` is not `ParetoHub.ready`"
    let dVal ← kNat env (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.d) (mkConst nm))
    let nbVal ← kAppNat env `Chord.V80.DenseAttentionBridge.nodeBytes #[litNat dVal]
    let shortNm := match nm with
      | .str _ s => s
      | other => other.toString
    archShortNames := archShortNames ++ [shortNm]
    archEntries := archEntries ++ [(shortNm, Json.mkObj [
      ("banks", jNat banksVal),
      ("d", jNat dVal),
      ("node_bytes_d", jNat nbVal),
      ("nt", jNat ntVal)
    ])]
    match axRow with
    | [railsV, ntAx, banksAx, tblCnt, tiedFlag, headV, tailTiers, draftV] =>
      if ntAx != ntVal || banksAx != banksVal then
        throw s!"`familyAxes` vs `accounting` mismatch on `{shortNm}`"
      axesEntries := axesEntries ++ [(shortNm, Json.mkObj [
        ("banks", jNat banksAx),
        ("draft", jNat draftV),
        ("head", jNat headV),
        ("nt", jNat ntAx),
        ("rails", jNat railsV),
        ("tables_count", jNat tblCnt),
        ("tail_tiers", jNat tailTiers),
        ("tied_flag", jNat tiedFlag)
      ])]
    | _ => throw s!"`familyAxes` row `{shortNm}` expected 8 columns, got {axRow.length}"

  -- Extract `nodeBytes d = 4 * (d*d + 5*d + 2)` at canonical head & toy dims directly from kernel
  let nb0 ← kAppNat env `Chord.V80.DenseAttentionBridge.nodeBytes #[litNat 0]
  let nb1 ← kAppNat env `Chord.V80.DenseAttentionBridge.nodeBytes #[litNat 1]
  let nb64 ← kAppNat env `Chord.V80.DenseAttentionBridge.nodeBytes #[litNat 64]
  let nb128 ← kAppNat env `Chord.V80.DenseAttentionBridge.nodeBytes #[litNat 128]
  let nb256 ← kAppNat env `Chord.V80.DenseAttentionBridge.nodeBytes #[litNat 256]

  -- 2. Extract exact analytic constants from kernel theorem types (`rankFloor`, `gapBound`, `fit`, `certify`, `wake`)
  let (rankFloorNum, rankFloorDen) ←
    match env.find? `Chord.V80.DenseAttentionBridge.rankFloor with
    | some (.thmInfo v) =>
      let core := stripExistsAndMem (stripForalls v.type)
      if !core.isAppOfArity ``LE.le 4 then
        throw s!"unexpected `rankFloor` core: `{core}`"
      let (num, den) ← extractSignedRat core.getAppArgs[2]!
      if num ≤ 0 then
        throw s!"expected positive `rankFloor` bound, got {num}/{den}"
      pure (num.toNat, den)
    | _ => throw "missing theorem `Chord.V80.DenseAttentionBridge.rankFloor`"

  let gapBoundDenom ←
    match env.find? `Chord.V80.DenseAttentionBridge.gapBound with
    | some (.thmInfo v) =>
      let core := stripForalls v.type
      if !core.isAppOfArity ``LE.le 4 then
        throw s!"unexpected `gapBound` core: `{core}`"
      extractDivDenomNat core.getAppArgs[3]! "gapBound"
    | _ => throw "missing theorem `Chord.V80.DenseAttentionBridge.gapBound`"

  let (minimaxHalfDenom, fitQuadDenom) ←
    match env.find? `Chord.V80.DenseAttentionBridge.fit with
    | some (.thmInfo v) =>
      let cs := (collectConj (stripForalls v.type)).toArray
      let c1 ← getConj cs `Chord.V80.DenseAttentionBridge.fit 1
      if !c1.isAppOfArity ``LE.le 4 then
        throw s!"unexpected `fit` conjunct [1]: `{c1}`"
      let lhsDen ← extractDivDenomNat c1.getAppArgs[2]! "fit.lhs"
      let rhsDen ← extractDivDenomNat c1.getAppArgs[3]! "fit.rhs"
      pure (lhsDen, rhsDen)
    | _ => throw "missing theorem `Chord.V80.DenseAttentionBridge.fit`"

  let certifyKlGapScale ←
    match env.find? `Chord.V80.DenseAttentionBridge.certify with
    | some (.thmInfo v) =>
      let (_, body) := collectLetsAndBody (stripForalls v.type)
      let cs := (collectConj body).toArray
      let c2 ← getConj cs `Chord.V80.DenseAttentionBridge.certify 2
      if !c2.isAppOfArity ``LE.le 4 then
        throw s!"unexpected `certify` conjunct [2]: `{c2}`"
      let rhs := c2.getAppArgs[3]!
      if !rhs.isAppOfArity `Chord.V80.DenseAttentionBridge.gap 1 then
        throw s!"unexpected `certify` conjunct [2] RHS: `{rhs}`"
      extractMulLeftNat rhs.getAppArgs[0]! "certify.kl_gap_scale"
    | _ => throw "missing theorem `Chord.V80.DenseAttentionBridge.certify`"

  let scaleSq := certifyKlGapScale * certifyKlGapScale
  if scaleSq == 0 || gapBoundDenom % scaleSq != 0 then
    throw s!"inconsistent `gapBound` ({gapBoundDenom}) vs `certify` scale ({certifyKlGapScale})"
  let certifyKlQuadDenom := gapBoundDenom / scaleSq

  let wakeTopKCap ←
    match env.find? `Chord.V80.DenseAttentionBridge.wake with
    | some (.thmInfo v) =>
      let core := stripExistsAndMem (stripForalls v.type)
      if !core.isAppOfArity ``LE.le 4 then
        throw s!"unexpected `wake` core: `{core}`"
      extractMulLeftNat core.getAppArgs[3]! "wake.top_k_cap"
    | _ => throw "missing theorem `Chord.V80.DenseAttentionBridge.wake`"

  -- 3. Verify ALL 81 public theorems of Module #48 exist in compiled kernel environment
  for reqThm in [
    `Chord.V80.DenseAttentionBridge.partition,
    `Chord.V80.DenseAttentionBridge.coupled,
    `Chord.V80.DenseAttentionBridge.reversal,
    `Chord.V80.DenseAttentionBridge.terminalSign,
    `Chord.V80.DenseAttentionBridge.tiltRead,
    `Chord.V80.DenseAttentionBridge.rankFloor,
    `Chord.V80.DenseAttentionBridge.twins,
    `Chord.V80.DenseAttentionBridge.firing,
    `Chord.V80.DenseAttentionBridge.wake,
    `Chord.V80.DenseAttentionBridge.decoys,
    `Chord.V80.DenseAttentionBridge.nearTies,
    `Chord.V80.DenseAttentionBridge.cosine,
    `Chord.V80.DenseAttentionBridge.gapBound,
    `Chord.V80.DenseAttentionBridge.minimax,
    `Chord.V80.DenseAttentionBridge.fit,
    `Chord.V80.DenseAttentionBridge.momentEq,
    `Chord.V80.DenseAttentionBridge.route,
    `Chord.V80.DenseAttentionBridge.twoHop,
    `Chord.V80.DenseAttentionBridge.envelope,
    `Chord.V80.DenseAttentionBridge.geometric,
    `Chord.V80.DenseAttentionBridge.certify,
    `Chord.V80.DenseAttentionBridge.alignedExact,
    `Chord.V80.DenseAttentionBridge.pool,
    `Chord.V80.DenseAttentionBridge.packetMean,
    `Chord.V80.DenseAttentionBridge.execute,
    `Chord.V80.DenseAttentionBridge.blowup,
    `Chord.V80.DenseAttentionBridge.reject,
    `Chord.V80.DenseAttentionBridge.transport,
    `Chord.V80.DenseAttentionBridge.accounting,
    `Chord.V80.DenseAttentionBridge.sevenBridge,
    `Chord.V80.DenseAttentionBridge.exchangePositive,
    `Chord.V80.DenseAttentionBridge.traceBounds,
    `Chord.V80.DenseAttentionBridge.sevenExecutableBridge,
    `Chord.V80.DenseAttentionBridge.threeExecutions,
    `Chord.V80.DenseAttentionBridge.familyAxes,
    `Chord.V80.DenseAttentionBridge.draftDistinctAndNormalized,
    `Chord.V80.DenseAttentionBridge.draftRailAccounting,
    `Chord.V80.DenseAttentionBridge.draftCounterexampleRejected,
    `Chord.V80.DenseAttentionBridge.tableProjCounterexampleRejected,
    `Chord.V80.DenseAttentionBridge.expertSingleUnchargedBlocked,
    `Chord.V80.DenseAttentionBridge.memoryHashZeroParam,
    `Chord.V80.DenseAttentionBridge.batchedMoEActiveCounterexampleRejected,
    `Chord.V80.DenseAttentionBridge.draftOverlapBridge,
    `Chord.V80.DenseAttentionBridge.activeTrafficAndOpAccounting,
    `Chord.V80.DenseAttentionBridge.meanCell_union_disjoint,
    `Chord.V80.DenseAttentionBridge.cachedCoarse_eq_coarse,
    `Chord.V80.DenseAttentionBridge.firstNine_Ico,
    `Chord.V80.DenseAttentionBridge.stepTree_valid,
    `Chord.V80.DenseAttentionBridge.runTree_valid,
    `Chord.V80.DenseAttentionBridge.queryEntries_length,
    `Chord.V80.DenseAttentionBridge.queryTree_eq_coarse,
    `Chord.V80.DenseAttentionBridge.exactReadFast_eq_exactRead,
    `Chord.V80.DenseAttentionBridge.expertsRunFast_eq_run,
    `Chord.V80.DenseAttentionBridge.injectionFiltered_eq,
    `Chord.V80.DenseAttentionBridge.evalRailsShared_eq_evalRails,
    `Chord.V80.DenseAttentionBridge.sharedInputPrep_eq,
    `Chord.V80.DenseAttentionBridge.writeFast_eq_write,
    `Chord.V80.DenseAttentionBridge.softmaxVecFast_eq,
    `Chord.V80.DenseAttentionBridge.lexiconMulFast_eq,
    `Chord.V80.DenseAttentionBridge.evalMainAndDraftShared_eq,
    `Chord.V80.DenseAttentionBridge.draftOverlapShared_eq,
    `Chord.V80.DenseAttentionBridge.sharedScheduleEquivalences,
    `Chord.V80.DenseAttentionBridge.persistentDyadicTreeAndFeatureAuxSoundness,
    `Chord.V80.DenseAttentionBridge.dyadicSummaryBuildCorrespondence,
    `Chord.V80.DenseAttentionBridge.connectivityCanonicallyFixed,
    `Chord.V80.DenseAttentionBridge.lowOverlapCounterexample,
    `Chord.V80.DenseAttentionBridge.condAcc_props,
    `Chord.V80.DenseAttentionBridge.deployedSpeculativeCert,
    `Chord.V80.DenseAttentionBridge.mtpSpeculativeEmission,
    `Chord.V80.DenseAttentionBridge.secondaryRailInfluence,
    `Chord.V80.DenseAttentionBridge.sharedBankWitness,
    `Chord.V80.DenseAttentionBridge.mixedBankSemantics,
    `Chord.V80.DenseAttentionBridge.deepSeekBankCoverage,
    `Chord.V80.DenseAttentionBridge.expertActivationFaithful,
    `Chord.V80.DenseAttentionBridge.stageFeatureSwiGLUFaithful,
    `Chord.V80.DenseAttentionBridge.deltaMultiWriteAndHeads,
    `Chord.V80.DenseAttentionBridge.deltaRankNonDegenerate,
    `Chord.V80.DenseAttentionBridge.deltaMultiHeadIrreducible,
    `Chord.V80.DenseAttentionBridge.expertRoutingSelective,
    `Chord.V80.DenseAttentionBridge.expertIdentityCausal,
    `Chord.V80.DenseAttentionBridge.deepSeekReachableSelectivity
  ] do
    match env.find? reqThm with
    | some (.thmInfo _) => pure ()
    | _ => throw s!"missing required Module #48 theorem `{reqThm}`"

  return Json.mkObj [
    ("accounting_seven_arch_table", Json.mkObj archEntries),
    ("bridge_exact_constants", Json.mkObj [
      ("all_81_theorems_verified", jBool true),
      ("all_ready_verified", jBool allReadyVerified),
      ("certify_kl_gap_scale", jNat certifyKlGapScale),
      ("certify_kl_quad_denom", jNat certifyKlQuadDenom),
      ("fit_quad_denom", jNat fitQuadDenom),
      ("gap_bound_denom", jNat gapBoundDenom),
      ("minimax_half_denom", jNat minimaxHalfDenom),
      ("rank_floor_den", jNat rankFloorDen),
      ("rank_floor_num", jNat rankFloorNum),
      ("seven_architectures", jArr (archShortNames.map jStr)),
      ("seven_hub_models_nonempty_verified", jBool true),
      ("shared_schedules_verified", jBool true),
      ("wake_top_k_cap", jNat wakeTopKCap)
    ]),
    ("family_axes_seven_arch_table", Json.mkObj axesEntries),
    ("node_bytes_reference", Json.mkObj [
      ("d_0", jNat nb0),
      ("d_1", jNat nb1),
      ("d_128", jNat nb128),
      ("d_256", jNat nb256),
      ("d_64", jNat nb64)
    ])
  ]

/-! ## §8f. Bridge Tail Tightening: Outlier Peeling, Mass-Weighted Bounds & Hadamard Value Compression (`Chord.V80.BridgeTailTightening`) -/

private def extractNatRat (e : Expr) (ctx : String) : Except String Nat := do
  let (n, d) ← extractSignedRat e
  if n < 0 || d != 1 then
    throw s!"{ctx}: expected nonnegative integer, got {n}/{d}"
  return n.toNat

private def exportBridgeTailTighteningLedgers (env : Environment) : Except String Json := do
  -- 1. Extract the 7-architecture `sevenBytes` FP16 L=2 M=16 table + dense FP32 baseline directly from kernel
  let famNames ←
    match env.find? `Chord.V80.DenseAttentionBridge.family with
    | some (.defnInfo v) => extractConstList v.value
    | _ => throw "missing definition `Chord.V80.DenseAttentionBridge.family`"
  let (sbLhs, sbRhs) ← thmEqSides env `Chord.V80.BridgeTailTightening.sevenBytes 0
  let sbLhsVals ← kList env (kNat env) sbLhs
  let sbRhsVals ← kList env (kNat env) sbRhs
  if sbLhsVals != sbRhsVals || sbLhsVals.length != famNames.length then
    throw "`BridgeTailTightening.sevenBytes` mismatch"

  let mut archEntries : List (String × Json) := []
  let mut archShortNames : List String := []
  for (nm, tightBytes) in famNames.zip sbLhsVals do
    let shortNm := match nm with | .str _ s => s | other => other.toString
    archShortNames := archShortNames ++ [shortNm]
    let dVal ← kNat env (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.d) (mkConst nm))
    let banksVal ← kNat env (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.banks) (mkConst nm))
    let perBankTight ← kAppNat env `Chord.V80.BridgeTailTightening.tailStateBytes
      #[litNat 4096, litNat 16, litNat 2, litNat 16, litNat dVal, litNat 2]
    let perBankBase ← kAppNat env `Chord.V80.BridgeTailTightening.tailStateBytes
      #[litNat 4096, litNat 16, litNat 0, litNat 0, litNat dVal, litNat 4]
    if banksVal * perBankTight != tightBytes then
      throw s!"`sevenBytes` vs `tailStateBytes` mismatch on `{shortNm}`"
    archEntries := archEntries ++ [(shortNm, Json.mkObj [
      ("banks", jNat banksVal),
      ("base_fp32_bytes_4096", jNat (banksVal * perBankBase)),
      ("d", jNat dVal),
      ("per_bank_base_fp32_4096", jNat perBankBase),
      ("per_bank_tight_fp16_4096_l2_m16", jNat perBankTight),
      ("tight_fp16_bytes_4096_l2_m16", jNat tightBytes)
    ])]

  -- 2. Kernel-evaluate `crossSlots` & `tailStateBytes` reference grid at T=4096, P=16
  let csL0 ← kAppNat env `Chord.V80.BridgeTailTightening.crossSlots #[litNat 4096, litNat 16, litNat 0]
  let csL1 ← kAppNat env `Chord.V80.BridgeTailTightening.crossSlots #[litNat 4096, litNat 16, litNat 1]
  let csL2 ← kAppNat env `Chord.V80.BridgeTailTightening.crossSlots #[litNat 4096, litNat 16, litNat 2]
  let ts64Base ← kAppNat env `Chord.V80.BridgeTailTightening.tailStateBytes
    #[litNat 4096, litNat 16, litNat 0, litNat 0, litNat 64, litNat 4]
  let ts64Tight ← kAppNat env `Chord.V80.BridgeTailTightening.tailStateBytes
    #[litNat 4096, litNat 16, litNat 2, litNat 16, litNat 64, litNat 2]
  let ts128Base ← kAppNat env `Chord.V80.BridgeTailTightening.tailStateBytes
    #[litNat 4096, litNat 16, litNat 0, litNat 0, litNat 128, litNat 4]
  let ts128Tight ← kAppNat env `Chord.V80.BridgeTailTightening.tailStateBytes
    #[litNat 4096, litNat 16, litNat 2, litNat 16, litNat 128, litNat 2]

  -- 3. Extract exact analytic constants from kernel theorem types (`spike128Full`, `rare`, `crossCounterexample`)
  let (spikeNum, spikeDim, spikeBound, fp16Max) ←
    match env.find? `Chord.V80.BridgeTailTightening.spike128Full with
    | some (.thmInfo v) =>
      let cs := (collectConj (stripForalls v.type)).toArray
      let c0 ← getConj cs `Chord.V80.BridgeTailTightening.spike128Full 0
      let c1 ← getConj cs `Chord.V80.BridgeTailTightening.spike128Full 1
      if !c0.isAppOfArity ``LT.lt 4 || !c1.isAppOfArity ``LT.lt 4 then
        throw s!"unexpected `spike128Full` shape: `{v.type}`"
      let lhs0 := c0.getAppArgs[2]!
      if !lhs0.isAppOfArity ``HDiv.hDiv 6 then
        throw s!"unexpected `spike128Full` LHS: `{lhs0}`"
      let sNum ← extractNatRat lhs0.getAppArgs[4]! "spike128Full.num"
      let sqrtArg := lhs0.getAppArgs[5]!
      if !sqrtArg.isAppOfArity `Real.sqrt 1 then
        throw s!"unexpected `spike128Full` sqrt arg: `{sqrtArg}`"
      let sDim ← extractNatRat sqrtArg.getAppArgs[0]! "spike128Full.dim"
      let sBnd ← extractNatRat c0.getAppArgs[3]! "spike128Full.bound"
      let fp16 ← extractNatRat c1.getAppArgs[3]! "spike128Full.fp16_max"
      pure (sNum, sDim, sBnd, fp16)
    | _ => throw "missing theorem `Chord.V80.BridgeTailTightening.spike128Full`"

  let (rareLb, rareWidth, rareUbPpb) ←
    match env.find? `Chord.V80.BridgeTailTightening.rare with
    | some (.thmInfo v) =>
      let cs := (collectConj (stripForalls v.type)).toArray
      let c0 ← getConj cs `Chord.V80.BridgeTailTightening.rare 0
      let c1 ← getConj cs `Chord.V80.BridgeTailTightening.rare 1
      if !c0.isAppOfArity ``LE.le 4 || !c1.isAppOfArity ``LE.le 4 then
        throw s!"unexpected `rare` shape: `{v.type}`"
      let lb ← extractNatRat c0.getAppArgs[2]! "rare.lb"
      let divExpr := c0.getAppArgs[3]!
      if !divExpr.isAppOfArity ``HDiv.hDiv 6 then
        throw s!"unexpected `rare` RHS: `{divExpr}`"
      let exApp := divExpr.getAppArgs[4]!
      if !exApp.isAppOfArity `Chord.V80.DenseAttentionBridge.gap 1 then
        throw s!"unexpected `rare` gap app: `{exApp}`"
      let wid ← extractNatRat exApp.getAppArgs[0]! "rare.width"
      let rhs1 := c1.getAppArgs[3]!
      if !rhs1.isAppOfArity ``HDiv.hDiv 6 then
        throw s!"unexpected `rare` c1 RHS: `{rhs1}`"
      let ub ← extractNatRat rhs1.getAppArgs[4]! "rare.ub"
      pure (lb, wid, ub)
    | _ => throw "missing theorem `Chord.V80.BridgeTailTightening.rare`"

  let (crossRawPeak, crossH4Peak) ←
    match env.find? `Chord.V80.BridgeTailTightening.crossCounterexample with
    | some (.thmInfo v) =>
      let (_, body) := collectLetsAndBody (stripForalls v.type)
      let cs := (collectConj body).toArray
      let c0 := stripForalls (← getConj cs `Chord.V80.BridgeTailTightening.crossCounterexample 0)
      let c1 ← getConj cs `Chord.V80.BridgeTailTightening.crossCounterexample 1
      if !c0.isAppOfArity ``Eq 3 || !c1.isAppOfArity ``Eq 3 then
        throw s!"unexpected `crossCounterexample` shape"
      let p0 ← extractNatRat c0.getAppArgs[2]! "crossCounterexample.raw"
      let p1 ← extractNatRat c1.getAppArgs[2]! "crossCounterexample.h4"
      pure (p0, p1)
    | _ => throw "missing theorem `Chord.V80.BridgeTailTightening.crossCounterexample`"

  -- 4. Verify ALL 54 public theorems of Module #49 exist in compiled kernel environment
  for reqThm in [
    `Chord.V80.BridgeTailTightening.gapStrict,
    `Chord.V80.BridgeTailTightening.gapRange,
    `Chord.V80.BridgeTailTightening.sharper,
    `Chord.V80.BridgeTailTightening.massWeighted,
    `Chord.V80.BridgeTailTightening.peelCover,
    `Chord.V80.BridgeTailTightening.peelParent,
    `Chord.V80.BridgeTailTightening.tightBounds,
    `Chord.V80.BridgeTailTightening.widthNonneg,
    `Chord.V80.BridgeTailTightening.ballOnNested,
    `Chord.V80.BridgeTailTightening.widthMono,
    `Chord.V80.BridgeTailTightening.widthLeMin,
    `Chord.V80.BridgeTailTightening.singletonWidth,
    `Chord.V80.BridgeTailTightening.outlierPeel,
    `Chord.V80.BridgeTailTightening.unboundedPeel,
    `Chord.V80.BridgeTailTightening.peelWake,
    `Chord.V80.BridgeTailTightening.inheritRadius,
    `Chord.V80.BridgeTailTightening.rowLaw,
    `Chord.V80.BridgeTailTightening.topOptimal,
    `Chord.V80.BridgeTailTightening.selected,
    `Chord.V80.BridgeTailTightening.retention,
    `Chord.V80.BridgeTailTightening.massCap,
    `Chord.V80.BridgeTailTightening.rare,
    `Chord.V80.BridgeTailTightening.needleBudget,
    `Chord.V80.BridgeTailTightening.budgetOne,
    `Chord.V80.BridgeTailTightening.orthogonalDot,
    `Chord.V80.BridgeTailTightening.rotateScores,
    `Chord.V80.BridgeTailTightening.rotateBall,
    `Chord.V80.BridgeTailTightening.boxWidth,
    `Chord.V80.BridgeTailTightening.alignedWidth,
    `Chord.V80.BridgeTailTightening.rankOneWidth,
    `Chord.V80.BridgeTailTightening.flatWidth,
    `Chord.V80.BridgeTailTightening.unitWidth,
    `Chord.V80.BridgeTailTightening.H4_orthogonal,
    `Chord.V80.BridgeTailTightening.rotary4_orthogonal,
    `Chord.V80.BridgeTailTightening.hadamardRoPE,
    `Chord.V80.BridgeTailTightening.quarterRoPE,
    `Chord.V80.BridgeTailTightening.H4Width,
    `Chord.V80.BridgeTailTightening.spikePeak,
    `Chord.V80.BridgeTailTightening.spike128,
    `Chord.V80.BridgeTailTightening.spike128Full,
    `Chord.V80.BridgeTailTightening.crossPeak,
    `Chord.V80.BridgeTailTightening.crossBound,
    `Chord.V80.BridgeTailTightening.crossCounterexample,
    `Chord.V80.BridgeTailTightening.offlineReadout,
    `Chord.V80.BridgeTailTightening.crossRoPE,
    `Chord.V80.BridgeTailTightening.crossRoPEGeneral,
    `Chord.V80.BridgeTailTightening.spikeMax,
    `Chord.V80.BridgeTailTightening.baseState,
    `Chord.V80.BridgeTailTightening.halfState,
    `Chord.V80.BridgeTailTightening.threshold,
    `Chord.V80.BridgeTailTightening.perfect,
    `Chord.V80.BridgeTailTightening.tailWork,
    `Chord.V80.BridgeTailTightening.sevenTailBridge,
    `Chord.V80.BridgeTailTightening.sevenBytes
  ] do
    match env.find? reqThm with
    | some (.thmInfo _) => pure ()
    | _ => throw s!"missing required Module #49 theorem `{reqThm}`"

  return Json.mkObj [
    ("seven_arch_tail_bytes_table", Json.mkObj archEntries),
    ("tail_exact_constants", Json.mkObj [
      ("all_54_theorems_verified", jBool true),
      ("cross_ce_h4_peak", jNat crossH4Peak),
      ("cross_ce_raw_peak", jNat crossRawPeak),
      ("fp16_max", jNat fp16Max),
      ("rare_excess_half_lb", jNat rareLb),
      ("rare_weighted_ub_ppb", jNat rareUbPpb),
      ("rare_width", jNat rareWidth),
      ("seven_architectures", jArr (archShortNames.map jStr)),
      ("spike_bound", jNat spikeBound),
      ("spike_head_dim", jNat spikeDim),
      ("spike_numerator", jNat spikeNum)
    ]),
    ("tail_state_bytes_reference", Json.mkObj [
      ("cross_slots_4096_p16_l0", jNat csL0),
      ("cross_slots_4096_p16_l1", jNat csL1),
      ("cross_slots_4096_p16_l2", jNat csL2),
      ("d128_base_fp32_4096", jNat ts128Base),
      ("d128_tight_fp16_4096_l2_m16", jNat ts128Tight),
      ("d64_base_fp32_4096", jNat ts64Base),
      ("d64_tight_fp16_4096_l2_m16", jNat ts64Tight)
    ])
  ]

/-! ## §8g. Decode-Regime Optimization & Unified 7-Arch Bridge (`Chord.V80.DecodeRegimeOptimization`) -/

private def exportDecodeRegimeOptimizationLedgers (env : Environment) : Except String Json := do
  let ns := `Chord.V80.DecodeRegimeOptimization
  let mk (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns

  -- 1. Extract 7-arch `familyDraftSummary` & `sevenProjectionMinima` directly from kernel theorems
  let famNames ←
    match env.find? `Chord.V80.DenseAttentionBridge.family with
    | some (.defnInfo v) => extractConstList v.value
    | _ => throw "missing definition `Chord.V80.DenseAttentionBridge.family`"
  let (drLhs, drRhs) ← thmEqSides env (mk "familyDraftSummary") 0
  let draftsL ← kList env (kNat env) drLhs
  let draftsR ← kList env (kNat env) drRhs
  if draftsL != draftsR || draftsL.length != famNames.length then
    throw "`DecodeRegimeOptimization.familyDraftSummary` mismatch"
  let (pmLhs, pmRhs) ← thmEqSides env (mk "sevenProjectionMinima") 0
  let projMinL ← kList env (kNat env) pmLhs
  let projMinR ← kList env (kNat env) pmRhs
  if projMinL != projMinR || projMinL.length != famNames.length then
    throw "`DecodeRegimeOptimization.sevenProjectionMinima` mismatch"

  let mut archEntries : List (String × Json) := []
  let mut archShortNames : List String := []
  for ((nm, drVal), pmVal) in (famNames.zip draftsL).zip projMinL do
    let shortNm := match nm with | .str _ s => s | other => other.toString
    archShortNames := archShortNames ++ [shortNm]
    let dVal ← kNat env (mkApp (mkConst `Chord.V80.ParetoHub.HubSpec.d) (mkConst nm))
    let layR1 := mkAppN (mkConst (mk "layout")) #[litNat dVal, litNat 1, litNat 1]
    let recR1 ← kAppNat env (mk "nodeRecordBytes") #[layR1]
    archEntries := archEntries ++ [(shortNm, Json.mkObj [
      ("d", jNat dVal),
      ("draft", jNat drVal),
      ("min_proj_saving_ns", jNat pmVal),
      ("node_record_bytes_r1_b1", jNat recR1)
    ])]

  -- 2. Kernel-evaluate Qwen2.5-7B L4 decode ledgers & extract cycle caps from theorem types
  let q7b := mkConst (mk "qwen257b")
  let int4 := mkConst (mk "int4")
  let l4Prof := mkConst (mk "l4Profile")
  let params7b ← kAppNat env `Chord.V73.OneShotQwen25Dense.params
    #[litNat 152064, litNat 3584, litNat 28, litNat 28, litNat 4, litNat 18944, litNat 2]
  let resW ← kAppNat env (mk "residentWeightBytes") #[q7b]
  let unusedEmb ← kAppNat env (mk "unusedEmbedBytes") #[q7b]
  let actW ← kAppNat env (mk "activeWeightBytes") #[q7b]
  let dkv ← kAppNat env (mk "denseKV") #[q7b]
  let denseFloor ← kAppNat env `Chord.V80.ExecutableHub.floorNs #[l4Prof, litNat 0, litNat (actW + dkv)]
  let recInt4 ← kAppNat env (mk "nodeRecordBytes") #[int4]
  let recR4B2 ← kAppNat env (mk "nodeRecordBytes") #[mkAppN (mkConst (mk "layout")) #[litNat 128, litNat 4, litNat 2]]
  let resTree ← kAppNat env (mk "residentTreeBytes") #[q7b, int4]
  let smSlots ← kAppNat env (mk "smoothSlots") #[litNat 4, litNat 128]
  let attn272 ← kAppNat env (mk "consistentAttentionBytes") #[int4, litNat 272]
  let attn272Ns ← kAppNat env `Chord.V80.ExecutableHub.floorNs #[l4Prof, litNat 0, litNat attn272]
  let attn276 ← kAppNat env (mk "consistentAttentionBytes") #[int4, litNat 276]
  let attn276Ns ← kAppNat env `Chord.V80.ExecutableHub.floorNs #[l4Prof, litNat 0, litNat attn276]
  let fullDraftB ← kNat env (mkConst (mk "fullHeadDraftBytes"))
  let qBlocks ← thmEqNat env (mk "qwenBlocks") 0
  let batch5ActW ←
    match env.find? (mk "Qwen25Scan.batch") with
    | some (.thmInfo v) =>
      let (_, body) := collectLetsAndBody (stripForalls v.type)
      let c3 ← getConj (collectConj body).toArray (mk "Qwen25Scan.batch") 3
      if !c3.isAppOfArity ``Eq 3 then throw "`Qwen25Scan.batch` [3] not `Eq`"
      kNat env c3.getAppArgs[2]!
    | _ => throw "missing `Qwen25Scan.batch`"
  let (emNum, emDen) ←
    match env.find? (mk "emission90") with
    | some (.thmInfo v) =>
      let body := stripForalls v.type
      if !body.isAppOfArity ``Eq 3 then throw "`emission90` not `Eq`"
      let (n, d) ← extractSignedRat body.getAppArgs[2]!
      if n ≤ 0 then throw "`emission90` expected positive rational"
      pure (n.toNat, d)
    | _ => throw "missing `emission90`"
  let extractLeRhsNat (thm : Name) : Except String Nat :=
    match env.find? thm with
    | some (.thmInfo v) => do
      let (_, body) := collectLetsAndBody (stripForalls v.type)
      let c0 ← getConj (collectConj body).toArray thm 0
      if !c0.isAppOfArity ``LE.le 4 then throw s!"`{thm}` [0] not `LE.le`"
      extractNatRat c0.getAppArgs[3]! thm.toString
    | _ => throw s!"missing `{thm}`"
  let fullCycleCap ← extractLeRhsNat (mk "qwen25_7bFullHeadTraffic")
  let qtrCycleCap ← extractLeRhsNat (mk "qwen25_7bQuarterTraffic")

  -- 3. Verify ALL 149 public theorems of Module #50 exist in compiled kernel environment
  let req50 : List String := [
    "frobeniusBound", "factor", "remoteStep", "smoothInvariant", "smoothEnclosure", "smoothCert",
    "driftInterval", "budgetOf", "inflate", "reusePoint", "cachedCaps", "reuseGate", "denominatorError",
    "lowCert", "evalCached_eq_reuse", "cachedReuseCert", "inverseNorm", "folded", "valueError",
    "sylvester_orth", "sylvester_flat", "H128_orth", "H128_flat", "H128_spike", "asymmetricReadoutCert",
    "geometric", "geometricFloor", "deployed", "pinskerPoint", "acceptMass", "recovery", "lossless",
    "teacherTV", "jointPreserved", "jointLaw", "noExtra", "selfDraftNormalized", "condAt_props",
    "pathFloorAt", "geometricAt", "nontrivialAt", "positiveRatio", "selfCondAcc_props", "selfPathFloor",
    "selfGeometricFloor", "selfNontrivial", "selfFourEmitted", "selfDraftFull_eq_semantics",
    "prefixActiveBytes_le", "selfLaw", "familyDraftSummary", "validAlignedL4_of", "validAlignedL4",
    "readFloors", "emission90", "naive", "breakthrough", "basisSaving", "basis64", "crossover",
    "frontierSaving", "idle", "cadence", "cadence16", "buildBound", "poolBound", "sharedPool", "deferred",
    "crossing", "bankLedger", "deepSharing", "localCert", "needleRestrict", "needleMass",
    "needleRestrictEps", "needleSmoothUniform", "needleAffineGap", "needleAffineLoss", "replaceRead",
    "splitSaving", "roleCost", "localHead", "splitLedger", "scoreError", "factoredProj_controls",
    "projectionsCert", "qwenBlocks", "projectionSaving", "sevenProjectionMinima", "sevenProjectionStrict",
    "perturbed", "appendExact", "frozenCover_valid", "tightPoint", "frozenExact", "tightBudget",
    "frozenBudget", "affineComparison", "frozenPool", "frozenRowLaw", "cutSize", "remoteWide",
    "frozenSplit", "remoteDisjoint", "exactSize", "verifyPrice", "headScan", "headScanBreakthrough",
    "breakthroughOfLe", "groundedSelfSpeed", "idleRun", "poolCert", "rank_lin", "rank_read",
    "rank_cache", "codeOne", "rank_cross", "packedValid", "packedRead", "packStable", "prefillCover",
    "mixedValid", "mixedPrice", "qwenLayerPrice", "qwenPool", "Qwen25Scan.batch", "qwenCycle",
    "qwen25_7bFullHeadTraffic", "qwen25_7bQuarterTraffic", "rawMoments", "mixedReadResidual",
    "mixedReadExact", "mixedRead", "uniformReadResidual", "frozenProb", "frozenLossless", "verifyCert",
    "uniformRead", "coarseReadout", "coarseDense", "frozenComparison", "projectedBudget",
    "frozenVocabulary", "bankRunCert", "specRunCert", "fitsSeven", "chargeCert", "familyPlanCertified",
    "sevenDecodeBridge"
  ]
  for shortNm in req50 do
    match env.find? (mk shortNm) with
    | some (.thmInfo _) => pure ()
    | _ => throw s!"missing required Module #50 theorem `{mk shortNm}`"

  return Json.mkObj [
    ("decode_exact_constants", Json.mkObj [
      ("all_149_theorems_verified", jBool true),
      ("emission90_den", jNat emDen),
      ("emission90_num", jNat emNum),
      ("h128_orth_and_spike_verified", jBool true),
      ("read_floors_verified", jBool true),
      ("seven_architectures", jArr (archShortNames.map jStr)),
      ("seven_decode_bridge_verified", jBool true)
    ]),
    ("qwen25_7b_l4_ledgers", Json.mkObj [
      ("active_weight_bytes", jNat actW),
      ("batch5_active_weight_bytes", jNat batch5ActW),
      ("consistent_attn_bytes_272", jNat attn272),
      ("consistent_attn_bytes_276", jNat attn276),
      ("consistent_attn_floor_ns_272", jNat attn272Ns),
      ("consistent_attn_floor_ns_276", jNat attn276Ns),
      ("dense_active_total_bytes", jNat (actW + dkv)),
      ("dense_floor_ns", jNat denseFloor),
      ("dense_kv_32k_bytes", jNat dkv),
      ("full_head_cycle_cap_bytes", jNat fullCycleCap),
      ("full_head_draft_bytes", jNat fullDraftB),
      ("node_record_bytes_int4", jNat recInt4),
      ("node_record_bytes_r4_b2", jNat recR4B2),
      ("params_7b", jNat params7b),
      ("quarter_cycle_cap_bytes", jNat qtrCycleCap),
      ("qwen_gqa_blocks", jNat qBlocks),
      ("resident_tree_bytes_int4", jNat resTree),
      ("resident_weight_bytes", jNat resW),
      ("smooth_slots_4_128", jNat smSlots),
      ("unused_embed_bytes", jNat unusedEmb)
    ]),
    ("seven_arch_decode_table", Json.mkObj archEntries)
  ]

/-! ## §8h. Prompt-Compiled Active Sub-Networks & Zero-Backprop MTP (`Chord.V80.PromptSubcircuitAndMTP`) -/

private def kOptNat (env : Environment) (e : Expr) : Except String Nat := do
  let w ← kWhnf env e
  if w.isAppOfArity ``Option.some 2 then
    kNat env w.getAppArgs[1]!
  else
    throw s!"expected `Option.some _`, got `{w}`"

private def exportPromptSubcircuitAndMTPLedgers (env : Environment) : Except String Json := do
  let ns := `Chord.V80.PromptSubcircuitAndMTP
  let mk (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns
  let bFalse := mkConst ``Bool.false
  let bTrue := mkConst ``Bool.true

  -- 1. Kernel-evaluate concrete Qwen2.5-7B, physical Qwen3.5-4B (`q35`), & Hub Qwen3.5-4B tariffs + `capExtraOpt`
  let draft7 ← kNat env (mkConst (mk "draftSeven"))
  let draft4Phys ← kNat env (mkConst (mk "draftFourPhys"))
  let draft4Hub ← kNat env (mkConst (mk "draftFour"))
  let evalTariff (fn : String) (flag : Expr) : Except String (Nat × Nat) :=
    kPair env (kNat env) (kNat env) (mkApp (mkConst (mk fn)) flag)
  let t7d ← evalTariff "sevenTariff" bFalse
  let t7s ← evalTariff "sevenTariff" bTrue
  let t4pd ← evalTariff "fourPhysTariff" bFalse
  let t4ps ← evalTariff "fourPhysTariff" bTrue
  let t4hd ← evalTariff "fourTariff" bFalse
  let t4hs ← evalTariff "fourTariff" bTrue

  let l7Expr := mkAppN (mkConst (mk "sevenLedger")) #[bFalse, litNat 0, litNat 0, litNat 0, litNat 0, litNat 0, litNat 0]
  let l4Expr := mkAppN (mkConst (mk "fourPhysLedger")) #[bFalse, litNat 0, litNat 0, litNat 0, litNat 0, litNat 0, litNat 0]
  let clFld (fld : String) (e : Expr) : Except String Nat := kNat env (mkApp (mkConst (mk ("CycleLedger." ++ fld))) e)
  let l7Back ← clFld "verifyBackbone" l7Expr
  let l7In ← clFld "verifyInput" l7Expr
  let l7Out ← clFld "verifyOutput" l7Expr
  let l4Back ← clFld "verifyBackbone" l4Expr
  let l4In ← clFld "verifyInput" l4Expr
  let l4Out ← clFld "verifyOutput" l4Expr

  let mut tariffEntries : List (String × Json) := []
  for (tName, (bVal, cVal)) in [
    ("four_hub_dense", t4hd), ("four_hub_split", t4hs),
    ("four_phys_dense", t4pd), ("four_phys_split", t4ps),
    ("seven_dense", t7d), ("seven_split", t7s)
  ] do
    let cap34 ← kOptNat env (mkAppN (mkConst (mk "capExtraOpt")) #[litNat bVal, litNat cVal, litNat 34, litNat 10])
    let cap27 ← kOptNat env (mkAppN (mkConst (mk "capExtraOpt")) #[litNat bVal, litNat cVal, litNat 27, litNat 10])
    let cap10 ← kOptNat env (mkAppN (mkConst (mk "capExtraOpt")) #[litNat bVal, litNat cVal, litNat 1, litNat 1])
    let spd512 := (40951 * bVal * 100) / (cVal + 512 * 1024 * 1024)
    tariffEntries := tariffEntries ++ [(tName, Json.mkObj [
      ("aux_cap_1p0x", jNat cap10),
      ("aux_cap_2p7x", jNat cap27),
      ("aux_cap_3p4x", jNat cap34),
      ("baseline_bytes", jNat bVal),
      ("primary_cycle_bytes", jNat cVal),
      ("speed_512mib_scaled_1e6", jNat spd512)
    ])]

  -- 2. Extract exact prefix-comparator constants directly from `matchedCrossovers` kernel theorem type
  let (p25Matched, p4PhysMatched) ←
    match env.find? (mk "matchedCrossovers") with
    | some (.thmInfo v) =>
      let (_, body) := collectLetsAndBody (stripForalls v.type)
      let cs := (collectConj body).toArray
      let c0 ← getConj cs (mk "matchedCrossovers") 0
      let c1 ← getConj cs (mk "matchedCrossovers") 1
      if !c0.isAppOfArity ``Eq 3 || !c1.isAppOfArity ``Eq 3 then
        throw "`matchedCrossovers` [0]/[1] not `Eq`"
      pure (← kNat env c0.getAppArgs[2]!, ← kNat env c1.getAppArgs[2]!)
    | _ => throw "missing `matchedCrossovers`"

  -- 3. Verify ALL 95 top-level public theorems of Module #51 exist in compiled kernel environment
  let req51 : List String := [
    "omittedSum", "predictFactor", "mtpPredictIdentity", "mtpParamAccounting", "sigmaForm", "fisherPull",
    "centeredSmooth", "supNormSmooth", "varianceDrift", "fisherCubic", "fisherMultiplicative", "activeShiftMin",
    "activeMonotone", "activeFisherSharp", "rankCap", "activeFisherRank", "activeFactorEnergy", "rootEnergy",
    "fitIdentity", "exactSolve", "multiFit", "compFitIdentity", "compressedSolve", "mtpMultiFit",
    "mtpCompressedFit", "compressedRegret", "trueRegret", "tiltBound", "improveStep", "dampedDecrease",
    "stationaryOptimal", "maskDiff", "swigluBound", "compileFeatureExact", "compileFeatureError",
    "compileFeatureParams", "compileFeatureStageExact", "swigluZeroExact", "compileExpertExact", "expertBound",
    "compileExpertError", "routedMixBound", "headSubBound", "skipBound", "gateEnvelope", "swigluDriftEnvelope",
    "pathMatch", "pathBudgetBound", "terminalSmoothKL", "terminalSignedFisher", "slicedProb", "slicedExact",
    "sliceOptimal", "combinedSliceAccept", "bucketKLChain", "ffnEscape", "vocabEscape", "vocabEscapeNet",
    "projectedLaw", "stateExact", "survStep", "emissionLaw", "pinskerEmissionLaw", "refreshMono",
    "boundedRefreshMono", "boundedRefreshCard", "refreshFree", "refreshStateExact", "detectionFailureDecay",
    "mistakes", "amortizedRepair", "regimeOnce", "refreshTrajMono", "refreshTrajCard", "refreshExecutionLaw",
    "traceConservation", "poolCharge", "threshold", "crossoverIff", "activeFractionThreshold",
    "strictDominanceOfPerfectAlt", "cycleTraceLedger", "capExtraOptSpec", "tariffTraceBridge", "qwenCounts",
    "qwenThresholds", "qwenSpeedBudgets", "matchedCrossovers", "singletonOverlap", "kernelCert",
    "qwenValidTraces", "endToEndDecodeWitness", "mtpHalfFit", "feasibleDecodeWitness", "sevenPromptSubcircuitBridge"
  ]
  for shortNm in req51 do
    match env.find? (mk shortNm) with
    | some (.thmInfo _) => pure ()
    | _ => throw s!"missing required Module #51 theorem `{mk shortNm}`"

  return Json.mkObj [
    ("prompt_subcircuit_exact_constants", Json.mkObj [
      ("all_95_theorems_verified", jBool true),
      ("feasible_decode_witness_verified", jBool true),
      ("matched_crossovers_verified", jBool true),
      ("matched_p25_bytes", jNat p25Matched),
      ("matched_p4phys_bytes", jNat p4PhysMatched),
      ("qwen_counts_verified", jBool true),
      ("qwen_speed_budgets_verified", jBool true),
      ("qwen_thresholds_verified", jBool true),
      ("qwen_valid_traces_verified", jBool true),
      ("seven_prompt_subcircuit_bridge_verified", jBool true)
    ]),
    ("qwen_counts", Json.mkObj [
      ("draft_four_hub", jNat draft4Hub),
      ("draft_four_phys", jNat draft4Phys),
      ("draft_seven", jNat draft7),
      ("four_phys_verify_backbone", jNat l4Back),
      ("four_phys_verify_input", jNat l4In),
      ("four_phys_verify_output", jNat l4Out),
      ("seven_verify_backbone", jNat l7Back),
      ("seven_verify_input", jNat l7In),
      ("seven_verify_output", jNat l7Out)
    ]),
    ("six_tariff_thresholds_and_speeds", Json.mkObj tariffEntries)
  ]

/-! ## §8i. Native MTP Kernel & Numerical Batch Invariance (`Chord.V80.NativeMTPKernel`) -/

private def exportNativeMTPKernelLedgers (env : Environment) : Except String Json := do
  let ns := `Chord.V80.NativeMTPKernel
  let mk (s : String) : Name := (s.splitOn ".").foldl Name.mkStr ns
  let psmMk (s : String) : Name := (s.splitOn ".").foldl Name.mkStr `Chord.V80.PromptSubcircuitAndMTP
  let evalTriple (d : Nat) : Except String (Nat × Nat × Nat) :=
    kPair env (kNat env) (kPair env (kNat env) (kNat env)) (mkApp (mkConst (mk "tariffs")) (litNat d))
  let l259 ← kAppNat env (mk "leaves") #[litNat 4, litNat 16, litNat 259]
  let l260 ← kAppNat env (mk "leaves") #[litNat 4, litNat 16, litNat 260]
  let cBytes ← kAppNat env (mk "clearBytes")
    #[litNat 28, litNat 4, litNat 11, litNat 4, litNat 15, litNat 16, litNat 128, litNat 2, litNat 4, litNat 2]
  let r83 ← kAppNat env (mk "remoteN") #[litNat 4, litNat 16, litNat 64, litNat 83]
  let r84 ← kAppNat env (mk "remoteN") #[litNat 4, litNat 16, litNat 64, litNat 84]
  let iLit (n : Nat) : Expr := mkApp (mkConst ``Int.ofNat) (litNat n)
  let bfAdd (a b : Expr) : Expr := mkAppN (mkConst (mk "bf16UnitAdd")) #[a, b]
  let bfLeft ← kNat env (mkApp (mkConst ``Int.toNat) (bfAdd (bfAdd (iLit 256) (iLit 1)) (iLit 1)))
  let bfSplit ← kNat env (mkApp (mkConst ``Int.toNat) (bfAdd (iLit 256) (bfAdd (iLit 1) (iLit 1))))
  let (t7Naive, t7Shared, t7Native) ← evalTriple 3584
  let (t4Naive, t4Shared, t4Native) ← evalTriple 2560
  let l4Base := mkAppN (mkConst (psmMk "fourPhysLedger"))
    #[mkConst ``Bool.false, litNat 0, litNat 0, litNat 0, litNat 0, litNat 0, litNat 0]
  let l4Rep := mkAppN (mkConst (mk "reprice")) #[l4Base, litNat 2560, litNat 0]
  let gdnRead ← kNat env (mkApp (mkConst (psmMk "CycleLedger.verifyStateRead")) l4Rep)
  let gdnWrite ← kNat env (mkApp (mkConst (psmMk "CycleLedger.verifyStateWrite")) l4Rep)
  let req52 : List String := [
    "end_le", "push_ok", "crop_exact", "serial_ok", "crop_serial", "depth48", "cropValid", "nodeUnique", "cropLaw",
    "causalCap", "rowParity", "deferredRowParity", "remoteEnd", "oldOnly", "defer", "localSpan", "pending",
    "finiteView", "recurrentNoCrop", "clearExact", "roundBound", "oneLevel", "clearCeil", "shortClear", "priceCross",
    "boundary", "keptNonempty", "filteredProb", "keptCardLeTopK", "filtered_stateExact", "sparseResidual",
    "condOverlap", "optimalIff", "reconditionGain", "reconditionBound", "matchedWindow", "overlapConcave",
    "matchedTopPCounterexample", "hardTop1Counterexample", "liveExecInvariant", "filtered_refreshExecutionLaw",
    "realGrowth", "frozenLink", "sevenNative", "gathered", "factorMac", "compulsory", "tight", "mtpSensitiveWitness",
    "nativeTrace", "nativeValid", "physical", "nonAssocSplitDrift", "canonicalTiles_prefix_ext",
    "causalTiles_deferred_eq_canonical", "derivedBatchInvariance", "derivedLogits_eq_seq", "greedyArgmax_spec",
    "greedyArgmax_unique", "slotKeyedRngDrift", "specCycleOne_ok", "philoxSpecRolloutExact",
    "greedySpecCycles_eq_greedyRollout", "batchInvariantSpecExact", "tempSoftmaxProb", "tv_eq_one_sub_overlap",
    "overlapDriftBound", "softmaxTVSharp", "softmaxTVAttained", "wordProb_eq_targetTail", "horizonTVBound",
    "greedyMarginStable", "greedyMarginSharp", "hardFilterDriftCounterexample", "batchDriftSpecBound"
  ]
  for shortNm in req52 do
    match env.find? (mk shortNm) with
    | some (.thmInfo _) => pure ()
    | _ => throw s!"missing required Module #52 theorem `{mk shortNm}`"
  return Json.mkObj [
    ("boundary_witnesses", Json.mkObj [
      ("bf16_left_units", jNat bfLeft), ("bf16_split_units", jNat bfSplit),
      ("clear_bytes_15_to_16", jNat cBytes), ("leaves_259", jNat l259), ("leaves_260", jNat l260),
      ("remote_n_83", jNat r83), ("remote_n_84", jNat r84)
    ]),
    ("native_mtp_exact_constants", Json.mkObj [
      ("all_75_theorems_verified", jBool true), ("batch_drift_spec_bound_verified", jBool true),
      ("batch_invariant_spec_exact_verified", jBool true), ("boundary_witnesses_verified", jBool true),
      ("physical_tariffs_verified", jBool true), ("seven_native_verified", jBool true)
    ]),
    ("native_mtp_tariffs", Json.mkObj [
      ("qwen25_7b_naive_bytes", jNat t7Naive), ("qwen25_7b_native_bytes", jNat t7Native),
      ("qwen25_7b_shared_bytes", jNat t7Shared), ("qwen35_4b_gdn_state_read_bytes", jNat gdnRead),
      ("qwen35_4b_gdn_state_write_bytes", jNat gdnWrite), ("qwen35_4b_naive_bytes", jNat t4Naive),
      ("qwen35_4b_native_bytes", jNat t4Native), ("qwen35_4b_shared_bytes", jNat t4Shared)
    ])
  ]

/-! ## §9. Compiled Source-to-`.olean.trace` Provenance Check (`B01`) & Catalog -/

private def isChordModule (modName : Name) : Bool :=
  modName == `Chord || modName.getRoot == `Chord

private def modNameToRelBase (modName : Name) : Except String String :=
  let comps := modName.components.map (·.toString)
  if comps.isEmpty then .error "empty module name"
  else .ok (String.intercalate "/" comps)

/-- Parse Lake's `Module.leanArgs: #[arg1, arg2, ...]` string into exact trimmed argument tokens. -/
private def parseLeanArgsTokens (label : String) : Except String (List String) :=
  let pref := "Module.leanArgs: #["
  if !(label.startsWith pref && label.endsWith "]") then
    .error s!"malformed `Module.leanArgs` trace entry `{label}`"
  else
    let inner := ((label.drop pref.length).dropEnd 1).toString.trimAscii.toString
    if inner.isEmpty then .ok []
    else .ok ((inner.splitOn ",").map fun s => s.trimAscii.toString)

private def isForbiddenKernelFlag (flag : String) : Bool :=
  flag == "-Ddebug.skipKernelTC=true" ||
  flag == "-Ddebug.proofAsSorry=true" ||
  flag == "-Ddebug.byAsSorry=true" ||
  flag == "-DwarningAsError=false" ||
  flag == "-Dwarn.sorry=false"

private def verifyModuleTrace (repoRoot : System.FilePath) (env : Environment) (modName : Name) : IO Unit := do
  let relBase ← IO.ofExcept (modNameToRelBase modName)
  let relLean := relBase ++ ".lean"
  let srcPath := repoRoot / relLean
  let oleanPath := repoRoot / ".lake" / "build" / "lib" / "lean" / (relBase ++ ".olean")
  let tracePath := repoRoot / ".lake" / "build" / "lib" / "lean" / (relBase ++ ".trace")
  if !(← srcPath.pathExists) then
    throw <| IO.userError s!"Provenance check failed: missing source `{srcPath}`"
  if !(← oleanPath.pathExists) then
    throw <| IO.userError s!"Provenance check failed: missing compiled `.olean` `{oleanPath}`"
  if !(← tracePath.pathExists) then
    throw <| IO.userError s!"Provenance check failed: missing Lake `.trace` `{tracePath}`"

  let traceRaw ← IO.FS.readFile tracePath
  let traceJson ← match Json.parse traceRaw with
    | .ok j => pure j
    | .error e => throw <| IO.userError s!"Invalid JSON in `{tracePath}`: {e}"

  -- 0. Reject synthetic traces
  if (← IO.ofExcept (traceJson.getObjValAs? Bool "synthetic")) then
    throw <| IO.userError s!"Provenance check failed: synthetic Lake trace `{tracePath}`"

  -- 1. Verify compiled `.olean` binary hash matches `trace.outputs.o[0]`
  let outputsObj ← IO.ofExcept (traceJson.getObjVal? "outputs")
  let oArrJson ← IO.ofExcept (outputsObj.getObjVal? "o")
  let oArr ← IO.ofExcept oArrJson.getArr?
  if oArr.isEmpty then
    throw <| IO.userError s!"Provenance check failed: empty `outputs.o` in `{tracePath}`"
  let expectedOleanName ← IO.ofExcept oArr[0]!.getStr?
  let actualBinHash ← Lake.computeBinFileHash oleanPath
  let actualOleanName := actualBinHash.hex ++ ".olean"
  if actualOleanName != expectedOleanName then
    throw <| IO.userError
      s!"Stale `.olean` provenance for `{modName}`: disk `{actualOleanName}` != trace `{expectedOleanName}`"

  -- 2. Verify `.lean` source text hash, module identity, non-conflicting `--trust=0`,
  -- kernel-safety compiler flags, AND direct `Chord.*` import completeness in `trace.inputs` (`B01`).
  let inputsJson ← IO.ofExcept (traceJson.getObjVal? "inputs")
  let inputsArr ← IO.ofExcept inputsJson.getArr?
  let actualTextHash ← Lake.computeTextFileHash srcPath
  let expectedModLabel := s!"Module.name: {modName}"
  let mut foundSource := false
  let mut foundModName := false
  let mut foundTrust0 := false
  let mut foundNoSkipKernel := false
  let mut foundNoProofAsSorry := false
  let mut foundNoByAsSorry := false
  let mut foundWarnSorry := false
  let mut foundWarnAsErr := false
  let mut traceImportArts : Std.HashSet String := {}
  for entry in inputsArr do
    match entry.getArr? with
    | .ok pair =>
      if h : pair.size = 2 then
        match pair[0].getStr? with
        | .ok label =>
          if label == expectedModLabel then
            foundModName := true
          if label == "deps" then
            if let .ok depsArr := pair[1].getArr? then
              for depEntry in depsArr do
                if let .ok depPair := depEntry.getArr? then
                  if hDep : depPair.size = 2 then
                    if let .ok "imports" := depPair[0].getStr? then
                      if let .ok impArr := depPair[1].getArr? then
                        for impEntry in impArr do
                          if let .ok impPair := impEntry.getArr? then
                            if hImp : impPair.size = 2 then
                              if let .ok impLabel := impPair[0].getStr? then
                                traceImportArts := traceImportArts.insert impLabel
          if label == "options" then
            if let .ok optArr := pair[1].getArr? then
              for optEntry in optArr do
                if let .ok optPair := optEntry.getArr? then
                  if hOpt : optPair.size = 2 then
                    if let .ok flag := optPair[0].getStr? then
                      if isForbiddenKernelFlag flag then
                        throw <| IO.userError s!"Provenance check failed: forbidden compiler flag `{flag}` in `{tracePath}`"
                      if flag == "-Ddebug.skipKernelTC=false" then foundNoSkipKernel := true
                      if flag == "-Ddebug.proofAsSorry=false" then foundNoProofAsSorry := true
                      if flag == "-Ddebug.byAsSorry=false" then foundNoByAsSorry := true
                      if flag == "-Dwarn.sorry=true" then foundWarnSorry := true
                      if flag == "-DwarningAsError=true" then foundWarnAsErr := true
          if let .ok hashHex := pair[1].getStr? then
            if label == relLean || label.endsWith ("/" ++ relLean) then
              if hashHex != actualTextHash.hex then
                throw <| IO.userError
                  s!"Stale source provenance for `{relLean}`: disk Lake text hash `{actualTextHash.hex}` != trace `{hashHex}` (rebuild with `lake build`)"
              foundSource := true
            if label.startsWith "Module.leanArgs:" then
              let toks ← IO.ofExcept (parseLeanArgsTokens label)
              for tok in toks do
                if isForbiddenKernelFlag tok then
                  throw <| IO.userError s!"Provenance check failed: forbidden arg `{tok}` in `Module.leanArgs` of `{tracePath}`"
                if tok == "--trust=0" then
                  foundTrust0 := true
                else if tok.startsWith "--trust=" || tok == "--trust" || tok.startsWith "-t" then
                  throw <| IO.userError s!"Provenance check failed: conflicting trust arg `{tok}` in `Module.leanArgs` of `{tracePath}`"
        | .error _ => pure ()
    | .error _ => pure ()
  if !foundSource then
    throw <| IO.userError s!"Provenance check failed: `{relLean}` input hash entry missing from `{tracePath}`"
  if !foundModName then
    throw <| IO.userError s!"Provenance check failed: `{expectedModLabel}` missing from `{tracePath}`"
  if !foundTrust0 then
    throw <| IO.userError s!"Provenance check failed: `--trust=0` missing from `Module.leanArgs` in `{tracePath}`"
  if !(foundNoSkipKernel && foundNoProofAsSorry && foundNoByAsSorry && foundWarnSorry && foundWarnAsErr) then
    throw <| IO.userError s!"Provenance check failed: required kernel-soundness flags missing from `{tracePath}`"
  -- 3. Verify every direct `Chord.*` import recorded in `env.header.moduleData` is present in `trace.inputs.deps.imports`!
  if let some modIdx := env.getModuleIdx? modName then
    if hIdx : modIdx.toNat < env.header.moduleData.size then
      for imp in env.header.moduleData[modIdx.toNat].imports do
        if isChordModule imp.module then
          let key := s!"{imp.module}:importAllArts"
          if !traceImportArts.contains key then
            throw <| IO.userError s!"Provenance check failed: missing `{key}` in `{tracePath}`"

private partial def collectDiskModules (dir : System.FilePath) (relPrefix : String) (modPrefix : Name) :
    IO (Array (System.FilePath × String × Name)) := do
  let entries ← dir.readDir
  let mut mods : Array (System.FilePath × String × Name) := #[]
  for entry in entries do
    let path := entry.path
    let fname := entry.fileName
    let relPath := if relPrefix.isEmpty then fname else s!"{relPrefix}/{fname}"
    if ← path.isDir then
      mods := mods ++ (← collectDiskModules path relPath (Name.mkStr modPrefix fname))
    else if fname.endsWith ".lean" then
      let stem := (fname.dropEnd 5).toString
      mods := mods.push (path, relPath, Name.mkStr modPrefix stem)
  return mods

private def buildCatalogAndHashes (repoRoot : System.FilePath) (env : Environment)
    (strictDisk : Bool) :
    IO (Nat × Nat × Array String × Array String × Array String × List (String × Json)) := do
  let chordRootFile := repoRoot / "Chord.lean"
  let chordDir := repoRoot / "Chord"
  if !(← chordRootFile.pathExists) then
    throw <| IO.userError s!"Missing `Chord.lean` at `{chordRootFile}`"
  if !(← chordDir.isDir) then
    throw <| IO.userError s!"Missing `Chord/` directory at `{chordDir}`"

  let loadedMods := env.header.moduleNames
  if strictDisk then
    let diskMods := (← collectDiskModules chordDir "Chord" `Chord).qsort fun a b => a.2.1 < b.2.1
    for (path, _, modName) in diskMods do
      if !loadedMods.contains modName then
        throw <| IO.userError s!"Disk module `{modName}` at `{path}` is not imported by `Chord.lean`"

  let mut importedSubMods : Array Name := #[]
  for modName in loadedMods do
    if modName != `Chord && modName.getRoot == `Chord then
      importedSubMods := importedSubMods.push modName
  let sortedSubMods := importedSubMods.qsort fun a b => a.toString < b.toString

  -- B01: Verify source-to-`.olean.trace` build provenance & direct import completeness for `Chord` AND every `Chord.*` module!
  verifyModuleTrace repoRoot env `Chord
  for modName in sortedSubMods do
    verifyModuleTrace repoRoot env modName

  let mut hashes : Array (String × Json) := #[]
  let rootBytes ← IO.FS.readBinFile chordRootFile
  hashes := hashes.push ("Chord.lean", jStr (sha256Hex rootBytes))
  let mut modNames : Array String := #[]
  for modName in sortedSubMods do
    let relBase ← IO.ofExcept (modNameToRelBase modName)
    let relPath := relBase ++ ".lean"
    let fullPath := repoRoot / relPath
    let bytes ← IO.FS.readBinFile fullPath
    hashes := hashes.push (relPath, jStr (sha256Hex bytes))
    modNames := modNames.push modName.toString
  let sortedHashes := (hashes.qsort fun a b => a.1 < b.1).toList
  let sortedMods := modNames.qsort (· < ·)

  let mut totalDecls : Nat := 0
  let mut thms : Array String := #[]
  let mut defs : Array String := #[]
  for (name, cinfo) in env.constants.map₁.toList do
    if let some modIdx := env.getModuleIdxFor? name then
      if h : modIdx.toNat < loadedMods.size then
        let modName := loadedMods[modIdx.toNat]
        if isChordModule modName then
          totalDecls := totalDecls + 1
          if !isPrivateName name && !name.isInternal then
            match cinfo with
            | ConstantInfo.thmInfo _ => thms := thms.push name.toString
            | ConstantInfo.defnInfo _ | ConstantInfo.inductInfo _ | ConstantInfo.ctorInfo _ =>
              defs := defs.push name.toString
            | _ => pure ()

  return (sortedSubMods.size, totalDecls, sortedMods, thms.qsort (· < ·), defs.qsort (· < ·), sortedHashes)

/-! ## §10. CLI Entrypoint -/

private structure CliArgs where
  outPath : Option System.FilePath := none
  repoRoot : Option System.FilePath := none
  strictDisk : Bool := false

private def parseArgs : List String → Except String CliArgs
  | [] => .ok {}
  | "--out" :: p :: rest => do
    let cfg ← parseArgs rest
    if cfg.outPath.isSome then
      .error "Duplicate `--out` flag"
    else
      .ok { cfg with outPath := some p }
  | ["--out"] => .error "Missing path argument after `--out`"
  | "--repo-root" :: p :: rest => do
    let cfg ← parseArgs rest
    if cfg.repoRoot.isSome then
      .error "Duplicate `--repo-root` flag"
    else
      .ok { cfg with repoRoot := some p }
  | ["--repo-root"] => .error "Missing directory argument after `--repo-root`"
  | "--strict-disk-modules" :: rest => do
    let cfg ← parseArgs rest
    .ok { cfg with strictDisk := true }
  | bad :: _ => .error s!"Unrecognized CLI argument `{bad}` (supported: --out <path>, --repo-root <dir>, --strict-disk-modules)"

end ChordExportSpecs

def main (args : List String) : IO UInt32 := do
  let cfg ← match ChordExportSpecs.parseArgs args with
    | .ok c => pure c
    | .error msg =>
      IO.eprintln s!"chord_export_specs error: {msg}"
      return 1
  try
    initSearchPath (← findSysroot)
    let env ← importModules #[{ module := `Chord }] {} (trustLevel := 0) (loadExts := false)
    let repoRoot := cfg.repoRoot.getD "."
    let (modCount, totalDecls, modNames, thms, defs, hashes) ←
      ChordExportSpecs.buildCatalogAndHashes repoRoot env cfg.strictDisk
    let hubJson ← IO.ofExcept (ChordExportSpecs.exportHubSpecs env)
    let oocJson ← IO.ofExcept (ChordExportSpecs.exportOOCLedgers env)
    let mvJson ← IO.ofExcept (ChordExportSpecs.exportMinimaxVocabLedgers env)
    let adaptJson ← IO.ofExcept (ChordExportSpecs.exportAdaptiveRetrievalSpecs env)
    let fiveJson ← IO.ofExcept (ChordExportSpecs.exportFiveLaneLedgers env)
    let dhi2Json ← IO.ofExcept (ChordExportSpecs.exportDenseToHybridIter2Ledgers env)
    let vasJson ← IO.ofExcept (ChordExportSpecs.exportVocabAllocationSparseLedgers env)
    let dlExJson ← IO.ofExcept (ChordExportSpecs.exportDerivedLedgerAndExecutableHubLedgers env)
    let dabJson ← IO.ofExcept (ChordExportSpecs.exportDenseAttentionBridgeLedgers env)
    let bttJson ← IO.ofExcept (ChordExportSpecs.exportBridgeTailTighteningLedgers env)
    let droJson ← IO.ofExcept (ChordExportSpecs.exportDecodeRegimeOptimizationLedgers env)
    let psmJson ← IO.ofExcept (ChordExportSpecs.exportPromptSubcircuitAndMTPLedgers env)
    let nmkJson ← IO.ofExcept (ChordExportSpecs.exportNativeMTPKernelLedgers env)
    let aaslJson ← IO.ofExcept (ChordExportSpecsV80Ext.exportAttentionAccuracyAndScalingLawLedgers env)
    let payload := ChordExportSpecs.canonicalizeJson <| Json.mkObj [
      ("adaptive_retrieval_specs", adaptJson),
      ("attention_accuracy_scaling_law_ledgers", aaslJson),
      ("bridge_tail_tightening_ledgers", bttJson),
      ("chord_file_sha256", Json.mkObj hashes),
      ("chord_modules", Json.arr (modNames.map Json.str)),
      ("declared_constants_count", Json.num totalDecls),
      ("declared_definitions", Json.arr (defs.map Json.str)),
      ("declared_theorems", Json.arr (thms.map Json.str)),
      ("decode_regime_optimization_ledgers", droJson),
      ("dense_attention_bridge_ledgers", dabJson),
      ("dense_to_hybrid_iter2_ledgers", dhi2Json),
      ("derived_ledger_executable_hub_ledgers", dlExJson),
      ("five_lane_ledgers", fiveJson),
      ("hub_specs", hubJson),
      ("lean_version", Json.str Lean.versionString),
      ("minimax_vocab_ledgers", mvJson),
      ("module_count", Json.num modCount),
      ("native_mtp_kernel_ledgers", nmkJson),
      ("ooc_ledgers", oocJson),
      ("prompt_subcircuit_mtp_ledgers", psmJson),
      ("provenance_traces_verified", Json.bool true),
      ("schema_version", Json.str "chord.v8_0.lean_certified_specs.v1"),
      ("vocab_allocation_sparse_ledgers", vasJson)
    ]
    let rendered := payload.pretty 80 ++ "\n"
    match cfg.outPath with
    | some p =>
      if let some parent := p.parent then
        IO.FS.createDirAll parent
      IO.FS.writeFile p rendered
    | none =>
      IO.print rendered
    return 0
  catch e =>
    IO.eprintln s!"chord_export_specs error: {e}"
    return 1
