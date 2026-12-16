/-
Copyright (c) 2026 David Sanftenberg. All rights reserved.
Released under GNU AGPLv3 (or later) license as described in the file LICENSE.
SPDX-License-Identifier: AGPL-3.0-or-later
Source: https://github.com/Llaminar/chord
-/

import Lean

open Lean

/-!
Paranoid verification driver (`lake test` / `chordAudit`) for `Chord`.

1. Loads the compiled `Chord` environment at `trustLevel := 0` without
   relying on precomputed axiom extension caches (`loadExts := false`).
2. Verifies every `.lean` file under `Chord/` is imported by `Chord`.
3. Walks kernel constant bodies directly for every declaration in `Chord`
   and `Chord.*`:
   - forbids custom `axiom`, `opaque`, and `unsafe` declarations;
   - checks that transitive axioms are a subset of
     `{propext, Classical.choice, Quot.sound}` (rejecting `sorryAx`,
     `Lean.ofReduceBool`, `Lean.trustCompiler`, and any custom axiom).
4. Scans `Chord.lean` and all `.lean` files under `Chord/` (after
   stripping comments and string literals) to forbid `sorry`, `admit`, `axiom`,
   `unsafe`, `implemented_by`, `native_decide`, `opaque`, `set_option`, and
   `nolint`.
-/

private def allowedAxioms : Array Name :=
  #[``propext, ``Classical.choice, ``Quot.sound]

private def forbiddenTokens : Array String :=
  #[
    "sorry",
    "sorryAx",
    "admit",
    "axiom",
    "unsafe",
    "implemented_by",
    "native_decide",
    "ofReduceBool",
    "trustCompiler",
    "opaque",
    "set_option",
    "nolint"
  ]

private def isIdentChar (c : Char) : Bool :=
  c.isAlphanum || c == '_' || c == '\''

/-- Strip `--` line comments, nested `/- ... -/` block comments, and `"..."`
string literals while preserving newlines for line-number diagnostics. -/
private def stripCommentsAndStrings (src : String) : String :=
  let chars := src.toList.toArray
  let n := chars.size
  Id.run do
    let mut out : Array Char := Array.mkEmpty n
    let mut i : Nat := 0
    let mut blockDepth : Nat := 0
    let mut inLineComment : Bool := false
    let mut inString : Bool := false
    while i < n do
      let c := chars[i]!
      let next? : Option Char := if i + 1 < n then some chars[i + 1]! else none
      if inLineComment then
        if c == '\n' then
          inLineComment := false
          out := out.push '\n'
        i := i + 1
      else if blockDepth > 0 then
        if c == '/' && next? == some '-' then
          blockDepth := blockDepth + 1
          i := i + 2
        else if c == '-' && next? == some '/' then
          blockDepth := blockDepth - 1
          i := i + 2
        else
          if c == '\n' then out := out.push '\n'
          i := i + 1
      else if inString then
        if c == '\\' && i + 1 < n then
          i := i + 2
        else if c == '"' then
          inString := false
          out := out.push ' '
          i := i + 1
        else
          if c == '\n' then out := out.push '\n'
          i := i + 1
      else
        if c == '-' && next? == some '-' then
          inLineComment := true
          out := out.push ' '
          i := i + 2
        else if c == '/' && next? == some '-' then
          blockDepth := 1
          out := out.push ' '
          i := i + 2
        else if c == '"' then
          inString := true
          out := out.push ' '
          i := i + 1
        else
          out := out.push c
          i := i + 1
    return String.ofList out.toList

private def findForbiddenInSource (path : System.FilePath) : IO (Array String) := do
  let raw ← IO.FS.readFile path
  let cleaned := stripCommentsAndStrings raw
  let mut errs : Array String := #[]
  let mut lineNo : Nat := 1
  for line in cleaned.splitOn "\n" do
    let mut tok : Array Char := #[]
    let flush (tok : Array Char) (errs : Array String) : Array String :=
      if tok.isEmpty then errs
      else
        let word := String.ofList tok.toList
        if forbiddenTokens.contains word then
          errs.push s!"{path}:{lineNo}: forbidden token `{word}`"
        else errs
    for c in line.toList do
      if isIdentChar c then
        tok := tok.push c
      else
        errs := flush tok errs
        tok := #[]
    errs := flush tok errs
    lineNo := lineNo + 1
  return errs

private def isChordModule (modName : Name) : Bool :=
  modName == `Chord || modName.getRoot == `Chord

private partial def collectDiskModules (dir : System.FilePath) (prefixName : Name) :
    IO (Array (System.FilePath × Name)) := do
  let entries ← dir.readDir
  let mut mods : Array (System.FilePath × Name) := #[]
  for entry in entries do
    let path := entry.path
    let fname := entry.fileName
    if ← path.isDir then
      mods := mods ++ (← collectDiskModules path (Name.mkStr prefixName fname))
    else if fname.endsWith ".lean" then
      let stem := (fname.dropEnd 5).toString
      mods := mods.push (path, Name.mkStr prefixName stem)
  return mods

private def checkDiskModules : IO (Array (System.FilePath × Name)) := do
  let mods ← collectDiskModules "Chord" `Chord
  return mods.qsort fun a b => a.2.toString < b.2.toString

private partial def collectAxiomsDirect (env : Environment) (c : Name) :
    StateM (Std.HashMap Name (Array Name)) (Array Name) := do
  if let some axs := (← get)[c]? then
    return axs
  modify fun m => m.insert c #[]
  let mut acc : NameSet := {}
  let addFromExpr (e : Expr) (acc : NameSet) :
      StateM (Std.HashMap Name (Array Name)) NameSet := do
    let mut s := acc
    for dep in e.getUsedConstants do
      let depAxs ← collectAxiomsDirect env dep
      for ax in depAxs do
        s := s.insert ax
    return s
  match env.find? c with
  | some (ConstantInfo.axiomInfo v) =>
    acc := acc.insert c
    acc ← addFromExpr v.type acc
  | some (ConstantInfo.defnInfo v) =>
    acc ← addFromExpr v.type acc
    acc ← addFromExpr v.value acc
  | some (ConstantInfo.thmInfo v) =>
    acc ← addFromExpr v.type acc
    acc ← addFromExpr v.value acc
  | some (ConstantInfo.opaqueInfo v) =>
    acc ← addFromExpr v.type acc
    acc ← addFromExpr v.value acc
  | some (ConstantInfo.quotInfo _) => pure ()
  | some (ConstantInfo.ctorInfo v) =>
    acc ← addFromExpr v.type acc
  | some (ConstantInfo.recInfo v) =>
    acc ← addFromExpr v.type acc
  | some (ConstantInfo.inductInfo v) =>
    acc ← addFromExpr v.type acc
    for ctor in v.ctors do
      let ctorAxs ← collectAxiomsDirect env ctor
      for ax in ctorAxs do
        acc := acc.insert ax
  | none => pure ()
  let result := acc.toArray.qsort Name.lt
  modify fun m => m.insert c result
  return result

def main : IO UInt32 := do
  let mut errors : Array String := #[]

  -- 1. Static source hygiene scan
  let diskMods ← checkDiskModules
  let mut sourceFiles : Array System.FilePath := #["Chord.lean"]
  for (path, _) in diskMods do
    sourceFiles := sourceFiles.push path
  for path in sourceFiles do
    let fileErrs ← findForbiddenInSource path
    errors := errors ++ fileErrs

  -- 2. Paranoid environment import at trustLevel = 0
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `Chord }] {} (trustLevel := 0) (loadExts := false)

  -- 3. Verify every Chord/**/*.lean module on disk is imported by Chord
  let loadedMods := env.header.moduleNames
  for (path, modName) in diskMods do
    if !loadedMods.contains modName then
      errors := errors.push s!"{path}: module `{modName}` is not imported by `Chord.lean`"

  -- 4. Audit every constant declared in Chord / Chord.*
  let mut chordNames : Array (Name × ConstantInfo) := #[]
  for (name, cinfo) in env.constants.map₁.toList do
    if let some modIdx := env.getModuleIdxFor? name then
      if h : modIdx.toNat < loadedMods.size then
        let modName := loadedMods[modIdx.toNat]
        if isChordModule modName then
          chordNames := chordNames.push (name, cinfo)

  chordNames := chordNames.qsort fun a b => a.1.toString < b.1.toString
  let privateEnv := env.setExporting false
  let auditErrs : Array String := (do
    let mut errs : Array String := #[]
    for (name, cinfo) in chordNames do
      match cinfo with
      | ConstantInfo.axiomInfo _ =>
        errs := errs.push s!"forbidden custom axiom: `{name}`"
      | ConstantInfo.opaqueInfo _ =>
        errs := errs.push s!"forbidden opaque declaration: `{name}`"
      | _ => pure ()
      if cinfo.isUnsafe then
        errs := errs.push s!"forbidden unsafe declaration: `{name}`"
      let axioms ← collectAxiomsDirect privateEnv name
      for ax in axioms do
        if !allowedAxioms.contains ax then
          errs := errs.push s!"declaration `{name}` depends on forbidden axiom `{ax}`"
    return errs
  ).run' {}
  let declCount := chordNames.size
  errors := errors ++ auditErrs

  if errors.isEmpty then
    IO.println s!"ChordAudit PASSED: {diskMods.size} modules, {declCount} declarations verified at trustLevel=0 (axioms ⊆ \{propext, Classical.choice, Quot.sound}; 0 sorry/admit/unsafe/custom-axioms/overrides)."
    return 0
  else
    IO.eprintln s!"ChordAudit FAILED with {errors.size} issue(s):"
    for e in errors do
      IO.eprintln s!"  - {e}"
    return 1
