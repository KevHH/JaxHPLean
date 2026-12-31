/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
The audit loop is adapted from lean/AxiomAudit.lean in cliquefree (https://github.com/ed359/cliquefree, Apache-2.0), via ProbLib.
-/
module

import JaxHPLean
public meta import Lean

/-!
Run `lake env lean Audit/Axioms.lean` after building JaxHPLean. Prefix the command
with `AUDIT_CONJECTURES=1` to audit the `Conjectures` library.
Load private declarations and theorem bodies explicitly. Ordinary imports can omit both.
-/

open Lean

run_cmd do
  let conjectureAudit ← IO.getEnv "AUDIT_CONJECTURES"
  let root := if conjectureAudit == some "1" then `Conjectures else `JaxHPLean
  -- Check even unused imports and modules outside the default build, including tests.
  if root == `JaxHPLean then
    let mut paths := (← System.FilePath.readDir ".").map (·.path)
    for dir in ["JaxHPLean", "JaxHPLeanTest", "Audit"] do
      paths := paths ++ (← System.FilePath.walkDir dir)
    for path in paths do
      unless path.extension == some "lean" do continue
      let header ← parseImports' (← IO.FS.readFile path) path.toString
      for imp in header.imports do
        if imp.module.getRoot == `Conjectures then
          throwError "{path} imports {imp.module}"
  enableInitializersExecution
  let env ← importModules #[{ module := root }] {}
    (loadExts := true) (level := .private)
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let conjectures := [`JaxHPLean.Desiderata.CompleteP.desideratum3_last_mlp,
    `JaxHPLean.Desiderata.CompleteP.hidden_active_typical]
  let mut checked := 0
  let mut direct := #[]
  let mut dependent := #[]
  for (name, info) in env.constants.map₁ do
    let some idx := env.getModuleIdxFor? name | continue
    let mod := env.allImportedModuleNames[idx]!
    unless mod.getRoot == root do continue
    checked := checked + 1
    let other := (← withEnv env (collectAxioms name)).filter (!allowed.contains ·)
    unless root == `Conjectures do
      unless other.isEmpty do throwError "{name} depends on {other}"
      continue
    unless other == #[``sorryAx] do
      throwError "{name} must depend on sorryAx alone beyond the standard axioms, got {other}"
    let .thmInfo thm := info | throwError "{name} is not a theorem"
    if thm.type.hasSorry then throwError "{name} has an unfinished statement"
    if conjectures.contains name then
      unless thm.value.hasSorry do throwError "{name} has no direct sorry"
      direct := direct.push name.toString
    else
      if thm.value.hasSorry then throwError "{name} has an unexpected sorry"
      dependent := dependent.push name.toString
  if root == `Conjectures then
    for name in conjectures do
      unless direct.contains name.toString do throwError "Missing conjecture {name}"
  let report := Json.mkObj [("library", toJson root.toString), ("count", toJson checked),
    ("conjectures", toJson direct), ("dependents", toJson dependent)]
  IO.println s!"audit passed: {report.compress}"
