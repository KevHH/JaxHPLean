/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import Lean
public import JaxHPLean.Jax.Verdict
public meta import JaxHPLean.Jax.Verdict

/-! Inventory the source declarations of a standalone replay. Recognize verdict predicates
and polarity using kernel expressions built outside the certificate's command state.
The certifier binds the full propositions to the manifest before writing the certificate. -/

@[expose] public section

open Lean Elab JaxHPLean.Jax

/-- Recognize the recipe test, including the stronger claim about training after rescaling. -/
def recipeClaim (p : Expr) : Option String := Id.run do
  let net := mkConst `Generated.network
  let layer := mkConst `JaxHPLean.FC.Layer
  let eq := mkApp (mkConst ``Eq [1]) (mkConst ``Bool)
  for r in JaxHPLean.FC.Recipe.all do
    let recipe := mkConst (.str `JaxHPLean.FC.Recipe (recipeIdent r))
    let equivalent := mkApp2 (mkConst `JaxHPLean.FC.equivalentRecipe) net recipe
    if p == mkApp2 eq equivalent (mkConst ``false) then return some (recipeName r ++ "_fails")
    let matchesAt (n : Expr) := mkApp2 eq
      (mkApp2 (mkConst `JaxHPLean.FC.matchesRecipe) n recipe) (mkConst ``true)
    let mapped := mkApp4 (mkConst ``List.map [0, 0]) layer layer
      (mkApp (mkConst `JaxHPLean.FC.Recipe.layer) recipe) net
    let alike := mkApp2 (mkConst `JaxHPLean.Desiderata.Dense.TrainsAlike) net mapped
    if p == matchesAt net || p == mkApp2 (mkConst ``And) (matchesAt mapped) alike then
      return some (recipeName r ++ "_holds")
  return none

/-- Recognize the constraint and polarity shared by the supported variants of a verdict. -/
def claimOf (p : Expr) : Option String := Id.run do
  let net := mkConst `Generated.network
  let real := mkConst `Real
  let cast (x : Name) := mkApp3 (mkConst `Rat.cast [0]) real (mkConst `Real.instRatCast) (mkConst x)
  let dense (n : Name) := mkApp (mkConst (`JaxHPLean.Desiderata.Dense ++ n)) net
  let training (n : Name) := mkApp3 (dense n) (mkConst `Generated.method)
    (cast `Generated.rate) (mkConst `Generated.sample)
  let neg := mkApp (mkConst ``Not)
  let both := mkApp2 (mkConst ``And)
  if p == dense `StableInit then return some "stable_initialization_holds"
  if p == neg (dense `StableInit) then return some "stable_initialization_fails"
  let explodes := training `Explodes
  if p == explodes then return some "explosion_holds"
  if p == both (training `StaysBounded) (neg explodes) then return some "explosion_fails"
  let moves := training `FeaturesMove
  let relu := training `ReluFeaturesMove
  if p == moves || p == relu then return some "feature_learning_holds"
  if p == neg moves || p == neg relu || p == both (training `FeaturesFrozen) (neg moves) then
    return some "feature_learning_fails"
  let factorClaim := training `ResidualFactor
  let zero := mkApp3 (mkConst ``OfNat.ofNat [0]) real (mkRawNatLit 0)
    (mkApp2 (mkConst ``Zero.toOfNat0 [0]) real (mkConst `Real.instZero))
  if p == mkApp factorClaim (cast `Generated.residualFactor) || p == mkApp factorClaim zero then
    return some "residual_factor_holds"
  if p == mkForall `κ .default real (neg (mkApp factorClaim (mkBVar 0))) then
    return some "residual_factor_fails"
  if p == training `StepSizeStable then return some "step_size_stability_holds"
  if p == neg (training `StepSizeStable) then return some "step_size_stability_fails"
  return recipeClaim p

/-- Read names, kinds, verdict labels, axiom dependencies and source ranges from an
unmodified replay. -/
unsafe def main (args : List String) : IO Unit := do
  let [path] := args | throw <| IO.userError "expected a certificate path"
  enableInitializersExecution
  initSearchPath (← findSysroot)
  let ctx := Parser.mkInputContext (← IO.FS.readFile path) path
  let (header, parser, msgs) ← Parser.parseHeader ctx
  let (env, msgs) ← processHeader header {} msgs ctx
  let state ← IO.processCommands ctx parser (Command.mkState env msgs {})
  for m in state.commandState.messages.toList do
    if m.severity == .error then throw <| IO.userError (← m.toString)
  let mut rows := #[]
  let env := state.commandState.env
  for (name, info) in env.constants.map₂.toList do
    -- Source ranges take precedence even if Lean registers an existing name as an equation.
    if info.isTheorem && (declRangeExt.find? env name).isNone then
      -- Lean lifts proof terms to private lemmas under the enclosing declaration.
      if isPrivateName name && env.contains (privateToUserName name).getPrefix then continue
      let (parent, _) ← (Meta.isEqnThm? name).toIO
        { fileName := path, fileMap := ctx.fileMap } { env }
      if parent.any (fun p ↦ (env.find? p).any (·.isDefinition)) then continue
    let kind := match info with
      | .thmInfo _ => "theorem"
      | .defnInfo _ => "def"
      | _ => "other"
    let (deps, _) ← (collectAxioms name : CoreM _).toIO
      { fileName := path, fileMap := ctx.fileMap } { env }
    -- Lean's source range of the declaration: start line and column, end line and column.
    let range := (declRangeExt.find? env name).map fun r ↦
      [r.range.pos.line, r.range.pos.column, r.range.endPos.line, r.range.endPos.column]
    rows := rows.push <| Json.mkObj [("name", toJson name.toString), ("kind", toJson kind),
      ("claim", toJson (claimOf info.type.cleanupAnnotations)),
      ("axioms", toJson (deps.map toString)), ("range", toJson range)]
  IO.println (Json.arr rows).compress
