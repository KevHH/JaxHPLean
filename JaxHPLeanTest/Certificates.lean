/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Jax
public import JaxHPLean.Jax.Certificate
meta import JaxHPLean.Jax.Certificate
meta import JaxHPLean.Jax.Certify

open JaxHPLean.FC JaxHPLean.Jax JaxHPLean.RungeKutta

def setup : Setup := ⟨scalar .neuralTangent, rk4, 7/5, [9/10], [-7/10]⟩

-- The JSON manifest round-trips through Lean.
#guard (ofManifest (toManifest setup)).toOption = some setup
#guard (ofManifest (toManifest { setup with network := ReLU.network })).toOption =
  some { setup with network := ReLU.network }
-- Setups outside the language are rejected.
#guard (ofManifest (toManifest { setup with rate := 0 })).toOption.isNone
#guard (ofManifest (toManifest { setup with input := [1, 2] })).toOption.isNone
#guard (ofManifest (toManifest { setup with method := ⟨[[], [1, 2]], [1, 1]⟩ })).toOption.isNone
#guard (ofManifest (toManifest { setup with network := setup.network.drop 1 })).toOption.isNone

-- Unused stages may precede the active stage or form a whole dead dependency chain.
#guard (⟨[[], [0], [1, 2], [0, 0, 3]], [0, 1, 0, 0]⟩ : Tableau).reduce = euler
#guard (⟨[[], [1], [0, 2]], [0, 0, 1]⟩ : Tableau).reduce ≠ euler
#guard (⟨[[], [1], [1, 0]], [1 / 2, 0, 1 / 2]⟩ : Tableau).reduce = heun

-- Repeated stages share a slope, including when an earlier merge cancels a whole row.
#guard (⟨[[], [0]], [1 / 3, 2 / 3]⟩ : Tableau).reduce = euler
#guard (⟨[[], [0], [0, 0]], [1 / 4, 1 / 4, 1 / 2]⟩ : Tableau).reduce = euler
#guard (⟨[[], [0], [1, -1]], [1 / 4, 1 / 4, 1 / 2]⟩ : Tableau).reduce = euler
-- Opposite weights on repeated stages leave their common slope unused.
#guard (⟨[[], [1], [1, 0]], [1, 2, -2]⟩ : Tableau).reduce = euler
#guard (⟨[[], [1], [1, 0]], [0, 1 / 2, 1 / 2]⟩ : Tableau).reduce = ⟨[[], [1]], [0, 1]⟩
#guard heun.reduce = heun
#guard rk4.reduce = rk4
#guard (⟨[[], [2]], [0, 1]⟩ : Tableau).reduce = ⟨[[], [2]], [0, 1]⟩

open Lean Elab

/-- Compare independently elaborated claims and data, including edits that still typecheck. -/
meta def checkBindings (s : Setup) (cases : List (String × List String)) : CoreM Unit := do
  let .ok props := expectedPropositions s | throwError "invalid verdicts"
  let base ← getEnv
  let (reference, errors) ← elaborate base (referenceSource s props)
  unless errors.isEmpty do throwError "invalid reference: {errors}"
  for (text, expected) in cases do
    let (env, errors) ← elaborate base text
    unless errors.isEmpty do throwError "certificate did not elaborate: {errors}"
    let mismatches := bindingErrors base env reference s props
    -- Scoped notation can also introduce auxiliary declarations with compiler-chosen names.
    let (extra, other) := mismatches.partition (·.startsWith "unexpected declaration:")
    let normalized := if extra.isEmpty then other else "extra declarations" :: other
    unless mismatches == expected || normalized == expected do
      throwError "expected {expected}, found {mismatches}"

#eval show CoreM Unit from do
  let s : Setup := ⟨scalar .neuralTangent, euler, 1, [1], [2]⟩
  let source := certificateSource s (audit := false)
  let retarget := source.replace "def target : ℚ := 2" "def target : ℚ := 3"
  let relabel := source.replace "equivalentRecipe network .standard = false"
    "equivalentRecipe network .maximalUpdate = false"
  let target := source.replace "def sample" "scoped notation \"target\" => (3 : ℚ)\ndef sample"
  let recipe := source.replace "theorem standard_fails"
    "scoped notation \"equivalentRecipe\" => (fun (n : Network) (_ : Recipe) ↦ \
      JaxHPLean.FC.equivalentRecipe n JaxHPLean.FC.Recipe.maximalUpdate)\ntheorem standard_fails"
  let extra := source.replace "end Generated"
    "protected theorem extra : True := by trivial\nend Generated"
  let before := source.replace "namespace Generated"
    "theorem beforeCertificate : True := by trivial\nnamespace Generated"
  let after := source ++ "theorem afterCertificate : True := by trivial\n"
  let outside := source ++ "theorem Additional.extra : True := by trivial\n"
  let equations := source ++ "#print equations Generated.network\n"
  let imitation := equations.replace "def network"
    "theorem network.eq_2 : True := by trivial\ndef network"
  let wrongKind := source.replace "theorem standard_fails" "def standard_fails"
  checkBindings s [(source, []), (retarget, ["manifest mismatch: target"]),
    (relabel, ["unexpected proposition: standard_fails"]),
    (target, ["extra declarations", "unexpected proposition: sample"]),
    (recipe, ["extra declarations", "unexpected proposition: standard_fails",
      "unexpected proposition: maximal_update_fails"]),
    (extra, ["unexpected declaration: Generated.extra"]),
    (outside, ["unexpected declaration: Additional.extra"]),
    (before, ["unexpected declaration: beforeCertificate"]),
    (after, ["unexpected declaration: afterCertificate"]),
    (equations, []), (imitation, ["unexpected declaration: Generated.network.eq_2"]),
    (wrongKind, ["extra declarations", "unexpected proposition: standard_fails"])]
  let base ← getEnv
  let (env, _) ← elaborate base source
  let (changed, _) ← elaborate base wrongKind
  let v := recipeVerdict s .neuralTangent
  let entry := verdictToJson env s (fun _ ↦ true) v
  let changedEntry := verdictToJson changed s (fun _ ↦ false) (recipeVerdict s .standard)
  unless changedEntry.getObjValD "kind" == .str "def" &&
      reportMatches s v entry && !reportMatches s v (entry.setObjVal! "kind" "def") &&
      !reportMatches s v (entry.setObjVal! "theorem" "network") &&
      !reportMatches s v (entry.setObjVal! "verdict" "fails") do
    throwError "report did not bind the recipe theorem, kind and polarity"
  let factorClaim := residualFactorVerdict s
  let factored := verdictToJson env s (fun _ ↦ true) factorClaim
  let .obj fields := factored | throwError "expected a residual factor report"
  let spurious := entry.setObjVal! "factor" (factored.getObjValD "factor")
  unless reportMatches s factorClaim factored &&
      !reportMatches s factorClaim (.obj (fields.erase "factor")) &&
      !reportMatches s factorClaim (factored.setObjVal! "factor" "42") &&
      !reportMatches s v spurious &&
      !reportMatches s v (entry.setObjVal! "factor" .null) do
    throwError "report did not bind the residual factor"

-- A one-step fit and the zero sample both admit factor zero, even off recipe.
#eval show CoreM Unit from do
  let mup := scalar .maximalUpdate
  let unrecognized : Network := [⟨.fixed 1, .width, .identity, 0, 0, 0⟩,
    ⟨.width, .fixed 1, .identity, 0, -2, 0⟩]
  let origins := [scalar .neuralTangent, mup, ReLU.network, unrecognized].map
    fun net ↦ (⟨net, euler, 9 / 4, [0], [0]⟩ : Setup)
  let fits : List Setup := [⟨mup, euler, 1 / 2, [1], [1]⟩, ⟨mup, rk4, 3 / 7, [5 / 3], [0]⟩]
  for s in fits ++ origins do
    for v in [residualFactorVerdict s, stepSizeVerdict s] do
      unless v.status == .proved && v.holds == some true && verdictFactor s v == some 0 do
        throwError "expected factor zero for {v.constraint.label} on {toManifest s}"
    checkBindings s [(certificateSource s (audit := false), [])]
  -- At the origin the polynomial also works, but the chosen claim must use literal zero.
  let origin : Setup := ⟨scalar .neuralTangent, euler, 9 / 4, [0], [0]⟩
  let source := certificateSource origin (audit := false)
  let other := (source.replace "rate sample 0 :=" "rate sample residualFactor :=").replace
    "rate).1 0" "rate).1 residualFactor"
  checkBindings origin [(other, ["unexpected proposition: residual_factor_holds"])]

-- Slow input weights give the Euler factor 1 - η. A fit also proves stability at all three rates.
#eval show CoreM Unit from do
  let slow : Network := [⟨.fixed 1, .width, .identity, 0, 0, 0⟩,
    ⟨.width, .fixed 1, .identity, 0, -2, -2⟩]
  let cases : List (Rat × String × String × String) :=
    [(1 / 2, "1/2", "1/2", "Dense.bounded_step_size_stable "),
      (2, "-1", "0", "Dense.bounded_fit "), (3, "-2", "0", "Dense.bounded_fit ")]
  let base ← getEnv
  for (rate, factorClaim, step, proof) in cases do
    let s : Setup := ⟨slow, euler, rate, [1], [0]⟩
    let source := certificateSource s (audit := false)
    checkBindings s [(source, [])]
    let (env, _) ← elaborate base source
    for (v, factor, lemmaName) in
        [(residualFactorVerdict s, factorClaim, "Dense.bounded_residual_factor "),
        (stepSizeVerdict s, step, proof)] do
      let some claim := v.claim | throwError "missing {v.constraint.label} at {rate}"
      let entry := verdictToJson env s (fun _ ↦ true) v
      unless v.holds == some true && claim.source.any (·.contains lemmaName) &&
          entry.getObjValD "factor" == .str factor && reportMatches s v entry do
        throwError "expected {lemmaName}with factor {factor} at {rate}, got {entry}"
    if rate == 1 / 2 then
      -- Both proofs typecheck. Substituting a fit must invalidate the polynomial report.
      let v := stepSizeVerdict s
      let alt := FactorProof.fit.stepSizeVerdict
      let some c := v.claim | throwError "missing polynomial proof"
      let some d := alt.claim | throwError "missing fit proof"
      let changed := source.replace ("\n".intercalate c.source) ("\n".intercalate d.source)
      unless changed != source do throwError "stability proof did not change"
      checkBindings s [(changed, [])]
      let entry := verdictToJson env s (fun _ ↦ true) v
      let wrong := entry.setObjVal! "factor" "0"
      if reportMatches s alt entry || reportMatches s v wrong then
        throwError "stability proof and reported factor disagree"

#guard let v := residualFactorVerdict ⟨scalar .maximalUpdate, euler, 1 / 3, [1], [1]⟩
  v.status == .proved && v.holds == some false

-- Full vectors at the default heartbeat budget, with distinct last entries for the controls.
#eval show CoreM Unit from do
  let xs : List Rat := (List.replicate 512 [1 / 3, -1 / 2]).flatten
  let ys := xs.take 256
  let net : Network := [⟨.fixed xs.length, .width, .relu, 0, 0, 2⟩,
    ⟨.width, .fixed ys.length, .identity, 0, -2, -2⟩]
  let s : Setup := ⟨net, euler, 1, xs.set (xs.length - 1) (1 / 29), ys.set (ys.length - 1) (1 / 37)⟩
  let source := certificateSource s (audit := false)
  let mut cases := [(source, [])]
  for (name, entry) in [("input", "1/29"), ("target", "1/37")] do
    let changed := source.replace entry "1/31"
    let vector := if name == "input" then s.input else s.target
    let some (part, _) := (vectorPieces name vector).getLast? | throwError "missing pieces"
    cases := cases ++ [(changed, [s!"manifest mismatch: {name}", s!"manifest mismatch: {part}"])]
  checkBindings s cases

-- The scalar models of the recipes. Standard has a step coefficient that grows; maximal
-- update and neural tangent do not, and only neural tangent freezes the features.
#guard (Recipe.all.filterMap fun r ↦ ScalarSpec.ofChain (scalar r)).map
  (fun s ↦ (s.boundedSteps, s.freezes, s.outputExponent)) =
  [(false, false, 0), (true, false, -1), (true, true, 0)]
#guard (ScalarSpec.ofChain ReLU.network).isNone

-- Runge-Kutta tableaus: shape, order conditions, and the factor at 2.27 (stable for RK4 only).
#guard [euler, heun, rk4].map Tableau.valid = [true, true, true]
#guard [euler, heun, rk4].map Tableau.order = [1, 2, 4]
#guard (⟨[[], [1/2], [-1, 2]], [1/6, 2/3, 1/6]⟩ : Tableau).order = 3
#guard (⟨[[], [1/2], [0, 1/2], [0, 0, 1]], [1/4, 1/4, 1/4, 1/4]⟩ : Tableau).order = 2
#guard [euler, heun, rk4].map (·.stabilityRat (-227/100)) =
  [-127/100, 26129/20000, 1111884641/2400000000]

/-- A recipe with ReLU layers, `hidden` of them between the first and the last. -/
def chain (r : Recipe) (hidden : Nat) : Network :=
  (([⟨.fixed 3, .width, .relu, 0, 0, 0⟩] : Network) ++
    List.replicate hidden (⟨.width, .width, .relu, 0, 0, 0⟩ : Layer) ++
    ([⟨.width, .fixed 2, .identity, 0, 0, 0⟩] : Network)).map r.layer

-- Table 1 of arXiv:2011.14522: r = 0 for muP and 1/2 for NTP and for SP at rate 1/n.
-- `featureExponent` is 4 r. SP at a fixed rate is unstable.
#guard [1, 3].map (fun h ↦ (featureExponent (chain .maximalUpdate h), abcStable (chain .maximalUpdate h),
  abcNontrivial (chain .maximalUpdate h))) = [(0, true, true), (0, true, true)]
#guard [1, 3].map (fun h ↦ (featureExponent (chain .neuralTangent h), abcStable (chain .neuralTangent h),
  abcNontrivial (chain .neuralTangent h))) = [(2, true, true), (2, true, true)]
#guard [1, 3].map (fun h ↦ abcStable (chain .standard h)) = [false, false]
#guard [1, 3].map (fun h ↦
  let slow := (chain .standard h).map fun l ↦ { l with rateExponent := -2 }
  (featureExponent slow, abcStable slow, abcNontrivial slow)) = [(2, true, true), (2, true, true)]
-- The table writes muP with factors in the code. It is muP only up to rescaling the weights.
def mupTable : Network := [⟨.fixed 1, .width, .relu, 1, -1, 0⟩, ⟨.width, .width, .relu, 0, -1, 0⟩,
  ⟨.width, .fixed 1, .identity, -1, -1, 0⟩]
#guard !matchesRecipe mupTable .maximalUpdate && equivalentRecipe mupTable .maximalUpdate
#guard !equivalentRecipe mupTable .neuralTangent && !equivalentRecipe mupTable .standard

example : matchesRecipe (scalar .standard) .standard = true := by decide
example : matchesRecipe (scalar .maximalUpdate) .maximalUpdate = true := by decide
example : matchesRecipe (scalar .neuralTangent) .neuralTangent = true := by decide
example : initMeanSquareExponents (scalar .standard) = [0, 0] := by decide
example : initMeanSquareExponents (scalar .maximalUpdate) = [0, -2] := by decide
example : initMeanSquareExponents (scalar .neuralTangent) = [0, 0] := by decide
example : valid [] = false := by decide
example : valid [⟨.fixed 0, .width, .identity, 0, 0, 0⟩,
    ⟨.width, .fixed 1, .identity, 0, -1, 0⟩] = false := by decide
example : valid [⟨.fixed 1, .width, .relu, 0, 0, 0⟩,
    ⟨.fixed 3, .fixed 1, .identity, 0, -1, 0⟩] = false := by decide
example : lowerScalar [⟨.fixed 1, .width, .relu, 0, 0, 2⟩,
    ⟨.width, .fixed 1, .identity, 0, -2, -2⟩] = none := by decide
example : Recipe.all.all (!matchesRecipe [⟨.fixed 1, .width, .identity, 0, 0, 0⟩,
    ⟨.width, .fixed 1, .identity, 0, -2, -2⟩] ·) = true := by decide

-- The purported muP certificate for SP must not typecheck.
example : True := by
  fail_if_success have : lowerScalar (scalar .standard) = some (spec .maximalUpdate) := by decide
  trivial

#print axioms JaxHPLean.FC.scalar_step
#print axioms JaxHPLean.FC.mup_training_certificate
#print axioms JaxHPLean.FC.sp_instability_certificate
#print axioms JaxHPLean.FC.ReLU.feature_learning
#print axioms JaxHPLean.FC.ReLU.stable_initialization
#print axioms JaxHPLean.FC.chain_initialization
#print axioms JaxHPLean.FC.meanSquareProduct_scale
#print axioms JaxHPLean.Desiderata.Dense.stable_init_iff
#print axioms JaxHPLean.Desiderata.Dense.mup_stays_bounded
#print axioms JaxHPLean.Desiderata.Dense.nt_stays_bounded
#print axioms JaxHPLean.Desiderata.Dense.sp_explodes
#print axioms JaxHPLean.Desiderata.Dense.mup_features_move_iff
#print axioms JaxHPLean.Desiderata.Dense.nt_features_frozen
#print axioms JaxHPLean.Desiderata.Dense.nt_residual_factor
#print axioms JaxHPLean.Desiderata.Dense.nt_step_size_stable_iff
#print axioms JaxHPLean.Desiderata.CompleteP.desideratum1
#print axioms JaxHPLean.Desiderata.CompleteP.desideratum2_upper
#print axioms JaxHPLean.Desiderata.CompleteP.desideratum2_attention
#print axioms JaxHPLean.Desiderata.CompleteP.desideratum2_mlp
#print axioms JaxHPLean.Desiderata.CompleteP.desideratum2_printed_fails
#print axioms JaxHPLean.Desiderata.CompleteP.desideratum3_fails_for_biases
#print axioms JaxHPLean.FC.rescaling_invariance
#print axioms JaxHPLean.FC.trains_as
#print axioms JaxHPLean.MuP.mup_rk_training_limit
#print axioms JaxHPLean.RungeKutta.rk4_stable_iff
