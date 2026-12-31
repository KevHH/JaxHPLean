/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Jax.Certificate
public import Lean

/-! `scaling-certify`: JSON manifest in, kernel-checked JSON report out.

    lake exe scaling-certify --conventions
    lake exe scaling-certify MANIFEST.json [--report REPORT.json] [--emit CERTIFICATE.lean]

The manifest is read into the IR, the certificate source is built by
`certificateSource`, and Lean elaborates that source here, so every claim
passes the kernel. The report echoes the manifest as Lean understood it, gives
one verdict per constraint (proved, diagnostic or unknown, see `Verdict.lean`)
and lists each declaration with the axioms it depends on. The executable
compares the elaborated definitions with the input and the proof types with
the propositions for the verdicts. The exit code is zero
only if every claim was proved from the three standard axioms.
`lake build JaxHPLean` must have run first: the certificate imports it. -/

@[expose] public section

open Lean Elab JaxHPLean.FC JaxHPLean.Jax

/-- The axioms a claim may use: the three standard axioms of Lean. -/
def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- Start a fresh command state from the shared trusted imports for each source. -/
def elaborate (base : Environment) (source : String) : IO (Environment × List String) := do
  let inputCtx := Parser.mkInputContext source "<certificate>"
  let (_, parserState, messages) ← Parser.parseHeader inputCtx
  let state ← IO.processCommands inputCtx parserState (Command.mkState base messages {})
  let errors ← state.commandState.messages.toList.filterMapM fun m ↦ do
    if m.severity == .error then return some (← m.toString) else return none
  return (state.commandState.env, errors)

/-- The axioms that the declaration `name` of `env` depends on. -/
def axiomsOf (env : Environment) (name : Name) : IO (List Name) := do
  let (axioms, _) ← (collectAxioms name : CoreM _).toIO
    { fileName := "<certificate>", fileMap := default } { env }
  return axioms.toList

/-- The command-line arguments of `scaling-certify` for checking a manifest. -/
structure Arguments where
  /-- The path of the JSON manifest. -/
  manifest : System.FilePath
  /-- Where to write the report; without it the report is printed to standard output. -/
  report : Option System.FilePath := none
  /-- Where to write the certificate source, which happens only when every check passed. -/
  emit : Option System.FilePath := none

/-- Read the manifest path and the optional `--report` and `--emit` paths, or `none` for
anything else. -/
def parseArguments : List String → Option Arguments
  | [manifest] => some { manifest }
  | manifest :: rest => go { manifest } rest
  | [] => none
where
  /-- Read the remaining `--report` and `--emit` options into `a`, in any order. -/
  go (a : Arguments) : List String → Option Arguments
    | [] => some a
    | "--report" :: path :: rest => go { a with report := some path } rest
    | "--emit" :: path :: rest => go { a with emit := some path } rest
    | _ => none

/-- The usage message, printed when the arguments do not parse. -/
def usage : String :=
  "usage: lake exe scaling-certify --conventions | MANIFEST.json [--report REPORT.json] \
    [--emit CERTIFICATE.lean]"

/-- The sample multiplier used by a proved residual factor or step-size claim, when available. -/
def verdictFactor (s : Setup) (v : Verdict) : Option Rat :=
  match v.status, v.constraint with
  | .proved, .residualFactor => (residualFactorProof s).map FactorProof.factor
  | .proved, .stepSizeStability => (stepSizeProof s).map FactorProof.factor
  | _, _ => none

/-- One verdict as JSON. `accepted` tells whether the kernel accepted a claim. A
proved verdict whose claim failed is reported as unknown. -/
def verdictToJson (env : Environment) (s : Setup) (accepted : String → Bool)
    (v : Verdict) : Json :=
  let lost := v.claim.any fun c ↦ !accepted c.name
  let answer := if lost then "unknown" else match v.holds with
    | some true => "holds"
    | some false => "fails"
    | none => "unknown"
  let factor := if lost then none else verdictFactor s v
  let kind := v.claim.bind fun c ↦ match env.find? (`Generated ++ c.name.toName) with
    | some (.thmInfo _) => some "theorem"
    | some (.defnInfo _) => some "def"
    | _ => none
  let fields : List (String × Json) := [("constraint", v.constraint.label), ("verdict", answer),
    ("status", (if lost then Status.unknown else v.status).name),
    ("theorem", match v.claim with | some c => Json.str c.name | none => Json.null),
    ("reason", if lost then "Lean did not accept the claim." else v.reason)]
  Json.mkObj <| fields ++ (kind.toList.map fun k ↦ ("kind", Json.str k)) ++
    (factor.toList.map fun κ ↦ ("factor", Json.str (toString κ)))

/-- Check the signed theorem reference and the exact multiplier for the validated sample. -/
def reportMatches (s : Setup) (v : Verdict) (entry : Json) : Bool :=
  let field (key : String) := (entry.getObjVal? key).toOption
  -- StepSizeStable hides the witness. Check the verdict still emits the selected proof.
  let sameProof := match v.constraint with
    | .stepSizeStability => (stepSizeProof s).all fun proof ↦
        v.claim.map (·.source) == proof.stepSizeVerdict.claim.map (·.source)
    | _ => true
  sameProof && field "constraint" == some (.str v.constraint.label) &&
    field "status" == some (.str v.status.name) &&
    field "factor" == (verdictFactor s v).map (fun κ ↦ .str (toString κ)) &&
    match v.status, v.holds with
    | .proved, some holds =>
      field "verdict" == some (.str (if holds then "holds" else "fails")) &&
        field "theorem" == some (.str (v.constraint.claimName holds)) &&
        field "kind" == some (.str "theorem")
    | .proved, none => false
    | _, _ => field "theorem" == some .null && (field "kind").isNone

open JaxHPLean.RungeKutta

deriving instance ToExpr for Recipe
deriving instance ToExpr for Dim
deriving instance ToExpr for Activation
deriving instance ToExpr for Layer
deriving instance ToExpr for Tableau
deriving instance ToExpr for ScalarSpec

/-- Literal values expected in the certificate, quoted directly from the parsed setup.
The scalar definitions use rationals and the other samples retain both full vectors. -/
def expectedValues (s : Setup) : List (String × Expr) :=
  [("network", toExpr s.network), ("method", toExpr s.method), ("rate", toExpr s.rate)] ++
  match s.input, s.target with
  | [x], [y] =>
    [("input", toExpr x), ("target", toExpr y)] ++
    ((ScalarSpec.ofChain s.network).toList.map fun sp ↦ ("spec", toExpr sp)) ++
    ((factorSpec s.network).toList.map fun sp ↦ ("residualFactor", toExpr (residualFactor sp s x)))
  | _, _ =>
    [("input", toExpr s.input), ("target", toExpr s.target)] ++
      (vectorPieces "input" s.input ++ vectorPieces "target" s.target).map
        (fun (name, xs) ↦ (name, toExpr xs))

/-- Interpret a typed constraint and polarity independently of the declaration printer.
Keep stronger conjunctions, such as frozen features together with failure of movement. -/
def verdictProposition (s : Setup) (constraint : Constraint) (holds : Bool) : String := Id.run do
  let training := "network method rate sample"
  let signed (p : String) := if holds then p else "¬ " ++ p
  match constraint with
  | .stableInitialization => return signed "Dense.StableInit network"
  | .explosion =>
    let p := s!"Dense.Explodes {training}"
    return if holds then p else s!"Dense.StaysBounded {training} ∧ ¬ {p}"
  | .featureLearning =>
    if sameScalings s.network ReLU.network then
      return signed s!"Dense.ReluFeaturesMove {training}"
    let p := s!"Dense.FeaturesMove {training}"
    if !holds && (boundedSpec s.network).any (·.freezes) then
      return s!"Dense.FeaturesFrozen {training} ∧ ¬ {p}"
    return signed p
  | .residualFactor =>
    let p := s!"Dense.ResidualFactor {training}"
    if !holds then return s!"∀ κ : ℝ, ¬ {p} κ"
    let some proof := residualFactorProof s | return "False"
    return s!"{p} {proof.term}"
  | .stepSizeStability => return signed s!"Dense.StepSizeStable {training}"
  | .recipe r =>
    let ident := (toExpr r).constName!.toString
    if !holds then return s!"equivalentRecipe network {ident} = false"
    if matchesRecipe s.network r then return s!"matchesRecipe network {ident} = true"
    let mapped := s!"(network.map (Recipe.layer {ident}))"
    return s!"matchesRecipe {mapped} {ident} = true ∧ Dense.TrainsAlike network {mapped}"

/-- The propositions to check alongside the literal data, including every proved verdict. -/
def expectedPropositions (s : Setup) : Except String (List (String × String)) := do
  let dim := s!"(Dim.fixed {s.input.length})"
  let mut props := [
    ("shape_checked", "valid network = true"),
    ("initialization_checked", s!"∀ (n : Nat), n ≠ 0 → ∀ x : Nat → ℝ, \
      HasMean (runLaw n network (MeasureTheory.Measure.dirac x)) \
      (vectorMeanSquare ((outputDim {dim} network).size n)) (meanSquareConstant network * \
      scale (totalMeanSquareExponent network) n * vectorMeanSquare ({dim}.size n) x)"),
    ("mean_square_checked",
      s!"initMeanSquareExponents network = {initMeanSquareExponents s.network}"),
    ("exponent_checked",
      s!"totalMeanSquareExponent network = ({totalMeanSquareExponent s.network})")]
  if let some sp := ScalarSpec.ofChain s.network then
    if let some r := scalarRecipe s.network then
      if sp.network = scalar r ∨ standardExplosion s then
        props := props ++ [("follows_checked", s!"Dense.Follows network {(toExpr r).constName!}")]
    props := props ++ [("scalar_checked", "Dense.IsScalar network spec")]
  if (factorSpec s.network).isSome then
    props := props ++ [("residualFactor_checked",
      "method.stability (-(((spec.limitCoef rate).k₂ + (spec.limitCoef rate).k₁) * \
        sample.1 ^ 2)) = residualFactor")]
  for v in verdicts s do
    if v.status == .proved then
      let some holds := v.holds | throw s!"missing polarity for {v.constraint.label}"
      let name := v.constraint.claimName holds
      unless v.claim.map (·.name) == some name do throw s!"wrong claim for {v.constraint.label}"
      let prop := verdictProposition s v.constraint holds
      props := props ++ [(name, prop)]
    else if v.claim.isSome then throw s!"unexpected claim for {v.constraint.label}"
  return props

/-- Elaborate these parameterized propositions before reading any certificate commands.
Only the trusted imports supply notation, instances and the predicates of the model. -/
def referenceSource (s : Setup) (props : List (String × String)) : String :=
  let pair := match s.input, s.target with
    | [_], [_] => ["def expected_sample (input target : ℚ) : ℝ × ℝ := (input, target)"]
    | _, _ => []
  "\n".intercalate (["module", "public import JaxHPLean.Jax",
    "@[expose] public noncomputable section", "namespace Reference",
    "open JaxHPLean JaxHPLean.FC JaxHPLean.RungeKutta JaxHPLean.Desiderata",
    "variable (network : Network) (method : Tableau) (rate : ℚ) (sample : ℝ × ℝ)",
    "variable (spec : ScalarSpec) (residualFactor : ℚ)"] ++ pair ++
    (props.map fun (name, prop) ↦ s!"def expected_{name} : Prop := {prop}") ++
    ["end Reference", ""])

/-- Substitute the certificate constants for the model parameters of a trusted reference. -/
def referenceBody : Expr → Expr
  | .lam name _ body _ =>
    (referenceBody body).instantiate1 (mkConst (`Generated ++ name))
  | body => body

/-- Check the full declaration inventory, data and proof types. Compare predicates before
reduction because unrelated Boolean tests can both reduce to true. Initialization alone
needs conversion to identify the inferred input dimension with the manifest dimension. -/
def bindingErrors (base env reference : Environment) (s : Setup)
    (props : List (String × String)) : List String := Id.run do
  let values := expectedValues s
  let sample := match s.input, s.target with
    | [_], [_] => ["sample"]
    | _, _ => []
  let names := (values.map Prod.fst ++ sample ++ props.map Prod.fst).map
    (fun n ↦ `Generated ++ n.toName)
  let mut errors := env.constants.foldStage2 (s := []) fun acc n decl ↦
    if base.contains n || names.contains n then acc else
    -- Use the same provenance map as Lean.Meta.isEqnThm? and exclude source declarations.
    let equation := (Meta.eqnsExt.getState env).mapInv.find? n
    let parent := (privateToUserName n).getPrefix
    let lifted := isPrivateName n && names.contains parent &&
      (env.find? parent).any (·.getUsedConstantsAsSet.contains n)
    if decl.isTheorem && (declRangeExt.find? env n).isNone &&
        (equation.any names.contains || lifted) then acc
    else s!"unexpected declaration: {n}" :: acc
  for (name, value) in values do
    let full := `Generated ++ name.toName
    unless (env.find? full).any (·.isDefinition) &&
        Kernel.isDefEqGuarded env {} (mkConst full) value do
      errors := s!"manifest mismatch: {name}" :: errors
  for name in sample ++ props.map Prod.fst do
    let actual := env.find? (`Generated ++ name.toName)
    let expected := reference.find? (`Reference ++ ("expected_" ++ name).toName)
    let matchesType : Bool := match actual, expected.bind (·.value?) with
      | some decl, some body =>
        let prop := referenceBody body
        if name == "sample" then
          decl.isDefinition && decl.value?.any (·.cleanupAnnotations == prop.cleanupAnnotations)
        else decl.isTheorem && decl.type.cleanupAnnotations == prop.cleanupAnnotations
      | _, _ => false
    unless matchesType do errors := s!"unexpected proposition: {name}" :: errors
  return errors.reverse

/-- Print the conventions, or check the certificate of a manifest and write its report. The exit
code is 0 if every claim is accepted, 1 if a check fails and 2 for bad arguments or a rejected
manifest. -/
unsafe def main (args : List String) : IO UInt32 := do
  if args == ["--conventions"] then
    IO.println conventionsJson.pretty
    return 0
  let some arguments := parseArguments args | IO.eprintln usage; return 2
  let setup ← match parseManifest (← IO.FS.readFile arguments.manifest) with
    | .ok setup => pure setup
    | .error e => IO.eprintln s!"rejected manifest: {e}"; return 2
  enableInitializersExecution
  initSearchPath (← findSysroot)
  let props ← match expectedPropositions setup with
    | .ok props => pure props
    | .error e => IO.eprintln e; return 1
  let source := certificateSource setup
  let trusted := referenceSource setup props
  let ctx := Parser.mkInputContext trusted "<reference>"
  let (header, _, messages) ← Parser.parseHeader ctx
  let (actual, _, _) ← Parser.parseHeader (Parser.mkInputContext source "<certificate>")
  unless header.raw == actual.raw do
    IO.eprintln "unexpected certificate imports"
    return 1
  let (base, messages) ← processHeader header {} messages ctx
  if messages.hasErrors then
    for msg in messages.toList do IO.eprintln (← msg.toString)
    return 1
  let (reference, refErrors) ← elaborate base trusted
  let (env, errors) ← elaborate base source
  let mut errors := refErrors ++ errors ++ bindingErrors base env reference setup props
  let mut declarations : Array Json := #[]
  let mut sound := errors.isEmpty
  let mut accepted : List String := []
  for claim in claims setup do
    let full := `Generated ++ claim.name.toName
    if env.contains full then
      let axioms ← axiomsOf env full
      if axioms.all allowedAxioms.contains then accepted := claim.name :: accepted
      else sound := false
      declarations := declarations.push <| Json.mkObj
        [("name", claim.name), ("axioms", toJson (axioms.map toString))]
    else
      sound := false
  let results := verdicts setup
  let mut entries := results.map (verdictToJson env setup accepted.contains)
  if sound then
    for v in results, entry in entries do
      unless reportMatches setup v entry do
        errors := errors ++ [s!"wrong report reference: {v.constraint.label}"]
        sound := false
  if sound then
    if let some path := arguments.emit then IO.FS.writeFile path source
  else entries := results.map (verdictToJson env setup (fun _ ↦ false))
  let cap := setup.method.orderConditions.length
  let report := Json.mkObj [
    ("schema", toJson schema),
    ("checked", sound),
    ("manifest", toManifest setup),
    ("verdicts", Json.arr entries.toArray),
    ("mean_square_exponents", toJson (initMeanSquareExponents setup.network)),
    ("optimizer_order", Json.mkObj [("order", setup.method.order),
      ("status", Status.diagnostic.name),
      ("reason", s!"Largest p up to {cap} whose classical order conditions hold. That they imply \
        the order of accuracy is not proved here.")]),
    ("declarations", Json.arr declarations),
    ("allowed_axioms", toJson (allowedAxioms.map toString)),
    ("errors", toJson errors)]
  match arguments.report with
  | some path => IO.FS.writeFile path (report.pretty ++ "\n")
  | none => IO.println report.pretty
  unless sound do
    for e in errors do IO.eprintln e
  return if sound then 0 else 1
