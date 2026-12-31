/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Jax.Verdict

/-! The certificate of a declared setup, as Lean source.

`certificateSource s` states the setup as literals and proves claims about them:
shape, initialization mean square, and the claim of every proved verdict. Nothing here
is trusted. The claims hold only if Lean accepts the source, which
`scaling-certify` checks in process and anyone can replay with `lake env lean`.
A wrong decision here makes a certificate fail. What remains to be read by a
person is that a claim says what the reason of its verdict says. -/

@[expose] public section

namespace JaxHPLean.Jax
open JaxHPLean.FC JaxHPLean.RungeKutta

/-- A dimension as a Lean term of the certificate. -/
def dimSource : Dim → String
  | .fixed d => s!"(.fixed {d})"
  | .width => ".width"

/-- A layer as an anonymous-constructor literal of the certificate. -/
def layerSource (l : Layer) : String :=
  s!"⟨{dimSource l.input}, {dimSource l.output}, .{activationName l.activation}, " ++
    s!"({l.forward}), ({l.initStd}), ({l.rateExponent})⟩"

/-- A tableau as an anonymous-constructor literal of the certificate, with rational rows. -/
def methodSource (T : Tableau) : String :=
  let row (c : List Rat) := "[" ++ ", ".intercalate (c.map toString) ++ "]"
  s!"⟨[{", ".intercalate (T.a.map row)}], {row T.b}⟩"

/-- The setup as literals, and the facts about its shape and initial mean square. -/
def setupClaims (s : Setup) : List Claim :=
  let net := s.network
  [⟨"network", ["def network : Network := [" ++ ",\n  ".intercalate (net.map layerSource) ++ "]"]⟩,
    ⟨"method", [s!"def method : Tableau := {methodSource s.method}"]⟩,
    ⟨"rate", [s!"def rate : ℚ := {s.rate}"]⟩,
    ⟨"shape_checked", ["theorem shape_checked : valid network = true := by decide +kernel"]⟩,
    ⟨"initialization_checked", [
      "theorem initialization_checked : ∀ (n : Nat), n ≠ 0 → ∀ x : Nat → ℝ,",
      "    HasMean (runLaw n network (MeasureTheory.Measure.dirac x))",
      s!"      (vectorMeanSquare ((outputDim (Dim.fixed {s.input.length}) network).size n))",
      "      (meanSquareConstant network * scale (totalMeanSquareExponent network) n *",
      s!"        vectorMeanSquare ((Dim.fixed {s.input.length}).size n) x) :=",
      "  fun n hn ↦ chain_initialization_fixed network _ (valid_chain shape_checked rfl).1 n hn",
      "    ((valid_chain shape_checked rfl).2 n hn)"]⟩,
    ⟨"mean_square_checked", ["/-- The running mean-square exponents at initialization. -/",
      s!"theorem mean_square_checked : initMeanSquareExponents network = \
        {initMeanSquareExponents net} :=",
      "  by decide +kernel"]⟩,
    ⟨"exponent_checked",
      [s!"theorem exponent_checked : totalMeanSquareExponent network = \
        ({totalMeanSquareExponent net}) :=",
          "  by decide +kernel"]⟩]

/-- A matching recipe can discharge scalar recognition only if its actual chain is the
chain of the emitted spec. The bridge checks that equality again in the kernel. -/
def scalarClaims (s : Setup) (sp : ScalarSpec) : List Claim :=
  let recipe := scalarRecipe s.network
  let reuse := recipe.any fun r ↦ sp.network = scalar r
  let follows := match recipe with
    | some r =>
      if reuse || standardExplosion s then
        [⟨"follows_checked", [s!"theorem follows_checked : Dense.Follows network \
          .{recipeIdent r} := by decide +kernel"]⟩]
      else []
    | none => []
  let proof := if reuse then "follows_checked.isScalar_of_network (by decide +kernel)"
    else "by decide +kernel"
  follows ++
    [⟨"spec", [s!"def spec : ScalarSpec := ⟨({sp.forward}), ({sp.initStd}), \
        ({sp.lrIn}), ({sp.lrOut})⟩"]⟩,
     ⟨"scalar_checked", ["theorem scalar_checked : Dense.IsScalar network spec :=",
        s!"  {proof}"]⟩]

/-- Bound each literal's elaboration cost. The alternating 1/3, −1/2 regression times out
at 256 entries under Lean's default budget and replays in pieces of 64. -/
def samplePieceSize : Nat := 64

/-- Named consecutive pieces for a sample vector too long for a single literal. -/
def vectorPieces (name : String) (xs : List Rat) : List (String × List Rat) := Id.run do
  if xs.length ≤ samplePieceSize then return []
  let mut rest := xs
  let mut pieces := []
  for i in [0 : (xs.length + samplePieceSize - 1) / samplePieceSize] do
    let (part, tail) := rest.splitAt samplePieceSize
    pieces := (s!"{name}_part{i}", part) :: pieces
    rest := tail
  return pieces.reverse

/-- Bind the complete input or target, concatenating its pieces in sample order. -/
def vectorClaims (name : String) (xs : List Rat) : List Claim :=
  let literal (n : String) (ys : List Rat) : Claim :=
    ⟨n, [s!"/-- Entries of the training {name}. -/", s!"def {n} : List ℚ := {ys}"]⟩
  match vectorPieces name xs with
  | [] => [⟨name, [s!"def {name} : List ℚ := {xs}"]⟩]
  | parts =>
    let body := " ++ ".intercalate (parts.map Prod.fst)
    parts.map (fun (n, ys) ↦ literal n ys) ++
      [⟨name, [s!"/-- The full training {name}. -/", s!"def {name} : List ℚ := {body}"]⟩]

/-- The full sample, with scalar training claims when both dimensions are one. -/
def sampleClaims (s : Setup) : List Claim :=
  match s.input, s.target with
  | [x], [y] =>
    [⟨"input", [s!"def input : ℚ := {x}"]⟩, ⟨"target", [s!"def target : ℚ := {y}"]⟩,
      ⟨"sample", ["def sample : ℝ × ℝ := (input, target)"]⟩] ++
    ((ScalarSpec.ofChain s.network).toList.flatMap (scalarClaims s)) ++
    if let some κ := sampleFactor s then
      [⟨"residualFactor", [s!"def residualFactor : ℚ := {κ}"]⟩,
        ⟨"residualFactor_checked", ["theorem residualFactor_checked :",
          "    method.stability (-(((spec.limitCoef rate).k₂ + (spec.limitCoef rate).k₁) *",
          "      sample.1 ^ 2)) = residualFactor :=",
          "  residualFactor_cast spec method rate input residualFactor (by decide +kernel)"]⟩]
    else []
  | _, _ => vectorClaims "input" s.input ++ vectorClaims "target" s.target

/-- The declarations of the certificate. -/
def claims (s : Setup) : List Claim :=
  setupClaims s ++ sampleClaims s ++ (verdicts s).filterMap (·.claim)

/-- The certificate, a module. With `audit` it ends by printing the axioms of each claim, for
a standalone replay; `scaling-certify` collects them itself. The separate library audit in
`Audit/Axioms.lean` imports private declarations and theorem bodies explicitly. -/
def certificateSource (s : Setup) (audit : Bool := true) : String :=
  let unproved := (verdicts s).filter (·.status ≠ .proved)
  let lines := ["module", "", "public import JaxHPLean.Jax", "",
      "-- Certificate of a declared setup. Written by scaling-certify from a JSON manifest.",
      "-- Real-arithmetic model. JAX lowering and PRNG realization are trusted boundaries.",
      "@[expose] public noncomputable section", "namespace Generated",
      "open JaxHPLean JaxHPLean.FC JaxHPLean.RungeKutta JaxHPLean.Desiderata", ""] ++
    (claims s).flatMap (·.source) ++
    (unproved.map fun v ↦ s!"-- NOT PROVED ({v.status.name}): {v.constraint.label}") ++
    ["end Generated"] ++
    (if audit then [""] ++ (claims s).map (s!"#print axioms Generated.{·.name}") else [])
  "\n".intercalate lines ++ "\n"

end JaxHPLean.Jax
