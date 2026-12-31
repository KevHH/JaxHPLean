/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Jax.Manifest
public import JaxHPLean.IR.DenseExponents
public import JaxHPLean.IR.FirstMovement
public import JaxHPLean.IR.ScalarModel

/-! Which constraints a declared setup meets.

Each constraint gets one verdict with one of three levels.

* proved: the verdict carries a Lean claim about the declared setup, and
  `scaling-certify` reports it only after the kernel accepted that claim.
* diagnostic: exponent arithmetic that a published criterion interprets. The
  criterion is not proved in this library.
* unknown: nothing is claimed.

Nothing here is trusted for a proved verdict except that the claim says what the
constraint means. The propositions are the desiderata of `Desiderata.lean`. -/

@[expose] public section

namespace JaxHPLean.Jax
open JaxHPLean.FC JaxHPLean.RungeKutta

/-- The level of a verdict: `proved` by a kernel-checked claim, `diagnostic` from exponent
arithmetic, or `unknown`. -/
inductive Status where
  | proved
  | diagnostic
  | unknown
  deriving DecidableEq

/-- The name of a status as written in the report and in the certificate. -/
def Status.name : Status → String
  | .proved => "proved"
  | .diagnostic => "diagnostic"
  | .unknown => "unknown"

/-- A declaration of the certificate. -/
structure Claim where
  /-- The name of the declaration inside the namespace `Generated`. -/
  name : String
  /-- The Lean source of the declaration, which the certificate joins with newlines. -/
  source : List String

/-- The snake-case name of a recipe, used as the label of its constraint. -/
def recipeName : Recipe → String
  | .standard => "standard"
  | .maximalUpdate => "maximal_update"
  | .neuralTangent => "neural_tangent"

/-- A question about the declared network, including the recipe being tested. -/
inductive Constraint where
  | recipe (r : Recipe)
  | stableInitialization
  | explosion
  | featureLearning
  | residualFactor
  | stepSizeStability

/-- The label shared by the report and the certificate for this question. -/
def Constraint.label : Constraint → String
  | .recipe r => recipeName r
  | .stableInitialization => "stable_initialization"
  | .explosion => "explosion"
  | .featureLearning => "feature_learning"
  | .residualFactor => "residual_factor"
  | .stepSizeStability => "step_size_stability"

/-- The certificate theorem for the indicated polarity of a constraint. -/
def Constraint.claimName (c : Constraint) (holds : Bool) : String :=
  c.label ++ if holds then "_holds" else "_fails"

/-- The answer to one constraint, with its status, its reason and, if proved, its claim. -/
structure Verdict where
  /-- The constraint this verdict answers. -/
  constraint : Constraint
  /-- `none` when the verdict is unknown. -/
  holds : Option Bool
  /-- Whether the answer is proved, diagnostic or unknown. -/
  status : Status
  /-- The explanation of the answer given in the report. -/
  reason : String
  /-- The certificate theorem that proves the answer; only proved verdicts have one. -/
  claim : Option Claim := none

/-- A proved verdict whose claim is the theorem `constraint.claimName holds`, stating
`statement` with proof `proof`. -/
def proved (constraint : Constraint) (holds : Bool) (reason statement proof : String) : Verdict :=
  let name := constraint.claimName holds
  { constraint, holds, status := .proved, reason
    claim := some ⟨name, [s!"theorem {name} :", s!"    {statement} :=", s!"  {proof}"]⟩ }

/-- A diagnostic verdict with the given answer and reason, and no claim. -/
def diagnostic (constraint : Constraint) (holds : Bool) (reason : String) : Verdict :=
  { constraint, holds, status := .diagnostic, reason }

/-- An unknown verdict: no answer and no claim, only the reason. -/
def unknown (constraint : Constraint) (reason : String) : Verdict :=
  { constraint, holds := none, status := .unknown, reason }

/-- The name of a recipe's constructor, as the certificate writes it after `.`. -/
def recipeIdent : Recipe → String
  | .standard => "standard"
  | .maximalUpdate => "maximalUpdate"
  | .neuralTangent => "neuralTangent"

/-! ## Networks with training theorems -/

/-- The recipe that the network follows in the sense of `Desiderata.Dense.Follows`: one
hidden identity layer, scalar input and output, up to rescaling the weights. -/
def scalarRecipe (net : Network) : Option Recipe := Recipe.all.find? fun r ↦
    sameScalings net (scalar r)

/-- The scalar model of `Desiderata.Dense.IsScalar` whose steps stay bounded, if the network
is one. The certificate proves `IsScalar` and `boundedSteps`. -/
def boundedSpec (net : Network) : Option ScalarSpec :=
  (ScalarSpec.ofChain net).filter (·.boundedSteps)

/-- The determinant of three successive limiting residuals on the repeated sample. -/
def residualTest (sp : ScalarSpec) (s : Setup) (x y : Rat) : Rat :=
  let r := ratResidual (sp.limitCoefRat s.rate) s.method x y
  r 0 * r 2 - r 1 * r 1

/-- With vanishing initial output, a nonzero determinant rules out a fixed factor. -/
def rulesOutResidualFactor (sp : ScalarSpec) (s : Setup) (x y : Rat) : Bool :=
  sp.outputExponent < 0 && residualTest sp s x y != 0

/-- The proof of `∀ κ, ¬ ResidualFactor` for a bounded scalar model, from the certificate. -/
def notResidualFactorProof : String :=
  "Dense.bounded_not_residual_factor scalar_checked (by decide +kernel) (by decide +kernel) \
    method rate\n    input target (by decide +kernel)"

/-- Bounded scalar models whose cross coefficient vanishes. -/
def factorSpec (net : Network) : Option ScalarSpec :=
  (boundedSpec net).filter fun sp ↦ sp.stepPowers.r < 0

/-- The exact residual factor at input `x` for the model returned by `factorSpec`. -/
def residualFactor (sp : ScalarSpec) (s : Setup) (x : Rat) : Rat :=
  let c := sp.limitCoefRat s.rate
  s.method.stabilityRat (-((c.k₂ + c.k₁) * (x * x)))

/-- The scalar sample's stability polynomial, stored as `residualFactor` in the certificate.
The zero sample takes priority and uses 0. A one-step fit proof also uses 0, so the factor claim
can use the polynomial while the stability proof uses a different factor. -/
def sampleFactor (s : Setup) : Option Rat := do
  let sp ← factorSpec s.network
  let ([x], [_]) := (s.input, s.target) | none
  return residualFactor sp s x

/-! ## One function per constraint -/

/-- Whether the network follows recipe `r`, always proved: it holds if its width exponents are
those of the recipe, also after rescaling the weights, and fails otherwise. -/
def recipeVerdict (s : Setup) (r : Recipe) : Verdict :=
  let c := Constraint.recipe r
  if matchesRecipe s.network r then
    proved c true "Every width exponent equals that of the recipe."
      s!"matchesRecipe network .{recipeIdent r} = true" "by decide +kernel"
  else if equivalentRecipe s.network r then
    let recipe := s!"network.map (Recipe.layer .{recipeIdent r})"
    proved c true "Rescaling the weights turns every width exponent into that of the recipe, and \
        the two networks compute the same values at every layer and every step."
      s!"matchesRecipe ({recipe}) .{recipeIdent r} = true ∧\n      \
        Dense.TrainsAlike network ({recipe})"
      "⟨by decide +kernel, Dense.rescaled_trains_alike (by decide +kernel)⟩"
  else
    proved c false "The width exponents differ from the recipe, also after rescaling the \
        weights. A constant factor counts towards one weight; moving it across a hidden layer \
        is not considered."
      s!"equivalentRecipe network .{recipeIdent r} = false" "by decide +kernel"

/-- Whether the initialization is stable (`Dense.StableInit`), always proved: `stableInit`
decides it and `Dense.stable_init_iff` turns the decision into the claim. -/
def initializationVerdict (s : Setup) : Verdict :=
  let c := Constraint.stableInitialization
  let stable := "Dense.StableInit network"
  if stableInit s.network then
    proved c true "The expected mean square of every hidden layer is the same at all widths, \
        and that of the output is bounded."
      stable "(Dense.stable_init_iff shape_checked).mpr (by decide +kernel)"
  else
    proved c false "The expected mean square of a hidden layer depends on the width, \
        or that of the output grows."
      s!"¬ {stable}"
      "fun h ↦ absurd ((Dense.stable_init_iff shape_checked).mp h) (by decide +kernel)"

/-- Whether removing unused stages and merging repeated stages leaves the SGD update. -/
def isSgd (s : Setup) : Bool := s.method.reduce = euler

/-- The standard-recipe explosion theorem needs SGD and a nonzero scalar input. -/
def standardExplosion (s : Setup) : Bool :=
  scalarRecipe s.network = some .standard && isSgd s && s.input != [0]

/-- Every final weight of the declared Runge–Kutta method is zero, so a step never changes the
weights. -/
def noUpdate (s : Setup) : Bool := s.method.b.all (· = 0)

/-- The reason the feature and residual factor verdicts give when `noUpdate` holds and no theorem
applies. -/
def noUpdateReason : String :=
  "All final Runge-Kutta weights are zero, so the method never updates the weights."

/-- Put before a diagnostic from the exponent criterion, which speaks of SGD: empty under SGD,
otherwise state the scope of the stage reduction test. -/
def sgdScope (s : Setup) : String :=
  if isSgd s then ""
  else "This prediction describes SGD only. Removing unused stages and merging repeated \
    stages did not identify the declared method as SGD. "

/-- A note for diagnostics outside the assumptions of the criterion. -/
def criterion (s : Setup) (theorems : String) : String :=
  s!"Exponent criterion of arXiv:2011.14522, {theorems}, not proved here. It is stated for tanh \
    and smoothed ReLU" ++ (if isSgd s then "." else " under SGD.")

/-- Whether the output explodes as the width grows. Proved for a bounded scalar model (fails), a
scalar model whose initial output grows and `standardExplosion` (both hold); otherwise a
diagnostic from the initial mean square or the exponent criterion, or unknown. -/
def explosionVerdict (s : Setup) : Verdict :=
  let c := Constraint.explosion
  let explodes := "Dense.Explodes network method rate sample"
  let bounded := "Dense.bounded_stays_bounded scalar_checked (by decide +kernel) _ _ _"
  if boundedSpec s.network |>.isSome then
    proved c false "No coefficient of a training step and not the initial output grows with the \
        width, so after any number of steps the output is bounded in probability."
      s!"Dense.StaysBounded network method rate sample ∧\n      ¬ {explodes}"
      s!"⟨{bounded},\n    ({bounded}).not_explodes⟩"
  else if (ScalarSpec.ofChain s.network).any (0 < ·.outputExponent) then
    proved c true "The initial output grows with the width, so after some number of steps the \
        output at some input leaves every bounded set as the width grows."
      explodes "Dense.growing_output_explodes scalar_checked (by decide +kernel) _ _ _"
  else if standardExplosion s then
    proved c true "At this fixed base rate the output at some input leaves every bounded set after \
        some number of steps, as the width grows."
      explodes
      "by rw [Dense.explodes_reduce, show method.reduce = euler by decide +kernel]\n     \
        exact Dense.sp_explodes follows_checked _ _\n       \
          (Rat.cast_ne_zero.mpr (show rate ≠ 0 by decide +kernel))\n       \
          (Rat.cast_ne_zero.mpr (show input ≠ 0 by decide +kernel))"
  else if !stableInit s.network then
    if (initMeanSquareExponents s.network).getLast?.any (· > 0) then
      diagnostic c true "The expected mean square of the output already grows with the width at \
        initialization. That the output itself does is not proved here."
    else unknown c "The exponent criterion needs a stable initialization."
  else if s.input.all (· = 0) then
    unknown c "The exponent criterion speaks of some training data. On a zero input no weight \
      moves."
  else
    let stable := abcStable s.network
    diagnostic c (!stable) (sgdScope s ++ (if stable then
        "Features and outputs stay bounded as the width grows. "
      else "For some training data features or outputs grow with the width at a fixed base rate. ")
      ++ criterion s "Theorem 3.3")

/-- Why the exponent criterion for the two training regimes does not apply, or `none`. -/
def regimeProblem (s : Setup) : Option String :=
  if s.network.dropLast.any (·.activation = .identity) then
    some "The exponent criterion excludes linear activations, and no theorem covers this setup."
  else if !abcStable s.network then
    some "The exponent criterion needs a stable parametrization."
  else if !abcNontrivial s.network then
    some (sgdScope s ++ "The setup fails the nontriviality test of the exponent criterion, \
      Theorem 3.4 of arXiv:2011.14522.")
  else none

/-- Whether training moves the hidden features by an amount that does not vanish as the width
grows. Proved on a scalar sample for a bounded scalar model or the scalings of `ReLU.network`
under SGD at input 1; otherwise a diagnostic from the exponent criterion, or unknown. -/
def featureVerdict (s : Setup) : Verdict :=
  let c := Constraint.featureLearning
  let moves := "Dense.FeaturesMove network method rate sample"
  let movement := "At the first step the mean squared movement of the hidden "
  let frozen := "Dense.bounded_features_frozen scalar_checked (by decide +kernel) \
    (by decide +kernel) _ _ _"
  let decided := "(Dense.bounded_features_move_iff scalar_checked (by decide +kernel) \
    (by decide +kernel)\n    method rate input target)"
  match boundedSpec s.network, s.input, s.target with
  | some sp, [x], [y] =>
    if sp.freezes then
      proved c false "Neither coefficient through which the hidden features move survives as the \
          width grows, so their mean squared movement vanishes at every step."
        s!"Dense.FeaturesFrozen network method rate sample ∧\n      ¬ {moves}"
        s!"⟨{frozen},\n    ({frozen}).not_move⟩"
    else if ratMovement (sp.limitCoefRat s.rate) s.method x y (1, 1, 0) != 0 then
      proved c true (movement ++ "features converges to a positive number.") moves
        s!"{decided}.mpr\n    (by decide +kernel)"
    else
      proved c false (movement ++ "features does not converge to a positive number on this sample.")
        s!"¬ {moves}" s!"fun h ↦ {decided}.mp h\n    (by decide +kernel)"
  | _, _, target =>
    let reluSgd := sameScalings s.network ReLU.network && isSgd s && s.input = [1]
    if let (true, [y]) := (reluSgd, target) then
      let moves := "Dense.ReluFeaturesMove network method rate sample"
      let relu := "Dense.relu_features_move_iff (net := network) (by decide +kernel) rate target"
      let unit :=
        "by\n    rw [Dense.relu_features_move_reduce, show method.reduce = euler by \
          decide +kernel,\n      \
          show sample = (1, (target : ℝ)) from\n        \
            congrArg (fun x : ℝ ↦ (x, (target : ℝ))) Rat.cast_one]\n    exact "
      if y != 0 then
        proved c true (movement ++ "preactivations converges to a positive number.") moves
          s!"{unit}({relu}).mpr\n      ⟨Rat.cast_ne_zero.mpr (by decide +kernel),\n       \
            Rat.cast_ne_zero.mpr (by decide +kernel)⟩"
      else
        proved c false (movement ++ "preactivations does not converge to a positive number on \
          this sample.")
          s!"¬ {moves}" s!"{unit}fun h ↦ (({relu}).mp h).2\n      \
            (Rat.cast_eq_zero.mpr (show target = 0 by decide +kernel))"
    else if noUpdate s then unknown c noUpdateReason
    else match regimeProblem s with
      | some problem => unknown c problem
      | none =>
        if featureExponent s.network != 0 then
          diagnostic c false
            (sgdScope s ++ "Features do not move as the width grows. " ++ criterion s "Theorem 3.6")
        else if s.input.all (· = 0) || s.target.all (· = 0) then
          unknown c "The exponent criterion speaks of some training data, not of a zero input or \
            a zero target."
        else diagnostic c true (sgdScope s ++ "Features move by a fixed amount for some training \
          data and some number of steps. " ++ criterion s "Theorem 3.6")

/-- The repeated sample has scalar input and target both equal to zero. -/
def zeroSample (s : Setup) : Bool := s.input == [0] && s.target == [0]

/-- A bounded scalar model starts with vanishing output and fits the sample in one
limiting step. -/
def oneStepFit (s : Setup) : Bool :=
  match boundedSpec s.network, s.input, s.target with
  | some sp, [x], [y] =>
    sp.outputExponent < 0 && ratResidual (sp.limitCoefRat s.rate) s.method x y 1 == 0
  | _, _, _ => false

/-- A factor below one in absolute value contracts the residual. -/
def contracts (κ : Rat) : Bool := -1 < κ && κ < 1

/-- The certificate proof of factor zero and stability after a one-step fit. -/
def fitProof : String :=
  "(Dense.bounded_fit scalar_checked (by decide +kernel) (by decide +kernel)\n    \
    method rate input target (by decide +kernel))"

/-- The argument for a specific residual multiplier in a training verdict. -/
inductive FactorProof where
  /-- The method's stability polynomial at the limiting coefficients. -/
  | polynomial (κ : Rat)
  /-- The zero sample has zero residual at every step. -/
  | zeroSample
  /-- A one-step fit leaves zero residual at every later step. -/
  | fit

/-- The exact multiplier used by this proof on the repeated sample. -/
def FactorProof.factor : FactorProof → Rat
  | .polynomial κ => κ
  | .zeroSample | .fit => 0

/-- The multiplier as it occurs in the certificate's residual factor claim. -/
def FactorProof.term : FactorProof → String
  | .polynomial _ => "residualFactor"
  | .zeroSample | .fit => "0"

/-- Choose a fixed residual factor, giving the zero sample priority over the polynomial. -/
def residualFactorProof (s : Setup) : Option FactorProof :=
  if zeroSample s then some .zeroSample
  else if let some κ := sampleFactor s then some (.polynomial κ)
  else if oneStepFit s then some .fit
  else none

/-- Choose a factor that decides stability. A noncontracting polynomial rules out stability
only when the sample determines the factor uniquely. Otherwise a fit can supply zero. -/
def stepSizeProof (s : Setup) : Option FactorProof := Id.run do
  if zeroSample s then return some .zeroSample
  if let (some sp, [x], [y]) := (factorSpec s.network, s.input, s.target) then
    let κ := residualFactor sp s x
    if contracts κ || y != 0 || (sp.outputExponent == 0 && x != 0) then
      return some (.polynomial κ)
  return if oneStepFit s then some .fit else none

/-- Prove that every limiting residual step uses the selected multiplier. -/
def FactorProof.residualFactorVerdict (proof : FactorProof) : Verdict :=
  let c := Constraint.residualFactor
  let claim := s!"Dense.ResidualFactor network method rate sample {proof.term}"
  match proof with
  | .zeroSample =>
    proved c true "On the zero sample the output at input 0 is 0 after every step, so the \
        residual is zero and every factor describes it."
      claim "by simpa [sample, input, target] using (Dense.zero_sample network method rate).1 0"
  | .polynomial κ =>
    proved c true s!"In the limit every step multiplies the residual on this sample by the fixed \
        number {κ}. This says nothing about whether the features move."
      claim
      "by rw [← residualFactor_checked]\n     exact Dense.bounded_residual_factor \
        scalar_checked (by decide +kernel) (by decide +kernel)\n       method rate sample"
  | .fit =>
    proved c true "In the limit the first step fits the sample and the residual stays zero \
        after every later step, so the factor 0 describes it. This says nothing about whether \
        the features move."
      claim s!"{fitProof}.1"

/-- Whether one fixed factor multiplies the limiting residual at every step. Proved when
`residualFactorProof` picks a factor (holds) or `rulesOutResidualFactor` excludes every factor
(fails); otherwise a diagnostic from the exponent criterion for the kernel regime, or unknown. -/
def residualFactorVerdict (s : Setup) : Verdict :=
  let c := Constraint.residualFactor
  if let some proof := residualFactorProof s then proof.residualFactorVerdict
  else match boundedSpec s.network, s.input, s.target with
    | some sp, [x], [y] =>
      if rulesOutResidualFactor sp s x y then
        proved c false "In the limit the residuals r0, r1, r2 on this sample after zero, one and \
            two steps have r0 r2 ≠ r1², so no fixed factor describes them."
          "∀ κ : ℝ, ¬ Dense.ResidualFactor network method rate sample κ" notResidualFactorProof
      else unknown c "The checker does not decide whether one factor describes the residual on \
        this sample."
    | _, _, _ =>
      if noUpdate s then unknown c noUpdateReason else
      match regimeProblem s with
      | some problem => unknown c problem
      | none =>
        if s.input.all (· = 0) || s.target.all (· = 0) then
          unknown c "The exponent criterion speaks of some training data, not of a zero input or \
            a zero target."
        else
          let kernel := featureExponent s.network > 0
          diagnostic c kernel (sgdScope s ++ (if kernel then
            "In the limit training is gradient descent with a fixed kernel. "
            else "For some training data no fixed kernel describes training. ") ++
            criterion s "Theorem 3.8")

/-- Prove or refute stability using the selected multiplier. -/
def FactorProof.stepSizeVerdict (proof : FactorProof) : Verdict :=
  let c := Constraint.stepSizeStability
  let stable := "Dense.StepSizeStable network method rate sample"
  match proof with
  | .fit =>
    proved c true "In the limit the first step fits the sample and the residual \
        stays zero, so the factor 0 proves step-size stability."
      stable s!"{fitProof}.2"
  | .zeroSample =>
    proved c true "On the zero sample the residual is zero at every step, so the factor 0 \
        proves step-size stability."
      stable "by simpa [sample, input, target] using (Dense.zero_sample network method rate).2"
  | .polynomial κ =>
    if contracts κ then
      proved c true s!"In the limit every step multiplies the residual by {κ}, which is below one \
          in absolute value."
        stable "by apply Dense.bounded_step_size_stable scalar_checked (by decide +kernel) \
          (by decide +kernel)\n     rw [residualFactor_checked]\n     \
          exact_mod_cast (show |residualFactor| < 1 by decide +kernel)"
    else
      proved c false s!"In the limit every step multiplies the residual by {κ}, which is not \
          below one in absolute value, so no factor below one in absolute value describes the \
          residual on this sample."
        s!"¬ {stable}"
        "by rw [Dense.bounded_step_size_stable_iff scalar_checked (by decide +kernel) \
          (by decide +kernel)\n       method rate sample, residualFactor_checked, not_lt]\n     \
          · exact_mod_cast (show 1 ≤ |residualFactor| by decide +kernel)\n     \
          · change (target : ℝ) ≠ 0 ∨ spec.outputExponent = 0 ∧ (input : ℝ) ≠ 0\n       \
            simp only [ne_eq, Rat.cast_eq_zero]\n       decide +kernel"

/-- Whether a fixed residual factor below one in absolute value describes training
(`Dense.StepSizeStable`). Proved from the factor that `stepSizeProof` picks, or refuted when
`rulesOutResidualFactor` excludes every factor; otherwise unknown. -/
def stepSizeVerdict (s : Setup) : Verdict :=
  let c := Constraint.stepSizeStability
  let stable := "Dense.StepSizeStable network method rate sample"
  if let some proof := stepSizeProof s then proof.stepSizeVerdict
  else if (sampleFactor s).isSome then
    unknown c "The target is zero and the initial output vanishes in the limit. The computed \
      factor alone cannot rule out a factor smaller in absolute value."
  else
    match boundedSpec s.network, s.input, s.target with
    | some sp, [x], [y] =>
      if rulesOutResidualFactor sp s x y then
        let refutation := Constraint.residualFactor.claimName false
        proved c false "In the limit no fixed factor describes the residual on this sample, so \
            none below one does."
          s!"¬ {stable}" s!"fun h ↦ Exists.elim h fun κ hk ↦ {refutation} κ hk.2"
      else unknown c "The checker does not decide whether one factor describes the residual on \
        this sample."
    | _, _, _ => unknown c "Step-size stability is proved only for a known fixed residual factor."

/-- All verdicts of a setup in report order: one per recipe, then initialization, explosion,
feature learning, residual factor and step-size stability. -/
def verdicts (s : Setup) : List Verdict :=
  Recipe.all.map (recipeVerdict s) ++ [initializationVerdict s, explosionVerdict s,
    featureVerdict s, residualFactorVerdict s, stepSizeVerdict s]

end JaxHPLean.Jax
