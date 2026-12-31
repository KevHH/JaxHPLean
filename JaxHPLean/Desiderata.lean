/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import Architect
public import JaxHPLean.Blueprint
public import JaxHPLean.DesiderataProofs
public import JaxHPLean.CompleteP.Examples.BilinearBlock
public import JaxHPLean.CompleteP.Model.AttentionInvariance
public import JaxHPLean.CompleteP.Attention.CausalTraining
public import JaxHPLean.CompleteP.Attention.AttentionCoordinates
public import JaxHPLean.CompleteP.Remainder.WholeGroupAnalytic
public import JaxHPLean.CompleteP.Remainder.FinalBiasLaziness
public import JaxHPLean.CompleteP.Remainder.WholeGroupBatchLimit
public import JaxHPLean.CompleteP.Weights.WeightTypical

public import JaxHPLean.MuP.LinearNetwork.Constraints
public import JaxHPLean.MuP.LinearNetwork.BoundedSteps
public import JaxHPLean.MuP.ScalarReLU.FirstStep
public import JaxHPLean.Networks.DenseStability
public import JaxHPLean.Networks.ConstrainedTraining

/-!
# The desiderata: what is defined, what is assumed, what is proved

This file is the one place to read what the library claims about the desiderata of a
parametrization. It has three parts: dense networks, the CompleteP transformer, and layers whose
weights are a linear function of fewer free parameters, such as tied, symmetric and equivariant
layers. The first two parts have the same sections.

* **Definitions.** Each desideratum is a `def … : Prop`. A definition claims nothing.
* **Assumptions.** The named conditions that theorems below take as hypotheses.
* **Proved**, **Refuted**, **Open.** Each theorem says which network meets or fails a
  desideratum, and under which assumptions. The open theorems live in the separate `Conjectures`
  library.

LeanArchitect tags the main entries with `@[blueprint]`. The label starts with `des:`
for a desideratum, `asm:` for an assumption, `thm:` for a proved result, `ref:` for a
refutation and `open:` for an open statement. `lake build JaxHPLean:blueprint Conjectures:blueprint`
exports both sets of tags and the dependencies Lean infers to `.lake/build/blueprint`.
LaTeX marks a `des:` definition `\leanok` when it is stated.
An `open:` node is an unproved theorem with a `sorry` proof. LeanBrowse marks it and every
result that uses it as not finished.
-/

@[expose] public section

noncomputable section
open MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology

/-! # Part I. Dense networks

A network is a width family `net : Network` of dense layers. `trained` is its declared
training: half squared error, the derivative of the loss in every weight, one learning
rate per layer and an explicit Runge–Kutta method `T` (`euler` is SGD) at a base rate `η`
that stays fixed as the width `n` grows. The desiderata for one hidden layer take every step
on one sample `d = (input, target)`. `TrainsAlike` allows a new sample at each step. -/
namespace JaxHPLean.Desiderata.Dense
open JaxHPLean.FC JaxHPLean.RungeKutta

/-! `z` is a draw of independent standard normal numbers for one hidden layer with scalar input
and output: one input weight and one output weight per hidden unit. The declared standard
deviations scale it. `StaysBounded`, `Explodes`, `FeaturesMove`, `FeaturesFrozen`,
`ResidualFactor` and `StepSizeStable` use such a draw, so they are meant for networks with one
hidden layer. `StableInit` and `TrainsAlike` apply to chains of every depth. -/

/-- The output at input `x` after `t` steps, from the draw `z`. -/
def output (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (t : ℕ) (x : ℝ) {n : ℕ}
    (z : MuP.Net n) : ℝ :=
  eval net n (trained net T η (fun _ ↦ (fun _ ↦ d.1, fun _ ↦ d.2)) n (scalarWeights z) t)
    (fun _ ↦ x) 0

/-- The mean squared movement of the first hidden layer, at input 1, in step `t`. -/
def movement (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (t : ℕ) {n : ℕ}
    (z : MuP.Net n) : ℝ :=
  let hidden := fun k ↦ eval (net.take 1) n
    (trained net T η (fun _ ↦ (fun _ ↦ d.1, fun _ ↦ d.2)) n (scalarWeights z) k) (fun _ ↦ 1)
  (∑ i : Fin n, (hidden (t + 1) i - hidden t i) ^ 2) / n

/-! ## Definitions -/

/-- Stable initialization. For every nonzero input, the expected mean square of every hidden
layer is one positive number at all widths, and that of the output is bounded over all
widths. -/
@[blueprint "des:dense-init" (title := /-- Stable initialization -/)
  (statement :=
    /-- For every nonzero input, the expected mean square of every hidden layer is one positive
    number at all widths $n \ge 1$, and that of the output is bounded over all widths
    $n \ge 1$. -/)]
def StableInit (net : Network) : Prop :=
  ∀ first, net.head? = some first → StableInitialization net first.input

/-- No explosion. After any number of steps and at every input, the output is bounded in
probability as the width grows. -/
@[blueprint "des:dense-bounded" (title := /-- No explosion -/)
  (statement :=
    /-- For one hidden layer with scalar input and output. After any number of steps and at every
        input, the output is bounded in probability
    as the width grows. -/)]
def StaysBounded (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∀ (t : ℕ) (x ρ : ℝ), 0 < ρ →
    ∃ M : ℝ, ∀ᶠ n in atTop, (MuP.drawLaw n).real {z | M ≤ |output net T η d t x z|} ≤ ρ

/-- Explosion. After some number of steps and at some input, for every bound `M`, the probability
that the output is at most `M` in absolute value tends to zero as the width grows. -/
@[blueprint "des:dense-explodes" (title := /-- Explosion -/)
  (statement :=
    /-- For one hidden layer with scalar input and output. After some number of steps, at some
    input, the output is larger in absolute value than any given bound with probability tending
    to one as the width grows. -/)]
def Explodes (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∃ t x, ∀ M : ℝ, Tendsto (fun n ↦ (MuP.drawLaw n).real {z | |output net T η d t x z| ≤ M})
    atTop (𝓝 0)

/-- Feature learning. The mean squared movement of the hidden features in the first step
converges in probability to a positive number. -/
@[blueprint "des:dense-features-move" (title := /-- Feature learning -/)
  (statement := /-- For one hidden layer with scalar input and output. The mean squared movement of
    the hidden features, measured at input 1, in the first step converges in probability to a
    positive number. -/)]
def FeaturesMove (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∃ m > (0 : ℝ), ∀ δ > (0 : ℝ),
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z | δ ≤ |movement net T η d 0 z - m|}) atTop (𝓝 0)

/-- Frozen features. The mean squared movement of the hidden features vanishes in
probability in every step. -/
@[blueprint "des:dense-features-frozen" (title := /-- Frozen features -/)
  (statement :=
    /-- For one hidden layer with scalar input and output. The mean squared movement of the hidden
        features, measured at input 1, vanishes in probability in every
    step. -/)]
def FeaturesFrozen (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∀ (t : ℕ), ∀ δ > (0 : ℝ),
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z | δ ≤ movement net T η d t z}) atTop (𝓝 0)

/-- Fixed residual factor. After every number `t` of steps, the residual on the sample is `κ ^ t`
times the initial residual, up to an error that vanishes in probability as the width
grows. -/
@[blueprint "des:dense-residual-factor" (title := /-- Fixed residual factor -/)
  (statement :=
    /-- For one hidden layer with scalar input and output. After every number $t$ of steps, the
        residual on the sample is $\kappa^t$ times the
    initial residual, up to an error that vanishes in probability as the width grows. This is
    about one sample only: it does not exclude feature learning
    (\cref{thm:residual-factor-allows-features}). -/)]
def ResidualFactor (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (κ : ℝ) : Prop :=
  ∀ (t : ℕ) (δ : ℝ), 0 < δ → Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
    δ ≤ |(output net T η d t d.1 z - d.2) - κ ^ t * (output net T η d 0 d.1 z - d.2)|}) atTop (𝓝 0)

/-- Step-size stability. The network has a fixed residual factor with `|κ| < 1`, so
that the residual shrinks geometrically. -/
@[blueprint "des:dense-step-size" (title := /-- Step-size stability -/)
  (statement :=
    /-- For one hidden layer with scalar input and output. The network has a fixed residual factor
    (\cref{des:dense-residual-factor}) with $|\kappa| < 1$. So, in the limit of large width and
    for a fixed number of steps, the residual shrinks geometrically. -/)]
def StepSizeStable (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∃ κ, |κ| < 1 ∧ ResidualFactor net T η d κ

attribute [blueprint "des:dense-same-training" (title := /-- Equivalent parametrizations -/)
  (statement :=
    /-- For chains of every depth. From every draw, under every Runge--Kutta method, rate and
    data, after every number of steps and on every input, the two networks compute the same
    values at every layer, at every width $n \ge 1$. -/)] TrainsAlike

/-! ## Assumptions -/

/-- The network follows a recipe: one hidden identity layer with scalar input and output,
whose width exponents are those of the recipe up to rescaling the weights. -/
@[blueprint "asm:dense-follows" (title := /-- The network follows a recipe -/)
  (statement :=
    /-- One hidden identity layer with scalar input and output, whose width exponents are
    those of the recipe up to rescaling the weights. This is decidable. -/)]
def Follows (net : Network) (r : FC.Recipe) : Prop := sameScalings net (scalar r) = true

instance (net : Network) (r : FC.Recipe) : Decidable (Follows net r) :=
  inferInstanceAs (Decidable (_ = _))

/-- The network is the scalar model `s` up to rescaling the weights. -/
@[blueprint "asm:dense-scalar" (title := /-- The network is a scalar model -/)
  (statement := /-- One hidden identity layer with scalar input and output, whose width
    exponents are those of the scalar model $s$ up to rescaling the weights. This is
    decidable. -/)]
def IsScalar (net : Network) (s : ScalarSpec) : Prop := sameScalings net s.network = true

instance (net : Network) (s : ScalarSpec) : Decidable (IsScalar net s) :=
  inferInstanceAs (Decidable (_ = _))

/-! ## Proved, for chains of every depth, identity or ReLU -/

@[blueprint "thm:dense-init" (title := /-- Stable initialization is decidable -/)
  (statement :=
    /-- A valid chain (\cref{def:valid}) meets \cref{des:dense-init} if and only if its width
    exponents pass the test \cref{def:dense-criterion}. -/)]
theorem stable_init_iff {net : Network} (hv : valid net = true) :
    StableInit net ↔ stableInit net = true := by
  constructor
  · intro h
    cases net with
    | nil => contradiction
    | cons first _ => exact (stable_initialization_iff hv rfl).mp (h first rfl)
  · exact fun hs _ hf ↦ (stable_initialization_iff hv hf).mpr hs

@[blueprint "thm:dense-rescaling" (title := /-- Rescaling leaves training unchanged -/)
  (statement := /-- Two chains whose layers agree up to rescaling the weights satisfy
    \cref{des:dense-same-training}. -/)]
theorem rescaled_trains_alike {net net' : Network} (h : sameScalings net net' = true) :
    TrainsAlike net net' :=
  rescaling_invariance h

/-- A recipe proves scalar recognition for any spec whose chain is the recipe's chain. -/
theorem Follows.isScalar_of_network {net : Network} {r : FC.Recipe} {s : ScalarSpec}
    (h : Follows net r) (e : s.network = scalar r) : IsScalar net s := by
  unfold IsScalar
  rw [e]
  exact h

/-- A recipe fixes the scalar model up to weight rescaling. -/
private theorem Follows.isScalar {net : Network} {r : FC.Recipe} (h : Follows net r) :
    IsScalar net (spec r) :=
  h.isScalar_of_network (spec_network r)

/-- At positive widths scalar training gives the declared output. -/
private theorem IsScalar.output_eq {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (T : Tableau) (η : ℝ) (d : ℝ × ℝ) {n : ℕ} (hn : n ≠ 0) (t : ℕ) (x : ℝ) (z : MuP.Net n) :
    output net T η d t x z = s.output T η d t x z :=
  (trains_as h T η d n hn z t x).1

/-- At input one scalar input weights give the declared feature movement. -/
private theorem IsScalar.movement_eq {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (T : Tableau) (η : ℝ) (d : ℝ × ℝ) {n : ℕ} (hn : n ≠ 0) (t : ℕ) (z : MuP.Net n) :
    movement net T η d t z = MuP.movement (s.weights T η d t z) (s.weights T η d (t + 1) z) := by
  simp only [movement, MuP.movement, fun k ↦ (trains_as h T η d n hn z k 1).2, one_mul]

/-- The declared features move exactly when the scalar input weights do. -/
private theorem IsScalar.features_move_iff {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (T : Tableau) (η : ℝ) (d : ℝ × ℝ) :
    FeaturesMove net T η d ↔ s.FeaturesMove T η d := by
  refine exists_congr fun _ ↦ and_congr_right fun _ ↦
    forall_congr' fun _ ↦ forall_congr' fun _ ↦ tendsto_congr' ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  simp only [h.movement_eq T η d hn]

/-- The network and its scalar model have the same fixed residual factors. -/
private theorem IsScalar.residualFactor_iff {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (T : Tableau) (η κ : ℝ) (d : ℝ × ℝ) :
    ResidualFactor net T η d κ ↔ s.ResidualFactor T η d κ := by
  refine forall_congr' fun _ ↦ forall_congr' fun _ ↦ forall_congr' fun _ ↦ tendsto_congr' ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  simp only [h.output_eq T η d hn]

/-- Explosion of a scalar output gives explosion of the declared output at the same input. -/
private theorem IsScalar.explodes {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    {T : Tableau} {η : ℝ} {d : ℝ × ℝ} (he : s.Explodes T η d) : Explodes net T η d := by
  obtain ⟨t, x, lim⟩ := he
  refine ⟨t, x, fun M ↦ (lim M).congr' ?_⟩
  filter_upwards [eventually_ne_atTop 0] with n hn
  simp only [h.output_eq T η d hn]

/-! ## Proved, for one hidden identity layer -/

@[blueprint "thm:sp-explodes" (title := /-- Standard parametrization explodes -/)
  (statement :=
    /-- A network that follows the standard recipe (\cref{asm:dense-follows}) satisfies
    \cref{des:dense-explodes} under SGD at a fixed nonzero rate, on a sample with nonzero input.
    The proof gives this after one step. -/)]
theorem sp_explodes {net : Network} (h : Follows net .standard) (η : ℝ) (d : ℝ × ℝ) (hη : η ≠ 0)
    (hx : d.1 ≠ 0) : Explodes net euler η d :=
  h.isScalar.explodes (FC.sp_explodes η d hη hx)

@[blueprint "thm:mup-features" (title := /-- Maximal update learns features -/)
  (statement :=
    /-- For a network that follows the maximal update recipe (\cref{asm:dense-follows}), under
    any Runge--Kutta method and at a rational rate $\eta$ and sample $(x, y)$,
    \cref{des:dense-features-move} holds if and only if the number \cref{def:first-movement} is
    not zero. This concerns the first step. For SGD the number is $(\eta x y)^2$. -/)]
theorem mup_features_move_iff {net : Network} (h : Follows net .maximalUpdate) (T : Tableau)
    (η x y : ℚ) : FeaturesMove net T η (x, y) ↔ T.firstMovement η x y ≠ 0 :=
  (h.isScalar.features_move_iff T η (x, y)).trans (FC.mup_features_move_iff T η x y)

@[blueprint "thm:nt-residual-factor" (title := /-- Neural tangent has a fixed residual factor -/)
  (statement :=
    /-- A network that follows the neural tangent recipe (\cref{asm:dense-follows}) satisfies
    \cref{des:dense-residual-factor} for any Runge--Kutta method and rate, on any sample $(x, y)$.
    The factor is the stability polynomial of the method at $-2\eta x^2$. -/)]
theorem nt_residual_factor {net : Network} (h : Follows net .neuralTangent) (T : Tableau) (η : ℝ)
    (d : ℝ × ℝ) : ResidualFactor net T η d (T.stability (-(2 * η * d.1 ^ 2))) := by
  exact (h.isScalar.residualFactor_iff T η _ d).mpr (FC.nt_residual_factor T η d)

@[blueprint "thm:nt-step-size" (title := /-- Exact step-size stability of neural tangent -/)
  (statement :=
    /-- For a network that follows the neural tangent recipe (\cref{asm:dense-follows}), on a
    sample $(x, y) \ne (0, 0)$, \cref{des:dense-step-size} holds exactly when the stability
    polynomial of the method at $-2\eta x^2$ is below one in absolute value. -/)]
theorem nt_step_size_stable_iff {net : Network} (h : Follows net .neuralTangent) (T : Tableau)
    (η : ℝ) (d : ℝ × ℝ) (hd : d ≠ (0, 0)) :
    StepSizeStable net T η d ↔ |T.stability (-(2 * η * d.1 ^ 2))| < 1 := by
  constructor
  · rintro ⟨κ, hκ, fixed⟩
    have factor := (h.isScalar.residualFactor_iff T η κ d).mp fixed
    rwa [← nt_factor_unique hd factor (FC.nt_residual_factor T η d)]
  · exact fun hs ↦ ⟨_, hs, nt_residual_factor h T η d⟩

@[blueprint "thm:euler-range" (title := /-- Stable range of SGD -/)
  (statement := /-- With $x$ the rate times the curvature, the factor of one step is below one in
    absolute value exactly when $0 < x < 2$. -/)]
theorem euler_range (x : ℝ) : |euler.stability (-x)| < 1 ↔ 0 < x ∧ x < 2 := euler_stable_iff x

@[blueprint "thm:heun-range" (title := /-- Stable range of Heun's method -/)
  (statement := /-- The same range as for SGD, $0 < x < 2$. -/)]
theorem heun_range (x : ℝ) : |heun.stability (-x)| < 1 ↔ 0 < x ∧ x < 2 := heun_stable_iff x

@[blueprint "thm:rk4-range" (title := /-- Stable range of RK4 -/)
  (statement := /-- Exactly $x > 0$ with $x^3 - 4x^2 + 12x < 24$, that is $x < 2.785\ldots$ -/)]
theorem rk4_range (x : ℝ) :
    |rk4.stability (-x)| < 1 ↔ 0 < x ∧ x ^ 3 - 4 * x ^ 2 + 12 * x < 24 := rk4_stable_iff x

@[blueprint "thm:residual-factor-allows-features"
  (title := /-- A fixed residual factor does not exclude feature learning -/)
  (statement := /-- Under the maximal update recipe, SGD at rate $1/2$ on the sample $(1, 1)$
    fits the sample in one step in the limit, so \cref{des:dense-residual-factor} holds with factor
    $0$, yet \cref{des:dense-features-move} holds. So \cref{des:dense-residual-factor} says how the
    residual on one sample evolves, not that training is lazy. -/)]
theorem residual_factor_allows_features :
    ResidualFactor (scalar .maximalUpdate) euler (1 / 2) (1, 1) 0 ∧
      FeaturesMove (scalar .maximalUpdate) euler (1 / 2) (1, 1) := by
  have h : Follows (scalar .maximalUpdate) .maximalUpdate := by decide
  constructor
  · apply (h.isScalar.residualFactor_iff _ _ _ _).mpr
    intro t δ hδ
    cases t with
    | zero =>
      simp only [pow_zero, one_mul, sub_self, abs_zero, not_le.mpr hδ, ofPred_false,
        measureReal_empty]
      exact tendsto_const_nhds
    | succ t =>
      have fit : (MuP.mupLimit (1 / 2) (fun _ ↦ (1, 1)) (t + 1)).2.2 = 1 := by
        induction t with
        | zero => rw [MuP.mupLimit_one]; norm_num
        | succ t ih =>
          unfold MuP.mupLimit at *
          rw [MuP.statsTrain]
          simp only [MuP.statsStep, ih]
          norm_num
      let s := spec .maximalUpdate
      have sgd {n : ℕ} (θ : MuP.Net n) (k : ℕ) :
          s.rkTrain euler (1 / 2) (1, 1) k θ = s.train (1 / 2) (fun _ ↦ (1, 1)) k θ := by
        induction k with
        | zero => rfl
        | succ k ih =>
          rw [ScalarSpec.rkTrain, euler_step, ih, add_sub_cancel, ScalarSpec.train]
      dsimp only [s] at sgd
      have lim := (mup_training_certificate (scalar .maximalUpdate) (by rfl)
        (1 / 2) (fun _ ↦ (1, 1)) (t + 1) 1 hδ).2
      simpa only [ScalarSpec.output, ScalarSpec.weights, sgd, prediction, fit, one_mul,
        zero_pow (Nat.succ_ne_zero t), zero_mul, sub_zero] using lim
  · have move := (mup_features_move_iff h euler (1 / 2) 1 1).mpr (by
      norm_num [Tableau.firstMovement, euler, combineQuad, stagesQuad, RungeKutta.dot,
        firstField, addQuad])
    simpa using move

/-! ## Proved, for every parametrization of one hidden identity layer whose steps stay bounded

`s : ScalarSpec` gives the width exponents of one hidden identity layer with scalar input and
output and input weights of unit scale. `ScalarSpec.boundedSteps` says that none of the seven
coefficients through which the width enters a training step, nor the initial output, grows
with the width. The maximal update and neural tangent recipes pass, the standard one fails.
These results hold under every explicit Runge–Kutta method. -/

@[blueprint "thm:bounded-steps-bounded" (title := /-- Bounded steps keep the output bounded -/)
  (statement := /-- A network that is a scalar model (\cref{asm:dense-scalar}) whose steps stay
    bounded satisfies \cref{des:dense-bounded}, under every Runge--Kutta method, rate and
    sample. -/)]
theorem bounded_stays_bounded {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : StaysBounded net T η d := by
  intro t x ρ hρ
  obtain ⟨M, hM⟩ := ScalarSpec.bounded_of hs T η d t x ρ hρ
  refine ⟨M, ?_⟩
  filter_upwards [eventually_ne_atTop 0, hM] with n hn hbound
  simpa only [h.output_eq T η d hn] using hbound

@[blueprint "thm:bounded-steps-frozen" (title := /-- When the features freeze -/)
  (statement := /-- A network that is a scalar model (\cref{asm:dense-scalar}) whose steps stay
    bounded and in which neither the coefficient $a_2$ nor $r$ survives as the width grows
    satisfies \cref{des:dense-features-frozen}, under every Runge--Kutta method, rate and
    sample. -/)]
theorem bounded_features_frozen {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (hf : s.freezes = true) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) :
    FeaturesFrozen net T η d := by
  intro t δ hδ
  refine (ScalarSpec.frozen_of hs hf T η d t δ hδ).congr' ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  simp only [h.movement_eq T η d hn]

@[blueprint "thm:bounded-steps-features" (title := /-- Feature learning is decidable -/)
  (statement := /-- For a network that is a scalar model (\cref{asm:dense-scalar}) whose steps
    stay bounded and whose initial output vanishes as the width grows, under any Runge--Kutta
    method and at a rational rate and sample $(x, y)$, \cref{des:dense-features-move} holds if
    and only if the rational limit of the first movement is not zero. -/)]
theorem bounded_features_move_iff {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (h0 : s.outputExponent < 0) (T : Tableau) (η x y : ℚ) :
    FeaturesMove net T η (x, y) ↔ ratMovement (s.limitCoefRat η) T x y (1, 1, 0) ≠ 0 :=
  (h.features_move_iff T η (x, y)).trans (ScalarSpec.features_move_iff_rat hs h0 T η x y)

@[blueprint "thm:bounded-steps-residual-factor" (title := /-- A fixed residual factor -/)
  (statement := /-- Suppose a scalar model (\cref{asm:dense-scalar}) has bounded steps and
    the sum of the two learning-rate exponents and twice the forward exponent is negative.
    For every method and rate, on every sample $(x,y)$, \cref{des:dense-residual-factor} holds with
    the stability polynomial evaluated at $-(k_2 + k_1)x^2$, where $k_2$ and $k_1$ are the
    limiting kernel coefficients. -/)]
theorem bounded_residual_factor {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (hr : s.lrIn + s.lrOut + 2 * s.forward < 0)
    (T : Tableau) (η : ℝ) (d : ℝ × ℝ) :
    ResidualFactor net T η d
      (T.stability (-(((s.limitCoef η).k₂ + (s.limitCoef η).k₁) * d.1 ^ 2))) :=
  (h.residualFactor_iff T η _ d).mpr (ScalarSpec.residualFactor_of hs hr T η d)

@[blueprint "thm:bounded-steps-stable" (title := /-- A contracting factor gives stability -/)
  (statement := /-- Under the hypotheses of \cref{thm:bounded-steps-residual-factor}, if the factor
    is below one in absolute value, then \cref{des:dense-step-size} holds. -/)]
theorem bounded_step_size_stable {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (hr : s.lrIn + s.lrOut + 2 * s.forward < 0)
    (T : Tableau) (η : ℝ) (d : ℝ × ℝ)
    (small : |T.stability (-(((s.limitCoef η).k₂ + (s.limitCoef η).k₁) * d.1 ^ 2))| < 1) :
    StepSizeStable net T η d :=
  ⟨_, small, bounded_residual_factor h hs hr T η d⟩

@[blueprint "thm:bounded-steps-stable-iff" (title := /-- When the factor decides stability -/)
  (statement := /-- Under the hypotheses of \cref{thm:bounded-steps-residual-factor}, suppose the
    target is nonzero, or the initial output exponent is zero and the input is nonzero.
    Then \cref{des:dense-step-size} holds exactly when the factor is below one in absolute
    value. -/)]
theorem bounded_step_size_stable_iff {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (hr : s.lrIn + s.lrOut + 2 * s.forward < 0)
    (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (hd : d.2 ≠ 0 ∨ s.outputExponent = 0 ∧ d.1 ≠ 0) :
    StepSizeStable net T η d ↔
      |T.stability (-(((s.limitCoef η).k₂ + (s.limitCoef η).k₁) * d.1 ^ 2))| < 1 := by
  refine ⟨?_, bounded_step_size_stable h hs hr T η d⟩
  rintro ⟨κ, hκ, fixed⟩
  have factor := (h.residualFactor_iff T η κ d).mp fixed
  rwa [← bounded_factor_unique hs hd factor (ScalarSpec.residualFactor_of hs hr T η d)]

@[blueprint "ref:bounded-steps-residual-factor" (title := /-- No fixed factor -/)
  (statement := /-- For a network that is a scalar model (\cref{asm:dense-scalar}) whose steps
    stay bounded and whose initial output vanishes as the width grows, under any Runge--Kutta
    method and at a rational rate and sample: if the rational limits $r_0, r_1, r_2$ of the
    residual after zero, one and two steps satisfy $r_0 r_2 \ne r_1^2$, then
    \cref{des:dense-residual-factor} fails for every factor. -/)]
theorem bounded_not_residual_factor {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (h0 : s.outputExponent < 0) (T : Tableau) (η x y : ℚ)
    (hk : ratResidual (s.limitCoefRat η) T x y 0 * ratResidual (s.limitCoefRat η) T x y 2 ≠
      ratResidual (s.limitCoefRat η) T x y 1 ^ 2) (κ : ℝ) :
    ¬ ResidualFactor net T η (x, y) κ := by
  rw [h.residualFactor_iff]
  apply ScalarSpec.not_residualFactor hs h0
  have cast (t : ℕ) := ratStatsTrain_cast (s.limitCoefRat η) T x y t (1, 1, 0)
  simp only [limitCoefRat_cast, Rat.cast_one, Rat.cast_zero] at cast
  simp only [cast]
  unfold ratResidual at hk
  exact_mod_cast hk

@[blueprint "thm:bounded-steps-fit" (title := /-- A residual fitted in one step stays fitted -/)
  (statement := /-- For a network that is a scalar model (\cref{asm:dense-scalar}) whose steps
    stay bounded and whose initial output vanishes as the width grows, under any Runge--Kutta
    method and at a rational rate and sample: if the rational limit of the residual after one
    step is zero, then \cref{des:dense-residual-factor} holds with factor $0$, and so
    \cref{des:dense-step-size} holds. -/)]
theorem bounded_fit {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (h0 : s.outputExponent < 0) (T : Tableau) (η x y : ℚ)
    (fit : ratResidual (s.limitCoefRat η) T x y 1 = 0) :
    ResidualFactor net T η (x, y) 0 ∧ StepSizeStable net T η (x, y) := by
  suffices fixed : ResidualFactor net T η (x, y) 0 from
    ⟨fixed, 0, by simp, fixed⟩
  rw [h.residualFactor_iff]
  apply ScalarSpec.residualFactor_of_fit hs h0
  have cast := ratStatsTrain_cast (s.limitCoefRat η) T x y 1 (1, 1, 0)
  simp only [limitCoefRat_cast, Rat.cast_one, Rat.cast_zero] at cast
  simp only [cast]
  unfold ratResidual at fit
  exact_mod_cast fit

@[blueprint "thm:zero-sample" (title := /-- The zero sample -/)
  (statement := /-- For every chain, method and rate, on the sample $(0, 0)$ the output at
    input $0$ stays $0$. So \cref{des:dense-residual-factor} holds with every factor, and
    \cref{des:dense-step-size} holds. -/)]
theorem zero_sample (net : Network) (T : Tableau) (η : ℝ) :
    (∀ κ, ResidualFactor net T η (0, 0) κ) ∧ StepSizeStable net T η (0, 0) := by
  suffices fixed : ∀ κ, ResidualFactor net T η (0, 0) κ from
    ⟨fixed, 0, by simp, fixed 0⟩
  intro κ t δ hδ
  simp [output, eval, evalFrom_zero, not_le.mpr hδ]

@[blueprint "thm:growing-output-explodes" (title := /-- A growing initial output explodes -/)
  (statement := /-- A network that is a scalar model (\cref{asm:dense-scalar}) whose initial
    output grows with the width satisfies \cref{des:dense-explodes}, under every Runge--Kutta
    method, rate and sample. -/)]
theorem growing_output_explodes {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (h0 : 0 < s.outputExponent) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Explodes net T η d :=
  h.explodes (ScalarSpec.explodes_of h0 T η d)

@[blueprint "thm:mup-bounded" (title := /-- Maximal update stays bounded -/)
  (statement :=
    /-- A network that follows the maximal update recipe (\cref{asm:dense-follows}) satisfies
    \cref{des:dense-bounded}, under any Runge--Kutta method, rate and sample. -/)]
theorem mup_stays_bounded {net : Network} (h : Follows net .maximalUpdate) (T : Tableau) (η : ℝ)
    (d : ℝ × ℝ) : StaysBounded net T η d := by
  exact bounded_stays_bounded h.isScalar spec_mup_boundedSteps T η d

@[blueprint "thm:nt-bounded" (title := /-- Neural tangent stays bounded -/)
  (statement :=
    /-- A network that follows the neural tangent recipe (\cref{asm:dense-follows}) satisfies
    \cref{des:dense-bounded}, under any Runge--Kutta method, rate and sample. -/)]
theorem nt_stays_bounded {net : Network} (h : Follows net .neuralTangent) (T : Tableau) (η : ℝ)
    (d : ℝ × ℝ) : StaysBounded net T η d := by
  exact bounded_stays_bounded h.isScalar spec_nt_boundedSteps T η d

@[blueprint "thm:nt-frozen" (title := /-- Neural tangent features are frozen -/)
  (statement :=
    /-- A network that follows the neural tangent recipe (\cref{asm:dense-follows}) satisfies
    \cref{des:dense-features-frozen}, under any Runge--Kutta method, rate and sample. -/)]
theorem nt_features_frozen {net : Network} (h : Follows net .neuralTangent) (T : Tableau) (η : ℝ)
    (d : ℝ × ℝ) : FeaturesFrozen net T η d := by
  exact bounded_features_frozen h.isScalar spec_nt_boundedSteps (by decide) T η d

/-! ## Proved, for one hidden ReLU layer -/

/-- The preactivations of the first layer at input one, after `t` steps. -/
def preactivations (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (t : ℕ) {n : ℕ}
    (z : MuP.Net n) : ℕ → ℝ :=
  eval ((net.take 1).map fun l ↦ { l with activation := .identity }) n
    (trained net T η (fun _ ↦ (fun _ ↦ d.1, fun _ ↦ d.2)) n (scalarWeights z) t) (fun _ ↦ 1)

/-- The mean squared movement of the first-layer preactivations, at input one, in step `t`. -/
def preMovement (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (t : ℕ) {n : ℕ}
    (z : MuP.Net n) : ℝ :=
  (∑ i : Fin n, (preactivations net T η d (t + 1) z i - preactivations net T η d t z i) ^ 2) / n

/-- Feature learning for one ReLU layer: the movement of the preactivations in the first
step of the declared training converges in probability to a positive number. -/
@[blueprint "des:relu-features-move" (title := /-- Feature learning, one ReLU layer -/)
  (statement := /-- For one hidden layer with scalar input and output. The mean squared
    movement of the hidden preactivations, measured at input 1, in the first step of the
    declared training converges in probability to a positive number. -/)]
def ReluFeaturesMove (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∃ m > (0 : ℝ), ∀ δ > (0 : ℝ),
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z | δ ≤ |preMovement net T η d 0 z - m|}) atTop (𝓝 0)

/-- Explosion is unchanged when stages unused by the final update are removed. -/
theorem explodes_reduce (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) :
    Explodes net T η d ↔ Explodes net T.reduce η d := by
  simp only [Explodes, output, trained_reduce]

/-- Removing unused stages leaves the first ReLU preactivation movement unchanged. -/
theorem relu_features_move_reduce (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) :
    ReluFeaturesMove net T η d ↔ ReluFeaturesMove net T.reduce η d := by
  simp only [ReluFeaturesMove, preMovement, preactivations, trained_reduce]

/-- Rescaling the first layer preserves its preactivations at input one. -/
private theorem relu_pre {net : Network} (h : sameScalings net ReLU.network = true)
    (η y : ℝ) {n : ℕ} (hn : n ≠ 0) (z : MuP.Net n) (t : ℕ) (i : Fin n) :
    preactivations net euler η (1, y) t z i =
      trained ReLU.network euler η (fun _ ↦ (fun _ ↦ 1, fun _ ↦ y)) n
        (scalarWeights z) t 0 i 0 := by
  rw [trained_rescaled h euler η _ hn]
  cases net with
  | nil => contradiction
  | cons a ls =>
    have head : a.input = .fixed 1 ∧ a.output = .width := by
      simp [sameScalings, ReLU.network, Layer.sameScaling] at h
      exact h.2.1.1.1.1
    simp [preactivations, eval, evalFrom, Layer.eval, head.1, head.2, Dim.size,
      Activation.eval, exponentAt, ReLU.network]
    erw [Finset.card_univ, Fintype.card_fin]
    simp

/-- Reading the active weights turns the dense input gradient into the scalar ReLU update. -/
private theorem relu_input_step (η y : ℝ) {n : ℕ} (w : Params) (i : Fin n) :
    let θ : MuP.Net n := fun j ↦ (w 0 j 0, w 1 0 j)
    (w + trainField ReLU.network n η (fun _ ↦ 1, fun _ ↦ y) w) 0 i 0 =
      (ReLU.step η y θ i).1 := by
  intro θ
  let read := fun v : Params ↦ fun j : Fin n ↦ (v 0 j 0, v 1 0 j)
  have loss (v : Params) : trainLoss ReLU.network n (fun _ ↦ 1, fun _ ↦ y) v =
      ReLU.loss (read v) y := by
    change (∑ j : Fin 1, (eval ReLU.network n v (fun _ ↦ 1) j - y) ^ 2) / 2 = _
    rw [Fin.sum_univ_one, Fin.val_zero]
    simp [ReLU.loss, eval, evalFrom, ReLU.network, Layer.eval, Dim.size, scalarWeights, read]
  have input (t : ℝ) : read (w.set 0 i 0 t) = Function.update θ i (t, w 1 0 i) := by
    funext j
    by_cases hj : j = i <;> simp [read, θ, Params.set, hj, ← Fin.ext_iff]
  simp only [Pi.add_apply, trainField, loss, input, ReLU.step]
  simp [θ, exponentAt, ReLU.network, scale, zpow_ofNat, Real.sq_sqrt, sub_eq_add_neg]

/-- The declared first preactivation movement is the scalar ReLU movement. -/
private theorem relu_movement {net : Network} (h : sameScalings net ReLU.network = true)
    (η y : ℝ) {n : ℕ} (hn : n ≠ 0) (z : MuP.Net n) :
    preMovement net euler η (1, y) 0 z =
      MuP.movement (ReLU.init z) (ReLU.step η y (ReLU.init z)) := by
  let w := trained ReLU.network euler η (fun _ ↦ (fun _ ↦ 1, fun _ ↦ y)) n (scalarWeights z) 0
  have start : (fun i : Fin n ↦ (w 0 i 0, w 1 0 i)) = ReLU.init z := by
    funext i
    simp [w, trained, exponentAt, ReLU.network, scale, scalarWeights, ReLU.init,
      zpow_neg, zpow_ofNat, Real.sq_sqrt, div_eq_mul_inv, mul_comm]
  unfold preMovement MuP.movement
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [relu_pre h η y hn, trained, euler_step, relu_input_step, relu_pre h η y hn, ← start]

@[blueprint "thm:relu-pre-limit" (title := /-- The limit of the ReLU preactivation movement -/)
  (statement := /-- For a network equal to the one-hidden-layer ReLU network under maximal update
    up to rescaling the weights, trained by SGD on the sample $(1, y)$ at rate $\eta$, the mean
    squared movement of the first-layer preactivations in the first step of its own training
    converges in probability to $\eta^2 y^2 / 2$. -/)]
theorem relu_pre_movement_limit {net : Network} (h : sameScalings net ReLU.network = true)
    (η y : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (MuP.drawLaw n).real
      {z | δ ≤ |preMovement net euler η (1, y) 0 z - η ^ 2 * y ^ 2 / 2|}) atTop (𝓝 0) := by
  refine (ReLU.feature_learning η y hδ).congr' ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  simp only [relu_movement h η y hn]

@[blueprint "thm:relu-features" (title := /-- One ReLU layer learns features -/)
  (statement :=
    /-- For a network equal to the one-hidden-layer ReLU network under maximal update up to
    rescaling the weights, trained by SGD on the sample $(1, y)$, \cref{des:relu-features-move}
    holds exactly when the rate and the target are not zero, because the limit is
    $\eta^2 y^2/2$ (\cref{thm:relu-pre-limit}). -/)]
theorem relu_features_move_iff {net : Network} (h : sameScalings net ReLU.network = true)
    (η y : ℝ) : ReluFeaturesMove net euler η (1, y) ↔ η ≠ 0 ∧ y ≠ 0 := by
  let X := fun (n : ℕ) (z : MuP.Net n) ↦ preMovement net euler η (1, y) 0 z
  have lim (δ : ℝ) (hδ : 0 < δ) :
      Tendsto (fun n ↦ (MuP.drawLaw n).real {z | δ ≤ |X n z - η ^ 2 * y ^ 2 / 2|})
        atTop (𝓝 0) := relu_pre_movement_limit h η y hδ
  constructor
  · rintro ⟨m, hm, moves⟩
    have ne := (draw_limit_unique (X := X) lim moves).trans_ne hm.ne'
    exact ⟨fun e ↦ ne (by simp [e]), fun e ↦ ne (by simp [e])⟩
  · rintro ⟨hη, hy⟩
    exact ⟨_, by positivity, lim⟩

/-! ## The definitions exclude each other as their names say -/

@[blueprint "thm:bounded-not-explodes" (title := /-- Bounded excludes explosion -/)
  (statement := /-- \cref{des:dense-bounded} and \cref{des:dense-explodes} never hold together. -/)]
theorem StaysBounded.not_explodes {net : Network} {T : Tableau} {η : ℝ} {d : ℝ × ℝ}
    (h : StaysBounded net T η d) : ¬ Explodes net T η d := by
  rintro ⟨t, x, escapes⟩
  obtain ⟨M, bound⟩ := h t x (1 / 2) (by norm_num)
  have rare := (escapes M).eventually (gt_mem_nhds (by norm_num : (0 : ℝ) < 1 / 2))
  obtain ⟨n, hA, hB⟩ := (bound.and rare).exists
  exact not_cover hA hB fun z ↦ le_total M |output net T η d t x z|

@[blueprint "thm:frozen-not-move" (title := /-- Frozen excludes feature learning -/)
  (statement := /-- \cref{des:dense-features-frozen} and \cref{des:dense-features-move} never hold
    together. -/)]
theorem FeaturesFrozen.not_move {net : Network} {T : Tableau} {η : ℝ} {d : ℝ × ℝ}
    (h : FeaturesFrozen net T η d) : ¬ FeaturesMove net T η d := by
  rintro ⟨m, hm, moves⟩
  refine rare_not_cover (h 0 _ (half_pos hm)) (moves _ (half_pos hm)) fun _ _ ↦
    or_iff_not_imp_left.mpr fun hz ↦ ?_
  simp only [mem_ofPred_eq, le_abs] at hz ⊢
  exact Or.inr (by linarith)

end JaxHPLean.Desiderata.Dense

/-! # Part II. The transformer under CompleteP

Dey et al., "Don't be lazy: CompleteP enables compute-efficient deep transformers",
arXiv:2505.01618v4, Section 6, ask for three properties of the α = 1 recipe in Table 1.
The model is a pre-LN causal transformer trained by AdamW on cross-entropy. Many results
concern the first step on one token with a binary vocabulary (`binaryShape`).

* Desideratum 1, stable initialization. Proved here for the whole transformer.
* Desideratum 2, each residual branch moves the stream by order η/depth.
  Two upper bounds hold at every training time. For attention, outside an
  event of probability at most `4 (5/8)^N`, the root mean square change since
  initialization of the stream after the branch, on a fixed incoming stream, is
  at most an explicit cap divided by the depth ratio. The cap does not depend
  on the depth and grows with the sum of the absolute rates so far. For the
  output biases of any MLP, installing those of the next step moves each
  coordinate of the block output by at most a constant times the absolute rate
  of that step over the depth ratio. A whole MLP has an upper bound at the
  first step on one token, for rates in `(0, 1]`. Two-sided bounds hold at the
  first step on one labelled token for attention and MLP. The squared scale
  printed in the paper is refuted for attention.
* Desideratum 3, no parameter subset is lazy (Eq. 4). The paper's own bilinear
  argument is proved. On the transformer the literal "any subset" form is
  refuted, and every whole branch is shown nonlinear at finite size. For the
  weight tensors of the last MLP, with its input LayerNorm held fixed, a
  fixed-rate lower bound on the branch output is proved in this form: the
  probability tends to zero that a draw has active hidden units and yet misses
  the bound (`weights_remainder_lower`). Activity is not proved to be typical.
  A lower bound at the logits for the last whole MLP, with its LayerNorm, is
  left open: see `FixedRateFeatureLearning`.

The Gaussian initialization `standardLaw s r v` has shape `s` and base variance `v`.
`depthRatio r s` is depth over base depth. `rms` and `meanSquare` average over coordinates.
For a path `f : ℝ → ι → ℝ` of outputs along the segment from old to new weights, `tangent f`
is its derivative at 0, `netChange f = f 1 - f 0` and `remainder f = netChange f - tangent f`. -/
namespace JaxHPLean.Desiderata.CompleteP
open Transformer Transformer.BranchSignal

/-! ## Assumptions -/

/-- Along the sequence of binary shapes, the width (the number of channels) and the depth
both tend to infinity. -/
@[blueprint "asm:grows" (title := /-- Width and depth grow -/)
  (statement := /-- Along the sequence of binary shapes, width and depth both tend to infinity. -/)]
def Grows (heads dims layers : ℕ → ℕ+) : Prop :=
  Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) : ℝ))
    atTop atTop ∧ Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop

/-- The AdamW moment parameters satisfy `0 ≤ β₁ < √β₂` and `0 < β₂ < 1`. -/
@[blueprint "asm:adamw" (title := /-- AdamW moment parameters -/)
  (statement :=
    /-- $0 \le \beta_1 < \sqrt{\beta_2}$ and $0 < \beta_2 < 1$. Needed only for bounds that
    hold at every training time. -/)]
structure Moments (β₁ β₂ : ℝ) : Prop where
  nonneg : 0 ≤ β₁
  pos : 0 < β₂
  lt_one : β₂ < 1
  ratio : β₁ < Real.sqrt β₂

/-- The hidden units of the last MLP are active on the draw: the average of `relu (y j) ^ 4` over
them is at least `c₄`, where `y j` is the preactivation. It is not proved to hold with high
probability. -/
@[blueprint "asm:hidden-active" (title := /-- Hidden units are active -/)
  (statement := /-- A condition on the draw: the average of $\mathrm{relu}(y_j)^4$ over the hidden
    units of the last MLP is at least $c_4$, where $y_j$ is the preactivation. The activation is
    the squared ReLU, so this bounds the second moment of the activations from below. It is NOT
    proved to hold with high probability. -/)]
def ActiveUnits {h d L : ℕ+} (r : Recipe) (θ : Weights (binaryShape h d L)) (sl : Fin h → ℝ)
    (u : Fin 2) (c₄ : ℝ) : Prop :=
  c₄ ≤ average fun j ↦ relu (unitY r θ sl u (finalLayer (binaryShape h d L)) j) ^ 4

/-! ## Definitions -/

/-- Desideratum 1, stable initialization: as width and depth grow at a fixed sequence length and
vocabulary, for every `δ > 0` the probability of `initializationFailure` tends to zero. -/
@[blueprint "des:completep-1" (title := /-- Desideratum 1: stable initialization -/)
  (statement :=
    /-- As width and depth grow at a fixed sequence length and vocabulary, for every $\delta >
    0$ the probability of \cref{def:init-failure} tends to zero: that at some position the mean
    square of the stream leaves $[v/8, 13v/4]$ after some number of branches, or that some logit
    reaches size $\delta$. -/)]
def Desideratum1 (r : Recipe) (v : ℝ≥0) : Prop :=
  ∀ (T : ℕ) (shape : ℕ → Shape) (vocab : ℕ+), (∀ k, (shape k).vocab = vocab) →
    Tendsto (fun k ↦ (Fintype.card (Channel (shape k)) : ℝ)) atTop atTop →
    Tendsto (fun k ↦ ((shape k).layers : ℝ)) atTop atTop →
    ∀ δ > (0 : ℝ), ∀ (sl : (k : ℕ) → Fin (shape k).heads → ℝ)
      (tokens : (k : ℕ) → Fin T → Token (shape k)),
    Tendsto (fun k ↦ (standardLaw (shape k) r v).real
      (initializationFailure r v δ (sl k) (tokens k))) atTop (𝓝 0)

/-- Desideratum 2, upper half, for attention. Outside an event of probability at most
`4 (5 / 8) ^ N`, at every training time and for all data, rates and incoming streams, the root
mean square change of the stream after the branch since initialization, on a fixed incoming
stream, is at most `causalMovementCap` over the depth ratio. -/
@[blueprint "des:completep-2-upper" (title := /-- Desideratum 2, upper half, attention -/)
  (statement :=
    /-- Fix an attention branch and a sequence length before the draw. Outside an event of
    probability at most $4(5/8)^N$, with $N$ the width, the following holds at every training
    time, for all data, rate schedules and incoming streams, with zero weight decay. With the
    incoming stream held fixed, the root mean square change since initialization of the stream
    after the branch is at most an explicit cap (\cref{def:causal-cap}) over the depth ratio.
    The cap does not depend on the depth, but it grows with the summed absolute rates and the
    sequence length. -/)]
def Desideratum2Upper (r : Recipe) (v : ℝ≥0) (ε finalε β₁ β₂ : ℝ) : Prop :=
  ∀ (s : Shape) (l : Layer s) (T : ℕ),
    let C := 8 * Real.sqrt ((v : ℝ) * r.baseWidth)
    (standardLaw s r v).real {θ | ∃ (B U : ℕ+) (sl : Fin s.heads → ℝ)
      (inputs targets : ℕ → Batch s B U) (rate : ℕ → ℝ) (k : ℕ) (x : Stream s T) (t : Fin T),
      causalMovementCap r s T (trainingBudget β₁ β₂ rate k) C / depthRatio r s <
        trainedAttentionMovement r θ sl inputs targets rate ε finalε β₁ β₂ k l x t} ≤
      4 * (5 / 8 : ℝ) ^ Fintype.card (Channel s)

/-- Desideratum 2 for the first AdamW step on one token: for some `p, lo, hi, window > 0`, at
every rate in `(0, window]` and along every sequence of binary shapes that grows, with
probability tending to one at least a fraction `p` of the channels after the chosen branch change
by between `η lo / d` and `η hi / d`, where `d` is the depth ratio. -/
@[blueprint "des:completep-2" (title := /-- Desideratum 2 for the first step on one token -/)
  (statement :=
    /-- First AdamW step on one token with target class $0$, a binary vocabulary and zero weight
    decay. There are $p, \mathrm{lo}, \mathrm{hi}, w > 0$ such that, at every fixed rate $0 <
    \eta \le w$ and fixed $\beta_1, \beta_2 < 1$, along every sequence of shapes whose width and
    depth grow (\cref{asm:grows}) and for one branch chosen for each shape before the draw, with
    probability tending to one at least a fraction $p$ of the channels of the stream after the
    branch changes, in absolute value, by between $\eta\,\mathrm{lo}/d$ and
    $\eta\,\mathrm{hi}/d$. The incoming stream is held fixed and $d$ is the depth ratio. The
    constants do not depend on the shape, the rate, the layer or the $\beta$. -/)]
def Desideratum2 (r : Recipe) (v : ℝ≥0) (ε finalε : ℝ)
    (branch : (s : Shape) → Layer s → ResidualGroup s) : Prop :=
  ∃ p > (0 : ℝ), ∃ lo > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ window > (0 : ℝ),
    ∀ {η β₁ β₂ : ℝ}, η ∈ Ioc 0 window → β₁ < 1 → β₂ < 1 →
    ∀ (heads dims layers : ℕ → ℕ+), Grows heads dims layers →
    ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
    Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
      {θ | coordinateFraction r θ (sl k) (u k) (branch _ (l k)) η ε finalε β₁ β₂ lo hi < p})
      atTop (𝓝 0)

/-- Desideratum 2 as printed, lower half, for attention, in a weak form: at all large sizes, with
probability at least `ρ`, some data, rates, incoming stream and two training times with budgets
at most `R` make `L` times the mean squared change of the stream after the branch at least
`c`. -/
@[blueprint "des:completep-2-printed" (title := /-- Desideratum 2 as printed -/)
  (statement :=
    /-- The lower half of the printed scale $\frac1N\|\Delta h\|^2 \in \Theta(1/L)$, for
    attention, with zero weight decay and in a weak form. There are a sequence length, a budget
    bound $R$ (\cref{def:training-budget}) and $c, \rho > 0$ such that, along every sequence of
    shapes whose width and depth tend to infinity and for every choice of one layer for each
    shape, at all large sizes with probability at least $\rho$ some data, rates, incoming stream
    and two training times with budgets at most $R$ make $L$ times the mean squared change of
    the stream after that branch, on the same incoming stream, at least $c$. -/)]
def Desideratum2Printed (r : Recipe) (v : ℝ≥0) (ε finalε β₁ β₂ : ℝ) : Prop :=
  ∃ T : ℕ, ∃ R ≥ (0 : ℝ), ∃ c > (0 : ℝ), ∃ ρ > (0 : ℝ), ∀ shape : ℕ → Shape,
    Tendsto (fun n ↦ (Fintype.card (Channel (shape n)) : ℝ)) atTop atTop →
    Tendsto (fun n ↦ ((shape n).layers : ℝ)) atTop atTop →
    ∀ l : (n : ℕ) → Layer (shape n), ∀ᶠ n in atTop, let s := shape n
      ρ ≤ (standardLaw s r v).real {θ | ∃ (B U : ℕ+) (sl : Fin s.heads → ℝ)
        (inputs targets : ℕ → Batch s B U) (rate : ℕ → ℝ) (i j : ℕ) (x : Stream s T) (t : Fin T),
        trainingBudget β₁ β₂ rate i ≤ R ∧ trainingBudget β₁ β₂ rate j ≤ R ∧ c ≤ (s.layers : ℝ) *
          meanSquare (trainedAttentionAt r θ sl inputs targets rate ε finalε β₁ β₂ j (l n) x t -
            trainedAttentionAt r θ sl inputs targets rate ε finalε β₁ β₂ i (l n) x t)}

/-- The two logits along the update of a group of parameters, from the old weights at 0
to the new ones at 1. -/
abbrev LogitPath := (h d L : ℕ+) → Weights (binaryShape h d L) → (Fin h → ℝ) → Fin 2 →
  ℝ → Fin 2 → ℝ

/-- Desideratum 3 for the update `path` of a group of parameters: for some `c > 0`, along every
sequence of binary shapes that grows, the probability tends to zero that the Taylor remainder of
the two logits along the update is at most `c` times the tangent, in root mean square. -/
@[blueprint "des:completep-3" (title := /-- Desideratum 3: no lazy group of parameters -/)
  (statement :=
    /-- For a given update of a group of parameters: there is $c > 0$ such that, along every
    sequence of binary shapes whose width and depth grow, the probability tends to zero that the
    Taylor remainder of the two logits along the update is at most $c$ times the tangent, in
    root mean square over the two logits. A group that does not move the logits fails this,
    because both sides are zero. The paths used below are the first AdamW step at a fixed rate,
    on one token with target class $0$, a binary vocabulary and zero weight decay. -/)]
def Desideratum3 (r : Recipe) (v : ℝ≥0) (path : LogitPath) : Prop :=
  ∃ c > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+), Grows heads dims layers →
    ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
    Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
      {θ | rms (remainder (path _ _ _ θ (sl k) (u k))) ≤
        c * rms (tangent (path _ _ _ θ (sl k) (u k)))}) atTop (𝓝 0)

/-! ## Proved -/

/-! ### The recipe and the optimizer -/

/-- AdamW trajectories agree after any positive per-coordinate change of raw
coordinates, provided rates, epsilons, decay and both moments are transformed
together. The gradient oracle is arbitrary. -/
@[blueprint "thm:adamw-rescaling" (title :=
    /-- AdamW does not see a change of raw coordinates -/)
  (statement := /-- Choose a number $c_i > 0$ for each coordinate. Multiply its scale by $c_i$,
    divide its initial weight and its rates by $c_i$, multiply its first moment, its $\epsilon$ and
    its decay by $c_i$, and its second moment by $c_i^2$. Then, after every number of steps of
    \cref{def:adamw-train} and for every gradient function, the new weights and moments are the old
    ones changed in the same way. So the weights that the network sees are the same. -/)
  (proof := /-- One step commutes with the change of coordinates, since the second moment enters
    through its square root. Induction over the steps does the rest. -/)]
theorem adamw_reparametrization {ι : Type*} (β₁ β₂ : ℝ) (group : ℕ → ι → AdamW.Group)
    (scale c : ι → ℝ) (hc : ∀ i, 0 < c i) (gradient : ℕ → (ι → ℝ) → ι → ℝ)
    (initial : ι → AdamW.State) (t : ℕ) :
    AdamW.train β₁ β₂ (fun k i ↦ AdamW.rescaleGroup (c i) (group k i)) (fun i ↦ c i * scale i)
      gradient (fun i ↦ AdamW.rescale (c i) (initial i)) t =
      fun i ↦ AdamW.rescale (c i) (AdamW.train β₁ β₂ group scale gradient initial t i) :=
  AdamW.train_rescale β₁ β₂ group scale c hc gradient initial t

/-- The training loss is continuously differentiable in all weights, so the
`deriv`-based `Transformer.gradient` is its true partial derivative. -/
@[blueprint "thm:loss-contdiff" (title := /-- The loss is continuously differentiable -/)
  (statement := /-- The training loss \cref{def:transformer-loss} is a continuously differentiable
    function of all weights, for every shape, batch and sequence length. So the derivatives that
    training uses exist. -/)
  (proof := /-- The square of the ReLU is continuously differentiable, also at zero, and every other
    part of the model is continuously differentiable. -/)]
theorem loss_is_C1 {s : Shape} {B T : ℕ+} (r : Recipe) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) : ContDiff ℝ 1 (fun θ ↦ loss r θ sl inputs targets) :=
  loss_contDiff r sl inputs targets

/-- Key biases never train: softmax cancels a common shift of all visible
scores. No statement may demand movement of every individual tensor. -/
@[blueprint "thm:key-bias" (title := /-- Key biases never train -/)
  (statement := /-- In training with \cref{def:transformer-train}, from any initial weights, on any
    data and with any rates, every bias of a key projection keeps its initial value at every step,
    and its moments stay $0$. So no true statement can ask every tensor to move. -/)
  (proof := /-- A key bias adds the same number to all scores that a query sees, and the softmax
    does not change. So its gradient is $0$ at all weights, and biases have no weight decay. -/)]
theorem key_bias_never_moves {s : Shape} {B T : ℕ+} (r : Recipe) (initial : Weights s)
    (sl : Fin s.heads → ℝ) (inputs targets : ℕ → Batch s B T) (rate : ℕ → ℝ)
    (ε finalε decay β₁ β₂ : ℝ) (l : Layer s) (i : Channel s) (t : ℕ) :
    train r initial sl inputs targets rate ε finalε decay β₁ β₂ t (.attnBias l .key i) =
      ⟨initial (.attnBias l .key i), 0, 0⟩ :=
  keyBias_train r initial sl inputs targets rate ε finalε decay β₁ β₂ l i t

/-! ### Desideratum 1. Stable initialization -/

/-- Finite-size bound. `initializationFailure` is the event that, for some
position and some attention or MLP prefix, hidden mean square leaves `[v/8, 13v/4]`,
or that some logit has magnitude at least `δ`. The bound can exceed one at small sizes. -/
@[blueprint "thm:init-bound" (title := /-- Failure probability at finite size -/)
  (statement := /-- For $v > 0$, $\delta > 0$, $T$ tokens, a vocabulary of size $V$ and $K = v N_0$,
    the failure event \cref{def:init-failure} has probability at most
    \[ T \Bigl( \frac8N + \frac{8 L_0^2 (T K^2 + 6 K^3)}{L v} \Bigr)
       + T V\, \frac{v N_0^2}{N \delta^2} . \]
    At small sizes this bound can be larger than one. -/)
  (proof := /-- Add the bound of \cref{lem:hidden-mean-square} over the positions, and Chebyshev's
    inequality with \cref{lem:initial-logit} over the logits. -/)]
theorem stable_initialization_bound {s : Shape} {T : ℕ} (r : Recipe) (v : ℝ≥0) (hv : 0 < (v : ℝ))
    (δ : ℝ) (pos : 0 < δ) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s) :
    let N := (Fintype.card (Channel s) : ℝ)
    let K := (v : ℝ) * r.baseWidth
    (standardLaw s r v).real (initializationFailure r v δ sl tokens) ≤
      T * (8 / N + 8 * r.baseDepth ^ 2 * (T * K ^ 2 + 6 * K ^ 3) / (s.layers * (v : ℝ))) +
      (T * (s.vocab : ℝ)) * ((v : ℝ) * r.baseWidth ^ 2 / (N * δ ^ 2)) :=
  full_initialization_bound r v hv δ pos sl tokens

/-- The failure probability tends to zero along every path on which width and
depth both grow, at fixed sequence length and vocabulary. -/
@[blueprint "thm:init-limit" (title := /-- Failure probability tends to zero -/)
  (statement := /-- Along every sequence of shapes with a fixed vocabulary size whose width and
    depth both tend to infinity, at a fixed sequence length, $v > 0$ and $\delta > 0$, the
    probability of \cref{def:init-failure} tends to zero. This concerns initialization only. -/)]
theorem stable_initialization {T : ℕ} (shape : ℕ → Shape) (vocab : ℕ+)
    (fixed : ∀ k, (shape k).vocab = vocab)
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (shape k)) : ℝ)) atTop atTop)
    (deep : Tendsto (fun k ↦ ((shape k).layers : ℝ)) atTop atTop) (r : Recipe)
    (v : ℝ≥0) (hv : 0 < (v : ℝ)) (δ : ℝ) (pos : 0 < δ)
    (sl : (k : ℕ) → Fin (shape k).heads → ℝ) (tokens : (k : ℕ) → Fin T → Token (shape k)) :
    Tendsto (fun k ↦ (standardLaw (shape k) r v).real
      (initializationFailure r v δ (sl k) (tokens k))) atTop (𝓝 0) :=
  full_initialization_limit shape vocab fixed wide deep r v hv δ pos sl tokens

@[blueprint "thm:completep-1" (title := /-- Desideratum 1 holds -/)
  (statement :=
    /-- \cref{des:completep-1} holds for the whole transformer, at every positive base variance.
    This concerns initialization only. -/)]
theorem desideratum1 (r : Recipe) (v : ℝ≥0) (hv : 0 < (v : ℝ)) : Desideratum1 r v :=
  fun _ shape vocab fixed wide deep δ pos sl tokens ↦
    stable_initialization shape vocab fixed wide deep r v hv δ pos sl tokens

/-! ### Desideratum 2. Residual updates of order η / depth -/

/-- Upper bound at every training time, for a whole attention branch chosen
before the draw. Outside an event of probability at most `4 (5/8)^N`, the local
RMS change from initialization is at most `causalMovementCap / depthRatio`, with
the cap evaluated at the `trainingBudget` of the steps so far: a constant in the
betas times the sum of the absolute rates. This holds for every minibatch
history, rate schedule, time and incoming stream. Zero decay. -/
@[blueprint "thm:attention-upper" (title :=
    /-- Attention moves by at most a budget-dependent constant over depth -/)
  (statement := /-- Fix an attention branch and a sequence length before the draw, with $v > 0$,
    positive $\epsilon$, $0 \le \beta_1 < \sqrt{\beta_2}$, $0 < \beta_2 < 1$ and zero weight decay.
    Outside an event of probability at most $4 (5/8)^N$, the movement \cref{def:attention-movement}
    is at most $M(\rho_k, C)/d$ with $C = 8 \sqrt{v N_0}$. This holds at once for all batch sizes
    and data, all slopes of the attention scores, all rate schedules, all numbers $k$ of steps, all
    incoming streams and all positions. The bound grows with the budget $\rho_k$
    (\cref{def:training-budget}), that is with the sum of the absolute rates so far. -/)
  (proof := /-- By \cref{lem:gaussian-operator} the four projection matrices have operator norm at
    most $C$ outside the event. Then \cref{lem:training-budget} and \cref{lem:causal-perturbation}
    give the bound, without further randomness. -/)]
theorem attention_update_upper {s : Shape} (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (l : Layer s) (T : ℕ)
    {ε finalε β₁ β₂ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (hb : 0 ≤ β₁) (hb₂ : 0 < β₂)
    (hb₂1 : β₂ < 1) (hβ : β₁ < Real.sqrt β₂) :
    let C := 8 * Real.sqrt ((v : ℝ) * r.baseWidth)
    (standardLaw s r v).real {θ | ∃ (B U : ℕ+) (sl : Fin s.heads → ℝ) (inputs targets : ℕ →
        Batch s B U)
      (rate : ℕ → ℝ) (k : ℕ) (x : Stream s T) (t : Fin T),
      causalMovementCap r s T (trainingBudget β₁ β₂ rate k) C / depthRatio r s <
        trainedAttentionMovement r θ sl inputs targets rate ε finalε β₁ β₂ k l x t} ≤
      4 * (5 / 8 : ℝ) ^ Fintype.card (Channel s) :=
  gaussian_causal_training_bound r v hv l T he hf hb hb₂ hb₂1 hβ

@[blueprint "thm:completep-2-upper" (title := /-- Desideratum 2, upper half, holds for attention -/)
  (statement :=
    /-- \cref{des:completep-2-upper} holds for each attention branch, with $v > 0$, positive
    $\epsilon$ and zero weight decay, under \cref{asm:adamw}. -/)]
theorem desideratum2_upper (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε β₁ β₂ : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) (m : Moments β₁ β₂) : Desideratum2Upper r v ε finalε β₁ β₂ :=
  fun _ l T ↦ attention_update_upper r v hv l T he hf m.nonneg m.pos m.lt_one m.ratio

/-- Upper bound at every training time for the output biases of any MLP, on
any data: inserting the next trained bias tensor moves each coordinate of the
block output by at most a constant times `|rate| / depthRatio`. Deterministic,
for every initialization. -/
@[blueprint "thm:mlp-bias-upper" (title :=
    /-- Output biases of an MLP, upper bound at every step -/)
  (statement := /-- Train with \cref{def:transformer-train} from any initial weights, on any data,
    with positive $\epsilon$, $0 \le \beta_1 < \sqrt{\beta_2}$ and $0 < \beta_2 < 1$. At step $k$,
    put the new output biases of one MLP into the weights before the step. Then every coordinate of
    the output of that layer, on any fixed incoming stream, changes by at most $|\eta_k|\, K_\beta /
    d$, with $K_\beta$ as in \cref{lem:adamw-displacement}. This concerns the output biases only.
    Nothing here is random. -/)
  (proof := /-- The output bias enters the stream with the factor $1/d$, has the learning-rate
    factor $1$ and has no weight decay. -/)]
theorem mlp_bias_update_upper {s : Shape} {B T : ℕ+} (r : Recipe) (initial : Weights s)
    (sl : Fin s.heads → ℝ) (inputs targets : ℕ → Batch s B T) (rate : ℕ → ℝ)
    (ε finalε decay β₁ β₂ : ℝ) (hε : 0 < ε) (hb : 0 ≤ β₁) (hv : 0 < β₂)
    (hv1 : β₂ < 1) (hβ : β₁ < Real.sqrt β₂) (k : ℕ) (l : Layer s) (x : Stream s T) (t i) :
    let state := train r initial sl inputs targets rate ε finalε decay β₁ β₂
    let θ := fun p ↦ (state k p).weight
    let b := fun j ↦ (state (k + 1) (.downBias l j)).weight
    |block r (replaceDownBias θ l b) sl l x t i - block r θ sl l x t i| ≤
      |rate k| * (AdamW.momentCap β₁ β₂ / (1 - β₁)) / depthRatio r s :=
  bias_movement_bound r initial sl inputs targets rate ε finalε decay β₁ β₂ hε hb hv hv1 hβ
    k l x t i

/-- Upper bound for a whole MLP at the first step, any vocabulary and label:
the raw branch output moves by at most `K η` in RMS for every `0 < η ≤ 1` and
all `β₁, β₂ < 1`, outside probability `8 (5/8)^N + C / N`. The residual stream
sees this divided by depth. -/
@[blueprint "thm:mlp-upper" (title := /-- A whole MLP, upper bound at the first step -/)
  (statement := /-- With $v > 0$ and positive $\epsilon$ there are constants $K > 0$ and $C$, which
    depend only on the base model, $v$ and the two $\epsilon$, such that for every shape and
    vocabulary, every token, target and layer the following holds outside an event of probability at
    most $8 (5/8)^N + C/N$. In the first step of AdamW on that one token with zero weight decay, for
    all base rates $0 < \eta \le 1$ and all $\beta_1, \beta_2 < 1$ at once, the unscaled output of
    the whole MLP, on its initial incoming stream, changes by at most $K \eta$ in root mean square.
    In the stream this is divided by $d$. -/)
  (proof := /-- The initial matrices have bounded operator norm by \cref{lem:gaussian-operator}. The
    learned input normalization is the delicate part, and \cref{lem:norm-moment} controls it. -/)]
theorem mlp_update_upper (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) :
    ∃ K > (0 : ℝ), ∃ C : ℝ, ∀ (s : Shape) (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s),
      (standardLaw s r v).real {θ | let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
        ∃ η ∈ Ioc (0 : ℝ) 1, ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
          let θ₁ := fun p ↦
              (RepeatedTraining.run (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ target)
            ε finalε β₁ β₂ 1 η p).weight
          η * K < rms (mlp θ₁ l (normalize r θ₁ (.mlp l) x) -
              mlp θ l (normalize r θ (.mlp l) x))} ≤
            8 * (5 / 8 : ℝ) ^ Fintype.card (Channel s) + C / Fintype.card (Channel s) :=
  gaussian_singleton_mlp_upper r v hv he hf

/-- Two-sided bound for a whole MLP chosen before the draw, first step, one
token with binary target zero, zero decay. `coordinateFraction` is the share of
the branch's local residual channels, incoming stream held fixed, whose change
lies in `[η lo / d, η hi / d]`. One draw covers every rate in `(0, w]`. -/
@[blueprint "thm:mlp-two-sided" (title :=
    /-- An MLP moves by the rate over the depth, first step -/)
  (statement := /-- For $v > 0$ and positive $\epsilon$ there are $p, \mathrm{lo}, \mathrm{hi}, w >
    0$, which do not depend on the shape, such that the following holds. Along every sequence of
    binary shapes whose width and depth tend to infinity, for an MLP chosen for each shape before
    the draw, with probability tending to one the fraction \cref{def:coordinate-fraction} is at
    least $p$ for all base rates $0 < \eta \le w$ and all $\beta_1, \beta_2 < 1$ at once. This
    concerns the first step on one token, with target class $0$ and zero weight decay. -/)
  (proof := /-- \cref{lem:mlp-masked-movement} says that the change is not carried by few channels,
    which gives the lower half. The upper half uses \cref{lem:norm-moment}. -/)]
theorem mlp_update_two_sided (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) :
    ∃ p > (0 : ℝ), ∃ lo > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ w > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | ∃ η ∈ Ioc (0 : ℝ) w, ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
          coordinateFraction r θ (sl k) (u k) (.mlp (l k)) η ε finalε β₁ β₂ lo hi <
              p}) atTop (𝓝 0) :=
  gaussian_mlp_coordinate_band r v hv he hf

@[blueprint "thm:completep-2-mlp" (title :=
    /-- Desideratum 2 for the MLP, first step on one token -/)
  (statement :=
    /-- \cref{des:completep-2} holds for one whole MLP chosen before the draw, with $v > 0$ and
    positive $\epsilon$. -/)]
theorem desideratum2_mlp (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) : Desideratum2 r v ε finalε fun _ l ↦ .mlp l := by
  obtain ⟨p, hp, lo, hlo, hi, hhi, w, hw, band⟩ := mlp_update_two_sided r v hv he hf
  refine ⟨p, hp, lo, hlo, hi, hhi, w, hw, ?_⟩
  intro η β₁ β₂ hη h₁ h₂ heads dims layers g sl u l
  exact tendsto_const_nhds.squeeze (band heads dims layers g.1 g.2 sl u l)
    (fun _ ↦ measureReal_nonneg) fun _ ↦ measureReal_mono fun _ hz ↦
      ⟨η, hη, β₁, h₁, β₂, h₂, hz⟩

/-- The same band for a whole attention branch, at each fixed rate in `(0, window]`. -/
@[blueprint "thm:attention-two-sided" (title :=
    /-- Attention moves by the rate over the depth, first step -/)
  (statement := /-- For $v > 0$ and positive $\epsilon$ there are $p, \mathrm{lo}, \mathrm{hi}, w >
    0$, which depend on neither shape nor rate, such that the following holds at every fixed base
    rate $0 < \eta \le w$ and all fixed $\beta_1, \beta_2 < 1$. Along every sequence of binary
    shapes whose width and depth tend to infinity, for an attention branch chosen for each shape
    before the draw, the fraction \cref{def:coordinate-fraction} is at least $p$ with probability
    tending to one. This concerns the first step on one token, with target class $0$ and zero weight
    decay. -/)
  (proof := /-- \cref{lem:local-control} and \cref{lem:bias-mass-descent} give a signed product of
    the tangent with the loss gradient of order $\eta$. \cref{lem:attention-remainder} passes from
    the tangent to the real change. By \cref{lem:bounded-gradient} the change must be large on
    average, \cref{lem:attention-scale} bounds its mean square, and \cref{lem:band-of-mean} gives
    the share of channels. -/)]
theorem attention_update_two_sided (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) :
    ∃ p > (0 : ℝ), ∃ lo > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ window > (0 : ℝ),
      ∀ {η β₁ β₂ : ℝ}, η ∈ Ioc 0 window → β₁ < 1 → β₂ < 1 → ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | coordinateFraction r θ (sl k) (u k) (.attention (l k)) η ε finalε β₁ β₂ lo hi <
            p}) atTop (𝓝 0) :=
  gaussian_attention_coordinates r v hv he hf

@[blueprint "thm:completep-2-attention" (title :=
    /-- Desideratum 2 for attention, first step on one token -/)
  (statement :=
    /-- \cref{des:completep-2} holds for one whole attention branch chosen before the draw, with
    $v > 0$ and positive $\epsilon$. The step installs the trained values of every parameter of
    the branch, including the gains and shifts of its LayerNorm, and the fraction counts the
    absolute change of each channel. On one token the softmax weight is one whatever the queries
    and keys, so the query and key weights and biases do not affect this change. -/)]
theorem desideratum2_attention (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) : Desideratum2 r v ε finalε fun _ l ↦ .attention l := by
  obtain ⟨p, hp, lo, hlo, hi, hhi, w, hw, band⟩ := attention_update_two_sided r v hv he hf
  exact ⟨p, hp, lo, hlo, hi, hhi, w, hw, fun hη h₁ h₂ heads dims layers g ↦
    band hη h₁ h₂ heads dims layers g.1 g.2⟩

/-- On one draw, the share of MLP layers that miss the band tends to zero in probability. -/
@[blueprint "thm:mlp-all-layers" (title :=
    /-- Almost all MLPs of one draw move at the right scale -/)
  (statement := /-- For $v > 0$ and positive $\epsilon$ there are $p, \mathrm{lo}, \mathrm{hi}, w >
    0$ such that, along every sequence of binary shapes whose width and depth tend to infinity, at
    base rates chosen for each shape in $(0, w]$, fixed $\beta_1, \beta_2 < 1$ and for every $\delta
    > 0$, the probability tends to zero that for at least a share $\delta$ of the layers the
    fraction \cref{def:coordinate-fraction} of the MLP is below $p$. First step on one token, target
    class $0$, zero weight decay. -/)
  (proof := /-- The two-sided bound holds for every layer chosen before the draw, so
    \cref{lem:share-limit} applies. -/)]
theorem mlp_update_all_layers (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) :
    ∃ p > (0 : ℝ), ∃ c > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ w > (0 : ℝ), ∀ {β₁ β₂ : ℝ}, β₁ < 1 → β₂ < 1 →
      ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (η : ℕ → ℝ),
      (∀ k, η k ∈ Ioc (0 : ℝ) w) → ∀ δ > (0 : ℝ),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | δ ≤ share (fun l : Layer s ↦ {z |
          coordinateFraction r z (sl k) (u k) (.mlp l) (η k) ε finalε β₁ β₂ c hi <
              p}) θ}) atTop (𝓝 0) :=
  gaussian_mlp_band_coverage r v hv he hf

/-- The analogue for attention layers, at one base rate in `(0, window]` fixed
before the shapes. The MLP version above allows the rate to change with the shape. -/
@[blueprint "thm:attention-all-layers" (title :=
    /-- Almost all attention branches of one draw move at the right scale -/)
  (statement := /-- For $v > 0$ and positive $\epsilon$ there are $p, \mathrm{lo}, \mathrm{hi}, w >
    0$ such that, at every fixed base rate $0 < \eta \le w$, for fixed $\beta_1, \beta_2 < 1$, along
    every sequence of binary shapes whose width and depth tend to infinity and for every $\delta >
    0$, the probability tends to zero that for at least a share $\delta$ of the layers the fraction
    \cref{def:coordinate-fraction} of the attention branch is below $p$. First step on one token,
    target class $0$, zero weight decay. -/)
  (proof := /-- The two-sided bound holds for every layer chosen before the draw, so
    \cref{lem:share-limit} applies. -/)]
theorem attention_update_all_layers (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) :
    ∃ p > (0 : ℝ), ∃ lo > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ window > (0 : ℝ),
      ∀ {η β₁ β₂ : ℝ}, η ∈ Ioc 0 window → β₁ < 1 → β₂ < 1 → ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (δ : ℝ), 0 < δ →
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | δ ≤ share (fun l : Layer s ↦ {w |
          coordinateFraction r w (sl k) (u k) (.attention l) η ε finalε β₁ β₂ lo hi <
              p}) θ}) atTop (𝓝 0) :=
  gaussian_attention_coordinate_coverage r v hv he hf

/-! ### Desideratum 3. Complete feature learning -/

/-- The paper's own argument, Eq. 5 and 6, for one scalar bilinear block
`1 + a u v` trained by one AdamW step from `u = v = 1` on the loss `-(1 + a u v)`,
with `a ε` in the place of AdamW's epsilon. The relative Taylor remainder is `η / (2 (1 + ε))`,
whatever the branch scale `a`. -/
@[blueprint "thm:bilinear-ratio" (title :=
    /-- The relative remainder does not see the branch scale -/)
  (statement := /-- For $a > 0$, $\eta > 0$, $\epsilon \ge 0$ and $\beta_1, \beta_2 < 1$, the ratio
    \cref{def:bilinear-ratio} is exactly $\frac{\eta}{2(1 + \epsilon)}$, for every branch scale
    $a$. -/)
  (proof := /-- Both weights move to $1 + \eta/(1 + \epsilon)$, and the block is a polynomial of
    degree two along the step. -/)]
theorem bilinear_remainder {a η ε β₁ β₂ : ℝ} (ha : 0 < a) (hη : 0 < η)
    (hε : 0 ≤ ε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    CompleteP.remainderRatio a η ε β₁ β₂ = η / (2 * (1 + ε)) :=
  CompleteP.trained_remainder_ratio ha hη hε h₁ h₂

/-- At `α = 1` the ratio is the same positive constant at every depth. -/
@[blueprint "thm:completep-3-bilinear" (title := /-- The bilinear argument of the paper -/)
  (statement :=
    /-- For one scalar bilinear block $1 + a u v$ with $a = 1/L$, Eq. 5 and 6 of the paper at
    $\alpha = 1$: after one AdamW step from $u = v = 1$ at rate 1, on the loss $-(1 + a u v)$,
    with $a\varepsilon$ in the place of AdamW's $\epsilon$, $\varepsilon \ge 0$ and $\beta_1,
    \beta_2 < 1$, the ratio \cref{def:bilinear-ratio} is $1/(2(1+\varepsilon))$ at every depth
    $L \ge 1$. -/)]
theorem bilinear_at_one {ε β₁ β₂ : ℝ} (hε : 0 ≤ ε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) (L : ℕ+) :
    CompleteP.remainderRatio (1 / (L : ℝ)) 1 ε β₁ β₂ = 1 / (2 * (1 + ε)) :=
  CompleteP.trained_remainder_ratio (by positivity) one_pos hε h₁ h₂

/-- With branch scale `a = L^(-α)`, the maximal-update rate `L^(α-1)` and `a ε` in the
place of AdamW's epsilon, the block is lazy in depth whenever `α < 1`. -/
@[blueprint "thm:completep-3-below-one" (title := /-- The block is lazy below one -/)
  (statement :=
    /-- With branch scale $a = L^{-\alpha}$, rate $L^{\alpha-1}$ and $a\varepsilon$ in the place
    of AdamW's $\epsilon$, for $\alpha < 1$, $\varepsilon \ge 0$ and $\beta_1, \beta_2 < 1$, the
    ratio \cref{def:bilinear-ratio} of that block tends to zero with depth. -/)]
theorem bilinear_below_one {α ε β₁ β₂ : ℝ} (hα : α < 1) (hε : 0 ≤ ε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    Tendsto (fun L : ℕ ↦ CompleteP.remainderRatio ((L : ℝ) ^ (-α)) ((L : ℝ) ^ (α - 1)) ε β₁ β₂)
      atTop (𝓝 0) :=
  CompleteP.subcritical_ratio_limit hα hε h₁ h₂

/-- For the hidden layer right after a branch, the Eq. 4 ratio does not see the
skip connection or the `1/depth` multiplier: it equals the ratio of the raw
branch. Depth can therefore make a whole branch lazy only through its update. -/
@[blueprint "thm:hidden-ratio" (title :=
    /-- In the stream, depth does not change the relative remainder -/)
  (statement := /-- Take any branch, any old and new weights, any incoming stream and position, and
    the path \cref{def:group-path}. The mean square of the change of the stream after the branch is
    $1/d^2$ times that of the unscaled branch output. If the tangent of the branch output is not
    zero, the mean square of the remainder divided by that of the tangent is the same for both. So,
    for a given incoming stream, depth enters the ratio only through the new weights. This says
    nothing about the logits. -/)
  (proof := /-- The stream after the branch is a fixed vector plus $1/d$ times the branch
    output. -/)]
theorem hidden_ratio_is_depth_free {s : Shape} {T : ℕ} (r : Recipe) (g : ResidualGroup s)
    (θ next : Weights s) (sl : Fin s.heads → ℝ) (x : Stream s T) (t : Fin T) :
    let branch := fun a ↦ rawBranch r g (groupPath g θ next a) sl x t
    let stream := fun a ↦ residualBranch r g (groupPath g θ next a) sl x t
    meanSquare (netChange stream) = meanSquare (netChange branch) / depthRatio r s ^ 2 ∧
    (0 < meanSquare (tangent branch) → 0 < meanSquare (tangent stream) ∧
      meanSquare (remainder stream) / meanSquare (tangent stream) =
        meanSquare (remainder branch) / meanSquare (tangent branch)) :=
  whole_group_response r g θ next sl x t

/-- Every whole attention branch and every whole MLP receives a training
signal: almost surely, on one draw, the first-step tangent of the target margin
is strictly positive for all of them. Width at least two, zero decay, one token
with target zero. No size is asserted. -/
@[blueprint "thm:branch-signal" (title := /-- Every branch receives a training signal -/)
  (statement := /-- For $v > 0$, a binary shape with at least two channels, positive $\eta$ and
    $\epsilon$, and $\beta_1, \beta_2 < 1$, almost surely on one draw the margin slope
    \cref{def:margin-slope} is positive for every branch of every layer and for both input tokens.
    The statement gives no lower bound on its size. -/)
  (proof := /-- By \cref{lem:margin-gradient} some gradient of each branch is not zero, and the
    first AdamW step of every weight goes down its own gradient. -/)]
theorem every_branch_has_signal {h d L : ℕ+} (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {i j : Channel (binaryShape h d L)} (ne : i ≠ j) (sl : Fin h → ℝ) {η ε finalε β₁ β₂ : ℝ}
    (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    ∀ᵐ θ ∂standardLaw (binaryShape h d L) r v,
      ∀ (u : Token (binaryShape h d L)) (g : ResidualGroup (binaryShape h d L)),
      0 < marginSlope r θ sl u g η ε finalε β₁ β₂ :=
  gaussian_all_groups r v hv ne sl hr he hf h₁ h₂

/-- No whole branch is exactly linear at finite size. First AdamW step on one
token with target class 0, binary vocabulary, zero weight decay, at least two
channels. For almost every positive rate fixed before the draw, almost surely
every whole branch has a positive two-logit tangent and a positive relative
remainder. The ratio is allowed to tend to zero as the shape grows. -/
@[blueprint "thm:completep-3-finite" (title := /-- Nonlinear at every finite size -/)
  (statement := /-- First AdamW step on one token with target class 0, binary vocabulary, zero
    weight decay, at least two channels. For almost every positive rate fixed before the draw,
    almost surely, for both input tokens, every whole attention branch and MLP has a tangent of
    positive root mean square over the two logits, and the root mean square of the remainder
    over the two logits divided by that of the tangent is positive. The ratio may tend to zero
    as the shape grows. On one token the queries and keys of attention do not enter. -/)]
theorem nonlinear_at_finite_size (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (heads dims layers : ℕ → ℕ+)
    (sl : (k : ℕ) → Fin (heads k) → ℝ)
    (i j : (k : ℕ) → Channel (binaryShape (heads k) (dims k) (layers k))) (width : ∀ k, i k ≠ j k)
    {ε finalε β₁ β₂ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    ∀ᵐ a : ℝ ∂volume, 0 < a → ∀ k, let s := binaryShape (heads k) (dims k) (layers k)
      ∀ᵐ θ ∂standardLaw s r v, ∀ (u : Token s) (g : ResidualGroup s),
        let f := copyStepLogits (B := 1) r θ (sl k) u (fun _ ↦ 0) g a ε finalε β₁ β₂
        0 < rms (tangent f) ∧ 0 < rms (remainder f) / rms (tangent f) :=
  common_rate_group_remainders r v hv heads dims layers sl i j width he hf h₁ h₂

/-- Upper bound for the last whole MLP, first step. One draw covers every
rate in `(0, w]`: the two-logit tangent is positive, the remainder is at most
`K η` times it, and the target margin grows by at least `c η / d`. See
`finalLogitControl`. The constants do not depend on width or depth. -/
@[blueprint "thm:final-mlp-upper" (title :=
    /-- The last MLP at the logits: upper bound on the remainder -/)
  (statement := /-- For $v > 0$ and positive $\epsilon$ there are $c, K, w > 0$, which do not depend
    on the shape, such that along every sequence of binary shapes whose width and depth tend to
    infinity the following holds with probability tending to one, for all rates $0 < \eta \le w$ and
    all $\beta_1, \beta_2 < 1$ at once. Along \cref{def:final-logits}, the tangent is not zero, the
    root mean square of the remainder over the two logits is at most $K \eta$ times that of the
    tangent, and the logit of the target class $0$ minus that of class $1$ grows by at least $c \eta
    / d$. This bounds the remainder from above only. It gives no lower bound, so it does not decide
    Desideratum 3 for this MLP. -/)
  (proof := /-- \cref{lem:final-data} and \cref{lem:bias-mass-descent} bound the tangent from below.
    \cref{lem:mlp-rate-bounds} with \cref{lem:norm-moment} bounds the change and the remainder of
    the MLP output, and \cref{lem:final-logit-projection} carries this to the logits. -/)]
theorem final_mlp_remainder_upper (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) :
    ∃ c > (0 : ℝ), ∃ K > (0 : ℝ), ∃ w > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | ∃ η > (0 : ℝ), η ≤ w ∧ ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
          ¬ finalLogitControl (finalStepLogits r θ (sl k) (u k) η ε finalε β₁ β₂)
            (depthRatio r s) η c (K * η)}) atTop (𝓝 0) :=
  gaussian_final_logit_fixed_window r v hv he hf

/-- If positive rates tend to zero along the shapes, the last whole MLP is lazy:
the chance that the root mean square of its remainder over the two logits reaches
any fixed fraction `δ` of that of the tangent tends to zero. -/
@[blueprint "thm:final-mlp-vanishing-rate" (title :=
    /-- The last MLP is lazy if the rate tends to zero -/)
  (statement := /-- Along every sequence of binary shapes whose width and depth tend to infinity,
    with positive base rates that tend to zero, $v > 0$, positive $\epsilon$ and $\beta_1, \beta_2 <
    1$, for every $\delta > 0$ the probability tends to zero that along \cref{def:final-logits} the
    root mean square of the remainder is at least $\delta$ times that of the tangent. -/)]
theorem final_mlp_lazy_at_vanishing_rate (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε β₁ β₂ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1)
    (heads dims layers : ℕ → ℕ+)
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
        ℝ)) atTop atTop)
    (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop) (sl : (k : ℕ) → Fin (heads k) → ℝ)
    (u : ℕ → Fin 2) (η : ℕ → ℝ) (pos : ∀ k, 0 < η k) (shrink : Tendsto η atTop (𝓝 0))
    {δ : ℝ} (hd : 0 < δ) :
    Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
      (standardLaw s r v).real {θ | let out := finalStepLogits r θ (sl k) (u k) (η k) ε finalε β₁ β₂
        δ * rms (tangent out) ≤ rms (remainder out)}) atTop (𝓝 0) :=
  gaussian_final_logit_vanishing_rate r v hv he hf h₁ h₂ heads dims layers wide deep sl u η pos
    shrink hd

/-- Where the remaining question lives. At a fixed rate `0 < η ≤ 1`, the logit
remainder times `d` agrees with `projectedFinalError`, the raw MLP remainder
pushed through the initial final LayerNorm and readout, up to an error that,
with probability tending to one, is below any fixed fraction `δ` of `d` times
the tangent, in root mean square over the two logits. A lower bound on that
projection is what is missing. -/
@[blueprint "thm:final-mlp-local" (title := /-- Where the open question lives -/)
  (statement := /-- At every fixed rate $0 < \eta \le 1$, with $v > 0$, positive $\epsilon$ and
    $\beta_1, \beta_2 < 1$, along every sequence of binary shapes whose width and depth tend to
    infinity and for every $\delta > 0$, the probability tends to zero that $d$ times the remainder
    of \cref{def:final-logits} differs from \cref{def:projected-error} by at least $\delta d$ times
    the tangent, all in root mean square over the two logits. So a lower bound on
    \cref{def:projected-error} would give one at the logits. No such bound is proved. -/)
  (proof :=
    /-- \cref{lem:mlp-rate-bounds} and \cref{lem:norm-moment} bound the change of the MLP
    output, so \cref{lem:final-logit-projection} bounds the difference by a constant times
    $\eta^2/d$. By \cref{lem:final-data} and \cref{lem:bias-mass-descent}, $d$ times the tangent
    stays away from zero. -/)]
theorem final_mlp_remainder_is_local (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {η ε finalε β₁ β₂ : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (heads dims layers : ℕ → ℕ+)
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
        ℝ)) atTop atTop)
    (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop)
    (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) {δ : ℝ} (hd : 0 < δ) :
    Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
      let D := depthRatio r s
      (standardLaw s r v).real {θ | let out := finalStepLogits r θ (sl k) (u k) η ε finalε β₁ β₂
        let P := projectedFinalError r θ (sl k) (u k) η ε finalε β₁ β₂
        δ * (D * rms (tangent out)) ≤ rms (fun j ↦ D * remainder out j - P j)}) atTop (𝓝 0) :=
  gaussian_final_logit_projection_all_shapes r v hv hr small he hf h₁ h₂ heads dims layers wide
    deep sl u hd

/-! ## Proved under a condition on the draw that is not proved to be typical -/

@[blueprint "thm:completep-3-weights"
  (title := /-- A fixed-rate lower bound for the last MLP weights -/)
  (statement :=
    /-- First AdamW step of the two matrices and two biases of the last MLP, its input LayerNorm
    held fixed, on one token with target class $0$, binary vocabulary, zero weight decay and a
    fixed rate $0 < \eta \le 1$, with $v > 0$, positive $\epsilon$ and $\beta_1, \beta_2 < 1$.
    As width and depth grow, the probability tends to zero that a draw satisfies
    \cref{asm:hidden-active} with a given $c_4 > 0$ and yet the Taylor remainder of the unscaled
    MLP output, before the factor $1/d$, is below $c\,\eta^3$ or its tangent is above $K\eta$,
    in root mean square over the channels. The constants do not depend on width, depth or rate,
    and $c > 0$ depends on $c_4$. This concerns the MLP output, not the logits. If the condition
    is rare, the theorem says nothing. -/)]
theorem weights_remainder_lower (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) :
    ∃ m₀ > (0 : ℝ), ∃ U₀ > (0 : ℝ), ∃ K : ℝ, ∀ {c₄ η β₁ β₂ : ℝ},
      0 < c₄ → 0 < η → η ≤ 1 → β₁ < 1 → β₂ < 1 →
      ∀ (heads dims layers : ℕ → ℕ+), Grows heads dims layers →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      let c := lbMean r v ε m₀ c₄ (eighthCap ((v : ℝ) * r.baseWidth)) / (4 * Real.sqrt U₀)
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | ActiveUnits r θ (sl k) (u k) c₄ ∧
          (rms (remainder (weightStepBranch r θ (sl k) (u k) η ε finalε β₁ β₂)) < c * η ^ 3 ∨
            K * η < rms (tangent (weightStepBranch r θ (sl k) (u k) η ε finalε β₁ β₂)))})
        atTop (𝓝 0) := by
  obtain ⟨m₀, hm, U₀, hU, K, bound⟩ := gaussian_weight_lower_active r v hv he hf
  refine ⟨m₀, hm, U₀, hU, K, fun hc hη small h₁ h₂ heads dims layers g sl u ↦ ?_⟩
  simpa only [ActiveUnits, HiddenActive, div_mul_eq_mul_div] using
    bound hc hη small h₁ h₂ heads dims layers g.1 g.2 sl u

/-- One head with dimension and depth both equal to k + 1 gives a growing sequence. -/
private theorem exists_growing_shapes : ∃ heads dims layers, Grows heads dims layers := by
  let size : ℕ → ℕ+ := fun k ↦ ⟨k + 1, Nat.succ_pos k⟩
  have grows : Tendsto (fun k ↦ (size k : ℝ)) atTop atTop :=
    tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)
  refine ⟨fun _ ↦ 1, size, size, ?_, grows⟩
  refine grows.congr fun k ↦ ?_
  change (size k : ℝ) = (Fintype.card (Fin 1 × Fin (size k)) : ℝ)
  rw [Fintype.card_prod, Fintype.card_fin, Fintype.card_fin, one_mul]

/-! ## Refuted -/

/-- The squared scale printed in Desideratum 2, `(1/N)‖Δh‖² ∈ Θ(1/L)`, cannot
hold for attention: `L` times the mean squared local change between any two
training times whose `trainingBudget` is at most `R`, on any fixed incoming
stream, tends to zero in probability. By `attention_update_upper` that change is
at most of order `1/L²`. This agrees with Eq. 6, where each coordinate moves by
order `1/L`. -/
@[blueprint "thm:printed-scale" (title :=
    /-- Depth times the mean squared movement of attention vanishes -/)
  (statement := /-- Let $v > 0$, positive $\epsilon$, $0 \le \beta_1 < \sqrt{\beta_2}$, $0 < \beta_2
    < 1$ and zero weight decay. Fix a sequence length, a bound $R \ge 0$ on the budget
    (\cref{def:training-budget}) and $\delta > 0$. Choose shapes whose width and depth tend to
    infinity and one layer for each. Then the probability tends to zero that some data, some rate
    schedule, some incoming stream and two training times with budgets at most $R$ give $L \cdot
    \frac1N \|\Delta h\|^2 \ge \delta$. Here $\Delta h$ is the difference between the streams after
    that attention branch at the two times, on the same incoming stream. -/)
  (proof :=
    /-- Outside the rare event of \cref{lem:gaussian-operator}, \cref{lem:training-budget} and
    \cref{lem:causal-perturbation} bound each of the two changes from initialization by a
    constant over $d$, uniformly over the number of heads. So $L$ times the mean square is at
    most a constant over $L$. -/)]
theorem printed_squared_scale_fails (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (T : ℕ) {R δ : ℝ}
    (hR : 0 ≤ R) (hd : 0 < δ) {ε finalε β₁ β₂ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (hb : 0 ≤ β₁)
    (hb₂ : 0 < β₂) (hb₂1 : β₂ < 1) (hβ : β₁ < Real.sqrt β₂) (shape : ℕ → Shape)
    (wide : Tendsto (fun n ↦ (Fintype.card (Channel (shape n)) : ℝ)) atTop atTop)
    (deep : Tendsto (fun n ↦ ((shape n).layers : ℝ)) atTop atTop) (l : (n : ℕ) → Layer (shape n)) :
    Tendsto (fun n ↦ let s := shape n
      (standardLaw s r v).real {θ | ∃ (B U : ℕ+) (sl : Fin s.heads → ℝ) (inputs targets : ℕ →
          Batch s B U)
        (rate : ℕ → ℝ) (i j : ℕ) (x : Stream s T) (t : Fin T),
        trainingBudget β₁ β₂ rate i ≤ R ∧ trainingBudget β₁ β₂ rate j ≤ R ∧ δ ≤ (s.layers : ℝ) *
          meanSquare (trainedAttentionAt r θ sl inputs targets rate ε finalε β₁ β₂ j (l n) x t -
            trainedAttentionAt r θ sl inputs targets rate ε finalε β₁ β₂ i (l n) x t)})
      atTop (𝓝 0) :=
  causal_squared_movement_limit r v hv T hR hd he hf hb hb₂ hb₂1 hβ shape wide deep l

@[blueprint "ref:completep-2-printed" (title := /-- The printed squared scale fails -/)
  (statement :=
    /-- \cref{des:completep-2-printed} does not hold, for $v > 0$ and positive $\epsilon$, under
    \cref{asm:adamw} and with zero weight decay: at every bounded training budget, depth times
    the mean squared movement of an attention branch tends to zero in probability as width and
    depth grow. This agrees with Eq. 6 of the paper, where each coordinate moves by order
    $1/L$. -/)]
theorem desideratum2_printed_fails (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε β₁ β₂ : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) (m : Moments β₁ β₂) :
    ¬ Desideratum2Printed r v ε finalε β₁ β₂ := by
  rintro ⟨T, R, hR, c, hc, ρ, hρ, lower⟩
  obtain ⟨heads, dims, layers, g⟩ := exists_growing_shapes
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  have lim := printed_squared_scale_fails r v hv T hR hc he hf m.nonneg m.pos m.lt_one m.ratio
    s g.1 g.2 (fun _ ↦ 0)
  exact hρ.not_ge (ge_of_tendsto lim (lower s g.1 g.2 (fun _ ↦ 0)))

/-- The literal "any subset" requirement fails. Select all output biases of
the last MLP. At any fixed positive rate, with probability tending to one the
two logits are nonlinear along the update yet their remainder is below any
fixed fraction `δ` of the tangent. -/
@[blueprint "thm:bias-lazy" (title := /-- The last output biases are lazy -/)
  (statement := /-- At every fixed base rate $\eta > 0$, with $v > 0$, positive $\epsilon$ and
    $\beta_1, \beta_2 < 1$, along every sequence of binary shapes whose width and depth tend to
    infinity and for every $\delta > 0$, the following holds with probability tending to one. Along
    \cref{def:final-bias-logits} the logits differ from their linearization somewhere on the line
    through the segment, and the remainder is less than $\delta$ times the tangent in root mean
    square. -/)
  (proof := /-- By \cref{lem:final-bias-control} the relative remainder is at most $K \eta / d$, and
    $d$ tends to infinity. -/)]
theorem bias_subset_is_lazy (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {η ε finalε β₁ β₂ : ℝ}
    (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1)
    (heads dims layers : ℕ → ℕ+)
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
        ℝ)) atTop atTop)
    (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop)
    (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) {δ : ℝ} (hd : 0 < δ) :
    Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
      (standardLaw s r v).real {θ | let out := finalBiasLogits r θ (sl k) (u k) η ε finalε β₁ β₂
        ¬nonlinearLogitPath out ∨ δ * rms (tangent out) ≤ rms (remainder out)}) atTop (𝓝 0) :=
  gaussian_final_bias_lazy r v hv hr he hf h₁ h₂ heads dims layers wide deep sl u hd

@[blueprint "ref:completep-3-subsets" (title := /-- Desideratum 3 fails for some subset -/)
  (statement :=
    /-- For $v > 0$, positive $\epsilon$ and $\beta_1, \beta_2 < 1$, the output biases of the
    last MLP are lazy at every fixed positive rate, so \cref{des:completep-3} cannot hold for
    every subset of the parameters. This refutes the literal reading only. That reading also
    fails for parameters that never move, such as the key biases (\cref{thm:key-bias}). Whole
    branches are treated in \cref{thm:completep-3-finite} and \cref{open:completep-3}. -/)]
theorem desideratum3_fails_for_biases (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {η ε finalε β₁ β₂ : ℝ}
    (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    ¬ Desideratum3 r v fun _ _ _ θ sl u ↦ finalBiasLogits r θ sl u η ε finalε β₁ β₂ := by
  rintro ⟨c, hc, lower⟩
  obtain ⟨heads, dims, layers, g⟩ := exists_growing_shapes
  have upper := bias_subset_is_lazy r v hv hr he hf h₁ h₂ heads dims layers g.1 g.2
    (fun _ _ ↦ 0) (fun _ ↦ 0) hc
  exact rare_not_cover (lower heads dims layers g (fun _ _ ↦ 0) (fun _ ↦ 0)) upper
    fun _ _ ↦ or_iff_not_imp_left.mpr fun h ↦ Or.inr (not_le.mp h).le

/-- The requirement also needs a hypothesis on the data. Repeat one token `B`
times and choose the number of class-one labels from the initial prediction.
For all large enough `B` at once, outside probability `ρ k`, both labels occur
and every whole branch then has a positive tangent and a relative remainder
below `δ k`. -/
@[blueprint "thm:matched-labels" (title :=
    /-- Labels close to the prediction make every branch lazy -/)
  (statement := /-- Fix a base rate $\eta > 0$, $v > 0$, positive $\epsilon$, $\beta_1, \beta_2 <
    1$, and any sequence of binary shapes with at least two channels. For all positive tolerances
    $\delta_k$ and $\rho_k$ there are batch sizes $B_k$, fixed before the draw, such that for every
    $k$ the condition \cref{def:near-match} with $\delta_k$ holds for all batch sizes $B \ge B_k$ at
    once, outside an event of probability less than $\rho_k$. The labels depend on the initial
    prediction. So Desideratum 3 needs a hypothesis on the data. -/)
  (proof := /-- With such labels the loss gradient is the margin gradient times a small number.
    AdamW then makes a small step, because its $\epsilon$ stays fixed, and a small step is nearly
    linear. The slope is positive by \cref{lem:margin-gradient}. -/)]
theorem matched_labels_are_lazy (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    (heads dims layers : ℕ → ℕ+)
        (i j : (k : ℕ) → Channel (binaryShape (heads k) (dims k) (layers k)))
    (ne : ∀ k, i k ≠ j k) (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2)
    {η ε finalε β₁ β₂ : ℝ} (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (δ ρ : ℕ → ℝ) (hd : ∀ k, 0 < δ k) (hp : ∀ k, 0 < ρ k) :
    ∃ cutoff : ℕ → ℕ, ∀ k, let s := binaryShape (heads k) (dims k) (layers k)
      (standardLaw s r v).real {θ | ∃ B : ℕ+, cutoff k ≤ B ∧
        ¬nearMatchResponse r θ (sl k) (u k) η ε finalε β₁ β₂ (δ k) B} < ρ k :=
  gaussian_near_match_cutoffs r v hv heads dims layers i j ne sl u hr he hf h₁ h₂ δ ρ hd hp

/-! ## Open -/

/-- The statement of the open conjecture `desideratum3_last_mlp`. -/
def Desideratum3LastMLP (r : Recipe) (v : ℝ≥0) (η ε finalε β₁ β₂ : ℝ) : Prop :=
  Desideratum3 r v fun _ _ _ θ sl u ↦ finalStepLogits r θ sl u η ε finalε β₁ β₂

/-- The weaker conclusion of `fixed_rate_feature_learning`. It asks that at one fixed rate,
for the last whole MLP on one labelled token, the root mean square of the remainder
of the two logits is at least a
fixed fraction `c > 0` of that of the tangent with probability tending to one
along every joint width and depth path. A draw with zero tangent and zero
remainder meets this; the bad event of `Desideratum3LastMLP` contains it.
`weights_remainder_lower` is the closest proved result. It differs in three
ways: it leaves the input LayerNorm of the branch fixed, it measures the branch
output and not the logits, and it bounds only the probability that a draw has
active hidden units and yet misses its bound; activity is not proved to be
typical. -/
def FixedRateFeatureLearning (r : Recipe) (v : ℝ≥0) (η ε finalε β₁ β₂ : ℝ) : Prop :=
  ∃ c > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
    Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
        ℝ)) atTop atTop →
    Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
    ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
    Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
      (standardLaw s r v).real {θ | let out := finalStepLogits r θ (sl k) (u k) η ε finalε β₁ β₂
        rms (remainder out) < c * rms (tangent out)}) atTop (𝓝 0)

/-- `Desideratum3LastMLP` implies `FixedRateFeatureLearning`, whose bad event uses a strict
inequality. -/
theorem desideratum3_last_mlp_implies {r : Recipe} {v : ℝ≥0} {η ε finalε β₁ β₂ : ℝ}
    (h : Desideratum3LastMLP r v η ε finalε β₁ β₂) :
    FixedRateFeatureLearning r v η ε finalε β₁ β₂ := by
  obtain ⟨c, hc, bound⟩ := h
  refine ⟨c, hc, fun heads dims layers wide deep sl u ↦ ?_⟩
  exact tendsto_const_nhds.squeeze (bound heads dims layers ⟨wide, deep⟩ sl u)
    (fun _ ↦ measureReal_nonneg) fun _ ↦ measureReal_mono fun _ hz ↦
      le_of_lt (mem_ofPred_eq ▸ hz)

end JaxHPLean.Desiderata.CompleteP

/-! # Part III. Constrained layers

Many symmetric and equivariant layers read their weights as `w = A θ`: a fixed linear map
`A` of fewer free parameters `θ`. Tied, projected, steerable and irrep layers are of this
form. `M` is the matrix of learning rates of the free parameters and `B` the transpose of
`A`. These results hold for every architecture of that form and every explicit Runge–Kutta
method; the step size is part of the field. Nothing here is about a limit in width. -/
namespace JaxHPLean.Desiderata.Constrained
open JaxHPLean.Constrained JaxHPLean.RungeKutta JaxHPLean.GaussianMatrix

/-! ## Proved -/

section
variable {E E' F : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup E'] [Module ℝ E']
  [AddCommGroup F] [Module ℝ F]

@[blueprint "thm:run-map" (title := /-- A linear map carries training -/)
  (statement := /-- If a linear map $L$ carries each field $G_t$ to $H_t$, that is
    $H_t(L\theta) = L(G_t\theta)$, then it carries every iterate of every explicit
    Runge--Kutta method: training with $H$ from $L\theta$ is $L$ applied to training with $G$
    from $\theta$. Constrained, gradient and tied training below are proved from it. The rescaling
    invariance of dense chains is proved by the same induction. -/)]
theorem linear_map_carries_training (L : E →ₗ[ℝ] F) (T : Tableau) {G : ℕ → E → E}
    {H : ℕ → F → F} (h : ∀ t θ, H t (L θ) = L (G t θ)) (θ : E) (t : ℕ) :
    run T H (L θ) t = L (run T G θ t) :=
  run_map L T h θ t

@[blueprint "thm:constrained-factor"
  (title := /-- Constrained training factors through the weights -/)
  (statement := /-- If the field of the free parameters $\theta$ depends on them only through
    the weights $A\theta$, as $P_t(A\theta)$, training them moves the weights exactly as training
    the weights with the field $A \circ P_t$, after every number of steps of every explicit
    Runge--Kutta method. $P_t$ need not be linear, so this covers sign descent and other
    memoryless rules. -/)]
theorem constrained_training_factors (T : Tableau) (A : E →ₗ[ℝ] F) (P : ℕ → F → E) (θ : E)
    (t : ℕ) : A (run T (fun t θ ↦ P t (A θ)) θ t) = run T (fun t w ↦ A (P t w)) (A θ) t :=
  constrained_factor T A P θ t

@[blueprint "thm:constrained-run" (title := /-- Constrained training is preconditioned training -/)
  (statement := /-- Training the free parameters $\theta$ with the field $-M B\, g_t(A\theta)$
    moves the weights $A\theta$ exactly as training free weights with the field $-A M B\, g_t(w)$,
    for any backward pass $g_t$, after every number of steps of every explicit Runge--Kutta
    method. No smoothness and no symmetry of the loss are assumed. -/)]
theorem constrained_training (T : Tableau) (A : E →ₗ[ℝ] F) (M : E →ₗ[ℝ] E) (B : F →ₗ[ℝ] E)
    (g : ℕ → F → F) (θ : E) (t : ℕ) :
    A (run T (fun t θ ↦ -(M (B (g t (A θ))))) θ t) =
      run T (fun t w ↦ -((A ∘ₗ M ∘ₗ B) (g t w))) (A θ) t :=
  constrained_run T A M B g θ t

@[blueprint "thm:constrained-same-law" (title := /-- Equivalent implementations -/)
  (statement := /-- Two implementations of a constraint, $(A, M, B)$ and $(A', M', B')$, with
    the same preconditioner $A M B = A' M' B'$ and the same law of the initial weights, give the
    same law of the weights after every number of steps, under the same method and backward pass.
    The maps involved must be measurable. -/)]
theorem implementations_same_law [MeasurableSpace E] [MeasurableSpace E'] [MeasurableSpace F]
    (T : Tableau) {A : E →ₗ[ℝ] F} {M : E →ₗ[ℝ] E} {B : F →ₗ[ℝ] E} {A' : E' →ₗ[ℝ] F}
    {M' : E' →ₗ[ℝ] E'} {B' : F →ₗ[ℝ] E'} {μ : Measure E} {μ' : Measure E'} (hA : Measurable A)
    (hA' : Measurable A') (rate : A ∘ₗ M ∘ₗ B = A' ∘ₗ M' ∘ₗ B') (init : μ.map A = μ'.map A')
    (g : ℕ → F → F) (t : ℕ)
    (hm : Measurable fun w ↦ run T (fun t w ↦ -((A ∘ₗ M ∘ₗ B) (g t w))) w t) :
    μ.map (fun θ ↦ A (run T (fun t θ ↦ -(M (B (g t (A θ))))) θ t)) =
      μ'.map (fun θ ↦ A' (run T (fun t θ ↦ -(M' (B' (g t (A' θ))))) θ t)) :=
  same_law T hA hA' rate init g t hm

@[blueprint "thm:constrained-rate-necessary" (title := /-- The preconditioner must agree -/)
  (statement := /-- If two implementations start from the same weights and agree after one
    step of gradient descent for every constant backward pass, then $A M B = A' M' B'$. So the
    condition on the rates in the previous result cannot be dropped. -/)]
theorem preconditioner_necessary {A : E →ₗ[ℝ] F} {M : E →ₗ[ℝ] E} {B : F →ₗ[ℝ] E}
    {A' : E' →ₗ[ℝ] F} {M' : E' →ₗ[ℝ] E'} {B' : F →ₗ[ℝ] E'} (θ : E) (θ' : E')
    (start : A θ = A' θ')
    (h : ∀ c : F, A (run euler (fun _ _θ ↦ -(M (B c))) θ 1) =
      A' (run euler (fun _ _θ ↦ -(M' (B' c))) θ' 1)) :
    A ∘ₗ M ∘ₗ B = A' ∘ₗ M' ∘ₗ B' :=
  rate_necessary_of euler rfl (by simp [euler]) θ θ' start h

@[blueprint "thm:constrained-rate-necessary-rk"
  (title := /-- The preconditioner must agree, for every method -/)
  (statement := /-- The same holds for every explicit Runge--Kutta method with one final weight
    per stage whose final weights do not sum to zero, for example SGD, Heun and RK4. -/)]
theorem preconditioner_necessary_of {A : E →ₗ[ℝ] F} {M : E →ₗ[ℝ] E} {B : F →ₗ[ℝ] E}
    {A' : E' →ₗ[ℝ] F} {M' : E' →ₗ[ℝ] E'} {B' : F →ₗ[ℝ] E'} (T : Tableau)
    (hb : T.b.length = T.a.length) (hs : T.b.sum ≠ 0) (θ : E) (θ' : E') (start : A θ = A' θ')
    (h : ∀ c : F, A (run T (fun _ _θ ↦ -(M (B c))) θ 1) =
      A' (run T (fun _ _θ ↦ -(M' (B' c))) θ' 1)) :
    A ∘ₗ M ∘ₗ B = A' ∘ₗ M' ∘ₗ B' :=
  rate_necessary_of T hb hs θ θ' start h

end

section
variable {I Γ : Type*} [Group Γ] [MulAction Γ I] [Fintype I]

@[blueprint "thm:tied-training" (title := /-- Tied weights train as untied ones -/)
  (statement := /-- Tie the weights along the orbits of a group action on finitely many weights.
    For losses that the group leaves invariant and that are differentiable at tied weights, tied
    training equals untied training from the same tied weights with the rate of each orbit
    multiplied by its size, after every number of steps of every explicit Runge--Kutta method.
    Without the invariance this fails (\cref{thm:tied-needs-invariance}), while the gradient form
    \cref{thm:gradient-constrained} holds in general. -/)]
theorem tied_trains_as_untied (T : Tableau) {ℓ : ℕ → (I → ℝ) → ℝ}
    (hd : ∀ t (θ : Orb Γ I → ℝ), DifferentiableAt ℝ (ℓ t) (tie θ))
    (inv : ∀ t (g : Γ) w, ℓ t (fun i ↦ w (g • i)) = ℓ t w)
    (η : Orb Γ I → ℝ) (θ : Orb Γ I → ℝ) (t : ℕ) :
    run T (fun t ↦ field (ℓ t)
        fun i ↦ mult (Quotient.mk'' i : Orb Γ I) * η (Quotient.mk'' i)) (tie θ) t =
      tie (run T (fun t ↦ field (fun θ ↦ ℓ t (tie θ)) η) θ t) :=
  tied_training T hd inv η θ t

end

@[blueprint "thm:tied-needs-invariance" (title := /-- Tying needs an invariant loss -/)
  (statement := /-- For the differentiable loss $w \mapsto w_0$ on two weights tied by swapping
    them, one SGD step of tied training differs from untied training with each rate multiplied
    by its orbit size. So the invariance in \cref{thm:tied-training} cannot be dropped. -/)]
theorem tied_needs_invariance :
    ∃ ℓ : (Fin 2 → ℝ) → ℝ, Differentiable ℝ ℓ ∧
      run euler (fun _ ↦ field ℓ fun i ↦
          mult (Γ := Equiv.Perm (Fin 2)) (Quotient.mk'' i : Orb (Equiv.Perm (Fin 2)) (Fin 2)) *
            (1 : ℝ)) (tie (Γ := Equiv.Perm (Fin 2)) fun _ ↦ 0) 1 ≠
        tie (Γ := Equiv.Perm (Fin 2))
          (run euler (fun _ ↦ field (fun θ ↦ ℓ (tie (Γ := Equiv.Perm (Fin 2)) θ)) fun _ ↦ 1)
            (fun _ ↦ 0) 1) :=
  tied_training_needs_invariance

open scoped Classical in
@[blueprint "thm:gradient-constrained" (title := /-- Gradient training of constrained weights -/)
  (statement := /-- Train the free parameters $\theta$ of a loss $\ell_t \circ A$ by gradient
    descent with rates $\eta$, under any explicit Runge--Kutta method. If $\ell_t$ is
    differentiable at every weight $A\theta$, the weights move exactly as preconditioned
    training of the weights with $A \operatorname{diag}(\eta) A^\top$ applied to the partial
    derivatives of $\ell_t$. This is \cref{thm:constrained-run} with the gradient for $g_t$, and
    it needs no symmetry of the loss. -/)]
theorem gradient_constrained {J K : Type*} [Fintype J] [Fintype K] (T : Tableau)
    (A : (K → ℝ) →ₗ[ℝ] (J → ℝ)) {ℓ : ℕ → (J → ℝ) → ℝ}
    (hd : ∀ t θ, DifferentiableAt ℝ (ℓ t) (A θ)) (η : K → ℝ) (θ : K → ℝ) (t : ℕ) :
    A (run T (fun t ↦ field (fun θ ↦ ℓ t (A θ)) η) θ t) =
      run T (fun t w ↦ -(A fun a ↦ η a * ∑ i, A (Pi.single a 1) i * partialDeriv (ℓ t) w i))
        (A θ) t :=
  gradient_constrained_training T A hd η θ t

@[blueprint "thm:parameter-linear-sum-sq" (title :=
    /-- Initial sum of squares of a parameter-linear layer -/)
  (statement := /-- For a layer $z = \sum_a \theta_a \Phi_a$ with independent centred Gaussian
    parameters of variance $v/m$, the expected squared norm of $z$ is $v/m$ times
    $\sum_a \|\Phi_a\|^2$, for any fixed features $\Phi_a$. -/)]
theorem parameter_linear_sum_sq {m k : ℕ} (v : ℝ≥0) (Φ : Fin m → Fin k → ℝ) :
    HasMean (rowLaw m v) (fun θ ↦ ∑ i, (∑ a, θ a * Φ a i) ^ 2)
      ((v : ℝ) / m * ∑ a, ∑ i, Φ a i ^ 2) :=
  sum_sq_of_parameter_linear v Φ

@[blueprint "thm:no-common-adam-rate" (title := /-- No common Adam rate, as arithmetic -/)
  (statement := /-- Two layers have $p_n$ and $q_n$ parameters per output with $p_n/q_n \to \infty$.
    If the first Adam step of each moves its output by $\eta_n$ times the square root of its
    parameter count times a mean feature size, and those means $u_n \ge c > 0$ and
    $0 < v_n \le C$ are bounded, then no rate $\eta_n$ keeps both moves between $c$ and $C$.
    This is arithmetic. That tensor-product and linear layers meet its hypotheses, with $p = m^2$
    and $q = m$, is NOT proved here. -/)]
theorem no_common_rate {p q : ℕ → ℝ} {u v η : ℕ → ℝ} {c C : ℝ} (hc : 0 < c)
    (hq : ∀ n, 0 < q n) (hp : ∀ n, 0 < p n) (hpq : Tendsto (fun n ↦ p n / q n) atTop atTop)
    (hu : ∀ n, c ≤ u n) (hv : ∀ n, v n ≤ C) (hv0 : ∀ n, 0 < v n)
    (low : ∀ n, c ≤ η n * (Real.sqrt (q n) * v n))
    (high : ∀ n, η n * (Real.sqrt (p n) * u n) ≤ C) : False :=
  no_common_adam_rate hc hq hp hpq hu hv hv0 low high

end JaxHPLean.Desiderata.Constrained
