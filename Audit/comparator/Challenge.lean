/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import Mathlib.Analysis.Calculus.Deriv.CompMul
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.MeasureTheory.Integral.Pi
public import Mathlib.MeasureTheory.Integral.Prod
public import Mathlib.Probability.Distributions.Gaussian.Real

/-!
# Dense networks: what is claimed about their scaling with width

The statements of `JaxHPLean/Desiderata.lean`, Part I, on Mathlib alone. Every definition
that a statement uses is written out here, under the name and in the words it has in the
library, so that a comparator can check that the library proves exactly these statements.
Every theorem ends in `sorry`: this file claims nothing.

A network is a chain of dense layers without biases. Hidden layers share one width `n`.
An integer in a layer is twice a power of `n`, so `-1` means `n ^ (-1/2)`. Training is
on half the squared error, by an explicit Runge–Kutta method on the gradient flow, of
which plain gradient descent (SGD on one repeated sample) is the one-stage case `euler`.

1. `rescaled_trains_alike`: chains of any depth that differ by rescaling their weights
   train identically, at every width.
2. `stable_init_iff`: the exact criterion for a stable initialization, for every chain.
3. One hidden identity layer with scalar input and output: under maximal update the
   output stays bounded and the features move, under neural tangent the features are
   frozen and each step multiplies the residual by one number, and under the standard
   parametrization the output explodes. `euler_stable_iff`, `heun_stable_iff` and
   `rk4_stable_iff` give the exact step sizes at which that number is below one.

Limits are in probability over independent standard normal weights, as `n` grows at a
fixed base learning rate `η`.
-/

@[expose] public noncomputable section
open MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology

/-! ## The syntax of a dense chain -/
/-- The rectified linear unit. -/
def JaxHPLean.relu (x : ℝ) : ℝ := max x 0

namespace JaxHPLean.FC

/-- The size of one side of a layer: a fixed number, or the shared hidden width. -/
inductive Dim where
  | fixed (size : Nat)
  | width
  deriving DecidableEq, Repr

/-- The size at hidden width `n`. -/
def Dim.size (n : Nat) : Dim → Nat
  | .fixed d => d
  | .width => n

/-- Twice the power of the width at which the size grows: 0 or 2. -/
def Dim.growth : Dim → Int
  | .fixed _ => 0
  | .width => 2

/-- The activation of a layer, applied to each coordinate. -/
inductive Activation where
  | identity
  | relu
  deriving DecidableEq, Repr

/-- One dense layer without bias. Its weight matrix is `n ^ (initStd / 2)` times a
standard normal matrix, its output is multiplied by `n ^ (forward / 2)`, and its
learning rate is the base rate times `n ^ (rateExponent / 2)`. -/
structure Layer where
  input : Dim
  output : Dim
  activation : Activation
  forward : Int
  initStd : Int
  rateExponent : Int
  deriving DecidableEq, Repr

/-- A chain of layers, the first one applied first. -/
abbrev Network := List Layer

/-- The three parametrizations of Yang and Hu, arXiv:2011.14522. -/
inductive Recipe where
  | standard
  | maximalUpdate
  | neuralTangent
  deriving DecidableEq, Repr

/-- Each layer takes as input what the one before it puts out, starting from `d`. -/
def connected : Dim → List Layer → Bool
  | _, [] => true
  | d, l :: ls => decide (l.input = d) && connected l.output ls

/-- Fixed positive input/output sizes, at least one hidden layer, shared width,
and a linear readout. This is a structural contract, independent of sample width. -/
def valid (net : Network) : Bool :=
  match net with
  | [] => false
  | first :: rest =>
    match first.input, rest.getLast? with
    | .fixed d, some last =>
      match last.output with
      | .fixed k => d > 0 && k > 0 && connected first.output rest &&
          (net.dropLast.all fun l ↦ decide (l.output = .width)) &&
          (rest.all fun l ↦ decide (l.input = .width)) &&
          decide (last.activation = .identity)
      | _ => false
    | _, _ => false

/-- The layer `l` with the three exponents that the recipe `r` gives to a layer of
its shape: first (fixed input), last (fixed output) or hidden. -/
def Recipe.layer (r : Recipe) (l : Layer) : Layer :=
  let first := l.input.growth == 0
  let last := l.output.growth == 0
  match r with
  | .standard => { l with
      forward := 0
      initStd := if first then 0 else -1
      rateExponent := 0 }
  | .maximalUpdate => { l with
      forward := 0
      initStd := if first then 0 else if last then -2 else -1
      rateExponent := if first then 2 else if last then -2 else 0 }
  | .neuralTangent => { l with
      forward := if first then 0 else -1
      initStd := 0
      rateExponent := 0 }

/-- Twice the width exponent of the coordinate second moment, propagated through
independent centered dense layers. This extracts a balance, not independence. -/
def Layer.meanSquareExponent (l : Layer) : Int :=
  l.input.growth + 2 * l.forward + 2 * l.initStd

/-- The running sums of `Layer.meanSquareExponent` along the chain, one per layer. -/
def initMeanSquareExponents (net : Network) : List Int :=
  (net.foldl (fun (s : Int × List Int) l ↦
    let q := s.1 + l.meanSquareExponent
    (q, s.2 ++ [q])) (0, [])).2

/-- The recipe `r` on one hidden identity layer with scalar input and output. -/
def scalar (r : Recipe) : Network :=
  [r.layer ⟨.fixed 1, .width, .identity, 0, 0, 0⟩,
   r.layer ⟨.width, .fixed 1, .identity, 0, 0, 0⟩]

/-- The expected mean square of every hidden layer is constant in the width, and that
of the output does not grow. -/
def stableInit (net : Network) : Bool :=
  let e := initMeanSquareExponents net
  e.dropLast.all (· == 0) && e.getLast?.all (· ≤ 0)

/-- Two layers that rescaling the weights turns into each other: the same shape
and activation, the same scale of the effective weight and the same effective
learning rate (Eq. 5 of the paper). -/
def Layer.sameScaling (l m : Layer) : Bool :=
  l.input == m.input && l.output == m.output && l.activation == m.activation &&
    l.forward + l.initStd == m.forward + m.initStd &&
    2 * l.forward + l.rateExponent == 2 * m.forward + m.rateExponent

/-- The two chains have the same length, and their layers agree up to rescaling the weights. -/
def sameScalings (net net' : Network) : Bool :=
  net.length == net'.length && (List.zipWith Layer.sameScaling net net').all id

/-! ## The function that a chain computes -/

/-- `n ^ (e / 2)`. -/
def scale (e : Int) (n : Nat) : ℝ := Real.sqrt n ^ e

/-- The identity or ReLU. -/
def Activation.eval : Activation → ℝ → ℝ
  | .identity => id
  | .relu => JaxHPLean.relu

/-- Matrices use (output,input) order. Only the bounded indices are read. -/
def Layer.eval (l : Layer) (n : Nat) (w : Nat → Nat → ℝ) (x : Nat → ℝ) : Nat → ℝ :=
  fun i ↦ if i < l.output.size n then
    l.activation.eval (scale l.forward n *
      ∑ j : Fin (l.input.size n), w i j * x j)
  else 0

/-- The layers of a chain applied in turn, the first one with the matrix `weights k`. -/
def evalFrom (n : Nat) (weights : Nat → Nat → Nat → ℝ) :
    Nat → Network → (Nat → ℝ) → (Nat → ℝ)
  | _, [], x => x
  | k, l :: ls, x => evalFrom n weights (k + 1) ls (l.eval n (weights k) x)

/-- The output of the chain at width `n`, with weights by layer, row and column. -/
def eval (net : Network) (n : Nat) (weights : Nat → Nat → Nat → ℝ)
    (x : Nat → ℝ) : Nat → ℝ := evalFrom n weights 0 net x

end JaxHPLean.FC

/-! ## Explicit Runge–Kutta methods -/
namespace JaxHPLean.RungeKutta

/-- An explicit Runge–Kutta method. Row `i` of `a` holds the coefficients of the
`i` earlier stages, so the first row is empty. `b` holds the final weights.
The step size is not stored here: it is part of the vector field. -/
structure Tableau where
  a : List (List Rat)
  b : List Rat
  deriving DecidableEq, Repr

/-- One stage: plain gradient descent. -/
def euler : Tableau := ⟨[[]], [1]⟩

/-- Heun's method, of order two. -/
def heun : Tableau := ⟨[[], [1]], [1/2, 1/2]⟩

/-- The classical method of order four. -/
def rk4 : Tableau := ⟨[[], [1/2], [0, 1/2], [0, 0, 1]], [1/6, 1/3, 1/3, 1/6]⟩

/-- The sum of the products of two lists of rationals. The library compiles this
definition without Mathlib, where the zero of the sum is `Zero.ofOfNat0`. It is named
here so that both files hold the same term. -/
def dot (c ks : List Rat) : Rat := @List.sum Rat _ Zero.ofOfNat0 (List.zipWith (· * ·) c ks)

variable {E F : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]

/-- The sum of the stages `ks` with coefficients `c`. -/
def combine (c : List ℚ) (ks : List E) : E :=
  (List.zipWith (fun (a : ℚ) k ↦ (a : ℝ) • k) c ks).sum

/-- The stages. Each one evaluates `G` at `θ` plus a combination of the earlier ones. -/
def stages (G : E → E) (θ : E) : List (List ℚ) → List E → List E
  | [], ks => ks
  | row :: rows, ks => stages G θ rows (ks ++ [G (θ + combine row ks)])

/-- One step of the method on the flow `θ' = G θ`. -/
def Tableau.step (T : Tableau) (G : E → E) (θ : E) : E := θ + combine T.b (stages G θ T.a [])

/-- The factor by which one step multiplies the solution of `r' = z r`. -/
def Tableau.stability (T : Tableau) (z : ℝ) : ℝ := T.step (fun r ↦ z * r) 1

/-- Four rationals: the state on which `Tableau.firstMovement` runs the method. -/
abbrev Quad := Rat × Rat × Rat × Rat

/-- `combine` on four rational coordinates. -/
def combineQuad (c : List Rat) (ks : List Quad) : Quad :=
  (dot c (ks.map (·.1)), dot c (ks.map (·.2.1)), dot c (ks.map (·.2.2.1)),
    dot c (ks.map (·.2.2.2)))

/-- The sum of two quadruples. -/
def addQuad (p q : Quad) : Quad := (p.1 + q.1, p.2.1 + q.2.1, p.2.2.1 + q.2.2.1, p.2.2.2 + q.2.2.2)

/-- `stages` on four rational coordinates. -/
def stagesQuad (G : Quad → Quad) (start : Quad) : List (List Rat) → List Quad → List Quad
  | [], ks => ks
  | row :: rows, ks => stagesQuad G start rows (ks ++ [G (addQuad start (combineQuad row ks))])

/-- The gradient flow of the one-hidden-layer linear network under maximal update, in
the limit of infinite width, on the four statistics of its weights that training
needs. The initial statistics are `(1, 0, 0, 1)`. -/
def firstField (η x y : Rat) (m : Quad) : Quad :=
  let g := -((x * (η * m.1 * m.2.2.1 + η * m.2.1 * m.2.2.2) - y) * x)
  (g * (η * η * m.2.2.1), g * m.2.2.2, g * m.1, g * (η * η * m.2.1))

/-- The limit of the mean squared movement of the hidden features at the first
step of the method `T`, at base rate `η` on the sample `(x, y)`. -/
def Tableau.firstMovement (T : Tableau) (η x y : Rat) : Rat :=
  let d := combineQuad T.b (stagesQuad (firstField η x y) (1, 0, 0, 1) T.a [])
  d.1 * d.1 + η * η * (d.2.1 * d.2.1)

end JaxHPLean.RungeKutta

/-! ## The scalar model and its limit on rationals -/

namespace JaxHPLean.FC
open JaxHPLean.RungeKutta

/-- One hidden identity layer with scalar input and output: the width exponents of the
forward multiplier and of the standard deviation of the output weights, and of the
learning rates of the input and output weights. The input weights have unit scale. -/
structure ScalarSpec where
  forward : Int
  initStd : Int
  lrIn : Int
  lrOut : Int

/-- The chain of the scalar model: input weights of unit scale, then the output weights. -/
def ScalarSpec.network (s : ScalarSpec) : Network :=
  [⟨.fixed 1, .width, .identity, 0, 0, s.lrIn⟩,
   ⟨.width, .fixed 1, .identity, s.forward, s.initStd, s.lrOut⟩]

/-- Twice the width exponents of the seven step coefficients. -/
def ScalarSpec.stepExponents (s : ScalarSpec) : List Int :=
  [s.lrIn - 2, 2 * (s.lrIn + s.forward + s.initStd), s.lrOut - 2 - 2 * s.initStd,
    2 * (s.lrOut + s.forward - s.initStd), 2 * s.forward + 2 * s.initStd + 2 + s.lrIn,
    2 * s.forward + 2 + s.lrOut, s.lrIn + s.lrOut + 2 * s.forward]

/-- Twice the width exponent of the initial output at input one. -/
def ScalarSpec.outputExponent (s : ScalarSpec) : Int := s.forward + s.initStd + 1

/-- No step coefficient and not the initial output grows with the width. -/
def ScalarSpec.boundedSteps (s : ScalarSpec) : Bool :=
  s.stepExponents.all (fun e ↦ decide (e ≤ 0)) && decide (s.outputExponent ≤ 0)

/-- Neither `a₂` nor `r` survives in the limit. -/
def ScalarSpec.freezes (s : ScalarSpec) : Bool :=
  decide (2 * (s.lrIn + s.forward + s.initStd) < 0) && decide (s.lrIn + s.lrOut + 2 * s.forward < 0)

/-- Seven step coefficients. -/
structure RatCoef where
  a₁ : Rat
  a₂ : Rat
  b₁ : Rat
  b₂ : Rat
  k₁ : Rat
  k₂ : Rat
  r : Rat

/-- The limit of `√n ^ e` as `n` grows, for `e ≤ 0`. -/
def survivesRat (e : Int) : Rat := if e = 0 then 1 else 0

/-- The limits of the seven step coefficients at base rate `η`. -/
def ScalarSpec.limitCoefRat (s : ScalarSpec) (η : Rat) : RatCoef :=
  ⟨η * survivesRat (s.lrIn - 2), η * η * survivesRat (2 * (s.lrIn + s.forward + s.initStd)),
    η * survivesRat (s.lrOut - 2 - 2 * s.initStd),
    η * η * survivesRat (2 * (s.lrOut + s.forward - s.initStd)),
    η * survivesRat (2 * s.forward + 2 * s.initStd + 2 + s.lrIn),
    η * survivesRat (2 * s.forward + 2 + s.lrOut),
    η * η * survivesRat (s.lrIn + s.lrOut + 2 * s.forward)⟩

/-- Three rational statistics: the two mean squares and the output. -/
abbrev Triple := Rat × Rat × Rat

/-- The three statistics after the unit map `m`. -/
def ratLift (c : RatCoef) (m : Quad) (S : Triple) : Triple :=
  (m.1 * m.1 * S.1 + 2 * c.a₁ * m.1 * m.2.1 * S.2.2 + c.a₂ * (m.2.1 * m.2.1) * S.2.1,
   c.b₂ * (m.2.2.1 * m.2.2.1) * S.1 + 2 * c.b₁ * m.2.2.1 * m.2.2.2 * S.2.2 +
     m.2.2.2 * m.2.2.2 * S.2.1,
   c.k₂ * m.1 * m.2.2.1 * S.1 + c.k₁ * m.2.1 * m.2.2.2 * S.2.1 +
     (m.1 * m.2.2.2 + c.r * m.2.1 * m.2.2.1) * S.2.2)

/-- The field of the unit map, on the sample `(x, y)`. -/
def ratUnitField (c : RatCoef) (x y : Rat) (S : Triple) (m : Quad) : Quad :=
  let g := -((x * (ratLift c m S).2.2 - y) * x)
  (g * (c.r * m.2.2.1), g * m.2.2.2, g * m.1, g * (c.r * m.2.1))

/-- The unit map of one step of the method `T`. -/
def ratStep (c : RatCoef) (T : Tableau) (x y : Rat) (S : Triple) : Quad :=
  addQuad (1, 0, 0, 1) (combineQuad T.b (stagesQuad (ratUnitField c x y S) (1, 0, 0, 1) T.a []))

/-- `t` steps on the repeated sample `(x, y)`. -/
def ratStatsTrain (c : RatCoef) (T : Tableau) (x y : Rat) : Nat → Triple → Triple
  | 0, S => S
  | t + 1, S => ratLift c (ratStep c T x y (ratStatsTrain c T x y t S)) (ratStatsTrain c T x y t S)

/-- The mean squared movement of the features in one step. -/
def ratMovement (c : RatCoef) (T : Tableau) (x y : Rat) (S : Triple) : Rat :=
  let m := ratStep c T x y S
  (m.1 - 1) * (m.1 - 1) * S.1 + 2 * c.a₁ * (m.1 - 1) * m.2.1 * S.2.2 +
    c.a₂ * (m.2.1 * m.2.1) * S.2.1

/-- The limiting residual on the sample after `t` steps, from the statistics `(1, 1, 0)`. -/
def ratResidual (c : RatCoef) (T : Tableau) (x y : Rat) (t : Nat) : Rat :=
  x * (ratStatsTrain c T x y t (1, 1, 0)).2.2 - y

end JaxHPLean.FC

/-- One hidden ReLU layer under maximal update. -/
def JaxHPLean.FC.ReLU.network : JaxHPLean.FC.Network :=
  [⟨.fixed 1, .width, .relu, 0, 0, 2⟩,
   ⟨.width, .fixed 1, .identity, 0, -2, -2⟩]

/-! ## Training -/
namespace JaxHPLean.FC
open JaxHPLean.RungeKutta

/-- All weights of a chain, by layer, row and column. Only the declared sizes are read. -/
abbrev Params := Nat → Nat → Nat → ℝ

/-- Replace one weight. -/
def Params.set (w : Params) (k i j : Nat) (t : ℝ) : Params :=
  Function.update w k (Function.update (w k) i (Function.update (w k i) j t))

/-- Half squared error on the sample `d = (input, target)`. -/
def trainLoss (net : Network) (n : Nat) (d : (Nat → ℝ) × (Nat → ℝ)) (w : Params) : ℝ :=
  (∑ i : Fin ((net.getLast?.map (·.output.size n)).getD 0), (eval net n w d.1 i - d.2 i) ^ 2) / 2

/-- A width exponent of layer `k`, and 0 beyond the last layer. -/
def exponentAt (net : Network) (f : Layer → Int) (k : Nat) : Int := (net[k]?.map f).getD 0

/-- The flow whose Euler step is SGD: minus the learning rate of the layer times the
derivative of the loss in that weight. -/
def trainField (net : Network) (n : Nat) (η : ℝ) (d : (Nat → ℝ) × (Nat → ℝ)) (w : Params) :
    Params := fun k i j ↦
  -(η * scale (exponentAt net Layer.rateExponent k) n *
    deriv (fun t ↦ trainLoss net n d (w.set k i j t)) (w k i j))

/-- The weights after `t` steps. `z` is the standard normal draw that the declared
standard deviations scale, and step `t` uses the sample `data t`. -/
def trained (net : Network) (T : Tableau) (η : ℝ) (data : Nat → (Nat → ℝ) × (Nat → ℝ)) (n : Nat)
    (z : Params) : Nat → Params
  | 0 => fun k i j ↦ scale (exponentAt net Layer.initStd k) n * z k i j
  | t + 1 => T.step (trainField net n η (data t)) (trained net T η data n z t)

end JaxHPLean.FC

/-! ## The law of the weights at initialization -/
namespace JaxHPLean

/-- A vector with `n` real coordinates. -/
abbrev Vec (n : ℕ) := Fin n → ℝ

/-- The mean `(1/n) ∑ᵢ xᵢ` of a vector over its `n` coordinates. It is zero when there are no
coordinates. -/
def average {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ := (∑ i, x i) / Fintype.card ι

/-- The mean square `(1/n) ∑ᵢ xᵢ²` of the coordinates of `x`, or ‖x‖₂²/n. It stays of order one
when each coordinate does and is zero for an empty index set. -/
def meanSquare {ι : Type*} [Fintype ι] (x : ι → ℝ) := average (fun i ↦ x i ^ 2)

namespace GaussianMatrix

/-- A matrix, as its rows. -/
abbrev Weights (rows cols : ℕ) := Fin rows → Vec cols

/-- Independent centered Gaussian entries of variance `v / n`. -/
abbrev rowLaw (n : ℕ) (v : ℝ≥0) : Measure (Vec n) :=
  Measure.pi fun _ ↦ gaussianReal 0 (v / n)

/-- Independent rows, each with the law `rowLaw n v`. -/
abbrev matrixLaw (m n : ℕ) (v : ℝ≥0) : Measure (Weights m n) :=
  Measure.pi fun _ ↦ rowLaw n v

end GaussianMatrix

/-- Keep integrability together with every evaluated expectation. This prevents a
totalized Bochner integral from passing a zero-moment test by default. -/
def HasMean {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (f : Ω → ℝ) (q : ℝ) : Prop :=
  Integrable f μ ∧ (∫ ω, f ω ∂μ) = q

end JaxHPLean

namespace JaxHPLean.FC
open MeasureTheory ProbabilityTheory GaussianMatrix
open scoped NNReal

/-- Variance before the fan-in division used by the shared Gaussian library. -/
def Layer.varianceBudget (l : Layer) (n : Nat) : ℝ≥0 :=
  (l.input.size n : ℝ≥0) * ⟨scale l.initStd n ^ 2, sq_nonneg _⟩

/-- The law of the weight matrix of the layer at width `n`: independent centered
Gaussian entries of standard deviation `n ^ (initStd / 2)`. -/
def Layer.weightLaw (l : Layer) (n : Nat) : Measure (Weights (l.output.size n) (l.input.size n)) :=
  matrixLaw (l.output.size n) (l.input.size n) (l.varianceBudget n)

/-- A matrix as a function of two natural numbers, zero outside its sizes. -/
def padMatrix {m d : Nat} (w : Weights m d) : Nat → Nat → ℝ :=
  fun i j ↦ if hi : i < m then if hj : j < d then w ⟨i, hi⟩ ⟨j, hj⟩ else 0 else 0

/-- The mean of the squares of the first `d` coordinates. -/
def vectorMeanSquare (d : Nat) (x : Nat → ℝ) : ℝ := meanSquare (fun i : Fin d ↦ x i)

/-- The law of the output of one layer with fresh weights, from the law of its input. -/
def advanceLaw (l : Layer) (n : Nat) (μ : Measure (Nat → ℝ)) : Measure (Nat → ℝ) :=
  (μ.prod (l.weightLaw n)).map (fun z ↦ l.eval n (padMatrix z.2) z.1)

/-- The law of the output of a chain at initialization, from the law of its input. -/
def runLaw (n : Nat) : Network → Measure (Nat → ℝ) → Measure (Nat → ℝ)
  | [], μ => μ
  | l :: ls, μ => runLaw n ls (advanceLaw l n μ)

/-- The output side of the last layer of a chain that starts from `d`. -/
def outputDim : Dim → Network → Dim
  | d, [] => d
  | _, l :: ls => outputDim l.output ls

/-- For every nonzero input, the expected mean square (mean squared coordinate) of
every hidden layer is one positive number at all widths, and that of the output
is bounded over all widths. -/
def StableInitialization (net : Network) (input : Dim) : Prop :=
  ∀ x : Nat → ℝ, 0 < vectorMeanSquare (input.size 1) x →
    (∀ k < net.length, ∃ q > (0 : ℝ), ∀ n ≠ 0,
      HasMean (runLaw n (net.take k) (Measure.dirac x))
        (vectorMeanSquare ((outputDim input (net.take k)).size n)) q) ∧
    ∃ Q : ℝ, ∀ n ≠ 0, ∃ q ≤ Q,
      HasMean (runLaw n net (Measure.dirac x)) (vectorMeanSquare ((outputDim input net).size n)) q

end JaxHPLean.FC

/-! ## The draw of a network with one hidden layer -/
namespace JaxHPLean.MuP
open MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology

variable {n : ℕ}

/-- The weights: unit `i` holds its input weight and its output weight. -/
abbrev Net (n : ℕ) := Fin n → ℝ × ℝ

/-- One unit's draw: two independent standard normal numbers. -/
abbrev unitLaw : Measure (ℝ × ℝ) := (gaussianReal 0 1).prod (gaussianReal 0 1)

/-- The draw of all `n` units, independent across units. -/
abbrev drawLaw (n : ℕ) : Measure (Net n) := Measure.pi fun _ ↦ unitLaw

end JaxHPLean.MuP

namespace JaxHPLean.FC
open MeasureTheory ProbabilityTheory Filter
open scoped Topology

/-- The draw of a one-hidden-layer network as weights of a chain: layer 0 holds the
input weights as a column, layer 1 the output weights as a row. -/
def scalarWeights {n : Nat} (θ : MuP.Net n) : Nat → Nat → Nat → ℝ
  | 0, i, _ => if h : i < n then (θ ⟨i, h⟩).1 else 0
  | _ + 1, _, j => if h : j < n then (θ ⟨j, h⟩).2 else 0

end JaxHPLean.FC

/-! ## The desiderata

`net` is trained by the method `T` (`euler` is SGD) at the base rate `η`, which stays
fixed as the width `n` grows. Every step uses the sample `d = (input, target)`. -/
namespace JaxHPLean.Desiderata.Dense
open JaxHPLean.FC JaxHPLean.RungeKutta

/-- The output at input `x` after `t` steps, from the standard normal draw `z`. -/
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

/-- Stable initialization. For every nonzero input, the expected mean square of every hidden
layer is one positive number at all widths, and that of the output is bounded over all
widths. -/
def StableInit (net : Network) : Prop :=
  ∀ first, net.head? = some first → StableInitialization net first.input

/-- No explosion. After any number of steps and at every input, the output is bounded in
probability as the width grows. -/
def StaysBounded (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∀ (t : ℕ) (x ρ : ℝ), 0 < ρ →
    ∃ M : ℝ, ∀ᶠ n in atTop, (MuP.drawLaw n).real {z | M ≤ |output net T η d t x z|} ≤ ρ

/-- Explosion. After some number of steps, at some input, the output leaves every bounded
set as the width grows. -/
def Explodes (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∃ t x, ∀ M : ℝ, Tendsto (fun n ↦ (MuP.drawLaw n).real {z | |output net T η d t x z| ≤ M})
    atTop (𝓝 0)

/-- Feature learning. The mean squared movement of the hidden features in the first step
converges in probability to a positive number. -/
def FeaturesMove (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∃ m > (0 : ℝ), ∀ δ > (0 : ℝ),
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z | δ ≤ |movement net T η d 0 z - m|}) atTop (𝓝 0)

/-- Frozen features. The mean squared movement of the hidden features vanishes in
probability in every step. -/
def FeaturesFrozen (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∀ (t : ℕ), ∀ δ > (0 : ℝ),
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z | δ ≤ movement net T η d t z}) atTop (𝓝 0)

/-- Fixed residual factor. After every number `t` of steps, the residual on the sample is `κ ^ t`
times the initial residual, up to an error that vanishes in probability as the width
grows. -/
def ResidualFactor (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (κ : ℝ) : Prop :=
  ∀ (t : ℕ) (δ : ℝ), 0 < δ → Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
    δ ≤ |(output net T η d t d.1 z - d.2) - κ ^ t * (output net T η d 0 d.1 z - d.2)|}) atTop (𝓝 0)

/-- Step-size stability. The network has a fixed residual factor with `|κ| < 1`, so
that the residual shrinks geometrically. -/
def StepSizeStable (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∃ κ, |κ| < 1 ∧ ResidualFactor net T η d κ

/-- The network follows a recipe: one hidden identity layer with scalar input and output,
whose width exponents are those of the recipe up to rescaling the weights. -/
def Follows (net : Network) (r : FC.Recipe) : Prop := sameScalings net (scalar r) = true

/-- The network is the scalar model `s` up to rescaling the weights. -/
def IsScalar (net : Network) (s : ScalarSpec) : Prop := sameScalings net s.network = true

/-- From every draw, after every number of steps and on every input, the two chains
compute the same values at every layer. -/
def TrainsAlike (net net' : Network) : Prop :=
  ∀ (T : Tableau) (η : ℝ) (data : Nat → (Nat → ℝ) × (Nat → ℝ)) (n : Nat), n ≠ 0 →
    ∀ (z : Params) (t k : Nat) (x : Nat → ℝ),
      eval (net.take k) n (trained net T η data n z t) x =
        eval (net'.take k) n (trained net' T η data n z t) x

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
def ReluFeaturesMove (net : Network) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Prop :=
  ∃ m > (0 : ℝ), ∀ δ > (0 : ℝ),
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z | δ ≤ |preMovement net T η d 0 z - m|}) atTop (𝓝 0)

end JaxHPLean.Desiderata.Dense

/-! ## The statements -/

namespace JaxHPLean.RungeKutta

/-- SGD is stable exactly when the rate times the curvature `x` is strictly between 0 and 2. -/
theorem euler_stable_iff (x : ℝ) : |euler.stability (-x)| < 1 ↔ 0 < x ∧ x < 2 := by
  sorry

/-- Heun's method has the same stable range as SGD. -/
theorem heun_stable_iff (x : ℝ) : |heun.stability (-x)| < 1 ↔ 0 < x ∧ x < 2 := by
  sorry

/-- The right end of the interval is the real root of `x³ - 4x² + 12x - 24`,
about 2.785. -/
theorem rk4_stable_iff (x : ℝ) :
    |rk4.stability (-x)| < 1 ↔ 0 < x ∧ x ^ 3 - 4 * x ^ 2 + 12 * x < 24 := by
  sorry

end JaxHPLean.RungeKutta

namespace JaxHPLean.Desiderata.Dense
open JaxHPLean.FC JaxHPLean.RungeKutta

/-- A valid chain of any depth has a stable initialization exactly when its width
exponents balance. -/
theorem stable_init_iff {net : Network} (hv : valid net = true) :
    StableInit net ↔ stableInit net = true := by
  sorry

/-- Maximal update stays bounded, under any Runge–Kutta method, rate and sample. -/
theorem mup_stays_bounded {net : Network} (h : Follows net .maximalUpdate) (T : Tableau) (η : ℝ)
    (d : ℝ × ℝ) : StaysBounded net T η d := by
  sorry

/-- Neural tangent stays bounded, under any Runge–Kutta method, rate and sample. -/
theorem nt_stays_bounded {net : Network} (h : Follows net .neuralTangent) (T : Tableau) (η : ℝ)
    (d : ℝ × ℝ) : StaysBounded net T η d := by
  sorry

/-- The standard parametrization explodes under SGD at a fixed nonzero rate, on a sample
with nonzero input. -/
theorem sp_explodes {net : Network} (h : Follows net .standard) (η : ℝ) (d : ℝ × ℝ) (hη : η ≠ 0)
    (hx : d.1 ≠ 0) : Explodes net euler η d := by
  sorry

/-- Maximal update learns features, under any Runge–Kutta method at a rational rate and
sample, exactly when the rational number `T.firstMovement` is not zero. -/
theorem mup_features_move_iff {net : Network} (h : Follows net .maximalUpdate) (T : Tableau)
    (η x y : ℚ) : FeaturesMove net T η (x, y) ↔ T.firstMovement η x y ≠ 0 := by
  sorry

/-- Neural tangent features are frozen, under any Runge–Kutta method, rate and sample. -/
theorem nt_features_frozen {net : Network} (h : Follows net .neuralTangent) (T : Tableau) (η : ℝ)
    (d : ℝ × ℝ) : FeaturesFrozen net T η d := by
  sorry

/-- Neural tangent has a fixed residual factor. The factor is the stability polynomial of
the method at `-2 η x²`. -/
theorem nt_residual_factor {net : Network} (h : Follows net .neuralTangent) (T : Tableau) (η : ℝ)
    (d : ℝ × ℝ) : ResidualFactor net T η d (T.stability (-(2 * η * d.1 ^ 2))) := by
  sorry

/-- On a nonzero sample, neural tangent training is step-size stable exactly when the
stability polynomial at `-2 η x²` is below one in absolute value. -/
theorem nt_step_size_stable_iff {net : Network} (h : Follows net .neuralTangent) (T : Tableau)
    (η : ℝ) (d : ℝ × ℝ) (hd : d ≠ (0, 0)) :
    StepSizeStable net T η d ↔ |T.stability (-(2 * η * d.1 ^ 2))| < 1 := by
  sorry

/-- Rescaling the weights leaves training unchanged, in the terms of the certificates. -/
theorem rescaled_trains_alike {net net' : Network} (h : sameScalings net net' = true) :
    TrainsAlike net net' := by
  sorry

/-- On one sample a fixed residual factor does not exclude feature learning: under maximal update,
SGD at rate `1/2` on `(1, 1)` fits the sample in one step and the features move. -/
theorem residual_factor_allows_features :
    ResidualFactor (scalar .maximalUpdate) euler (1 / 2) (1, 1) 0 ∧
      FeaturesMove (scalar .maximalUpdate) euler (1 / 2) (1, 1) := by
  sorry

/-- Every scalar model whose steps stay bounded stays bounded. -/
theorem bounded_stays_bounded {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : StaysBounded net T η d := by
  sorry

/-- If moreover `a₂` and `r` vanish in the limit, the features are frozen. -/
theorem bounded_features_frozen {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (hf : s.freezes = true) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) :
    FeaturesFrozen net T η d := by
  sorry

/-- If the initial output vanishes, feature learning is decided by a rational number. -/
theorem bounded_features_move_iff {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (h0 : s.outputExponent < 0) (T : Tableau) (η x y : ℚ) :
    FeaturesMove net T η (x, y) ↔ ratMovement (s.limitCoefRat η) T x y (1, 1, 0) ≠ 0 := by
  sorry

/-- If the limiting residuals after zero, one and two steps are not geometric, no fixed
factor describes the residual. -/
theorem bounded_not_residual_factor {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (hs : s.boundedSteps = true) (h0 : s.outputExponent < 0) (T : Tableau) (η x y : ℚ)
    (hk : ratResidual (s.limitCoefRat η) T x y 0 * ratResidual (s.limitCoefRat η) T x y 2 ≠
      ratResidual (s.limitCoefRat η) T x y 1 ^ 2) (κ : ℝ) :
    ¬ ResidualFactor net T η (x, y) κ := by
  sorry

/-- A scalar model whose initial output grows explodes. -/
theorem growing_output_explodes {net : Network} {s : ScalarSpec} (h : IsScalar net s)
    (h0 : 0 < s.outputExponent) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : Explodes net T η d := by
  sorry

/-- One ReLU layer under maximal update, up to rescaling, trained by SGD on `(1, y)`: the
preactivations move in the first step exactly when the rate and the target are not zero. -/
theorem relu_features_move_iff {net : Network} (h : sameScalings net ReLU.network = true)
    (η y : ℝ) : ReluFeaturesMove net euler η (1, y) ↔ η ≠ 0 ∧ y ≠ 0 := by
  sorry

end JaxHPLean.Desiderata.Dense
