/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.DenseSyntax
public import JaxHPLean.IR.FirstMovement

/-! The scalar model with one hidden identity layer, as width exponents, and the exact
limit of its training on rationals. Core Lean only, so that the checker can evaluate it.

`ScalarSpec.stepExponents` are the powers of `√n` in the seven step coefficients of the
model, and `ScalarSpec.outputExponent` that of its initial output. `MuP/LinearNetwork/
BoundedSteps.lean` proves that a model none of whose eight exponents is positive has an exact
limit as the width grows: the recursion below, with each coefficient replaced by its
limit `ScalarSpec.limitCoefRat`, started from both mean squares equal to one and the draw's
own initial output (`bounded_output_limit`). If the initial output exponent is negative,
the start is `(1, 1, 0)` and the limit is deterministic (`bounded_output_deterministic`). For a
rational rate and sample, the functions below compute that deterministic limit exactly. -/

@[expose] public section

namespace JaxHPLean.FC
open JaxHPLean.RungeKutta

/-- One hidden identity layer with scalar input and output: the width exponents of the
forward multiplier and of the standard deviation of the output weights, and of the
learning rates of the input and output weights. The input weights have unit scale. -/
structure ScalarSpec where
  /-- The power of `√n` in the forward multiplier of the readout. -/
  forward : Int
  /-- The power of `√n` in the standard deviation of the initial output weights. -/
  initStd : Int
  /-- The power of `√n` in the learning rate of the input weights. -/
  lrIn : Int
  /-- The power of `√n` in the learning rate of the output weights. -/
  lrOut : Int
  deriving DecidableEq, Repr

/-- The model as a dense chain: an input layer of unit scale with rate exponent `lrIn`, then a
readout with the exponents `forward`, `initStd` and `lrOut`. -/
def ScalarSpec.network (s : ScalarSpec) : Network :=
  [⟨.fixed 1, .width, .identity, 0, 0, s.lrIn⟩,
   ⟨.width, .fixed 1, .identity, s.forward, s.initStd, s.lrOut⟩]

/-- The scalar model that a chain equals up to rescaling the weights: one hidden identity
layer, scalar input and output, and input weights of unit scale. -/
def ScalarSpec.ofChain : Network → Option ScalarSpec
  | [a, b] =>
    if a.input = .fixed 1 ∧ a.output = .width ∧ a.activation = .identity ∧
        a.forward + a.initStd = 0 ∧ b.input = .width ∧ b.output = .fixed 1 ∧
        b.activation = .identity then
      some ⟨b.forward, b.initStd, 2 * a.forward + a.rateExponent, b.rateExponent⟩
    else none
  | _ => none

/-- Powers of `√n` multiplying the rate or its square in the seven step coefficients. -/
structure StepPowers where
  /-- The power of `√n` in the coefficient `a₁` of `MuP.Coef`. -/
  a₁ : Int
  /-- The power of `√n` in the coefficient `a₂`. -/
  a₂ : Int
  /-- The power of `√n` in the coefficient `b₁`. -/
  b₁ : Int
  /-- The power of `√n` in the coefficient `b₂`. -/
  b₂ : Int
  /-- The power of `√n` in the gain `k₁`. -/
  k₁ : Int
  /-- The power of `√n` in the gain `k₂`. -/
  k₂ : Int
  /-- The power of `√n` in the cross term `r`. -/
  r : Int

/-- Width dependence of the two mean-square updates, the two gains and the cross term. -/
def ScalarSpec.stepPowers (s : ScalarSpec) : StepPowers where
  a₁ := s.lrIn - 2
  a₂ := 2 * (s.lrIn + s.forward + s.initStd)
  b₁ := s.lrOut - 2 - 2 * s.initStd
  b₂ := 2 * (s.lrOut + s.forward - s.initStd)
  k₁ := 2 * s.forward + 2 * s.initStd + 2 + s.lrIn
  k₂ := 2 * s.forward + 2 + s.lrOut
  r := s.lrIn + s.lrOut + 2 * s.forward

/-- Twice the width exponents of the seven step coefficients, in the order
`a₁, a₂, b₁, b₂, k₁, k₂, r` of `MuP.Coef`: each coefficient is `η` or `η²` times `√n` to
this power. -/
def ScalarSpec.stepExponents (s : ScalarSpec) : List Int :=
  [s.lrIn - 2, 2 * (s.lrIn + s.forward + s.initStd), s.lrOut - 2 - 2 * s.initStd,
    2 * (s.lrOut + s.forward - s.initStd), 2 * s.forward + 2 * s.initStd + 2 + s.lrIn,
    2 * s.forward + 2 + s.lrOut, s.lrIn + s.lrOut + 2 * s.forward]

/-- Twice the width exponent of the initial output at input one. -/
def ScalarSpec.outputExponent (s : ScalarSpec) : Int := s.forward + s.initStd + 1

/-- No step coefficient and not the initial output grows with the width. -/
def ScalarSpec.boundedSteps (s : ScalarSpec) : Bool :=
  s.stepExponents.all (fun e ↦ decide (e ≤ 0)) && decide (s.outputExponent ≤ 0)

/-- The exponents of `a₂` and `r` are both negative. If the steps are also bounded
(`boundedSteps`), the hidden features are frozen (`frozen_of`). Without bounded steps this does
not follow: a growing initial output can still move them. -/
def ScalarSpec.freezes (s : ScalarSpec) : Bool :=
  decide (2 * (s.lrIn + s.forward + s.initStd) < 0) && decide (s.lrIn + s.lrOut + 2 * s.forward < 0)

/-! ## The limiting recursion on rationals -/

/-- Seven step coefficients, in the order of `MuP.Coef`. -/
structure RatCoef where
  /-- The coefficient `a₁` of `MuP.Coef`. -/
  a₁ : Rat
  /-- The coefficient `a₂`. -/
  a₂ : Rat
  /-- The coefficient `b₁`. -/
  b₁ : Rat
  /-- The coefficient `b₂`. -/
  b₂ : Rat
  /-- The gain `k₁`. -/
  k₁ : Rat
  /-- The gain `k₂`. -/
  k₂ : Rat
  /-- The cross term `r`. -/
  r : Rat
  deriving Repr

/-- The limit of `√n ^ e` as `n` grows, for `e ≤ 0`. -/
def survivesRat (e : Int) : Rat := if e = 0 then 1 else 0

/-- The limits of the seven step coefficients at base rate `η`, when no step exponent is
positive. A positive exponent also gives `0` here; for `η ≠ 0` its coefficient then grows
with the width. -/
def ScalarSpec.limitCoefRat (s : ScalarSpec) (η : Rat) : RatCoef :=
  ⟨η * survivesRat (s.lrIn - 2), η * η * survivesRat (2 * (s.lrIn + s.forward + s.initStd)),
    η * survivesRat (s.lrOut - 2 - 2 * s.initStd),
    η * η * survivesRat (2 * (s.lrOut + s.forward - s.initStd)),
    η * survivesRat (2 * s.forward + 2 * s.initStd + 2 + s.lrIn),
    η * survivesRat (2 * s.forward + 2 + s.lrOut),
    η * η * survivesRat (s.lrIn + s.lrOut + 2 * s.forward)⟩

/-! The comparator's challenge states `stepExponents`, `freezes` and `limitCoefRat` with their
formulas written out, so they keep that form. The three theorems below check that they read the
fields of `stepPowers`: changing one formula without the other breaks them. -/

/-- `stepExponents` lists the fields of `stepPowers` in the order of `MuP.Coef`. -/
theorem ScalarSpec.stepExponents_eq (s : ScalarSpec) :
    s.stepExponents = [s.stepPowers.a₁, s.stepPowers.a₂, s.stepPowers.b₁, s.stepPowers.b₂,
      s.stepPowers.k₁, s.stepPowers.k₂, s.stepPowers.r] := rfl

/-- `freezes` tests the fields `a₂` and `r` of `stepPowers`. -/
theorem ScalarSpec.freezes_eq (s : ScalarSpec) :
    s.freezes = (decide (s.stepPowers.a₂ < 0) && decide (s.stepPowers.r < 0)) := rfl

/-- `limitCoefRat` keeps a coefficient exactly when its field of `stepPowers` is zero. -/
theorem ScalarSpec.limitCoefRat_eq (s : ScalarSpec) (η : Rat) :
    s.limitCoefRat η =
      ⟨η * survivesRat s.stepPowers.a₁, η * η * survivesRat s.stepPowers.a₂,
        η * survivesRat s.stepPowers.b₁, η * η * survivesRat s.stepPowers.b₂,
        η * survivesRat s.stepPowers.k₁, η * survivesRat s.stepPowers.k₂,
        η * η * survivesRat s.stepPowers.r⟩ := rfl

/-- The statistics `(A, B, F)` of `MuP.stats` on rationals: hidden mean square, normalized readout
mean square, and output at input one. -/
abbrev Triple := Rat × Rat × Rat

/-- `MuP.lift` on rationals: the statistics after the unit map `m`. -/
def ratLift (c : RatCoef) (m : Quad) (S : Triple) : Triple :=
  (m.1 * m.1 * S.1 + 2 * c.a₁ * m.1 * m.2.1 * S.2.2 + c.a₂ * (m.2.1 * m.2.1) * S.2.1,
   c.b₂ * (m.2.2.1 * m.2.2.1) * S.1 + 2 * c.b₁ * m.2.2.1 * m.2.2.2 * S.2.2 +
     m.2.2.2 * m.2.2.2 * S.2.1,
   c.k₂ * m.1 * m.2.2.1 * S.1 + c.k₁ * m.2.1 * m.2.2.2 * S.2.1 +
     (m.1 * m.2.2.2 + c.r * m.2.1 * m.2.2.1) * S.2.2)

/-- `MuP.unitField` on rationals, on the sample `(x, y)`. -/
def ratUnitField (c : RatCoef) (x y : Rat) (S : Triple) (m : Quad) : Quad :=
  let g := -((x * (ratLift c m S).2.2 - y) * x)
  (g * (c.r * m.2.2.1), g * m.2.2.2, g * m.1, g * (c.r * m.2.1))

/-- The unit map of one step of the method `T`. -/
def ratStep (c : RatCoef) (T : Tableau) (x y : Rat) (S : Triple) : Quad :=
  addQuad (1, 0, 0, 1) (combineQuad T.b (stagesQuad (ratUnitField c x y S) (1, 0, 0, 1) T.a []))

/-- `t` steps of `MuP.rkStatsTrain` on the repeated sample `(x, y)`. -/
def ratStatsTrain (c : RatCoef) (T : Tableau) (x y : Rat) : Nat → Triple → Triple
  | 0, S => S
  | t + 1, S => ratLift c (ratStep c T x y (ratStatsTrain c T x y t S)) (ratStatsTrain c T x y t S)

/-- `MuP.rkMovement` on rationals: the mean squared movement of the features in one step. -/
def ratMovement (c : RatCoef) (T : Tableau) (x y : Rat) (S : Triple) : Rat :=
  let m := ratStep c T x y S
  (m.1 - 1) * (m.1 - 1) * S.1 + 2 * c.a₁ * (m.1 - 1) * m.2.1 * S.2.2 +
    c.a₂ * (m.2.1 * m.2.1) * S.2.1

/-- The limiting residual on the sample after `t` steps, from the statistics `(1, 1, 0)`. -/
def ratResidual (c : RatCoef) (T : Tableau) (x y : Rat) (t : Nat) : Rat :=
  x * (ratStatsTrain c T x y t (1, 1, 0)).2.2 - y

end JaxHPLean.FC
