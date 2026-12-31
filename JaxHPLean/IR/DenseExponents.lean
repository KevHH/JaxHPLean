/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.DenseSyntax

/-! Width-exponent arithmetic on the dense-chain IR. Core Lean only.

`stableInit` is the exact criterion for a stable initialization: see
`Networks/DenseStability.lean` for the theorem. The rest is the classification of Yang and
Hu, "Feature learning in infinite-width neural networks" (arXiv:2011.14522v3),
Definition 3.2 and Theorems 3.3, 3.4, 3.6 and 3.8. Those theorems are NOT proved
in this library, so a report may use them only as a diagnostic. They assume SGD
and a tanh or smoothed ReLU activation. The paper notes that the feature learning
and kernel dichotomy fails for linear activations. -/

@[expose] public section

namespace JaxHPLean.FC

/-- The expected mean square of every hidden layer is constant in the width, and that
of the output does not grow. -/
def stableInit (net : Network) : Bool :=
  let e := initMeanSquareExponents net
  e.dropLast.all (· == 0) && e.getLast?.all (· ≤ 0)

/-- Two layers that rescaling the weights turns into each other: the same shape
and activation, the same scale of the effective weight and the same effective
learning rate (Eq. 5 of the paper). `rescaling_invariance` in
`Networks/DenseTraining.lean` proves that this leaves training unchanged. -/
def Layer.sameScaling (l m : Layer) : Bool :=
  l.input == m.input && l.output == m.output && l.activation == m.activation &&
    l.forward + l.initStd == m.forward + m.initStd &&
    2 * l.forward + l.rateExponent == 2 * m.forward + m.rateExponent

/-- The two chains have the same length, and their layers agree up to rescaling the weights. -/
def sameScalings (net net' : Network) : Bool :=
  net.length == net'.length && (List.zipWith Layer.sameScaling net net').all id

/-- The network is the recipe up to rescaling the weights. -/
def equivalentRecipe (net : Network) (r : Recipe) : Bool :=
  valid net && net.all fun l ↦ l.sameScaling (r.layer l)

/-! In the paper a weight is `n^(-a) w`, with `w` of standard deviation `n^(-b)`
and learning rate `η n^(-c)`. Rescaling brings every layer to `c = 0`. The numbers
below are four times the exponents of the paper, so that they are integers. -/

/-- `4 (a + b)` of a layer. -/
def Layer.abSum (l : Layer) : Int := -2 * (l.forward + l.initStd)

/-- `4 (2a + c)` of a layer. -/
def Layer.acSum (l : Layer) : Int := -2 * (2 * l.forward + l.rateExponent)

/-- `4 r` of Definition 3.2. Features move by `n^(-r)` in one step. -/
def featureExponent (net : Network) : Int :=
  match net.getLast?, net.dropLast with
  | some last, first :: hidden =>
    min last.abSum last.acSum - 4 + (hidden.map Layer.acSum).foldl min (first.acSum + 4)
  | _, _ => 0

/-- Theorem 3.3: features and outputs stay bounded during SGD. -/
def abcStable (net : Network) : Bool :=
  match net.getLast?, net.dropLast with
  | some last, first :: hidden =>
    first.abSum == 0 && hidden.all (·.abSum == 2) && last.abSum ≥ 2 &&
      featureExponent net ≥ 0 && last.acSum ≥ 4 && last.abSum + featureExponent net ≥ 4
  | _, _ => false

/-- Theorem 3.4: the output of a stable network moves during training. -/
def abcNontrivial (net : Network) : Bool :=
  match net.getLast? with
  | some last => last.abSum + featureExponent net == 4 || last.acSum == 4
  | none => false

end JaxHPLean.FC
