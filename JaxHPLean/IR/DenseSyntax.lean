/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

/-! A width-family IR for bias-free dense chains: the syntax. Integers store
twice the exponent of n. Recipe recognition is syntactic, not a training
theorem. This file uses only core Lean, so executables can import it without
mathlib. The real-valued semantics are in `Networks/Dense.lean`. -/

@[expose] public section

namespace JaxHPLean.FC

/-- The size of one side of a layer in a family of networks indexed by the width `n`: a fixed
number, as for the input and the output, or the width `n` itself. -/
inductive Dim where
  /-- A size that does not change with the width. -/
  | fixed (size : Nat)
  /-- The width `n`. -/
  | width
  deriving DecidableEq, Repr

/-- The number of coordinates of the side at width `n`. -/
def Dim.size (n : Nat) : Dim → Nat
  | .fixed d => d
  | .width => n

/-- Twice the exponent of `n` in the size of the side: 0 for a fixed size and 2 for the width,
since the integers of this IR count powers of `√n`. -/
def Dim.growth : Dim → Int
  | .fixed _ => 0
  | .width => 2

/-- The function a layer applies to each coordinate after its linear map: the identity or
ReLU. -/
inductive Activation where
  | identity
  | relu
  deriving DecidableEq, Repr

/-- One bias-free dense layer of the width family. The three integers are powers of `√n`: at
width `n` the layer multiplies its matrix product by `√n ^ forward`, its weights start with
standard deviation `√n ^ initStd`, and their learning rate is the base rate times
`√n ^ rateExponent`. -/
structure Layer where
  /-- The size of the input, the fan-in. -/
  input : Dim
  /-- The size of the output. -/
  output : Dim
  /-- The activation applied after the matrix product. -/
  activation : Activation
  /-- The power of `√n` in the forward multiplier. -/
  forward : Int
  /-- The power of `√n` in the standard deviation of the initial weights. -/
  initStd : Int
  /-- The power of `√n` in the learning rate of the weights. -/
  rateExponent : Int
  deriving DecidableEq, Repr

/-- A bias-free dense chain: its layers in the order in which they are applied, the first one
reading the input. -/
abbrev Network := List Layer

/-- The three parametrizations that the IR recognizes, each a rule for the exponents of every
layer (`Recipe.layer`). -/
inductive Recipe where
  /-- The standard parametrization: fan-in initialization and one learning rate. -/
  | standard
  /-- The maximal update parametrization (μP) of Yang and Hu. -/
  | maximalUpdate
  /-- The neural tangent parametrization: unit initialization and multiplier `1/√n`. -/
  | neuralTangent
  deriving DecidableEq, Repr

/-- Whether the layers can be applied in order to an input of the given size: the input size of
each layer is the output size of the one before it. -/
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

/-- The layer `l` with the exponents that recipe `r` prescribes. A layer with a fixed-size input
is an input layer, one with a fixed-size output a readout, and any other is hidden. Standard:
standard deviation `1/√n` after the input layer. Maximal update: standard deviation `1/√n` in
hidden layers and `1/n` in the readout, rate `η n` at the input and `η / n` at the readout.
Neural tangent: multiplier `1/√n` after the input layer. All other factors are 1.
See Yang and Hu, arXiv:2011.14522v3, Table 1 and the rescaling in Eq. 5. -/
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

/-- Whether `net` is a well-formed chain (`valid`) whose every layer carries exactly the
exponents of recipe `r`. The test is syntactic; the training theorems are elsewhere. -/
def matchesRecipe (net : Network) (r : Recipe) : Bool :=
  valid net && net.all fun l ↦ decide (l = r.layer l)

/-- The parametrizations in the order used for classification and reporting. -/
def Recipe.all : List Recipe := [.standard, .maximalUpdate, .neuralTangent]

/-- Twice the width exponent of the coordinate second moment, propagated through
independent centered dense layers. This extracts a balance, not independence. -/
def Layer.meanSquareExponent (l : Layer) : Int :=
  l.input.growth + 2 * l.forward + 2 * l.initStd

/-- For each layer of `net`, twice the width exponent of the expected mean square after that
layer at initialization: the running sums of `Layer.meanSquareExponent`. -/
def initMeanSquareExponents (net : Network) : List Int :=
  (net.foldl (fun (s : Int × List Int) l ↦
    let q := s.1 + l.meanSquareExponent
    (q, s.2 ++ [q])) (0, [])).2

/-- The smallest chain of recipe `r`: scalar input, one hidden identity layer of width `n`, and
scalar output. -/
def scalar (r : Recipe) : Network :=
  [r.layer ⟨.fixed 1, .width, .identity, 0, 0, 0⟩,
   r.layer ⟨.width, .fixed 1, .identity, 0, 0, 0⟩]

/-- The power of `√n` in `meanSquareProduct`: the sum of the layers' `Layer.meanSquareExponent`. -/
def totalMeanSquareExponent : Network → Int
  | [] => 0
  | l :: ls => totalMeanSquareExponent ls + l.meanSquareExponent

/-- The scalar ReLU network as a dense chain under maximal update: ReLU input layer of unit scale
with rate `η n`, then a readout of standard deviation `1/n` with rate `η / n`. -/
def ReLU.network : Network :=
  [⟨.fixed 1, .width, .relu, 0, 0, 2⟩,
   ⟨.width, .fixed 1, .identity, 0, -2, -2⟩]

end JaxHPLean.FC
