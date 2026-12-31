/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.DenseSyntax
public import JaxHPLean.IR.RungeKuttaSyntax

/-! A declared training setup: the instance that the checker judges. Core Lean only. -/

@[expose] public section

namespace JaxHPLean.FC
open RungeKutta

/-- A width family of dense chains, the optimizer, its base learning rate (fixed
as the width grows) and the one sample on which every step is taken. -/
structure Setup where
  /-- The width family of dense chains. -/
  network : Network
  /-- The optimizer, an explicit Runge–Kutta method. -/
  method : Tableau
  /-- The base learning rate, fixed as the width grows. -/
  rate : Rat
  /-- The input of the sample. -/
  input : List Rat
  /-- The target of the sample. -/
  target : List Rat
  deriving DecidableEq, Repr

/-- Why a setup is outside the language, or `none` if it is inside. -/
def Setup.problem (s : Setup) : Option String :=
  let sizes := (s.network.head?.map Layer.input, s.network.getLast?.map Layer.output)
  if !valid s.network then
    some "the layers must form a chain from a fixed input size through hidden layers of width \
      \"n\" to a fixed output size, with a linear last layer"
  else if !s.method.valid then
    some "the optimizer must be an explicit Runge-Kutta tableau: row i of a has i entries and \
      b has one entry per row"
  else if s.rate ≤ 0 then some "the learning rate must be positive"
  else if sizes != (some (.fixed s.input.length), some (.fixed s.target.length)) then
    some "the sample does not have the declared input and output sizes"
  else none

end JaxHPLean.FC
