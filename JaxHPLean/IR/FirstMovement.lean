/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.RungeKuttaSyntax

/-! The limiting feature movement of the first step under maximal update, computed
exactly on rationals. Core Lean only, so that the checker can evaluate it.
`mup_features_move_iff` in `MuP/LinearNetwork/BoundedSteps.lean` is the theorem about it. -/

@[expose] public section

namespace JaxHPLean.RungeKutta

/-- The four numbers `(a, b, c, e)` of `MuP.unitMap` on rationals: the common linear map that a
step applies to the input and output weights of every hidden unit. -/
abbrev Quad := Rat × Rat × Rat × Rat

/-- The combination `∑ j, c j • ks j` of quadruples, coordinate by coordinate, with the
coefficients `c` of a row of a tableau. -/
def combineQuad (c : List Rat) (ks : List Quad) : Quad :=
  (dot c (ks.map (·.1)), dot c (ks.map (·.2.1)), dot c (ks.map (·.2.2.1)),
    dot c (ks.map (·.2.2.2)))

/-- The coordinatewise sum of two quadruples. -/
def addQuad (p q : Quad) : Quad := (p.1 + q.1, p.2.1 + q.2.1, p.2.2.1 + q.2.2.1, p.2.2.2 + q.2.2.2)

/-- The stages of one explicit Runge–Kutta step for the field `G` from `start`: each row `a` of
the tableau appends the stage `G (start + ∑ j, a j • k j)` to the stages `k` already computed. -/
def stagesQuad (G : Quad → Quad) (start : Quad) : List (List Rat) → List Quad → List Quad
  | [], ks => ks
  | row :: rows, ks => stagesQuad G start rows (ks ++ [G (addQuad start (combineQuad row ks))])

/-- `MuP.unitField (mupCoef η) (x, y)` at the limiting initial statistics `(1, 1, 0)`. -/
def firstField (η x y : Rat) (m : Quad) : Quad :=
  let g := -((x * (η * m.1 * m.2.2.1 + η * m.2.1 * m.2.2.2) - y) * x)
  (g * (η * η * m.2.2.1), g * m.2.2.2, g * m.1, g * (η * η * m.2.1))

/-- The limit of the mean squared movement of the hidden features at the first
step of the method `T`, at base rate `η` on the sample `(x, y)`. -/
def Tableau.firstMovement (T : Tableau) (η x y : Rat) : Rat :=
  let d := combineQuad T.b (stagesQuad (firstField η x y) (1, 0, 0, 1) T.a [])
  d.1 * d.1 + η * η * (d.2.1 * d.2.1)

end JaxHPLean.RungeKutta
