/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

/-! Explicit Runge–Kutta methods: the syntax. Coefficients are exact rationals.
This file uses only core Lean, so executables can import it without mathlib.
The real-valued step and its theorems are in `Optimizers/RungeKutta.lean`. -/

@[expose] public section

namespace JaxHPLean.RungeKutta

/-- An explicit Runge–Kutta method. Row `i` of `a` holds the coefficients of the
`i` earlier stages, so the first row is empty. `b` holds the final weights.
The step size is not stored here: it is part of the vector field. -/
structure Tableau where
  /-- The stage coefficients: row `i` holds the coefficients of the `i` earlier stages. -/
  a : List (List Rat)
  /-- The final weights, one per stage. -/
  b : List Rat
  deriving DecidableEq, Repr

/-- Row `i` has `i` entries and there is one final weight per stage. -/
def Tableau.valid (T : Tableau) : Bool :=
  T.a.map List.length == List.range T.a.length && T.b.length == T.a.length && T.a != []

/-- One stage: plain gradient descent. -/
def euler : Tableau := ⟨[[]], [1]⟩

/-- Heun's method of order two: a second stage at the Euler point, and the mean of both slopes. -/
def heun : Tableau := ⟨[[], [1]], [1 / 2, 1 / 2]⟩

/-- The classical method of order four. -/
def rk4 : Tableau := ⟨[[], [1 / 2], [0, 1 / 2], [0, 0, 1]], [1 / 6, 1 / 3, 1 / 3, 1 / 6]⟩

/-- Prune a suffix of the tableau, keeping the first `i` stages available. A stage is unused
when its weight and its coefficient in every surviving later row are zero. -/
def pruneStages : Nat → List (List Rat) → List Rat → Tableau
  | _, [], b => ⟨[], b⟩
  | i, row :: rows, b =>
    let tail := pruneStages (i + 1) rows b
    if tail.b[i]? = some 0 ∧ ∀ r ∈ tail.a, r[i]? = some 0 then
      ⟨tail.a.map (·.eraseIdx i), tail.b.eraseIdx i⟩
    else ⟨row :: tail.a, tail.b⟩

/-- Transfer the coefficient of a repeated stage `j` to stage `i` in a later row or the
final weights, then drop column `j`. -/
def mergeColumn (i j : Nat) (c : List Rat) : List Rat :=
  (c.eraseIdx j).modify i (· + c[j]?.getD 0)

/-- Merge the first repeated stage into its earlier copy. Pad the earlier rows with zeros
as the scan advances, so equal rows evaluate the field at the same point. -/
def mergeStage : List (List Rat) → List (List Rat) → List Rat → Tableau
  | _, [], b => ⟨[], b⟩
  | prev, row :: rows, b =>
    if row ∈ prev then
      let merge := mergeColumn (prev.idxOf row) prev.length
      ⟨rows.map merge, merge b⟩
    else if row.length = prev.length then
      let tail := mergeStage ((prev ++ [row]).map (· ++ [0])) rows b
      ⟨row :: tail.a, tail.b⟩
    else ⟨row :: rows, b⟩

/-- Prune unused stages and merge a repeated stage until neither rule applies.
Each pass that changes the method removes at least one stage. -/
def reduceStages : Nat → Tableau → Tableau
  | 0, T => T
  | n + 1, T =>
    let P := pruneStages 0 T.a T.b
    let U := mergeStage [] P.a P.b
    if U.a.length < T.a.length then reduceStages n U else U

/-- Remove unused stages and merge repeated stages, allowing one pass per original stage. -/
def Tableau.reduce (T : Tableau) : Tableau := reduceStages T.a.length T

/-- The sum `∑ j, c j * ks j` over the shorter of the two lists: a row of coefficients applied to
the stages. -/
def dot (c ks : List Rat) : Rat := (List.zipWith (· * ·) c ks).sum

/-- The stages of one step on the test equation `r' = z r` from `r = 1`, the step size absorbed
in `z`: each row `a` appends the stage `z (1 + ∑ j, a j * k j)`. -/
def stagesRat (z : Rat) : List (List Rat) → List Rat → List Rat
  | [], ks => ks
  | row :: rows, ks => stagesRat z rows (ks ++ [z * (1 + dot row ks)])

/-- The factor by which one step multiplies the solution of `r' = z r`, computed
exactly. `stability_cast` in `Optimizers/RungeKutta.lean` ties it to the real step. -/
def Tableau.stabilityRat (T : Tableau) (z : Rat) : Rat := 1 + dot T.b (stagesRat z T.a [])

/-! ## Order conditions

The classical algebraic conditions up to order four. That they imply the order
of accuracy on nonlinear problems is a textbook theorem which is NOT proved in
this library, so a report may use them only as a diagnostic. -/

/-- Butcher's order conditions grouped by degree, from Hairer, Nørsett and Wanner,
*Solving Ordinary Differential Equations I*, §II.2. -/
def Tableau.orderConditions (T : Tableau) : List Bool :=
  let c := T.a.map List.sum
  let sq := c.map fun x ↦ x * x
  let app := fun v ↦ T.a.map (dot · v)
  let had := List.zipWith (· * ·)
  let one := T.b.sum == 1
  let two := dot T.b c == 1 / 2
  let three := dot T.b sq == 1 / 3 && dot T.b (app c) == 1 / 6
  let four := dot T.b (had c sq) == 1 / 4 && dot T.b (had c (app c)) == 1 / 8 &&
    dot T.b (app sq) == 1 / 12 && dot T.b (app (app c)) == 1 / 24
  [one, two, three, four]

/-- The largest order through which all of Butcher's conditions hold
(Hairer, Nørsett and Wanner, *Solving Ordinary Differential Equations I*, §II.2). -/
def Tableau.order (T : Tableau) : Nat := (T.orderConditions.takeWhile id).length

end JaxHPLean.RungeKutta
