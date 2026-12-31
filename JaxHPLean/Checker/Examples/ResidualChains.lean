/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Checker.Soundness
public import JaxHPLean.Checker.Fixtures

/-! Two deterministic examples of the checker at width one, with a point mass as the law. A
reflecting branch `x ↦ -2 x` has a nonzero pairing, yet its exact pairing budget is certified
(`reflection_certified`). A collapsing branch `x ↦ -x` shows that the certified bound can be
zero (`collapse_meanSquare`). -/

@[expose] public section

noncomputable section

namespace JaxHPLean.Examples
open MeasureTheory

/-- The branches of the examples: `reflect` maps `x` to `-2 x`, `collapse` maps it to `-x`, and
every other key to 0. -/
def branches : Branches Unit 1 := fun key _ x ↦
  if key = "reflect" then fun i ↦ -2 * x i
  else if key = "collapse" then fun i ↦ -x i
  else fun _ ↦ 0

/-- The input stream: the constant vector 1. -/
def input : Unit → Vec 1 := fun _ _ ↦ 1

theorem reflection_contract :
    ContractsHold (Measure.dirac ()) branches [reflected] input := by
  constructor
  · constructor
    · constructor
      · simp [input, meanSquare, average]
      · simp [input, branches, reflected, meanSquare, average]
      · simp [input, branches, reflected, pairing, average]
    · norm_num [reflected, branches, expectedPairing, expectedMeanSquare,
        pairing, meanSquare, average, input]
  · simp [ContractsHold, next, branches, reflected, input, meanSquare, average, residual]

/-- The pairing contract certifies a noncentered reflection without a new axiom. -/
theorem reflection_certified :
    expectedMeanSquare (Measure.dirac ()) (denote branches [reflected] input) ≤
      (factor [reflected] : ℝ) * expectedMeanSquare (Measure.dirac ()) input := by
  exact checker_sound branches [reflected] input (by decide +kernel) reflection_contract

/-- An upper bound of zero is compatible with complete collapse. -/
theorem collapse_meanSquare :
    expectedMeanSquare (Measure.dirac ()) (denote branches [collapsed] input) = 0 := by
  have hne : ("collapse" : String) ≠ "reflect" := by decide
  simp [expectedMeanSquare, denote, next, branches, collapsed, input, meanSquare,
    average, residual, hne]

theorem reflection_not_orthogonal :
    expectedPairing (Measure.dirac ()) input (fun ω ↦ branches "reflect" ω (input ω)) ≠ 0 := by
  norm_num [expectedPairing, input, branches, pairing, average]

end JaxHPLean.Examples
