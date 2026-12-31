/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Checker.Soundness
public import JaxHPLean.Foundations.GaussianLaws
public import Mathlib.MeasureTheory.Integral.Prod

/-! A closed example of the checker: one residual ReLU block `x + (1/4) V relu (U x)` at width one,
with independent standard Gaussian `U` and `V`. The orthogonal rule of its node is proved here
from the Gaussian law, so `checker_sound` bounds its expected output mean square without
hypotheses (`certified`). The exact value is 33/32 (`output_meanSquare`). -/

@[expose] public section

noncomputable section

namespace JaxHPLean.GaussianBlock
open MeasureTheory ProbabilityTheory
open MuP (unitLaw)
open scoped NNReal

/-- The input stream: the constant vector 1, whatever the draw. -/
def input : (ℝ × ℝ) → Vec 1 := fun _ _ ↦ 1

/-- The branch of the block on the draw `ω = (U, V)`: `V * relu (U * x 0)`, for every key. -/
def branches : Branches (ℝ × ℝ) 1 := fun _ ω x _ ↦ ω.2 * relu (ω.1 * x 0)

/-- The block as a checker node: scale 1/4, and the claim that the branch is orthogonal to the
stream with mean square at most 1/2 times that of the stream. -/
def node : Node := ⟨"JaxHPLean/GaussianBlock.lean", "V-ReLU-U", 1 / 4, .orthogonal (1 / 2)⟩

theorem domain : MomentDomain unitLaw input (fun ω ↦ branches node.branch ω (input ω)) := by
  have h2 : Integrable (fun x : ℝ ↦ x ^ 2) (gaussianReal 0 1) :=
    (memLp_two_iff_integrable_sq (by fun_prop)).mp (memLp_id_gaussianReal 2)
  have hr2 := integrable_relu_sq h2
  have hr : Integrable relu (gaussianReal 0 1) :=
    ((memLp_two_iff_integrable_sq (by unfold relu; fun_prop)).mpr hr2).integrable (by norm_num)
  have hx : Integrable (fun x : ℝ ↦ x) (gaussianReal 0 1) :=
    (memLp_id_gaussianReal 1).integrable (by norm_num)
  constructor
  · simp [input, meanSquare, average]
  · simpa [branches, input, meanSquare, average, unitLaw, mul_pow, mul_comm] using hr2.mul_prod h2
  · simpa [branches, input, pairing, average, unitLaw, mul_comm] using hr.mul_prod hx

/-- The centered second weight makes the expected pairing with the input zero. -/
theorem pairing_zero :
    expectedPairing unitLaw input (fun ω ↦ branches node.branch ω (input ω)) = 0 := by
  simpa [expectedPairing, input, branches, pairing, average, unitLaw, mul_comm] using
    (integral_prod_mul (μ := gaussianReal 0 1) (ν := gaussianReal 0 1)
      relu (fun x : ℝ ↦ x))

/-- The Gaussian ReLU branch has expected mean square one half. -/
theorem branch_meanSquare :
    expectedMeanSquare unitLaw (fun ω ↦ branches node.branch ω (input ω)) = 1 / 2 := by
  have h := integral_prod_mul (μ := gaussianReal 0 1) (ν := gaussianReal 0 1)
    (fun x : ℝ ↦ relu x ^ 2) (fun x : ℝ ↦ x ^ 2)
  rw [gaussian_relu_second_moment, gaussian_second_moment] at h
  simpa [expectedMeanSquare, input, branches, meanSquare, average, unitLaw, mul_pow, mul_comm] using
    h

/-- The constant input has mean square one on every draw. -/
theorem input_meanSquare : expectedMeanSquare unitLaw input = 1 := by
  simp [expectedMeanSquare, input, meanSquare, average]

theorem contract : ContractsHold unitLaw branches [node] input := by
  constructor
  · exact ⟨domain, pairing_zero, by rw [branch_meanSquare, input_meanSquare]; norm_num [node]⟩
  · exact domain.output (node.scale : ℝ)

/-- Closed semantic replay: the Gaussian hypotheses are discharged by the product law. -/
theorem certified : expectedMeanSquare unitLaw (denote branches [node] input) ≤
    (factor [node] : ℝ) * expectedMeanSquare unitLaw input :=
  checker_sound branches [node] input (by decide +kernel) contract

/-- The exact expected mean square is 1 + (1/4)^2/2 = 33/32. -/
theorem output_meanSquare :
    expectedMeanSquare unitLaw (denote branches [node] input) = 33 / 32 := by
  change expectedMeanSquare unitLaw (fun ω ↦ residual (node.scale : ℝ) (input ω)
    (branches node.branch ω (input ω))) = _
  rw [expectedMeanSquare_residual domain, pairing_zero, branch_meanSquare, input_meanSquare]
  norm_num [node]

/-- One chain whose contracts are discharged in Lean: a scalar block
`1 + (1/4) V ReLU(U)` with independent standard Gaussian `U, V`. The checker
bound holds and the exact expected mean square is `33/32`. -/
theorem closed_example :
    ContractsHold unitLaw branches [node] input ∧
    expectedMeanSquare unitLaw (denote branches [node] input) = 33 / 32 :=
  ⟨contract, output_meanSquare⟩

end JaxHPLean.GaussianBlock
