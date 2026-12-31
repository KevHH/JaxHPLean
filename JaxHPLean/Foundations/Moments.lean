/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Averages
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Mathlib.Tactic.Linarith

/-! Expected mean squares of random vectors, and the exact change after one
residual update `h + a b`: it grows by `2 a E[pairing h b] + a ^ 2 E[meanSquare b]`
(`expectedMeanSquare_residual`). `MomentDomain` records the integrability that the expansion needs,
so that a bound cannot hold only because a Bochner integral of a non-integrable function is
zero. -/

@[expose] public section

noncomputable section

namespace JaxHPLean
open MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {n : ℕ}

/-- The expected mean square of a random vector `h` under `μ`. -/
def expectedMeanSquare (μ : Measure Ω) (h : Ω → Vec n) : ℝ := ∫ ω, meanSquare (h ω) ∂μ

/-- The expected pairing of two random vectors: how much the branch output `b` points
along the stream `h`, on average. -/
def expectedPairing (μ : Measure Ω) (h b : Ω → Vec n) : ℝ := ∫ ω, pairing (h ω) (b ω) ∂μ

/-- These obligations prevent totalized integrals from discharging invalid contracts. -/
structure MomentDomain (μ : Measure Ω) (h b : Ω → Vec n) : Prop where
  input : Integrable (fun ω ↦ meanSquare (h ω)) μ
  branch : Integrable (fun ω ↦ meanSquare (b ω)) μ
  cross : Integrable (fun ω ↦ pairing (h ω) (b ω)) μ

theorem MomentDomain.output {h b : Ω → Vec n} (D : MomentDomain μ h b) (a : ℝ) :
    Integrable (fun ω ↦ meanSquare (residual a (h ω) (b ω))) μ := by
  simp_rw [meanSquare_residual]
  exact (D.input.add (D.cross.const_mul (2 * a))).add (D.branch.const_mul (a ^ 2))

/-- The expected mean square after a residual step includes the expected stream–branch pairing. -/
theorem expectedMeanSquare_residual {h b : Ω → Vec n} (D : MomentDomain μ h b) (a : ℝ) :
    expectedMeanSquare μ (fun ω ↦ residual a (h ω) (b ω)) =
      expectedMeanSquare μ h + 2 * a * expectedPairing μ h b + a ^ 2 * expectedMeanSquare μ b := by
  unfold expectedMeanSquare expectedPairing
  simp_rw [meanSquare_residual]
  have hi : Integrable (fun ω ↦ meanSquare (h ω) + 2 * a * pairing (h ω) (b ω)) μ :=
    D.input.add (D.cross.const_mul (2 * a))
  rw [integral_add hi (D.branch.const_mul (a ^ 2)),
    integral_add D.input (D.cross.const_mul (2 * a)), integral_const_mul, integral_const_mul]

/-- Exact local obligation, without claiming global weakestness or noncollapse. -/
theorem pairing_budget_iff {h b : Ω → Vec n} (D : MomentDomain μ h b) (a κ : ℝ) :
    expectedMeanSquare μ (fun ω ↦ residual a (h ω) (b ω)) ≤ (1 + κ) * expectedMeanSquare μ h ↔
      2 * a * expectedPairing μ h b + a ^ 2 * expectedMeanSquare μ b ≤
        κ * expectedMeanSquare μ h := by
  rw [expectedMeanSquare_residual D]
  constructor <;> intro H <;> nlinarith

end JaxHPLean
