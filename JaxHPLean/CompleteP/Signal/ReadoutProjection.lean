/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.BranchSignal

/-! Conditional second moment of a fresh readout row applied to a random
feature direction. Only the average squared direction needs to be integrable. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory
open scoped NNReal
variable {s : Shape}

theorem readout_projection (r : Recipe) (v : ℝ≥0) (word : Token s)
    (y : Weights s → Channel s → ℝ) (meas : Measurable y)
    (fresh : Ignores (Set.range (Parameter.readout word)) y)
    (meanSquareInt : Integrable (fun θ ↦ meanSquare (y θ)) (standardLaw s r v)) :
    HasMean (standardLaw s r v) (fun θ ↦ (∑ k, y θ k * θ (.readout word k)) ^ 2)
      ((v : ℝ) * Fintype.card (Channel s) * (∫ θ, meanSquare (y θ) ∂standardLaw s r v)) := by
  classical
  let addr := Parameter.readout (s := s) word
  let pick := fun p ↦ decide (p ∈ Set.range addr)
  let N := (Fintype.card (Channel s) : ℝ)
  let V := fun θ ↦ ((v : ℝ) * N) * meanSquare (y θ)
  have iV : Integrable V (standardLaw s r v) := meanSquareInt.const_mul _
  have sumSq (θ) : ∑ k, y θ k ^ 2 = N * meanSquare (y θ) := by
    unfold meanSquare average; change _ =
        N * (_ / N); have hp : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
    field_simp
  have h := refresh_bounds (marginal (s := s) r v (Measure.dirac 1)) pick
    (fun θ ↦ (∑ k, y θ k * θ (addr k)) ^ 2) V V (by fun_prop) (fun _ ↦ sq_nonneg _) iV iV (by
      intro θ
      have fr (ζ) : y (refresh pick θ ζ) = y θ := fresh _ _ fun p hp ↦
          by simp [refresh, pick, addr] at hp ⊢; grind
      have chosen (k) : pick (addr k) = true := by simp [pick]
      have row := init_dot_law r v v addr (fun _ _ h ↦
          by simpa [addr] using h)
        (fun _ ↦ by simp [addr, marginal, CompleteP.multiplier]) (y θ)
      have mom := mean_comp row (mean_affine_sq 0 1 _)
      have nn : 0 ≤ ∑ k, y θ k ^ 2 := Finset.sum_nonneg fun _ _ ↦ sq_nonneg _
      simp only [Function.comp_def, one_mul, zero_add, zero_pow (by decide : 2 ≠ 0), one_pow,
        NNReal.coe_mul, Real.coe_toNNReal _ nn] at mom
      rw [sumSq, ← mul_assoc] at mom
      simp only [fr, refresh, chosen, ite_true]
      exact ⟨mom.1, mom.2.ge, mom.2.le⟩)
  refine ⟨h.integrable, le_antisymm h.upper h.lower |>.trans ?_⟩
  exact integral_const_mul ..

end JaxHPLean.Transformer.BranchSignal
