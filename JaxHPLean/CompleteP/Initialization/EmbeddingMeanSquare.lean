/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.InitializationLaw
public import JaxHPLean.Foundations.SampleMean

/-! Sampling error of the normalized squared length of one input embedding. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open MeasureTheory ProbabilityTheory
open scoped NNReal

/-- The mean square of a Gaussian row estimates its variance with error of order inverse width. -/
theorem row_meanSquare_mse {s : Shape} (r : Recipe) (v : ℝ≥0) (addr : Channel s → Parameter s)
    (inj : Function.Injective addr) (law : ∀ i, marginal r v (Measure.dirac 1) (addr i) =
        gaussianReal 0 v) :
    HasMean (standardLaw s r v)
      (fun θ ↦ (meanSquare (fun i ↦ θ (addr i)) - (v : ℝ)) ^ 2)
      (2 * (v : ℝ) ^ 2 / Fintype.card (Channel s)) := by
  let μ := Measure.pi fun _ : Channel s ↦ gaussianReal 0 v
  let X := fun (i : Channel s) (w : Channel s → ℝ) ↦ w i ^ 2
  let N := (Fintype.card (Channel s) : ℝ)
  have row : MemLp (fun z : ℝ ↦ z ^ 2) 2 (gaussianReal 0 v) := by
    apply (memLp_two_iff_integrable_sq (by fun_prop)).2
    simpa [← pow_mul, Real.norm_eq_abs, Even.pow_abs (by decide : Even 4)] using
      (memLp_id_gaussianReal (μ := 0) (v := v) 4).integrable_norm_pow' (p := 4)
  have coord (i : Channel s) := measurePreserving_eval (fun _ : Channel s ↦ gaussianReal 0 v) i
  have lp (i) : MemLp (X i) 2 μ := row.comp_measurePreserving (coord i)
  have mean (i) : (∫ w, X i w ∂μ) = v :=
    ((coord i).hasLaw.integral_comp row.aestronglyMeasurable).trans (gaussian_second_moment v)
  have squared : variance (fun z : ℝ ↦ z ^ 2) (gaussianReal 0 v) = 2 * (v : ℝ) ^ 2 := by
    rw [variance_eq_sub row]
    change (∫ z, (z ^ 2) ^ 2 ∂gaussianReal 0 v) - _ = _
    simp only [← pow_mul, gaussian_second_moment]
    rw [show 2 * 2 = 4 by decide, gaussian_fourth_moment]
    ring
  have sumVar : variance (∑ i, X i) μ = N * (2 * (v : ℝ) ^ 2) := by
    simpa only [X, squared, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] using
      variance_sum_pi (ι := Channel s) (fun _ ↦ row)
  have init := init_laws s r v (Measure.dirac 1)
  have indep := init.2.precomp inj
  have joint : HasLaw (fun θ : Weights s ↦ fun i ↦ θ (addr i)) μ (standardLaw s r v) :=
    indep.hasLaw_pi fun i ↦ (law i) ▸ init.1 (addr i)
  exact mean_comp joint (empirical_mse X lp mean sumVar)

/-- The embedding mean square has mean squared error twice the squared variance over the width. -/
theorem embedding_meanSquare_mse {s : Shape} (r : Recipe) (v : ℝ≥0) (token : Token s) :
    HasMean (standardLaw s r v)
      (fun θ ↦ (meanSquare (fun i ↦ θ (.embed token i)) - (v : ℝ)) ^ 2)
      (2 * (v : ℝ) ^ 2 / Fintype.card (Channel s)) :=
  row_meanSquare_mse r v _ (fun _ _ eq ↦ by simpa using eq)
    (fun _ ↦ by simp [marginal, CompleteP.multiplier])

end JaxHPLean.Transformer
