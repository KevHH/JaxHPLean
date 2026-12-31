/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Averages
public import JaxHPLean.Foundations.GaussianLaws
public import Mathlib.Probability.Moments.Variance

/-! The mean squared error of a sample mean: for `n` square-integrable quantities with a common
mean `m`, whose sum has variance `n v`, the average misses `m` by `v / n` in mean square. No
independence is assumed beyond what the variance of the sum records. -/

@[expose] public section

noncomputable section
namespace JaxHPLean
open MeasureTheory ProbabilityTheory

/-- Sampling error of an empirical mean from the variance of its sum.
Both the embedding mean square and readout-frequency calculations use this identity. -/
theorem empirical_mse {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
    {μ : Measure Ω} [IsProbabilityMeasure μ] (X : ι → Ω → ℝ) {m v : ℝ}
    (lp : ∀ i, MemLp (X i) 2 μ) (mean : ∀ i, (∫ w, X i w ∂μ) = m)
    (sumVar : variance (∑ i, X i) μ = (Fintype.card ι : ℝ) * v) :
    HasMean μ (fun w ↦ (average (fun i ↦ X i w) - m) ^ 2) (v / Fintype.card ι) := by
  let N := (Fintype.card ι : ℝ)
  have hn : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  let S := fun w ↦ average (fun i ↦ X i w)
  have M (w : Ω) : S w = N⁻¹ * (∑ i, X i) w := by
    simp [S, average, N, div_eq_mul_inv, mul_comm]
  have lm : MemLp S 2 μ := by
    change MemLp (fun w ↦ S w) 2 μ
    simp only [M]
    exact (memLp_finsetSum' _ (fun i _ ↦ lp i)).const_mul _
  have average_eq : (∫ w, S w ∂μ) = m := by
    simp only [M, integral_const_mul, Finset.sum_apply]
    rw [integral_finsetSum _ (fun i _ ↦ (lp i).integrable (by norm_num))]
    simp only [mean, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    change N⁻¹ * (N * _) = _
    field_simp [hn.ne']
  have variance_eq : variance S μ = v / N := by
    change variance (fun w ↦ S w) μ = _
    simp only [M, variance_const_mul, sumVar]
    change N⁻¹ ^ 2 * (N * v) = _
    field_simp [hn.ne']
  rw [variance_eq_integral lm.aemeasurable, average_eq] at variance_eq
  exact ⟨(lm.sub (memLp_const _)).integrable_sq, variance_eq⟩

end JaxHPLean
