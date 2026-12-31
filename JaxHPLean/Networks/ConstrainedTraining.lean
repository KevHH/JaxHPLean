/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Networks.DenseInitialization

/-!
# Layers linear in their parameters

For one layer linear in its parameters, we compute the expected squared output at Gaussian
initialization. Training with linear constraints on the weights, for any field and method, is in
`Optimizers/Constrained.lean`, which this file does not need.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.Constrained
open MeasureTheory Filter

open scoped NNReal
open GaussianMatrix

/-- With independent centered Gaussian parameters of variance `v / m`, the expected sum of
squared outputs is `v / m` times the sum of squared feature entries, for any fixed features. -/
theorem sum_sq_of_parameter_linear {m k : ℕ} (v : ℝ≥0) (Φ : Fin m → Fin k → ℝ) :
    HasMean (rowLaw m v) (fun θ ↦ ∑ i, (∑ a, θ a * Φ a i) ^ 2)
      ((v : ℝ) / m * ∑ a, ∑ i, Φ a i ^ 2) := by
  have each (i : Fin k) : HasMean (rowLaw m v) (fun θ ↦ (∑ a, θ a * Φ a i) ^ 2)
      (v * meanSquare fun a ↦ Φ a i) := by
    have h := mean_comp (row_hasLaw v fun a ↦ Φ a i) (FC.activation_mean .identity _)
    convert h using 1
    · funext θ; simp [FC.Activation.eval, dotProduct, mul_comm]
    · simp [FC.Activation.meanSquareFactor]
  refine ⟨integrable_finsetSum _ fun i _ ↦ (each i).1, ?_⟩
  rw [integral_finsetSum _ fun i _ ↦ (each i).1, Finset.sum_congr rfl fun i _ ↦ (each i).2,
    ← Finset.mul_sum, Finset.sum_comm]
  simp only [meanSquare, average, Fintype.card_fin, ← Finset.sum_div]
  ring

/-- Suppose `p` and `q` are positive and `p / q` tends to infinity. If `u ≥ c > 0` and
`0 < v ≤ C`, no common Adam rate sequence `η` can keep `η √q v ≥ c` and `η √p u ≤ C`
at every width. -/
theorem no_common_adam_rate {p q : ℕ → ℝ} {u v η : ℕ → ℝ} {c C : ℝ} (hc : 0 < c)
    (hq : ∀ n, 0 < q n) (hp : ∀ n, 0 < p n) (hpq : Tendsto (fun n ↦ p n / q n) atTop atTop)
    (hu : ∀ n, c ≤ u n) (hv : ∀ n, v n ≤ C) (hv0 : ∀ n, 0 < v n)
    (low : ∀ n, c ≤ η n * (Real.sqrt (q n) * v n)) (high : ∀ n, η n * (Real.sqrt (p n) * u n) ≤ C) :
    False := by
  obtain ⟨n, hn⟩ :=
    ((Real.tendsto_sqrt_atTop.comp hpq).eventually_gt_atTop (C * C / (c * c))).exists
  have sq : 0 < Real.sqrt (q n) := Real.sqrt_pos.2 (hq n)
  have hη : 0 < η n := by
    by_contra h
    linarith [low n, mul_nonpos_of_nonpos_of_nonneg (not_lt.1 h) (mul_nonneg sq.le (hv0 n).le)]
  have e : Real.sqrt (p n) = Real.sqrt (p n / q n) * Real.sqrt (q n) := by
    rw [← Real.sqrt_mul (div_pos (hp n) (hq n)).le, div_mul_cancel₀ _ (hq n).ne']
  simp only [Function.comp] at hn
  have hC : 0 < C := (hv0 n).trans_le (hv n)
  have a1 : c ≤ η n * Real.sqrt (q n) * C :=
    (low n).trans (by rw [← mul_assoc]; exact mul_le_mul_of_nonneg_left (hv n) (by positivity))
  have a2 : Real.sqrt (p n / q n) * (η n * Real.sqrt (q n)) * c ≤ C := by
    refine le_trans ?_ (high n)
    rw [e]
    have := mul_le_mul_of_nonneg_left (hu n)
      (show 0 ≤ η n * (Real.sqrt (p n / q n) * Real.sqrt (q n)) by positivity)
    nlinarith [this]
  rw [div_lt_iff₀ (by positivity)] at hn
  nlinarith [mul_le_mul_of_nonneg_left a1 (show 0 ≤ Real.sqrt (p n / q n) * c by positivity),
    a2, hn, mul_le_mul_of_nonneg_right a2 hC.le]

end JaxHPLean.Constrained
