/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Vectors
public import Mathlib.Probability.Distributions.Gaussian.Real
public import Mathlib.MeasureTheory.Function.L2Space
public import Mathlib.Tactic.FunProp

/-! Moments of a centered real Gaussian that the network theorems use: the second and fourth
moments `v` and `3 v ^ 2`, the same for ReLU, `v / 2` and `3 v ^ 2 / 2`, and the ReLU
identity `E[relu z ^ 2] = E[z ^ 2] / 2` for every sign-symmetric law with a finite second
moment. -/

@[expose] public section

namespace JaxHPLean
open MeasureTheory ProbabilityTheory
open scoped NNReal

theorem integrable_relu_sq {μ : Measure ℝ} (h2 : Integrable (fun x : ℝ ↦ x ^ 2) μ) :
    Integrable (fun x : ℝ ↦ relu x ^ 2) μ := by
  apply h2.mono' (by unfold relu; fun_prop)
  filter_upwards with x
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  nlinarith [relu_sq_split x, sq_nonneg (relu (-x))]

/-- A sign-symmetric real law supplies the exact ReLU factor of one half.
The second moment is explicitly integrable, even if its numerical value is zero. -/
theorem symmetric_relu_second_moment (μ : Measure ℝ)
    (hs : μ.map (fun x : ℝ ↦ -x) = μ)
    (h2 : Integrable (fun x : ℝ ↦ x ^ 2) μ) :
    ∫ x, relu x ^ 2 ∂μ = (∫ x, x ^ 2 ∂μ) / 2 := by
  have hp := integrable_relu_sq h2
  have hn : Integrable (fun x : ℝ ↦ relu (-x) ^ 2) μ := by
    apply h2.mono' (by unfold relu; fun_prop)
    filter_upwards with x
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    nlinarith [relu_sq_split x, sq_nonneg (relu x)]
  have heq : (∫ x, relu (-x) ^ 2 ∂μ) = ∫ x, relu x ^ 2 ∂μ := by
    calc
      (∫ x, relu (-x) ^ 2 ∂μ) = ∫ x, relu x ^ 2 ∂(μ.map (fun x : ℝ ↦ -x)) :=
        (integral_map (μ := μ) (φ := fun x : ℝ ↦ -x) (f := fun x ↦ relu x ^ 2)
          (by fun_prop) (by unfold relu; fun_prop)).symm
      _ = ∫ x, relu x ^ 2 ∂μ := by rw [hs]
  have hsum : (∫ x, relu x ^ 2 ∂μ) + (∫ x, relu (-x) ^ 2 ∂μ) = ∫ x, x ^ 2 ∂μ := by
    rw [← integral_add hp hn]
    congr 1
    funext x
    exact relu_sq_split x
  rw [heq] at hsum
  linarith

theorem gaussian_second_moment (v : ℝ≥0) :
    ∫ x : ℝ, x ^ 2 ∂gaussianReal 0 v = (v : ℝ) := by
  rw [← variance_of_integral_eq_zero (X := fun x : ℝ ↦ x)
    measurable_id.aemeasurable (by simp), variance_fun_id_gaussianReal]

/-- Reflecting a centered Gaussian draw preserves its law at every variance. -/
theorem gaussian_neg_preserves (v : ℝ≥0) :
    MeasurePreserving (fun x : ℝ ↦ -x) (gaussianReal 0 v) (gaussianReal 0 v) :=
  ⟨measurable_neg, by simp [gaussianReal_map_neg]⟩

/-- A response integrable under a centered Gaussian stays integrable on reflected draws. -/
theorem gaussian_neg_integrable {v : ℝ≥0} {f : ℝ → ℝ} (hf : Integrable f (gaussianReal 0 v)) :
    Integrable (fun x ↦ f (-x)) (gaussianReal 0 v) :=
  (gaussian_neg_preserves v).integrable_comp_of_integrable hf

/-- Reflecting the centered Gaussian input leaves a response's expectation unchanged. -/
theorem gaussian_neg_integral (v : ℝ≥0) (f : ℝ → ℝ) :
    (∫ x, f (-x) ∂gaussianReal 0 v) = ∫ x, f x ∂gaussianReal 0 v :=
  (gaussian_neg_preserves v).integral_comp' (f := MeasurableEquiv.neg ℝ) f

theorem gaussian_relu_second_moment (v : ℝ≥0) :
    ∫ x : ℝ, relu x ^ 2 ∂gaussianReal 0 v = (v : ℝ) / 2 := by
  have h2 : Integrable (fun x : ℝ ↦ x ^ 2) (gaussianReal 0 v) :=
    (memLp_two_iff_integrable_sq (by fun_prop)).mp (memLp_id_gaussianReal 2)
  rw [symmetric_relu_second_moment _ (gaussian_neg_preserves v).map_eq h2,
    gaussian_second_moment]

/-- Differentiate the Gaussian moment generating function four times at zero. -/
theorem gaussian_fourth_moment (v : ℝ≥0) :
    ∫ x : ℝ, x ^ 4 ∂gaussianReal 0 v = 3 * (v : ℝ) ^ 2 := by
  let m := fun t : ℝ ↦ Real.exp ((v : ℝ) * t ^ 2 / 2)
  have d₁ (t : ℝ) : HasDerivAt m ((v * t) * m t) t := by
    convert! ((((hasDerivAt_id t).pow 2).const_mul (v : ℝ)).div_const 2).exp using 1
    dsimp [m]
    ring
  have d₂ (t : ℝ) : HasDerivAt (fun t : ℝ ↦ (v * t) * m t) ((v + (v * t) ^ 2) * m t) t := by
    convert! (((hasDerivAt_id t).const_mul (v : ℝ)).mul (d₁ t)) using 1
    simp
    ring
  have d₃ (t : ℝ) : HasDerivAt (fun t : ℝ ↦ (v + (v * t) ^ 2) * m t)
      ((3 * v ^ 2 * t + (v * t) ^ 3) * m t) t := by
    convert! (((((hasDerivAt_id t).const_mul (v : ℝ)).pow 2).const_add (v : ℝ)).mul (d₁ t)) using 1
    simp
    ring
  have d₄ := ((((hasDerivAt_id (0 : ℝ)).const_mul (3 * (v : ℝ) ^ 2)).add
    (((hasDerivAt_id 0).const_mul (v : ℝ)).pow 3)).mul (d₁ 0)).deriv
  change (∫ x, ((fun x : ℝ ↦ x) ^ 4) x ∂gaussianReal 0 v) = _
  rw [← iteratedDeriv_mgf_zero (X := fun x : ℝ ↦ x) (by simp) 4, mgf_fun_id_gaussianReal]
  simp only [zero_mul, zero_add]
  change iteratedDeriv 4 m 0 = _
  rw [iteratedDeriv_succ, iteratedDeriv_succ, iteratedDeriv_succ, iteratedDeriv_one,
    funext (fun t ↦ (d₁ t).deriv), funext (fun t ↦ (d₂ t).deriv), funext (fun t ↦ (d₃ t).deriv)]
  simpa [m] using! d₄

/-- The squared-ReLU activation uses a fourth moment for its output mean square. -/
theorem gaussian_relu_fourth (v : ℝ≥0) :
    Integrable (fun x : ℝ ↦ relu x ^ 4) (gaussianReal 0 v) ∧
    (∫ x : ℝ, relu x ^ 4 ∂gaussianReal 0 v) = 3 * (v : ℝ) ^ 2 / 2 := by
  have h4 : Integrable (fun x : ℝ ↦ x ^ 4) (gaussianReal 0 v) := by
    simpa [Real.norm_eq_abs, Even.pow_abs (by decide : Even 4)] using
      (memLp_id_gaussianReal (μ := 0) (v := v) 4).integrable_norm_pow' (p := 4)
  have bound (x : ℝ) : relu x ^ 4 ≤ x ^ 4 := by
    rcases le_total x 0 with h|h
    · simp only [relu, max_eq_right h, zero_pow (by decide : 4 ≠ 0)]
      positivity
    · simp [relu, max_eq_left h]
  have pos : Integrable (fun x : ℝ ↦ relu x ^ 4) (gaussianReal 0 v) := by
    apply h4.mono' (by unfold relu; fun_prop)
    filter_upwards with x
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity : 0 ≤ relu x ^ 4)]
    exact bound x
  have neg := gaussian_neg_integrable pos
  have flip := gaussian_neg_integral v (fun x ↦ relu x ^ 4)
  have split (x : ℝ) : relu x ^ 4 + relu (-x) ^ 4 = x ^ 4 := by
    rcases le_total x 0 with h|h
    · simp [relu, max_eq_right h, max_eq_left (neg_nonneg.mpr h)]
      ring
    · simp [relu, max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
  have h := integral_add pos neg
  simp only [split, gaussian_fourth_moment] at h
  exact ⟨pos, by linarith⟩

end JaxHPLean
