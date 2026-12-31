/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Gaussian
public import Mathlib.Probability.Moments.Variance

/-! Sums of independent functions of centered Gaussian coordinates. Odd
summands have mean zero, a symmetrized lower bound controls the mean of the
rest, and Chebyshev's inequality bounds the lower tail of the sum. -/

@[expose] public section

noncomputable section
namespace JaxHPLean
open MeasureTheory ProbabilityTheory
open scoped NNReal

/-- An odd function has mean zero under a centered Gaussian. -/
theorem gaussian_odd_integral (v : ℝ≥0) {f : ℝ → ℝ} (odd : ∀ x, f (-x) = -f x) :
    ∫ x, f x ∂gaussianReal 0 v = 0 := by
  have h := gaussian_neg_integral v f
  simp only [odd, integral_neg] at h
  linarith

/-- Average a function with its reflection before integrating. -/
theorem gaussian_reflect_integral (v : ℝ≥0) {g : ℝ → ℝ} (ig : Integrable g (gaussianReal 0 v)) :
    ∫ x, g x ∂gaussianReal 0 v = (∫ x, (g x + g (-x)) ∂gaussianReal 0 v) / 2 := by
  rw [integral_add ig (gaussian_neg_integrable ig), gaussian_neg_integral v g]; ring

/-- The squared response divided by its regularized square is bounded by one and integrable. -/
theorem gaussian_saturation_integrable (v : ℝ≥0) (c : ℝ) {e : ℝ} (he : 0 < e) :
    Integrable (fun x : ℝ ↦ (c * x) ^ 2 / ((c * x) ^ 2 + e ^ 2)) (gaussianReal 0 v) := by
  apply Integrable.of_bound (C := 1) (Measurable.aestronglyMeasurable (by fun_prop))
  exact .of_forall fun x ↦ by
    rw [Real.norm_eq_abs, abs_of_nonneg (div_nonneg (sq_nonneg _) (by positivity))]
    exact (div_le_one (by positivity)).mpr (le_add_of_nonneg_right (sq_nonneg e))

/-- A saturating function of a squared Gaussian keeps a definite share of its mean. -/
theorem gaussian_saturation_mean (v : ℝ≥0) (c : ℝ) {e : ℝ} (he : 0 < e) :
    (c ^ 2 * v) / (2 * (6 * (c ^ 2 * v) + e ^ 2)) ≤ ∫ x, (c * x) ^ 2 /
        ((c * x) ^ 2 + e ^ 2) ∂gaussianReal 0 v := by
  let γ := gaussianReal 0 v
  let K := 6 * (c ^ 2 * (v : ℝ))
  have den : 0 < K + e ^ 2 := by dsimp [K]; positivity
  rcases (by positivity : 0 ≤ c ^ 2 * (v : ℝ)).eq_or_lt with zero | pos
  · rw [← zero, zero_div]
    exact integral_nonneg fun x ↦ div_nonneg (sq_nonneg _) (by positivity)
  have kp : 0 < K := by dsimp [K]; positivity
  have i2 : Integrable (fun x : ℝ ↦ x ^ 2) γ :=
      (memLp_two_iff_integrable_sq (by fun_prop)).mp (memLp_id_gaussianReal 2)
  have i4 : Integrable (fun x : ℝ ↦ x ^ 4) γ := by
    have h := (memLp_id_gaussianReal (μ := 0) (v := v) 4).integrable_norm_pow' (p := 4)
    simpa only [id, Real.norm_eq_abs, Even.pow_abs (by decide : Even 4)] using h
  have expand : (fun x : ℝ ↦ ((c * x) ^ 2 - ((c * x) ^ 2) ^ 2 / K) / (K + e ^ 2)) =
      fun x ↦ (c ^ 2 / (K + e ^ 2)) * x ^ 2 - (c ^ 4 / (K * (K + e ^ 2))) * x ^ 4 := by
    funext x; field_simp
  have low : Integrable (fun x : ℝ ↦ ((c * x) ^ 2 - ((c * x) ^ 2) ^ 2 / K) / (K + e ^ 2)) γ := by
    rw [expand]
    exact (i2.const_mul _).sub (i4.const_mul _)
  have big := gaussian_saturation_integrable v c he
  have point (x : ℝ) : ((c * x) ^ 2 - ((c * x) ^ 2) ^ 2 / K) / (K + e ^ 2) ≤ (c * x) ^ 2 /
      ((c * x) ^ 2 + e ^ 2) := by
    set t := (c * x) ^ 2 with ht
    have tp : 0 ≤ t := sq_nonneg _
    rw [div_le_div_iff₀ den (by positivity)]
    have : (t - t ^ 2 / K) * (t + e ^ 2) = (t * K - t ^ 2) * (t + e ^ 2) / K := by field_simp
    rw [this, div_le_iff₀ kp]
    nlinarith [mul_nonneg tp (sq_nonneg (t - K)), mul_nonneg tp (sq_nonneg e),
        mul_nonneg (mul_nonneg tp tp) (sq_nonneg e),
      mul_nonneg tp kp.le, sq_nonneg t]
  refine le_trans (le_of_eq ?_) (integral_mono low big point)
  rw [expand, integral_sub (i2.const_mul _) (i4.const_mul _), integral_const_mul,
      integral_const_mul,
    gaussian_second_moment, gaussian_fourth_moment]
  dsimp only [K]; field_simp; ring

variable {ι : Type*} [Fintype ι]

/-- Chebyshev lower tail for a sum of independent functions of iid centered
Gaussian coordinates. Each summand grows at most linearly, and the means
add up to at least `M`. -/
theorem gaussian_sum_lower_tail (v : ℝ≥0) (F : ι → ℝ → ℝ) (mF : ∀ j, Measurable (F j))
    (c d : ι → ℝ) (bound : ∀ j x, |F j x| ≤ c j * |x| + d j)
    {M : ℝ} (hM : 0 < M) (total : M ≤ ∑ j, ∫ x, F j x ∂gaussianReal 0 v) :
    (Measure.pi fun _ : ι ↦ gaussianReal 0 v).real {ζ | ∑ j, F j (ζ j) < M / 2} ≤
      (∑ j, (2 * c j ^ 2 * v + 2 * d j ^ 2)) / (M / 2) ^ 2 := by
  let γ := gaussianReal 0 v
  let μ := Measure.pi fun _ : ι ↦ γ
  have idL : MemLp (fun x : ℝ ↦ x) 2 γ := memLp_id_gaussianReal 2
  have lp (j) : MemLp (F j) 2 γ := by
    have dom : MemLp (fun x : ℝ ↦ c j * |x| + d j) 2 γ :=
      ((idL.norm.const_mul (c j)).add (memLp_const (d j)))
    refine dom.mono (mF j).aestronglyMeasurable (.of_forall fun x ↦ ?_)
    rw [Real.norm_eq_abs, Real.norm_eq_abs]
    exact (bound j x).trans (le_abs_self _)
  have i2 : Integrable (fun x : ℝ ↦ x ^ 2) γ := (memLp_two_iff_integrable_sq (by fun_prop)).mp idL
  have second (j) : variance (F j) γ ≤ 2 * c j ^ 2 * v + 2 * d j ^ 2 := by
    refine (variance_le_expectation_sq (lp j).aestronglyMeasurable).trans ?_
    have dom : Integrable (fun x : ℝ ↦ 2 * c j ^ 2 * x ^ 2 + 2 * d j ^ 2) γ :=
        (i2.const_mul _).add (integrable_const _)
    have step : (∫ x, (F j ^ 2) x ∂γ) ≤ ∫ x, 2 * c j ^ 2 * x ^ 2 + 2 * d j ^ 2 ∂γ := by
      apply integral_mono_of_nonneg (.of_forall fun x ↦ sq_nonneg _) dom (.of_forall fun x ↦ ?_)
      have b := bound j x
      have a0 := abs_nonneg (F j x)
      show F j x ^ 2 ≤ 2 * c j ^ 2 * x ^ 2 + 2 * d j ^ 2
      rw [← sq_abs (F j x), ← sq_abs x]
      nlinarith [sq_nonneg (c j * |x| - d j)]
    refine step.trans_eq ?_
    rw [integral_add (i2.const_mul _) (integrable_const _), integral_const_mul,
        gaussian_second_moment]
    simp
  let S : (ι → ℝ) → ℝ := ∑ j, fun ζ ↦ F j (ζ j)
  have sLp : MemLp S 2 μ := memLp_finsetSum' _ fun j _ ↦
      (lp j).comp_measurePreserving (measurePreserving_eval _ j)
  have var : variance S μ ≤ ∑ j, (2 * c j ^ 2 * v + 2 * d j ^ 2) := by
    rw [variance_sum_pi lp]; exact Finset.sum_le_sum fun j _ ↦ second j
  have mean : ∫ ζ, S ζ ∂μ = ∑ j, ∫ x, F j x ∂γ := by
    have eq : S = fun ζ ↦ ∑ j, F j (ζ j) := by funext ζ; simp [S]
    rw [eq]
    show (∫ ζ, ∑ j, F j (ζ j) ∂μ) = _
    rw [integral_finsetSum (f := fun j (ζ : ι → ℝ) ↦ F j (ζ j)) _ fun j _ ↦
        ((lp j).comp_measurePreserving (measurePreserving_eval _ j)).integrable (by norm_num)]
    exact Finset.sum_congr rfl fun j _ ↦
      (measurePreserving_eval (fun _ : ι ↦ γ) j).hasLaw.integral_comp (lp j).aestronglyMeasurable
  have half : 0 < M / 2 := by positivity
  have cheb := meas_ge_le_variance_div_sq sLp half
  have sub : {ζ : ι → ℝ | ∑ j, F j (ζ j) < M / 2} ⊆ {ζ | M / 2 ≤ |S ζ - ∫ ζ, S ζ ∂μ|} := by
    intro ζ hit
    have val : S ζ = ∑ j, F j (ζ j) := by simp [S]
    have small : ∑ j, F j (ζ j) < M / 2 := hit
    show M / 2 ≤ |S ζ - ∫ ζ, S ζ ∂μ|
    rw [mean, val, abs_sub_comm]
    exact (by linarith : M / 2 ≤ (∑ j, ∫ x, F j x ∂γ) - ∑ j, F j (ζ j)).trans (le_abs_self _)
  have bound' : μ.real {ζ | M / 2 ≤ |S ζ - ∫ ζ, S ζ ∂μ|} ≤ variance S μ / (M / 2) ^ 2 :=
    ENNReal.toReal_le_of_le_ofReal (div_nonneg (variance_nonneg _ _) (sq_nonneg _)) cheb
  exact (measureReal_mono sub).trans (bound'.trans (div_le_div_of_nonneg_right var (sq_nonneg _)))

/-- Chebyshev bound for a fixed linear form of iid centered Gaussian coordinates. -/
theorem gaussian_linear_tail (v : ℝ≥0) (h : ι → ℝ) {t : ℝ} (ht : 0 < t) :
    (Measure.pi fun _ : ι ↦ gaussianReal 0 v).real {ζ | t ≤ |∑ j, h j * ζ j|} ≤ v *
        (∑ j, h j ^ 2) / t ^ 2 := by
  let γ := gaussianReal 0 v
  let μ := Measure.pi fun _ : ι ↦ γ
  have idL : MemLp (fun x : ℝ ↦ x) 2 γ := memLp_id_gaussianReal 2
  have lp (j) : MemLp (fun x : ℝ ↦ h j * x) 2 γ := idL.const_mul (h j)
  let S : (ι → ℝ) → ℝ := ∑ j, fun ζ ↦ h j * ζ j
  have sLp : MemLp S 2 μ := memLp_finsetSum' _ fun j _ ↦
      (lp j).comp_measurePreserving (measurePreserving_eval _ j)
  have var : variance S μ = v * ∑ j, h j ^ 2 := by
    rw [variance_sum_pi lp, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ ↦ ?_
    rw [variance_const_mul, variance_fun_id_gaussianReal]; ring
  have eq : S = fun ζ ↦ ∑ j, h j * ζ j := by funext ζ; simp [S]
  have mean : ∫ ζ, S ζ ∂μ = 0 := by
    rw [eq]
    show (∫ ζ, ∑ j, h j * ζ j ∂μ) = _
    rw [integral_finsetSum (f := fun j (ζ : ι → ℝ) ↦ h j * ζ j) _ fun j _ ↦
      ((lp j).comp_measurePreserving (measurePreserving_eval _ j)).integrable (by norm_num)]
    refine Finset.sum_eq_zero fun j _ ↦ ?_
    have law :=
        (measurePreserving_eval (fun _ : ι ↦ γ) j).hasLaw.integral_comp (f := fun x ↦ h j * x)
      (lp j).aestronglyMeasurable
    have zero : ∫ x, h j * x ∂γ = 0 := by
      rw [integral_const_mul]; simp only [γ, integral_id_gaussianReal, mul_zero]
    exact law.trans zero
  have cheb := meas_ge_le_variance_div_sq sLp ht
  have sub : {ζ : ι → ℝ | t ≤ |∑ j, h j * ζ j|} ⊆ {ζ | t ≤ |S ζ - ∫ ζ, S ζ ∂μ|} := by
    intro ζ hit
    have val : S ζ = ∑ j, h j * ζ j := by simp [S]
    show t ≤ |S ζ - ∫ ζ, S ζ ∂μ|
    rw [mean, sub_zero, val]; exact hit
  have bound' : μ.real {ζ | t ≤ |S ζ - ∫ ζ, S ζ ∂μ|} ≤ variance S μ / t ^ 2 :=
    ENNReal.toReal_le_of_le_ofReal (div_nonneg (variance_nonneg _ _) (sq_nonneg _)) cheb
  exact (measureReal_mono sub).trans (bound'.trans_eq (by rw [var]))

end JaxHPLean
