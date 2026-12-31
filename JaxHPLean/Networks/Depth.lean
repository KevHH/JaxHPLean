/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Networks.GaussianNetwork
public import Mathlib.Analysis.SpecialFunctions.Complex.LogBounds

/-! Gaussian residual networks as the depth `L` grows. With `L` blocks of branch scale `a`, whose
two matrices have variances `u` and `v` before division by fan-in, the expected mean square is
multiplied by `(1 + a ^ 2 u v / 2) ^ L` (`network_meanSquare`), which tends to
`exp (s u v / 2)` when `L a ^ 2` tends to `s` (`network_meanSquare_limit`). The scale `1/√L` gives
`s = 1` (`critical_scale`). At the CompleteP scale `1/L`, `s = 0` (`completeP_scale`) and the
network tends to its skip connections in mean square (`skip_limit`). -/

@[expose] public section

noncomputable section
namespace JaxHPLean.GaussianNetwork
open MeasureTheory Filter
open scoped NNReal Topology

/-- Width and every bottleneck may vary with depth. If `L a²` tends to `s`, expected
mean square tends to `exp(s u v / 2)` times the limiting input mean square. -/
theorem network_meanSquare_limit (n : ℕ → ℕ+) (widths : ℕ → List ℕ+)
    (depth : ∀ L, (widths L).length = L) (μ : (L : ℕ) → Measure (Vec (n L)))
    [∀ L, IsProbabilityMeasure (μ L)] (q a : ℕ → ℝ) (u v : ℝ≥0) (s q₀ : ℝ)
    (initial : ∀ L, HasMean (μ L) meanSquare (q L)) (hq : Tendsto q atTop (𝓝 q₀))
    (scaling : Tendsto (fun L : ℕ ↦ L * (a L) ^ 2) atTop (𝓝 s)) :
    Tendsto (fun L ↦ ∫ x, meanSquare x ∂runLaw u v (a L) (widths L) (μ L)) atTop
      (𝓝 (Real.exp (s * (u * v / 2 : ℝ)) * q₀)) := by
  have power := Real.tendsto_one_add_pow_exp_of_tendsto
    (g := fun L ↦ (a L) ^ 2 * (u * v / 2 : ℝ))
    (by simpa only [← mul_assoc] using scaling.mul_const (u * v / 2 : ℝ))
  exact (power.mul hq).congr fun L ↦ by
    rw [(network_meanSquare u v (a L) (widths L) (μ L) (initial L)).2, depth]

theorem critical_scale :
    Tendsto (fun L : ℕ ↦ L * (1 / Real.sqrt L) ^ 2) atTop (𝓝 1) := by
  apply tendsto_const_nhds.congr'
  filter_upwards [eventually_gt_atTop 0] with L hL
  simp [Real.sq_sqrt, (Nat.cast_pos.mpr hL : (0 : ℝ) < L).ne']

theorem completeP_scale :
    Tendsto (fun L : ℕ ↦ L * (1 / (L : ℝ)) ^ 2) atTop (𝓝 0) := by
  apply (tendsto_inv_atTop_nhds_zero_nat (𝕜 := ℝ)).congr
  intro L
  by_cases h : L = 0
  · simp [h]
  · field_simp [Nat.cast_ne_zero.mpr h]

/-- Every prefix obeying length * a² ≤ 1 has the same upper bound, independent
of stream and bottleneck widths. The lower bound is for the expectation. -/
theorem uniform_meanSquare {n : ℕ} [NeZero n] (widths : List ℕ+) (u v : ℝ≥0) (a : ℝ)
    (μ : Measure (Vec n)) [IsProbabilityMeasure μ] {q : ℝ} (h : HasMean μ meanSquare q)
    (budget : widths.length * a ^ 2 ≤ 1) :
    q ≤ ∫ x, meanSquare x ∂runLaw u v a widths μ ∧
    (∫ x, meanSquare x ∂runLaw u v a widths μ) ≤ Real.exp (u * v / 2 : ℝ) * q := by
  let c := (u * v / 2 : ℝ)
  have hc : 0 ≤ c := by dsimp [c]; positivity
  have hq : 0 ≤ q := h.2 ▸ integral_nonneg meanSquare_nonneg
  rw [(network_meanSquare u v a widths μ h).2]
  constructor
  · exact le_mul_of_one_le_left hq
      (one_le_pow₀ (le_add_of_nonneg_right (mul_nonneg (sq_nonneg a) hc)))
  · apply mul_le_mul_of_nonneg_right _ hq
    calc
      (1 + a ^ 2 * c) ^ widths.length ≤ Real.exp (a ^ 2 * c) ^ widths.length := by
        gcongr
        linarith [Real.add_one_le_exp (a ^ 2 * c)]
      _ = Real.exp (widths.length * a ^ 2 * c) := by rw [← Real.exp_natCast_mul, mul_assoc]
      _ ≤ Real.exp c := Real.exp_le_exp.mpr (by simpa using mul_le_mul_of_nonneg_right budget hc)

/-- At the CompleteP branch scale `a = 1/L` the stream converges to its input in mean square.
Input vectors may change dimension as depth grows. -/
theorem skip_limit (n : ℕ → ℕ+) (z : (L : ℕ) → Vec (n L)) (widths : ℕ → List ℕ+)
    (depth : ∀ L, (widths L).length = L) (u v : ℝ≥0) {q : ℝ}
    (hq : Tendsto (fun L ↦ meanSquare (z L)) atTop (𝓝 q)) :
    Tendsto (fun L : ℕ ↦ ∫ x, meanSquare (x - z L)
      ∂runLaw u v (1 / (L : ℝ)) (widths L) (Measure.dirac (z L))) atTop (𝓝 0) := by
  have scale := completeP_scale.mul_const (u * v / 2 : ℝ)
  have power := Real.tendsto_one_add_pow_exp_of_tendsto
    (g := fun L : ℕ ↦ (1 / (L : ℝ)) ^ 2 * (u * v / 2 : ℝ))
    (by simpa only [← mul_assoc] using scale)
  have diff := (power.sub_const 1).mul hq
  simp only [zero_mul, Real.exp_zero, sub_self] at diff
  exact diff.congr fun L ↦ by rw [(network_displacement u v _ (widths L) (z L)).2, depth]

end JaxHPLean.GaussianNetwork
