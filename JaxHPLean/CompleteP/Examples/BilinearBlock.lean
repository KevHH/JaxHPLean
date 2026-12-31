/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Optimizers.AdamW
public import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul

/-! The bilinear block of Dey et al., Section 6, Eq. 5 and 6: one scalar block
`1 + a u v` trained by one loss-derived AdamW step. An example, not a result
about the transformer. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.CompleteP
open Filter
open scoped Topology

/-- Section 6, Eq. 5 with input one. The loss is minus the residual output, so at
`(1, 1)` both loss partials are `-a`. With `a ε` as AdamW's epsilon, `0 < a` and
`β₁, β₂ < 1`, one AdamW step then raises both weights by `η / (1 + ε)`
(`trainedWeight_eq`). -/
def bilinear (a u v : ℝ) := 1 + a * u * v

theorem loss_partial (a v u : ℝ) : HasDerivAt (fun w ↦ -bilinear a w v) (-(a * v)) u := by
  unfold bilinear
  convert! (((hasDerivAt_id u).const_mul a).mul_const v |>.const_add 1).neg using 1
  simp

/-- Both coordinates start at one with zero optimizer state. Compute their
common next weight from the loss derivative, including bias correction, with
`a * ε` as AdamW's epsilon. -/
def trainedWeight (a η ε β₁ β₂ : ℝ) : ℝ :=
  (AdamW.step β₁ β₂ 0 ⟨η, a * ε, 0⟩ ⟨1, 0, 0⟩ (deriv (fun w ↦ -bilinear a w 1) 1)).weight

theorem trainedWeight_eq {a β₁ β₂ : ℝ} (ha : 0 < a) (h₁ : β₁ < 1) (h₂ : β₂ < 1)
    (η ε : ℝ) : trainedWeight a η ε β₁ β₂ = 1 + η / (1 + ε) := by
  unfold trainedWeight AdamW.step
  rw [(loss_partial a 1 1).deriv]
  simp only [mul_one, mul_zero, zero_add, pow_one, sub_zero, neg_sq,
    mul_div_cancel_left₀ _ (sub_ne_zero.mpr h₁.ne'),
    mul_div_cancel_left₀ _ (sub_ne_zero.mpr h₂.ne'), Real.sqrt_sq ha.le]
  rw [← mul_one_add a ε, neg_div, div_mul_eq_div_mul_one_div, div_self ha.ne']
  ring

/-- Evaluate the actual change and the directional derivative at the initial
weights along the segment to the two trained weights, and divide the remainder
by the derivative. The arguments are any reals. Under the hypotheses of
`trained_remainder_ratio`, `0 < a`, `0 < η`, `0 ≤ ε` and `β₁, β₂ < 1`, the
derivative is `2 a η / (1 + ε) > 0`. -/
def remainderRatio (a η ε β₁ β₂ : ℝ) : ℝ :=
  let δ := trainedWeight a η ε β₁ β₂ - 1
  let path := fun t ↦ bilinear a (1 + t * δ) (1 + t * δ)
  let tangent := deriv path 0
  (path 1 - path 0 - tangent) / tangent

theorem trained_remainder_ratio {a η ε β₁ β₂ : ℝ} (ha : 0 < a) (hη : 0 < η)
    (hε : 0 ≤ ε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    remainderRatio a η ε β₁ β₂ = η / (2 * (1 + ε)) := by
  let δ := η / (1 + ε)
  have slope : HasDerivAt (fun t : ℝ ↦ 1 + t * δ) δ 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const δ).const_add 1
  have tangent : deriv (fun t ↦ bilinear a (1 + t * δ) (1 + t * δ)) 0 = 2 * a * δ := by
    simpa [bilinear, two_mul, add_mul] using (((slope.const_mul a).mul slope).const_add 1).deriv
  unfold remainderRatio
  rw [trainedWeight_eq ha h₁ h₂, add_sub_cancel_left]
  change (bilinear a (1 + 1 * δ) (1 + 1 * δ) - bilinear a (1 + 0 * δ) (1 + 0 * δ) -
    deriv (fun t ↦ bilinear a (1 + t * δ) (1 + t * δ)) 0) / _ = _
  rw [tangent]
  dsimp [bilinear, δ]
  field_simp
  ring

/-- With the Table 1 residual scale and learning rate at fixed width, the
bilinear block linearizes along its trained update whenever α < 1. -/
theorem subcritical_ratio_limit {α ε β₁ β₂ : ℝ} (hα : α < 1) (hε : 0 ≤ ε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    Tendsto (fun L : ℕ ↦ remainderRatio ((L : ℝ) ^ (-α)) ((L : ℝ) ^ (α - 1)) ε β₁ β₂)
      atTop (𝓝 0) := by
  have rate := (tendsto_rpow_neg_atTop (sub_pos.mpr hα)).comp
    (tendsto_natCast_atTop_atTop (R := ℝ))
  have ht : Tendsto (fun L : ℕ ↦ (L : ℝ) ^ (α - 1) / (2 * (1 + ε))) atTop (𝓝 0) := by
    simpa [Function.comp_def, neg_sub] using rate.div_const (2 * (1 + ε))
  apply ht.congr'
  filter_upwards [eventually_gt_atTop 0] with L hL
  have pos := (Nat.cast_pos.mpr hL : (0 : ℝ) < L)
  exact (trained_remainder_ratio (Real.rpow_pos_of_pos pos _) (Real.rpow_pos_of_pos pos _)
    hε h₁ h₂).symm

end JaxHPLean.CompleteP
