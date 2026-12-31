/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Optimizers.AdamW
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Tactic.Linarith

/-! A uniform bound on an AdamW update for arbitrary, possibly correlated,
gradient histories. Beta values are fixed, and the moments start at zero. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.AdamW

/-- A convenient (non-sharp) majorant for |m|/√v. Finite when β₁ < √β₂. -/
def momentCap (β₁ β₂ : ℝ) :=
  ((1 - β₁) / Real.sqrt (1 - β₂)) / (1 - β₁ / Real.sqrt β₂)

/-- One update of the two moments keeps `|m| ≤ momentCap β₁ β₂ * √v` and `0 ≤ v`, whatever the
gradient `g`: the induction step of the uniform bound. -/
private theorem step_moment {β₁ β₂ : ℝ} (hb : 0 ≤ β₁) (hv : 0 < β₂) (hv1 : β₂ < 1)
    (hβ : β₁ < Real.sqrt β₂) (s : State) (hs : 0 ≤ s.second)
    (hm : |s.first| ≤ momentCap β₁ β₂ * Real.sqrt s.second) (g : ℝ) :
    let m := β₁ * s.first + (1 - β₁) * g
    let v := β₂ * s.second + (1 - β₂) * g ^ 2
    0 ≤ v ∧ |m| ≤ momentCap β₁ β₂ * Real.sqrt v := by
  have bpos := Real.sqrt_pos.mpr hv
  have cpos := Real.sqrt_pos.mpr (sub_pos.mpr hv1)
  have gap := sub_pos.mpr ((div_lt_one bpos).mpr hβ)
  have b1 : β₁ < 1 := hβ.trans_le ((Real.sqrt_le_one).mpr hv1.le)
  let C := momentCap β₁ β₂
  have Cpos : 0 ≤ C := by dsimp [C, momentCap]; positivity
  let V := β₂ * s.second + (1 - β₂) * g ^ 2
  have old : Real.sqrt β₂ * Real.sqrt s.second ≤ Real.sqrt V := by
    rw [← Real.sqrt_mul hv.le]
    apply Real.sqrt_le_sqrt
    exact le_add_of_nonneg_right (mul_nonneg (sub_nonneg.mpr hv1.le) (sq_nonneg g))
  have new : Real.sqrt (1 - β₂) * |g| ≤ Real.sqrt V := by
    rw [← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul (sub_nonneg.mpr hv1.le)]
    apply Real.sqrt_le_sqrt; dsimp [V]; linarith [mul_nonneg hv.le hs]
  have balance : β₁ / Real.sqrt β₂ * C + (1 - β₁) / Real.sqrt (1 - β₂) = C := by
    have fixed : C * (1 - β₁ / Real.sqrt β₂) = (1 - β₁) / Real.sqrt (1 - β₂) :=
      div_mul_cancel₀ _ gap.ne'
    rw [← fixed]
    ring
  refine ⟨add_nonneg (mul_nonneg hv.le hs) (mul_nonneg (sub_nonneg.mpr hv1.le) (sq_nonneg g)), ?_⟩
  calc
    |β₁ * s.first + (1 - β₁) * g| ≤ β₁ * |s.first| + (1 - β₁) * |g| := by
      simpa [abs_mul, abs_of_nonneg hb, abs_of_nonneg (sub_nonneg.mpr b1.le)] using
        abs_add_le (β₁ * s.first) ((1 - β₁) * g)
    _ ≤ β₁ * (C * Real.sqrt s.second) + (1 - β₁) * |g| := by gcongr
    _ = (β₁ / Real.sqrt β₂ * C) * (Real.sqrt β₂ * Real.sqrt s.second) +
        ((1 - β₁) / Real.sqrt (1 - β₂)) * (Real.sqrt (1 - β₂) * |g|) := by field_simp
    _ ≤ (β₁ / Real.sqrt β₂ * C) * Real.sqrt V +
        ((1 - β₁) / Real.sqrt (1 - β₂)) * Real.sqrt V := by gcongr
    _ = C * Real.sqrt V := by rw [← add_mul, balance]

private theorem normalized_bound {β₁ β₂ m v ε : ℝ} {t : ℕ} (hb : 0 ≤ β₁) (hb1 : β₁ < 1)
    (hv : 0 < β₂) (hv1 : β₂ < 1) (hε : 0 < ε) (hv' : 0 ≤ v)
    (hm : |m| ≤ momentCap β₁ β₂ * Real.sqrt v) (hcap : 0 ≤ momentCap β₁ β₂) :
    |(m / (1 - β₁ ^ (t + 1))) / (Real.sqrt (v / (1 - β₂ ^ (t + 1))) + ε)| ≤
      momentCap β₁ β₂ / (1 - β₁) := by
  have h1 : 0 < 1 - β₁ ^ (t + 1) := sub_pos.mpr (pow_lt_one₀ hb hb1 (by omega))
  have h2 : 0 < 1 - β₂ ^ (t + 1) := sub_pos.mpr (pow_lt_one₀ hv.le hv1 (by omega))
  have correction : 1 - β₁ ≤ 1 - β₁ ^ (t + 1) := by
    rw [pow_succ]; linarith [mul_le_mul_of_nonneg_right (pow_le_one₀ hb hb1.le (n := t)) hb]
  have root : Real.sqrt v ≤ Real.sqrt (v / (1 - β₂ ^ (t + 1))) := by
    apply Real.sqrt_le_sqrt
    apply le_div_iff₀ h2 |>.2
    nlinarith [mul_nonneg hv' (pow_nonneg hv.le (t + 1))]
  have denom : 0 < Real.sqrt (v / (1 - β₂ ^ (t + 1))) + ε := by positivity
  rw [abs_div, abs_div, abs_of_pos h1, abs_of_pos denom, div_le_iff₀ denom, div_le_iff₀ h1]
  calc
    |m| ≤ momentCap β₁ β₂ * Real.sqrt v := hm
    _ ≤ (momentCap β₁ β₂ / (1 - β₁)) * (Real.sqrt (v / (1 - β₂ ^ (t + 1))) + ε) *
        (1 - β₁ ^ (t + 1)) := by
      calc
        _ = momentCap β₁ β₂ / (1 - β₁) * Real.sqrt v * (1 - β₁) :=
            by field_simp [(sub_pos.mpr hb1).ne']
        _ ≤ _ := by gcongr; linarith

/-- At every finite time the gradient-driven displacement from the decayed
weight is bounded by a beta-dependent constant times the local raw rate.
The bound is independent of width, depth, epsilon and the entire data history. -/
theorem train_displacement {ι : Type*} {β₁ β₂ : ℝ} (hb : 0 ≤ β₁) (hv : 0 < β₂) (hv1 : β₂ < 1)
    (hβ : β₁ < Real.sqrt β₂) (group : ℕ → ι → Group) (scale : ι → ℝ)
    (gradient : ℕ → (ι → ℝ) → ι → ℝ) (w : ι → ℝ) (t : ℕ) (i : ι) (hε : 0 < (group t i).epsilon) :
    let s := train β₁ β₂ group scale gradient (fun j ↦ ⟨w j, 0, 0⟩)
    |(s (t + 1) i).weight - (1 - (group t i).rate * (group t i).decay) * (s t i).weight| ≤
      |(group t i).rate| * (momentCap β₁ β₂ / (1 - β₁)) := by
  let state := train β₁ β₂ group scale gradient (fun j ↦ ⟨w j, 0, 0⟩)
  have bound (k : ℕ) : 0 ≤ (state k i).second ∧
      |(state k i).first| ≤ momentCap β₁ β₂ * Real.sqrt (state k i).second := by
    induction k with
    | zero => simp [state, train]
    | succ k ih => exact step_moment hb hv hv1 hβ _ ih.1 ih.2 _
  have b1 := hβ.trans_le ((Real.sqrt_le_one).mpr hv1.le)
  have cap : 0 ≤ momentCap β₁ β₂ := by
    have := sub_pos.mpr ((div_lt_one (Real.sqrt_pos.mpr hv)).mpr hβ)
    unfold momentCap; positivity
  have direction :=
      normalized_bound (t := t) hb b1 hv hv1 hε (bound (t + 1)).1 (bound (t + 1)).2 cap
  change |_ - (1 - (group t i).rate * (group t i).decay) * (state t i).weight| ≤ _
  change |(1 - _ * _) * _ - (group t i).rate *
    (((state (t + 1) i).first / (1 - β₁ ^ (t + 1))) /
    (Real.sqrt ((state (t + 1) i).second / (1 - β₂ ^ (t + 1))) + (group t i).epsilon)) -
    (1 - _ * _) * _| ≤ _
  rw [sub_sub_cancel_left, abs_neg, abs_mul]
  exact mul_le_mul_of_nonneg_left direction (abs_nonneg _)

end JaxHPLean.AdamW
