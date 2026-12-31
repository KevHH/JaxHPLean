/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.GroupResponse
public import Mathlib.Algebra.BigOperators.Pi

/-! First-step descent for a whole residual group. The gradients may be correlated
across any number of parameters, layers, examples and tokens. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open CompleteP
variable {s : Shape} {B T : ℕ+}

theorem fderiv_eq_sum_gradient {f : Weights s → ℝ} {θ : Weights s} (hf : DifferentiableAt ℝ f θ)
    (dir : Weights s) : fderiv ℝ f θ dir = ∑ p, dir p * gradient f θ p := by
  conv_lhs => rw [pi_eq_sum_univ' dir]
  simp only [map_sum, map_smul, smul_eq_mul, gradient_eq_fderiv θ hf]

/-- The loss derivative along the actual first update, with only g's parameters
allowed to move. Zero decoupled decay isolates the supervised training signal. -/
def groupLossSlope (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) (g : ResidualGroup s) (η ε finalε β₁ β₂ : ℝ) :=
  let next := fun p ↦ (train (B := B) (T := T) r θ sl (fun _ ↦ inputs) (fun _ ↦ targets)
    (fun _ ↦ η) ε finalε 0 β₁ β₂ 1 p).weight
  deriv (fun a ↦ loss r (groupPath g θ next a) sl inputs targets) 0

theorem group_loss_slope_eq (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) (g : ResidualGroup s) (η ε finalε : ℝ) {β₁ β₂ : ℝ}
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    let grad := gradient (fun w ↦ loss r w sl inputs targets) θ
    let gp := group (s := s) r η ε finalε 0
    groupLossSlope r θ sl inputs targets g η ε finalε β₁ β₂ =
      -(∑ p with owner p = some g, (gp p).rate * (grad p) ^ 2 / (|grad p| + (gp p).epsilon)) := by
  let f := fun (w : Weights s) ↦ loss r w sl inputs targets
  let gp := group (s := s) r η ε finalε 0
  let grad := gradient f θ
  let next := fun p ↦ (train (B := B) (T := T) r θ sl (fun _ ↦ inputs) (fun _ ↦ targets)
    (fun _ ↦ η) ε finalε 0 β₁ β₂ 1 p).weight
  have smooth : DifferentiableAt ℝ f θ := loss_differentiable r sl inputs targets θ
  have decay (p) : (gp p).decay = 0 := by
    cases p <;> (try cases ‹NormSite s›) <;> simp [gp, group]
  have step (p) : next p - θ p = -((gp p).rate * (grad p / (|grad p| + (gp p).epsilon))) := by
    simp only [next, train, AdamW.train, one_mul, AdamW.first_step h₁ h₂]
    change (1 - _ * (gp p).decay) * θ p - (gp p).rate * _ - θ p = _
    simp only [decay, mul_zero, sub_zero, one_mul, sub_sub_cancel_left]
    ring
  change deriv (fun a ↦ f (groupPath g θ next a)) 0 = _
  rw [(group_deriv g θ next smooth).deriv, fderiv_eq_sum_gradient smooth, Finset.sum_filter,
      ← Finset.sum_neg_distrib]
  apply Finset.sum_congr rfl
  intro p _
  by_cases own : owner p = some g <;>
    simp only [groupDirection, own, ite_true, ite_false, step, neg_zero, zero_mul]
  ring

/-- A nonzero supervised gradient anywhere in a whole branch is necessary and
sufficient for strict first-order loss descent from its isolated update. -/
theorem group_loss_slope_neg_iff (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) (g : ResidualGroup s) {η ε finalε β₁ β₂ : ℝ}
    (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    groupLossSlope r θ sl inputs targets g η ε finalε β₁ β₂ < 0 ↔
      ∃ p, owner p = some g ∧ gradient (fun w ↦ loss r w sl inputs targets) θ p ≠ 0 := by
  let grad := gradient (fun w ↦ loss r w sl inputs targets) θ
  let gp := group (s := s) r η ε finalε 0
  have rate (p) : 0 < (gp p).rate := by
    cases p <;> (try cases ‹NormSite s›) <;>
      simp [gp, group, multiplier, widthRatio, depthRatio] <;> positivity
  have den (p) : 0 < |grad p| + (gp p).epsilon :=
    add_pos_of_nonneg_of_pos (abs_nonneg _) (group_epsilon_pos r η 0 he hf p)
  have pos (p) : 0 < (gp p).rate * (grad p) ^ 2 / (|grad p| + (gp p).epsilon) ↔ grad p ≠ 0 := by
    rw [div_pos_iff_of_pos_right (den p), mul_pos_iff_of_pos_left (rate p), sq_pos_iff]
  rw [group_loss_slope_eq r θ sl inputs targets g η ε finalε h₁ h₂, neg_lt_zero]
  change 0 < ∑ p with owner p = some g, (gp p).rate * (grad p) ^ 2 / (|grad p| + (gp p).epsilon) ↔ _
  rw [Finset.sum_pos_iff_of_nonneg (fun p _ ↦
      div_nonneg (mul_nonneg (rate p).le (sq_nonneg _)) (den p).le)]
  simp only [pos, Finset.mem_filter, Finset.mem_univ, true_and, grad]

/-- The output bias of branch `g` at channel `i`, which adds directly to the residual stream: the
down-projection bias of an MLP, or the bias of the output projection of an attention layer. -/
def outputBias {s : Shape} (g : ResidualGroup s) (i : Channel s) : Parameter s :=
  match g with
  | .mlp l => .downBias l i
  | .attention l => .attnBias l .out i

/-- The gradient mass of a branch's output bias, expressed in the raw CompleteP
coordinates. Multiplication by the depth ratio removes the residual prefactor. -/
def biasMass (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) (g : ResidualGroup s) :=
  depthRatio r s * ∑ i, |gradient (fun w ↦ loss r w sl inputs targets) θ (outputBias g i)|

/-- Scaled bias gradient mass gives a lower bound on the sum of the
bias-only first-step descent terms. This also applies when every other
parameter is held fixed. -/
theorem adam_bias_mass (r : Recipe) (grad : Channel s → ℝ) {η ε : ℝ} (hr : 0 < η) (he : 0 < ε) :
    let D := depthRatio r s
    let m := D * ∑ i, |grad i|
    let e := ε / (widthRatio r s * D)
    η * m ^ 2 / (m + ε * r.baseWidth) ≤ D * (η * ∑ i, grad i ^ 2 / (|grad i| + e)) := by
  intro D m e
  let A := ∑ i, |grad i|
  have dp : 0 < D := depthRatio_pos r s
  have ep : 0 < e := div_pos he (mul_pos (widthRatio_pos r s) dp)
  have cauchy := Finset.sq_sum_div_le_sum_sq_div Finset.univ (fun i ↦ |grad i|)
    (fun i _ ↦ add_pos_of_nonneg_of_pos (abs_nonneg (grad i)) ep)
  simp only [sq_abs, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul] at cauchy
  have scale : (Fintype.card (Channel s) : ℝ) * e * D = ε * r.baseWidth := by
    simp [e, widthRatio, Channel, D, depthRatio]; field_simp
  change η * (D * A) ^ 2 / (D * A + ε * r.baseWidth) ≤ _
  apply le_trans _ (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left cauchy hr.le) dp.le)
  rw [← scale]
  have eq : D * A + Fintype.card (Channel s) * e * D =
      (A + Fintype.card (Channel s) * e) * D := by ring
  rw [eq, div_mul_eq_div_div]
  have den : 0 < A + Fintype.card (Channel s) * e := add_pos_of_nonneg_of_pos
    (Finset.sum_nonneg fun _ _ ↦ abs_nonneg _) (mul_pos (Nat.cast_pos.mpr Fintype.card_pos) ep)
  field_simp [dp.ne', den.ne']
  nlinarith

/-- Discard all non-bias descent terms, then use the Engel form of
Cauchy–Schwarz. A width-independent gradient mass gives a 1/depth lower
bound on the magnitude of the *whole* group's supervised loss tangent. -/
theorem bias_mass_descent (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T) (g : ResidualGroup s) {η ε finalε β₁ β₂ : ℝ}
    (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    let m := biasMass r θ sl inputs targets g
    η * m ^ 2 / (m + ε * r.baseWidth) ≤
      depthRatio r s * (-groupLossSlope r θ sl inputs targets g η ε finalε β₁ β₂) := by
  let gp := group (s := s) r η ε finalε 0
  let grad := gradient (fun w ↦ loss r w sl inputs targets) θ
  let b := outputBias g
  let t := fun p ↦ (gp p).rate * (grad p) ^ 2 / (|grad p| + (gp p).epsilon)
  let D := depthRatio r s
  let e := ε / (widthRatio r s * D)
  have dp : 0 < D := depthRatio_pos r s
  have nonneg (p) : 0 ≤ t p := by
    have rate : 0 < (gp p).rate := by
      cases p <;> (try cases ‹NormSite s›) <;>
        simp [gp, group, multiplier, widthRatio, depthRatio] <;> positivity
    exact div_nonneg (mul_nonneg rate.le (sq_nonneg _))
      (add_nonneg (abs_nonneg _) (group_epsilon_pos r η 0 he hf p).le)
  have subset : Finset.univ.image b ⊆ Finset.univ.filter (fun p ↦ owner p = some g) := by
    intro p hp
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hp
    cases g <;> exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩
  have inj : Function.Injective b := by cases g <;> intro i j h <;> simpa [b, outputBias] using h
  have small := Finset.sum_le_sum_of_subset_of_nonneg subset (fun p _ _ ↦ nonneg p)
  rw [Finset.sum_image (fun i _ j _ eq ↦ inj eq)] at small
  have term (i) : t (b i) = η * ((grad (b i)) ^ 2 / (|grad (b i)| + e)) := by
    cases g <;> simp [t, gp, b, outputBias, group, multiplier, e, D, div_eq_mul_inv, mul_assoc]
  simp only [term, ← Finset.mul_sum] at small
  rw [group_loss_slope_eq r θ sl inputs targets g η ε finalε h₁ h₂, neg_neg]
  exact (adam_bias_mass r (fun i ↦ grad (b i)) hr he).trans (mul_le_mul_of_nonneg_left small dp.le)

end JaxHPLean.Transformer
