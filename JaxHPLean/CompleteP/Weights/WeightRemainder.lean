/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Weights.WeightPath
public import JaxHPLean.CompleteP.Model.RepeatedTraining
public import JaxHPLean.CompleteP.Weights.UnitResponse

/-! The first AdamW step of the four weight tensors of one MLP, on one token.
Taking the negative dot product of the Taylor remainder of the branch output with the loss gradient
gives a sum over hidden units. Each unit contributes at least an odd function
of its backward signal plus a nonnegative term (`unit_lower`). -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
variable {s : Shape}

open RepeatedTraining in
/-- The actual first AdamW step of the two matrices and two biases of the
MLP at layer `l`, on one token with any target. Take the dot product of the loss gradient in
the branch output with the Taylor remainder of the branch along this step.
Minus the dot product is a sum of `unitRem` over hidden units. -/
theorem weight_step_dot (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s) (η ε finalε : ℝ) {β₁ β₂ : ℝ} (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    let next := fun p ↦
        (run (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ target)
      ε finalε β₁ β₂ 1 η p).weight
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l)
    let z := normalize r θ (.mlp l) (x 0)
    let y := mlpPreactivation r θ l (x 0)
    let b := fun k ↦ gradient f θ (.downBias l k)
    let W := widthRatio r s
    let e := ε / (W * depthRatio r s)
    let κ := fun j ↦ -downPull θ l b j
    let v := fun j ↦ unitMove η W e z (2 * relu (y j) * κ j)
    let T := fun j ↦ (η / W) * ∑ k, b k * adamUnit e (b k * relu (y j) ^ 2)
    let path := fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ (keepNorm θ next) a) sl x 0
    (∀ j, preMove r θ (keepNorm θ next) l (x 0) j = v j) ∧
      -(∑ k, b k * remainder path k) = ∑ j, unitRem (y j) (T j) (κ j) (v j) := by
  intro f next x z y b W e κ v T path
  obtain ⟨gd, gb, gu⟩ := weight_gradients r θ sl u target l
  have step (p : Parameter s) : next p - θ p = η * unitDirection (B := 1)
      (T := 1) r θ sl
      (fun _ _ ↦ u) (fun _ _ ↦ target) ε finalε p := by
    simp only [next, first_weight r θ sl _ _ η ε finalε h₁ h₂ p,
        add_sub_cancel_left]
  have down (k j) : next (.down l k j) - θ (.down l k j) = -(η / W) *
      adamUnit e (b k * relu (y j) ^ 2) := by
    rw [step]
    simp only [unitDirection, group, CompleteP.multiplier, one_mul, gd k j,
        adamUnit, e, b, y, x, f, W]
    ring
  have ub (j) : next (.upBias l j) - θ (.upBias l j) = -η *
      adamUnit e (2 * relu (y j) * downPull θ l b j) := by
    rw [step]
    simp only [unitDirection, group, CompleteP.multiplier, one_mul, gb j,
        adamUnit, e, b, y, x, f, W]
    ring
  have um (j i) : next (.up l j i) - θ (.up l j i) =
      -(η / W) * adamUnit e (2 * relu (y j) * downPull θ l b j * z i) := by
    rw [step]
    simp only [unitDirection, group, CompleteP.multiplier, one_mul, gu j i,
        adamUnit, e, b, y, x, f, W, z]
    ring
  have move (j) : preMove r θ (keepNorm θ next) l (x 0) j = v j := by
    have neg : 2 * relu (y j) * κ j = -(2 * relu (y j) * downPull θ l b j) := by simp only [κ]; ring
    simp only [preMove, keepNorm, ub, um, v, neg, unitMove_neg]
    simp only [unitMove, Finset.mul_sum]
    have negMove : ∀ A B C : ℝ, -η * A + B = -(η * (A + C)) ↔ B = -(η * C) := fun A B C ↦ by
      constructor <;> intro h <;> linarith
    rw [negMove, Finset.mul_sum, ← Finset.sum_neg_distrib]
    apply Finset.sum_congr rfl; intro i _
    change -(η / W) * adamUnit e (2 * relu (y j) * downPull θ l b j * z i) * z i = _
    ring
  refine ⟨move, ?_⟩
  have rem (k) := (weight_response r θ (keepNorm θ next) sl x l (fun _ ↦ rfl) (fun _ ↦ rfl) k).2
  simp only [path, rem, move, keepNorm, down]
  simp only [unitRem, Finset.mul_sum, ← Finset.sum_neg_distrib]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro j _
  simp only [κ, downPull, T, Finset.sum_mul, Finset.mul_sum, neg_mul, ← Finset.sum_neg_distrib,
      ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl; intro k _
  simp only [y]
  ring

end JaxHPLean.Transformer.BranchSignal
