/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Optimizers.AdamBounds
public import JaxHPLean.CompleteP.Model.Transformer

/-! Eq. 6 / Appendix C.2 movement for a whole trainable tensor. Freeze the
incoming stream and every other parameter, then apply the actual AdamW update
of the output bias of one residual MLP. The result holds after any history. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open CompleteP

/-- The weights `θ` with the output bias of the MLP at layer `l` replaced by `b`. -/
def replaceDownBias {s : Shape} (θ : Weights s) (l : Layer s) (b : Channel s → ℝ) : Weights s
  | .downBias k i => if k = l then b i else θ (.downBias k i)
  | p => θ p

theorem block_bias_change {s : Shape} {T : ℕ} (r : Recipe) (θ : Weights s) (l : Layer s)
    (b : Channel s → ℝ) (sl : Fin s.heads → ℝ) (x : Stream s T) (t i) :
    block r (replaceDownBias θ l b) sl l x t i - block r θ sl l x t i =
      (b i - θ (.downBias l i)) / depthRatio r s := by
  let a := multiplier (widthRatio r s) (depthRatio r s) .mlpResidual
  have mlp_eq (y) : mlp (replaceDownBias θ l b) l y i = mlp θ l y i + b i - θ (.downBias l i) := by
    simp [mlp, affine, replaceDownBias]
    ring
  unfold block
  dsimp only
  rw [mlp_eq]
  simp only [show ∀ site y, normalize r (replaceDownBias θ l b) site y = normalize r θ site y
    from fun _ _ ↦
        rfl, show attention (T := T) (replaceDownBias θ l b) l sl = attention θ l sl from rfl]
  change _ + a * (_ + b i - θ (.downBias l i)) - (_ + a * _) = _
  dsimp [a, multiplier]
  ring

/-- A direct contribution to the residual stream, measured with the incoming
stream frozen at its actual value, or at any other input. The upper bound is
coordinatewise and uniform over all sequences of minibatches. -/
theorem bias_movement_bound {s : Shape} {B T : ℕ+} (r : Recipe) (initial : Weights s)
    (sl : Fin s.heads → ℝ) (inputs targets : ℕ → Batch s B T) (rate : ℕ → ℝ)
    (ε finalε decay β₁ β₂ : ℝ) (hε : 0 < ε) (hb : 0 ≤ β₁) (hv : 0 < β₂)
    (hv1 : β₂ < 1) (hβ : β₁ < Real.sqrt β₂) (k : ℕ) (l : Layer s) (x : Stream s T) (t i) :
    let state := train r initial sl inputs targets rate ε finalε decay β₁ β₂
    let θ := fun p ↦ (state k p).weight
    let b := fun j ↦ (state (k + 1) (.downBias l j)).weight
    |block r (replaceDownBias θ l b) sl l x t i - block r θ sl l x t i| ≤
      |rate k| * (AdamW.momentCap β₁ β₂ / (1 - β₁)) / depthRatio r s := by
  have wpos : 0 < widthRatio r s := widthRatio_pos r s
  have dpos : 0 < depthRatio r s := depthRatio_pos r s
  have eps : 0 < (group r (rate k) ε finalε decay (.downBias l i)).epsilon := by
    simp [group, multiplier]
    positivity
  have h := AdamW.train_displacement hb hv hv1 hβ (fun k ↦ group r (rate k) ε finalε decay)
    (fun _ ↦ 1) (fun k ↦ gradient (fun w ↦ loss r w sl (inputs k) (targets k)))
    initial k (.downBias l i) eps
  dsimp only
  rw [block_bias_change, abs_div, abs_of_pos dpos]
  apply div_le_div_of_nonneg_right _ dpos.le
  simpa only [train, group, multiplier, mul_one, mul_zero, sub_zero, one_mul] using h

end JaxHPLean.Transformer
