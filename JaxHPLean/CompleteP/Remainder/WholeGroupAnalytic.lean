/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Remainder.FirstStepRemainder
public import JaxHPLean.CompleteP.Signal.BranchReadout

/-! At finite shape, the actual whole-group update on a fixed binary
singleton has a strictly positive two-logit RMS relative Taylor error at
almost every predetermined rate. The lower bound may shrink with shape. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory Filter Set GaussianMatrix RepeatedTraining
open scoped NNReal
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

private theorem rms_pos_of_contrast {z : Fin 2 → ℝ} (nz : z 0 - z 1 ≠ 0) : 0 < rms z := by
  linarith only [abs_pos.mpr nz, binary_difference z]

/-- A rate can be chosen before the initialization. The same Gaussian
draw covers every whole attention/MLP update and each singleton input token.
The two RMS quantities use the actual logits after all downstream layers. -/
theorem fixed_rate_group_remainders (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (sl : Fin h → ℝ)
    {i j : Channel S} (ne : i ≠ j) {ε finalε β₁ β₂ : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    ∀ᵐ a : ℝ ∂volume, 0 < a → ∀ᵐ θ ∂standardLaw S r v, ∀ (u : Token S) (g : ResidualGroup S),
      let f := copyStepLogits (B := 1) r θ sl u (fun _ ↦ 0) g a ε finalε β₁ β₂
      0 < rms (tangent f) ∧ 0 < rms (remainder f) / rms (tangent f) := by
  let ok := fun (u : Token S) (g : ResidualGroup S) (a : ℝ) (θ : Weights S) ↦
    let f := copyStepLogits (B := 1) r θ sl u (fun _ ↦ 0) g a ε finalε β₁ β₂
    0 < rms (tangent f) ∧ 0 < rms (remainder f) / rms (tangent f)
  have point (u : Token S) (g : ResidualGroup S) :
      ∀ᵐ a : ℝ ∂volume, 0 < a → ∀ᵐ θ ∂standardLaw S r v, ok u g a θ := by
    have rates := first_margin_remainder (B := 1) (T := 1) r (standardLaw S r v) sl (fun _ _ ↦ u)
        (fun _ _ ↦ 0)
      (fun _ : Fin 1 ↦ u) 0 0 1 g he hf h₁ h₂
    filter_upwards [rates] with a cert
    intro ha
    filter_upwards [cert, gaussian_all_groups r v hv ne sl ha he hf h₁ h₂] with θ certified positive
    let f := copyStepLogits (B := 1) r θ sl u (fun _ ↦ 0) g a ε finalε β₁ β₂
    have df (w : Token S) : DifferentiableAt ℝ (fun z ↦ f z w) 0 := (group_deriv g θ _
      ((logits_contDiff (s := S)
          (θ := id) r (fun p ↦ contDiff_apply _ _ p) sl (fun _ : Fin 1 ↦ u) 0 w).differentiable
        (by decide) θ)).differentiableAt
    have diff : marginSlope r θ sl u g a ε finalε β₁ β₂ = tangent f 0 - tangent f 1 :=
        deriv_sub (df 0) (df 1)
    have nz := (diff.symm.trans_ne (positive u g).ne')
    have tan := rms_pos_of_contrast nz
    exact ⟨tan, div_pos (rms_pos_of_contrast (certified nz)) tan⟩
  filter_upwards [ae_all_iff.mpr (fun u ↦ ae_all_iff.mpr (point u))] with a rates
  intro ha
  exact ae_all_iff.mpr (fun u ↦ ae_all_iff.mpr (fun g ↦ rates u g ha))

/-- One deterministic positive rate works outside one null set for an entire
prescribed sequence of shapes. The positive ratios themselves can vary with
width, depth, group and Gaussian draw. -/
theorem common_rate_group_remainders (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    (heads dims layers : ℕ → ℕ+)
    (sl : (k : ℕ) → Fin (heads k) → ℝ)
    (i j : (k : ℕ) → Channel (binaryShape (heads k) (dims k) (layers k))) (width : ∀ k, i k ≠ j k)
    {ε finalε β₁ β₂ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    ∀ᵐ a : ℝ ∂volume, 0 < a → ∀ k, let s := binaryShape (heads k) (dims k) (layers k)
      ∀ᵐ θ ∂standardLaw s r v, ∀ (u : Token s) (g : ResidualGroup s),
        let f := copyStepLogits (B := 1) r θ (sl k) u (fun _ ↦ 0) g a ε finalε β₁ β₂
        0 < rms (tangent f) ∧ 0 < rms (remainder f) / rms (tangent f) := by
  filter_upwards [ae_all_iff.mpr (fun k ↦
      fixed_rate_group_remainders r v hv (sl k) (width k) he hf h₁ h₂)] with a ok
  exact fun ha k ↦ ok k ha

end JaxHPLean.Transformer.BranchSignal
