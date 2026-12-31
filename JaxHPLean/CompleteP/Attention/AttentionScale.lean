/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Attention.AttentionMovement

/-! Matching finite upper and lower bounds for a whole one-token attention
step at a fixed positive base learning rate in a shape-independent interval. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- RMS movement before division by the depth ratio. The upper constant is
explicit in the base width and the two initial matrix norm caps. -/
theorem attention_movement_upper (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (l : Layer S)
    {η ε finalε β₁ β₂ C : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (fixed : initialized θ = θ) (hc : 0 ≤ C)
    (val : ‖matrixOperator (attnMatrix θ l .value)‖ ≤ C)
        (out : ‖matrixOperator (attnMatrix θ l .out)‖ ≤ C) :
    let B := (r.baseWidth : ℝ)
    let D := 1 + 3 * B + 2 * C
    depthRatio r S * localMovement r θ sl u (.attention l) η ε finalε β₁ β₂ ≤ η *
        (1 + B * (C + D) + C * D) := by
  let B := (r.baseWidth : ℝ)
  let D := 1 + 3 * B + 2 * C
  have bp : 0 < B := by dsimp [B]; positivity
  have dp : 0 ≤ D := by dsimp [D]; positivity
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.attention l)
  let next := singletonStep r θ sl u η ε finalε β₁ β₂
  let z := fun w ↦ normalize r w (.attention l) (x 0)
  let v := fun w ↦ project w l .value (z w)
  let f := branchPath r θ sl u (.attention l) η ε finalε β₁ β₂
  have raw (w : Weights S) : rawBranch r (.attention l) w sl x 0 = project w l .out (v w) := by
    change project w l .out _ = project w l .out _
    apply congrArg (project w l .out)
    funext i; simp only [headValue, attend_first]; rfl
  have endpts : netChange f = project next l .out (v next) - project θ l .out (v θ) := by
    ext i; simp only [f, branchPath, netChange,
        show incoming r θ sl (fun _ : Fin 1 ↦ u) (.attention l) = x from rfl,
      show singletonStep r θ sl u η ε finalε β₁ β₂ =
          next from rfl, raw, v, z, project, affine, normalize, groupPath, owner,
      ite_true, zero_mul, one_mul, add_zero, add_sub_cancel, Pi.sub_apply]
  obtain ⟨weights, bias, zc, delta⟩ := attention_step_bounds r θ sl u l hr he hf h₁ h₂ fixed
  change rms (z next - z θ) ≤ 2 * η at delta
  have znew : rms (z next) ≤ 3 := (size_after _ _).trans (by linarith only [zc, delta, small])
  have vg : rms (v next - v θ) ≤ η * D := by
    apply (project_change θ next l .value hr.le bp.le val (bias _) (weights _) (z θ) (z next)).trans
    dsimp only [D]; linarith only [mul_le_mul_of_nonneg_left znew (mul_pos hr bp).le,
        mul_le_mul_of_nonneg_left delta hc]
  have vb (i) : θ (.attnBias l .value i) = 0 := (congrFun fixed (.attnBias l .value i)).symm
  have v0 : v θ = applyMatrix (attnMatrix θ l .value) (z θ) :=
      by ext i; simp [v, project, affine, vb, applyMatrix, attnMatrix]
  have vold : rms (v θ) ≤ C := by
    rw [v0]; apply (rms_operator _ _).trans
    simpa only [mul_one] using mul_le_mul val zc (Real.sqrt_nonneg _) hc
  have vnew : rms (v next) ≤ C + D :=
      (size_after _ _).trans (by linarith only [vold, vg, mul_le_mul_of_nonneg_right small dp])
  rw [movement_eq]; change rms (netChange f) ≤ _
  rw [endpts]
  apply (project_change θ next l .out hr.le bp.le out (bias _) (weights _) (v θ) (v next)).trans
  change _ ≤ η * (1 + B * (C + D) + C * D)
  linarith only [mul_le_mul_of_nonneg_left vnew (mul_pos hr bp).le, mul_le_mul_of_nonneg_left vg hc]

/-- Two-sided RMS order η/d for the actual finite whole-branch step. Constants
and permitted positive base-rate interval are invariant along every joint
width-depth sequence. The layer is selected before the Gaussian draw. -/
theorem gaussian_attention_scale (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) :
    ∃ lo > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ window > (0 : ℝ), ∀ {η β₁ β₂ : ℝ}, η ∈ Ioc 0 window → β₁ <
        1 → β₂ < 1 →
      ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | depthRatio r s *
            localMovement r θ (sl k) (u k) (.attention (l k)) η ε finalε β₁ β₂
          ∉ Icc (η * lo) (η * hi)}) atTop (𝓝 0) := by
  obtain ⟨a, ha, w, hw, lower⟩ := gaussian_attention_movement r v hv he hf
  let B := (r.baseWidth : ℝ)
  let C := 8 * Real.sqrt ((v : ℝ) * B)
  let D := 1 + 3 * B + 2 * C
  let b := 1 + B * (C + D) + C * D
  have bp : 0 < B := by dsimp [B]; positivity
  have cp : 0 ≤ C := by dsimp [C]; positivity
  refine ⟨a, ha, b, by dsimp [b, D]; positivity, min 1 w, lt_min one_pos hw, ?_⟩
  intro η β₁ β₂ rate h₁ h₂ heads dims layers wide deep sl u l
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (s k) r v
  let small := fun k ↦ {θ : Weights (s k) | depthRatio r (s k) *
      localMovement r θ (sl k) (u k) (.attention (l k)) η ε finalε β₁ β₂ < η * a}
  let big := fun k p ↦ {θ : Weights (s k) | C < ‖matrixOperator (attnMatrix θ (l k) p)‖}
  have tail : Tendsto (fun k ↦ (5 / 8 : ℝ) ^ Fintype.card (Channel (s k))) atTop (𝓝 0) :=
    pow_channels_tendsto_zero wide (by norm_num) (by norm_num)
  have total := ((lower ⟨rate.1, rate.2.trans (min_le_right ..)⟩ h₁ h₂ heads dims layers wide
      deep sl u l).add tail).add tail
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (by simpa only [add_zero] using total)
  intro k
  apply (ENNReal.toReal_mono (measure_ne_top (μ k) _) (measure_mono_ae (t :=
      small k ∪ big k .value ∪ big k .out) ?_)).trans
  · exact (measureReal_union_le _ _).trans (add_le_add ((measureReal_union_le _ _).trans
      (add_le_add le_rfl (attn_operator_tail (s := s k) r v hv _ .value)))
      (attn_operator_tail (s := s k) r v hv _ .out))
  filter_upwards [initialized_ae (s k) r v] with θ fixed
  intro failed; by_contra outside; apply failed
  exact ⟨le_of_not_gt fun miss ↦ outside (Or.inl (Or.inl miss)),
    attention_movement_upper r θ (sl k) (u k)
        (l k) rate.1 (rate.2.trans (min_le_left ..)) he hf h₁ h₂ fixed cp
      (le_of_not_gt fun hit ↦ outside (Or.inl (Or.inr hit)))
          (le_of_not_gt fun hit ↦ outside (Or.inr hit))⟩

end JaxHPLean.Transformer.BranchSignal
