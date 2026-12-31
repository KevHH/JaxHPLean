/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.LayerNorm
public import JaxHPLean.CompleteP.Initialization.TransformerStack

/-! Trace the full-output Taylor error through the final normalization.
An update to one residual group leaves the learned readout, final gains
and shifts fixed. No independence between these weights and the update
direction is required. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
variable {s : Shape} {T : ℕ}

/-- Readout row with the learned final LayerNorm gains absorbed. -/
def effectiveReadout (θ : Weights s) (word : Token s) (i : Channel s) :=
  θ (.readout word i) * θ (.gain .final i)

theorem effectiveReadout_unit (θ : Weights s) (word : Token s)
    (gain : ∀ i, θ (.gain .final i) = 1) :
    effectiveReadout θ word = fun i ↦ θ (.readout word i) := by
  funext i; simp only [effectiveReadout, gain, mul_one]

theorem logit_eq_score (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) (word : Token s) :
    let x := streamAt r θ sl tokens (layerGroups (List.finRange _)) t
    logits r θ sl tokens t word = (r.baseWidth : ℝ) *
        (LayerNorm.score r.normEps (effectiveReadout θ word) x +
      average (fun i ↦ θ (.readout word i) * θ (.shift .final i))) := by
  let x := streamAt r θ sl tokens (layerGroups (List.finRange _)) t
  let W := fun i ↦ θ (.readout word i)
  have feat (i) : W i * features r θ sl tokens t i =
      effectiveReadout θ word i * (LayerNorm.center x i /
          Real.sqrt (LayerNorm.cov x x + r.normEps)) + W i * θ (.shift .final i) := by
    rw [features_stream]
    simp only [normalize, effectiveReadout, LayerNorm.center, LayerNorm.cov, W, x, ← sq]
    ring
  change CompleteP.multiplier _ _ .unembeddingForward * (∑ i, W i * features r θ sl tokens t i) = _
  rw [LayerNorm.score_eq]
  simp only [feat, Finset.sum_add_distrib, average, CompleteP.multiplier, widthRatio, Channel,
    Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, W]
  field_simp
  ring

/-- Compare the actual logit remainder to the downstream derivative acting
on the terminal-stream remainder. The error is quadratic in the *finite*
terminal displacement, with a constant uniform over width and depth. -/
theorem logit_remainder_projection (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) (g : ResidualGroup s) (word : Token s) :
    let path := groupPath g θ next
    let stream := fun a ↦ streamAt r (path a) sl tokens (layerGroups (List.finRange _)) t
    let out := fun a ↦ logits r (path a) sl tokens t
    let w := effectiveReadout θ word
    let A := fderiv ℝ (LayerNorm.score r.normEps w) (stream 0)
    |remainder out word - (r.baseWidth : ℝ) * A (remainder stream)| ≤
      (r.baseWidth : ℝ) * 3 * Real.sqrt (meanSquare w) * meanSquare (netChange stream) /
          r.normEps := by
  let path := groupPath g θ next
  let stream := fun a ↦ streamAt r (path a) sl tokens (layerGroups (List.finRange _)) t
  let out := fun a ↦ logits r (path a) sl tokens t
  let w := effectiveReadout θ word
  let S := LayerNorm.score r.normEps w
  let A := fderiv ℝ S (stream 0)
  let B := (r.baseWidth : ℝ)
  let shift := average (fun i ↦ θ (.readout word i) * θ (.shift .final i))
  have shape (a) : out a word = B * (S (stream a) + shift) := by
    rw [show out a word = _ from logit_eq_score r (path a) sl tokens t word]
    rfl
  have dst : HasDerivAt stream (tangent stream) 0 := by
    apply hasDerivAt_pi.mpr; intro i
    have diff := (streamAt_contDiff r sl tokens (layerGroups (List.finRange _)) t i).differentiable
      (by decide) θ
    exact (group_deriv g θ next diff).differentiableAt.hasDerivAt
  have ds := (LayerNorm.score_differentiable r.normEps_pos w (stream 0)).hasFDerivAt.comp_hasDerivAt
    0 dst
  have linear : tangent out word = B * A (tangent stream) := by
    unfold tangent
    simp_rw [shape]
    exact ((ds.add_const shift).const_mul B).deriv
  have alg : remainder out word - B * A (remainder stream) = B *
      (S (stream 1) - S (stream 0) - A (stream 1 - stream 0)) := by
    change (out 1 word - out 0 word - tangent out word) - B *
        A (netChange stream - tangent stream) = _
    rw [shape, shape, linear, map_sub]; change _ - B * (A (stream 1 - stream 0) - _) = _; ring
  change |remainder out word - B * A (remainder stream)| ≤ _
  rw [alg, abs_mul, abs_of_nonneg (by dsimp [B]; positivity : 0 ≤ B)]
  exact (mul_le_mul_of_nonneg_left (LayerNorm.score_taylor r.normEps_pos w (stream 0) (stream 1))
    (by dsimp [B]; positivity : 0 ≤ B)).trans_eq (by
      change B * (3 * Real.sqrt (meanSquare w) * meanSquare (stream 1 - stream 0) / r.normEps) =
        B * 3 * Real.sqrt (meanSquare w) * meanSquare (stream 1 - stream 0) / r.normEps
      ring)

end JaxHPLean.Transformer

namespace JaxHPLean.Transformer.BranchSignal
theorem binary_difference (z : Fin 2 → ℝ) : |z 0 - z 1| ≤ 2 * rms z := by
  have eq := rms_sq z
  simp only [meanSquare, average, Fin.sum_univ_two, Fintype.card_fin, Nat.cast_ofNat] at eq
  apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg (by norm_num) (Real.sqrt_nonneg _))).mp
  rw [sq_abs]; change (z 0 - z 1) ^ 2 ≤ (2 * rms z) ^ 2; nlinarith only [eq, sq_nonneg (z 0 + z 1)]

/-- A nonzero logit tangent together with global boundedness makes the
finite model genuinely nonlinear even on the line of the selected update. -/
def nonlinearLogitPath (out : ℝ → Fin 2 → ℝ) : Prop :=
  ∃ a j, out a j ≠ out 0 j + a * tangent out j

theorem bounded_margin_nonlinear (out : ℝ → Fin 2 → ℝ) (C : ℝ)
    (bound : ∀ a, |out a 0 - out a 1| ≤ C) (slope : 0 < tangent out 0 - tangent out 1) :
    nonlinearLogitPath out := by
  by_contra affine
  have eq : ∀ a j, out a j = out 0 j + a * tangent out j := by
    intro a j; by_contra h; exact affine ⟨a, j, h⟩
  let m := out 0 0 - out 0 1
  let t := tangent out 0 - tangent out 1
  let a := (C - m + 1) / t
  have high := (le_abs_self _).trans (bound a)
  rw [eq a 0, eq a 1] at high
  have identity : a * t = C - m + 1 := div_mul_cancel₀ _ slope.ne'
  change a * (tangent out 0 - tangent out 1) = C - (out 0 0 - out 0 1) + 1 at identity
  linarith only [high, identity]

end JaxHPLean.Transformer.BranchSignal
