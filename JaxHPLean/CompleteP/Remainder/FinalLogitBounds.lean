/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Remainder.LogitRemainder
public import JaxHPLean.CompleteP.Model.BinaryHead
public import JaxHPLean.CompleteP.Signal.Incoming
public import JaxHPLean.CompleteP.Signal.FeatureJacobian

/-! Exact comparison of the last MLP's full-output remainder to its
local remainder projected through the frozen final normalization and
readout. All inequalities refer to the actual finite parameter change. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix
variable {s : Shape} {T : ℕ}

private theorem final_group_cut (s : Shape) :
    layerGroups (List.finRange (s.layers : ℕ)) =
        beforeGroup (.mlp (finalLayer s)) ++ [.mlp (finalLayer s)] := by
  obtain ⟨past, whole, _, early⟩ := final_layer_groups s
  have before : beforeGroup (.mlp (finalLayer s)) = past ++ [.attention (finalLayer s)] := by
    unfold beforeGroup; rw [whole, List.takeWhile_append_of_pos (by
      intro b hb; simpa using fun e : b = .mlp (finalLayer s) ↦ early (e ▸ hb))]
    simp
  rwa [before]

/-- Only the final MLP acts on its fixed incoming stream after this cut. -/
theorem final_mlp_stream_path (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) (a : ℝ) :
    let g := ResidualGroup.mlp (finalLayer s)
    let p := groupPath g θ next a
    let x := incoming r θ sl tokens g
    ∀ i, streamAt r p sl tokens (layerGroups (List.finRange _)) t i =
      x t i + (1 / depthRatio r s) * rawBranch r g p sl x t i := by
  intro g p x i
  have same : incoming r p sl tokens g = x :=
    incoming_congr r p θ sl tokens g (fun q h ↦ by simp [p, groupPath, h])
  rw [final_group_cut]
  simp only [streamAt, List.foldl_append, List.foldl_cons, List.foldl_nil]
  change residualBranch r g p sl (incoming r p sl tokens g) t i = _
  rw [same]; rfl

/-- Compute the final logit nonlinearity in pre-residual units. After the
projection of the MLP's own Taylor remainder, the only remaining term is
bounded by a constant times squared local movement divided by the depth ratio. -/
theorem final_mlp_logit_projection (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) (word : Token s) :
    let g := ResidualGroup.mlp (finalLayer s)
    let D := depthRatio r s
    let path := groupPath g θ next
    let f := fun a ↦ rawBranch r g (path a) sl (incoming r θ sl tokens g) t
    let out := fun a ↦ logits r (path a) sl tokens t
    let x := streamAt r θ sl tokens (layerGroups (List.finRange _)) t
    let w := effectiveReadout θ word
    let A := fderiv ℝ (LayerNorm.score r.normEps w) x
    |D * remainder out word - (r.baseWidth : ℝ) * A (remainder f)| ≤
      (3 * r.baseWidth * Real.sqrt (meanSquare w) / r.normEps) * meanSquare (netChange f) / D := by
  let g := ResidualGroup.mlp (finalLayer s)
  let D := depthRatio r s
  let B := (r.baseWidth : ℝ)
  let path := groupPath g θ next
  let x := incoming r θ sl tokens g
  let f := fun a ↦ rawBranch r g (path a) sl x t
  let out := fun a ↦ logits r (path a) sl tokens t
  let h := fun a ↦ streamAt r (path a) sl tokens (layerGroups (List.finRange _)) t
  let w := effectiveReadout θ word
  let A := fderiv ℝ (LayerNorm.score r.normEps w) (h 0)
  have dp : 0 < D := depthRatio_pos r s
  have zero : path 0 = θ := by funext p; simp [path, groupPath]
  have cut (a i) : h a i = x t i + (1 / D) * f a i := final_mlp_stream_path r θ next sl tokens t a i
  have net : netChange h = (1 / D) • netChange f := by
    ext i; simp only [netChange, cut, Pi.smul_apply, smul_eq_mul]; ring
  have remn : remainder h = (1 / D) • remainder f := by
    have tan (i) : tangent h i = (1 / D) * tangent f i := by
      unfold tangent; simp_rw [cut]; exact (deriv_const_add _).trans (deriv_const_mul_field ..)
    ext i; change netChange h i - tangent h i = (1 / D) * (netChange f i - tangent f i)
    rw [net, tan]; simp only [Pi.smul_apply, smul_eq_mul, mul_sub]
  have en : meanSquare (netChange h) = (1 / D) ^ 2 * meanSquare (netChange f) := by
    rw [net]; simp only [meanSquare, average, Pi.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum,
        mul_div_assoc]
  have b := logit_remainder_projection r θ next sl tokens t g word
  change |remainder out word - B * A (remainder h)| ≤ B * 3 * Real.sqrt (meanSquare w) *
      meanSquare (netChange h) / r.normEps at b
  rw [en, remn, map_smul, smul_eq_mul] at b
  have base : h 0 = streamAt r θ sl tokens (layerGroups (List.finRange _)) t :=
      by simp only [h, zero]
  change |D * remainder out word - B * fderiv ℝ (LayerNorm.score r.normEps w) _ (remainder f)| ≤ _
  rw [← base]
  change |D * remainder out word - B * A (remainder f)| ≤ 3 * B * Real.sqrt (meanSquare w) /
      r.normEps * meanSquare (netChange f) / D
  rw [show D * remainder out word - B * A (remainder f) =
      D * (remainder out word - B * ((1 / D) * A (remainder f))) by field_simp,
    abs_mul, abs_of_pos dp]
  exact (mul_le_mul_of_nonneg_left b dp.le).trans_eq (by field_simp)

/-- Full logit error in terms of the two directly measurable MLP changes.
The linear projection of the local remainder can have either sign. -/
theorem final_mlp_logit_error (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) {H : ℝ}
    (head : ∀ word, rms (effectiveReadout θ word) ≤ H) :
    let g := ResidualGroup.mlp (finalLayer s)
    let D := depthRatio r s
    let path := groupPath g θ next
    let f := fun a ↦ rawBranch r g (path a) sl (incoming r θ sl tokens g) t
    let out := fun a ↦ logits r (path a) sl tokens t
    D * rms (remainder out) ≤ (r.baseWidth : ℝ) * H *
      (2 * rms (remainder f) / Real.sqrt r.normEps + 3 * meanSquare (netChange f) /
          (r.normEps * D)) := by
  let g := ResidualGroup.mlp (finalLayer s)
  let D := depthRatio r s
  let B := (r.baseWidth : ℝ)
  let path := groupPath g θ next
  let f := fun a ↦ rawBranch r g (path a) sl (incoming r θ sl tokens g) t
  let out := fun a ↦ logits r (path a) sl tokens t
  let x := streamAt r θ sl tokens (layerGroups (List.finRange _)) t
  let E := meanSquare (netChange f)
  let bound := B * H * (2 * rms (remainder f) / Real.sqrt r.normEps + 3 * E / (r.normEps * D))
  have bp : 0 ≤ B := Nat.cast_nonneg _
  have dp : 0 < D := depthRatio_pos r s
  have hp : 0 ≤ H := (Real.sqrt_nonneg _).trans (head 0)
  have ep : 0 ≤ E := by change 0 ≤ meanSquare (netChange f); rw [← rms_sq]; positivity
  have nn : 0 ≤ bound := by dsimp only [bound, rms]; positivity [r.normEps_pos]
  have pt (word : Token s) : |D * remainder out word| ≤ bound := by
    let w := effectiveReadout θ word
    let q := B * fderiv ℝ (LayerNorm.score r.normEps w) x (remainder f)
    have proj := final_mlp_logit_projection r θ next sl tokens t word
    have err : |D * remainder out word - q| ≤ (3 * B * H / r.normEps) * E / D := by
      apply proj.trans
      change 3 * B * rms w / r.normEps * E / D ≤ _
      gcongr <;> first | exact head word | exact r.normEps_pos.le
    have lin := LayerNorm.score_slope_bound r.normEps_pos w x (remainder f)
    have slope : |q| ≤ B * (2 * H * rms (remainder f) / Real.sqrt r.normEps) := by
      simp only [q, abs_mul, abs_of_nonneg bp]
      apply mul_le_mul_of_nonneg_left (lin.trans _) bp
      change 2 * rms w * rms (remainder f) / Real.sqrt r.normEps ≤ _
      gcongr <;> first | exact head word | exact Real.sqrt_nonneg _
    have lift := abs_add_le (D * remainder out word - q) q
    rw [sub_add_cancel] at lift
    apply lift.trans ((add_le_add err slope).trans_eq _)
    dsimp only [bound]; ring
  have upper := rms_sup (fun word ↦ D * remainder out word) nn pt
  rwa [rms_scale, abs_of_pos dp] at upper

end JaxHPLean.Transformer.BranchSignal
