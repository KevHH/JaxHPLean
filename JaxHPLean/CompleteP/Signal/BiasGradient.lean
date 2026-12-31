/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.BranchReadout
public import JaxHPLean.CompleteP.Signal.FeatureJacobian
public import JaxHPLean.CompleteP.Signal.ReadoutProjection

/-! Mean-square comparison of actual supervised gradients in any selected
branch and the final MLP, on the same single-token binary training example. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory
open scoped NNReal
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- Loss gradient in output bias `i`, scaled by the depth ratio and channel count. -/
def scaledBiasGrad (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (g : ResidualGroup S)
    (i : Channel S) (θ : Weights S) :=
  (depthRatio r S * Fintype.card (Channel S)) *
    gradient (fun w ↦
        loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ 0)) θ (outputBias g i)

/-- At initialization the final MLP's scaled gradient in output bias `i` is `-q` times the
bracket below. Here `m` is the binary margin and `q` the softmax probability of class 1, the wrong
class. The bracket is `depthRatio · N` times the derivative of the margin in that bias, written
through the final normalization. -/
theorem final_scaledBiasGrad (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (fixed : initialized θ = θ) (i : Channel S) :
    let x := terminalInput r θ sl u
    let Z := Real.sqrt (LayerNorm.cov x x + r.normEps)
    let m := binaryMargin r θ sl u
    let q := Real.exp (-m) / (1 + Real.exp (-m))
    scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ =
      -(q * (r.baseWidth * LayerNorm.center (classDifference θ) i / Z -
        m * LayerNorm.center x i / Z ^ 2)) := by
  have grad := final_bias_gradient r θ sl u (fun j ↦ (congrFun fixed (.gain .final j)).symm)
    (fun j ↦ (congrFun fixed (.shift .final j)).symm) i
  dsimp only at grad
  rw [neg_mul] at grad
  exact neg_eq_iff_eq_neg.mp grad

theorem scaledBiasGrad_continuous (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (g : ResidualGroup S)
    (i : Channel S) :
    Continuous (scaledBiasGrad r sl u g i) := by
  unfold scaledBiasGrad
  apply Continuous.const_mul
  exact gradient_continuous (loss_contDiff (s := S) (B := 1) (T := 1) r sl (fun _ _ ↦ u)
      (fun _ _ ↦ 0)) (outputBias g i)

private theorem scaledBiasGrad_contrast (r : Recipe) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    (i : Channel S) (θ : Weights S) :
    let q := Real.exp (-binaryMargin r θ sl u) / (1 + Real.exp (-binaryMargin r θ sl u))
    scaledBiasGrad r sl u g i θ = -(depthRatio r S * r.baseWidth) * q *
      (∑ k, featureColumn r sl u g i θ k * (θ (.readout 0 k) - θ (.readout 1 k))) := by
  let a := CompleteP.multiplier (widthRatio r S) (depthRatio r S) .unembeddingForward
  let N := (Fintype.card (Channel S) : ℝ)
  have scale : N * a = r.baseWidth :=
      by simp [N, a, CompleteP.multiplier, widthRatio, Channel]; field_simp
  have margin : gradient (fun w ↦ binaryMargin r w sl u) θ (outputBias g i) =
      a * (∑ k, θ (.readout 0 k) * featureColumn r sl u g i θ k) - a *
          (∑ k, θ (.readout 1 k) * featureColumn r sl u g i θ k) :=
    ((logit_bias_deriv r θ sl (fun _ : Fin 1 ↦ u) 0 g i 0).sub
      (logit_bias_deriv r θ sl (fun _ : Fin 1 ↦ u) 0 g i 1)).deriv
  simp only [scaledBiasGrad, singleton_loss_gradient, margin, mul_sub, Finset.sum_sub_distrib]
  rw [← scale]
  simp_rw [mul_comm (featureColumn r sl u g i θ _)]
  dsimp only [N]
  ring

/-- Test the actual binary loss gradient against a measurable direction
chosen without either readout row. The input estimate is the Jacobian
error of precisely that direction. -/
theorem gradient_drift_of_columns (r : Recipe) (v : ℝ≥0) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    (w : Weights S → Channel S → ℝ) (mw : Measurable w)
    (fresh : ∀ word, Ignores (Set.range (Parameter.readout word)) w) {H : ℝ}
    (inp : MeanBounds (standardLaw S r v)
      (fun θ ↦ meanSquare (∑ i, w θ i • (column r sl u g i θ - seed r i))) 0 H) :
    MeanBounds (standardLaw S r v)
      (fun θ ↦ (∑ i, w θ i * (scaledBiasGrad r sl u g i θ -
          scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ)) ^ 2) 0
      (4 * (depthRatio r S * r.baseWidth) ^ 2 * (v : ℝ) * Fintype.card (Channel S) * H /
          r.normEps) := by
  let μ := standardLaw S r v
  let last := ResidualGroup.mlp (finalLayer S)
  let y := fun θ k ↦ ∑ i, w θ i * (featureColumn r sl u g i θ k - featureColumn r sl u last i θ k)
  let e := fun θ ↦ meanSquare (∑ i, w θ i • (column r sl u g i θ - seed r i))
  let N := (Fintype.card (Channel S) : ℝ)
  let D := depthRatio r S
  let B := (r.baseWidth : ℝ)
  have cm (b : ResidualGroup S) (i k : Channel S) :
      Continuous (fun θ ↦ featureColumn r sl u b i θ k) :=
    gradient_continuous (contDiff_feature (s := S) r sl (fun _ : Fin 1 ↦ u) 0 k) (outputBias b i)
  have my : Measurable y := Measurable.of_eval fun k ↦ Finset.measurable_sum _ fun i _ ↦
    ((measurable_pi_apply i).comp mw).mul ((cm g i k).sub (cm last i k)).measurable
  have ey : ∀ᵐ θ ∂μ, meanSquare (y θ) ≤ e θ / r.normEps := by
    filter_upwards [initialized_ae S r v] with θ fixed
    dsimp only [y, e, last]
    exact feature_direction_meanSquare (s := S) r sl u g θ fixed (w θ)
  have ie : Integrable e μ := inp.integrable
  have hd : Integrable (fun θ ↦ e θ / r.normEps) μ := ie.div_const _
  have iy : Integrable (fun θ ↦ meanSquare (y θ)) μ := by
    apply hd.mono' (by unfold meanSquare average; fun_prop)
    filter_upwards [ey] with θ hh
    simpa only [Real.norm_eq_abs, abs_of_nonneg (meanSquare_nonneg _)] using hh
  have meanSquareBound : (∫ θ, meanSquare (y θ) ∂μ) ≤ H / r.normEps := by
    apply (integral_mono_ae iy hd ey).trans
    rw [integral_div]; exact div_le_div_of_nonneg_right inp.upper r.normEps_pos.le
  let row := fun (word : Token S) (θ : Weights S) ↦ ∑ k, y θ k * θ (.readout word k)
  have proj (word : Token S) : HasMean μ (fun θ ↦ (row word θ) ^ 2)
      ((v : ℝ) * N * (∫ θ, meanSquare (y θ) ∂μ)) := by
    apply readout_projection r v word y my _ iy
    intro θ ζ agree; funext k
    have fr (i : Channel S) (b : ResidualGroup S) : featureColumn r sl u b i θ k =
        featureColumn r sl u b i ζ k := by
      apply (feature_ignores_row r sl (fun _ : Fin 1 ↦ u) 0 k word).gradient _ θ ζ agree
      cases b <;> simp [outputBias, Set.mem_range]
    dsimp only [y]
    rw [fresh word θ ζ agree]
    exact Finset.sum_congr rfl fun i _ ↦ by rw [fr i g, fr i last]
  let C := 2 * (D * B) ^ 2
  let obs := fun θ ↦
    (∑ i, w θ i * (scaledBiasGrad r sl u g i θ - scaledBiasGrad r sl u last i θ)) ^ 2
  have cap (θ) : obs θ ≤ C * ((row 0 θ) ^ 2 + (row 1 θ) ^ 2) := by
    let q := Real.exp (-binaryMargin r θ sl u) / (1 + Real.exp (-binaryMargin r θ sl u))
    have q0 : 0 ≤ q := by dsimp [q]; positivity
    have q1 : q ≤ 1 := (div_le_one (by positivity)).mpr (by linarith)
    let col := fun i k ↦ featureColumn r sl u g i θ k - featureColumn r sl u last i θ k
    have sep (i) : scaledBiasGrad r sl u g i θ - scaledBiasGrad r sl u last i θ =
        -(D * B) * q * (∑ k, col i k * (θ (.readout 0 k) - θ (.readout 1 k))) := by
      rw [scaledBiasGrad_contrast, scaledBiasGrad_contrast, ← mul_sub, ← Finset.sum_sub_distrib]
      congr 1
      exact Finset.sum_congr rfl fun k _ ↦ (sub_mul ..).symm
    have dot : (∑ i, w θ i * (∑ k, col i k * (θ (.readout 0 k) - θ (.readout 1 k)))) = row 0 θ -
        row 1 θ := by
      simp only [Finset.mul_sum]
      rw [Finset.sum_comm]
      dsimp only [row, y]
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro k _
      simp only [Finset.sum_mul, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ ↦ by dsimp [col]; ring
    have alg : (∑ i, w θ i * (scaledBiasGrad r sl u g i θ - scaledBiasGrad r sl u last i θ)) =
        -(D * B) * q * (row 0 θ - row 1 θ) := by
      rw [← dot, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ ↦ by rw [sep]; ring
    dsimp only [obs, C]; rw [alg, mul_pow, mul_pow, neg_sq]
    have qsq : q ^ 2 ≤ 1 := by simpa using pow_le_pow_left₀ q0 q1 2
    calc (D * B) ^ 2 * q ^ 2 * (row 0 θ - row 1 θ) ^ 2 ≤
        (D * B) ^ 2 * 1 * (row 0 θ - row 1 θ) ^ 2 := by gcongr
         _ ≤ _ := by nlinarith [mul_nonneg (sq_nonneg (D * B)) (sq_nonneg (row 0 θ + row 1 θ))]
  have ih := ((proj 0).1.add (proj 1).1).const_mul C
  have io : Integrable obs μ := by
    have meas : Measurable obs := (Finset.measurable_sum _ fun i _ ↦
        ((measurable_pi_apply i).comp mw).mul ((scaledBiasGrad_continuous r sl u g i).sub
          (scaledBiasGrad_continuous r sl u last i)).measurable).pow_const 2
    apply ih.mono' meas.aestronglyMeasurable
    apply Filter.Eventually.of_forall; intro θ
    change ‖obs θ‖ ≤ _
    rw [Real.norm_eq_abs, abs_of_nonneg (show 0 ≤ obs θ from sq_nonneg _)]
    exact cap θ
  refine ⟨io, integral_nonneg (fun _ ↦ sq_nonneg _), (integral_mono io ih cap).trans ?_⟩
  change (∫ θ, C * ((row 0 θ) ^ 2 + (row 1 θ) ^ 2) ∂μ) ≤ _
  rw [integral_const_mul, integral_add (proj 0).1 (proj 1).1, (proj 0).2, (proj 1).2]
  calc C * ((v : ℝ) * N * (∫ θ, meanSquare (y θ) ∂μ) + v * N * (∫ θ, meanSquare (y θ) ∂μ)) ≤
      C * ((v : ℝ) * N * (H / r.normEps) + v * N * (H / r.normEps)) := by
        have cp : 0 ≤ C := by dsimp [C]; positivity
        have np : 0 ≤ N := Nat.cast_nonneg _
        gcongr
       _ = _ := by dsimp only [C, D, N, B]; ring

/-- Uniform in width, chosen coordinate, and branch position. -/
theorem gradient_drift (r : Recipe) (v : ℝ≥0) (sl : Fin h → ℝ) (u : Token S) (g : ResidualGroup S)
    (i : Channel S) :
    MeanBounds (standardLaw S r v)
      (fun θ ↦ (scaledBiasGrad r sl u g i θ -
        scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ) ^ 2) 0
      ((4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps) *
          (Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (L : ℝ)) - 1)) := by
  let N := (Fintype.card (Channel S) : ℝ)
  let D := depthRatio r S
  let Δ := Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (L : ℝ)) - 1
  have inp := column_drift (s := S) r v sl u g i
  have b := gradient_drift_of_columns r v sl u g (fun _ ↦ Pi.single i 1) measurable_const
    (fun _ _ _ _ ↦ rfl) (H := Δ * meanSquare (seed r i)) (by
      simpa [Pi.single_apply, ite_smul] using! inp)
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have dp : 0 < D := depthRatio_pos r S
  have se : meanSquare (seed (s := S) r i) = (1 / D) ^ 2 / N :=
      by simp [meanSquare, average, seed, D, N, Pi.single_apply, mul_ite]
  rw [se] at b
  have same : 4 * (D * r.baseWidth) ^ 2 * (v : ℝ) * N * (Δ * ((1 / D) ^ 2 / N)) / r.normEps =
      (4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps) * Δ := by field_simp
  rw [same] at b
  simpa [Pi.single_apply, ite_mul, Δ] using b

end JaxHPLean.Transformer.BranchSignal
