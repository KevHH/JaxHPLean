/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.LocalSensitivity
public import JaxHPLean.CompleteP.Signal.InteriorTraining
public import JaxHPLean.CompleteP.Signal.FinalResponse

/-! A quantitative lower bound for the *local residual-stream tangent*
of any whole branch, including its learned normalization parameters. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- The unscaled branch `g` on the first token, a fraction `a` of the way from initialization
to the first AdamW step, with only the weights of `g` moving and the incoming stream held at
its initial value. Its `netChange`, `tangent` and `remainder` are the Eq. 4 quantities of the
branch. -/
def branchPath (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) (g : ResidualGroup S)
    (η ε finalε β₁ β₂ : ℝ) (a : ℝ) :=
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) g
  rawBranch r g (groupPath g θ (singletonStep r θ sl u η ε finalε β₁ β₂) a) sl x 0

/-- At unit gains and zero shifts, the scaled output-bias gradient of the last MLP has mean
square at most `N₀² · meanSquare (classDifference θ) / ε`. The gradient is the softmax weight
times `N₀` times the final LayerNorm's derivative applied to the readout contrast
(`final_bias_gradient`), and that derivative multiplies mean squares by at most `1 / ε`
(`LayerNorm.push_meanSquare`). -/
private theorem final_gradient_meanSquare (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ)
    (u : Token S)
    (fixed : initialized θ = θ) :
    meanSquare (fun i ↦ scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ) ≤
      (r.baseWidth : ℝ) ^ 2 * meanSquare (classDifference θ) / r.normEps := by
  let B := (r.baseWidth : ℝ)
  let w := classDifference θ
  let x := terminalInput r θ sl u
  let m := binaryMargin r θ sl u
  let q := Real.exp (-m) / (1 + Real.exp (-m))
  let Z := Real.sqrt (LayerNorm.cov x x + r.normEps)
  have gain (i) := (congrFun fixed (.gain .final i)).symm
  have shift (i) := (congrFun fixed (.shift .final i)).symm
  have margin : m = B * LayerNorm.cov x w / Z := by
    rw [show m = _ from binary_margin_score r θ sl u gain shift]
    simp only [LayerNorm.score, LayerNorm.cov, x, w, B, Z,
        mul_div_assoc]; congr 3; apply funext; intro j; ring
  have zp : 0 < Z :=
      Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (LayerNorm.cov_self_nonneg _) r.normEps_pos)
  have eq (i) : scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ = (-q * B) *
      LayerNorm.push r.normEps x w i := by
    rw [final_scaledBiasGrad r θ sl u fixed i]
    change -(q * (B * LayerNorm.center w i / Z - m * LayerNorm.center x i / Z ^ 2)) = _
    rw [margin]
    change -(q * (B * LayerNorm.center w i / Z - B * LayerNorm.cov x w / Z * LayerNorm.center x i /
        Z ^ 2)) =
      (-q * B) * (LayerNorm.center w i / Z - LayerNorm.cov x w * LayerNorm.center x i / Z ^ 3)
    field_simp
  have q0 : 0 ≤ q := by dsimp [q]; positivity
  have q1 : q ≤ 1 := (div_le_one (by positivity)).mpr (by linarith)
  have fac : (-q * B) ^ 2 ≤ B ^ 2 := by
    rw [mul_pow, neg_sq]; simpa using mul_le_mul_of_nonneg_right (pow_le_pow_left₀ q0 q1 2)
        (sq_nonneg B)
  simp_rw [eq]
  rw [scale_square (-q * B) (LayerNorm.push r.normEps x w)]
  simpa only [mul_div_assoc] using
    mul_le_mul fac (LayerNorm.push_meanSquare r.normEps_pos x w) (meanSquare_nonneg _) (sq_nonneg B)

/-- Typical readout rows and a small gradient error bound the scaled bias gradient’s mean square. -/
private theorem gradient_meanSquare (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    {v : ℝ} (fixed : initialized θ = θ) (head : ∀ j, meanSquare (fun i ↦ θ (.readout j i)) ≤ 2 * v)
    (small : gradientError r sl u g θ ≤ 1) :
    meanSquare (fun i ↦ scaledBiasGrad r sl u g i θ) ≤
      2 + 16 * v * r.baseWidth ^ 2 / r.normEps := by
  let last := ResidualGroup.mlp (finalLayer S)
  have diff := FinalSignal.classDifference_meanSquare θ (head 0) (head 1)
  have le := (square_comparison (fun i ↦ scaledBiasGrad r sl u g i θ) (fun i ↦
      scaledBiasGrad r sl u last i θ)).1
  change _ ≤ 2 * meanSquare _ + 2 * gradientError r sl u g θ at le
  have bound := (final_gradient_meanSquare r θ sl u fixed).trans
    (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left diff (sq_nonneg _)) r.normEps_pos.le)
  change meanSquare (fun i ↦ scaledBiasGrad r sl u last i θ) ≤ _ at bound
  apply le.trans
  calc _ ≤ 2 * ((r.baseWidth : ℝ) ^ 2 * (8 * v) / r.normEps) + 2 * 1 := by gcongr
       _ = _ := by ring

/-- Signed local pairing between the full raw branch tangent and its
normalized supervised output-bias gradient. -/
theorem branch_pairing (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    (η ε finalε β₁ β₂ : ℝ) :
    depthRatio r S * groupLossSlope (B := 1) (T := 1) r θ sl (fun _ _ ↦ u)
        (fun _ _ ↦ 0) g η ε finalε β₁ β₂ =
      average (fun i ↦ tangent (branchPath r θ sl u g η ε finalε β₁ β₂) i *
          scaledBiasGrad r sl u g i θ) := by
  let z := tangent (branchPath r θ sl u g η ε finalε β₁ β₂)
  let G := fun i ↦ scaledBiasGrad r sl u g i θ
  let slope := groupLossSlope (B := 1) (T := 1) r θ sl (fun _ _ ↦ u)
      (fun _ _ ↦ 0) g η ε finalε β₁ β₂
  have chain := loss_slope_at_branch r θ (singletonStep r θ sl u η ε finalε β₁ β₂) sl u 0 g
  change depthRatio r S * slope = average (fun i ↦ z i * G i)
  change slope =
      ∑ i, z i * gradient (fun w ↦
          loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ 0)) θ (outputBias g i) at chain
  rw [chain]; dsimp only [G, scaledBiasGrad, average]
  have np : (Fintype.card (Channel S) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  field_simp
  simp only [Finset.mul_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl; intro i _; ring

theorem local_tangent_of_mass (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    {η ε finalε β₁ β₂ m U : ℝ} (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1)
        (h₂ : β₂ < 1)
    (hm : 0 < m) (hu : 0 < U)
    (mass : m ≤ biasMass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) g)
    (cap : meanSquare (fun i ↦ scaledBiasGrad r sl u g i θ) ≤ U) :
    η * (m ^ 2 / (m + ε * r.baseWidth) / Real.sqrt U) ≤
        Real.sqrt (meanSquare (tangent (branchPath r θ sl u g η ε finalε β₁ β₂))) := by
  let z := tangent (branchPath r θ sl u g η ε finalε β₁ β₂)
  let G := fun i ↦ scaledBiasGrad r sl u g i θ
  let slope := groupLossSlope (B := 1) (T := 1) r θ sl (fun _ _ ↦ u)
      (fun _ _ ↦ 0) g η ε finalε β₁ β₂
  have adj := branch_pairing r θ sl u g η ε finalε β₁ β₂
  change depthRatio r S * slope = average (fun i ↦ z i * G i) at adj
  have cauchy : (average (fun i ↦ z i * G i)) ^ 2 ≤ meanSquare z * meanSquare G := by
    simp only [average, meanSquare, div_pow, div_mul_div_comm, ← sq]
    exact div_le_div_of_nonneg_right (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ z G) (sq_nonneg _)
  have nn := meanSquare_nonneg z
  have lp := FinalSignal.loss_of_mass r θ sl u g hr he hf h₁ h₂ hm.le mass
  change _ ≤ depthRatio r S * (-slope) at lp
  rw [mul_neg, adj] at lp
  have nonneg : 0 ≤ η * m ^ 2 / (m + ε * r.baseWidth) := by positivity
  have squared := (pow_le_pow_left₀ nonneg lp 2).trans (by simpa only [neg_sq] using cauchy)
  have upper := Real.sqrt_le_sqrt (squared.trans (mul_le_mul_of_nonneg_left cap nn))
  rw [Real.sqrt_sq nonneg, Real.sqrt_mul nn] at upper
  rw [show η * (m ^ 2 / (m + ε * r.baseWidth) / Real.sqrt U) =
      (η * m ^ 2 / (m + ε * r.baseWidth)) / Real.sqrt U by ring,
    div_le_iff₀ (Real.sqrt_pos.mpr hu)]
  exact upper

/-- For a preselected whole branch, the bias-gradient mass stays above m and its
scaled second moment stays below U on the same high-probability event. The
event depends only on the initialization, uniformly in subsequent rate choices. -/
theorem gaussian_local_control (r : Recipe) (v : ℝ≥0) (hv : 0 < v) :
    ∃ m > (0 : ℝ), ∃ U > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2)
        (g : (k : ℕ) → ResidualGroup (binaryShape (heads k) (dims k) (layers k))),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | biasMass (B := 1) (T := 1) r θ (sl k) (fun _ _ ↦ u k) (fun _ _ ↦ 0) (g k) < m ∨
          U < meanSquare (fun i ↦ scaledBiasGrad r (sl k) (u k) (g k) i θ)}) atTop (𝓝 0) := by
  obtain ⟨p, hp, a, ha, c, _, lim⟩ := gaussian_interior_training r v hv one_pos one_pos one_pos
    (show (0 : ℝ) < 1 by norm_num) (show (0 : ℝ) < 1 by norm_num)
  let U := 2 + 16 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps
  refine ⟨a * p, mul_pos ha hp, U, by unfold U; positivity [r.normEps_pos], ?_⟩
  intro heads dims layers wide deep sl u g
  let shape := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (shape k) r v
  let E := fun k ↦ {θ | 1 ≤ gradientError r (sl k) (u k) (g k) θ}
  have rows := FinalSignal.row_tail_tendsto r v hv wide
  have dev : Tendsto (fun k ↦ (μ k).real (E k)) atTop (𝓝 0) :=
    gradient_error_tendsto r v one_pos deep sl u g
  have both := rareUnion (lim heads dims layers wide deep sl u g) dev
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (rareUnion (rareUnion both (rows 0)) (rows 1))
  intro k
  refine ENNReal.toReal_mono (measure_ne_top (μ k) _) (measure_mono_ae ?_)
  filter_upwards [initialized_ae (shape k) r v] with θ fixed
  intro bad
  by_contra outside
  simp only [Set.mem_union, not_or] at outside
  obtain ⟨⟨⟨notA, notE⟩, notRow₀⟩, notRow₁⟩ := outside
  have freq : p ≤ strongFraction r (sl k) (u k) (g k) θ a :=
    le_of_not_gt fun hit ↦ notA (Or.inl hit)
  have small : gradientError r (sl k) (u k) (g k) θ ≤ 1 := le_of_not_ge fun hit ↦ notE hit
  have head (j : Token (shape k)) : meanSquare (fun i ↦ θ (.readout j i)) ≤ 2 * v := by
    fin_cases j
    · exact le_of_not_gt fun hit ↦ notRow₀ hit
    · exact le_of_not_gt fun hit ↦ notRow₁ hit
  exact bad.elim (not_lt_of_ge ((mul_le_mul_of_nonneg_left freq ha.le).trans
      (mass_of_fraction r _ _ _ θ a)))
    (not_lt_of_ge (gradient_meanSquare r θ _ _ _ fixed head small))

/-- At fixed positive hyperparameters and jointly growing width and depth,
a whole selected attention or MLP branch has raw local RMS tangent at least
ηκ with probability tending to one. Residual addition divides this by the
depth ratio. κ is independent of shape, branch, rate and Adam betas. -/
theorem gaussian_local_tangent (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) :
    ∃ κ > (0 : ℝ), ∀ {η β₁ β₂ : ℝ}, 0 < η → β₁ < 1 → β₂ < 1 → ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2)
        (g : (k : ℕ) → ResidualGroup (binaryShape (heads k) (dims k) (layers k))),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | Real.sqrt (meanSquare (tangent (branchPath r θ (sl k) (u k) (g k) η ε finalε β₁ β₂))) <
          η * κ}) atTop (𝓝 0) := by
  obtain ⟨m, hm, U, hu, lim⟩ := gaussian_local_control r v hv
  refine ⟨m ^ 2 / (m + ε * r.baseWidth) / Real.sqrt U, by positivity, ?_⟩
  intro η β₁ β₂ hr h₁ h₂ heads dims layers wide deep sl u g
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (lim heads dims layers wide deep sl u g)
  intro k
  refine measureReal_mono ?_ (measure_ne_top _ _)
  intro θ bad
  by_contra outside
  exact (not_lt_of_ge (local_tangent_of_mass r θ _ _ _ hr he hf h₁ h₂ hm hu
    (le_of_not_gt (not_or.mp outside).1) (le_of_not_gt (not_or.mp outside).2))) bad

section
/-- Measure each finite local coordinate change after installing every trained parameter
of this branch, at the actual incoming stream from initialization. -/
def localChange (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) (g : ResidualGroup S)
    (η ε finalε β₁ β₂ : ℝ) :=
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) g
  let next := singletonStep r θ sl u η ε finalε β₁ β₂
  netChange (fun a ↦ residualBranch r g (groupPath g θ next a) sl x 0)

/-- The RMS over channels of `localChange`: how far the first AdamW step of branch `g` alone
moves the residual stream, after the residual multiplier `1 / depthRatio` (`movement_eq`). -/
def localMovement (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) (g : ResidualGroup S)
    (η ε finalε β₁ β₂ : ℝ) := rms (localChange r θ sl u g η ε finalε β₁ β₂)

theorem localChange_eq (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    (η ε finalε β₁ β₂ : ℝ) (i : Channel S) :
    localChange r θ sl u g η ε finalε β₁ β₂ i =
        netChange (branchPath r θ sl u g η ε finalε β₁ β₂) i / depthRatio r S := by
  simp only [localChange, netChange, residualBranch, branchPath]; ring

theorem movement_eq (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    (η ε finalε β₁ β₂ : ℝ) :
    depthRatio r S * localMovement r θ sl u g η ε finalε β₁ β₂ =
      rms (netChange (branchPath r θ sl u g η ε finalε β₁ β₂)) := by
  let D := depthRatio r S
  let f := branchPath r θ sl u g η ε finalε β₁ β₂
  have dp : 0 < D := depthRatio_pos r S
  have eq : localMovement r θ sl u g η ε finalε β₁ β₂ = rms (fun i ↦ (netChange f i) / D) := by
    exact congrArg rms (funext (localChange_eq r θ sl u g η ε finalε β₁ β₂))
  rw [eq]
  change D * Real.sqrt ((∑ i, (netChange f i / D) ^ 2) / (Fintype.card (Channel S) : ℝ)) = _
  simp only [div_pow, ← Finset.sum_div]
  rw [div_right_comm, Real.sqrt_div (by unfold netChange; positivity), Real.sqrt_sq dp.le]
  change D * (rms (netChange f) / D) = rms (netChange f)
  field_simp

theorem net_lower {ι : Type*} [Fintype ι] (f : ℝ → ι → ℝ) :
    rms (tangent f) ≤ rms (netChange f) + rms (remainder f) := by
  have eq : tangent f = netChange f + (-remainder f) := by ext i; simp [remainder]
  have neg (x : ι → ℝ) : rms (-x) = rms x := by simp [rms, meanSquare, Pi.neg_apply]
  rw [eq]; exact (rms_add _ _).trans_eq (by rw [neg])

theorem localChange_continuous (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (g : ResidualGroup S)
    (η : ℝ) {ε finalε β₁ β₂ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    ∀ i, Continuous (fun θ ↦ localChange r θ sl u g η ε finalε β₁ β₂ i) := by
  let next := fun θ ↦ singletonStep r θ sl u η ε finalε β₁ β₂
  have cn : Continuous next := first_weights_continuous (B := 1) (T := 1) (s := S) r sl
    (fun _ _ _ ↦ u) (fun _ _ _ ↦ 0) (fun _ ↦ η) 0 he hf h₁ h₂
  let x := fun θ ↦ incoming r θ sl (fun _ : Fin 1 ↦ u) g
  have cx : Continuous x := streamAt_continuous (s := S) r sl (fun _ : Fin 1 ↦ u) (beforeGroup g)
  let y := fun (a : ℝ) θ ↦ residualBranch r g (groupPath g θ (next θ) a) sl (x θ) 0
  have cy (a : ℝ) (i : Channel S) : Continuous (fun θ ↦ y a θ i) := by
    have path : Continuous (fun θ ↦ groupPath g θ (next θ) a) := by
      apply continuous_pi; intro p
      by_cases own : owner p = some g
      · simp only [groupPath, ite_eq_left own]
        exact (continuous_apply p).add (continuous_const.mul
          (((continuous_apply p).comp cn).sub (continuous_apply p)))
      · simp only [groupPath, ite_eq_right own]; exact continuous_apply p
    have stream := (continuous_residualBranch r g sl).comp (path.prodMk cx)
    exact (continuous_apply i).comp ((continuous_apply (0 : Fin 1)).comp stream)
  exact fun i ↦ (cy 1 i).sub (cy 0 i)

/-- The fraction of channels whose `localChange` lies in the band `[η lo / D, η hi / D]`, with
`D` the depth ratio: the share of residual coordinates that the first step of branch `g` moves
at the CompleteP scale `η / D`. -/
def coordinateFraction (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    (η ε finalε β₁ β₂ lo hi : ℝ) :=
  frequency (fun i ↦ |localChange r θ sl u g η ε finalε β₁ β₂ i|)
      (Icc (η * lo / depthRatio r S) (η * hi / depthRatio r S))

/-- The fraction of residual coordinates moved into the prescribed band is measurable
as a function of the initial weights. -/
theorem coordinateFraction_measurable (r : Recipe) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    (η lo hi : ℝ) {ε finalε β₁ β₂ : ℝ} (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    Measurable (fun θ ↦ coordinateFraction r θ sl u g η ε finalε β₁ β₂ lo hi) :=
  frequency_measurable _ (fun i ↦
    (localChange_continuous r sl u g η he hf h₁ h₂ i).abs.measurable) measurableSet_Icc

end

end JaxHPLean.Transformer.BranchSignal
