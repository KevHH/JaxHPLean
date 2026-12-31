/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.BiasGradient
public import JaxHPLean.CompleteP.Signal.FinalSignal
public import JaxHPLean.CompleteP.Signal.FinalUpdate

/-! A shape-independent first-step signal for a chosen whole attention or MLP
branch. The branch may vary with model size; its index is fixed before sampling. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- The mean square, over channels, of the difference between the scaled output-bias gradients
of branch `g` and of the last MLP, on one labeled token. Its expectation vanishes with depth
(`gradient_error_tail`), so at large depth every branch sees nearly the final-MLP gradient. -/
def gradientError (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (g : ResidualGroup S)
    (θ : Weights S) :=
  meanSquare (fun i ↦ scaledBiasGrad r sl u g i θ -
    scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ)

/-- A finite-depth Markov bound averaged over coordinates. Shared readout and
backbone weights induce arbitrary dependence among the coordinate errors. -/
theorem gradient_error_tail (r : Recipe) (v : ℝ≥0) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    {t : ℝ} (ht : 0 < t) :
    (standardLaw S r v).real {θ | t ≤ gradientError r sl u g θ} ≤
      ((4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps) *
          (Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (L : ℝ)) - 1)) / t := by
  let μ := standardLaw S r v
  let X := fun i (θ : Weights S) ↦ (scaledBiasGrad r sl u g i θ -
      scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ) ^ 2
  let N := (Fintype.card (Channel S) : ℝ)
  have npos : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have mom := gradient_drift r v sl u g
  have int (i) : Integrable (X i) μ := (mom i).integrable
  have tot : Integrable (gradientError r sl u g) μ :=
      (integrable_finsetSum _ fun i _ ↦ int i).div_const N
  have pos (θ) : 0 ≤ gradientError r sl u g θ := div_nonneg (Finset.sum_nonneg fun _ _ ↦
      sq_nonneg _) npos.le
  have est := mul_meas_ge_le_integral_of_nonneg (μ := μ) (.of_forall pos) tot t
  apply (le_div_iff₀' ht).mpr (est.trans ?_)
  change (∫ θ, (∑ i, X i θ) / N ∂μ) ≤ _
  rw [integral_div, integral_finsetSum _ (fun i _ ↦ int i), div_le_iff₀ npos]
  simpa only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, N,
      mul_comm _ (Fintype.card (Channel S) : ℝ)] using
    Finset.sum_le_sum (s := Finset.univ) (fun i _ ↦ (mom i).upper)

/-- The depth factor `exp (2 L₀² C / L) - 1` of the gradient-drift bounds, with `C = maxCost`,
tends to zero as the depth `L` grows. -/
theorem depth_factor_tendsto (r : Recipe) (v : ℝ≥0) {layers : ℕ → ℕ+}
    (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop) :
    Tendsto (fun k ↦ Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (layers k : ℝ)) - 1) atTop
      (𝓝 0) := by
  have z : Tendsto (fun k ↦ 2 * r.baseDepth ^ 2 * maxCost r v / (layers k : ℝ)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop deep
  simpa only [Function.comp_def, Real.exp_zero, sub_self] using
    ((Real.continuous_exp.tendsto 0).comp z).sub_const 1

/-- Along a growing depth, at any widths, the probability that the gradient error at a
preselected branch reaches a fixed level `t > 0` tends to zero. -/
theorem gradient_error_tendsto (r : Recipe) (v : ℝ≥0) {t : ℝ} (ht : 0 < t)
    {heads dims layers : ℕ → ℕ+} (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop)
    (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2)
    (g : (k : ℕ) → ResidualGroup (binaryShape (heads k) (dims k) (layers k))) :
    Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
      {θ | t ≤ gradientError r (sl k) (u k) (g k) θ}) atTop (𝓝 0) := by
  apply squeeze_zero (fun _ ↦ measureReal_nonneg)
    (fun k ↦ gradient_error_tail r v (sl k) (u k) (g k) ht)
  simpa only [mul_zero, zero_div] using ((depth_factor_tendsto r v deep).const_mul
    (4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps)).div_const t

/-- A large gradient in the final MLP survives at half the threshold, except
on coordinates whose squared error consumes that threshold's budget. -/
private theorem transfer_frequency {ι : Type*} [Fintype ι] [Nonempty ι] (x z : ι → ℝ) {a : ℝ}
    (ha : 0 < a) :
    frequency (fun i ↦ |z i|) (Ici a) ≤ frequency (fun i ↦ |x i|) (Ici (a / 2)) +
      meanSquare (fun i ↦ x i - z i) / (a / 2) ^ 2 := by
  classical
  let N := (Fintype.card ι : ℝ)
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have ap : 0 < (a / 2) ^ 2 := by positivity
  have bit (i : ι) : (if a ≤ |z i| then (1 : ℝ) else 0) ≤
      (if a / 2 ≤ |x i| then 1 else 0) + (x i - z i) ^ 2 / (a / 2) ^ 2 := by
    split_ifs with hz hx hx
    · linarith [div_nonneg (sq_nonneg (x i - z i)) ap.le]
    · have diff : a / 2 ≤ |x i - z i| := by
        have tri := abs_sub_le (z i) (x i) 0
        rw [sub_zero, sub_zero, abs_sub_comm (z i)] at tri
        linarith
      have sq := pow_le_pow_left₀ (by linarith : 0 ≤ a / 2) diff 2
      simpa only [zero_add, le_div_iff₀ ap, one_mul, sq_abs] using sq
    · positivity
    · positivity
  have sum := Finset.sum_le_sum (s := Finset.univ) (fun i _ ↦ bit i)
  simp only [Finset.sum_add_distrib, ← Finset.sum_div] at sum
  unfold frequency meanSquare average
  simp only [Set.mem_Ici, Finset.card_filter, Nat.cast_sum, Nat.cast_ite, Nat.cast_one,
      Nat.cast_zero]
  convert div_le_div_of_nonneg_right sum np.le using 1; ring

/-- The fraction of channels at which the scaled output-bias gradient of branch `g` has size
at least `a`. -/
def strongFraction (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (g : ResidualGroup S)
    (θ : Weights S) (a : ℝ) :=
  frequency (fun i ↦ |scaledBiasGrad r sl u g i θ|) (Ici a)

theorem mass_of_fraction (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (g : ResidualGroup S)
    (θ : Weights S) (a : ℝ) :
    a * strongFraction r sl u g θ a ≤ biasMass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u)
        (fun _ _ ↦ 0) g := by
  have dp : 0 < depthRatio r S := depthRatio_pos r S
  simpa only [strongFraction, scaledBiasGrad, abs_mul, abs_of_pos dp,
    abs_of_nonneg (Nat.cast_nonneg (Fintype.card (Channel S)) : (0 : ℝ) ≤ _)] using
    FinalSignal.mass_ge_frequency r θ sl u g a

/-- Any branch selected independently of the weights, even at a different
layer index for each size, carries a positive fraction of scale-sized bias
gradients and a whole-group margin tangent of at least c/depthRatio. -/
theorem gaussian_interior_training (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {η ε finalε β₁ β₂ : ℝ} (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    ∃ p > (0 : ℝ), ∃ a > (0 : ℝ), ∃ c > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2)
        (g : (k : ℕ) → ResidualGroup (binaryShape (heads k) (dims k) (layers k))),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | strongFraction r (sl k) (u k) (g k) θ a < p ∨
          depthRatio r (binaryShape (heads k) (dims k) (layers k)) * marginSlope r θ (sl k) (u k)
              (g k) η ε finalε β₁ β₂ < c}) atTop (𝓝 0) := by
  obtain ⟨p, hp, a, ha, limit⟩ := FinalSignal.gaussian_gradient_scale r v hv
  let m := (p / 2) * (a / 2)
  let t := (p / 2) * (a / 2) ^ 2
  have mp : 0 < m := by dsimp [m]; positivity
  have tp : 0 < t := by dsimp [t]; positivity
  refine ⟨p / 2,
      by positivity, a / 2, by positivity, η * m ^ 2 / (m + ε * r.baseWidth), by positivity, ?_⟩
  intro heads dims layers wide deep sl u g
  let shape := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (shape k) r v
  let A := fun k ↦ {θ : Weights (shape k) | FinalSignal.fraction r θ (sl k) (u k) a < p}
  let E := fun k ↦ {θ | t ≤ gradientError r (sl k) (u k) (g k) θ}
  let U := fun k ↦ ((4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps) *
      (Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (layers k : ℝ)) - 1)) / t
  have eLim : Tendsto U atTop (𝓝 0) := by
    simpa only [U, mul_zero, zero_div] using ((depth_factor_tendsto r v deep).const_mul
      (4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps)).div_const t
  apply squeeze_zero (fun _ ↦
      measureReal_nonneg) _ (show Tendsto (fun k ↦ (μ k).real (A k) + U k) atTop (𝓝 0) by
    simpa only [add_zero] using (limit heads dims layers wide deep sl u).add eLim)
  intro k
  refine (measureReal_mono (μ := μ k)
      (s₂ := A k ∪ E k) ?_ (measure_ne_top _ _)).trans ((measureReal_union_le _ _).trans
    (add_le_add le_rfl (gradient_error_tail r v (sl k) (u k) (g k) tp)))
  intro θ bad
  by_contra outside
  obtain ⟨good, small⟩ : p ≤ FinalSignal.fraction r θ (sl k) (u k) a ∧ gradientError r (sl k) (u k)
      (g k) θ < t := by
    change ¬(FinalSignal.fraction r θ (sl k) (u k) a < p ∨ t ≤
        gradientError r (sl k) (u k) (g k) θ) at outside
    exact ⟨le_of_not_gt (not_or.mp outside).1, lt_of_not_ge (not_or.mp outside).2⟩
  let z := fun i ↦ scaledBiasGrad r (sl k) (u k) (.mlp (finalLayer (shape k))) i θ
  let x := fun i ↦ scaledBiasGrad r (sl k) (u k) (g k) i θ
  have dp : 0 < depthRatio r (shape k) := depthRatio_pos r (shape k)
  have same (i) : |z i| = FinalSignal.scaledGrad r θ (sl k) (u k) i := by
    simp [z, scaledBiasGrad, FinalSignal.scaledGrad, outputBias, abs_mul, abs_of_pos dp, shape]
  have tr := transfer_frequency x z ha
  simp_rw [same] at tr
  change FinalSignal.fraction r θ (sl k) (u k) a ≤ strongFraction r (sl k) (u k) (g k) θ (a / 2) +
    gradientError r (sl k) (u k) (g k) θ / (a / 2) ^ 2 at tr
  have er : gradientError r (sl k) (u k) (g k) θ / (a / 2) ^ 2 < p / 2 :=
      (div_lt_iff₀ (by positivity)).mpr small
  have enough : p / 2 ≤ strongFraction r (sl k) (u k) (g k) θ (a / 2) := by linarith
  have mass := (mul_le_mul_of_nonneg_left enough (by positivity : 0 ≤ a / 2)).trans
    (mass_of_fraction r (sl k) (u k) (g k) θ (a / 2))
  rw [mul_comm (a / 2) (p / 2)] at mass
  exact bad.elim (not_lt_of_ge enough)
      (not_lt_of_ge (FinalSignal.margin_of_mass r θ (sl k) (u k) (g k) hr he hf h₁ h₂ mp.le mass))

end JaxHPLean.Transformer.BranchSignal
