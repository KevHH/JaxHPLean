/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Remainder.FinalLogitTraining
public import JaxHPLean.CompleteP.MLP.DownBiasUpdate

/-! A fixed-rate counterexample to the literal "any subset" reading of
CompleteP Eq. 4. The subset is the whole output-bias tensor of the last
MLP. Final LayerNorm makes the logits nonlinear in this tensor at finite
shape, yet its actual supervised first update asymptotically linearizes. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory GaussianMatrix Filter Set
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- The weights `θ` with only the output bias of the last MLP taken from `next`. The segment
from `θ` to these weights moves the final output-bias tensor and nothing else. -/
def biasWeights (s : Shape) (θ next : Weights s) :=
  replaceDownBias θ (finalLayer s) (fun i ↦ next (.downBias (finalLayer s) i))

/-- Along this segment every bias coordinate receives its actual first
AdamW update. All other coordinates retain their initial values. -/
def finalBiasLogits (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (η ε finalε β₁ β₂ a : ℝ) :=
  let next := singletonStep r θ sl u η ε finalε β₁ β₂
  logits r (groupPath (.mlp (finalLayer S)) θ (biasWeights S θ next) a) sl (fun _ : Fin 1 ↦ u) 0

private theorem bias_path_raw (r : Recipe) (θ next : Weights S) (sl : Fin h → ℝ) (x : Stream S 1) :
    let l := finalLayer S
    let g := ResidualGroup.mlp l
    let p := groupPath g θ (biasWeights S θ next)
    let f := fun a ↦ rawBranch r g (p a) sl x 0
    let b := fun i ↦ next (.downBias l i) - θ (.downBias l i)
    netChange f = b ∧ tangent f = b ∧ remainder f = 0 := by
  intro l g p f b
  have eq (a) : p a = replaceDownBias θ l (fun i ↦ θ (.downBias l i) + a * b i) := by
    funext q
    cases q <;> simp (config := {contextual := true}) [p, g, l, b, groupPath, owner, biasWeights,
      replaceDownBias]
  let base := rawBranch r g θ sl x 0
  have line (a i) : f a i = base i + a * b i := by
    dsimp only [f]; rw [eq]
    simp only [base, g, rawBranch, mlp, affine, replaceDownBias, ite_true]
    rw [add_right_comm]; rfl
  have net : netChange f = b := by ext i; simp [netChange, line]
  have tan : tangent f = b := by
    ext i; unfold tangent; simp_rw [line]
    simp
  exact ⟨net, tan, by ext i; change netChange f i - tangent f i = 0; rw [net, tan, sub_self]⟩

/-- Positive mass in the final output-bias gradients supplies a lower
bound on the tangent of this tensor's own update. -/
private theorem bias_signal (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    {η ε finalε β₁ β₂ m : ℝ} (hr : 0 < η) (he : 0 < ε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) (mp : 0 < m)
    (mass : m ≤
        biasMass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) (.mlp (finalLayer S))) :
    let out := finalBiasLogits r θ sl u η ε finalε β₁ β₂
    η * (m ^ 2 / (m + ε * r.baseWidth)) ≤ depthRatio r S * (tangent out 0 - tangent out 1) := by
  intro out
  let l := finalLayer S
  let g := ResidualGroup.mlp l
  let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ 0)
  let next := singletonStep r θ sl u η ε finalε β₁ β₂
  let w := biasWeights S θ next
  let path := groupPath g θ w
  let grad := fun i ↦ gradient f θ (.downBias l i)
  let e := ε / (widthRatio r S * depthRatio r S)
  let q := Real.exp (-binaryMargin r θ sl u) / (1 + Real.exp (-binaryMargin r θ sl u))
  let D := depthRatio r S
  let M := biasMass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) g
  let t := tangent out 0 - tangent out 1
  have dp : 0 < D := depthRatio_pos r S
  have base : 0 < ε * (r.baseWidth : ℝ) := by positivity
  have qp : 0 < q := by dsimp [q]; positivity
  have qu : q ≤ 1 := (div_le_one (by positivity)).mpr (by linarith)
  have move (i) : next (.downBias l i) - θ (.downBias l i) = -η * (grad i / (|grad i| + e)) := by
    rw [show next = firstWeights (B := 1) (T := 1) r θ sl (fun _ _ ↦ u)
      (fun _ _ ↦ 0) η ε finalε β₁ β₂ from rfl]
    simp only [firstWeights, RepeatedTraining.first_weight _ _ _ _ _ _ _ _ h₁ h₂]
    simp only [RepeatedTraining.unitDirection, group, CompleteP.multiplier, mul_one, one_mul,
        neg_mul, e, grad, f]
    ring
  have ls := loss_slope_at_branch r θ w sl u 0 g
  dsimp only at ls
  rw [(bias_path_raw r θ next sl _).2.1] at ls
  have ms : deriv (fun a ↦ binaryMargin r (path a) sl u) 0 = t := by
    have smooth j : DifferentiableAt ℝ (fun a ↦ out a j) 0 :=
      (group_deriv g θ w (logits_differentiable (θ := id)
          (z := θ) r (fun _ ↦ by fun_prop) sl (fun _ : Fin 1 ↦ u) 0 j)).differentiableAt
    exact deriv_sub (smooth _) (smooth _)
  have link := loss_margin_path_deriv r θ w sl u g
  change deriv (fun a ↦ f (path a)) 0 = -q * deriv (fun a ↦
      binaryMargin r (path a) sl u) 0 at link
  rw [ms] at link
  change deriv (fun a ↦ f (path a)) 0 = ∑ i, (next (.downBias l i) - θ (.downBias l i)) *
      grad i at ls
  simp_rw [move] at ls
  have total : η * (∑ i, grad i ^ 2 / (|grad i| + e)) = q * t := by
    calc
      _ = -(∑ i, (-η * (grad i / (|grad i| + e))) * grad i) := by
        rw [Finset.mul_sum, ← Finset.sum_neg_distrib]; apply Finset.sum_congr rfl; intro i _; ring
      _ = _ := by rw [← ls, link]; ring
  have cauchy := adam_bias_mass r grad hr he
  change η * M ^ 2 / (M + ε * r.baseWidth) ≤ D * (η * ∑ i, grad i ^ 2 / (|grad i| + e)) at cauchy
  rw [total] at cauchy
  have mono : m / (m + ε * r.baseWidth) ≤ M / (M + ε * r.baseWidth) := by
    rw [div_le_div_iff₀ (by linarith) (by linarith)]
    nlinarith only [mul_le_mul_of_nonneg_right mass base.le]
  have mono2 : η * (m ^ 2 / (m + ε * r.baseWidth)) ≤ η * M ^ 2 / (M + ε * r.baseWidth) := by
    simpa only [sq, mul_div_assoc, mul_assoc] using mul_le_mul_of_nonneg_left
      (mul_le_mul mass mono (div_nonneg mp.le (by linarith)) (mp.le.trans mass)) hr.le
  have low := mono2.trans cauchy
  have tp : 0 < t := by
    have pos : 0 < η * (m ^ 2 / (m + ε * r.baseWidth)) := by positivity
    exact pos_of_mul_pos_right (pos_of_mul_pos_right (pos.trans_le low) dp.le) qp.le
  exact low.trans (mul_le_mul_of_nonneg_left
    ((mul_le_mul_of_nonneg_right qu tp.le).trans_eq (one_mul _)) dp.le)

/-- On one Gaussian event all rates and admissible beta pairs have a
genuinely nonlinear finite logit path, an order-η/d tangent from below,
and a relative remainder at most Kη/d for the final bias tensor alone. -/
theorem gaussian_final_bias_control (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) :
    ∃ c > (0 : ℝ), ∃ K > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | ∃ η > (0 : ℝ), ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
          let out := finalBiasLogits r θ (sl k) (u k) η ε finalε β₁ β₂
          let D := depthRatio r s
          ¬(nonlinearLogitPath out ∧ c * η ≤ D * rms (tangent out) ∧
            D * rms (remainder out) ≤ K * η * rms (tangent out))}) atTop (𝓝 0) := by
  obtain ⟨m, mp, law⟩ := final_data_law r v hv
  let B := (r.baseWidth : ℝ)
  let H := Real.sqrt (2 * (v : ℝ))
  let c := (m ^ 2 / (m + ε * B)) / 2
  let A := 3 * B * H / r.normEps
  let K := A / c
  have cp : 0 < c := by dsimp [c, B]; positivity
  have ap : 0 < A := by dsimp [A, B, H]; positivity [r.normEps_pos]
  refine ⟨c, cp, K, div_pos ap cp, ?_⟩
  intro heads dims layers wide deep sl u
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (law heads dims layers wide deep sl u)
  intro k
  apply measureReal_mono _ (measure_ne_top _ _)
  rintro θ ⟨η, hr, β₁, h₁, β₂, h₂, fail⟩ data
  let s := binaryShape (heads k) (dims k) (layers k)
  let l := finalLayer s
  let g := ResidualGroup.mlp l
  let D := depthRatio r s
  let next := singletonStep r θ (sl k) (u k) η ε finalε β₁ β₂
  let w := biasWeights s θ next
  let path := groupPath g θ w
  let b := fun i ↦ next (.downBias l i) - θ (.downBias l i)
  let tokens := fun _ : Fin 1 ↦ u k
  let x := incoming r θ (sl k) tokens g
  let out := finalBiasLogits r θ (sl k) (u k) η ε finalε β₁ β₂
  let T := rms (tangent out)
  have dp : 0 < D := depthRatio_pos r s
  have sig := bias_signal (finalε := finalε) r θ (sl k) (u k) hr he h₁ h₂ mp data.mass
  change η * (m ^ 2 / (m + ε * B)) ≤ D * (tangent out 0 - tangent out 1) at sig
  have mt : 0 < tangent out 0 - tangent out 1 :=
    pos_of_mul_pos_right ((by positivity : 0 < η * (m ^ 2 / (m + ε * B))).trans_le sig) dp.le
  have lower : c * η ≤ D * T := by
    have binary :=
        mul_le_mul_of_nonneg_left ((le_abs_self _).trans (binary_difference (tangent out))) dp.le
    calc
      c * η = (η * (m ^ 2 / (m + ε * B))) / 2 := by dsimp only [c]; ring
      _ ≤ D * T := (div_le_iff₀ (by norm_num : (0 : ℝ) < 2)).mpr
          ((sig.trans binary).trans_eq (show D * (2 * T) = D * T * 2 by ring))
  have line : nonlinearLogitPath out := by
    apply bounded_margin_nonlinear out (B *
        Real.sqrt (LayerNorm.cov (classDifference θ) (classDifference θ))) _ mt
    intro a
    change |binaryMargin r (path a) (sl k) (u k)| ≤ _
    have gain (i) : path a (.gain .final i) = 1 := (congrFun data.fixed (.gain .final i)).symm
    have shift (i) : path a (.shift .final i) = 0 := (congrFun data.fixed (.shift .final i)).symm
    rw [binary_margin_score r (path a) (sl k) (u k) gain shift, abs_mul,
        abs_of_nonneg (by positivity : 0 ≤ (r.baseWidth : ℝ))]
    exact mul_le_mul_of_nonneg_left (LayerNorm.score_bound r.normEps_pos _ _) (by positivity)
  have bound (i) : |b i| ≤ η := by
    simpa only [group, CompleteP.multiplier, mul_one] using! first_move (B := 1) (T := 1)
      r θ (sl k) (fun _ _ ↦ u k) (fun _ _ ↦ 0) hr he hf h₁ h₂ (.downBias l i)
  have meanSquareBound : meanSquare b ≤ η ^ 2 := by
    rw [← rms_sq]; exact pow_le_pow_left₀ (Real.sqrt_nonneg _) (rms_sup b hr.le bound) 2
  have raw := bias_path_raw r θ next (sl k) x
  have err : D * rms (remainder out) ≤ (A * η ^ 2) / D := by
    have est := final_mlp_logit_error r θ w (sl k) tokens 0 data.head
    dsimp only at est
    rw [raw.2.2, raw.1] at est
    have rz : rms (0 : Channel s → ℝ) = 0 := by simp [rms, meanSquare, average]
    rw [rz, mul_zero, zero_div, zero_add] at est
    apply est.trans
    change B * H * (3 * meanSquare b / (r.normEps * D)) ≤ _
    calc
      _ ≤ B * H * (3 * η ^ 2 / (r.normEps * D)) := by gcongr; positivity [r.normEps_pos]
      _ = _ := by dsimp only [A]; ring
  apply fail ⟨line, lower, err.trans ?_⟩
  apply (div_le_iff₀ dp).mpr
  have eq : K * c = A := div_mul_cancel₀ _ cp.ne'
  have use := mul_le_mul_of_nonneg_left lower (show 0 ≤ K * η by dsimp [K]; positivity)
  change A * η ^ 2 ≤ K * η * T * D
  rw [← eq]; nlinarith only [use]

/-- For any fixed positive base rate, the full logit response is nonlinear
in the selected bias tensor at finite shape while Eq. 4 tends to zero in
probability. A zero tangent counts as a failure of the conclusion. -/
theorem gaussian_final_bias_lazy (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {η ε finalε β₁ β₂ : ℝ}
    (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1)
    (heads dims layers : ℕ → ℕ+)
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
        ℝ)) atTop atTop)
    (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop)
    (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) {δ : ℝ} (hd : 0 < δ) :
    Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
      (standardLaw s r v).real {θ | let out := finalBiasLogits r θ (sl k) (u k) η ε finalε β₁ β₂
        ¬nonlinearLogitPath out ∨ δ * rms (tangent out) ≤ rms (remainder out)}) atTop (𝓝 0) := by
  obtain ⟨c, cp, K, kp, law⟩ := gaussian_final_bias_control r v hv he hf
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  have small : Tendsto (fun k ↦ (K * η) / depthRatio r (s k)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (deep.atTop_div_const (by positivity : 0 < (r.baseDepth : ℝ)))
  apply squeeze_zero' (Eventually.of_forall fun _ ↦
      measureReal_nonneg) _ (law heads dims layers wide deep sl u)
  filter_upwards [small.eventually_lt_const hd] with k cap
  apply measureReal_mono _ (measure_ne_top _ _)
  intro θ fail
  refine ⟨η, hr, β₁, h₁, β₂, h₂, ?_⟩
  dsimp only
  rintro ⟨nonlin, signal, err⟩
  rcases fail with flat|large
  · exact flat nonlin
  · let out := finalBiasLogits r θ (sl k) (u k) η ε finalε β₁ β₂
    let t := rms (tangent out)
    let D := depthRatio r (s k)
    have dp : 0 < D := depthRatio_pos r (s k)
    have tp : 0 < t := pos_of_mul_pos_right ((mul_pos cp hr).trans_le signal) dp.le
    have le := (mul_le_mul_of_nonneg_left large dp.le).trans err
    have tooBig := mul_lt_mul_of_pos_right ((div_lt_iff₀ dp).mp cap) tp
    change D * (δ * t) ≤ K * η * t at le
    change K * η * t < δ * D * t at tooBig
    linarith only [le, tooBig]

end JaxHPLean.Transformer.BranchSignal
