/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Remainder.FinalLogitBounds
public import JaxHPLean.CompleteP.MLP.Normalization.MLPNormTypical

/-! Quantitative full-logit response of the last whole MLP at the first
binary singleton AdamW step. Constants depend on the recipe and
initialization variance, while width and depth may tend to infinity together. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set GaussianMatrix
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- The actual logits along the segment between initialization and the first
AdamW update restricted to the last MLP and its input LayerNorm. -/
def finalStepLogits (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (η ε finalε β₁ β₂ : ℝ) (a : ℝ) :=
  logits r (FinalSignal.trainedPath r θ sl u η ε finalε β₁ β₂ a) sl (fun _ : Fin 1 ↦ u) 0

private theorem final_slope (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (η ε finalε β₁ β₂ : ℝ) :
    let out := finalStepLogits r θ sl u η ε finalε β₁ β₂
    marginSlope r θ sl u (.mlp (finalLayer S)) η ε finalε β₁ β₂ =
        tangent out 0 - tangent out 1 := by
  let out := finalStepLogits r θ sl u η ε finalε β₁ β₂
  have smooth (j : Fin 2) : DifferentiableAt ℝ (fun a ↦ out a j) 0 :=
    (group_deriv _ θ _ (logits_differentiable (θ := id)
        (z := θ) r (fun _ ↦ by fun_prop) sl (fun _ : Fin 1 ↦ u) 0 j)).differentiableAt
  exact deriv_sub (smooth 0) (smooth 1)

/-- The signed margin is the correct-class logit minus the other logit.
The second inequality compares RMS over the two logits. -/
def finalLogitControl (out : ℝ → Fin 2 → ℝ) (D η c rel : ℝ) : Prop :=
  0 < rms (tangent out) ∧ rms (remainder out) ≤ rel * rms (tangent out) ∧
    c * η ≤ D * (netChange out 0 - netChange out 1)

private theorem control_of_error (out : ℝ → Fin 2 → ℝ) {D η n a K : ℝ}
    (dp : 0 < D) (hr : 0 < η) (np : 0 ≤ n) (ap : 0 < a) (kp : 0 < K)
    (small : η * (1 + n) ≤ a / (4 * K))
    (slope : η * a ≤ D * (tangent out 0 - tangent out 1))
    (err : D * rms (remainder out) ≤ η ^ 2 * (1 + n) * K) :
    finalLogitControl out D η (a / 2) ((2 * K / a) * (η * (1 + n))) := by
  have tan :=
      mul_le_mul_of_nonneg_left ((le_abs_self _).trans (binary_difference (tangent out))) dp.le
  have signal := slope.trans tan
  have bound := (le_div_iff₀ (by positivity : 0 < 4 * K)).mp small
  refine ⟨?_, ?_, ?_⟩
  · by_contra! hn
    have zero := mul_nonpos_of_nonneg_of_nonpos dp.le
      (mul_nonpos_of_nonneg_of_nonpos (by norm_num : (0 : ℝ) ≤ 2) hn)
    linarith only [signal, zero, mul_pos hr ap]
  · apply (mul_le_mul_iff_right₀ dp).mp
    apply err.trans
    have h := mul_le_mul_of_nonneg_left signal (by positivity : 0 ≤ K * (1 + n) / a)
    field_simp [ap.ne'] at h ⊢
    nlinarith only [h]
  · have neg := (neg_le_abs (remainder out 0 - remainder out 1)).trans
      (binary_difference (remainder out))
    have rel' := mul_le_mul_of_nonneg_left neg dp.le
    change D * (-((netChange out 0 - tangent out 0) - (netChange out 1 - tangent out 1))) ≤ D *
        (2 * rms (remainder out)) at rel'
    nlinarith only [slope, err, rel', mul_le_mul_of_nonneg_left bound hr.le]

/-- Conditions shared by the shrinking-rate and fixed-rate estimates. The
incoming stream and the selected matrices belong to the same network. -/
structure FinalData (r : Recipe) (v : ℝ≥0) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) (m : ℝ) :
    Prop where
  fixed : initialized θ = θ
  mass : m ≤ biasMass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) (.mlp (finalLayer S))
  op : ∀ up b, ‖matrixOperator (mlpMatrix θ (finalLayer S) up b)‖ ≤ 8 *
      Real.sqrt ((v : ℝ) * r.baseWidth)
  moment : average (fun j ↦ (mlpPreactivation r θ (finalLayer S)
    (incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp (finalLayer S)) 0) j) ^ 8) ≤
        eighthCap ((v : ℝ) * r.baseWidth)
  head : ∀ j, rms (effectiveReadout θ j) ≤ Real.sqrt (2 * (v : ℝ))

/-- At standard initialization the conditions `FinalData` on the last MLP hold with probability
tending to one along every joint width-depth sequence, for one mass level `m > 0`. Each
condition fails on its own small event: too little gradient mass on the final output bias
(`gaussian_local_control`), an `N × N` block of an MLP matrix with operator norm above
`8 √(v N₀)`, a large eighth
moment of the MLP preactivations, or a readout row with mean square above `2v`. -/
theorem final_data_law (r : Recipe) (v : ℝ≥0) (hv : 0 < v) :
    ∃ m > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | ¬ FinalData r v θ (sl k) (u k) m}) atTop (𝓝 0) := by
  obtain ⟨m, hm, U, _, mass⟩ := gaussian_local_control r v hv
  let B := (r.baseWidth : ℝ)
  let C := 8 * Real.sqrt ((v : ℝ) * B)
  let M := eighthCap ((v : ℝ) * B)
  let H := Real.sqrt (2 * (v : ℝ))
  refine ⟨m, hm, ?_⟩
  intro heads dims layers wide deep sl u
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (s k) r v
  let l := fun k ↦ finalLayer (s k)
  let g := fun k ↦ ResidualGroup.mlp (l k)
  let x := fun k (θ : Weights (s k)) ↦ incoming r θ (sl k) (fun _ : Fin 1 ↦ u k) (g k)
  let O := fun k ↦ {θ : Weights (s k) | ∃ up b, C < ‖matrixOperator (mlpMatrix θ (l k) up b)‖}
  let F := fun k ↦ {θ | M < average (fun j ↦ (mlpPreactivation r θ (l k) (x k θ 0) j) ^ 8)}
  have ops : Tendsto (fun k ↦ (μ k).real (O k)) atTop (𝓝 0) :=
    mlp_operator_exception_tendsto r v hv wide l
  have fwd : Tendsto (fun k ↦ (μ k).real (F k)) atTop (𝓝 0) :=
    mlp_initial_eighth_tendsto r v wide sl u l
  have row := FinalSignal.row_tail_tendsto r v hv wide
  have control := rareUnion (rareUnion (mass heads dims layers wide deep sl u g) ops) fwd
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (rareUnion control (rareUnion (row 0) (row 1)))
  intro k
  refine ENNReal.toReal_mono (measure_ne_top (μ k) _) (measure_mono_ae ?_)
  filter_upwards [initialized_ae (s k) r v] with θ fixed
  intro fail
  by_contra outside
  simp only [Set.mem_union, not_or] at outside
  obtain ⟨⟨⟨notA, notO⟩, notF⟩, notR₀, notR₁⟩ := outside
  have massOk : m ≤ biasMass (B := 1) (T := 1) r θ (sl k) (fun _ _ ↦ u k) (fun _ _ ↦ 0) (g k) :=
      le_of_not_gt fun hit ↦ notA (Or.inl hit)
  have op (up b) : ‖matrixOperator (mlpMatrix θ (l k) up b)‖ ≤ C :=
      le_of_not_gt fun hit ↦ notO ⟨up, b, hit⟩
  have moment : average (fun j ↦ (mlpPreactivation r θ (l k) (x k θ 0) j) ^ 8) ≤ M :=
      le_of_not_gt notF
  have head (j : Fin 2) : rms (effectiveReadout θ j) ≤ H := by
    rw [effectiveReadout_unit θ j (fun i ↦ (congrFun fixed (.gain .final i)).symm)]
    apply Real.sqrt_le_sqrt; apply le_of_not_gt; intro hit
    fin_cases j
    · exact notR₀ hit
    · exact notR₁ hit
  exact fail ⟨fixed, massOk, op, moment, head⟩

private theorem final_norm_law (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) :
    ∃ m > (0 : ℝ), ∃ J ≥ (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | ¬(FinalData r v θ (sl k) (u k) m ∧
          singletonNormMoment r θ (sl k) (u k) 0 (finalLayer s) ε finalε ≤ J)}) atTop (𝓝 0) := by
  obtain ⟨m, hm, data⟩ := final_data_law r v hv
  obtain ⟨J, jp, C, stat⟩ := gaussian_singleton_norm_moment r v he hf
  refine ⟨m, hm, J, jp, ?_⟩; intro heads dims layers wide deep sl u
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let A := fun k ↦ {θ : Weights (s k) | ¬ FinalData r v θ (sl k) (u k) m}
  let E := fun k ↦
      {θ : Weights (s k) | J < singletonNormMoment r θ (sl k) (u k) 0 (finalLayer (s k)) ε finalε}
  have e : Tendsto (fun k ↦ (standardLaw (s k) r v).real (E k)) atTop (𝓝 0) :=
    squeeze_zero (fun _ ↦ measureReal_nonneg) (fun k ↦
        stat (s k) (sl k) (u k) 0 (finalLayer (s k))) (tendsto_const_nhds.div_atTop wide)
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _
    (by simpa only [add_zero] using (data heads dims layers wide deep sl u).add e)
  intro k
  exact (measureReal_mono (s₂ := A k ∪ E k) (fun θ fail ↦ by
    by_cases ok : FinalData r v θ (sl k) (u k) m
    · exact Or.inr (lt_of_not_ge fun cap ↦ fail ⟨ok, cap⟩)
    · exact Or.inl ok) (measure_ne_top _ _)).trans (measureReal_union_le _ _)

private def rawCap (B C M J : ℝ) := normMovementCap B C (1 + M) J
private def rawError (B C J : ℝ) := mlpErrorCap B C (4 * J + 4 * (1 + 3 * B) ^ 2)

/-- Both bounds use the true supervised direction on the same initial draw. -/
private theorem final_raw_bounds (r : Recipe) (v : ℝ≥0) (θ : Weights S) (sl : Fin h → ℝ)
    (u : Token S)
    {η ε finalε β₁ β₂ m J : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (jp : 0 ≤ J) (data : FinalData r v θ sl u m)
    (stat : singletonNormMoment r θ sl u 0 (finalLayer S) ε finalε ≤ J) :
    let B := (r.baseWidth : ℝ)
    let C := 8 * Real.sqrt ((v : ℝ) * B)
    let f := branchPath r θ sl u (.mlp (finalLayer S)) η ε finalε β₁ β₂
    rms (netChange f) ≤ η * rawCap B C (eighthCap ((v : ℝ) * B)) J ∧ rms (remainder f) ≤ η ^ 2 *
        rawError B C J := by
  intro B C f
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp (finalLayer S))
  let next := singletonStep r θ sl u η ε finalε β₁ β₂
  apply mlp_norm_rate_bounds r θ next sl x (finalLayer S) hr small
    (show 0 ≤ C by dsimp [C]; positivity)
    (by positivity [eighthCap_nonneg ((v : ℝ) * B)]) jp data.fixed
    (first_move (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) hr he hf h₁ h₂) data.op
    (rms_squared_of_eighth _ (eighthCap_nonneg _) data.moment)
  exact (trained_norm_image_scale (B := 1) (T := 1) r θ sl (fun _ _ ↦ u)
      (fun _ _ ↦ 0) η ε finalε h₁ h₂ _ _).le.trans
    (mul_le_mul_of_nonneg_left stat (sq_nonneg η))

private def logitErrorCap (r : Recipe) (H A E : ℝ) :=
  r.baseWidth * H * (2 * E / Real.sqrt r.normEps + 3 * A ^ 2 * r.baseDepth / r.normEps)

private theorem final_rate_bound (r : Recipe) (v : ℝ≥0) (θ : Weights S) (sl : Fin h → ℝ)
    (u : Token S)
    {η ε finalε β₁ β₂ m J : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (jp : 0 ≤ J) (data : FinalData r v θ sl u m)
    (stat : singletonNormMoment r θ sl u 0 (finalLayer S) ε finalε ≤ J) :
    let B := (r.baseWidth : ℝ)
    let C := 8 * Real.sqrt ((v : ℝ) * B)
    let A := rawCap B C (eighthCap ((v : ℝ) * B)) J
    let E := rawError B C J
    let out := finalStepLogits r θ sl u η ε finalε β₁ β₂
    depthRatio r S * rms (remainder out) ≤
        η ^ 2 * logitErrorCap r (Real.sqrt (2 * (v : ℝ))) A E := by
  intro B C A E out
  let f := branchPath r θ sl u (.mlp (finalLayer S)) η ε finalε β₁ β₂
  let D := depthRatio r S
  have ⟨net, err⟩ := final_raw_bounds r v θ sl u hr small he hf h₁ h₂ jp data stat
  have meanSquareBound : meanSquare (netChange f) ≤ η ^ 2 * A ^ 2 := by
    rw [← rms_sq]; exact (pow_le_pow_left₀ (Real.sqrt_nonneg _) net 2).trans_eq (mul_pow ..)
  have inv : 1 / D ≤ (r.baseDepth : ℝ) := by
    dsimp only [D, depthRatio]
    rw [one_div_div]
    exact div_le_self (by positivity) (by exact_mod_cast L.property)
  have curvature : 3 * meanSquare (netChange f) / (r.normEps * D) ≤ 3 * (η ^ 2 * A ^ 2) *
      r.baseDepth / r.normEps := by
    calc
      _ = (3 * meanSquare (netChange f) / r.normEps) * (1 / D) := by ring
      _ ≤ (3 * (η ^ 2 * A ^ 2) / r.normEps) * r.baseDepth :=
          by gcongr <;> positivity [r.normEps_pos, depthRatio_pos r S]
      _ = _ := by ring
  have trueErr := final_mlp_logit_error r θ (singletonStep r θ sl u η ε finalε β₁ β₂) sl
      (fun _ : Fin 1 ↦ u) 0 data.head
  apply trueErr.trans
  apply (mul_le_mul_of_nonneg_left (add_le_add
    (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left err (by norm_num : (0 : ℝ) ≤ 2))
      (Real.sqrt_nonneg _)) curvature)
    (by positivity)).trans_eq
  dsimp only [logitErrorCap, B]; ring

/-- At the last whole MLP, a single Gaussian draw works for all first-step
rates with 0 < η ≤ w. The full binary logit remainder relative to its
nonzero tangent is at most Kη, and the finite target margin grows
by at least cη/depthRatio. Constants are independent of width and depth. -/
theorem gaussian_final_logit_fixed_window (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) :
    ∃ c > (0 : ℝ), ∃ K > (0 : ℝ), ∃ w > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | ∃ η > (0 : ℝ), η ≤ w ∧ ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
          ¬ finalLogitControl (finalStepLogits r θ (sl k) (u k) η ε finalε β₁ β₂)
            (depthRatio r s) η c (K * η)}) atTop (𝓝 0) := by
  obtain ⟨m, hm, J, jp, law⟩ := final_norm_law r v hv he hf
  let B := (r.baseWidth : ℝ)
  let C := 8 * Real.sqrt ((v : ℝ) * B)
  let M := eighthCap ((v : ℝ) * B)
  let H := Real.sqrt (2 * (v : ℝ))
  let A := rawCap B C M J
  let E := rawError B C J
  let K := 1 + logitErrorCap r H A E
  let a := m ^ 2 / (m + ε * B)
  let w := min 1 (a / (4 * K))
  have cp : 0 ≤ C := by dsimp [C]; positivity
  have bp : 0 ≤ B := Nat.cast_nonneg _
  have mp : 0 ≤ M := eighthCap_nonneg _
  have hp : 0 ≤ H := Real.sqrt_nonneg _
  have ep : 0 ≤ E := by dsimp [E, rawError, mlpErrorCap]; positivity
  have kp : 0 < K := by dsimp [K, logitErrorCap]; positivity [r.normEps_pos]
  have ap : 0 < a := by dsimp [a]; positivity
  refine ⟨a / 2, by positivity, 2 * K / a, by positivity, w, lt_min one_pos (by positivity), ?_⟩
  intro heads dims layers wide deep sl u
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (law heads dims layers wide deep sl u)
  intro k
  apply measureReal_mono _ (measure_ne_top _ _)
  rintro θ ⟨η, hr, rate, β₁, h₁, β₂, h₂, fail⟩ ⟨data, stat⟩
  let s := binaryShape (heads k) (dims k) (layers k)
  let g := ResidualGroup.mlp (finalLayer s)
  let out := finalStepLogits r θ (sl k) (u k) η ε finalε β₁ β₂
  have signal := FinalSignal.margin_of_mass r θ (sl k) (u k) g hr he hf h₁ h₂ hm.le data.mass
  erw [mul_div_assoc, final_slope] at signal
  have err := final_rate_bound r v θ (sl k)
      (u k) hr (rate.trans (min_le_left ..)) he hf h₁ h₂ jp data stat
  have cap : logitErrorCap r H A E ≤ K := by
    dsimp only [K]
    linarith
  have good := control_of_error out (depthRatio_pos r s) hr (n := 0) le_rfl ap kp
    (by simpa using rate.trans (min_le_right ..)) signal
    (by simpa using! (err.trans (mul_le_mul_of_nonneg_left cap (sq_nonneg η))))
  exact fail (by simpa using good)

/-- When η tends to zero, the probability that the full-logit RMS
remainder reaches any positive fraction of its tangent tends to zero. A
zero tangent is included in the failure event. -/
theorem gaussian_final_logit_vanishing_rate (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε β₁ β₂ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1)
    (heads dims layers : ℕ → ℕ+)
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
        ℝ)) atTop atTop)
    (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop) (sl : (k : ℕ) → Fin (heads k) → ℝ)
    (u : ℕ → Fin 2) (η : ℕ → ℝ) (pos : ∀ k, 0 < η k)
    (shrink : Tendsto η atTop (𝓝 0))
    {δ : ℝ} (hd : 0 < δ) :
    Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
      (standardLaw s r v).real {θ | let out := finalStepLogits r θ (sl k) (u k) (η k) ε finalε β₁ β₂
        δ * rms (tangent out) ≤ rms (remainder out)}) atTop (𝓝 0) := by
  obtain ⟨c, _, K, kp, w, wp, control⟩ := gaussian_final_logit_fixed_window r v hv he hf
  apply squeeze_zero' (Eventually.of_forall fun _ ↦
      measureReal_nonneg) _ (control heads dims layers wide deep sl u)
  filter_upwards [shrink.eventually_lt_const (lt_min wp (div_pos hd kp))] with k budget
  apply measureReal_mono _ (measure_ne_top _ _)
  intro θ fail
  refine ⟨η k, pos k, (budget.trans_le (min_le_left ..)).le, β₁, h₁, β₂, h₂, ?_⟩
  rintro ⟨positive, upper, _⟩
  have small := (lt_div_iff₀ kp).mp (budget.trans_le (min_le_right ..))
  rw [mul_comm] at small
  exact (not_le_of_gt (mul_lt_mul_of_pos_right small positive)) (fail.trans upper)

/-- The last MLP's raw Taylor remainder projected into each logit by the
derivative of the *initial* final LayerNorm and readout. In these units the
residual multiplier has been removed. -/
def projectedFinalError (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (η ε finalε β₁ β₂ : ℝ) (j : Token S) :=
  let x := streamAt r θ sl (fun _ : Fin 1 ↦ u) (layerGroups (List.finRange _)) 0
  let f := branchPath r θ sl u (.mlp (finalLayer S)) η ε finalε β₁ β₂
  (r.baseWidth : ℝ) * fderiv ℝ (LayerNorm.score r.normEps (effectiveReadout θ j)) x (remainder f)

/-- At a fixed first-step rate `0 < η ≤ 1`, on any joint width-depth path, the projected local
Taylor remainder `projectedFinalError` recovers `d` times the binary logit remainder, where `d` is
the depth ratio: with probability tending to one, the root mean square of their difference is below
any fixed fraction `δ` of `d` times that of the logit tangent. The projected term itself is allowed
to persist. -/
theorem gaussian_final_logit_projection_all_shapes (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {η ε finalε β₁ β₂ : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hf : 0 < finalε)
        (h₁ : β₁ < 1) (h₂ : β₂ < 1)
    (heads dims layers : ℕ → ℕ+)
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
        ℝ)) atTop atTop)
    (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop)
    (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) {δ : ℝ} (hd : 0 < δ) :
    Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
      let D := depthRatio r s
      (standardLaw s r v).real {θ | let out := finalStepLogits r θ (sl k) (u k) η ε finalε β₁ β₂
        let P := projectedFinalError r θ (sl k) (u k) η ε finalε β₁ β₂
        δ * (D * rms (tangent out)) ≤ rms (fun j ↦ D * remainder out j - P j)}) atTop (𝓝 0) := by
  obtain ⟨m, hm, J, jp, law⟩ := final_norm_law r v hv he hf
  let B := (r.baseWidth : ℝ)
  let C := 8 * Real.sqrt ((v : ℝ) * B)
  let A := rawCap B C (eighthCap ((v : ℝ) * B)) J
  let H := Real.sqrt (2 * (v : ℝ))
  let K := 3 * B * H * A ^ 2 / r.normEps
  let a := m ^ 2 / (m + ε * B)
  have ap : 0 < a := by dsimp [a, B]; positivity
  have limit :
      Tendsto (fun k ↦ (K * η ^ 2) /
          depthRatio r (binaryShape (heads k) (dims k) (layers k))) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (deep.atTop_div_const (by positivity : 0 < (r.baseDepth : ℝ)))
  apply squeeze_zero' (Eventually.of_forall fun _ ↦
      measureReal_nonneg) _ (law heads dims layers wide deep sl u)
  filter_upwards [limit.eventually_lt_const (by positivity : 0 < δ * (η * a) / 2)] with k bound
  apply measureReal_mono _ (measure_ne_top _ _)
  rintro θ fail ⟨data, stat⟩
  let s := binaryShape (heads k) (dims k) (layers k)
  let D := depthRatio r s
  let out := finalStepLogits r θ (sl k) (u k) η ε finalε β₁ β₂
  let P := projectedFinalError r θ (sl k) (u k) η ε finalε β₁ β₂
  have dp : 0 < D := depthRatio_pos r s
  have signal := FinalSignal.margin_of_mass r θ (sl k) (u k)
      (.mlp (finalLayer s)) hr he hf h₁ h₂ hm.le data.mass
  erw [mul_div_assoc, final_slope] at signal
  have tan :=
      mul_le_mul_of_nonneg_left ((le_abs_self _).trans (binary_difference (tangent out))) dp.le
  change η * a ≤ D * (tangent out 0 - tangent out 1) at signal
  let f := branchPath r θ (sl k) (u k) (.mlp (finalLayer s)) η ε finalε β₁ β₂
  have net := (final_raw_bounds r v θ (sl k) (u k) hr small he hf h₁ h₂ jp data stat).1
  have meanSquareBound : meanSquare (netChange f) ≤ η ^ 2 * A ^ 2 := by
    rw [← rms_sq]; exact (pow_le_pow_left₀ (Real.sqrt_nonneg _) net 2).trans_eq (mul_pow ..)
  have err : rms (fun j ↦ D * remainder out j - P j) ≤ (K * η ^ 2) / D := by
    apply rms_sup _ (by dsimp [K, B, H]; positivity [r.normEps_pos])
    intro j
    apply (final_mlp_logit_projection r θ (singletonStep r θ (sl k) (u k) η ε finalε β₁ β₂) (sl k)
      (fun _ : Fin 1 ↦ u k) 0 j).trans
    change (3 * B * rms (effectiveReadout θ j) / r.normEps) * meanSquare (netChange f) / D ≤ _
    apply div_le_div_of_nonneg_right _ dp.le
    have row : 3 * B * rms (effectiveReadout θ j) / r.normEps ≤ 3 * B * H / r.normEps :=
      div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_left (data.head j) (by dsimp only [B]; positivity)) r.normEps_pos.le
    exact (mul_le_mul row meanSquareBound (by rw [← rms_sq]; positivity)
      (by dsimp only [B, H]; positivity [r.normEps_pos])).trans_eq (by dsimp only [K]; ring)
  change δ * (D * rms (tangent out)) ≤ rms (fun j ↦ D * remainder out j - P j) at fail
  have strict := (fail.trans err).trans_lt bound
  let t := rms (tangent out)
  have lo : η * a ≤ D * (2 * t) := signal.trans tan
  change δ * (D * t) < δ * (η * a) / 2 at strict
  exact (not_lt_of_ge ((div_le_iff₀ (by norm_num : (0 : ℝ) < 2)).mpr
    ((mul_le_mul_of_nonneg_left lo hd.le).trans_eq
      (show δ * (D * (2 * t)) = δ * (D * t) * 2 by ring)))) strict

end JaxHPLean.Transformer.BranchSignal
