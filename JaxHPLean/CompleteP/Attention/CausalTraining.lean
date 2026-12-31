/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Attention.CausalMovement
public import JaxHPLean.Optimizers.AdamBounds

/-! Causal attention after an arbitrary zero-decay AdamW history. All
probability enters through the initial projection matrices. The deterministic
budget accounts for every preceding base rate, even on correlated minibatches. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open Finset GaussianMatrix MeasureTheory ProbabilityTheory
open scoped NNReal
variable {s : Shape} {B U : ℕ+} {T : ℕ}

/-- The movement budget of the first `k` AdamW steps: the sum of the base learning rates
`|rate j|`, `j < k`, times `momentCap β₁ β₂ / (1 - β₁)`, the bound on one bias-corrected Adam
direction. With this budget in place of the base rate, every weight stays within its Table 1
rate of its initial value (`train_parameter_budget`). -/
def trainingBudget (β₁ β₂ : ℝ) (rate : ℕ → ℝ) (k : ℕ) :=
  (∑ j ∈ range k, |rate j|) * (AdamW.momentCap β₁ β₂ / (1 - β₁))

private theorem budget_nonneg {β₁ β₂ : ℝ} (hv : 0 < β₂) (hv1 : β₂ < 1) (hβ : β₁ < Real.sqrt β₂)
    (rate : ℕ → ℝ) (k : ℕ) : 0 ≤ trainingBudget β₁ β₂ rate k := by
  have b1 := hβ.trans_le (Real.sqrt_le_one.mpr hv1.le)
  have gap := sub_pos.mpr ((div_lt_one (Real.sqrt_pos.mpr hv)).mpr hβ)
  dsimp [trainingBudget, AdamW.momentCap]; positivity

/-- Actual trained weights are within their Table 1 coordinate rates with
base rate replaced by the cumulative bias-corrected movement budget. -/
theorem train_parameter_budget (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : ℕ → Batch s B U) (rate : ℕ → ℝ) {ε finalε β₁ β₂ : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) (hb : 0 ≤ β₁) (hv : 0 < β₂) (hv1 : β₂ < 1)
        (hβ : β₁ < Real.sqrt β₂)
    (k : ℕ) (p : Parameter s) :
    let state := train r θ sl inputs targets rate ε finalε 0 β₁ β₂
    |(state k p).weight - θ p| ≤ (group r (trainingBudget β₁ β₂ rate k) 1 1 0 p).rate := by
  let state := train r θ sl inputs targets rate ε finalε 0 β₁ β₂
  let f := (group r 1 1 1 0 p).rate
  let A := AdamW.momentCap β₁ β₂ / (1 - β₁)
  have fp : 0 ≤ f := by
    cases p <;> (try cases ‹NormSite s›) <;> simp [f, group, CompleteP.multiplier, widthRatio] <;>
      positivity
  have decay (j) : (group r (rate j) ε finalε 0 p).decay = 0 := by
    cases p <;> (try cases ‹NormSite s›) <;> simp [group]
  have inc (j) : |(state (j + 1) p).weight - (state j p).weight| ≤ |rate j| * f * A := by
    have step := AdamW.train_displacement hb hv hv1 hβ (fun j ↦ group r (rate j) ε finalε 0)
      (fun _ ↦ 1)
          (fun j ↦ gradient (fun w ↦
              loss r w sl (inputs j) (targets j))) θ j p (group_epsilon_pos r _ _ he hf p)
    simpa only [state, train, decay, mul_zero, sub_zero, one_mul, group_rate_factor r (rate j),
        abs_mul, abs_of_nonneg fp, f, A] using step
  rw [group_rate_factor]
  change |(state k p).weight - θ p| ≤ trainingBudget β₁ β₂ rate k * f
  induction k with
  | zero => simp [trainingBudget, state, train, AdamW.train]
  | succ k ih =>
    apply (abs_sub_le _ (state k p).weight _).trans ((add_le_add (inc k) ih).trans_eq ?_)
    simp only [trainingBudget, sum_range_succ, A]; ring

/-- RMS change of a whole attention group from initialization to time k,
at a fixed incoming stream. Re-evaluating both endpoints on that stream
isolates the local update even when the stream comes from a trained model. -/
def trainedAttentionMovement (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : ℕ → Batch s B U) (rate : ℕ → ℝ) (ε finalε β₁ β₂ : ℝ)
    (k : ℕ) (l : Layer s) (x : Stream s T) (t : Fin T) :=
  let next := fun p ↦ (train r θ sl inputs targets rate ε finalε 0 β₁ β₂ k p).weight
  rms (residualBranch r (.attention l) next sl x t - residualBranch r (.attention l) θ sl x t)

/-- On the same Gaussian event the finite upper bound holds simultaneously
over every horizon, learning-rate schedule, minibatch history and incoming
stream. The bound grows with the actual cumulative base-rate budget. -/
theorem gaussian_causal_training_bound (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (l : Layer s) (T : ℕ)
    {ε finalε β₁ β₂ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (hb : 0 ≤ β₁) (hb₂ : 0 < β₂)
    (hb₂1 : β₂ < 1) (hβ : β₁ < Real.sqrt β₂) :
    let C := 8 * Real.sqrt ((v : ℝ) * r.baseWidth)
    (standardLaw s r v).real {θ | ∃ (B U : ℕ+) (sl : Fin s.heads → ℝ) (inputs targets : ℕ →
        Batch s B U)
      (rate : ℕ → ℝ) (k : ℕ) (x : Stream s T) (t : Fin T),
      causalMovementCap r s T (trainingBudget β₁ β₂ rate k) C / depthRatio r s <
        trainedAttentionMovement r θ sl inputs targets rate ε finalε β₁ β₂ k l x t} ≤
      4 * (5 / 8 : ℝ) ^ Fintype.card (Channel s) := by
  let C := 8 * Real.sqrt ((v : ℝ) * r.baseWidth)
  apply (measureReal_mono (μ :=
      standardLaw s r v) _ (measure_ne_top _ _)).trans (attention_exception r v hv l)
  rintro θ ⟨B, U, sl, inputs, targets, rate, k, x, t, failed⟩
  by_contra outside
  obtain ⟨fixed, spectral⟩ := not_or.mp outside
  have raw := causal_perturbation_upper r θ _ sl l x t (budget_nonneg hb₂ hb₂1 hβ rate k)
      (not_not.mp fixed)
    (by dsimp [C]; positivity : 0 ≤ C) (fun p ↦ le_of_not_gt fun hi ↦ spectral ⟨p, hi⟩)
    (train_parameter_budget r θ sl inputs targets rate he hf hb hb₂ hb₂1 hβ k)
  unfold trainedAttentionMovement at failed
  rw [residual_movement_eq] at failed
  exact (not_lt_of_ge (div_le_div_of_nonneg_right raw (depthRatio_pos r s).le)) failed


/-- Head-count-independent cap before division by the depth ratio. R bounds
the cumulative AdamW rate budget and T is the evaluation context length. -/
def uniformCausalCap (r : Recipe) (T : ℕ) (R C : ℝ) :=
  let D := 1 + r.baseWidth * (1 + 2 * R) + 2 * C
  let K := C + R * D
  R * (1 + r.baseWidth * T * K) + C * T * (R * D + 2 * C)

private theorem cap_le_uniform (r : Recipe) (s : Shape) (T : ℕ) {a R C : ℝ} (ha : 0 ≤ a)
    (hc : 0 ≤ C) (hR : 0 ≤ R) (le : a ≤ R) : causalMovementCap r s T a C ≤
        uniformCausalCap r T R C := by
  let D := fun z : ℝ ↦ 1 + r.baseWidth * (1 + 2 * z) + 2 * C
  have dp : 0 ≤ D a := by dsimp [D]; positivity
  have bd : D a ≤ D R := by dsimp [D]; gcongr
  have grow := mul_le_mul le bd dp hR
  have val : C + a * D a ≤ C + R * D R := by linarith only [grow]
  let E := (s.heads : ℝ) * D a * (C + a * D a + C)
  have soft : 2 * min (a * E) 1 * C ≤ 2 * C := by
    exact (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (min_le_right ..)
      (by norm_num : (0 : ℝ) ≤ 2)) hc).trans_eq (by ring)
  change a * (1 + r.baseWidth * T * (C + a * D a)) + C * T * (a * D a + 2 * min (a * E) 1 * C) ≤
    R * (1 + r.baseWidth * T * (C + R * D R)) + C * T * (R * D R + 2 * C)
  apply add_le_add
  · gcongr
  · exact mul_le_mul_of_nonneg_left (add_le_add grow soft) (by positivity)

/-- A whole attention group evaluated at its actual time-k weights and a
common incoming stream. This lets us compare any two trained endpoints. -/
def trainedAttentionAt (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : ℕ → Batch s B U)
    (rate : ℕ → ℝ) (ε finalε β₁ β₂ : ℝ) (k : ℕ) (l : Layer s) (x : Stream s T) (t : Fin T) :=
  residualBranch r (.attention l)
      (fun p ↦ (train r θ sl inputs targets rate ε finalε 0 β₁ β₂ k p).weight) sl x t

open Filter
open scoped Topology

/-- The literal mean-square lower scale in CompleteP v4 Desideratum 2 fails
for the modeled attention group. Multiplying mean squared movement by layer
count still gives zero in probability. One event controls every pair of
training times whose cumulative budgets are bounded, on arbitrary data. -/
theorem causal_squared_movement_limit (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (T : ℕ) {R δ : ℝ}
    (hR : 0 ≤ R) (hd : 0 < δ)
    {ε finalε β₁ β₂ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (hb : 0 ≤ β₁) (hb₂ : 0 < β₂)
    (hb₂1 : β₂ < 1) (hβ : β₁ < Real.sqrt β₂) (shape : ℕ → Shape)
    (wide : Tendsto (fun n ↦ (Fintype.card (Channel (shape n)) : ℝ)) atTop atTop)
    (deep : Tendsto (fun n ↦ ((shape n).layers : ℝ)) atTop atTop) (l : (n : ℕ) → Layer (shape n)) :
    Tendsto (fun n ↦ let s := shape n
      (standardLaw s r v).real {θ | ∃ (B U : ℕ+) (sl : Fin s.heads → ℝ) (inputs targets : ℕ →
          Batch s B U)
        (rate : ℕ → ℝ) (i j : ℕ) (x : Stream s T) (t : Fin T),
        trainingBudget β₁ β₂ rate i ≤ R ∧ trainingBudget β₁ β₂ rate j ≤ R ∧ δ ≤ (s.layers : ℝ) *
          meanSquare (trainedAttentionAt r θ sl inputs targets rate ε finalε β₁ β₂ j (l n) x t -
            trainedAttentionAt r θ sl inputs targets rate ε finalε β₁ β₂ i (l n) x t)})
      atTop (𝓝 0) := by
  let C := 8 * Real.sqrt ((v : ℝ) * r.baseWidth)
  let Q := uniformCausalCap r T R C
  have hc : 0 ≤ C := by dsimp [C]; positivity
  have lim : Tendsto (fun n ↦ (2 * r.baseDepth * Q) ^ 2 / ((shape n).layers : ℝ)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop deep
  have tail : Tendsto (fun n ↦ (5 / 8 : ℝ) ^ Fintype.card (Channel (shape n))) atTop (𝓝 0) :=
    pow_channels_tendsto_zero wide (by norm_num) (by norm_num)
  apply squeeze_zero' (Eventually.of_forall fun _ ↦
      measureReal_nonneg) _ (by simpa only [mul_zero] using tail.const_mul 4)
  filter_upwards [lim.eventually_lt_const hd] with n below
  apply (measureReal_mono (μ :=
      standardLaw (shape n) r v) _ (measure_ne_top _ _)).trans (attention_exception r v hv (l n))
  rintro θ ⟨B, U, sl, inputs, targets, rate, i, j, x, t, bi, bj, fail⟩
  by_contra outside
  obtain ⟨fixed, spectral⟩ := not_or.mp outside
  let d := depthRatio r (shape n)
  have dp : 0 < d := depthRatio_pos r (shape n)
  let z := fun k ↦ trainedAttentionAt r θ sl inputs targets rate ε finalε β₁ β₂ k (l n) x t
  let z₀ := residualBranch r (.attention (l n)) θ sl x t
  have cap (k) (bound : trainingBudget β₁ β₂ rate k ≤ R) : rms (z k - z₀) ≤ Q / d := by
    have ratepos := budget_nonneg hb₂ hb₂1 hβ rate k
    have raw := causal_perturbation_upper r θ _ sl (l n) x t ratepos (not_not.mp fixed) hc
      (fun p ↦ le_of_not_gt fun hi ↦ spectral ⟨p, hi⟩)
          (train_parameter_budget r θ sl inputs targets rate he hf hb hb₂ hb₂1 hβ k)
    dsimp only [z, z₀, trainedAttentionAt]
    rw [residual_movement_eq]
    exact div_le_div_of_nonneg_right (raw.trans (cap_le_uniform r _ T ratepos hc hR bound)) dp.le
  have reverse : rms (z₀ - z i) = rms (z i - z₀) :=
      by simp only [rms, meanSquare, Pi.sub_apply, sub_sq_comm]
  have dist :=
      (rms_add (z j - z₀) (z₀ - z i)).trans (add_le_add (cap j bj) (reverse.le.trans (cap i bi)))
  rw [sub_add_sub_cancel] at dist
  have sq := pow_le_pow_left₀ (Real.sqrt_nonneg _) dist 2
  change rms (z j - z i) ^ 2 ≤ (Q / d + Q / d) ^ 2 at sq
  rw [rms_sq] at sq
  have lp : (0 : ℝ) < (shape n).layers := by positivity
  have eq : ((shape n).layers : ℝ) * (Q / d + Q / d) ^ 2 = (2 * r.baseDepth * Q) ^ 2 /
      ((shape n).layers : ℝ) := by
    dsimp [d, depthRatio]; field_simp; ring
  exact (not_le_of_gt below) (fail.trans ((mul_le_mul_of_nonneg_left sq lp.le).trans_eq eq))

end JaxHPLean.Transformer.BranchSignal
