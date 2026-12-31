/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Remainder.WholeGroupLaziness
public import Mathlib.MeasureTheory.Function.Floor

/-! Choose the batch size before initialization. The label-count rule remains
a function of the initial prediction. All larger batch sizes satisfy the
same relative-error tolerance outside one set of small probability. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set GaussianMatrix
open scoped Topology NNReal
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- Each whole branch is tested on its own optimizer displacement and the same two logits. -/
def smallGroupResponse (out : ℝ → Fin 2 → ℝ) (δ : ℝ) : Prop :=
  nonlinearLogitPath out ∧ 0 < tangent out 0 - tangent out 1 ∧ 0 < rms (tangent out) ∧
    rms (remainder out) < δ * rms (tangent out)

/-- Use k hard class-one labels in B copies. Both labels must occur. -/
def countedResponse (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (η ε finalε β₁ β₂ δ : ℝ) (B : ℕ+) (k : ℕ) : Prop :=
  0 < k ∧ k < B ∧ ∀ g : ResidualGroup S,
    smallGroupResponse (copyStepLogits r θ sl u (countedLabels B k) g η ε finalε β₁ β₂) δ

/-- Choose k from the initial prediction on the repeated token. -/
def nearMatchResponse (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (η ε finalε β₁ β₂ δ : ℝ) (B : ℕ+) : Prop :=
  countedResponse r θ sl u η ε finalε β₁ β₂ δ B
    (lowerCount B (classOneProb (binaryMargin r θ sl u)))

private theorem small_response_open {s : Shape} (g : ResidualGroup s) (δ : ℝ)
    (next : Weights s → Weights s) (cn : Continuous next)
    (f : Weights s → Fin 2 → ℝ) (score : ∀ j, ContDiff ℝ 1 (fun w ↦ f w j)) :
    IsOpen {θ | smallGroupResponse (fun a ↦ f (groupPath g θ (next θ) a)) δ} := by
  let out := fun (θ : Weights s) a ↦ f (groupPath g θ (next θ) a)
  have path (a : ℝ) : Continuous (fun θ ↦ groupPath g θ (next θ) a) := by
    apply continuous_pi; intro p
    by_cases own : owner p = some g <;> simp only [groupPath, own, ite_true, ite_false]
    · exact (continuous_apply p).add (continuous_const.mul
        (((continuous_apply p).comp cn).sub (continuous_apply p)))
    · exact continuous_apply p
  have val (a : ℝ) (j : Fin 2) : Continuous (fun θ ↦ out θ a j) :=
      (score j).continuous.comp (path a)
  have tan (j : Fin 2) : Continuous (fun θ ↦ tangent (out θ) j) :=
      group_tangent_continuous g cn (score j)
  have remn (j : Fin 2) : Continuous (fun θ ↦ remainder (out θ) j) :=
      ((val 1 j).sub (val 0 j)).sub (tan j)
  have norm {v : Weights s → Fin 2 → ℝ} (c : ∀ j, Continuous (fun θ ↦ v θ j)) :
      Continuous (fun θ ↦ rms (v θ)) := by unfold rms meanSquare average; fun_prop
  have nl : IsOpen {θ | nonlinearLogitPath (out θ)} := by
    simp only [nonlinearLogitPath, ofPred_exists]
    exact isOpen_iUnion fun a ↦ isOpen_iUnion fun j ↦ isOpen_ne_fun (val a j)
        ((val 0 j).add (continuous_const.mul (tan j)))
  exact nl.inter ((isOpen_lt continuous_const ((tan 0).sub (tan 1))).inter
    ((isOpen_lt continuous_const (norm tan)).inter
      (isOpen_lt (norm remn) (continuous_const.mul (norm tan)))))

theorem countedResponse_measurable (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (B : ℕ+) (k : ℕ)
    {η ε finalε β₁ β₂ δ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    MeasurableSet {θ | countedResponse r θ sl u η ε finalε β₁ β₂ δ B k} := by
  let labels := countedLabels B k
  have cn := first_weights_continuous (B := B) (T := 1) r sl
    (fun _ _ _ ↦ u) (fun _ b _ ↦ labels b) (fun _ ↦ η) 0 he hf h₁ h₂
  have score (j : Fin 2) := logits_contDiff (s := S) r (θ := id) (fun p ↦ contDiff_apply _ _ p) sl
    (fun _ : Fin 1 ↦ u) 0 j
  unfold countedResponse
  simp only [ofPred_and, ofPred_forall]
  exact (MeasurableSet.const _).inter ((MeasurableSet.const _).inter
    (MeasurableSet.iInter fun g ↦ (small_response_open g δ _ cn _ score).measurableSet))

theorem nearMatchResponse_measurable (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (B : ℕ+)
    {η ε finalε β₁ β₂ δ : ℝ} (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    MeasurableSet {θ | nearMatchResponse r θ sl u η ε finalε β₁ β₂ δ B} := by
  let count := fun θ ↦ lowerCount B (classOneProb (binaryMargin r θ sl u))
  have score (j : Fin 2) := logits_contDiff (s := S) r (θ := id) (fun p ↦ contDiff_apply _ _ p) sl
    (fun _ : Fin 1 ↦ u) 0 j
  have mm : Measurable (fun θ ↦ binaryMargin r θ sl u) :=
      ((score 0).continuous.sub (score 1).continuous).measurable
  have mc : Measurable count := by unfold count lowerCount classOneProb; fun_prop
  have eq : {θ | nearMatchResponse r θ sl u η ε finalε β₁ β₂ δ B} =
      ⋃ k : ℕ, {θ | count θ = k} ∩ {θ | countedResponse r θ sl u η ε finalε β₁ β₂ δ B k} := by
    ext θ; simp [nearMatchResponse, count]
  rw [eq]
  exact MeasurableSet.iUnion fun k ↦ (measurableSet_eq_fun mc measurable_const).inter
    (countedResponse_measurable r sl u B k he hf h₁ h₂)

/-- At every shape, the probability that the explicit count rule fails at
even one batch size B ≥ n tends to zero as the deterministic cutoff n grows.
This allows arbitrary prescribed tolerances and failure probabilities at
successive shapes, with the batch sizes fixed before the draws. -/
theorem gaussian_near_match_limit (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {i j : Channel S}
    (ne : i ≠ j) (sl : Fin h → ℝ) (u : Token S) {η ε finalε β₁ β₂ δ : ℝ}
    (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) (hd : 0 < δ) :
    Tendsto (fun n : ℕ ↦ (standardLaw S r v).real {θ | ∃ B : ℕ+, n ≤ B ∧
      ¬nearMatchResponse r θ sl u η ε finalε β₁ β₂ δ B}) atTop (𝓝 0) := by
  let μ := standardLaw S r v
  let bad := fun n : ℕ ↦ {θ : Weights S | ∃ B : ℕ+, n ≤ B ∧
      ¬nearMatchResponse r θ sl u η ε finalε β₁ β₂ δ B}
  have meas (n) : MeasurableSet (bad n) := by
    simp only [bad, ofPred_exists, ofPred_and]
    apply MeasurableSet.iUnion; intro B
    exact (MeasurableSet.const _).inter (nearMatchResponse_measurable r sl u B he hf h₁ h₂).compl
  have decreasing : Antitone bad := by rintro m n mn θ ⟨B, le, fail⟩; exact ⟨B, mn.trans le, fail⟩
  have null : μ (⋂ n, bad n) = 0 := by
    apply measure_eq_zero_iff_ae_notMem.mpr
    filter_upwards [gaussian_whole_group_lazy_batches r v hv ne sl hr he hf h₁ h₂] with θ law
    obtain ⟨n, good⟩ := law u δ hd
    intro outside
    obtain ⟨B, large, fail⟩ := mem_iInter.mp outside n
    exact fail (good B large)
  have lim := tendsto_measure_iInter_atTop (μ := μ)
      (fun n ↦ (meas n).nullMeasurableSet) decreasing ⟨0, measure_ne_top _ _⟩
  rw [null] at lim
  simpa only [ENNReal.toReal_zero] using! (ENNReal.tendsto_toReal ENNReal.zero_ne_top).comp lim

/-- For any sequence of shapes and positive tolerances, choose all batch-size
cutoffs before drawing any weights. The failure budget can tend to zero at
any prescribed rate. Only the label counts use the initial predictions. -/
theorem gaussian_near_match_cutoffs (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    (heads dims layers : ℕ → ℕ+)
        (i j : (k : ℕ) → Channel (binaryShape (heads k) (dims k) (layers k)))
    (ne : ∀ k, i k ≠ j k) (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2)
    {η ε finalε β₁ β₂ : ℝ} (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (δ ρ : ℕ → ℝ) (hd : ∀ k, 0 < δ k) (hp : ∀ k, 0 < ρ k) :
    ∃ cutoff : ℕ → ℕ, ∀ k, let s := binaryShape (heads k) (dims k) (layers k)
      (standardLaw s r v).real {θ | ∃ B : ℕ+, cutoff k ≤ B ∧
        ¬nearMatchResponse r θ (sl k) (u k) η ε finalε β₁ β₂ (δ k) B} < ρ k := by
  have one (k : ℕ) := ((gaussian_near_match_limit r v hv (ne k) (sl k) (u k)
    hr he hf h₁ h₂ (hd k)).eventually_lt_const (hp k)).exists
  exact ⟨fun k ↦ (one k).choose, fun k ↦ (one k).choose_spec⟩

end JaxHPLean.Transformer.BranchSignal
