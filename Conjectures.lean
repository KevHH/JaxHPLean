/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Desiderata

/-! Two open questions about the first AdamW step of the last MLP and their consequences. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Desiderata.CompleteP
open Transformer Transformer.BranchSignal MeasureTheory Filter Set
open scoped NNReal Topology

/-- Open conjecture. At a fixed rate the last whole MLP, including its input LayerNorm,
has a logit remainder larger than a fixed fraction of the tangent on typical draws.
`final_mlp_remainder_is_local` reduces this to a projection of the branch remainder.
A lower bound that survives the final LayerNorm and readout is missing. -/
@[blueprint "open:completep-3" (title := /-- OPEN: Desideratum 3 for the last whole MLP -/)
  (statement := /-- For $v > 0$, $0 < \eta \le 1$, both epsilons positive and
    $\beta_1, \beta_2 < 1$, \cref{des:completep-3} holds for the last whole MLP, including
    its input LayerNorm, measured at the logits. -/)]
theorem desideratum3_last_mlp (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {η ε finalε β₁ β₂ : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    Desideratum3LastMLP r v η ε finalε β₁ β₂ := by
  sorry

/-- The conjectured logit bound also gives the version that permits equality. -/
theorem fixed_rate_feature_learning (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {η ε finalε β₁ β₂ : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    FixedRateFeatureLearning r v η ε finalε β₁ β₂ :=
  desideratum3_last_mlp_implies (desideratum3_last_mlp r v hv hr small he hf h₁ h₂)

/-- Open conjecture. The mean fourth power of positive preactivations in the last MLP
stays above a fixed positive threshold on typical draws. A lower tail estimate uniform
over growing shapes is missing. Together with `decoupled_law`, this would give the fixed-rate
bound of `weights_remainder_lower` without a condition on the draw. -/
@[blueprint "open:hidden-active-typical"
  (title := /-- OPEN: hidden units are active on typical draws -/)
  (statement := /-- For $v > 0$ there is a $c_4 > 0$ such that along every path satisfying
    \cref{asm:grows}, for every choice of slopes and input tokens, the probability of
    \cref{asm:hidden-active} tends to one. -/)]
theorem hidden_active_typical (r : Recipe) (v : ℝ≥0) (hv : 0 < v) :
    ∃ c₄ > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | ¬ActiveUnits r θ (sl k) (u k) c₄}) atTop (𝓝 0) := by
  sorry

/-- Assuming typical activity, the weight step with input LayerNorm fixed has remainder
at least `c η³` and tangent at most `K η` in branch output RMS with probability tending to one. -/
theorem weights_lower_bound_of_typical (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) :
    ∃ c > (0 : ℝ), ∃ K : ℝ, ∀ {η β₁ β₂ : ℝ}, 0 < η → η ≤ 1 → β₁ < 1 → β₂ < 1 →
      ∀ (heads dims layers : ℕ → ℕ+), Grows heads dims layers →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | rms (remainder (weightStepBranch r θ (sl k) (u k) η ε finalε β₁ β₂)) < c * η ^ 3 ∨
          K * η < rms (tangent (weightStepBranch r θ (sl k) (u k) η ε finalε β₁ β₂))})
        atTop (𝓝 0) := by
  obtain ⟨c₄, hc, typical⟩ := hidden_active_typical r v hv
  obtain ⟨m₀, hm, U₀, hU, K, bound⟩ := weights_remainder_lower r v hv he hf
  let c := lbMean r v ε m₀ c₄ (eighthCap ((v : ℝ) * r.baseWidth)) / (4 * Real.sqrt U₀)
  refine ⟨c, div_pos (lbMean_pos r hv he hm hc) (by positivity), K, ?_⟩
  intro η β₁ β₂ hr small h₁ h₂ heads dims layers g sl u
  have lower := bound hc hr small h₁ h₂ heads dims layers g sl u
  have active := typical heads dims layers g.1 g.2 sl u
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _
    (by simpa only [add_zero] using lower.add active)
  intro k
  refine (measureReal_mono (h₂ := measure_ne_top _ _) ?_).trans (measureReal_union_le _ _)
  intro θ fail
  by_cases h : ActiveUnits r θ (sl k) (u k) c₄
  · exact Or.inl ⟨h, fail⟩
  · exact Or.inr h

end JaxHPLean.Desiderata.CompleteP
