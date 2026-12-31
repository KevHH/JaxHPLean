/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Remainder.GroupAnalytic
public import JaxHPLean.CompleteP.Model.RepeatedTraining

/-! Taylor errors of actual minibatch updates, measured after the full
transformer. At almost every fixed base rate, a pairwise margin with a
nonzero tangent also has a nonzero remainder. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.RepeatedTraining
open MeasureTheory
variable {s : Shape} {B T : ℕ+} {n : ℕ}

/-- Evaluate the logits along the first trained displacement of a whole
residual group. The evaluation context may differ from the training inputs. -/
def firstGroupLogits (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T)
    (tok : Fin n → Token s) (t : Fin n) (g : ResidualGroup s) (η ε finalε β₁ β₂ z : ℝ) :=
  let next := BranchSignal.firstWeights r θ sl inputs targets η ε finalε β₁ β₂
  logits r (groupPath g θ next z) sl tok t

/-- For almost every base rate `a` and almost every draw `θ` of `μ`, the logit margin
`logit u - logit w` along the first trained step of a residual group is never exactly linear:
a nonzero tangent forces a nonzero remainder. The first AdamW step is linear in the rate, so the
path at rate `a` is the unit-rate path run `a` times as fast (`first_group_rescale`), and
`ae_group_margin_remainder` applies to the unit-rate path. -/
theorem first_margin_remainder (r : Recipe) (μ : Measure (Weights s)) [IsFiniteMeasure μ]
    (sl : Fin s.heads → ℝ) (inputs targets : Batch s B T) (tok : Fin n → Token s) (t : Fin n)
    (u w : Token s) (g : ResidualGroup s) {ε finalε β₁ β₂ : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    ∀ᵐ a : ℝ ∂volume, ∀ᵐ θ ∂μ,
      let f := firstGroupLogits r θ sl inputs targets tok t g a ε finalε β₁ β₂
      tangent f u - tangent f w ≠ 0 → remainder f u - remainder f w ≠ 0 := by
  let next := fun θ b ↦ BranchSignal.firstWeights r θ sl inputs targets b ε finalε β₁ β₂
  have step : Continuous (fun θ ↦ next θ 1) :=
    first_weights_continuous (s := s) r sl (fun _ ↦ inputs) (fun _ ↦ targets)
        (fun _ ↦ 1) 0 he hf h₁ h₂
  filter_upwards [ae_group_margin_remainder r μ _ step sl tok t u w g] with a draws
  filter_upwards [draws] with θ valid
  let path := fun b ↦ groupPath g θ (next θ b)
  let margin := fun q : Weights s ↦ logits r q sl tok t u - logits r q sl tok t w
  let M := fun z ↦ margin (path 1 z)
  intro f nz err
  have scale z : f z u - f z w = M (z * a) :=
    congrArg margin (first_group_rescale r θ sl inputs targets g a ε finalε h₁ h₂ z)
  have logit j := logits_contDiff (s := s) (θ := id) r (fun p ↦ contDiff_apply _ _ p) sl tok t j
  have df j : HasDerivAt (fun z ↦ f z j) (tangent f j) 0 :=
    (group_deriv g θ _ ((logit j).differentiable (by decide) θ)).differentiableAt.hasDerivAt
  have dM : HasDerivAt M (deriv M 0) (0 * a) := by
    rw [zero_mul]
    have diff := ((logit u).sub (logit w)).differentiable (by decide) θ
    exact (group_deriv g θ _ diff).differentiableAt.hasDerivAt
  have dm := dM.comp 0 (show HasDerivAt (fun z : ℝ ↦ z * a) a 0 by
    simpa using (hasDerivAt_id (0 : ℝ)).mul_const a)
  have linear : tangent f u - tangent f w = a * deriv M 0 := by
    rw [← ((df u).sub (df w)).deriv]
    change deriv (fun z ↦ f z u - f z w) 0 = _
    rw [funext scale]; exact dm.deriv.trans (mul_comm _ _)
  have hd : deriv M 0 ≠ 0 := (mul_ne_zero_iff.mp (linear.symm.trans_ne nz)).2
  apply valid hd
  change M a = M 0 + a * deriv M 0
  have endpt := scale 1
  have start := scale 0
  simp only [one_mul, zero_mul] at endpt start
  simp only [remainder, netChange] at err
  linarith only [linear, err, endpt, start]

end JaxHPLean.Transformer.RepeatedTraining

namespace JaxHPLean.Transformer.BranchSignal
variable {h d L B : ℕ+}
local notation "S" => binaryShape h d L

/-- Both logits on the repeated token after inserting only the trained group. -/
def copyStepLogits (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (labels : Fin B → Fin 2) (g : ResidualGroup S) (η ε finalε β₁ β₂ a : ℝ) :=
  let next := fun p ↦ (train (B := B) (T := 1) r θ sl (fun _ _ _ ↦ u)
    (fun _ b _ ↦ labels b) (fun _ ↦ η) ε finalε 0 β₁ β₂ 1 p).weight
  logits r (groupPath g θ next a) sl (fun _ : Fin 1 ↦ u) 0

end JaxHPLean.Transformer.BranchSignal
