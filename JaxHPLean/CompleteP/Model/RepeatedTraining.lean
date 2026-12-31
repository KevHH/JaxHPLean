/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.GroupResponse
public import Mathlib.Analysis.Calculus.Deriv.Slope

/-! AdamW on a repeated supervised minibatch with zero decay. The first weight
increment is exactly linear in the base rate. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.RepeatedTraining
open Filter
open scoped Topology
variable {s : Shape} {B T : ℕ+}

/-- The actual training trajectory with the same minibatch at every step,
zero decay, zero initial moments, and constant base rate a. -/
def run (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (inputs targets : Batch s B T)
    (ε finalε β₁ β₂ : ℝ) (k : ℕ) (a : ℝ) :=
  train r θ sl (fun _ ↦ inputs) (fun _ ↦ targets) (fun _ ↦ a) ε finalε 0 β₁ β₂ k

/-- Direction of the first step per unit base learning rate. -/
def unitDirection (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (inputs targets : Batch s B T)
    (ε finalε : ℝ) (p : Parameter s) :=
  let g := gradient (fun w ↦ loss r w sl inputs targets) θ p
  let gp := group r 1 ε finalε 0 p
  (-gp.rate) * (g / (|g| + gp.epsilon))

theorem group_rate (r : Recipe) (a ε finalε : ℝ) (p : Parameter s) :
    group r a ε finalε 0 p = ⟨a * (group r 1 ε finalε 0 p).rate, (group r 1 ε finalε 0 p).epsilon,
        0⟩ := by
  cases p <;> (try cases ‹NormSite s›) <;> simp [group]

/-- The first zero-decay weight increment is exactly linear in the base
rate for every minibatch. Bias correction removes both beta parameters. -/
theorem first_weight (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T)
    (a ε finalε : ℝ) {β₁ β₂ : ℝ} (h₁ : β₁ < 1) (h₂ : β₂ < 1) (p : Parameter s) :
    (run r θ sl inputs targets ε finalε β₁ β₂ 1 a p).weight =
      θ p + a * unitDirection r θ sl inputs targets ε finalε p := by
  simp only [run, train, AdamW.train, one_mul, AdamW.first_step h₁ h₂, group_rate r a ε finalε,
      unitDirection]
  ring

/-- Scaling the first base rate scales the displacement of an entire group,
including its pre-LayerNorm, on any fixed training minibatch. -/
theorem first_group_rescale (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T)
    (g : ResidualGroup s) (a ε finalε : ℝ) {β₁ β₂ : ℝ} (h₁ : β₁ < 1) (h₂ : β₂ < 1) (z : ℝ) :
    let w := fun b p ↦ (run r θ sl inputs targets ε finalε β₁ β₂ 1 b p).weight
    groupPath g θ (w a) z = groupPath g θ (w 1) (z * a) := by
  intro w; funext p
  by_cases hp : owner p = some g
  · simp only [groupPath, hp, ite_true, w,
      first_weight r θ sl inputs targets _ ε finalε h₁ h₂]; ring
  · simp only [groupPath, hp, ite_false]

end JaxHPLean.Transformer.RepeatedTraining

namespace JaxHPLean.Transformer.BranchSignal
variable {s : Shape} {B T : ℕ+}

/-- All weights after the first AdamW step of `RepeatedTraining.run` at base rate `η`: the
step that the first-step theorems study. -/
def firstWeights (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (inputs targets : Batch s B T)
    (η ε finalε β₁ β₂ : ℝ) : Weights s :=
  fun p ↦ (RepeatedTraining.run r θ sl inputs targets ε finalε β₁ β₂ 1 η p).weight

end JaxHPLean.Transformer.BranchSignal
