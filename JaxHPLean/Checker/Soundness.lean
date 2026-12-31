/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Moments
public import JaxHPLean.Checker.Syntax
public import Mathlib.Data.Rat.Cast.Order
public import Mathlib.Tactic.NormNum

/-! A small straight-line residual language. Rules are claims requiring semantic
proofs; syntactic acceptance alone never proves a supplied black box behaves so. -/

@[expose] public section

noncomputable section

namespace JaxHPLean
open MeasureTheory

theorem factor_nonneg (nodes : List Node) (valid : check nodes = true) : 0 ≤ factor nodes := by
  induction nodes with
  | nil => simp [factor]
  | cons s ss ih =>
    have hv := (check_iff _).mp valid
    have head := (hv s (by simp)).1
    have tail := ih ((check_iff _).mpr fun t ht ↦ hv t (by simp [ht]))
    exact mul_nonneg head tail

/-- What the branch keys mean: `B key ω` is the function that the branch with that key applies to
the stream, on the outcome `ω`. -/
abbrev Branches (Ω : Type*) (n : ℕ) := String → Ω → Vec n → Vec n

/-- The random stream after the node `s`: `h + scale * branch h`, on each outcome. -/
def next {Ω : Type*} {n : ℕ} (B : Branches Ω n) (s : Node) (h : Ω → Vec n) : Ω → Vec n :=
  fun ω ↦ residual (s.scale : ℝ) (h ω) (B s.branch ω (h ω))

/-- The random stream after running the nodes in order from the stream `h`. -/
def denote {Ω : Type*} {n : ℕ} (B : Branches Ω n) : List Node → (Ω → Vec n) → Ω → Vec n
  | [], h => h
  | s :: ss, h => denote B ss (next B s h)

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {n : ℕ}

/-- What the rule of `s` claims about the stream `h` and the branch output `b` under `μ`, together
with the integrability of `MomentDomain`. A node without a claim asserts only integrability. -/
def RuleHolds (μ : Measure Ω) (s : Node) (h b : Ω → Vec n) : Prop :=
  MomentDomain μ h b ∧ match s.rule with
  | .orthogonal v =>
      expectedPairing μ h b = 0 ∧ expectedMeanSquare μ b ≤ (v : ℝ) * expectedMeanSquare μ h
  | .aligned d v => expectedPairing μ h b ≤ (d : ℝ) * expectedMeanSquare μ h ∧
      expectedMeanSquare μ b ≤ (v : ℝ) * expectedMeanSquare μ h
  | .pairingBudget κ =>
      2 * (s.scale : ℝ) * expectedPairing μ h b + (s.scale : ℝ) ^ 2 * expectedMeanSquare μ b ≤
        (κ : ℝ) * expectedMeanSquare μ h
  | .unknown => True

/-- The environment must prove each rule on the actual reachable random stream.
Reusing a branch key supplies no independence theorem. -/
def ContractsHold (μ : Measure Ω) (B : Branches Ω n) : List Node → (Ω → Vec n) → Prop
  | [], h => Integrable (fun ω ↦ meanSquare (h ω)) μ
  | s :: ss, h => RuleHolds μ s h (fun ω ↦ B s.branch ω (h ω)) ∧
      ContractsHold μ B ss (next B s h)

theorem node_sound {s : Node} {h b : Ω → Vec n} (valid : s.Valid)
    (holds : RuleHolds μ s h b) :
    expectedMeanSquare μ (fun ω ↦ residual (s.scale : ℝ) (h ω) (b ω)) ≤
      (s.factor : ℝ) * expectedMeanSquare μ h := by
  rcases holds with ⟨D, H⟩
  have hf : (s.factor : ℝ) = 1 + (s.budget : ℝ) := by simp [Node.factor]
  rw [hf]
  apply (pairing_budget_iff D (s.scale : ℝ) (s.budget : ℝ)).mpr
  cases hr : s.rule with
  | orthogonal v =>
    simp only [hr] at H
    simp only [Node.budget, hr, Rat.cast_mul, Rat.cast_pow]
    rw [H.1]
    nlinarith [mul_le_mul_of_nonneg_left H.2 (sq_nonneg (s.scale : ℝ))]
  | aligned d v =>
    simp only [hr] at H
    have hav : 0 ≤ s.scale ∧ 0 ≤ v := by simpa [Node.Valid, hr] using valid.2
    have ha : 0 ≤ (s.scale : ℝ) := by exact_mod_cast hav.1
    simp only [Node.budget, hr, Rat.cast_add,
      Rat.cast_mul, Rat.cast_pow, Rat.cast_ofNat]
    nlinarith [mul_le_mul_of_nonneg_left H.1 (show 0 ≤ 2 * (s.scale : ℝ) by positivity),
      mul_le_mul_of_nonneg_left H.2 (sq_nonneg (s.scale : ℝ))]
  | pairingBudget κ =>
    simpa [Node.budget, hr] using H
  | unknown => exact False.elim (by simpa [hr] using valid.2)

/-- If the executable check accepts a chain of residual nodes and the caller
proves each node's moment contract on the stream that actually reaches it
(`ContractsHold`), expected mean square grows by at most the reported factor.
Acceptance alone proves nothing about a branch. -/
theorem checker_sound (B : Branches Ω n) (nodes : List Node) (h : Ω → Vec n)
    (accepted : check nodes = true) (contracts : ContractsHold μ B nodes h) :
    expectedMeanSquare μ (denote B nodes h) ≤ (factor nodes : ℝ) * expectedMeanSquare μ h := by
  induction nodes generalizing h with
  | nil => simp [denote, factor]
  | cons s ss ih =>
    have hv := (check_iff _).mp accepted
    have headValid : s.Valid := hv s (by simp)
    have tailValid : check ss = true := (check_iff _).mpr fun t ht ↦ hv t (by simp [ht])
    have htail := ih (next B s h) tailValid contracts.2
    have hstep := node_sound headValid contracts.1
    have hnonneg : 0 ≤ (factor ss : ℝ) := by
      apply Rat.cast_nonneg.mpr
      exact factor_nonneg ss tailValid
    calc
      expectedMeanSquare μ (denote B (s :: ss) h) ≤
          (factor ss : ℝ) * expectedMeanSquare μ (next B s h) := htail
      _ ≤ (factor ss : ℝ) * ((s.factor : ℝ) * expectedMeanSquare μ h) :=
        mul_le_mul_of_nonneg_left hstep hnonneg
      _ = (factor (s :: ss) : ℝ) * expectedMeanSquare μ h := by simp [factor]; ring

end JaxHPLean
