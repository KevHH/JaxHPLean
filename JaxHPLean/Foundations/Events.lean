/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import Mathlib.Probability.Notation
public import Mathlib.Order.Filter.AtTopBot.Basic

/-! Events whose probabilities are too small to cover the sample space. -/

@[expose] public section

noncomputable section
namespace JaxHPLean
open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

/-- Two events whose probabilities sum to less than one cannot cover the sample space. -/
theorem not_cover {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {A B : Set Ω} (hA : μ.real A ≤ 1 / 2) (hB : μ.real B < 1 / 2)
    (cover : ∀ z, z ∈ A ∨ z ∈ B) : False := by
  have h := measureReal_union_le (μ := μ) A B
  rw [show A ∪ B = univ from eq_univ_of_forall cover, probReal_univ] at h
  linarith

/-- A union of two rare events is rare, even when the spaces vary with width. -/
theorem rareUnion {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : (n : ℕ) → Measure (Ω n)}
    {A B : (n : ℕ) → Set (Ω n)}
    (ha : Tendsto (fun n ↦ (μ n).real (A n)) atTop (𝓝 0))
    (hb : Tendsto (fun n ↦ (μ n).real (B n)) atTop (𝓝 0)) :
    Tendsto (fun n ↦ (μ n).real (A n ∪ B n)) atTop (𝓝 0) :=
  squeeze_zero (fun _ ↦ measureReal_nonneg) (fun _ ↦ measureReal_union_le _ _)
    (by simpa only [add_zero] using ha.add hb)

/-- Two sequences of events with vanishing probabilities cannot cover every draw. -/
theorem rare_not_cover {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : (n : ℕ) → Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {A B : (n : ℕ) → Set (Ω n)}
    (ha : Tendsto (fun n ↦ (μ n).real (A n)) atTop (𝓝 0))
    (hb : Tendsto (fun n ↦ (μ n).real (B n)) atTop (𝓝 0))
    (cover : ∀ n z, z ∈ A n ∨ z ∈ B n) : False := by
  have half := gt_mem_nhds (by norm_num : (0 : ℝ) < 1 / 2)
  obtain ⟨n, hA, hB⟩ := ((ha.eventually half).and (hb.eventually half)).exists
  exact not_cover hA.le hB (cover n)

end JaxHPLean
