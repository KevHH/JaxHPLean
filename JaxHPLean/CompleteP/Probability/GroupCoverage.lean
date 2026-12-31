/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Averages
public import Mathlib.MeasureTheory.Integral.Bochner.Set

/-! The fraction of a finite family of events that occur on one draw. A bound for
every preselected index controls that fraction in probability, with no
independence between the events. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory Filter Set
open scoped Topology

/-- Empirical fraction of a finite family of events that occur on one draw. -/
def share {ι Ω : Type*} [Fintype ι] (events : ι → Set Ω) (ω : Ω) :=
  average (fun i ↦ (events i).indicator (fun _ ↦ (1 : ℝ)) ω)

theorem share_tail {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] (events : ι → Set Ω)
    (meas : ∀ i, MeasurableSet (events i))
    (worst : ι) (maximal : ∀ i, μ.real (events i) ≤ μ.real (events worst)) {δ : ℝ} (hd : 0 < δ) :
    μ.real {θ | δ ≤ share events θ} ≤ μ.real (events worst) / δ := by
  classical
  let X := fun i ↦ (events i).indicator (fun _ ↦ (1 : ℝ))
  let N := (Fintype.card ι : ℝ)
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have ix (i) : Integrable (X i) μ := (integrable_const (1 : ℝ)).indicator (meas i)
  have ex (i) : (∫ θ, X i θ ∂μ) = μ.real (events i) := integral_indicator_one (meas i)
  have total : Integrable (share events) μ := (integrable_finsetSum _ fun i _ ↦ ix i).div_const N
  have pos (θ) : 0 ≤ share events θ := by
    apply div_nonneg _ np.le; exact Finset.sum_nonneg fun i _ ↦
        Set.indicator_nonneg (fun _ _ ↦ zero_le_one) _
  apply (le_div_iff₀' hd).mpr
    ((mul_meas_ge_le_integral_of_nonneg (.of_forall pos) total δ).trans ?_)
  change (∫ θ, (∑ i, X i θ) / N ∂μ) ≤ _
  rw [integral_div, integral_finsetSum _ (fun i _ ↦ ix i), div_le_iff₀ np]
  simp only [ex]
  simpa only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, N,
      mul_comm _ (Fintype.card ι : ℝ)] using
    Finset.sum_le_sum (s := Finset.univ) (fun i _ ↦ maximal i)

/-- A bound that holds along every preselected index sequence also controls
the fraction of failures on a shared draw. Dependence between indices is free. -/
theorem share_limit {ι Ω : ℕ → Type*} [∀ k, Fintype (ι k)] [∀ k, Nonempty (ι k)]
    [∀ k, MeasurableSpace (Ω k)]
    (μ : ∀ k, Measure (Ω k)) [∀ k, IsProbabilityMeasure (μ k)] (A : ∀ k, ι k → Set (Ω k))
    (meas : ∀ k i, MeasurableSet (A k i))
    (tail : ∀ j : (k : ℕ) → ι k, Tendsto (fun k ↦ (μ k).real (A k (j k))) atTop (𝓝 0))
    {δ : ℝ} (hd : 0 < δ) : Tendsto (fun k ↦ (μ k).real {θ | δ ≤ share (A k) θ}) atTop (𝓝 0) := by
  classical
  have worst (k : ℕ) : ∃ j, ∀ i, (μ k).real (A k i) ≤ (μ k).real (A k j) := by
    obtain ⟨j, _, maximal⟩ := Finset.exists_max_image Finset.univ (fun i ↦
        (μ k).real (A k i)) Finset.univ_nonempty
    exact ⟨j, fun i ↦ maximal i (Finset.mem_univ i)⟩
  choose j max using worst
  exact squeeze_zero (fun _ ↦ measureReal_nonneg)
      (fun k ↦ share_tail (μ k) (A k) (meas k) (j k) (max k) hd)
    (by simpa only [zero_div] using (tail j).div_const δ)

end JaxHPLean.Transformer.BranchSignal
