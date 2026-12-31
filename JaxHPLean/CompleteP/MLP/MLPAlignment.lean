/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Probability.CoordinateMass
public import JaxHPLean.CompleteP.Probability.GaussianSubspaces

/-! Two deterministic pairing inequalities for a vector that is small outside a
sparse set of hidden units. They feed the fixed-rate MLP movement theorem. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set GaussianMatrix Finset
open scoped NNReal Topology

theorem sparse_pairing {ι κ : Type*} [Fintype ι] [Nonempty ι] (D : κ → ι → ℝ)
    (G : ι → ℝ) {m : ℕ} {τ : ℝ} (control : ¬ sparseReadout D G m (τ * Real.sqrt (Fintype.card ι)))
    (P : Finset κ) (size : P.card ≤ m) (a : κ → ℝ) :
    let z := fun i ↦ ∑ j ∈ P, a j * D j i
    pairing z G ≤ τ * rms z := by
  let z := fun i ↦ ∑ j ∈ P, a j * D j i
  let N := (Fintype.card ι : ℝ)
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have root := Real.sqrt_pos.mpr np
  have b : (∑ i, z i * G i) ≤ τ * Real.sqrt N * Real.sqrt (∑ i, z i ^ 2) :=
    (le_abs_self _).trans (le_of_not_gt fun hit ↦ control ⟨P, size, a, hit⟩)
  change (∑ i, z i * G i) / N ≤ τ * rms z
  rw [rms, meanSquare, average, Real.sqrt_div (Finset.sum_nonneg fun i _ ↦ sq_nonneg _)]
  change _ ≤ τ * (Real.sqrt _ / Real.sqrt N)
  apply (div_le_iff₀ np).mpr
  apply b.trans_eq
  rw [← Real.mul_self_sqrt np.le]
  field_simp
  rw [Real.sq_sqrt (sq_nonneg _)]

theorem pairing_with_sparse_error {ι : Type*} [Fintype ι] (n t G z : ι → ℝ)
    {τ : ℝ} (hp : 0 ≤ τ) (weak : pairing z G ≤ τ * rms z) :
    -pairing t G ≤ (rms G + τ) * (rms n + rms (n - t - z)) + τ * rms t := by
  let q := n - t - z
  have eq : z = n + -t + -q :=
      by ext i; simp only [q, Pi.add_apply, Pi.neg_apply, Pi.sub_apply]; ring
  have rms_neg (v : ι → ℝ) : rms (-v) = rms v := by simp [rms, meanSquare]
  have tri := (rms_add (n + -t) (-q)).trans (add_le_add (rms_add n (-t)) le_rfl)
  rw [← eq, rms_neg, rms_neg] at tri
  have zn := mul_le_mul_of_nonneg_left tri hp
  have pn := average_mul_le_rms_mul_rms (-n) G
  have pq := average_mul_le_rms_mul_rms q G
  change pairing (-n) G ≤ _ at pn
  rw [rms_neg] at pn
  have peq : -pairing t G = pairing (-n) G + pairing q G + pairing z G := by
    unfold pairing average
    rw [← add_div, ← add_div, ← sum_add_distrib, ← sum_add_distrib, ← neg_div, ← sum_neg_distrib]
    congr 1
    apply sum_congr rfl
    intro i _
    simp only [q, Pi.neg_apply, Pi.sub_apply]; ring
  change -pairing t G ≤ (rms G + τ) * (rms n + rms q) + τ * rms t
  change pairing q G ≤ _ at pq
  linarith only [peq, pn, pq, weak, zn]

end JaxHPLean.Transformer.BranchSignal
