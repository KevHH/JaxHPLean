/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.GaussianObservation
public import JaxHPLean.CompleteP.Probability.GaussianGateSpan

/-! The two observed components of an up-matrix response are bounded by
the shapes of the forward and backward vectors. The test input d may
depend on both observed matrices. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix
variable {ι κ : Type*} [Fintype ι] [Nonempty ι] [Fintype κ] [Nonempty κ]

omit [Nonempty κ] in
theorem fourth_add (f g : κ → ℝ) : average (fun j ↦ (f j + g j) ^ 4) ≤
    8 * (average (fun j ↦ f j ^ 4) + average (fun j ↦ g j ^ 4)) := by
  have h := Finset.sum_le_sum (s := Finset.univ) (fun i _ ↦
    (show Even 4 by decide).add_pow_le (a := f i) (b := g i))
  have div := div_le_div_of_nonneg_right h (Nat.cast_nonneg (α := ℝ) (Fintype.card κ))
  simpa only [show 2 ^ (4 - 1 : ℕ) = (8 : ℝ) by norm_num, ← Finset.mul_sum, Finset.sum_add_distrib,
    average, mul_div_assoc, add_div] using div

omit [Nonempty κ] in
private theorem transpose_coefficient (q : κ → ℝ) (x : ι → ℝ) (b : κ × ι → ℝ) {u K : ℝ}
    (ku : 0 ≤ K * u)
    (cap : meanSquare (fun i ↦ ∑ j, q j * b (j, i)) ≤ K * (u * ∑ j, q j ^ 2)) :
    let h := fun j ↦ ∑ i, x i * b (j, i)
    projectionCoefficient q h ^ 2 * (∑ j, q j ^ 2) ≤ K * u * (Fintype.card ι : ℝ) *
        (∑ i, x i ^ 2) := by
  intro h
  let S := ∑ j, q j ^ 2
  let t := fun i ↦ ∑ j, q j * b (j, i)
  let N := (Fintype.card ι : ℝ)
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have dot : (∑ j, q j * h j) = ∑ i, x i * t i := by
    simp only [h, t, Finset.mul_sum]; rw [Finset.sum_comm]
    apply Finset.sum_congr rfl; intro i _
    apply Finset.sum_congr rfl; intro j _; ring
  have coeff : projectionCoefficient q h = (∑ i, x i * t i) / S := by
    change (∑ j, q j * h j) / (∑ j, q j * q j) = _
    simp only [dot, S, sq]
  have sumSq : ∑ i, t i ^ 2 ≤ K * (u * S) * N := (div_le_iff₀ np).mp cap
  rw [coeff]; change ((∑ i, x i * t i) / S) ^ 2 * S ≤ _
  by_cases sz : S = 0
  · simp only [sz, div_zero, zero_pow, zero_mul, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true]
    exact mul_nonneg (mul_nonneg ku np.le) (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _)
  have sp : 0 < S := lt_of_le_of_ne (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _) (Ne.symm sz)
  have cs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x t
  have upper := cs.trans (mul_le_mul_of_nonneg_left sumSq (Finset.sum_nonneg fun _ _ ↦
      sq_nonneg _))
  rw [div_pow, show (∑ i, x i * t i) ^ 2 / S ^ 2 * S = (∑ i, x i * t i) ^ 2 / S by field_simp]
  apply (div_le_iff₀ sp).mpr
  exact upper.trans_eq (by ring)

/-- A light-tailed hidden adjoint, together with the two ordinary Gaussian
probe bounds, controls the fourth moment of the conditional mean. -/
theorem observed_center_fourth (x d : ι → ℝ) (Q : (κ → ℝ) → κ → ℝ) (a b : κ × ι → ℝ)
    {u F K : ℝ} (up : 0 ≤ u) (fp : 0 ≤ F) (kp : 0 ≤ K) (width : Fintype.card ι ≤ Fintype.card κ) :
    let y := fun j ↦ ∑ i, x i * a (j, i)
    let q := Q y
    average (fun j ↦ y j ^ 4) ≤ F * (u * ∑ i, x i ^ 2) ^ 2 →
    meanSquare (fun i ↦ ∑ j, q j * b (j, i)) ≤ F * (u * ∑ j, q j ^ 2) →
    fourthControlled K q →
    average (fun j ↦ (∑ i, d i * refreshObserved x Q a b 0 (j, i)) ^ 4) ≤
      8 * (F + K * F ^ 2) * (u * ∑ i, d i ^ 2) ^ 2 := by
  intro y q forward back spread
  let A := projectionCoefficient x d
  let B := projectionCoefficient q (fun j ↦ ∑ i, orthogonalPart x d i * b (j, i))
  let Sd := ∑ i, d i ^ 2
  let Sq := ∑ j, q j ^ 2
  let N := (Fintype.card ι : ℝ)
  let H := (Fintype.card κ : ℝ)
  have hp : 0 < H := Nat.cast_pos.mpr Fintype.card_pos
  have sd : 0 ≤ Sd := Finset.sum_nonneg fun _ _ ↦ sq_nonneg _
  have v0 (f : κ → ℝ) (c : ℝ) : average (fun j ↦ (c * f j) ^ 4) = c ^ 4 *
      average (fun j ↦ f j ^ 4) := by
    simp only [average, mul_pow, ← Finset.mul_sum, mul_div_assoc]
  have ax := projectionCoefficient_sum_sq_le x d
  have ac : average (fun j ↦ (A * y j) ^ 4) ≤ F * (u * Sd) ^ 2 := by
    rw [v0]; apply (mul_le_mul_of_nonneg_left forward (by positivity : 0 ≤ A ^ 4)).trans
    have h := pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left ax up) 2
    have hh := mul_le_mul_of_nonneg_left h fp
    dsimp only [A, Sd]; nlinarith only [hh]
  have prob := transpose_coefficient q (orthogonalPart x d) b (u := u) (K := F)
      (mul_nonneg fp up) back
  have second : B ^ 2 * Sq / H ≤ F * u * Sd := by
    apply (div_le_iff₀ hp).mpr
    apply prob.trans
    have nle : N ≤ H := by dsimp only [N, H]; exact_mod_cast width
    have d2 := orthogonalPart_sum_sq_le x d
    have shape := mul_le_mul nle d2 (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _) hp.le
    change F * u * N * (∑ i, orthogonalPart x d i ^ 2) ≤ F * u * Sd * H
    linarith only [mul_le_mul_of_nonneg_left shape (mul_nonneg fp up)]
  have bc : average (fun j ↦ (B * q j) ^ 4) ≤ K * F ^ 2 * (u * Sd) ^ 2 := by
    rw [v0]; apply (mul_le_mul_of_nonneg_left spread (by positivity : 0 ≤ B ^ 4)).trans
    have sq := pow_le_pow_left₀ (by dsimp only [Sq]; positivity) second 2
    change B ^ 4 * (K * (Sq / H) ^ 2) ≤ _
    calc
      _ = K * (B ^ 2 * Sq / H) ^ 2 := by ring
      _ ≤ K * (F * u * Sd) ^ 2 := mul_le_mul_of_nonneg_left sq kp
      _ = _ := by ring
  have center (j) : (∑ i, d i * refreshObserved x Q a b 0 (j, i)) = A * y j + B * q j :=
      refreshObserved_center x d Q a b j
  simp_rw [center]
  exact (fourth_add (fun j ↦ A * y j) (fun j ↦ B * q j)).trans (by linarith only [ac, bc])

end JaxHPLean.Transformer.BranchSignal
