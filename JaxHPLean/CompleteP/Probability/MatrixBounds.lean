/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Probability.GaussianMatrix

/-! Duality bounds for a finite matrix using its action on sign vectors.
Both bounds hold for inputs depending arbitrarily on the matrix. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.GaussianMatrix
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- The mean absolute value `(1/n) ∑ᵢ |xᵢ|` of the coordinates of `x`. -/
def avgAbs (x : ι → ℝ) := average (fun i ↦ |x i|)
/-- The matrix-vector product `W x`, where `W (i, j)` is the entry in row `i` and column `j`. -/
def applyMatrix (W : ι × ι → ℝ) (x : ι → ℝ) (i : ι) := ∑ j, W (i, j) * x j

theorem avgAbs_le_rms (x : ι → ℝ) : avgAbs x ≤ rms x := by
  simpa [avgAbs, rms, meanSquare, average, Fintype.card_ne_zero] using
    average_mul_le_rms_mul_rms (fun i ↦ |x i|)
      (fun _ ↦ 1)

omit [Nonempty ι] in
theorem avgAbs_add (x y : ι → ℝ) : avgAbs (x + y) ≤ avgAbs x + avgAbs y := by
  unfold avgAbs average
  rw [← add_div, ← Finset.sum_add_distrib]
  exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ ↦ abs_add_le (x i) (y i))
      (Nat.cast_nonneg _)

omit [Nonempty ι] in
/-- Multiplying by a matrix whose individual entries are at most b/n. -/
theorem entry_bound (W : ι × ι → ℝ) {b : ℝ} (bound : ∀ i j, |W (i, j)| ≤ b / (Fintype.card ι : ℝ))
    (x : ι → ℝ) (i : ι) : |applyMatrix W x i| ≤ b * avgAbs x := by
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  have terms := Finset.sum_le_sum (s := Finset.univ)
      (fun j _ ↦ mul_le_mul_of_nonneg_right (bound i j) (abs_nonneg (x j)))
  simp only [abs_mul]
  exact terms.trans_eq (by unfold avgAbs average; rw [← Finset.mul_sum]; ring)

private def signs (x : ι → ℝ) (i : ι) : Bool := decide (0 ≤ x i)

omit [Nonempty ι] [Fintype ι] in
private theorem sign_abs (x : ι → ℝ) (i : ι) :
    (if signs x i then (1 : ℝ) else -1) * x i = |x i| := by
  by_cases h : 0 ≤ x i <;> simp [signs, h, abs_of_nonneg, abs_of_neg, lt_of_not_ge]

omit [Nonempty ι] in
private theorem transpose_pair (W : ι × ι → ℝ) (x y : ι → ℝ) :
    average (fun i ↦ y i * applyMatrix W x i) = average (fun j ↦ x j *
        applyMatrix (W ∘ Prod.swap) y j) := by
  simp only [average, applyMatrix, Finset.mul_sum, Function.comp_apply, Prod.swap_prod_mk]
  rw [Finset.sum_comm]; congr 1; apply Finset.sum_congr rfl; intro j _
  apply Finset.sum_congr rfl; intro i _; ring

omit [Nonempty ι] in
private theorem apply_sign (W : ι × ι → ℝ) (σ : ι → Bool) :
    applyMatrix W (fun i ↦ if σ i then (1 : ℝ) else -1) = signImage W σ := by
  ext i; simp only [applyMatrix, signImage, mul_comm]

omit [Nonempty ι] in
/-- The average absolute output of Wᵀ is bounded in terms of the input RMS. -/
theorem transpose_avgAbs (W : ι × ι → ℝ) {C : ℝ} (bound : ∀ σ, rms (signImage W σ) ≤ C)
    (y : ι → ℝ) :
    avgAbs (applyMatrix (W ∘ Prod.swap) y) ≤ C * rms y := by
  let x := applyMatrix (W ∘ Prod.swap) y
  let σ := signs x
  have eq : avgAbs x = average (fun j ↦ (if σ j then (1 : ℝ) else -1) * x j) := by
    simp only [σ, sign_abs, avgAbs]
  rw [show avgAbs (applyMatrix (W ∘ Prod.swap) y) = avgAbs x from rfl, eq]
  change average (fun j ↦ (if σ j then (1 : ℝ) else -1) * applyMatrix (W ∘ Prod.swap) y j) ≤ _
  rw [← transpose_pair, apply_sign]
  exact (average_mul_le_rms_mul_rms y _).trans
    ((mul_le_mul_of_nonneg_left (bound σ) (Real.sqrt_nonneg _)).trans_eq (mul_comm _ _))

omit [Nonempty ι] in
/-- A matrix with bounded sign images maps every coordinatewise bounded
vector to an RMS-bounded output. This includes matrix-dependent inputs. -/
theorem cube_rms (W : ι × ι → ℝ) {C b : ℝ} (bound : ∀ σ, rms (signImage W σ) ≤ C) (hb : 0 ≤ b)
    (x : ι → ℝ) (hx : ∀ i, |x i| ≤ b) : rms (applyMatrix W x) ≤ b * C := by
  let y := applyMatrix W x
  let z := applyMatrix (W ∘ Prod.swap) y
  have point (j) : x j * z j ≤ b * |z j| :=
    (le_abs_self _).trans
      ((abs_mul _ _).le.trans (mul_le_mul_of_nonneg_right (hx j) (abs_nonneg _)))
  have pair : meanSquare y = average (fun j ↦ x j * z j) := by
    simpa only [meanSquare, ← sq, y, z] using transpose_pair W x y
  have bound' : average (fun j ↦ x j * z j) ≤ b * avgAbs z := by
    simp only [average, avgAbs, ← mul_div_assoc, Finset.mul_sum]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ ↦ point j) (Nat.cast_nonneg _)
  have main := (rms_sq y).le.trans (pair.le.trans
    (bound'.trans (mul_le_mul_of_nonneg_left (transpose_avgAbs W bound y) hb)))
  by_cases pos : 0 < rms y
  · exact le_of_mul_le_mul_right (by nlinarith only [main] : rms y * rms y ≤ b * C * rms y) pos
  · have hc : 0 ≤ C := (Real.sqrt_nonneg _).trans (bound (fun _ ↦ false))
    exact (le_of_not_gt pos).trans (mul_nonneg hb hc)

end JaxHPLean.GaussianMatrix
