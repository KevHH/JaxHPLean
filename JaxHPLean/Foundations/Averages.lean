/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Vectors
public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.MeasureTheory.Constructions.BorelSpace.Real
public import Mathlib.Tactic.Linarith

/-! Averages, pairings, root mean squares and frequencies over finite index types, and the bound
of one coordinate by the root mean square. -/

@[expose] public section

noncomputable section
namespace JaxHPLean

/-- The mean `(1/n) ∑ᵢ xᵢ` of a vector over its `n` coordinates. It is zero when there are no
coordinates. -/
def average {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ := (∑ i, x i) / Fintype.card ι

/-- The mean square `(1/n) ∑ᵢ xᵢ²` of the coordinates of `x`, or ‖x‖₂²/n. It stays of order one
when each coordinate does and is zero for an empty index set. -/
def meanSquare {ι : Type*} [Fintype ι] (x : ι → ℝ) := average (fun i ↦ x i ^ 2)

/-- The average squared size of a vector is nonnegative, even for an empty index set. -/
theorem meanSquare_nonneg {ι : Type*} [Fintype ι] (x : ι → ℝ) : 0 ≤ meanSquare x :=
  div_nonneg (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _) (Nat.cast_nonneg _)

/-- The fraction of the coordinates of `w` that lie in `A`. -/
def frequency {ι : Type*} [Fintype ι] (w : ι → ℝ) (A : Set ℝ) : ℝ := by
  classical
  exact ((Finset.univ.filter fun i ↦ w i ∈ A).card : ℝ) / Fintype.card ι

/-- The fraction in a measurable set is measurable when each coordinate is measurable. -/
theorem frequency_measurable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι] (w : Ω → ι → ℝ)
    (mw : ∀ i, Measurable (fun z ↦ w z i)) {A : Set ℝ} (hA : MeasurableSet A) :
    Measurable (fun z ↦ frequency (w z) A) := by
  classical
  simp only [frequency, Finset.card_filter, Nat.cast_sum, Nat.cast_ite, Nat.cast_one, Nat.cast_zero]
  exact (Finset.measurable_sum _ fun i _ ↦
    Measurable.ite (mw i hA) measurable_const measurable_const).div_const _

variable {ι : Type*} [Fintype ι]

/-- The average `(1/n) ∑ᵢ xᵢ yᵢ` of the coordinatewise products of `x` and `y`. -/
def pairing (x y : ι → ℝ) := average (fun i ↦ x i * y i)

/-- A residual step adds the stream–branch cross term and the scaled branch mean square. -/
theorem meanSquare_residual {n : ℕ} (a : ℝ) (x b : Vec n) :
    meanSquare (residual a x b) = meanSquare x + 2 * a * pairing x b + a ^ 2 * meanSquare b := by
  unfold meanSquare pairing average residual
  have h : ∀ i, (x i + a * b i) ^ 2 = x i ^ 2 + 2 * a * (x i * b i) + a ^ 2 * b i ^ 2 := by
    intro i
    ring
  simp_rw [h, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

/-- The pairing is linear in its first argument: it takes a difference to a difference. -/
theorem pairing_sub_left (x y z : ι → ℝ) : pairing (x - y) z = pairing x z - pairing y z := by
  simp only [pairing, average, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib, sub_div]

/-- The root mean square `√((1/n) ∑ᵢ xᵢ²)` of the coordinates of `x`. -/
def rms (x : ι → ℝ) := Real.sqrt (meanSquare x)

/-- Squaring the root mean square recovers the mean square. -/
theorem rms_sq (x : ι → ℝ) : (rms x) ^ 2 = meanSquare x :=
  Real.sq_sqrt (meanSquare_nonneg x)

/-- Scaling all coordinates scales their root mean square by the absolute factor. -/
theorem rms_scale (a : ℝ) (x : ι → ℝ) :
    rms (fun i ↦ a * x i) = |a| * rms x := by
  simp only [rms, meanSquare, average, mul_pow, ← Finset.mul_sum, mul_div_assoc,
      Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]

/-- The Cauchy–Schwarz inequality for averages: the mean of the coordinatewise product is at most
the product of the root mean squares. -/
theorem average_mul_le_rms_mul_rms (x y : ι → ℝ) :
    average (fun i ↦ x i * y i) ≤ rms x * rms y := by
  have sq : (average (fun i ↦ x i * y i)) ^ 2 ≤ meanSquare x * meanSquare y := by
    simp only [average, meanSquare, div_pow, div_mul_div_comm, ← sq]
    exact div_le_div_of_nonneg_right (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y) (sq_nonneg _)
  rw [← rms_sq, ← rms_sq, ← mul_pow] at sq
  exact (le_abs_self _).trans ((sq_le_sq.mp sq).trans_eq
    (abs_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))))

/-- The root mean square satisfies the triangle inequality. -/
theorem rms_add (x y : ι → ℝ) : rms (x + y) ≤ rms x + rms y := by
  have eq :
      meanSquare (x + y) = meanSquare x + 2 * average (fun i ↦ x i * y i) + meanSquare y := by
    unfold meanSquare average
    simp only [Pi.add_apply, add_sq, Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
    ring
  apply (sq_le_sq₀ (Real.sqrt_nonneg _) (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))).mp
  change rms (x + y) ^ 2 ≤ (rms x + rms y) ^ 2
  rw [rms_sq, eq, add_sq, rms_sq, rms_sq]
  linarith only [average_mul_le_rms_mul_rms x y]

/-- A uniform bound on the absolute coordinates bounds their root mean square. -/
theorem rms_sup [Nonempty ι] (x : ι → ℝ) {b : ℝ} (hb : 0 ≤ b) (bound : ∀ i, |x i| ≤ b) :
    rms x ≤ b := by
  apply (sq_le_sq₀ (Real.sqrt_nonneg _) hb).mp
  change rms x ^ 2 ≤ b ^ 2
  rw [rms_sq]
  have sq (i) : (x i) ^ 2 ≤ b ^ 2 := (sq_le_sq).mpr (by rw [abs_of_nonneg hb]; exact bound i)
  change (∑ i, x i ^ 2) / (Fintype.card ι : ℝ) ≤ _
  apply (div_le_iff₀ (Nat.cast_pos.mpr Fintype.card_pos)).mpr
  simpa [mul_comm] using Finset.sum_le_sum (s := Finset.univ) fun i _ ↦ sq i

/-- An absolute coordinatewise bound by a multiple of another vector passes to the RMS. -/
theorem rms_dominate (x y : ι → ℝ) {b : ℝ} (hb : 0 ≤ b) (h : ∀ i, |x i| ≤ b * |y i|) :
    rms x ≤ b * rms y := by
  have sq (i) := pow_le_pow_left₀ (abs_nonneg _) (h i) 2
  simp only [sq_abs, mul_pow] at sq
  have ms := div_le_div_of_nonneg_right (Finset.sum_le_sum (s := Finset.univ) fun i _ ↦ sq i)
      (Nat.cast_nonneg (Fintype.card ι) : (0 : ℝ) ≤ _)
  rw [← Finset.mul_sum, mul_div_assoc] at ms
  apply (sq_le_sq₀ (show 0 ≤ rms x from Real.sqrt_nonneg _)
    (mul_nonneg hb (show 0 ≤ rms y from Real.sqrt_nonneg _))).mp
  simpa only [mul_pow, rms_sq] using! ms

/-- One coordinate of a vector over `n` indices is at most `√n` times its root mean square. -/
theorem coord_le_rms [Nonempty ι] (x : ι → ℝ) (i : ι) :
    |x i| ≤ Real.sqrt (Fintype.card ι) * rms x := by
  have np : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))).mp
  change |x i| ^ 2 ≤ (Real.sqrt (Fintype.card ι) * rms x) ^ 2
  rw [sq_abs, mul_pow, Real.sq_sqrt np.le, rms_sq]
  change _ ≤ (Fintype.card ι : ℝ) * ((∑ j, x j ^ 2) / (Fintype.card ι : ℝ))
  rw [← mul_div_assoc, mul_div_cancel_left₀ _ np.ne']
  exact Finset.single_le_sum (f := fun j ↦ x j ^ 2) (fun j _ ↦ sq_nonneg _) (Finset.mem_univ i)

/-- The root mean square of the coordinatewise squares of a vector over `n` indices is at most
`√n` times the square of its root mean square. -/
theorem square_rms_bound [Nonempty ι] (h : ι → ℝ) :
    rms (fun i ↦ h i ^ 2) ≤ Real.sqrt (Fintype.card ι) * (rms h) ^ 2 := by
  have cap (i) : |h i ^ 2| ≤ (Real.sqrt (Fintype.card ι) * rms h) * |h i| := by
    rw [abs_of_nonneg (sq_nonneg _), ← sq_abs, sq]
    exact mul_le_mul_of_nonneg_right (coord_le_rms h i) (abs_nonneg _)
  exact (rms_dominate _ h (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)) cap).trans_eq
    (by unfold rms; ring)

end JaxHPLean
