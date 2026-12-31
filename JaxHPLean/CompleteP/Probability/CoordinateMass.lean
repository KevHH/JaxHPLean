/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.GroupResponse
public import JaxHPLean.CompleteP.Probability.MatrixBounds

/-! A finite displacement with a large signed pairing cannot be carried by a
vanishing set of channels if its RMS is bounded and the covector is
approximable in RMS by a coordinatewise bounded vector. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix Set
variable {ι : Type*} [Fintype ι]

private theorem pairing_sub_right (x y z : ι → ℝ) :
    pairing x (y - z) = pairing x y - pairing x z := by
  simp only [pairing, average, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib, sub_div]

private theorem pair_sup (x b : ι → ℝ) {H : ℝ} (bounded : ∀ i, |b i| ≤ H) :
    -pairing x b ≤ H * avgAbs x := by
  have point (i) : -(x i * b i) ≤ H * |x i| := by
    apply (neg_le_abs _).trans
    rw [abs_mul, mul_comm H]; exact mul_le_mul_of_nonneg_left (bounded i) (abs_nonneg _)
  simpa only [pairing, avgAbs, average, ← Finset.mul_sum, Finset.sum_neg_distrib, neg_div,
      mul_div_assoc] using
    div_le_div_of_nonneg_right (Finset.sum_le_sum (s := Finset.univ) fun i _ ↦ point i)
        (Nat.cast_nonneg (Fintype.card ι) : (0 : ℝ) ≤ _)

/-- A finite-step lower bound for mean absolute movement. The three error
terms come from the nonlinear remainder, the covector approximation, and
the displacement paired with its bounded part. -/
theorem pairing_budget (f : ℝ → ι → ℝ) (G b : ι → ℝ) {H : ℝ} (bounded : ∀ i, |b i| ≤ H) :
    -pairing (tangent f) G ≤
      rms (remainder f) * rms G + rms (netChange f) * rms (G - b) + H * avgAbs (netChange f) := by
  let z := netChange f
  have err := average_mul_le_rms_mul_rms (remainder f) G
  change pairing (z - tangent f) G ≤ _ at err
  rw [pairing_sub_left] at err
  have adj := average_mul_le_rms_mul_rms z (b - G)
  change pairing z (b - G) ≤ _ at adj
  have rms_neg : rms (b - G) = rms (G - b) := by
    simp only [rms, meanSquare, Pi.sub_apply, sub_sq_comm]
  rw [pairing_sub_right, rms_neg] at adj
  change _ ≤ _ + rms z * rms (G - b) + H * avgAbs z
  linarith only [err, adj, pair_sup z b bounded]

/-- Between lower cutoff t and upper cutoff h, the in-band channels account
for the mean absolute movement left after bounding the two tails. -/
theorem band_mass [Nonempty ι] (x : ι → ℝ) {t h : ℝ} (ht : 0 ≤ t) (hh : 0 < h) :
    avgAbs x ≤ t + h * frequency (fun i ↦ |x i|) (Icc t h) + meanSquare x / h := by
  classical
  have point (i) : |x i| ≤ t + h * (if |x i| ∈ Icc t h then (1 : ℝ) else 0) + x i ^ 2 / h := by
    split_ifs with inside
    · have hi := inside.2
      linarith only [hi, ht, div_nonneg (sq_nonneg (x i)) hh.le]
    · by_cases small : |x i| ≤ t
      · linarith only [small, div_nonneg (sq_nonneg (x i)) hh.le]
      · have big : h ≤ |x i| := le_of_not_ge fun hi ↦ inside ⟨(lt_of_not_ge small).le, hi⟩
        have bound : |x i| ≤ x i ^ 2 / h := by
          apply (le_div_iff₀ hh).mpr
          simpa only [← sq, sq_abs] using mul_le_mul_of_nonneg_left big (abs_nonneg (x i))
        linarith only [ht, bound]
  let n := (Fintype.card ι : ℝ)
  have np : 0 < n := Nat.cast_pos.mpr Fintype.card_pos
  have sum := div_le_div_of_nonneg_right (Finset.sum_le_sum (s := Finset.univ) fun i _ ↦
      point i) np.le
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div, Finset.sum_const,
      Finset.card_univ, nsmul_eq_mul] at sum
  have freq : frequency (fun i ↦ |x i|) (Icc t h) =
      (∑ i, if |x i| ∈ Icc t h then (1 : ℝ) else 0) / n := by
    simp only [frequency, Finset.card_filter, Nat.cast_sum, Nat.cast_ite, Nat.cast_one,
        Nat.cast_zero, n]
  rw [freq]; apply sum.trans_eq
  change (n * t + h * _ + _ / h) / n = t + h * (_ / n) + (_ / n) / h
  field_simp

/-- A lower first absolute moment and an upper second moment force a
positive proportion in a two-sided band, without coordinate independence. -/
theorem band_of_mean [Nonempty ι] (x : ι → ℝ) {η a M : ℝ} (hr : 0 < η) (ha : 0 < a) (hm : 0 < M)
    (lower : η * a ≤ avgAbs x) (upper : rms x ≤ η * M) :
    let hi := 4 * M ^ 2 / a
    a / (2 * hi) ≤ frequency (fun i ↦ |x i|) (Icc (η * (a / 4)) (η * hi)) := by
  let hi := 4 * M ^ 2 / a
  have hp : 0 < hi := by dsimp [hi]; positivity
  have ms : meanSquare x ≤ (η * M) ^ 2 :=
      (rms_sq x).symm.le.trans (pow_le_pow_left₀ (Real.sqrt_nonneg _) upper 2)
  have tail := div_le_div_of_nonneg_right ms (mul_pos hr hp).le
  have eq : (η * M) ^ 2 / (η * hi) = η * (a / 4) := by dsimp [hi]; field_simp
  rw [eq] at tail
  have band := lower.trans
    (band_mass x (t := η * (a / 4)) (h := η * hi) (by positivity) (by positivity))
  change a / (2 * hi) ≤ _
  apply (div_le_iff₀ (mul_pos (by norm_num) hp)).mpr
  apply le_of_mul_le_mul_left (a := η) _ hr
  linarith only [band, tail]

end JaxHPLean.Transformer.BranchSignal
