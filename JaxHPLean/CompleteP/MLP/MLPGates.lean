/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.MLPRemainder
public import JaxHPLean.CompleteP.Probability.CoordinateMass

/-! Remove the tangent contributions of exceptionally large initial
preactivations. Both their support and their signed loss contribution are
small when the forward and backward empirical moments are bounded. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix Finset
variable {s : Shape}

private theorem down_pairing (θ : Weights s) (l : Layer s) (x : Hidden s → ℝ) (G : Channel s → ℝ) :
    pairing (downImage θ l x) G = 4 * pairing x (downPull θ l G) := by
  have swap : (∑ i, downImage θ l x i * G i) = ∑ j, x j * downPull θ l G j := by
    simp only [downImage, downPull, sum_mul, mul_sum]
    rw [sum_comm]
    apply sum_congr rfl; intro j _; apply sum_congr rfl; intro i _; ring
  unfold pairing average
  rw [swap, hidden_card]
  field_simp

theorem rms_down (θ : Weights s) (l : Layer s) (x : Hidden s → ℝ) {C : ℝ}
    (cp : 0 ≤ C) (op : ∀ b, ‖matrixOperator (mlpMatrix θ l false b)‖ ≤ C) :
    rms (downImage θ l x) ≤ 4 * C * rms x := by
  let z := downImage θ l x
  have eq : rms z ^ 2 = pairing z z := by rw [rms_sq]; simp only [pairing, meanSquare, sq]
  have cs := average_mul_le_rms_mul_rms x (downPull θ l z)
  change pairing x (downPull θ l z) ≤ _ at cs
  have le := mul_le_mul_of_nonneg_left
    (cs.trans (mul_le_mul_of_nonneg_left (rms_pull θ l z cp op) (Real.sqrt_nonneg _)))
    (by norm_num : (0 : ℝ) ≤ 4)
  rw [← down_pairing, ← eq] at le
  by_cases zero : rms z = 0
  · change rms z ≤ _; rw [zero]; exact mul_nonneg (mul_nonneg (by norm_num) cp) (Real.sqrt_nonneg _)
  apply (le_of_mul_le_mul_right _ (lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm zero)))
  change rms z * rms z ≤ _ * rms z
  linarith only [le]

private theorem abs_pairing {ι : Type*} [Fintype ι] (a b : ι → ℝ) : |pairing a b| ≤ rms a *
    rms b := by
  apply abs_le.mpr
  constructor
  · have le := average_mul_le_rms_mul_rms (-a) b
    simp only [Pi.neg_apply, neg_mul, average, sum_neg_distrib, neg_div] at le
    change -(rms a * rms b) ≤ average (fun i ↦ a i * b i)
    have eq : rms (-a) = rms a := by simp [rms, meanSquare]
    rw [eq] at le
    unfold average; linarith only [le]
  · exact average_mul_le_rms_mul_rms a b

private noncomputable def hotSignal {ι : Type*} (Y : ℝ) (y q : ι → ℝ) :=
  fun j ↦ if Y < |y j| then relu (y j) * q j else 0

private theorem hot_moment {ι : Type*} [Fintype ι] [Nonempty ι] (y q : ι → ℝ) {Y M Q : ℝ}
    (yp : 0 < Y) (forward : average (fun j ↦ (y j) ^ 8) ≤ M)
        (back : rms (fun j ↦ (q j) ^ 2) ≤ Q) :
    rms (hotSignal Y y q) ≤ Real.sqrt (Real.sqrt M * Q) / Y := by
  classical
  have np : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  have rel (j) : |relu (y j)| ≤ |y j| := by
    simp only [relu, abs_of_nonneg (le_max_right (y j) 0)]; exact max_le (le_abs_self _)
        (abs_nonneg _)
  let P := univ.filter fun j ↦ Y < |y j|
  let g := hotSignal Y y q
  have bound (j) : Y ^ 2 * (g j) ^ 2 ≤ y j ^ 4 * q j ^ 2 := by
    by_cases hj : j ∈ P
    · have high := pow_le_pow_left₀ yp.le (le_of_lt (mem_filter.mp hj).2) 2
      have relsq := pow_le_pow_left₀ (abs_nonneg _) (rel j) 2
      simp only [sq_abs] at high relsq
      simp only [g, hotSignal, ite_eq_left (mem_filter.mp hj).2, mul_pow]
      nlinarith only [mul_le_mul_of_nonneg_right (mul_le_mul high relsq (sq_nonneg _) (sq_nonneg _))
        (sq_nonneg (q j))]
    · have low : ¬ Y < |y j| := fun high ↦ hj (mem_filter.mpr ⟨mem_univ _, high⟩)
      simp [g, hotSignal, low, mul_nonneg (show 0 ≤ y j ^ 4 by positivity) (sq_nonneg (q j))]
  have avg := div_le_div_of_nonneg_right (sum_le_sum (s := univ) fun j _ ↦ bound j) np.le
  simp only [← Finset.mul_sum, mul_div_assoc] at avg
  have normy : rms (fun j ↦ y j ^ 4) ≤ Real.sqrt M := by
    apply Real.sqrt_le_sqrt
    simpa only [meanSquare, ← pow_mul, show 4 * 2 = 8 by decide] using forward
  have cs := (average_mul_le_rms_mul_rms (fun j ↦ y j ^ 4) (fun j ↦ q j ^ 2)).trans
    (mul_le_mul normy back (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
  have normg : Y * rms g ≤ Real.sqrt (Real.sqrt M * Q) := by
    apply Real.le_sqrt_of_sq_le
    rw [mul_pow, rms_sq]
    exact avg.trans cs 
  exact (le_div_iff₀' yp).mpr normg

/-- On the rare large gates, replace the actual signal by a proxy. The
extra error is paid in gate-weighted RMS. -/
private theorem hot_compare {s : Shape} (θ : Weights s) (l : Layer s) (y : Hidden s → ℝ)
    (G F : Channel s → ℝ) (Y : ℝ) :
    rms (hotSignal Y y (downPull θ l G)) ≤ rms (hotSignal Y y (downPull θ l F)) +
      rms (fun j ↦ y j * downPull θ l (G - F) j) := by
  let e := hotSignal Y y (downPull θ l (G - F))
  have d (j) : downPull θ l (G - F) j = downPull θ l G j - downPull θ l F j := by
    simp only [downPull, Pi.sub_apply, sub_mul, sum_sub_distrib]
  have eq : hotSignal Y y (downPull θ l G) = hotSignal Y y (downPull θ l F) + e := by
    ext j; by_cases high : Y < |y j|
    · simp [hotSignal, e, high, d]; ring
    · simp [hotSignal, e, high]
  have le := rms_dominate e (fun j ↦ y j * downPull θ l (G - F) j) zero_le_one (by
    intro j; by_cases high : Y < |y j|
    · simp only [e, hotSignal, ite_eq_left high, one_mul, abs_mul]
      apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
      simp only [relu, abs_of_nonneg (le_max_right (y j) 0)]; exact max_le (le_abs_self _)
          (abs_nonneg _)
    · simp only [e, hotSignal, ite_eq_right high, abs_zero, one_mul]
      exact abs_nonneg _)
  rw [eq]
  exact (rms_add _ _).trans (add_le_add le_rfl (by simpa only [one_mul] using le))

/-- Separate off large preactivations at threshold Y. The remaining
tangent has bounded RMS; the removed columns have small cardinality
and small signed pairing with the actual loss covector. -/
theorem mlp_trim_tangent_proxy (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (x : Stream s 1)
    (l : Layer s) (G F : Channel s → ℝ) {η C Y M Q δ : ℝ} (hr : 0 ≤ η) (small : η ≤ 1)
    (cp : 0 ≤ C) (yp : 0 < Y) (fixed : initialized θ = θ)
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate)
    (op : ∀ up b, ‖matrixOperator (mlpMatrix θ l up b)‖ ≤ C)
    (forward : average (fun j ↦ (mlpPreactivation r θ l (x 0) j) ^ 8) ≤ M)
    (back : rms (fun j ↦ (downPull θ l F j) ^ 2) ≤ Q)
    (drift : rms (fun j ↦ mlpPreactivation r θ l (x 0) j * downPull θ l (G - F) j) ≤ δ) :
    let B := (r.baseWidth : ℝ)
    let K := 1 + B + 2 * C
    let f := fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0
    ∃ P : Finset (Hidden s), (P.card : ℝ) * Y ^ 8 ≤ 4 * (Fintype.card (Channel s) : ℝ) * M ∧
      ∃ a : Hidden s → ℝ, let z := fun i ↦ ∑ j ∈ P, a j * θ (.down l i j)
        rms (tangent f - z) ≤ η * (1 + 4 * B * C ^ 2 + 8 * C * K * Y) ∧
        |pairing z G| ≤ η * 8 * K * (Real.sqrt (Real.sqrt M * Q) / Y + δ) := by
  classical
  let y := mlpPreactivation r θ l (x 0)
  let q := downPull θ l G
  let B := (r.baseWidth : ℝ)
  let K := 1 + B + 2 * C
  let f := fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0
  obtain ⟨base, u, bc, uc, split⟩ := mlp_tangent_parts r θ next sl x l hr small cp fixed move op
  let P := univ.filter fun j ↦ Y < |y j|
  let a := fun j ↦ 2 * relu (y j) * u j
  let hot := fun j ↦ if j ∈ P then a j else 0
  let cold := a - hot
  let z := downImage θ l hot
  have image_eq : z = fun i ↦ ∑ j ∈ P, a j * θ (.down l i j) := by
    ext i; simp only [z, downImage, hot, ite_mul, zero_mul, P, sum_filter, mem_filter, mem_univ,
        true_and]
  have np : (0 : ℝ) < Fintype.card (Hidden s) := Nat.cast_pos.mpr Fintype.card_pos
  have sqsum := (div_le_iff₀' np).mp forward
  have sz : (P.card : ℝ) * Y ^ 8 ≤ ∑ j, y j ^ 8 := calc
    _ = ∑ _j ∈ P, Y ^ 8 := by simp
    _ ≤ ∑ j ∈ P, y j ^ 8 := sum_le_sum fun j hj ↦ by
      simpa only [Even.pow_abs (by decide : Even 8)] using
        pow_le_pow_left₀ yp.le (le_of_lt (mem_filter.mp hj).2) 8
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun j _ _ ↦ by positivity)
  rw [hidden_card] at sqsum
  refine ⟨P, sz.trans sqsum, a, ?_⟩
  rw [← image_eq]
  have rel (j) : |relu (y j)| ≤ |y j| := by
    simp only [relu, abs_of_nonneg (le_max_right (y j) 0)]; exact max_le (le_abs_self _)
        (abs_nonneg _)
  constructor
  · have dom (j) : |cold j| ≤ (2 * Y) * |u j| := by
      by_cases inP : j ∈ P
      · simp only [cold, hot, Pi.sub_apply, ite_eq_left inP, sub_self, abs_zero]; positivity
      have cap : |y j| ≤ Y := le_of_not_gt fun e ↦ inP (mem_filter.mpr ⟨mem_univ _, e⟩)
      simp only [cold, hot, Pi.sub_apply, ite_eq_right inP, sub_zero, a, abs_mul,
          abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left ((rel j).trans cap) (by norm_num))
        (abs_nonneg _)
    have tri := (rms_down θ l cold cp (op false)).trans (mul_le_mul_of_nonneg_left
      ((rms_dominate cold u (by positivity : 0 ≤ 2 * Y) dom).trans
        (mul_le_mul_of_nonneg_left uc (by positivity))) (by positivity))
    have eq : tangent f - z = base + downImage θ l cold := by
      change tangent f = base + downImage θ l a at split
      rw [split]; ext i; simp only [z, downImage, cold, Pi.sub_apply, Pi.add_apply, sub_mul,
          sum_sub_distrib]; ring
    change rms (tangent f - z) ≤ _
    rw [eq]; apply (rms_add _ _).trans
    change rms base + rms (downImage θ l cold) ≤ η * (1 + 4 * B * C ^ 2 + 8 * C * K * Y)
    change rms base ≤ η * (1 + 4 * B * C ^ 2) at bc
    change _ ≤ 4 * C * ((2 * Y) * (η * K)) at tri
    linarith only [bc, tri]
  · let g := fun j ↦ if j ∈ P then relu (y j) * q j else 0
    have hotEq : g = hotSignal Y y (downPull θ l G) := by ext j; simp [g, P, hotSignal, q]
    have normg : rms g ≤ Real.sqrt (Real.sqrt M * Q) / Y + δ := by
      rw [hotEq]
      exact (hot_compare θ l y G F Y).trans (add_le_add (hot_moment y _ yp forward back) drift)
    have ff : pairing hot q = 2 * pairing u g := by
      unfold pairing average
      rw [← mul_div_assoc, Finset.mul_sum]
      congr 1
      apply sum_congr rfl; intro j _
      by_cases hj : j ∈ P <;> simp [hot, g, a, hj]; ring
    have pz : pairing z G = 4 * (2 * pairing u g) :=
        (down_pairing θ l hot G).trans (congrArg (4 * ·) ff)
    rw [pz, abs_mul, abs_mul,
        abs_of_pos (by norm_num : (0 : ℝ) < 4), abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have ug := (abs_pairing u g).trans (mul_le_mul_of_nonneg_right uc (Real.sqrt_nonneg _))
    have kp : 0 ≤ K := by dsimp [K, B]; positivity
    have sumBound := mul_le_mul_of_nonneg_left normg (mul_nonneg hr kp)
    change |pairing u g| ≤ η * K * rms g at ug
    linarith only [ug, sumBound]

end JaxHPLean.Transformer.BranchSignal
