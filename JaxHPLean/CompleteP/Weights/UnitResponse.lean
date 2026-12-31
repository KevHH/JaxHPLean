/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Vectors
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.FieldSimp

/-! Size and Lipschitz bounds for the response of one hidden unit to its
backward signal. They are deterministic and hold for every AdamW epsilon. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal

/-- AdamW's bounded response to one gradient value. -/
def adamUnit (e x : ℝ) : ℝ := x / (|x| + e)

theorem adamUnit_neg (e x : ℝ) : adamUnit e (-x) = -adamUnit e x := by
  simp [adamUnit, neg_div]

theorem adamUnit_mul_nonneg {e : ℝ} (he : 0 < e) (x : ℝ) : 0 ≤ x * adamUnit e x := by
  unfold adamUnit
  rw [← mul_div_assoc]
  exact div_nonneg (mul_self_nonneg x) (by positivity)

/-- A gradient value times the AdamW response to it at a nonnegative gain `φ` is
nonnegative. -/
theorem mul_adamUnit_mul_nonneg {e : ℝ} (he : 0 < e) (b : ℝ) {φ : ℝ} (hφ : 0 ≤ φ) :
    0 ≤ b * adamUnit e (b * φ) := by
  unfold adamUnit
  rw [← mul_div_assoc, ← mul_assoc]
  exact div_nonneg (mul_nonneg (mul_self_nonneg b) hφ) (by positivity)

theorem adamUnit_abs_le {e : ℝ} (he : 0 < e) (x : ℝ) : |adamUnit e x| ≤ 1 := by
  unfold adamUnit
  rw [abs_div, abs_of_pos (by positivity : 0 < |x| + e)]
  exact (div_le_one (by positivity)).mpr (by linarith)

/-- Movement of one hidden preactivation, as a function of minus its loss
gradient `a`. The up bias moves at rate `η` and the up matrix at rate `η/W`. -/
def unitMove {ι : Type*} [Fintype ι] (η W e : ℝ) (z : ι → ℝ) (a : ℝ) : ℝ :=
  η * (adamUnit e a + (1 / W) * ∑ i, z i * adamUnit e (a * z i))

theorem unitMove_neg {ι : Type*} [Fintype ι] (η W e : ℝ) (z : ι → ℝ) (a : ℝ) :
    unitMove η W e z (-a) = -unitMove η W e z a := by
  simp only [unitMove, adamUnit_neg, neg_mul, mul_neg, Finset.sum_neg_distrib]; ring

theorem unitMove_sign {ι : Type*} [Fintype ι] {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e)
    (z : ι → ℝ) (a : ℝ) : 0 ≤ a * unitMove η W e z a := by
  have each (i) : 0 ≤ a * (z i * adamUnit e (a * z i)) := by
    have h := adamUnit_mul_nonneg he (a * z i); linarith
  have sum : 0 ≤ a * ∑ i, z i * adamUnit e (a * z i) := by
    rw [Finset.mul_sum]; exact Finset.sum_nonneg fun i _ ↦ each i
  have first := adamUnit_mul_nonneg he a
  have inv : 0 ≤ 1 / W := by positivity
  calc (0 : ℝ) ≤ η * (a * adamUnit e a + (1 / W) * (a * ∑ i, z i * adamUnit e (a * z i))) :=
        mul_nonneg hr (add_nonneg first (mul_nonneg inv sum))
    _ = _ := by unfold unitMove; ring

/-- Contribution of one hidden unit to the negative dot product. `y` is the
preactivation, `v` its movement, `κ` minus the gradient in the unit's output
and `T` minus the dot product of the loss gradient with the change of its down column. -/
def unitRem (y T κ v : ℝ) : ℝ :=
  κ * (relu (y + v) ^ 2 - relu y ^ 2 - 2 * relu y * v) + T * (relu (y + v) ^ 2 - relu y ^ 2)

/-- The odd part and a nonnegative part bound each unit from below. -/
theorem unitRem_lower {y T κ v : ℝ} (hT : 0 ≤ T) (sign : 0 ≤ κ * v) (dead : y ≤ 0 → v = 0) :
    κ * v ^ 2 + 2 * T * relu y * v + (if 0 < κ then T * v ^ 2 else 0) ≤ unitRem y T κ v := by
  unfold unitRem
  by_cases hy : y ≤ 0
  · simp [relu, max_eq_right hy, dead hy]
  have yp : 0 < y := lt_of_not_ge hy
  rw [show relu y = y from max_eq_left yp.le]
  rcases le_or_gt κ 0 with neg | pos
  · rw [ite_eq_right (not_lt.mpr neg), add_zero]
    by_cases cross : 0 ≤ y + v
    · rw [show relu (y + v) = y + v from max_eq_left cross]
      nlinarith only [mul_nonneg hT (sq_nonneg v)]
    · have lt : y + v < 0 := lt_of_not_ge cross
      rw [show relu (y + v) = 0 from max_eq_right lt.le]
      nlinarith only [mul_nonneg (neg_nonneg.mpr neg) (sq_nonneg (y + v)),
        mul_nonneg hT (mul_nonneg yp.le (by linarith : 0 ≤ -(y + 2 * v)))]
  · have vp : 0 ≤ v := by
      by_contra h; nlinarith only [sign, pos, mul_neg_of_pos_of_neg pos (lt_of_not_ge h)]
    rw [ite_eq_left pos, show relu (y + v) = y + v from max_eq_left (by linarith)]
    nlinarith only

private theorem adamUnit_sub {e : ℝ} (he : 0 < e) (x x' : ℝ) :
    adamUnit e x - adamUnit e x' = (e * (x - x') + (x * |x'| - x' * |x|)) /
        ((|x| + e) * (|x'| + e)) := by
  have a := abs_nonneg x; have a' := abs_nonneg x'
  unfold adamUnit; field_simp; ring

private theorem cross_bound (x x' : ℝ) :
    abs (x * |x'| - x' * |x|) ≤ 2 * |x| * |x - x'| ∧
      abs (x * |x'| - x' * |x|) ≤ 2 * |x'| * |x - x'| := by
  have tri := abs_abs_sub_abs_le_abs_sub x' x
  rw [abs_sub_comm x' x] at tri
  have tri' := abs_le.mp tri
  constructor
  · rw [show x * |x'| - x' * |x| = x * (|x'| - |x|) + |x| * (x - x') by ring]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_abs]
    nlinarith [mul_le_mul_of_nonneg_left tri (abs_nonneg x)]
  · rw [show x * |x'| - x' * |x| = |x'| * (x - x') + x' * (|x'| - |x|) by ring]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_abs]
    nlinarith [mul_le_mul_of_nonneg_left tri (abs_nonneg x')]

/-- The response is Lipschitz with constant `1/e`. -/
theorem adamUnit_lipschitz {e : ℝ} (he : 0 < e) (x x' : ℝ) :
    |adamUnit e x - adamUnit e x'| ≤ |x - x'| / e := by
  have a := abs_nonneg x; have a' := abs_nonneg x'; have d := abs_nonneg (x - x')
  have den : 0 < (|x| + e) * (|x'| + e) := by positivity
  obtain ⟨c, c'⟩ := cross_bound x x'
  have num : abs (e * (x - x') + (x * |x'| - x' * |x|)) ≤ |x - x'| * (e + |x| + |x'|) := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_of_pos he]; nlinarith
  rw [adamUnit_sub he, abs_div, abs_of_pos den, div_le_div_iff₀ den he]
  nlinarith [mul_nonneg d (mul_nonneg a a')]

/-- Far from the origin the response is flat: the product with `|x|` is Lipschitz with constant 2.
    -/
theorem adamUnit_weighted {e : ℝ} (he : 0 < e) (x x' : ℝ) :
    |x| * |adamUnit e x - adamUnit e x'| ≤ 2 * |x - x'| := by
  have a := abs_nonneg x; have a' := abs_nonneg x'; have d := abs_nonneg (x - x')
  have den : 0 < (|x| + e) * (|x'| + e) := by positivity
  obtain ⟨c, c'⟩ := cross_bound x x'
  have num : abs (e * (x - x') + (x * |x'| - x' * |x|)) ≤ |x - x'| * (e + 2 * |x'|) := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_of_pos he]; nlinarith
  rw [adamUnit_sub he, abs_div, abs_of_pos den, ← mul_div_assoc, div_le_iff₀ den]
  have step := mul_le_mul_of_nonneg_left num a
  nlinarith [mul_nonneg d (mul_nonneg a a'), mul_nonneg d (mul_nonneg a he.le),
      mul_nonneg d (mul_nonneg a' he.le),
    mul_nonneg d (sq_nonneg e)]

variable {ι : Type*} [Fintype ι]

theorem unitMove_zero (η W e : ℝ) (z : ι → ℝ) : unitMove η W e z 0 = 0 :=
    by simp [unitMove, adamUnit]

/-- Largest possible movement of a hidden preactivation at base rate `η`. -/
def moveCap (η W : ℝ) (z : ι → ℝ) := η * (1 + (1 / W) * ∑ i, |z i|)

/-- Lipschitz constant of the movement in the backward signal. -/
def moveSlope (η W e : ℝ) (z : ι → ℝ) := η * (1 + (1 / W) * ∑ i, z i ^ 2) / e

theorem moveCap_nonneg {η W : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (z : ι → ℝ) : 0 ≤ moveCap η W z :=
  mul_nonneg hr (add_nonneg zero_le_one
    (mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ ↦ abs_nonneg _)))

theorem moveSlope_nonneg {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : ι → ℝ) : 0 ≤
    moveSlope η W e z :=
  div_nonneg (mul_nonneg hr (add_nonneg zero_le_one (mul_nonneg (by positivity)
    (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _)))) he.le

theorem unitMove_abs_le {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : ι → ℝ) (a : ℝ) :
    |unitMove η W e z a| ≤ moveCap η W z := by
  unfold unitMove moveCap
  rw [abs_mul, abs_of_nonneg hr]
  apply mul_le_mul_of_nonneg_left _ hr
  refine (abs_add_le _ _).trans (add_le_add (adamUnit_abs_le he a) ?_)
  rw [abs_mul, abs_of_pos (by positivity : 0 < 1 / W)]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ ↦ ?_)
  rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) (adamUnit_abs_le he _)

private theorem unitMove_sub (η W e : ℝ) (z : ι → ℝ) (a a' : ℝ) :
    unitMove η W e z a - unitMove η W e z a' = η * ((adamUnit e a - adamUnit e a') +
      (1 / W) * ∑ i, z i * (adamUnit e (a * z i) - adamUnit e (a' * z i))) := by
  simp only [unitMove, mul_sub, Finset.sum_sub_distrib]; ring

theorem unitMove_lipschitz {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : ι → ℝ)
    (a a' : ℝ) :
    |unitMove η W e z a - unitMove η W e z a'| ≤ moveSlope η W e z * |a - a'| := by
  have each (i) : |z i * (adamUnit e (a * z i) - adamUnit e (a' * z i))| ≤ z i ^ 2 *
      (|a - a'| / e) := by
    rw [abs_mul]
    refine (mul_le_mul_of_nonneg_left (adamUnit_lipschitz he _ _) (abs_nonneg _)).trans_eq ?_
    rw [← sub_mul, abs_mul, ← sq_abs (z i)]; ring
  have sum : |∑ i, z i * (adamUnit e (a * z i) - adamUnit e (a' * z i))| ≤ (∑ i, z i ^ 2) *
      (|a - a'| / e) := by
    rw [Finset.sum_mul]
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ ↦ each i)
  rw [unitMove_sub, abs_mul, abs_of_nonneg hr]
  have inner : |adamUnit e a - adamUnit e a' + (1 / W) * ∑ i, z i *
      (adamUnit e (a * z i) - adamUnit e (a' * z i))| ≤
      (1 + (1 / W) * ∑ i, z i ^ 2) * (|a - a'| / e) := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_of_pos (by positivity : 0 < 1 / W), add_mul, one_mul, mul_assoc]
    exact add_le_add (adamUnit_lipschitz he a a') (mul_le_mul_of_nonneg_left sum (by positivity))
  refine (mul_le_mul_of_nonneg_left inner hr).trans_eq ?_
  unfold moveSlope; ring

/-- The movement of one hidden unit, weighted by the size `|a|` of its backward signal, changes by
at most `2 moveCap |a - a'|` when that signal changes from `a` to `a'`. -/
theorem unitMove_weighted {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : ι → ℝ)
    (a a' : ℝ) :
    |a| * |unitMove η W e z a - unitMove η W e z a'| ≤ 2 * moveCap η W z * |a - a'| := by
  have each (i) : |a| * |z i * (adamUnit e (a * z i) - adamUnit e (a' * z i))| ≤ |z i| *
      (2 * |a - a'|) := by
    have h := adamUnit_weighted he (a * z i) (a' * z i)
    rw [← sub_mul, abs_mul, abs_mul] at h
    rw [abs_mul]
    calc |a| * (|z i| * |adamUnit e (a * z i) - adamUnit e (a' * z i)|) =
          |a| * |z i| * |adamUnit e (a * z i) - adamUnit e (a' * z i)| := by ring
      _ ≤ 2 * (|a - a'| * |z i|) := h
      _ = _ := by ring
  have sum : |a| * |∑ i, z i * (adamUnit e (a * z i) - adamUnit e (a' * z i))| ≤ (∑ i, |z i|) *
      (2 * |a - a'|) := by
    rw [Finset.sum_mul]
    refine (mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (abs_nonneg a)).trans ?_
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ ↦ each i
  rw [unitMove_sub, abs_mul, abs_of_nonneg hr]
  have iw : 0 ≤ 1 / W := by positivity
  have inner : |a| * |adamUnit e a - adamUnit e a' + (1 / W) * ∑ i, z i *
      (adamUnit e (a * z i) - adamUnit e (a' * z i))| ≤
      (1 + (1 / W) * ∑ i, |z i|) * (2 * |a - a'|) := by
    refine (mul_le_mul_of_nonneg_left (abs_add_le _ _) (abs_nonneg a)).trans ?_
    rw [abs_mul, abs_of_nonneg iw, mul_add, add_mul, one_mul]
    refine add_le_add (adamUnit_weighted he a a') ?_
    calc |a| * (1 / W * |∑ i, z i * (adamUnit e (a * z i) - adamUnit e (a' * z i))|) =
          1 / W * (|a| * |∑ i, z i * (adamUnit e (a * z i) - adamUnit e (a' * z i))|) := by ring
      _ ≤ 1 / W * ((∑ i, |z i|) * (2 * |a - a'|)) := mul_le_mul_of_nonneg_left sum iw
      _ = _ := by ring
  calc |a| * (η * |adamUnit e a - adamUnit e a' + (1 / W) * ∑ i, z i *
      (adamUnit e (a * z i) - adamUnit e (a' * z i))|) =
        η * (|a| * |adamUnit e a - adamUnit e a' + (1 / W) * ∑ i, z i *
            (adamUnit e (a * z i) - adamUnit e (a' * z i))|) := by ring
    _ ≤ η * ((1 + (1 / W) * ∑ i, |z i|) * (2 * |a - a'|)) := mul_le_mul_of_nonneg_left inner hr
    _ = _ := by unfold moveCap; ring

/-- On the positive side the up bias alone already moves the unit. -/
theorem unitMove_ge {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : ι → ℝ) {a : ℝ}
    (ha : 0 ≤ a) :
    η * adamUnit e a ≤ unitMove η W e z a := by
  unfold unitMove
  apply mul_le_mul_of_nonneg_left _ hr
  have each (i) : 0 ≤ z i * adamUnit e (a * z i) := by
    unfold adamUnit; rw [← mul_div_assoc]
    exact div_nonneg (by nlinarith [mul_self_nonneg (z i)]) (by positivity)
  have sum : 0 ≤ ∑ i, z i * adamUnit e (a * z i) := Finset.sum_nonneg fun i _ ↦ each i
  have iw : 0 ≤ 1 / W := by positivity
  linarith [mul_nonneg iw sum]

/-- Odd part of a unit's contribution, as a function of its backward signal `κ`. -/
def unitOdd (η W e : ℝ) (z : ι → ℝ) (y T κ : ℝ) :=
  κ * unitMove η W e z (2 * relu y * κ) ^ 2 + 2 * T * relu y * unitMove η W e z (2 * relu y * κ)

/-- Nonnegative part of a unit's contribution. It is present when the unit is pushed up. -/
def unitEven (η W e : ℝ) (z : ι → ℝ) (y T κ : ℝ) :=
  if 0 < κ then T * unitMove η W e z (2 * relu y * κ) ^ 2 else 0

theorem unitOdd_neg (η W e : ℝ) (z : ι → ℝ) (y T κ : ℝ) :
    unitOdd η W e z y T (-κ) = -unitOdd η W e z y T κ := by
  simp only [unitOdd, mul_neg, unitMove_neg]; ring

private theorem relu_nonneg' (y : ℝ) : 0 ≤ relu y := le_max_right _ _

/-- A unit contributes at least its odd part plus its nonnegative part. -/
theorem unit_lower {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : ι → ℝ) {y T : ℝ}
    (hT : 0 ≤ T) (κ : ℝ) :
    unitOdd η W e z y T κ + unitEven η W e z y T κ ≤
        unitRem y T κ (unitMove η W e z (2 * relu y * κ)) := by
  have low := unitRem_lower (y := y) (T := T) (κ := κ)
      (v := unitMove η W e z (2 * relu y * κ)) hT (by
      have s := unitMove_sign hr hw he z (2 * relu y * κ)
      rcases (relu_nonneg' y).eq_or_lt with zero | pos
      · rw [← zero, mul_zero, zero_mul, unitMove_zero, mul_zero]
      · have : 0 ≤ 2 * relu y * (κ * unitMove η W e z (2 * relu y * κ)) := by linarith
        exact nonneg_of_mul_nonneg_right this (by positivity))
    (fun dead ↦ by rw [show relu y = 0 from max_eq_right dead, mul_zero, zero_mul, unitMove_zero])
  unfold unitOdd unitEven; linarith

theorem unitOdd_abs_le {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : ι → ℝ) {y T : ℝ}
    (hT : 0 ≤ T) (κ : ℝ) :
    |unitOdd η W e z y T κ| ≤ moveCap η W z ^ 2 * |κ| + 2 * T * relu y * moveCap η W z := by
  have m := unitMove_abs_le hr hw he z (2 * relu y * κ)
  have cap := moveCap_nonneg hr hw z
  unfold unitOdd
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul, abs_pow, mul_comm]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) m 2) (abs_nonneg κ)
  · rw [abs_mul, abs_of_nonneg (by have := relu_nonneg' y; positivity)]
    exact mul_le_mul_of_nonneg_left m (by have := relu_nonneg' y; positivity)

theorem unitEven_bounds {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : ι → ℝ) {y T : ℝ}
    (hT : 0 ≤ T) (κ : ℝ) :
    0 ≤ unitEven η W e z y T κ ∧ unitEven η W e z y T κ ≤ T * moveCap η W z ^ 2 := by
  have m := unitMove_abs_le hr hw he z (2 * relu y * κ)
  have sq : unitMove η W e z (2 * relu y * κ) ^ 2 ≤ moveCap η W z ^ 2 := by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) m 2
  unfold unitEven
  split_ifs
  · exact ⟨mul_nonneg hT (sq_nonneg _), mul_le_mul_of_nonneg_left sq hT⟩
  · exact ⟨le_rfl, mul_nonneg hT (sq_nonneg _)⟩

/-- Both parts are Lipschitz in the backward signal. -/
theorem unit_lipschitz {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : ι → ℝ) {y T : ℝ}
    (hT : 0 ≤ T) (κ κ' : ℝ) :
    let M := moveCap η W z
    let Λ := moveSlope η W e z * (2 * relu y)
    |unitOdd η W e z y T κ - unitOdd η W e z y T κ'| ≤ (5 * M ^ 2 + 2 * T * relu y * Λ) * |κ - κ'| ∧
      |unitEven η W e z y T κ - unitEven η W e z y T κ'| ≤ 2 * M * T * Λ * |κ - κ'| := by
  intro M Λ
  set m := unitMove η W e z (2 * relu y * κ) with hm
  set m' := unitMove η W e z (2 * relu y * κ') with hm'
  have ry := relu_nonneg' y
  have Mp : 0 ≤ M := moveCap_nonneg hr hw z
  have Sp := moveSlope_nonneg hr hw he z
  have bm : |m| ≤ M := unitMove_abs_le hr hw he z _
  have bm' : |m'| ≤ M := unitMove_abs_le hr hw he z _
  have dk := abs_nonneg (κ - κ')
  have lip : |m - m'| ≤ Λ * |κ - κ'| := by
    refine (unitMove_lipschitz hr hw he z _ _).trans_eq ?_
    rw [← mul_sub, abs_mul, abs_of_nonneg (by positivity : 0 ≤ 2 * relu y)]; ring
  have weighted : |κ| * |m - m'| ≤ 2 * M * |κ - κ'| := by
    rcases ry.eq_or_lt with zero | pos
    · have e0 : m - m' = 0 := by simp only [hm, hm', ← zero, mul_zero, zero_mul, sub_self]
      rw [e0, abs_zero, mul_zero]; positivity
    · have h := unitMove_weighted hr hw he z (2 * relu y * κ) (2 * relu y * κ')
      have e1 : |2 * relu y * κ| = 2 * relu y * |κ| :=
          by rw [abs_mul, abs_of_pos (by positivity : 0 < 2 * relu y)]
      have e2 : |2 * relu y * κ - 2 * relu y * κ'| = 2 * relu y * |κ - κ'| := by
        rw [← mul_sub, abs_mul, abs_of_pos (by positivity : 0 < 2 * relu y)]
      rw [e1, e2] at h
      have : 2 * relu y * (|κ| * |m - m'|) ≤ 2 * relu y * (2 * M * |κ - κ'|) := by
        calc _ = 2 * relu y * |κ| * |m - m'| := by ring
          _ ≤ 2 * moveCap η W z * (2 * relu y * |κ - κ'|) := h
          _ = _ := by ring
      exact le_of_mul_le_mul_left this (by positivity)
  have sm := abs_le.mp bm; have sm' := abs_le.mp bm'
  constructor
  · have split : unitOdd η W e z y T κ - unitOdd η W e z y T κ' =
        (κ - κ') * m' ^ 2 + κ * (m - m') * (m + m') + 2 * T * relu y * (m - m') :=
            by simp only [unitOdd, ← hm, ← hm']; ring
    rw [split]
    refine (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ?_ ?_)) ?_)
      |>.trans_eq (by ring :
        |κ - κ'| * M ^ 2 + 2 * M * |κ - κ'| * (2 * M) + 2 * T * relu y * (Λ * |κ - κ'|) = _)
    · rw [abs_mul, abs_pow]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) bm' 2) dk
    · rw [abs_mul, abs_mul]
      exact mul_le_mul weighted ((abs_add_le _ _).trans (by linarith)) (abs_nonneg _)
        (by positivity)
    · rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ 2 * T * relu y)]
      exact mul_le_mul_of_nonneg_left lip (by positivity)
  · have sign (k : ℝ) (hk : k ≤ 0) : unitMove η W e z (2 * relu y * k) ≤ 0 := by
      have s := unitMove_sign hr hw he z (2 * relu y * k)
      rcases ry.eq_or_lt with zero | pos
      · rw [← zero, mul_zero, zero_mul, unitMove_zero]
      · rcases hk.eq_or_lt with rfl | neg
        · rw [mul_zero, unitMove_zero]
        · by_contra h
          have : 2 * relu y * k * unitMove η W e z (2 * relu y * k) < 0 :=
            mul_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (by positivity) neg) (lt_of_not_ge h)
          linarith
    have signp (k : ℝ) (hk : 0 < k) : 0 ≤ unitMove η W e z (2 * relu y * k) := by
      have s := unitMove_sign hr hw he z (2 * relu y * k)
      rcases ry.eq_or_lt with zero | pos
      · rw [← zero, mul_zero, zero_mul, unitMove_zero]
      · exact nonneg_of_mul_nonneg_right s (by positivity)
    have target : 2 * M * T * Λ * |κ - κ'| = T * (2 * M * (Λ * |κ - κ'|)) := by ring
    have dm := abs_le.mp lip
    unfold unitEven
    rw [← hm, ← hm', target]
    by_cases p : 0 < κ <;> by_cases p' : 0 < κ'
    · rw [ite_eq_left p, ite_eq_left p', ← mul_sub, abs_mul, abs_of_nonneg hT]
      apply mul_le_mul_of_nonneg_left _ hT
      rw [show m ^ 2 - m' ^ 2 = (m - m') * (m + m') by ring, abs_mul, mul_comm (2 * M)]
      exact mul_le_mul lip ((abs_add_le _ _).trans (by linarith)) (abs_nonneg _) (by positivity)
    · have a := signp κ p; have b := sign κ' (not_lt.mp p'); rw [← hm] at a; rw [← hm'] at b
      rw [ite_eq_left p, ite_eq_right p', sub_zero, abs_mul, abs_of_nonneg hT,
          abs_of_nonneg (sq_nonneg _)]
      apply mul_le_mul_of_nonneg_left _ hT
      nlinarith [dm.2, sm.2, mul_nonneg a (sub_nonneg.mpr sm.2)]
    · have a := sign κ (not_lt.mp p); have b := signp κ' p'; rw [← hm] at a; rw [← hm'] at b
      rw [ite_eq_right p, ite_eq_left p', zero_sub, abs_neg, abs_mul, abs_of_nonneg hT,
          abs_of_nonneg (sq_nonneg _)]
      apply mul_le_mul_of_nonneg_left _ hT
      nlinarith [dm.1, sm'.2, mul_nonneg b (sub_nonneg.mpr sm'.2)]
    · rw [ite_eq_right p, ite_eq_right p', sub_zero, abs_zero]; exact mul_nonneg hT (by positivity)

end JaxHPLean.Transformer.BranchSignal
