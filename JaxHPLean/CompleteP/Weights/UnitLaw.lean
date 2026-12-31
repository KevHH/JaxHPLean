/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Weights.UnitResponse
public import JaxHPLean.Foundations.GaussianSums

/-! Hidden units with independent Gaussian backward signals. The summed
contribution of all units concentrates above a fixed share of its mean. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory
open scoped NNReal
variable {ι κ : Type*} [Fintype ι] [Fintype κ]

theorem continuous_adamUnit {e : ℝ} (he : 0 < e) : Continuous (adamUnit e) := by
  unfold adamUnit
  exact continuous_id.div (continuous_abs.add continuous_const) fun x ↦ by positivity

theorem continuous_unitMove (η W : ℝ) {e : ℝ} (he : 0 < e) (z : ι → ℝ) :
    Continuous (unitMove η W e z) := by
  unfold unitMove
  have c := continuous_adamUnit he
  fun_prop

theorem measurable_unit (η W : ℝ) {e : ℝ} (he : 0 < e) (z : ι → ℝ) (y T σ : ℝ) :
    Measurable fun x : ℝ ↦ unitOdd η W e z y T (σ * x) + unitEven η W e z y T (σ * x) := by
  have m : Measurable (unitMove η W e z) := (continuous_unitMove η W he z).measurable
  unfold unitOdd unitEven
  refine Measurable.add (by fun_prop) (Measurable.ite ?_ (by fun_prop) measurable_const)
  exact measurableSet_lt measurable_const (by fun_prop)

/-- Mean of one unit under a centered Gaussian signal of variance `v`, in
either orientation `σ = ±1`. The odd part integrates to zero. -/
theorem unit_mean_lower {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : ι → ℝ) {y T : ℝ}
    (hT : 0 ≤ T)
    (v : ℝ≥0) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) :
    T * η ^ 2 * (relu y ^ 2 * v) / (2 * (24 * (relu y ^ 2 * v) + e ^ 2)) ≤
      ∫ x, unitOdd η W e z y T (σ * x) + unitEven η W e z y T (σ * x) ∂gaussianReal 0 v := by
  let γ := gaussianReal 0 v
  let M := moveCap η W z
  have idL : MemLp (fun x : ℝ ↦ x) 2 γ := memLp_id_gaussianReal 2
  have sabs (x : ℝ) : |σ * x| = |x| := by rcases hσ with rfl | rfl <;> simp
  have mo : Measurable fun x : ℝ ↦ unitOdd η W e z y T (σ * x) := by
    have m : Measurable (unitMove η W e z) := (continuous_unitMove η W he z).measurable
    unfold unitOdd; fun_prop
  have me : Measurable fun x : ℝ ↦ unitEven η W e z y T (σ * x) := by
    have m : Measurable (unitMove η W e z) := (continuous_unitMove η W he z).measurable
    unfold unitEven
    exact Measurable.ite (measurableSet_lt measurable_const (by fun_prop)) (by fun_prop)
      measurable_const
  have io : Integrable (fun x : ℝ ↦ unitOdd η W e z y T (σ * x)) γ := by
    have dom : Integrable (fun x : ℝ ↦ M ^ 2 * |x| + 2 * T * relu y * M) γ :=
      ((idL.integrable (by norm_num)).norm.const_mul _).add (integrable_const _)
    refine dom.mono mo.aestronglyMeasurable (.of_forall fun x ↦ ?_)
    rw [Real.norm_eq_abs, Real.norm_eq_abs]
    exact ((unitOdd_abs_le hr hw he z hT (σ * x)).trans_eq (by rw [sabs])).trans (le_abs_self _)
  have ie : Integrable (fun x : ℝ ↦ unitEven η W e z y T (σ * x)) γ := by
    apply Integrable.of_bound (C := T * M ^ 2) me.aestronglyMeasurable
    exact .of_forall fun x ↦ by
      have b := unitEven_bounds (y := y) hr hw he z hT (σ * x)
      rw [Real.norm_eq_abs, abs_of_nonneg b.1]; exact b.2
  have zero : ∫ x, unitOdd η W e z y T (σ * x) ∂γ = 0 :=
    gaussian_odd_integral v fun x ↦ by rw [mul_neg, unitOdd_neg]
  rw [integral_add io ie, zero, zero_add, gaussian_reflect_integral v ie]
  have sat := gaussian_saturation_mean v (2 * relu y) he
  have ry : 0 ≤ relu y := le_max_right _ _
  have point (x : ℝ) : T * η ^ 2 * ((2 * relu y * x) ^ 2 / (2 * ((2 * relu y * x) ^ 2 + e ^ 2))) ≤
      unitEven η W e z y T (σ * x) + unitEven η W e z y T (σ * (-x)) := by
    have key (k : ℝ) (kp : 0 < k) : T * η ^ 2 * ((2 * relu y * k) ^ 2 /
        (2 * ((2 * relu y * k) ^ 2 + e ^ 2))) ≤ unitEven η W e z y T k := by
      have a0 : 0 ≤ 2 * relu y * k := by positivity
      have ge := unitMove_ge hr hw he z a0
      have au : 0 ≤ adamUnit e (2 * relu y * k) := by
        rw [adamUnit, abs_of_nonneg a0]; positivity
      have sq : (η * adamUnit e (2 * relu y * k)) ^ 2 ≤ unitMove η W e z (2 * relu y * k) ^ 2 :=
        pow_le_pow_left₀ (mul_nonneg hr au) ge 2
      have frac : (2 * relu y * k) ^ 2 / (2 * ((2 * relu y * k) ^ 2 + e ^ 2)) ≤
          adamUnit e (2 * relu y * k) ^ 2 := by
        rw [adamUnit, abs_of_nonneg a0, div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith [sq_nonneg (2 * relu y * k - e), sq_nonneg (2 * relu y * k),
            mul_nonneg (sq_nonneg (2 * relu y * k)) (sq_nonneg (2 * relu y * k - e))]
      rw [unitEven, ite_eq_left kp]
      calc T * η ^ 2 * ((2 * relu y * k) ^ 2 / (2 * ((2 * relu y * k) ^ 2 + e ^ 2))) ≤ T * η ^ 2 *
          adamUnit e (2 * relu y * k) ^ 2 :=
            mul_le_mul_of_nonneg_left frac (by positivity)
        _ = T * (η * adamUnit e (2 * relu y * k)) ^ 2 := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left sq hT
    have nn (k : ℝ) : 0 ≤ unitEven η W e z y T k := (unitEven_bounds hr hw he z hT k).1
    rcases lt_trichotomy x 0 with neg | rfl | pos
    · have h := key (-x) (by linarith)
      rw [show (2 * relu y * (-x)) ^ 2 = (2 * relu y * x) ^ 2 by ring] at h
      rcases hσ with rfl | rfl
      · simpa using h.trans (le_add_of_nonneg_left (nn _))
      · simpa using h.trans (le_add_of_nonneg_right (nn _))
    · simp only [mul_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div,
        neg_zero]
      linarith [nn 0]
    · have h := key x pos
      rcases hσ with rfl | rfl
      · simpa using h.trans (le_add_of_nonneg_right (nn _))
      · simpa using h.trans (le_add_of_nonneg_left (nn _))
  have ie' := gaussian_neg_integrable ie
  have big := gaussian_saturation_integrable v (2 * relu y) he
  have factor : (fun x : ℝ ↦ T * η ^ 2 * ((2 * relu y * x) ^ 2 /
      (2 * ((2 * relu y * x) ^ 2 + e ^ 2)))) =
      fun x ↦ (T * η ^ 2 / 2) * ((2 * relu y * x) ^ 2 / ((2 * relu y * x) ^ 2 + e ^ 2)) := by
    funext x; field_simp
  have lowint : Integrable (fun x : ℝ ↦ T * η ^ 2 *
      ((2 * relu y * x) ^ 2 / (2 * ((2 * relu y * x) ^ 2 + e ^ 2)))) γ := by
    rw [factor]
    exact big.const_mul _
  have mono := integral_mono lowint (ie.add ie') point
  rw [factor, integral_const_mul] at mono
  have chain : (T * η ^ 2 / 2) * (((2 * relu y) ^ 2 * v) /
      (2 * (6 * ((2 * relu y) ^ 2 * v) + e ^ 2))) ≤
      ∫ x, unitEven η W e z y T (σ * x) + unitEven η W e z y T (σ * (-x)) ∂γ :=
    (mul_le_mul_of_nonneg_left sat (by positivity)).trans mono
  have same : T * η ^ 2 * (relu y ^ 2 * v) / (2 * (24 * (relu y ^ 2 * v) + e ^ 2)) =
      ((T * η ^ 2 / 2) * (((2 * relu y) ^ 2 * v) / (2 * (6 * ((2 * relu y) ^ 2 * v) + e ^ 2)))) /
          2 := by
    have : 0 < 24 * (relu y ^ 2 * (v : ℝ)) + e ^ 2 := by positivity
    field_simp; ring
  rw [same]
  exact div_le_div_of_nonneg_right chain (by norm_num)

/-- With independent Gaussian backward signals, the summed contribution of
all hidden units falls below half of its mean with small probability. -/
theorem unit_sum_tail {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : κ → ℝ) (y T : ι → ℝ)
    (hT : ∀ j, 0 ≤ T j) (v : ℝ≥0) {σ : ℝ} (hσ : σ = 1 ∨ σ = -1) {M : ℝ} (hM : 0 < M)
    (total : M ≤ ∑ j, T j * η ^ 2 * (relu (y j) ^ 2 * v) /
        (2 * (24 * (relu (y j) ^ 2 * v) + e ^ 2))) :
    (Measure.pi fun _ : ι ↦ gaussianReal 0 v).real
      {ζ | ∑ j, (unitOdd η W e z (y j) (T j) (σ * ζ j) + unitEven η W e z (y j) (T j) (σ * ζ j)) <
          M / 2} ≤
      (∑ j, (2 * (moveCap η W z ^ 2) ^ 2 * v + 2 *
          (2 * T j * relu (y j) * moveCap η W z + T j * moveCap η W z ^ 2) ^ 2)) / (M / 2) ^ 2 := by
  have sabs (x : ℝ) : |σ * x| = |x| := by rcases hσ with rfl | rfl <;> simp
  apply gaussian_sum_lower_tail v (fun j x ↦ unitOdd η W e z (y j) (T j) (σ * x) +
      unitEven η W e z (y j) (T j) (σ * x))
    (fun j ↦ measurable_unit η W he z (y j) (T j) σ) _ _ _ hM
    (total.trans (Finset.sum_le_sum fun j _ ↦ unit_mean_lower hr hw he z (hT j) v hσ))
  intro j x
  have o := unitOdd_abs_le hr hw he z (hT j) (y := y j) (σ * x)
  have ev := unitEven_bounds hr hw he z (hT j) (y := y j) (σ * x)
  rw [sabs] at o
  refine (abs_add_le _ _).trans ?_
  rw [abs_of_nonneg ev.1]; linarith [ev.2]

/-- Moving every backward signal by at most `τ` times the unit's squared
activation changes the summed contribution by a controlled amount. -/
theorem unit_sum_shift {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : κ → ℝ) (y T : ι → ℝ)
    (hT : ∀ j, 0 ≤ T j) (a b : ι → ℝ) {τ : ℝ} (near : ∀ j, |a j - b j| ≤ τ * relu (y j) ^ 2) :
    (∑ j, (unitOdd η W e z (y j) (T j) (b j) + unitEven η W e z (y j) (T j) (b j))) -
        τ * ∑ j, relu (y j) ^ 2 * (5 * moveCap η W z ^ 2 + 2 * T j * relu (y j) *
            (moveSlope η W e z * (2 * relu (y j))) +
          2 * moveCap η W z * T j * (moveSlope η W e z * (2 * relu (y j)))) ≤
      ∑ j, (unitOdd η W e z (y j) (T j) (a j) + unitEven η W e z (y j) (T j) (a j)) := by
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun j _ ↦ ?_
  obtain ⟨lo, le⟩ := unit_lipschitz hr hw he z (hT j) (y := y j) (a j) (b j)
  have ry : 0 ≤ relu (y j) := le_max_right _ _
  have Mp := moveCap_nonneg hr hw z
  have Sp := moveSlope_nonneg hr hw he z
  have c1 : 0 ≤ 5 * moveCap η W z ^ 2 + 2 * T j * relu (y j) *
      (moveSlope η W e z * (2 * relu (y j))) := by
    have := hT j; positivity
  have c2 : 0 ≤ 2 * moveCap η W z * T j * (moveSlope η W e z * (2 * relu (y j))) :=
      by have := hT j; positivity
  have b1 := (abs_le.mp (lo.trans (mul_le_mul_of_nonneg_left (near j) c1))).1
  have b2 := (abs_le.mp (le.trans (mul_le_mul_of_nonneg_left (near j) c2))).1
  nlinarith [b1, b2]

/-- A shift of the backward signals along the squared activations `h j = relu (y j) ^ 2` cannot
hide a small unit sum. Let the signals be `-(Z j + h j * k)` for a scalar `k`. If their readout
`∑ h j κ j` and the readout `∑ h j Z j` of `Z` are both below `τ/2 · ∑ h²`, then `|k| < τ`, so
the unit sums at the signals and at `-Z` differ by at most `τ` times the Lipschitz sum. With
that sum at most `L`, `τ L ≤ m/4` and the unit sum at the signals below `m/4`, the unit sum
at `-Z` is below `m/2`. -/
theorem unit_sum_of_shift {η W e : ℝ} (hr : 0 ≤ η) (hw : 0 < W) (he : 0 < e) (z : κ → ℝ)
    (y T Z : ι → ℝ) (hT : ∀ j, 0 ≤ T j) (k : ℝ) {τ L m : ℝ} (tp : 0 < τ)
    (pos : 0 < ∑ j, (relu (y j) ^ 2) ^ 2)
    (beta : |∑ j, relu (y j) ^ 2 * -(Z j + relu (y j) ^ 2 * k)| ≤
      τ / 2 * ∑ j, (relu (y j) ^ 2) ^ 2)
    (small : |∑ j, relu (y j) ^ 2 * Z j| < τ / 2 * ∑ j, (relu (y j) ^ 2) ^ 2)
    (lip : ∑ j, relu (y j) ^ 2 * (5 * moveCap η W z ^ 2 + 2 * T j * relu (y j) *
        (moveSlope η W e z * (2 * relu (y j))) +
      2 * moveCap η W z * T j * (moveSlope η W e z * (2 * relu (y j)))) ≤ L)
    (budget : τ * L ≤ m / 4)
    (bad : ∑ j, (unitOdd η W e z (y j) (T j) (-(Z j + relu (y j) ^ 2 * k)) +
      unitEven η W e z (y j) (T j) (-(Z j + relu (y j) ^ 2 * k))) < m / 4) :
    ∑ j, (unitOdd η W e z (y j) (T j) (-1 * Z j) + unitEven η W e z (y j) (T j) (-1 * Z j)) <
      m / 2 := by
  let S2 := ∑ j, (relu (y j) ^ 2) ^ 2
  have split : ∑ j, relu (y j) ^ 2 * -(Z j + relu (y j) ^ 2 * k) =
      -(∑ j, relu (y j) ^ 2 * Z j) - k * S2 := by
    simp only [S2, Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ ↦ by ring
  have kb : |k| < τ := by
    have b1 : |k * S2| ≤ |∑ j, relu (y j) ^ 2 * Z j| + τ / 2 * S2 := by
      have eqk : k * S2 = -(∑ j, relu (y j) ^ 2 * Z j) -
          ∑ j, relu (y j) ^ 2 * -(Z j + relu (y j) ^ 2 * k) := by
        rw [split]
        ring
      rw [eqk]
      exact (abs_sub _ _).trans (by rw [abs_neg]; exact add_le_add le_rfl beta)
    rw [abs_mul, abs_of_pos pos] at b1
    have : |k| * S2 < τ * S2 := by linarith
    exact lt_of_mul_lt_mul_right this pos.le
  have near (j) : |-(Z j + relu (y j) ^ 2 * k) - -1 * Z j| ≤ τ * relu (y j) ^ 2 := by
    rw [show -(Z j + relu (y j) ^ 2 * k) - -1 * Z j = -(relu (y j) ^ 2 * k) by ring, abs_neg,
      abs_mul, abs_of_nonneg (sq_nonneg _), mul_comm]
    exact mul_le_mul_of_nonneg_right kb.le (sq_nonneg _)
  have shift := unit_sum_shift hr hw he z y T hT (fun j ↦ -(Z j + relu (y j) ^ 2 * k))
    (fun j ↦ -1 * Z j) near
  have tl := mul_le_mul_of_nonneg_left lip tp.le
  linarith [shift, tl]

end JaxHPLean.Transformer.BranchSignal
