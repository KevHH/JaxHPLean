/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Weights.WeightLaw
public import Mathlib.Algebra.Order.Chebyshev

/-! Elementary bounds that turn a few statistics of one draw into the event
`WeightData`. Nothing here is probabilistic. `DrawStats` bundles the statistics,
`unit_stat_bounds` turns them into the bounds `UnitBounds` on each hidden unit, and
`stats_mean`, `stats_var` and `stats_lip` give the three sums of `WeightData`. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open scoped NNReal
variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- Dot product of a gradient vector with its own first-step change, at a
nonnegative activation level `φ`. -/
theorem adam_dot_bounds (b : κ → ℝ) {e φ : ℝ} (he : 0 < e) (hφ : 0 ≤ φ) :
    (∑ k, b k * adamUnit e (b k * φ) ≤ ∑ k, |b k|) ∧
      min 1 φ * ∑ k, b k ^ 2 / (|b k| + e) ≤ ∑ k, b k * adamUnit e (b k * φ) := by
  have form (k) : b k * adamUnit e (b k * φ) = b k ^ 2 * φ / (|b k| * φ + e) := by
    unfold adamUnit; rw [abs_mul, abs_of_nonneg hφ]; ring
  simp only [form]
  refine ⟨Finset.sum_le_sum fun k _ ↦ ?_, ?_⟩
  · rw [div_le_iff₀ (by positivity), ← sq_abs (b k)]
    nlinarith [abs_nonneg (b k), mul_nonneg (abs_nonneg (b k)) he.le,
        mul_nonneg (sq_nonneg |b k|) hφ]
  · rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ ↦ ?_
    have ab := abs_nonneg (b k)
    rw [← sq_abs (b k), ← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
    rcases le_total φ 1 with small | large
    · rw [min_eq_right small]
      nlinarith [mul_nonneg (mul_nonneg (sq_nonneg |b k|) hφ)
          (mul_nonneg ab (sub_nonneg.mpr small))]
    · rw [min_eq_left large, one_mul]
      nlinarith [mul_nonneg (mul_nonneg (sq_nonneg |b k|) he.le) (sub_nonneg.mpr large)]

/-- A truncated sum keeps a definite share of the full sum when the second moment is controlled. -/
theorem min_sum_lower (x : ι → ℝ) (pos : ∀ j, 0 ≤ x j) {X : ℝ} (hX : 1 ≤ X) :
    (∑ j, x j) / X - (∑ j, x j ^ 2) / X ^ 2 ≤ ∑ j, min (x j) 1 := by
  rw [Finset.sum_div, Finset.sum_div, ← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun j _ ↦ ?_
  have xp := pos j
  have Xp : 0 < X := by linarith
  have eq : x j / X - x j ^ 2 / X ^ 2 = x j * (X - x j) / X ^ 2 := by field_simp
  rw [eq, div_le_iff₀ (by positivity)]
  rcases le_total (x j) 1 with small | large
  · rw [min_eq_left small]
    nlinarith [mul_nonneg xp (sq_nonneg (x j)),
        mul_nonneg xp (mul_nonneg Xp.le (sub_nonneg.mpr hX))]
  · rw [min_eq_right large, one_mul]
    nlinarith [sq_nonneg (X - x j), mul_nonneg (sub_nonneg.mpr large) Xp.le]

/-- Powers two to four of a rectified value are at most one plus the eighth power. -/
theorem relu_pow_le (y : ℝ) :
    relu y ^ 2 ≤ 1 + y ^ 8 ∧ relu y ^ 3 ≤ 1 + y ^ 8 ∧ relu y ^ 4 ≤ 1 + y ^ 8 ∧
      relu y ^ 8 ≤ y ^ 8 := by
  have r0 : 0 ≤ relu y := le_max_right _ _
  have r8 : relu y ^ 8 ≤ y ^ 8 := by
    rcases le_total 0 y with p | n
    · rw [show relu y = y from max_eq_left p]
    · rw [show relu y = 0 from max_eq_right n, zero_pow (by norm_num)]; positivity
  have key (k : ℕ) (hk : k ≤ 8) : relu y ^ k ≤ 1 + y ^ 8 := by
    rcases le_total (relu y) 1 with small | large
    · refine (pow_le_one₀ r0 small).trans ?_
      nlinarith [pow_nonneg (sq_nonneg y) 4, show y ^ 8 = (y ^ 2) ^ 4 by ring]
    · exact (pow_le_pow_right₀ large hk).trans (r8.trans (by linarith))
  exact ⟨key 2 (by norm_num), key 3 (by norm_num), key 4 (by norm_num), r8⟩

variable {s : Shape}

/-- Shape-free constant of the mean: the event uses `m = lbMean * η³ / depthRatio`. -/
def lbMean (r : Recipe) (v ε m₀ c₄ E8 : ℝ) :=
  let a := v * m₀ ^ 2 / r.baseWidth
  r.baseWidth * (m₀ ^ 2 / (m₀ + ε * r.baseWidth)) * a * c₄ /
      ((24 * a + ε ^ 2) * max 1 (2 * E8 / c₄))

/-- Shape-free constant of the Lipschitz sum: `L = η² * H * lbLip`. -/
def lbLip (r : Recipe) (ε U₀ E8 : ℝ) :=
  (1 + E8) * (5 * (1 + r.baseWidth) ^ 2 + 4 * (Real.sqrt U₀ * (1 + r.baseWidth) / ε) *
      (2 + r.baseWidth))

/-- Shape-free constant of the variance sum: `V = η⁴ * sc² * H * lbVar`. -/
def lbVar (r : Recipe) (v U₀ E8 : ℝ) :=
  2 * (1 + r.baseWidth) ^ 4 * v * U₀ / r.baseWidth + 2 * U₀ * (1 + r.baseWidth) ^ 2 *
      (8 * (1 + E8) + 2 * (1 + r.baseWidth) ^ 2)

theorem widthRatio_eq (r : Recipe) (s : Shape) :
    widthRatio r s = (Fintype.card (Channel s) : ℝ) / r.baseWidth := by
  simp [widthRatio, Channel]

/-- Scale of raw gradients: one over width ratio times depth ratio. -/
def rawScale (r : Recipe) (s : Shape) := 1 / (widthRatio r s * depthRatio r s)

theorem rawScale_eq (r : Recipe) (s : Shape) :
    rawScale r s = r.baseWidth / ((Fintype.card (Channel s) : ℝ) * depthRatio r s) := by
  have np : (0 : ℝ) < Fintype.card (Channel s) := Nat.cast_pos.mpr Fintype.card_pos
  have dp : 0 < depthRatio r s := depthRatio_pos r s
  rw [rawScale, widthRatio_eq]; field_simp

/-- The raw gradient scale `1 / (widthRatio * depthRatio)` is positive. -/
theorem rawScale_pos (r : Recipe) (s : Shape) : 0 < rawScale r s :=
  one_div_pos.mpr (mul_pos (widthRatio_pos r s) (depthRatio_pos r s))

/-- The AdamW epsilon of a residual block in raw coordinates is `ε` times the raw gradient
scale. -/
theorem rawEps_eq (r : Recipe) (s : Shape) (ε : ℝ) : rawEps r s ε = ε * rawScale r s := by
  unfold rawEps rawScale
  ring

/-- The step dot product `unitT` of a hidden unit is nonnegative: each output bias moves against
its own gradient. -/
theorem unitT_nonneg (r : Recipe) (w : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s) {η ε : ℝ} (hr : 0 ≤ η) (he : 0 < ε) (j : Hidden s) :
    0 ≤ unitT r w sl u target l η ε j := by
  unfold unitT
  exact mul_nonneg (div_nonneg hr (widthRatio_pos r s).le) (Finset.sum_nonneg fun _ _ ↦
    mul_adamUnit_mul_nonneg (rawEps_pos r s he) _ (sq_nonneg _))

/-- Statistics of one draw that control the first AdamW step of the MLP at layer `l`. The
output-bias gradients have mass at least `m₀` and scaled second moment at most `U₀`, and the
normalized input of the MLP has absolute sum and square sum at most the channel count `N`. -/
structure StepStats (r : Recipe) (w : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s) (m₀ U₀ : ℝ) : Prop where
  /-- The output-bias gradients, summed in absolute value and scaled by the depth ratio, have
  mass at least `m₀`. -/
  mass : m₀ ≤ depthRatio r s * ∑ k, |unitB r w sl u target l k|
  /-- Their sum of squares, scaled by `N` and the squared depth ratio, is at most `U₀`. -/
  second : (Fintype.card (Channel s) : ℝ) * depthRatio r s ^ 2 * ∑ k,
      unitB r w sl u target l k ^ 2 ≤ U₀
  /-- The normalized input has absolute sum at most `N`. -/
  zabs : ∑ i, |unitZ r w sl u l i| ≤ Fintype.card (Channel s)
  /-- The normalized input has square sum at most `N`. -/
  zsq : ∑ i, unitZ r w sl u l i ^ 2 ≤ Fintype.card (Channel s)

/-- The statistics of one draw that `weight_data_of_stats` turns into the event `WeightData`:
those of `StepStats`, a lower bound `c₄` on the fourth moment of the rectified hidden
preactivations, and an upper bound `E8` on the eighth moment of the hidden preactivations. -/
structure DrawStats (r : Recipe) (w : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s) (m₀ U₀ c₄ E8 : ℝ) : Prop extends StepStats r w sl u target l m₀ U₀ where
  /-- The rectified hidden preactivations have fourth moment at least `c₄`. -/
  fourth : c₄ ≤ average fun j ↦ relu (unitY r w sl u l j) ^ 4
  /-- The hidden preactivations have eighth moment at most `E8`. -/
  eighth : average (fun j ↦ unitY r w sl u l j ^ 8) ≤ E8

section
variable {r : Recipe} {w : Weights s} {sl : Fin s.heads → ℝ} {u target : Token s} {l : Layer s}
  {m₀ U₀ c₄ E8 : ℝ}

/-- The fourth-moment condition of a draw, as a sum over the `H` hidden units. -/
theorem DrawStats.sum_fourth (d : DrawStats r w sl u target l m₀ U₀ c₄ E8) :
    (Fintype.card (Hidden s) : ℝ) * c₄ ≤ ∑ j, relu (unitY r w sl u l j) ^ 4 := by
  have Hp : (0 : ℝ) < Fintype.card (Hidden s) := Nat.cast_pos.mpr Fintype.card_pos
  have h : c₄ ≤ (∑ j, relu (unitY r w sl u l j) ^ 4) / Fintype.card (Hidden s) := d.fourth
  rw [le_div_iff₀ Hp] at h
  linarith

/-- The eighth-moment condition of a draw, as a sum over the `H` hidden units. -/
theorem DrawStats.sum_eighth (d : DrawStats r w sl u target l m₀ U₀ c₄ E8) :
    ∑ j, unitY r w sl u l j ^ 8 ≤ (Fintype.card (Hidden s) : ℝ) * E8 := by
  have Hp : (0 : ℝ) < Fintype.card (Hidden s) := Nat.cast_pos.mpr Fintype.card_pos
  have h : (∑ j, unitY r w sl u l j ^ 8) / Fintype.card (Hidden s) ≤ E8 := d.eighth
  rw [div_le_iff₀ Hp] at h
  linarith

/-- The eighth-moment condition in the form `∑ (1 + y⁸) ≤ H (1 + E8)` that the bounds of
`relu_pow_le` call for. -/
theorem DrawStats.sum_one_eighth (d : DrawStats r w sl u target l m₀ U₀ c₄ E8) :
    ∑ j, (1 + unitY r w sl u l j ^ 8) ≤ (Fintype.card (Hidden s) : ℝ) * (1 + E8) := by
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one]
  linarith [d.sum_eighth]

end

/-- The bounds at one draw on the quantities that `WeightData` names. `B` is the base width,
`sc = rawScale r s` and `e = rawEps r s ε`. The change of the hidden input has cap
`M ≤ η (1 + B)` and slope `S ≤ η (1 + B) / e`. The step dot product `T j` of each hidden unit and
the variance `vZ` of the backward signals are bounded on both sides. -/
structure UnitBounds (r : Recipe) (v : ℝ≥0) (w : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (η ε m₀ U₀ : ℝ) : Prop where
  /-- The cap `M` of the change of the hidden input. -/
  cap : moveCap η (widthRatio r s) (unitZ r w sl u l) ≤ η * (1 + r.baseWidth)
  /-- The slope `S` of the change of the hidden input. -/
  slope : moveSlope η (widthRatio r s) (rawEps r s ε) (unitZ r w sl u l) ≤
    η * (1 + r.baseWidth) / rawEps r s ε
  /-- The step dot product of each hidden unit is at most `η √U₀ sc`. -/
  step_le (j : Hidden s) : unitT r w sl u target l η ε j ≤ η * Real.sqrt U₀ * rawScale r s
  /-- The step dot product of each hidden unit is at least a fixed multiple of
  `min 1 (relu (y j) ^ 2)`. -/
  le_step (j : Hidden s) : η * rawScale r s * (m₀ ^ 2 / (m₀ + ε * r.baseWidth)) *
      min 1 (relu (unitY r w sl u l j) ^ 2) ≤ unitT r w sl u target l η ε j
  /-- The variance of the backward signals is at most `v U₀ sc² / B`. -/
  var_le : signalVar r v w sl u target l ≤ v * U₀ / r.baseWidth * rawScale r s ^ 2
  /-- The variance of the backward signals is at least `v m₀² sc² / B`. -/
  le_var : v * m₀ ^ 2 / r.baseWidth * rawScale r s ^ 2 ≤ signalVar r v w sl u target l

/-- The statistics of `StepStats` give the bounds `UnitBounds` on each hidden unit. By
Cauchy–Schwarz, the gradient mass and second moment bound the step dot products and the variance of
the backward signals, and the size of the normalized input caps its change. -/
theorem unit_stat_bounds (r : Recipe) (v : ℝ≥0) (w : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) {η ε m₀ U₀ : ℝ} (hr : 0 < η) (he : 0 < ε) (hm : 0 < m₀)
    (d : StepStats r w sl u target l m₀ U₀) : UnitBounds r v w sl u target l η ε m₀ U₀ := by
  obtain ⟨mass, second, zabs, zsq⟩ := d
  let B := (r.baseWidth : ℝ)
  let sc := rawScale r s
  let e := rawEps r s ε
  let N := (Fintype.card (Channel s) : ℝ)
  let D := depthRatio r s
  let W := widthRatio r s
  let b := unitB r w sl u target l
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have bp : 0 < B := by positivity
  have dp : 0 < D := depthRatio_pos r s
  have wp : 0 < W := widthRatio_pos r s
  have wE : W = N / B := widthRatio_eq r s
  have scE : sc = B / (N * D) := rawScale_eq r s
  have scp : 0 < sc := rawScale_pos r s
  have ep : 0 < e := rawEps_pos r s he
  have invW : 1 / W = B / N := by rw [wE]; field_simp
  let A := ∑ k, |b k|
  let Q := ∑ k, b k ^ 2
  have cs : A ^ 2 ≤ N * Q := by
    have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun k ↦ |b k|)
    simpa only [sq_abs, Finset.card_univ] using h
  have Gpos : 0 < D * A := hm.trans_le mass
  have Gsq : (D * A) ^ 2 ≤ U₀ := by
    calc (D * A) ^ 2 = D ^ 2 * A ^ 2 := by ring
      _ ≤ D ^ 2 * (N * Q) := mul_le_mul_of_nonneg_left cs (sq_nonneg D)
      _ = N * D ^ 2 * Q := by ring
      _ ≤ U₀ := second
  have Gle : D * A ≤ Real.sqrt U₀ := Real.le_sqrt_of_sq_le Gsq
  have scaled {X : ℝ} (hX : X ≤ N) : η * (1 + (1 / W) * X) ≤ η * (1 + B) := by
    rw [invW]
    apply mul_le_mul_of_nonneg_left _ hr.le
    exact add_le_add_right ((mul_le_mul_of_nonneg_left hX (by positivity : 0 ≤ B / N)).trans_eq
      (div_mul_cancel₀ B np.ne')) _
  have capM : moveCap η W (unitZ r w sl u l) ≤ η * (1 + B) := scaled zabs
  have capS : moveSlope η W e (unitZ r w sl u l) ≤ η * (1 + B) / e :=
    div_le_div_of_nonneg_right (scaled zsq) ep.le
  have scale : η / W * A = η * (D * A) * sc := by rw [scE, wE]; field_simp
  have Tup (j) : unitT r w sl u target l η ε j ≤ η * Real.sqrt U₀ * sc := by
    have pair := (adam_dot_bounds b ep (sq_nonneg (relu (unitY r w sl u l j)))).1
    calc unitT r w sl u target l η ε j ≤ η / W * A :=
          mul_le_mul_of_nonneg_left pair (by positivity)
      _ = η * (D * A) * sc := scale
      _ ≤ η * Real.sqrt U₀ * sc :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left Gle hr.le) scp.le
  have massD : (D * A) ^ 2 / (D * A + ε * B) ≤ D * ∑ k, b k ^ 2 / (|b k| + e) := by
    have h := adam_bias_mass r b (η := 1) one_pos he
    simpa only [one_mul] using! h
  have mono : m₀ ^ 2 / (m₀ + ε * B) ≤ (D * A) ^ 2 / (D * A + ε * B) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have d := sub_nonneg.mpr mass
    nlinarith [mul_nonneg d (mul_nonneg hm.le Gpos.le),
        mul_nonneg d (mul_nonneg (by positivity : 0 ≤ ε * B) (by linarith : 0 ≤ D * A + m₀))]
  have Tlow (j) : η * sc * (m₀ ^ 2 / (m₀ + ε * B)) * min 1 (relu (unitY r w sl u l j) ^ 2) ≤
      unitT r w sl u target l η ε j := by
    have pair := (adam_dot_bounds b ep (sq_nonneg (relu (unitY r w sl u l j)))).2
    have mn : 0 ≤ min 1 (relu (unitY r w sl u l j) ^ 2) := le_min zero_le_one (sq_nonneg _)
    have sumLow : m₀ ^ 2 / (m₀ + ε * B) / D ≤ ∑ k, b k ^ 2 / (|b k| + e) := by
      rw [div_le_iff₀ dp]; linarith [mono.trans massD]
    have coef : η / W = η * sc * D := by rw [scE, wE]; field_simp
    calc η * sc * (m₀ ^ 2 / (m₀ + ε * B)) * min 1 (relu (unitY r w sl u l j) ^ 2) =
          η / W * (min 1 (relu (unitY r w sl u l j) ^ 2) * (m₀ ^ 2 / (m₀ + ε * B) / D)) := by
            rw [coef]; field_simp
      _ ≤ η / W * (min 1 (relu (unitY r w sl u l j) ^ 2) * ∑ k, b k ^ 2 / (|b k| + e)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left sumLow mn) (by positivity)
      _ ≤ _ := mul_le_mul_of_nonneg_left pair (by positivity)
  have hvE : (hiddenVariance r s v : ℝ) = v * B / N :=
    (eq_div_iff np.ne').mpr (fan_variance r s v)
  have Qup : Q ≤ U₀ / (N * D ^ 2) := by rw [le_div_iff₀ (by positivity)]; linarith [second]
  have Qlow : m₀ ^ 2 / (N * D ^ 2) ≤ Q := by
    rw [div_le_iff₀ (by positivity)]
    have : m₀ ^ 2 ≤ (D * A) ^ 2 := pow_le_pow_left₀ hm.le mass 2
    nlinarith [mul_le_mul_of_nonneg_left cs (sq_nonneg D)]
  have vn : 0 ≤ (v : ℝ) := v.coe_nonneg
  refine { cap := capM, slope := capS, step_le := Tup, le_step := Tlow,
           var_le := ?_, le_var := ?_ }
  · change (hiddenVariance r s v : ℝ) * Q ≤ v * U₀ / B * sc ^ 2
    rw [hvE, scE]
    calc (v : ℝ) * B / N * Q ≤ v * B / N * (U₀ / (N * D ^ 2)) :=
        mul_le_mul_of_nonneg_left Qup (by positivity)
      _ = _ := by field_simp
  · change (v : ℝ) * m₀ ^ 2 / B * sc ^ 2 ≤ (hiddenVariance r s v : ℝ) * Q
    rw [hvE, scE]
    calc (v : ℝ) * m₀ ^ 2 / B * (B / (N * D)) ^ 2 = v * B / N * (m₀ ^ 2 / (N * D ^ 2)) := by
          field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left Qlow (by positivity)

theorem two_sq_bound (ρ c x : ℝ) (h : ρ ^ 2 ≤ 1 + x) :
    (2 * ρ + c) ^ 2 ≤ 8 * (1 + x) + 2 * c ^ 2 := by
  nlinarith [sq_nonneg (2 * ρ - c)]

/-- Rearrangement of the constant of the mean. -/
theorem mean_total (B N D t a c₄ ε X η : ℝ) (hB : B ≠ 0) (hN : N ≠ 0) (hD : D ≠ 0) (hX : X ≠ 0) :
    B * t * a * c₄ / ((24 * a + ε ^ 2) * X) * η ^ 3 / D = η ^ 3 * (B / (N * D)) * t * a /
        (2 * (24 * a + ε ^ 2)) * ((4 * N) * c₄ / (2 * X)) := by
  field_simp; ring

/-- The saturating share is monotone. -/
theorem saturation_mono {x x' e : ℝ} (hx : 0 ≤ x) (h : x ≤ x') (he : 0 < e) :
    x / (2 * (24 * x + e ^ 2)) ≤ x' / (2 * (24 * x' + e ^ 2)) := by
  rw [div_le_div_iff₀ (by positivity) (by have := hx.trans h; positivity)]
  nlinarith [mul_le_mul_of_nonneg_right h (sq_nonneg e)]

/-- Compare the share at activation level `φ` with a truncation of `φ²`. -/
theorem saturation_shape {a φ ε : ℝ} (an : 0 ≤ a) (φn : 0 ≤ φ) (he : 0 < ε) :
    a * min (φ ^ 2) 1 / (2 * (24 * a + ε ^ 2)) ≤ min 1 φ *
        (φ * a / (2 * (24 * (φ * a) + ε ^ 2))) := by
  rw [← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
  rcases le_total φ 1 with le | ge
  · rw [min_eq_left (by nlinarith : φ ^ 2 ≤ 1), min_eq_right le]
    nlinarith [mul_nonneg (mul_nonneg an (sq_nonneg φ)) (mul_nonneg an (sub_nonneg.mpr le)),
      mul_nonneg (mul_nonneg an (sq_nonneg φ)) (sq_nonneg ε)]
  · rw [min_eq_right (by nlinarith : (1 : ℝ) ≤ φ ^ 2), min_eq_left ge]
    nlinarith [mul_nonneg (mul_nonneg an (sq_nonneg ε)) (sub_nonneg.mpr ge),
        mul_nonneg an (mul_nonneg an φn)]

/-- The summed Gaussian means of the negative dot product are at least `lbMean η³ / depthRatio`:
the first condition of `WeightData`. Each hidden unit contributes at least a fixed multiple
of `min (relu (y j) ^ 4) 1`, and the moment bounds keep a share of those. -/
theorem stats_mean (r : Recipe) (v : ℝ≥0) (w : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) {η ε m₀ U₀ c₄ E8 : ℝ} (hr : 0 < η) (he : 0 < ε)
    (hm : 0 < m₀) (hc : 0 < c₄) (d : DrawStats r w sl u target l m₀ U₀ c₄ E8) :
    let y := unitY r w sl u l
    let T := unitT r w sl u target l η ε
    let e := rawEps r s ε
    let vZ := signalVar r v w sl u target l
    lbMean r v ε m₀ c₄ E8 * η ^ 3 / depthRatio r s ≤
      ∑ j, T j * η ^ 2 * (relu (y j) ^ 2 * vZ) / (2 * (24 * (relu (y j) ^ 2 * vZ) + e ^ 2)) := by
  intro y T e vZ
  have ub := unit_stat_bounds r v w sl u target l hr he hm d.toStepStats
  let H := (Fintype.card (Hidden s) : ℝ)
  let sc := rawScale r s
  let B := (r.baseWidth : ℝ)
  let N := (Fintype.card (Channel s) : ℝ)
  let D := depthRatio r s
  let a := (v : ℝ) * m₀ ^ 2 / B
  let t₀ := m₀ ^ 2 / (m₀ + ε * B)
  let X := max 1 (2 * E8 / c₄)
  have bp : 0 < B := by positivity
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have dp : 0 < D := depthRatio_pos r s
  have Hp : 0 < H := Nat.cast_pos.mpr Fintype.card_pos
  have HN : H = 4 * N := hidden_card s
  have scE : sc = B / (N * D) := rawScale_eq r s
  have scp : 0 < sc := rawScale_pos r s
  have ep : 0 < e := rawEps_pos r s he
  have eE : e = ε * sc := rawEps_eq r s ε
  have t0p : 0 < t₀ := by positivity
  have an : 0 ≤ a := by positivity
  let K₁ := η ^ 3 * sc * t₀ * a / (2 * (24 * a + ε ^ 2))
  have K1n : 0 ≤ K₁ := by positivity
  have per (j) : K₁ * min ((relu (y j) ^ 2) ^ 2) 1 ≤
      T j * η ^ 2 * (relu (y j) ^ 2 * vZ) / (2 * (24 * (relu (y j) ^ 2 * vZ) + e ^ 2)) := by
    set φ := relu (y j) ^ 2 with hφ
    have φn : 0 ≤ φ := sq_nonneg _
    have mn : 0 ≤ min 1 φ := le_min zero_le_one φn
    have vzn : a * sc ^ 2 ≤ vZ := ub.le_var
    have g_mono : φ * (a * sc ^ 2) / (2 * (24 * (φ * (a * sc ^ 2)) + e ^ 2)) ≤ φ * vZ /
        (2 * (24 * (φ * vZ) + e ^ 2)) :=
      saturation_mono (by positivity) (mul_le_mul_of_nonneg_left vzn φn) ep
    have reduce : φ * (a * sc ^ 2) / (2 * (24 * (φ * (a * sc ^ 2)) + e ^ 2)) = φ * a /
        (2 * (24 * (φ * a) + ε ^ 2)) := by
      rw [eE]; field_simp
    have shape : a * min (φ ^ 2) 1 / (2 * (24 * a + ε ^ 2)) ≤ min 1 φ *
        (φ * a / (2 * (24 * (φ * a) + ε ^ 2))) :=
      saturation_shape an φn he
    have gn : 0 ≤ φ * vZ / (2 * (24 * (φ * vZ) + e ^ 2)) := by
      have : 0 ≤ vZ := (by positivity : 0 ≤ a * sc ^ 2).trans vzn
      positivity
    calc K₁ * min (φ ^ 2) 1 = η ^ 3 * sc * t₀ * (a * min (φ ^ 2) 1 / (2 * (24 * a + ε ^ 2))) := by
          simp only [K₁]; ring
      _ ≤ η ^ 3 * sc * t₀ * (min 1 φ * (φ * a / (2 * (24 * (φ * a) + ε ^ 2)))) :=
          mul_le_mul_of_nonneg_left shape (by positivity)
      _ = (η * sc * t₀ * min 1 φ) * η ^ 2 * (φ * (a * sc ^ 2) /
          (2 * (24 * (φ * (a * sc ^ 2)) + e ^ 2))) := by rw [reduce]; ring
      _ ≤ (η * sc * t₀ * min 1 φ) * η ^ 2 * (φ * vZ / (2 * (24 * (φ * vZ) + e ^ 2))) :=
        mul_le_mul_of_nonneg_left g_mono (by positivity)
      _ ≤ T j * η ^ 2 * (φ * vZ / (2 * (24 * (φ * vZ) + e ^ 2))) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (ub.le_step j) (sq_nonneg η)) gn
      _ = _ := by ring
  have Xone : 1 ≤ X := le_max_left _ _
  have Xbig : 2 * E8 / c₄ ≤ X := le_max_right _ _
  have Xp : 0 < X := by linarith
  have trunc := min_sum_lower (fun j ↦ (relu (y j) ^ 2) ^ 2) (fun j ↦ sq_nonneg _) Xone
  have s2 : H * c₄ ≤ ∑ j, (relu (y j) ^ 2) ^ 2 := by simpa only [← pow_mul] using d.sum_fourth
  have s4 : ∑ j, ((relu (y j) ^ 2) ^ 2) ^ 2 ≤ H * E8 := by
    refine le_trans (Finset.sum_le_sum fun j _ ↦ ?_) d.sum_eighth
    simpa only [← pow_mul] using (relu_pow_le (y j)).2.2.2
  have share : H * c₄ / (2 * X) ≤ ∑ j, min ((relu (y j) ^ 2) ^ 2) 1 := by
    refine le_trans ?_ trunc
    have e8 : E8 ≤ X * c₄ / 2 := by rw [div_le_iff₀ hc] at Xbig; linarith
    have lowA : H * c₄ / X ≤ (∑ j, (relu (y j) ^ 2) ^ 2) / X :=
      div_le_div_of_nonneg_right s2 Xp.le
    have upB : (∑ j, ((relu (y j) ^ 2) ^ 2) ^ 2) / X ^ 2 ≤ H * E8 / X ^ 2 :=
        div_le_div_of_nonneg_right s4 (sq_nonneg X)
    have mid : H * E8 / X ^ 2 ≤ H * c₄ / (2 * X) := by
      calc H * E8 / X ^ 2 ≤ H * (X * c₄ / 2) / X ^ 2 :=
            div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left e8 Hp.le) (sq_nonneg X)
        _ = H * c₄ / (2 * X) := by field_simp
    have half : H * c₄ / X - H * c₄ / (2 * X) = H * c₄ / (2 * X) := by field_simp; ring
    linarith
  have total : lbMean r v ε m₀ c₄ E8 * η ^ 3 / depthRatio r s = K₁ * (H * c₄ / (2 * X)) := by
    have id := mean_total B N D t₀ a c₄ ε X η bp.ne' np.ne' dp.ne' Xp.ne'
    simp only [K₁, lbMean]
    rw [scE, HN]
    exact id
  rw [total]
  calc K₁ * (H * c₄ / (2 * X)) ≤ K₁ * ∑ j, min ((relu (y j) ^ 2) ^ 2) 1 :=
      mul_le_mul_of_nonneg_left share K1n
    _ = ∑ j, K₁ * min ((relu (y j) ^ 2) ^ 2) 1 := Finset.mul_sum _ _ _
    _ ≤ _ := Finset.sum_le_sum fun j _ ↦ per j

/-- For a rate at most one, the movement cap is uniformly bounded, and its square
retains the quadratic dependence on the rate. -/
private theorem moveCap_bounds {M B η : ℝ} (hn : 0 ≤ M) (bp : 0 < B) (small : η ≤ 1)
    (cap : M ≤ η * (1 + B)) : M ≤ 1 + B ∧ M ^ 2 ≤ η ^ 2 * (1 + B) ^ 2 :=
  ⟨cap.trans (mul_le_of_le_one_left (by positivity) small),
    by simpa only [mul_pow] using pow_le_pow_left₀ hn cap 2⟩

/-- The summed variances of the negative dot product are at most `η⁴ sc² H lbVar`: the second
condition of `WeightData`. Each hidden unit contributes at most `η⁴ sc²` times a constant plus
a multiple of `y j ^ 8`. -/
theorem stats_var (r : Recipe) (v : ℝ≥0) (w : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) {η ε m₀ U₀ c₄ E8 : ℝ} (hr : 0 < η) (small : η ≤ 1)
    (he : 0 < ε) (hm : 0 < m₀) (d : DrawStats r w sl u target l m₀ U₀ c₄ E8) :
    let y := unitY r w sl u l
    let T := unitT r w sl u target l η ε
    let M := moveCap η (widthRatio r s) (unitZ r w sl u l)
    let vZ := signalVar r v w sl u target l
    ∑ j, (2 * (M ^ 2) ^ 2 * vZ + 2 * (2 * T j * relu (y j) * M + T j * M ^ 2) ^ 2) ≤
      η ^ 4 * rawScale r s ^ 2 * (Fintype.card (Hidden s) : ℝ) * lbVar r v U₀ E8 := by
  intro y T M vZ
  have ub := unit_stat_bounds r v w sl u target l hr he hm d.toStepStats
  let H := (Fintype.card (Hidden s) : ℝ)
  let sc := rawScale r s
  let B := (r.baseWidth : ℝ)
  have bp : 0 < B := by positivity
  have scp : 0 < sc := rawScale_pos r s
  have vn : 0 ≤ (v : ℝ) := v.coe_nonneg
  have U0n : 0 ≤ U₀ := le_trans (by positivity) d.second
  have ry (j) : 0 ≤ relu (y j) := le_max_right _ _
  have Tn (j) : 0 ≤ T j := unitT_nonneg r w sl u target l hr.le he j
  have Mn : 0 ≤ M := moveCap_nonneg hr.le (widthRatio_pos r s) _
  obtain ⟨M2, Msq⟩ := moveCap_bounds Mn bp small ub.cap
  change _ ≤ η ^ 4 * sc ^ 2 * H * lbVar r v U₀ E8
  have per (j) : 2 * (M ^ 2) ^ 2 * vZ + 2 * (2 * T j * relu (y j) * M + T j * M ^ 2) ^ 2 ≤
      η ^ 4 * sc ^ 2 * (2 * (1 + B) ^ 4 * v * U₀ / B + 2 * U₀ * (1 + B) ^ 2 *
          (8 * (1 + y j ^ 8) + 2 * (1 + B) ^ 2)) := by
    have first : 2 * (M ^ 2) ^ 2 * vZ ≤ η ^ 4 * sc ^ 2 * (2 * (1 + B) ^ 4 * v * U₀ / B) := by
      have m4 : (M ^ 2) ^ 2 ≤ (η ^ 2 * (1 + B) ^ 2) ^ 2 := pow_le_pow_left₀ (sq_nonneg M) Msq 2
      calc 2 * (M ^ 2) ^ 2 * vZ ≤ 2 * (η ^ 2 * (1 + B) ^ 2) ^ 2 * (v * U₀ / B * sc ^ 2) :=
            mul_le_mul (mul_le_mul_of_nonneg_left m4 (by norm_num)) ub.var_le
              ((by positivity : 0 ≤ (v : ℝ) * m₀ ^ 2 / B * sc ^ 2).trans ub.le_var)
              (by positivity)
        _ = _ := by field_simp
    have inner : 2 * T j * relu (y j) * M + T j * M ^ 2 ≤
        (η * Real.sqrt U₀ * sc) * (η * (1 + B)) * (2 * relu (y j) + (1 + B)) := by
      calc 2 * T j * relu (y j) * M + T j * M ^ 2 = T j * M * (2 * relu (y j) + M) := by ring
        _ ≤ (η * Real.sqrt U₀ * sc) * (η * (1 + B)) * (2 * relu (y j) + (1 + B)) :=
          mul_le_mul (mul_le_mul (ub.step_le j) ub.cap Mn (by positivity)) (add_le_add_right M2 _)
            (by have := ry j; positivity) (by positivity)
    have innern : 0 ≤ 2 * T j * relu (y j) * M + T j * M ^ 2 := by
      have := Tn j
      have := ry j
      positivity
    have sq2 := pow_le_pow_left₀ innern inner 2
    have r2 := (relu_pow_le (y j)).1
    have su : Real.sqrt U₀ ^ 2 = U₀ := Real.sq_sqrt U0n
    have cross : 2 * (2 * T j * relu (y j) * M + T j * M ^ 2) ^ 2 ≤
        η ^ 4 * sc ^ 2 * (2 * U₀ * (1 + B) ^ 2 * (8 * (1 + y j ^ 8) + 2 * (1 + B) ^ 2)) := by
      refine (mul_le_mul_of_nonneg_left sq2 (by norm_num)).trans ?_
      have expand :
          2 * ((η * Real.sqrt U₀ * sc) * (η * (1 + B)) * (2 * relu (y j) + (1 + B))) ^ 2 =
            η ^ 4 * sc ^ 2 * (2 * U₀ * (1 + B) ^ 2 * (2 * relu (y j) + (1 + B)) ^ 2) := by
        linear_combination (2 * η ^ 4 * sc ^ 2 * (1 + B) ^ 2 * (2 * relu (y j) + (1 + B)) ^ 2) * su
      rw [expand]
      have key : (2 * relu (y j) + (1 + B)) ^ 2 ≤ 8 * (1 + y j ^ 8) + 2 * (1 + B) ^ 2 :=
          two_sq_bound _ _ _ r2
      have c1 : 0 ≤ 2 * U₀ * (1 + B) ^ 2 := by positivity
      have c2 : 0 ≤ η ^ 4 * sc ^ 2 := by positivity
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left key c1) c2
    calc _ ≤ η ^ 4 * sc ^ 2 * (2 * (1 + B) ^ 4 * v * U₀ / B) + η ^ 4 * sc ^ 2 *
        (2 * U₀ * (1 + B) ^ 2 * (8 * (1 + y j ^ 8) + 2 * (1 + B) ^ 2)) :=
          add_le_add first cross
      _ = _ := by ring
  refine (Finset.sum_le_sum fun j _ ↦ per j).trans ?_
  rw [← Finset.mul_sum]
  have inner : ∑ j, (2 * (1 + B) ^ 4 * v * U₀ / B + 2 * U₀ * (1 + B) ^ 2 *
      (8 * (1 + y j ^ 8) + 2 * (1 + B) ^ 2)) ≤ H * lbVar r v U₀ E8 := by
    have split : ∑ j, (2 * (1 + B) ^ 4 * v * U₀ / B + 2 * U₀ * (1 + B) ^ 2 *
        (8 * (1 + y j ^ 8) + 2 * (1 + B) ^ 2)) =
        H * (2 * (1 + B) ^ 4 * v * U₀ / B) + 2 * U₀ * (1 + B) ^ 2 * (8 * ∑ j, (1 + y j ^ 8)) +
          H * (2 * U₀ * (1 + B) ^ 2 * (2 * (1 + B) ^ 2)) := by
      simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_add,
          Finset.mul_sum]
      ring
    rw [split]
    have : 2 * U₀ * (1 + B) ^ 2 * (8 * ∑ j, (1 + y j ^ 8)) ≤ 2 * U₀ * (1 + B) ^ 2 *
        (8 * (H * (1 + E8))) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left d.sum_one_eighth (by norm_num))
        (by positivity)
    simp only [lbVar]; linarith
  calc η ^ 4 * sc ^ 2 * ∑ j, (2 * (1 + B) ^ 4 * v * U₀ / B + 2 * U₀ * (1 + B) ^ 2 *
      (8 * (1 + y j ^ 8) + 2 * (1 + B) ^ 2)) ≤
        η ^ 4 * sc ^ 2 * (H * lbVar r v U₀ E8) := mul_le_mul_of_nonneg_left inner (by positivity)
    _ = _ := by ring

/-- The Lipschitz sum of the negative dot product is at most `η² H lbLip`: the third condition of
`WeightData`. Each hidden unit contributes at most `η²` times a constant times `1 + y j ^ 8`. -/
theorem stats_lip (r : Recipe) (v : ℝ≥0) (w : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) {η ε m₀ U₀ c₄ E8 : ℝ} (hr : 0 < η) (small : η ≤ 1)
    (he : 0 < ε) (hm : 0 < m₀) (d : DrawStats r w sl u target l m₀ U₀ c₄ E8) :
    let y := unitY r w sl u l
    let T := unitT r w sl u target l η ε
    let e := rawEps r s ε
    let M := moveCap η (widthRatio r s) (unitZ r w sl u l)
    let S := moveSlope η (widthRatio r s) e (unitZ r w sl u l)
    ∑ j, relu (y j) ^ 2 * (5 * M ^ 2 + 2 * T j * relu (y j) * (S * (2 * relu (y j))) +
        2 * M * T j * (S * (2 * relu (y j)))) ≤
      η ^ 2 * (Fintype.card (Hidden s) : ℝ) * lbLip r ε U₀ E8 := by
  intro y T e M S
  have ub := unit_stat_bounds r v w sl u target l hr he hm d.toStepStats
  let H := (Fintype.card (Hidden s) : ℝ)
  let sc := rawScale r s
  let B := (r.baseWidth : ℝ)
  let q₁ := Real.sqrt U₀ * (1 + B) / ε
  have bp : 0 < B := by positivity
  have scp : 0 < sc := rawScale_pos r s
  have ep : 0 < e := rawEps_pos r s he
  have eE : e = ε * sc := rawEps_eq r s ε
  have wp := widthRatio_pos r s
  have ry (j) : 0 ≤ relu (y j) := le_max_right _ _
  have Tn (j) : 0 ≤ T j := unitT_nonneg r w sl u target l hr.le he j
  have Mn : 0 ≤ M := moveCap_nonneg hr.le wp _
  have Sn : 0 ≤ S := moveSlope_nonneg hr.le wp ep _
  obtain ⟨M2, Msq⟩ := moveCap_bounds Mn bp small ub.cap
  have TS (j) : T j * S ≤ η ^ 2 * q₁ := by
    calc T j * S ≤ (η * Real.sqrt U₀ * sc) * (η * (1 + B) / e) :=
        mul_le_mul (ub.step_le j) ub.slope Sn (by positivity)
      _ = η ^ 2 * q₁ := by
        rw [eE]
        simp only [q₁]
        field_simp
  have q1n : 0 ≤ q₁ := by positivity
  change _ ≤ η ^ 2 * H * lbLip r ε U₀ E8
  have per (j) : relu (y j) ^ 2 * (5 * M ^ 2 + 2 * T j * relu (y j) * (S * (2 * relu (y j))) +
      2 * M * T j * (S * (2 * relu (y j)))) ≤
      η ^ 2 * (5 * (1 + B) ^ 2 + 4 * q₁ * (2 + B)) * (1 + y j ^ 8) := by
    obtain ⟨r2, r3, r4, -⟩ := relu_pow_le (y j)
    have ts := TS j
    have rj := ry j
    have tsn : 0 ≤ T j * S := mul_nonneg (Tn j) Sn
    have eq : relu (y j) ^ 2 * (5 * M ^ 2 + 2 * T j * relu (y j) * (S * (2 * relu (y j))) +
        2 * M * T j * (S * (2 * relu (y j)))) =
        5 * M ^ 2 * relu (y j) ^ 2 + 4 * (T j * S) * relu (y j) ^ 4 + 4 * M * (T j * S) *
            relu (y j) ^ 3 := by ring
    rw [eq]
    have a1 : 5 * M ^ 2 * relu (y j) ^ 2 ≤ 5 * (η ^ 2 * (1 + B) ^ 2) * (1 + y j ^ 8) :=
      mul_le_mul (mul_le_mul_of_nonneg_left Msq (by norm_num)) r2 (sq_nonneg _) (by positivity)
    have a2 : 4 * (T j * S) * relu (y j) ^ 4 ≤ 4 * (η ^ 2 * q₁) * (1 + y j ^ 8) :=
      mul_le_mul (mul_le_mul_of_nonneg_left ts (by norm_num)) r4 (by positivity) (by positivity)
    have a3 : 4 * M * (T j * S) * relu (y j) ^ 3 ≤ 4 * (1 + B) * (η ^ 2 * q₁) * (1 + y j ^ 8) :=
      mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left M2 (by norm_num)) ts tsn (by positivity))
        r3 (by positivity) (by positivity)
    linarith
  refine (Finset.sum_le_sum fun j _ ↦ per j).trans ?_
  rw [← Finset.mul_sum]
  calc η ^ 2 * (5 * (1 + B) ^ 2 + 4 * q₁ * (2 + B)) * ∑ j, (1 + y j ^ 8) ≤
      η ^ 2 * (5 * (1 + B) ^ 2 + 4 * q₁ * (2 + B)) * (H * (1 + E8)) :=
        mul_le_mul_of_nonneg_left d.sum_one_eighth (by positivity)
    _ = _ := by simp only [lbLip, q₁]; ring

/-- From the statistics of one draw to the event `WeightData`, with explicit
parameters. `m₀` and `U₀` bound the gradient mass and second moment, `c₄` and
`E8` the fourth and eighth moments of the hidden preactivations. -/
theorem weight_data_of_stats (r : Recipe) (v : ℝ≥0) (w : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) {η ε m₀ U₀ c₄ E8 : ℝ} (hr : 0 < η) (small : η ≤ 1)
    (he : 0 < ε) (hm : 0 < m₀) (hc : 0 < c₄) (hE : 0 ≤ E8)
    (d : DrawStats r w sl u target l m₀ U₀ c₄ E8) :
    let H := (Fintype.card (Hidden s) : ℝ)
    let sc := rawScale r s
    let m := lbMean r v ε m₀ c₄ E8 * η ^ 3 / depthRatio r s
    let L := η ^ 2 * H * lbLip r ε U₀ E8
    let τ := m / (4 * L)
    (|∑ j, relu (unitY r w sl u l j) ^ 2 * unitK r w sl u target l j| ≤ τ / 2 * (H * c₄)) →
      WeightData r v w sl u target l η ε m (η ^ 4 * sc ^ 2 * H * lbVar r v U₀ E8) L τ (H * c₄)
          (v * U₀ / r.baseWidth * sc ^ 2) := by
  intro H sc m L τ beta
  have τn : 0 ≤ τ := by
    have h1 : 0 ≤ lbMean r v ε m₀ c₄ E8 := by have := v.coe_nonneg; unfold lbMean; positivity
    have h2 : 0 ≤ lbLip r ε U₀ E8 := by unfold lbLip; positivity
    have dp : 0 < depthRatio r s := depthRatio_pos r s
    simp only [τ, m, L]; positivity
  have fourth : H * c₄ ≤ ∑ j, (relu (unitY r w sl u l j) ^ 2) ^ 2 := by
    simpa only [← pow_mul] using d.sum_fourth
  simp only [WeightData]
  refine ⟨stats_mean r v w sl u target l hr he hm hc d,
      stats_var r v w sl u target l hr small he hm d,
    stats_lip r v w sl u target l hr small he hm d, ?_, ?_,
    (unit_stat_bounds r v w sl u target l hr he hm d.toStepStats).var_le⟩
  · exact beta.trans (mul_le_mul_of_nonneg_left fourth (by positivity))
  · exact fourth

end JaxHPLean.Transformer.BranchSignal
