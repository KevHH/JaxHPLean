/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.GaussianObservation
public import JaxHPLean.CompleteP.MLP.MLPInitialization
public import JaxHPLean.CompleteP.Probability.GaussianGateTransfer

/-! Concentration of the fourth moment left after two Gaussian observations.
The independent product concentrates across rows. Removing its component
in a fixed backward direction costs one scalar Gaussian fourth moment. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory GaussianMatrix
open scoped NNReal
variable {κ ι : Type*} [Fintype κ] [Nonempty κ] [Fintype ι] [Nonempty ι]

/-- Simultaneous homogeneous second- and fourth-moment bounds on an iid
Gaussian probe. The constants also cover a zero-variance product. -/
theorem gaussian_relative_moments {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (u : ℝ≥0) (g : Ω → κ → ℝ) (law : HasLaw g (Measure.pi fun _ ↦ gaussianReal 0 u) μ) :
    let F := 1 + eighthCap 1
    μ.real {ω | F * (u : ℝ) < meanSquare (g ω) ∨ F * (u : ℝ) ^ 2 < average (fun j ↦ g ω j ^ 4)} ≤
        eighthVariance / Fintype.card κ := by
  intro F
  let γ := Measure.pi fun _ : κ ↦ gaussianReal 0 1
  let fail := fun (z : κ → ℝ) ↦ F * (u : ℝ) < meanSquare z ∨ F * (u : ℝ) ^ 2 <
      average (fun j ↦ z j ^ 4)
  have mf : MeasurableSet {z | fail z} := by
    have m2 : MeasurableSet {z : κ → ℝ | F * (u : ℝ) < meanSquare z} :=
        measurableSet_lt measurable_const (by unfold meanSquare average; fun_prop)
    have m4 : MeasurableSet {z : κ → ℝ | F * (u : ℝ) ^ 2 < average (fun i ↦ z i ^ 4)} :=
        measurableSet_lt measurable_const (by unfold average; fun_prop)
    exact m2.union m4
  apply ((law.measureReal_eq (p := fail) mf).trans
      ((gaussianVector_scale (ι := κ) u).hasLaw.measureReal_eq (p := fail) mf).symm).le.trans
  have old :=
      empirical_eighth γ id 1 (MeasurePreserving.id γ).hasLaw (show ((1 : ℝ≥0) : ℝ) ≤ 1 by norm_num)
  apply (measureReal_mono _ (measure_ne_top _ _)).trans old
  intro z hit; by_contra good
  have cap : average (fun j ↦ z j ^ 8) ≤ eighthCap 1 := le_of_not_gt good
  have k2 (i) : z i ^ 2 ≤ 1 + z i ^ 8 :=
      by nlinarith only [sq_nonneg (z i ^ 2 - 1), sq_nonneg (z i ^ 4 - 1), sq_nonneg (z i ^ 4)]
  have k4 (i) : z i ^ 4 ≤ 1 + z i ^ 8 := by nlinarith only [sq_nonneg (z i ^ 4 - 1 / 2)]
  have lift (v : κ → ℝ) (h : ∀ i, v i ≤ 1 + z i ^ 8) : average v ≤ F := by
    have d := div_le_div_of_nonneg_right (Finset.sum_le_sum (s := Finset.univ) (fun i _ ↦ h i))
        (Nat.cast_nonneg (α := ℝ) (Fintype.card κ))
    have hcard : (Fintype.card κ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one,
        add_div, div_self hcard] at d
    exact d.trans (add_le_add_right cap 1)
  change F * (u : ℝ) < meanSquare (fun i ↦ Real.sqrt u * z i) ∨ F * (u : ℝ) ^ 2 <
      average (fun i ↦ (Real.sqrt u * z i) ^ 4) at hit
  have four : Real.sqrt (u : ℝ) ^ 4 = (u : ℝ) ^ 2 :=
      by rw [show 4 = 2 * 2 by decide, pow_mul, Real.sq_sqrt u.coe_nonneg]
  simp only [meanSquare, average, mul_pow, Real.sq_sqrt u.coe_nonneg, four,
      ← Finset.mul_sum, mul_div_assoc] at hit
  rcases hit with e|e
  · exact (not_lt_of_ge ((mul_le_mul_of_nonneg_left (lift _ k2) u.coe_nonneg).trans_eq
      (mul_comm ..))) e
  · exact (not_lt_of_ge ((mul_le_mul_of_nonneg_left (lift _ k4) (sq_nonneg _)).trans_eq
      (mul_comm ..))) e

/-- For an iid `N(0, u)` vector `g` and a fixed vector `q`, the fourth moment of `q` times the
projection coefficient of `g` on `q` exceeds one with probability at most `3 u² / n`. -/
private theorem observed_projection_tail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (u : ℝ≥0) (g : Ω → κ → ℝ) (q : κ → ℝ)
    (law : HasLaw g (Measure.pi fun _ ↦ gaussianReal 0 u) μ) :
    μ.real {ω | 1 < average (fun j ↦ (q j * projectionCoefficient q (g ω)) ^ 4)} ≤
        3 * (u : ℝ) ^ 2 / Fintype.card κ := by
  let S := ∑ j, q j ^ 2
  let D := fun ω ↦ ∑ j, q j * g ω j
  let H := (Fintype.card κ : ℝ)
  have hp : 0 < H := Nat.cast_pos.mpr Fintype.card_pos
  have sn : 0 ≤ S := Finset.sum_nonneg fun j _ ↦ sq_nonneg _
  have coeff (ω) : projectionCoefficient q (g ω) = D ω / S := by
    change (∑ j, q j * g ω j) / (∑ j, q j * q j) = D ω / S
    simp only [S, D, sq]
  by_cases zero : S = 0
  · have empty :
        {ω | 1 < average (fun j ↦ (q j * projectionCoefficient q (g ω)) ^ 4)} = ∅ := by
      ext ω; simp [coeff, zero, average]
    rw [empty, measureReal_empty]; positivity
  have sp := lt_of_le_of_ne sn (Ne.symm zero)
  have sum4 : ∑ j, q j ^ 4 ≤ S ^ 2 := by
    have le (j) := Finset.single_le_sum (f := fun j ↦ q j ^ 2) (fun j _ ↦ sq_nonneg _)
        (Finset.mem_univ j)
    have h := Finset.sum_le_sum (s := Finset.univ)
        (fun j _ ↦ mul_le_mul_of_nonneg_right (le j) (sq_nonneg (q j)))
    simpa only [← sq, ← pow_mul, ← Finset.mul_sum, S] using! h
  have dl : HasLaw D (gaussianReal 0 (u * S.toNNReal)) μ := (row_law u q).comp law
  have int : Integrable (fun z : ℝ ↦ z ^ 4) (gaussianReal 0 (u * S.toNNReal)) := by
    simpa only [Real.norm_eq_abs, Even.pow_abs (by decide : Even 4)] using!
      (memLp_id_gaussianReal (μ := 0) (v := u * S.toNNReal) 4).integrable_norm_pow' (p := 4)
  have mom := mean_comp dl (f := fun z : ℝ ↦ z ^ 4) ⟨int, gaussian_fourth_moment _⟩
  let F := fun ω ↦ D ω ^ 4
  have bound := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := F)
      (.of_forall (fun _ ↦ by dsimp [F]; positivity)) mom.1 (H * S ^ 2)
  change _ ≤ ∫ ω, ((fun z : ℝ ↦ z ^ 4) ∘ D) ω ∂μ at bound
  rw [mom.2, NNReal.coe_mul, Real.coe_toNNReal _ sn] at bound
  apply (measureReal_mono (s₂ := {ω | H * S ^ 2 ≤ F ω}) _ (measure_ne_top _ _)).trans
  · apply ((le_div_iff₀' (mul_pos hp (sq_pos_of_pos sp))).mpr bound).trans_eq
    field_simp; ring
  intro ω hit
  change 1 < (∑ j, (q j * projectionCoefficient q (g ω)) ^ 4) / H at hit
  simp only [coeff, mul_pow, ← Finset.sum_mul] at hit
  have tail := ((lt_div_iff₀ hp).mp hit).trans_le (mul_le_mul_of_nonneg_right sum4 (by positivity))
  change H * S ^ 2 ≤ D ω ^ 4
  have fact : S ^ 2 * (D ω / S) ^ 4 = D ω ^ 4 / S ^ 2 := by field_simp
  rw [fact, one_mul] at tail
  exact ((lt_div_iff₀ (sq_pos_of_pos sp)).mp tail).le

/-- At fixed observations and test input, the empirical fourth power of
the fresh residual has a fixed cap with failure O(1 / number of rows).
The input and backward direction may depend on both retained draws. -/
theorem refreshObserved_fourth_tail (v : ℝ≥0) (x d : ι → ℝ) (Q : (κ → ℝ) → κ → ℝ)
    (a b : κ × ι → ℝ) {V : ℝ} (budget : (v : ℝ) * ∑ i, d i ^ 2 ≤ V) :
    let μ := iidEntries κ ι v
    let action := fun c j ↦ ∑ i, d i * refreshObserved x Q a b c (j, i)
    μ.real {c | 8 * (2 + eighthCap V) < average (fun j ↦ (action c j - action 0 j) ^ 4)} ≤
      (eighthVariance + 3 * V ^ 2) / Fintype.card κ := by
  intro μ action
  let h := orthogonalPart x d
  let g := fun (c : κ × ι → ℝ) j ↦ ∑ i, h i * c (j, i)
  let q := Q (fun j ↦ ∑ i, x i * a (j, i))
  let u := v * (∑ i, h i ^ 2).toNNReal
  have gu : HasLaw g (Measure.pi fun _ : κ ↦ gaussianReal 0 u) μ :=
    probe_law μ id v (MeasurePreserving.id μ).hasLaw h
  have ub : (u : ℝ) ≤ V := by
    have ue : (u : ℝ) = (v : ℝ) * ∑ i, h i ^ 2 := by
      simp [u, Real.coe_toNNReal _ (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _)]
    rw [ue]
    exact (mul_le_mul_of_nonneg_left (orthogonalPart_sum_sq_le x d) v.coe_nonneg).trans budget
  let pg := fun c j ↦ q j * projectionCoefficient q (g c)
  let A := {c | eighthCap V < average (fun j ↦ (g c j) ^ 8)}
  let B := {c | 1 < average (fun j ↦ (pg c j) ^ 4)}
  apply (measureReal_mono (s₂ := A ∪ B) _ (measure_ne_top _ _)).trans
      ((measureReal_union_le _ _).trans _)
  swap
  · rw [add_div]
    exact add_le_add (empirical_eighth μ g u gu ub) ((observed_projection_tail μ u g q gu).trans
      (div_le_div_of_nonneg_right
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ u.coe_nonneg ub 2) (by norm_num))
        (by positivity)))
  intro c fail
  by_contra outside
  have e : average (fun j ↦ (g c j) ^ 8) ≤ eighthCap V := le_of_not_gt fun hit ↦
      outside (Or.inl hit)
  have p : average (fun j ↦ (pg c j) ^ 4) ≤ 1 := le_of_not_gt fun hit ↦ outside (Or.inr hit)
  let H := (Fintype.card κ : ℝ)
  have hp : 0 < H := Nat.cast_pos.mpr Fintype.card_pos
  have point (j) : (action c j - action 0 j) ^ 4 ≤ 8 * ((1 + (g c j) ^ 8) + (pg c j) ^ 4) := by
    have eq : action c j - action 0 j = g c j - pg c j := refreshObserved_noise x d Q a b c j
    rw [eq, sub_eq_add_neg]
    have h4 := (show Even 4 by decide).add_pow_le (a := g c j) (b := -pg c j)
    norm_num at h4
    nlinarith only [h4, sq_nonneg ((g c j) ^ 4 - 1 / 2)]
  have sum := Finset.sum_le_sum (s := Finset.univ) (fun j _ ↦ point j)
  simp only [← Finset.mul_sum, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul, mul_one] at sum
  exact (not_lt_of_ge ((div_le_iff₀ hp).mpr (sum.trans (by
    have he := (div_le_iff₀ hp).mp e; have hb := (div_le_iff₀ hp).mp p
    dsimp only [H] at * ; linarith only [he, hb])))) fail

end JaxHPLean.Transformer.BranchSignal
