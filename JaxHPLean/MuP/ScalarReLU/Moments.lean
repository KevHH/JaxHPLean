/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.MuP.LinearNetwork.Limit
public import JaxHPLean.Foundations.Averages
public import JaxHPLean.Foundations.Gaussian

/-! Initialization observables needed for a ReLU SGD step. Independence is used
only at initialization; no trained-weight independence assumption is made. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.FC.ReLU
open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

/-- The derivative of ReLU away from zero: 1 at a positive point, 0 elsewhere. -/
def gate (x : ℝ) : ℝ := if 0 < x then 1 else 0

theorem gate_measurable : Measurable gate := by
  unfold gate
  exact measurable_const.piecewise measurableSet_Ioi measurable_const

theorem gate_memLp : MemLp gate 2 (gaussianReal 0 1) := by
  apply MemLp.of_bound gate_measurable.aestronglyMeasurable 1
  exact Eventually.of_forall fun x ↦ by by_cases h : 0 < x <;> simp [gate, h]

theorem gate_mean : ∫ x, gate x ∂gaussianReal 0 1 = 1 / 2 := by
  have : NullSingletonClass (gaussianReal (0 : ℝ) 1) :=
      nullSingletonClass_gaussianReal (by norm_num)
  have pos := gate_memLp.integrable (by norm_num)
  have neg := gaussian_neg_integrable pos
  have same := gaussian_neg_integral 1 gate
  have total : (∫ x, gate x ∂gaussianReal 0 1) +
      (∫ x, gate (-x) ∂gaussianReal 0 1) = 1 := by
    rw [← integral_add pos neg]
    calc
      (∫ x, gate x + gate (-x) ∂gaussianReal 0 1) = ∫ _ : ℝ, (1 : ℝ) ∂gaussianReal 0 1 := by
        apply integral_congr_ae
        filter_upwards [(gaussianReal (0 : ℝ) 1).ae_ne 0] with x hx
        rcases lt_or_gt_of_ne hx with h | h
        · simp [gate, not_lt.mpr h.le, neg_pos.mpr h]
        · simp [gate, h, not_lt.mpr (neg_nonpos.mpr h.le)]
      _ = 1 := by simp
  rw [same] at total
  linarith

/-- For one unit's draw `z = (u, v)`, the product `relu u * v`; its average over the units is the
initial output (`out_init`). -/
def cross (z : ℝ × ℝ) : ℝ := JaxHPLean.relu z.1 * z.2
/-- For one unit's draw `z = (u, v)`, the product `gate u * v ^ 2`; its average over the units
sets the movement of the preactivations at the first step (`movement_init`). -/
def gatedSquare (z : ℝ × ℝ) : ℝ := gate z.1 * z.2 ^ 2

theorem cross_memLp : MemLp cross 2 MuP.unitLaw := by
  apply (memLp_two_iff_integrable_sq (by unfold cross JaxHPLean.relu; fun_prop)).2
  have h := (integrable_relu_sq (MuP.sq_memLp.integrable (by norm_num))).mul_prod
    (MuP.sq_memLp.integrable (by norm_num))
  simpa [cross, mul_pow] using h

theorem cross_mean : ∫ z, cross z ∂MuP.unitLaw = 0 := by
  change (∫ z : ℝ × ℝ, JaxHPLean.relu z.1 * z.2 ∂MuP.unitLaw) = 0
  rw [integral_prod_mul (fun x : ℝ ↦ JaxHPLean.relu x) (fun y : ℝ ↦ y)]
  simp [integral_id_gaussianReal]

theorem gatedSquare_memLp : MemLp gatedSquare 2 MuP.unitLaw := by
  have gm : Measurable gatedSquare :=
    (gate_measurable.comp measurable_fst).mul (measurable_snd.pow_const 2)
  apply (memLp_two_iff_integrable_sq gm.aestronglyMeasurable).2
  have g2 := (memLp_two_iff_integrable_sq gate_measurable.aestronglyMeasurable).mp gate_memLp
  have w4 : Integrable (fun x : ℝ ↦ x ^ 4) (gaussianReal 0 1) := by
    simpa [← pow_mul, Real.norm_eq_abs, Even.pow_abs (by decide : Even 4)] using
      (memLp_id_gaussianReal (μ := 0) (v := 1) 4).integrable_norm_pow' (p := 4)
  simpa [gatedSquare, mul_pow, ← pow_mul] using g2.mul_prod w4

theorem gatedSquare_mean : ∫ z, gatedSquare z ∂MuP.unitLaw = 1 / 2 := by
  change (∫ z : ℝ × ℝ, gate z.1 * z.2 ^ 2 ∂MuP.unitLaw) = 1 / 2
  rw [integral_prod_mul gate (fun y : ℝ ↦ y ^ 2), gate_mean, MuP.sq_mean, mul_one]

/-- The average `(∑ i, φ (z i)) / n` of an observable of one unit over the `n` units of a draw. -/
def average (φ : ℝ × ℝ → ℝ) {n : Nat} (z : MuP.Net n) : ℝ :=
  (∑ i, φ (z i)) / n

/-- LLN for two observables, followed by a continuous map; proved directly with
Chebyshev and a union bound, even though the two observables may be dependent. -/
theorem pair_limit (φ ψ : ℝ × ℝ → ℝ) (hφ : MemLp φ 2 MuP.unitLaw)
    (hψ : MemLp ψ 2 MuP.unitLaw) (a b : ℝ)
    (ma : ∫ z, φ z ∂MuP.unitLaw = a) (mb : ∫ z, ψ z ∂MuP.unitLaw = b)
    (H : ℝ × ℝ → ℝ) (hH : ContinuousAt H (a, b)) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
      δ ≤ |H (average φ z, average ψ z) - H (a, b)|}) atTop (𝓝 0) := by
  obtain ⟨r, hr, close⟩ := Metric.continuousAt_iff.mp hH δ hδ
  let v := Var[φ; MuP.unitLaw] + Var[ψ; MuP.unitLaw]
  have bound : ∀ᶠ n : Nat in atTop,
      (MuP.drawLaw n).real {z | δ ≤ |H (average φ z, average ψ z) - H (a, b)|} ≤
        v / (n * r ^ 2) := by
    filter_upwards [eventually_ne_atTop 0] with n hn
    have ta := MuP.unit_tail φ hφ ma rfl hn hr
    have tb := MuP.unit_tail ψ hψ mb rfl hn hr
    have sub : {z : MuP.Net n | δ ≤ |H (average φ z, average ψ z) - H (a, b)|} ⊆
        {z | r ≤ |average φ z - a|} ∪ {z | r ≤ |average ψ z - b|} := by
      intro z hz
      by_contra miss
      simp only [mem_union, mem_ofPred_eq, not_or, not_le] at miss
      have near : dist (average φ z, average ψ z) (a, b) < r := by
        simpa [Prod.dist_eq, Real.dist_eq] using max_lt miss.1 miss.2
      have small := close near
      rw [Real.dist_eq] at small
      exact absurd hz (not_le.mpr small)
    calc
      _ ≤ (MuP.drawLaw n).real ({z | r ≤ |average φ z - a|} ∪
          {z | r ≤ |average ψ z - b|}) := measureReal_mono sub
      _ ≤ (MuP.drawLaw n).real {z | r ≤ |average φ z - a|} +
          (MuP.drawLaw n).real {z | r ≤ |average ψ z - b|} := measureReal_union_le _ _
      _ ≤ Var[φ; MuP.unitLaw] / (n * r ^ 2) + Var[ψ; MuP.unitLaw] / (n * r ^ 2) :=
        add_le_add ta tb
      _ = v / (n * r ^ 2) := by dsimp [v]; ring
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (MuP.tendsto_const_div_nat v r) (Eventually.of_forall fun _ ↦ measureReal_nonneg) bound

/-- The limit used for the first preactivation movement under muP. A separate
semantic theorem must identify this observable with the actual SGD update. -/
theorem first_update_observable (η y : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
      δ ≤ |η ^ 2 * (average cross z - y) ^ 2 * average gatedSquare z -
        η ^ 2 * y ^ 2 / 2|}) atTop (𝓝 0) := by
  let H : ℝ × ℝ → ℝ := fun p ↦ η ^ 2 * (p.1 - y) ^ 2 * p.2
  have hc : ContinuousAt H (0, 1 / 2) := by dsimp [H]; fun_prop
  have h := pair_limit cross gatedSquare cross_memLp gatedSquare_memLp 0 (1 / 2)
    cross_mean gatedSquare_mean H hc (δ := δ) hδ
  have atLimit : H (0, 1 / 2) = η ^ 2 * y ^ 2 / 2 := by dsimp [H]; ring
  rw [atLimit] at h
  exact h

end JaxHPLean.FC.ReLU
