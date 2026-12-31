/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.MuP.LinearNetwork.BoundedSteps
public import JaxHPLean.Foundations.Events

/-! A residual factor is unique if the initial residual stays away from zero with probability
at least one half. For bounded steps, this holds when the target is nonzero or when the input
is nonzero and the initial output has exponent zero. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Desiderata
open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

open FC MuP RungeKutta

/-- At a nonzero sample, at least half the draws stay away from zero initial residual. -/
private theorem nt_initial_small (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (hd : d ≠ (0, 0)) :
    ∃ c > (0 : ℝ), ∀ᶠ n in atTop, (drawLaw n).real
      {z | |(spec .neuralTangent).output T η d 0 d.1 z - d.2| < c} ≤ 1 / 2 := by
  have initial {n : ℕ} (hn : n ≠ 0) (z : Net n) :
      (spec .neuralTangent).output T η d 0 d.1 z = d.1 * (√n * (gram z).2.2) := by
    have start : stats (ntp η n) (init (ntp η n) z) =
        ((gram z).1, (gram z).2.1, √n * (gram z).2.2) := ntp_stats η (fun _ ↦ d) 0 z hn
    rw [ScalarSpec.output, scalar_eval _ η, ScalarSpec.weights, ScalarSpec.rkTrain,
      param_nt, out_eq, start]
  by_cases hx : d.1 = 0
  · have hy : d.2 ≠ 0 := fun h ↦ hd (Prod.ext hx h)
    refine ⟨|d.2|, abs_pos.mpr hy, ?_⟩
    filter_upwards [eventually_ne_atTop 0] with n hn
    simp only [initial hn]
    simp [hx]
  refine ⟨|d.1| * (1 / 8), by positivity, ?_⟩
  have rare := (tendsto_const_div_nat 2 (1 / 2)).eventually
    (gt_mem_nhds (by norm_num : (0 : ℝ) < 1 / 4))
  filter_upwards [eventually_ne_atTop 0, rare] with n hn hrare
  have tail := (gram_tail hn (δ := 1 / 2) (by norm_num)).1
  have small := cross_small hn (d.2 / d.1) (κ := 1 / 8) (by norm_num)
  refine le_trans (measureReal_mono ?_) ((measureReal_union_le _ _).trans
    ((add_le_add tail small).trans (by linarith)))
  intro z hz
  simp only [mem_union, mem_ofPred_eq, initial hn] at hz ⊢
  by_cases h : 1 / 2 ≤ |(gram z).1 - 1|
  · exact Or.inl h
  have e : d.1 * (√n * (gram z).2.2) - d.2 =
      d.1 * (√n * (gram z).2.2 - d.2 / d.1) := by field_simp
  rw [e, abs_mul] at hz
  exact Or.inr ⟨lt_of_mul_lt_mul_left hz (abs_nonneg _), by
    have := abs_lt.mp (not_le.mp h)
    linarith⟩

/-- For bounded steps the initial residual stays away from zero on at least half the draws
if the target is nonzero or a nonzero input sees an output of exponent zero. -/
private theorem bounded_initial_small {s : ScalarSpec} (hs : s.boundedSteps = true)
    (T : Tableau) (η : ℝ) (d : ℝ × ℝ) (hd : d.2 ≠ 0 ∨ s.outputExponent = 0 ∧ d.1 ≠ 0) :
    ∃ c > (0 : ℝ), ∀ᶠ n in atTop, (drawLaw n).real
      {z | |s.output T η d 0 d.1 z - d.2| < c} ≤ 1 / 2 := by
  have he : s.outputExponent ≤ 0 := of_decide_eq_true (Bool.and_eq_true_iff.mp hs).2
  rcases he.eq_or_lt with he | he
  · have ne : d ≠ (0, 0) := by
      rintro rfl
      simp at hd
    obtain ⟨c, hc, small⟩ := nt_initial_small T η d ne
    refine ⟨c, hc, ?_⟩
    filter_upwards [eventually_ne_atTop 0, small] with n hn h
    simpa only [initial_output_eq_nt he T η d hn] using h
  have hy := hd.resolve_right fun h ↦ he.ne h.1
  have pos := half_pos (abs_pos.mpr hy)
  refine ⟨_, pos, ?_⟩
  have lim := bounded_output_deterministic hs he η T (fun _ ↦ d) 0 d.1 pos
  filter_upwards [lim.eventually (gt_mem_nhds (by norm_num : (0 : ℝ) < 1 / 2))] with n hn
  refine le_trans (measureReal_mono ?_) hn.le
  intro z hz
  simp only [mem_ofPred_eq, scalar_output, rkTrain, rkStatsTrain, mul_zero, sub_zero] at hz ⊢
  have tri := abs_sub_le d.2 (out (s.param η n) (init (s.param η n) z) d.1) 0
  rw [sub_zero, sub_zero, abs_sub_comm d.2] at tri
  linarith

/-- At bounded steps the first residual determines the factor if the target is nonzero
or the initial output on the sample has a nonvanishing random scale. -/
theorem bounded_factor_unique {s : ScalarSpec} (hs : s.boundedSteps = true)
    {T : Tableau} {η a b : ℝ} {d : ℝ × ℝ} (hd : d.2 ≠ 0 ∨ s.outputExponent = 0 ∧ d.1 ≠ 0)
    (ha : s.ResidualFactor T η d a) (hb : s.ResidualFactor T η d b) : a = b := by
  by_contra h
  obtain ⟨c, hc, small⟩ := bounded_initial_small hs T η d hd
  let δ := |a - b| * c / 2
  have hδ : 0 < δ := half_pos (mul_pos (abs_pos.mpr (sub_ne_zero.mpr h)) hc)
  have rare := ((ha 1 δ hδ).add (hb 1 δ hδ)).eventually
    (gt_mem_nhds (by norm_num : (0 : ℝ) + 0 < 1 / 2))
  obtain ⟨n, hs, hr⟩ := (small.and rare).exists
  refine not_cover hs (lt_of_le_of_lt (measureReal_union_le _ _) hr) fun z ↦ ?_
  let r := fun t ↦ s.output T η d t d.1 z - d.2
  simp only [mem_union, mem_ofPred_eq, pow_one]
  by_contra! miss
  have bound : |(a - b) * r 0| < δ + δ := by
    rw [show (a - b) * r 0 = (r 1 - b * r 0) - (r 1 - a * r 0) by ring]
    exact (abs_sub _ _).trans_lt (add_lt_add miss.2.2 miss.2.1)
  rw [abs_mul, show δ + δ = |a - b| * c by unfold δ; ring] at bound
  exact bound.not_ge (mul_le_mul_of_nonneg_left miss.1 (abs_nonneg _))

/-- Comparing two residual laws at step one determines the factor on a nonzero sample. -/
theorem nt_factor_unique {T : Tableau} {η a b : ℝ} {d : ℝ × ℝ} (hd : d ≠ (0, 0))
    (ha : (spec .neuralTangent).ResidualFactor T η d a)
    (hb : (spec .neuralTangent).ResidualFactor T η d b) : a = b := by
  refine bounded_factor_unique spec_nt_boundedSteps ?_ ha hb
  by_cases hy : d.2 = 0
  · exact Or.inr ⟨by decide, fun hx ↦ hd (Prod.ext hx hy)⟩
  · exact Or.inl hy

end JaxHPLean.Desiderata
