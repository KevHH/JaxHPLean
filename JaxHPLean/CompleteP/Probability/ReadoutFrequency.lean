/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.BinaryHead
public import JaxHPLean.CompleteP.Model.InitializationLaw
public import JaxHPLean.Foundations.SampleMean

/-! Across channels, count the binary readout contrasts that land in a given
set. The estimate uses only the independent readout coordinates at initialization. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open MeasureTheory ProbabilityTheory
open scoped NNReal
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- The law `N(0, 2v)` of one readout contrast `classDifference θ i` at initialization: the
difference of two independent `N(0, v)` readout entries (`contrast_hasLaw`). -/
def contrastLaw (v : ℝ≥0) := gaussianReal 0 (2 * v)

instance (v : ℝ≥0) : IsProbabilityMeasure (contrastLaw v) := by unfold contrastLaw; infer_instance

theorem contrast_hasLaw (r : Recipe) (v : ℝ≥0) (i : Channel S) :
    HasLaw (fun θ ↦ classDifference θ i) (contrastLaw v) (standardLaw S r v) := by
  let addr := fun k : Fin 2 ↦ Parameter.readout (s := S) k i
  let c := fun k : Fin 2 ↦ if k = 0 then (1 : ℝ) else -1
  have law :=
      init_dot_law r v v addr (by intro a b eq; exact (Parameter.readout.inj eq).1)
        (fun _ ↦ by simp [addr, marginal, CompleteP.multiplier]) c
  have var : (∑ k, c k ^ 2) = 2 := by norm_num [c, Fin.sum_univ_two]
  rw [var] at law
  simpa [addr, c, classDifference, contrastLaw, Fin.sum_univ_two, sub_eq_add_neg,
      mul_comm] using! law

/-- Sampling error for any square-integrable observable of the independent
binary readout contrasts. The population variance is independent of shape. -/
theorem contrast_observable_mse (r : Recipe) (v : ℝ≥0) (f : ℝ → ℝ) (meas : Measurable f)
    (mf : MemLp f 2 (contrastLaw v)) :
    let p := ∫ z, f z ∂contrastLaw v
    HasMean (standardLaw S r v) (fun θ ↦ (average (fun i ↦ f (classDifference θ i)) - p) ^ 2)
      (variance f (contrastLaw v) / Fintype.card (Channel S)) := by
  let μ := standardLaw S r v
  let ν := contrastLaw v
  let X := fun i (θ : Weights S) ↦ f (classDifference θ i)
  let p := ∫ z, f z ∂ν
  have lp (i) : MemLp (X i) 2 μ := mf.comp_measurePreserving
    ((contrast_hasLaw r v i).measurePreserving (by unfold classDifference; fun_prop))
  have mean (i) : (∫ θ, X i θ ∂μ) = p :=
      (contrast_hasLaw r v i).integral_comp mf.aestronglyMeasurable
  have vars (i) : variance (X i) μ = variance f ν := by
    have law := contrast_hasLaw r v i
    have eq := variance_map (X := f) meas.aemeasurable law.aemeasurable
    rw [law.map_eq] at eq
    exact eq.symm
  have pair (i j : Channel S) (hij : i ≠ j) : IndepFun (X i) (X j) μ := by
    let a := fun (k : Token S) (c : Channel S) ↦ Parameter.readout (s := S) k c
    have rows := (init_laws S r v (Measure.dirac 1)).2.indepFun_prodMk_prodMk
      (fun p ↦ measurable_pi_apply p) (a 0 i) (a 1 i) (a 0 j) (a 1 j)
      (by simp [a, hij]) (by simp [a]) (by simp [a]) (by simp [a, hij])
    have diff : Measurable (fun z : ℝ × ℝ ↦ f (z.1 - z.2)) :=
        meas.comp (measurable_fst.sub measurable_snd)
    exact rows.comp diff diff
  have sumVar := IndepFun.variance_sum (s := Finset.univ) (fun i _ ↦ lp i)
      (fun i _ j _ hij ↦ pair i j hij)
  simp only [vars, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at sumVar
  exact empirical_mse X lp mean sumVar

theorem frequency_mse (r : Recipe) (v : ℝ≥0) (A : Set ℝ) (hA : MeasurableSet A) :
    let p := (contrastLaw v).real A
    HasMean (standardLaw S r v) (fun θ ↦ (frequency (classDifference θ) A - p) ^ 2)
      ((p - p ^ 2) / Fintype.card (Channel S)) := by
  classical
  let μ := standardLaw S r v
  let ν := contrastLaw v
  let p := ν.real A
  let f := A.indicator (fun _ ↦ (1 : ℝ))
  let X := fun i (θ : Weights S) ↦ f (classDifference θ i)
  have meas : Measurable f := measurable_const.indicator hA
  have mf : MemLp f 2 ν := (memLp_const _).indicator hA.nullMeasurableSet
  have prob : (∫ z, f z ∂ν) = p := integral_indicator_one hA
  have var : variance f ν = p - p ^ 2 := by
    rw [variance_eq_sub mf, prob]
    have sq (z) : f z ^ 2 = f z := by by_cases hz : z ∈ A <;> simp [f, hz]
    change (∫ z, f z ^ 2 ∂ν) - p ^ 2 = _
    simp only [sq, prob]
  have eq (θ : Weights S) : frequency (classDifference θ) A = average (fun i ↦ X i θ) := by
    simp [frequency, average, X, f, Set.indicator, Finset.sum_boole]
  change (∫ z, f z ∂contrastLaw v) = p at prob
  change variance f (contrastLaw v) = p - p ^ 2 at var
  simpa only [eq, prob, var] using
    (contrast_observable_mse (h := h) (d := d) (L := L) r v f meas mf)

/-- Chebyshev bound on seeing fewer than half the population frequency. -/
theorem frequency_lower_tail (r : Recipe) (v : ℝ≥0) (A : Set ℝ) (hA : MeasurableSet A)
    (hp : 0 < (contrastLaw v).real A) :
    let p := (contrastLaw v).real A
    (standardLaw S r v).real {θ | frequency (classDifference θ) A < p / 2} ≤
      (4 * (p - p ^ 2) / p ^ 2) / Fintype.card (Channel S) := by
  let μ := standardLaw S r v
  let p := (contrastLaw v).real A
  let F := fun θ : Weights S ↦ (frequency (classDifference θ) A - p) ^ 2
  have obs := frequency_mse (h := h) (d := d) (L := L) r v A hA
  have tail := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := F)
      (.of_forall fun _ ↦ sq_nonneg _) obs.1 ((p / 2) ^ 2)
  rw [obs.2] at tail
  have sub :
      {θ : Weights S | frequency (classDifference θ) A < p / 2} ⊆ {θ | (p / 2) ^ 2 ≤ F θ} := by
    intro θ hx
    change frequency (classDifference θ) A < p / 2 at hx
    dsimp [F]
    nlinarith [sq_nonneg (frequency (classDifference θ) A - p / 2),
        mul_nonneg (le_of_lt hp) (sub_nonneg.mpr hx.le)]
  refine (measureReal_mono (μ := μ) sub).trans ?_
  have pos : 0 < (p / 2) ^ 2 := sq_pos_of_pos (by dsimp [p]; positivity)
  have bound := (le_div_iff₀' pos).mpr tail
  apply bound.trans_eq
  ring

end JaxHPLean.Transformer
