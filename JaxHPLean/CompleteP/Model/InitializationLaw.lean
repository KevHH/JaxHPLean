/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.TrainingLaw
public import JaxHPLean.Foundations.GaussianLaws

/-! Tools for conditioning on fresh parameter rows in the transformer's own
product measure. Every expectation bound includes integrability. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open MeasureTheory ProbabilityTheory
open scoped NNReal

/-- The initialization law of Table 1 at base variance `v` with every LayerNorm gain equal to 1:
the law under which the probability statements are made. -/
abbrev standardLaw (s : Shape) (r : Recipe) (v : ℝ≥0) := initLaw s r v (Measure.dirac 1)

/-- `θ` with the LayerNorm gains set to 1 and all biases and shifts set to 0, as they are at
initialization. Almost every draw of `standardLaw` is a fixed point (`initialized_ae`). -/
def initialized {s : Shape} (θ : Weights s) : Weights s
  | .gain .. => 1
  | .attnBias .. | .upBias .. | .downBias .. | .shift .. => 0
  | p => θ p

theorem measurable_initialized {s : Shape} : Measurable (@initialized s) := by
  apply Measurable.of_eval
  intro p
  cases p <;> first | exact measurable_const | exact measurable_pi_apply _

theorem initialized_ae (s : Shape) (r : Recipe) (v : ℝ≥0) :
    ∀ᵐ θ ∂standardLaw s r v, initialized θ = θ := by
  have coords (p : Parameter s) : ∀ᵐ θ ∂standardLaw s r v, initialized θ p = θ p := by
    have law := (init_laws s r v (Measure.dirac 1)).1 p
    have fixed {a : ℝ} (h : marginal r v (Measure.dirac 1) p = Measure.dirac a) :
        ∀ᵐ θ ∂standardLaw s r v, a = θ p := by
      rw [h] at law
      exact (law.ae_iff (p := fun x ↦ a = x) (by fun_prop)).2 (by simp)
    cases p with
    | gain site i =>
      apply fixed (a := 1)
      cases site <;> simp [marginal, CompleteP.multiplier]
    | _ => first | exact .of_forall fun _ ↦ rfl | exact fixed rfl
  filter_upwards [ae_all_iff.2 coords] with θ h using funext h

/-- Replace a selected subset by the same addresses from an independent draw. -/
def refresh {ι : Type*} (test : ι → Bool) (x y : ι → ℝ) (i : ι) : ℝ :=
  if test i then y i else x i

theorem refresh_preserves {ι : Type*} [Fintype ι] (ν : ι → Measure ℝ)
    [∀ i, IsProbabilityMeasure (ν i)]
    (test : ι → Bool) : MeasurePreserving (fun p : (ι → ℝ) × (ι → ℝ) ↦ refresh test p.1 p.2)
      ((Measure.pi ν).prod (Measure.pi ν)) (Measure.pi ν) := by
  let pick := fun i (p : ℝ × ℝ) ↦ if test i then p.2 else p.1
  have coord (i) : MeasurePreserving (pick i) ((ν i).prod (ν i)) (ν i) := by
    cases h : test i
    · simpa [pick, h] using (measurePreserving_fst (μ := ν i) (ν := ν i))
    · simpa [pick, h] using (measurePreserving_snd (μ := ν i) (ν := ν i))
  have swap := measurePreserving_arrowProdEquivProdArrow ℝ ℝ ι ν ν
  exact (measurePreserving_pi _ _ coord).comp (swap.symm _)

/-- The observable `f` is integrable under `μ`, and its mean lies between `lo` and `hi`. -/
structure MeanBounds {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (f : Ω → ℝ) (lo hi : ℝ) :
    Prop where
  integrable : Integrable f μ
  lower : lo ≤ ∫ ω, f ω ∂μ
  upper : (∫ ω, f ω ∂μ) ≤ hi

/-- Integrate a nonnegative observable after a measure-preserving
resampling, using bounds on the independent second draw. -/
theorem resampling_bounds {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (mix : Ω → Ω → Ω) (mp : MeasurePreserving (Function.uncurry mix) (μ.prod μ) μ)
    (f lo hi : Ω → ℝ) (mf : Measurable f) (pos : ∀ x, 0 ≤ f x)
    (hlo : Integrable lo μ) (hhi : Integrable hi μ)
    (inner : ∀ x, MeanBounds μ (fun y ↦ f (mix x y)) (lo x) (hi x)) :
    MeanBounds μ f (∫ x, lo x ∂μ) (∫ x, hi x ∂μ) := by
  let F := fun w : Ω × Ω ↦ f (mix w.1 w.2)
  let g := fun x ↦ ∫ y, f (mix x y) ∂μ
  have mF : Measurable F := mf.comp mp.measurable
  have mg : Measurable g := mF.stronglyMeasurable.integral_prod_right'.measurable
  have g0 (x) : 0 ≤ g x := integral_nonneg fun _ ↦ pos _
  have ig : Integrable g μ := hhi.mono' mg.aestronglyMeasurable
    (.of_forall fun x ↦ by rw [Real.norm_eq_abs, abs_of_nonneg (g0 x)]; exact (inner x).upper)
  have joint : Integrable F (μ.prod μ) := by
    apply (integrable_prod_iff mF.aestronglyMeasurable).2
    refine ⟨.of_forall fun x ↦ (inner x).integrable, ?_⟩
    simpa only [F, Real.norm_eq_abs, abs_of_nonneg (pos _)] using ig
  have eq : (∫ w, f w ∂μ) = ∫ x, g x ∂μ := by
    exact (mp.hasLaw.integral_comp mf.aestronglyMeasurable).symm.trans (integral_prod F joint)
  refine ⟨(mp.integrable_comp mf.aestronglyMeasurable).1 joint, eq ▸ ?_, eq ▸ ?_⟩
  · exact integral_mono hlo ig fun x ↦ (inner x).lower
  · exact integral_mono ig hhi fun x ↦ (inner x).upper

/-- Fubini with a possibly random incoming state. The integral of the
conditional upper bound gives integrability of the joint observable. -/
theorem refresh_bounds {ι : Type*} [Fintype ι] (ν : ι → Measure ℝ) [∀ i, IsProbabilityMeasure (ν i)]
    (test : ι → Bool) (f lo hi : (ι → ℝ) → ℝ) (mf : Measurable f) (pos : ∀ x, 0 ≤ f x)
    (hlo : Integrable lo (Measure.pi ν)) (hhi : Integrable hi (Measure.pi ν))
    (inner : ∀ x, MeanBounds (Measure.pi ν) (fun y ↦ f (refresh test x y)) (lo x) (hi x)) :
    MeanBounds (Measure.pi ν) f (∫ x, lo x ∂Measure.pi ν) (∫ x, hi x ∂Measure.pi ν) := by
  exact resampling_bounds _ (refresh test) (refresh_preserves ν test) f lo hi mf pos hlo hhi inner

/-- A dot product of an injectively addressed row of the full parameter vector.
The raw entry variance is u; the sum is unnormalized. -/
theorem init_dot_law {ι : Type*} [Fintype ι] [Nonempty ι] {s : Shape} (r : Recipe) (v u : ℝ≥0)
    (addr : ι → Parameter s) (inj : Function.Injective addr)
    (marg : ∀ i, marginal r v (Measure.dirac 1) (addr i) = gaussianReal 0 u) (x : ι → ℝ) :
    HasLaw (fun θ : Weights s ↦ ∑ i, x i * θ (addr i))
      (gaussianReal 0 (u * (∑ i, x i ^ 2).toNNReal)) (standardLaw s r v) := by
  have init := init_laws s r v (Measure.dirac 1)
  have coords (i) : HasLaw (fun θ : Weights s ↦ θ (addr i)) (gaussianReal 0 u)
      (standardLaw s r v) := by
    rw [← marg i]
    exact init.1 _
  exact (GaussianMatrix.row_law u x).comp ((init.2.precomp inj).hasLaw_pi coords)

/-- A fresh Gaussian output row cancels the cross term with the skip. Its
variance multiplies the sum of the incoming second moments. -/
theorem projected_residual_bounds {ι : Type*} [Fintype ι] [Nonempty ι] {s : Shape}
    (r : Recipe) (v u : ℝ≥0) (addr : ι → Parameter s) (inj : Function.Injective addr)
    (marg : ∀ i, marginal r v (Measure.dirac 1) (addr i) = gaussianReal 0 u)
    (test : Parameter s → Bool) (picked : ∀ i, test (addr i) = true)
    (y : Weights s → ι → ℝ) (my : Measurable y)
    (frozen : ∀ θ ζ, y (refresh test θ ζ) = y θ) (B b a : ℝ)
    (mom : ∀ i, MeanBounds (standardLaw s r v) (fun θ ↦ y θ i ^ 2) 0 B) :
    MeanBounds (standardLaw s r v) (fun θ ↦ (b + a * ∑ i, y θ i * θ (addr i)) ^ 2)
      (b ^ 2) (b ^ 2 + a ^ 2 * u * (Fintype.card ι * B)) := by
  let μ := standardLaw s r v
  let S := fun θ ↦ ∑ i, y θ i ^ 2
  have iS : Integrable S μ := integrable_finsetSum _ fun i _ ↦ (mom i).integrable
  have hS : (∫ θ, S θ ∂μ) ≤ Fintype.card ι * B := by
    unfold S
    rw [integral_finsetSum _ (fun i _ ↦ (mom i).integrable)]
    simpa using Finset.sum_le_sum (s := Finset.univ) (fun i _ ↦ (mom i).upper)
  let upper := fun θ ↦ b ^ 2 + (a ^ 2 * u) * S θ
  have c : 0 ≤ a ^ 2 * (u : ℝ) := by positivity
  have iupper : Integrable upper μ := (integrable_const _).add (iS.const_mul _)
  have hh := refresh_bounds (marginal (s := s) r v (Measure.dirac 1)) test
    (fun θ ↦ (b + a * ∑ i, y θ i * θ (addr i)) ^ 2) (fun _ ↦ b ^ 2) upper
    (by fun_prop) (fun _ ↦ sq_nonneg _) (integrable_const _) iupper (by
      intro θ
      have h := mean_comp (init_dot_law r v u addr inj marg (y θ)) (mean_affine_sq b a _)
      have nonneg : 0 ≤ S θ := Finset.sum_nonneg fun _ _ ↦ sq_nonneg _
      have exactMean : HasMean μ (fun ζ ↦ (b + a * ∑ i, y θ i * ζ (addr i)) ^ 2) (upper θ) := by
        simpa only [upper, S, Function.comp_def, NNReal.coe_mul,
          Real.coe_toNNReal _ nonneg, mul_assoc] using h
      simp only [frozen, refresh, picked, ite_true]
      exact ⟨exactMean.1, exactMean.2.ge.trans' (le_add_of_nonneg_right (mul_nonneg c nonneg)),
        exactMean.2.le⟩)
  refine ⟨hh.integrable, by simpa using hh.lower, hh.upper.trans ?_⟩
  change (∫ θ, b ^ 2 + (a ^ 2 * u) * S θ ∂μ) ≤ _
  rw [integral_add (integrable_const _) (iS.const_mul _), integral_const_mul]
  simpa using add_le_add_right (mul_le_mul_of_nonneg_left hS c) (b ^ 2)

end JaxHPLean.Transformer
