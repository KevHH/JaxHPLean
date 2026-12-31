/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.Normalization.MLPObservedUpdate
public import JaxHPLean.CompleteP.MLP.Normalization.MLPDownObservation

/-! Condition on all coordinates outside one pair of MLP matrices in the
actual transformer initialization law. Fixed-parameter probability bounds
then hold on the full Gaussian stack. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory GaussianMatrix Set
open scoped NNReal
variable {s : Shape}

/-- Keeping the up matrix and refreshing each down row along a measurable function of
the up matrix preserves their independent Gaussian initialization law. -/
theorem refreshDown_preserves (w : ℝ≥0) (a : UMat s → Hidden s → ℝ) (ma : Measurable a) :
    let ν := iidEntries (Channel s) (Hidden s) w
    let μU := iidEntries (Hidden s) (Channel s) w
    MeasurePreserving (fun p ↦ (p.1.1, refreshRows (a p.1.1) p.1.2 p.2))
      ((μU.prod ν).prod ν) (μU.prod ν) :=
  refreshRowsAlong_preserves w a ma

theorem measurable_installMatrices (θ : Weights s) (l : Layer s) :
    Measurable (fun p : UMat s × DMat s ↦ installDown (installUp θ l p.1) l p.2) := by
  apply Measurable.of_eval; intro p
  cases p <;> dsimp only [installDown, installUp] <;>
    first | exact measurable_const | split <;> fun_prop

/-- A uniform conditional estimate for two independent Gaussian matrices
transfers to the standard transformer parameter law at any selected layer. -/
theorem mlp_matrix_bound (r : Recipe) (v : ℝ≥0) (l : Layer s) (E : Set (Weights s))
    (mE : MeasurableSet E)
    {B : ℝ} (fixed : ∀ θ : Weights s, initialized θ = θ →
      let u := hiddenVariance r s v
      ((iidEntries (Hidden s) (Channel s) u).prod (iidEntries (Channel s) (Hidden s) u)).real
        {p | installDown (installUp θ l p.1) l p.2 ∈ E} ≤ B) :
    (standardLaw s r v).real E ≤ B := by
  let μ := standardLaw s r v
  let u := hiddenVariance r s v
  let ν := (iidEntries (Hidden s) (Channel s) u).prod (iidEntries (Channel s) (Hidden s) u)
  let take : Weights s → UMat s × DMat s := fun θ ↦
      ((fun p ↦ θ (.up l p.1 p.2)), (fun p ↦ θ (.down l p.1 p.2)))
  let addr : (Hidden s × Channel s) ⊕ (Channel s × Hidden s) → Parameter s :=
    Sum.elim (fun p ↦ .up l p.1 p.2) (fun p ↦ .down l p.1 p.2)
  have inj : Function.Injective addr := by
    rintro (a|a) (b|b) eq <;> simp_all [addr, Prod.ext_iff]
  have init := init_laws s r v (Measure.dirac 1)
  have flat : HasLaw (fun θ p ↦ θ (addr p)) (Measure.pi fun _ ↦ gaussianReal 0 u) μ :=
    (init.2.precomp inj).hasLaw_pi (fun p ↦ by cases p <;> exact init.1 _)
  have law : HasLaw take ν μ := (measurePreserving_sumPiEquivProdPi (fun _ ↦
      gaussianReal 0 u)).comp_hasLaw flat
  let pick := fun p : Parameter s ↦
      match p with | .up k .. | .down k .. => decide (k = l) | _ => false
  let F := fun (θ : Weights s) ↦ E.indicator (1 : Weights s → ℝ) (initialized θ)
  have mF : Measurable F := (measurable_const.indicator mE).comp (@measurable_initialized s)
  have bounds := refresh_bounds (marginal (s := s) r v (Measure.dirac 1)) pick F (fun _ ↦ 0)
      (fun _ ↦ B) mF
    (fun θ ↦ Set.indicator_nonneg (fun _ _ ↦ zero_le_one) _) (integrable_const _)
        (integrable_const _) (by
      intro θ
      let w := initialized θ
      let install := fun p : UMat s × DMat s ↦ installDown (installUp w l p.1) l p.2
      have mm : Measurable install := measurable_installMatrices w l
      have fixedW : initialized w = w := by ext p; cases p <;> rfl
      have eq (ζ : Weights s) : initialized (refresh pick θ ζ) = install (take ζ) := by
        ext p
        cases p <;> first
          | rfl
          | simp (config := { contextual := true }) [install, installDown, installUp, w, take,
              initialized, refresh, pick]
      let G := (install ⁻¹' E).indicator (1 : UMat s × DMat s → ℝ)
      have gp := (integrable_const (μ := ν) (1 : ℝ)).indicator (mm mE)
      have same : (fun ζ ↦ F (refresh pick θ ζ)) = G ∘ take := by
        ext ζ
        by_cases h : install (take ζ) ∈ E <;> simp [F, G, eq, h]
      have mean := mean_comp law (f := G) ⟨gp, integral_indicator_one (mm mE)⟩
      rw [same]; exact ⟨mean.1, mean.2.symm ▸ measureReal_nonneg, mean.2.symm ▸ fixed w fixedW⟩)
  have eq : F =ᵐ[μ] E.indicator (1 : Weights s → ℝ) := by
    filter_upwards [initialized_ae s r v] with θ h; simp [F, h]
  have bound := bounds.upper
  change (∫ θ, F θ ∂μ) ≤ ∫ _, B ∂μ at bound
  simpa only [integral_congr_ae eq, integral_indicator_one mE, integral_const, probReal_univ,
      one_smul] using bound

end JaxHPLean.Transformer.BranchSignal
