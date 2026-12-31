/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import Mathlib.Analysis.Analytic.Constructions
public import Mathlib.Analysis.Analytic.IsolatedZeros
public import Mathlib.Analysis.Calculus.FDeriv.Measurable
public import Mathlib.MeasureTheory.Topology
public import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
public import Mathlib.MeasureTheory.Measure.Prod

/-! Two real-variable facts for evaluating a trained path at a rate fixed
before initialization. -/

@[expose] public section

noncomputable section
namespace JaxHPLean
open MeasureTheory Filter Set

/-- A bounded-above analytic formula meets a nonconstant affine line only
at isolated points. The intercept and slope can come from a different path. -/
theorem analytic_ne_line {f : ℝ → ℝ} (analytic : AnalyticOnNhd ℝ f univ)
    {M : ℝ} (bound : ∀ a, f a ≤ M) (b : ℝ) {m : ℝ} (nz : m ≠ 0) :
    ∀ᶠ a in codiscreteWithin (univ : Set ℝ), f a ≠ b + a * m := by
  have line : AnalyticOnNhd ℝ (fun a ↦ b + a * m) univ := fun x _ ↦ by fun_prop
  apply (analytic.eqOn_or_eventually_ne_of_preconnected line isPreconnected_univ).resolve_left
  intro eq
  let a := (M + 1 - b) / m
  have hits : f a = M + 1 := by
    have h := eq (mem_univ a)
    change f a = b + a * m at h
    simpa only [a, div_mul_cancel₀ _ nz, add_sub_cancel] using h
  linarith only [bound a, hits]

/-- Exchange rate and initialization for the event that a continuous path
misses its tangent line. The derivative with a parameter is measurable. -/
theorem ae_rate_remainder {E : Type*} [TopologicalSpace E] [MeasurableSpace E] [BorelSpace E]
    {μ : Measure E} [SFinite μ] {f : E → ℝ → ℝ}
    (cont : Continuous (Function.uncurry f))
    (draws : ∀ᵐ θ ∂μ, ∀ᶠ a in codiscreteWithin (univ : Set ℝ), f θ a ≠ f θ 0 + a * deriv (f θ) 0) :
    ∀ᵐ a : ℝ ∂volume, ∀ᵐ θ ∂μ, f θ a ≠ f θ 0 + a * deriv (f θ) 0 := by
  have freeze : Continuous (fun x : E × ℝ ↦ (x.1, (0 : ℝ))) :=
      continuous_fst.prodMk continuous_const
  have mf : Measurable (fun x : E × ℝ ↦ f x.1 0) := (cont.comp freeze).measurable
  have md : Measurable (fun x : E × ℝ ↦ deriv (f x.1) 0) :=
    (measurable_deriv_with_param cont).comp freeze.measurable
  have event : MeasurableSet {x : E × ℝ | f x.1 x.2 ≠ f x.1 0 + x.2 * deriv (f x.1) 0} :=
    (measurableSet_eq_fun cont.measurable (mf.add (measurable_snd.mul md))).compl
  apply (Measure.ae_ae_comm event).mp
  have order : ae (volume : Measure ℝ) ≤ codiscreteWithin (Set.univ : Set ℝ) := by
    simpa using (ae_restrict_le_codiscreteWithin (μ := (volume : Measure ℝ)) MeasurableSet.univ)
  exact draws.mono fun _ h ↦ order h

end JaxHPLean
