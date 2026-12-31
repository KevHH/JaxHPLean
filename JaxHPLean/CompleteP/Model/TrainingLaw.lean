/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.TransformerCalculus
public import JaxHPLean.Foundations.Gaussian
public import Mathlib.MeasureTheory.Constructions.Pi
public import Mathlib.Probability.HasLaw

/-! A finite product initialization and its pushforward through actual training.
Only the initial parameter law has independent coordinates. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open MeasureTheory ProbabilityTheory
open scoped NNReal

/-- The Table 1 initial variance `v / (N / N₀)` of an attention, up or down matrix entry: the
base variance divided by the width ratio. Times the channel count `N` it is `v · N₀`
(`fan_variance`). -/
def hiddenVariance (r : Recipe) (s : Shape) (v : ℝ≥0) :=
  v * (CompleteP.multiplier (widthRatio r s) (depthRatio r s) .hiddenVariance).toNNReal

/-- Table 1 variance factors for untied weight matrices. Base variance is a
variance, not a standard deviation. The norm gains follow the chosen law scaled by
the square root of their variance multiplier. Biases and all affine shifts start at zero. -/
def marginal {s : Shape} (r : Recipe) (baseVariance : ℝ≥0) (gainLaw : Measure ℝ) :
    Parameter s → Measure ℝ
  | .embed .. => gaussianReal 0 (baseVariance *
      (CompleteP.multiplier (widthRatio r s) (depthRatio r s) .embeddingVariance).toNNReal)
  | .readout .. => gaussianReal 0 (baseVariance *
      (CompleteP.multiplier (widthRatio r s) (depthRatio r s) .unembeddingVariance).toNNReal)
  | .attn .. | .up .. | .down .. => gaussianReal 0 (hiddenVariance r s baseVariance)
  | .gain site _ =>
    let row := match site with
      | .final => CompleteP.Quantity.finalLNVariance
      | _ => CompleteP.Quantity.preLNVariance
    gainLaw.map (Real.sqrt (CompleteP.multiplier (widthRatio r s) (depthRatio r s) row) * ·)
  | .attnBias .. | .upBias .. | .downBias .. | .shift .. => Measure.dirac 0

instance {s : Shape} (r : Recipe) (v : ℝ≥0) (g : Measure ℝ) [IsProbabilityMeasure g]
    (p : Parameter s) : IsProbabilityMeasure (marginal r v g p) := by
  cases p <;> simp only [marginal] <;> infer_instance

/-- The initialization law: the product over all parameter addresses of the laws `marginal`, so
that distinct coordinates are independent. -/
abbrev initLaw (s : Shape) (r : Recipe) (v : ℝ≥0) (g : Measure ℝ) :=
  Measure.pi (marginal (s := s) r v g)

theorem init_laws (s : Shape) (r : Recipe) (v : ℝ≥0) (g : Measure ℝ) [IsProbabilityMeasure g] :
    (∀ p, HasLaw (fun θ : Weights s ↦ θ p) (marginal r v g p) (initLaw s r v g)) ∧
    iIndepFun (fun (p : Parameter s) (θ : Weights s) ↦ θ p) (initLaw s r v g) :=
  ⟨fun p ↦ (measurePreserving_eval _ p).hasLaw, iIndepFun_pi (X := fun _ ↦ id) (fun _ ↦
      aemeasurable_id)⟩

theorem logits_measurable {s : Shape} {T : ℕ} (r : Recipe) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t v) : Measurable (fun θ ↦ logits r θ sl tokens t v) :=
  (show Differentiable ℝ _ from fun θ ↦
    logits_differentiable r (fun _ ↦ by fun_prop) sl tokens t v).continuous.measurable

theorem trained_measurable {s : Shape} {B T : ℕ+} (r : Recipe) (sl : Fin s.heads → ℝ)
    (inputs targets : ℕ → Batch s B T) (rate : ℕ → ℝ) (ε finalε decay β₁ β₂ : ℝ) (t : ℕ) :
    Measurable (fun θ p ↦ (train r θ sl inputs targets rate ε finalε decay β₁ β₂ t p).weight) := by
  let run := fun (k : ℕ) (θ : Weights s) ↦ train r θ sl inputs targets rate ε finalε decay β₁ β₂ k
  have states (k : ℕ) (p : Parameter s) :
      Measurable (fun θ ↦ (run k θ p).weight) ∧ Measurable (fun θ ↦ (run k θ p).first) ∧
      Measurable (fun θ ↦ (run k θ p).second) := by
    induction k generalizing p with
    | zero => exact ⟨measurable_pi_apply p, measurable_const, measurable_const⟩
    | succ k ih =>
      have grad := (gradient_continuous
        (loss_contDiff r sl (inputs k) (targets k)) p).measurable.comp
        (Measurable.of_eval (f := fun θ i ↦ (run k θ i).weight) (fun i ↦ (ih i).1))
      let s₀ := fun θ ↦ run k θ p
      let g := fun θ ↦ gradient (fun w ↦ loss r w sl (inputs k) (targets k))
        (fun i ↦ (run k θ i).weight) p
      have hg : Measurable g := grad
      have hw : Measurable (fun θ ↦ (s₀ θ).weight) := (ih p).1
      have hm : Measurable (fun θ ↦ (s₀ θ).first) := (ih p).2.1
      have hv : Measurable (fun θ ↦ (s₀ θ).second) := (ih p).2.2
      let updated := fun θ ↦ AdamW.step β₁ β₂ k (group r (rate k) ε finalε decay p) (s₀ θ) (g θ)
      have step_eq (θ) : run (k + 1) θ p = updated θ := by
        simp [run, train, AdamW.train, updated, g, s₀]
      simp_rw [step_eq]
      dsimp [updated, AdamW.step]
      exact ⟨by fun_prop, by fun_prop, by fun_prop⟩
  exact Measurable.of_eval (fun i ↦ (states t i).1)

end JaxHPLean.Transformer
