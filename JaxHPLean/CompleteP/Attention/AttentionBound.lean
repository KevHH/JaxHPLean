/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.StepBounds
public import JaxHPLean.CompleteP.Probability.GaussianOperator
public import JaxHPLean.CompleteP.Initialization.TransformerInit

/-! A width-independent quadratic error bound for the finite first update of
an entire one-token attention branch, including its trainable normalization. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- The weight matrix of projection `p` (query, key, value or output) at attention layer `l`,
indexed by (output channel, input channel) pairs, the form `matrixOperator` takes. -/
def attnMatrix {s : Shape} (θ : Weights s) (l : Layer s) (p : Projection)
    (ij : Channel s × Channel s) :=
  θ (.attn l p ij.1 ij.2)

/-- From coordinate displacement limits to operator-input estimates for the
attention matrices, their biases and the branch normalization. -/
theorem attention_update_bounds {s : Shape} (r : Recipe) (θ next : Weights s) (l : Layer s)
    (x : Channel s → ℝ)
    {η : ℝ} (hr : 0 ≤ η) (fixed : initialized θ = θ)
    (move : ∀ p, |next p - θ p| ≤ (group r η 1 1 0 p).rate) :
    let z := normalize r θ (.attention l) x
    (∀ p i j, |next (.attn l p i j) - θ (.attn l p i j)| ≤ η * r.baseWidth /
        (Fintype.card (Channel s) : ℝ)) ∧
    (∀ p i, |next (.attnBias l p i) - θ (.attnBias l p i)| ≤ η) ∧ rms z ≤ 1 ∧
    rms (normalize r next (.attention l) x - z) ≤ 2 * η := by
  let B := (r.baseWidth : ℝ)
  let n := (Fintype.card (Channel s) : ℝ)
  let W := attnMatrix θ l
  let dW := fun p ↦ attnMatrix next l p - W p
  let db := fun p i ↦ next (.attnBias l p i) - θ (.attnBias l p i)
  let site := NormSite.attention l
  have matcap (p i j) : |dW p (i, j)| ≤ η * B / n := by
    apply (move (.attn l p i j)).trans_eq
    simp only [group, CompleteP.multiplier, widthRatio, n, Channel, Fintype.card_prod,
        Fintype.card_fin, Nat.cast_mul, B]
    field_simp
  have bcap (p i) : |db p i| ≤ η := by
    simpa only [db, group, CompleteP.multiplier, mul_one] using move (.attnBias l p i)
  exact ⟨matcap, bcap, normalization_update_bounds r θ next site x hr fixed
    (fun i ↦ by simpa only [site, group, CompleteP.multiplier, mul_one] using move (.gain site i))
    (fun i ↦ by
      simpa only [site, group, CompleteP.multiplier, mul_one] using move (.shift site i))⟩

section
open MeasureTheory ProbabilityTheory
open scoped NNReal

theorem project_change {s : Shape} (θ next : Weights s) (l : Layer s) (p : Projection)
    {η B C : ℝ} (hr : 0 ≤ η) (bp : 0 ≤ B) (cb : ‖matrixOperator (attnMatrix θ l p)‖ ≤ C)
    (bias : ∀ i, |next (.attnBias l p i) - θ (.attnBias l p i)| ≤ η)
    (weight : ∀ i j, |next (.attn l p i j) - θ (.attn l p i j)| ≤ η * B /
        (Fintype.card (Channel s) : ℝ))
    (x y : Channel s → ℝ) :
    rms (project next l p y - project θ l p x) ≤ η + η * B * rms y + C * rms (y - x) := by
  let W := attnMatrix θ l p
  let dW := attnMatrix next l p - W
  let db := fun i ↦ next (.attnBias l p i) - θ (.attnBias l p i)
  have eq : project next l p y - project θ l p x =
      db + applyMatrix dW y + applyMatrix W (y - x) := by
    ext i; simp only [project, affine, applyMatrix, db, dW, W, attnMatrix, Pi.add_apply,
        Pi.sub_apply, sub_mul, mul_sub, Finset.sum_sub_distrib]; ring
  have dw := rms_sup (applyMatrix dW y)
      (mul_nonneg (mul_nonneg hr bp) (show 0 ≤ rms y from Real.sqrt_nonneg _))
    (fun i ↦ (entry_bound dW weight y i).trans
      (mul_le_mul_of_nonneg_left (avgAbs_le_rms _) (mul_nonneg hr bp)))
  rw [eq]; apply (rms_add _ _).trans
  exact add_le_add ((rms_add _ _).trans (add_le_add (rms_sup _ hr bias) dw))
    ((rms_operator W _).trans (mul_le_mul_of_nonneg_right cb (Real.sqrt_nonneg _)))

theorem size_after {ι : Type*} [Fintype ι] (x y : ι → ℝ) : rms y ≤ rms x + rms (y - x) := by
  have tri := rms_add x (y - x)
  simpa only [add_sub_cancel] using tri

theorem attn_operator_tail {s : Shape} (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (l : Layer s)
    (p : Projection) :
    (standardLaw s r v).real {θ | 8 * Real.sqrt ((v : ℝ) * r.baseWidth) <
        ‖matrixOperator (attnMatrix θ l p)‖} ≤
      (5 / 8 : ℝ) ^ Fintype.card (Channel s) := by
  let addr := fun ij : Channel s × Channel s ↦ Parameter.attn l p ij.1 ij.2
  let var := hiddenVariance r s v
  have pos : 0 < var := hiddenVariance_pos r s hv
  have inj : Function.Injective addr :=
      by intro a b eq; exact Prod.ext (Parameter.attn.inj eq).2.2.1 (Parameter.attn.inj eq).2.2.2
  have init := init_laws s r v (Measure.dirac 1)
  have law := (init.2.precomp inj).hasLaw_pi (fun ij ↦ init.1 (addr ij))
  have res := operator_tail _ (fun θ ↦ attnMatrix θ l p) var pos law
  rwa [mul_comm (Fintype.card (Channel s) : ℝ) (var : ℝ),
      show (var : ℝ) * Fintype.card (Channel s) = _ from fan_variance r s v] at res

end

end JaxHPLean.Transformer.BranchSignal
