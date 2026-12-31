/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.MLPRemainder
public import JaxHPLean.CompleteP.Initialization.TransformerInit

/-! Spectral-norm control of both MLP matrices of one layer under the Gaussian
initialization. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology
variable {s : Shape} {h d L : ℕ+}
local notation "S" => binaryShape h d L

private theorem matrix_tail (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (l : Layer s) (up : Bool)
    (b : Fin 4) :
    (standardLaw s r v).real {θ | 8 * Real.sqrt ((v : ℝ) * r.baseWidth) <
        ‖matrixOperator (mlpMatrix θ l up b)‖} ≤
      (5 / 8 : ℝ) ^ Fintype.card (Channel s) := by
  let addr := mlpAddress l up b
  let var := hiddenVariance r s v
  have pos : 0 < var := hiddenVariance_pos r s hv
  have same {i j : Channel s} (e : hiddenIndex s (b, i) = hiddenIndex s (b, j)) : i = j :=
    congrArg Prod.snd ((hiddenIndex s).injective e)
  have inj : Function.Injective addr := by
    intro a b eq; cases up
    · exact Prod.ext (Parameter.down.inj eq).2.1 (same (Parameter.down.inj eq).2.2)
    · exact Prod.ext (same (Parameter.up.inj eq).2.1) (Parameter.up.inj eq).2.2
  have init := init_laws s r v (Measure.dirac 1)
  have marginal (ij) : HasLaw (fun θ : Weights s ↦ θ (addr ij)) (gaussianReal 0 var)
      (standardLaw s r v) := by
    cases up <;> exact init.1 _
  have res := operator_tail (standardLaw s r v) (fun θ ↦ mlpMatrix θ l up b) var pos
    ((init.2.precomp inj).hasLaw_pi marginal)
  rwa [mul_comm (Fintype.card (Channel s) : ℝ) (var : ℝ),
      show (var : ℝ) * Fintype.card (Channel s) = _ from fan_variance r s v] at res

/-- Eight N-by-N Gaussian slices cover both rectangular MLP matrices. -/
theorem mlp_operator_exception (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (l : Layer s) :
    let C := 8 * Real.sqrt ((v : ℝ) * r.baseWidth)
    (standardLaw s r v).real {θ | ∃ up b, C < ‖matrixOperator (mlpMatrix θ l up b)‖} ≤
      8 * (5 / 8 : ℝ) ^ Fintype.card (Channel s) := by
  let bad := fun p : Bool × Fin 4 ↦ {θ : Weights s | 8 * Real.sqrt ((v : ℝ) * r.baseWidth) <
      ‖matrixOperator (mlpMatrix θ l p.1 p.2)‖}
  have cover := (measureReal_iUnion_fintype_le (μ := standardLaw s r v) bad).trans
    (Finset.sum_le_sum (s := Finset.univ) fun p _ ↦ matrix_tail r v hv l p.1 p.2)
  apply (measureReal_mono (μ := standardLaw s r v) (s₂ := ⋃ p, bad p) _ (measure_ne_top _ _)).trans
  · simpa only [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_bool,
      Fintype.card_fin, nsmul_eq_mul,
      show (2 * 4 : ℕ) = 8 by decide, Nat.cast_ofNat] using cover
  rintro θ ⟨up, b, h⟩; exact mem_iUnion.mpr ⟨(up, b), h⟩

/-- Along shapes whose channel count grows without bound, the probability that some slice of
the MLP matrices at the chosen layer has operator norm above `8 √(v N₀)` tends to zero. -/
theorem mlp_operator_exception_tendsto (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {s : ℕ → Shape}
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (s k)) : ℝ)) atTop atTop)
    (l : (k : ℕ) → Layer (s k)) :
    Tendsto (fun k ↦ (standardLaw (s k) r v).real {θ | ∃ up b,
      8 * Real.sqrt ((v : ℝ) * r.baseWidth) < ‖matrixOperator (mlpMatrix θ (l k) up b)‖})
      atTop (𝓝 0) := by
  have tail := pow_channels_tendsto_zero wide (c := 5 / 8) (by norm_num) (by norm_num)
  exact squeeze_zero (fun _ ↦ measureReal_nonneg) (fun k ↦ mlp_operator_exception r v hv (l k))
    (by simpa only [mul_zero] using tail.const_mul 8)



end JaxHPLean.Transformer.BranchSignal
