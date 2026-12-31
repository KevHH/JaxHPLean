/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.BinaryHead
public import JaxHPLean.CompleteP.Initialization.EmbeddingMeanSquare

/-! The whole-group segment of the final MLP, and a Gaussian tail bound for one
readout row. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.FinalSignal
open MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- The segment changes every parameter owned by the final MLP, including
its incoming normalization. Other components retain their initial weights. -/
def trainedPath (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (η ε finalε β₁ β₂ : ℝ) :=
  groupPath (.mlp (finalLayer S)) θ (singletonStep r θ sl u η ε finalε β₁ β₂)

theorem row_tail (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (word : Token S) :
    (standardLaw S r v).real {θ | 2 * (v : ℝ) < meanSquare (fun i ↦ θ (.readout word i))} ≤
      2 / (Fintype.card (Channel S) : ℝ) := by
  let μ := standardLaw S r v
  let E := fun (θ : Weights S) ↦ meanSquare (fun i ↦ θ (.readout word i))
  have obs := row_meanSquare_mse r v (Parameter.readout word)
      (fun _ _ eq ↦ by simpa using eq)
      (fun _ ↦ by simp [marginal, CompleteP.multiplier])
  have hp : 0 < (v : ℝ) := hv
  have tail := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := fun θ ↦ (E θ - v) ^ 2)
    (.of_forall fun _ ↦ sq_nonneg _) obs.1 ((v : ℝ) ^ 2)
  rw [obs.2] at tail
  have sub : {θ | 2 * (v : ℝ) < E θ} ⊆ {θ | (v : ℝ) ^ 2 ≤ (E θ - v) ^ 2} := by
    intro θ big
    apply (sq_le_sq₀ hp.le (by change 2 * (v : ℝ) < E θ at big; linarith : 0 ≤ E θ - v)).mpr
    change 2 * (v : ℝ) < E θ at big
    linarith
  apply (measureReal_mono (μ := μ) sub).trans
  apply ((le_div_iff₀' (sq_pos_of_pos hp)).mpr tail).trans_eq
  field_simp

/-- As width grows, a fixed readout row rarely exceeds twice its expected mean square. -/
theorem row_tail_tendsto (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {heads dims layers : ℕ → ℕ+}
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k)
      (layers k))) : ℝ)) atTop atTop) (j : Fin 2) :
    Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
      {θ | 2 * (v : ℝ) < meanSquare (fun i ↦ θ (.readout j i))}) atTop (𝓝 0) :=
  squeeze_zero (fun _ ↦ measureReal_nonneg) (fun _ ↦ row_tail r v hv j)
    (tendsto_const_nhds.div_atTop wide)

end JaxHPLean.Transformer.FinalSignal
