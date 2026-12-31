/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Desiderata

/-! Two applications of the constrained-layer desiderata of `Desiderata.lean` to concrete
layers, which show that their premises can be met: tied training of a sum of two weights, and
two implementations of a readout with the same law after every step. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Constrained.Examples
open MeasureTheory RungeKutta

local notation "Swaps" => Equiv.Perm (Fin 2)

/-- The loss is the sum of the two weights at every step. -/
def sumLoss (_t : ℕ) (w : Fin 2 → ℝ) : ℝ := ∑ i, w i

/-- Swapping the two weights preserves their sum. Training one tied weight at unit rate
then agrees at every step with training both weights at the orbit size rate. -/
theorem tied_sum (T : Tableau) (t : ℕ) :
    run T (fun n ↦ field (sumLoss n)
        fun i ↦ mult (Quotient.mk'' i : Orb Swaps (Fin 2)) * (1 : ℝ))
        (tie (Γ := Swaps) fun _ ↦ 0) t =
      tie (Γ := Swaps) (run T (fun n ↦ field (fun θ ↦ sumLoss n (tie (Γ := Swaps) θ)) fun _ ↦ 1)
        (fun _ ↦ 0) t) := by
  apply Desiderata.Constrained.tied_trains_as_untied (Γ := Swaps) (ℓ := sumLoss) T
    (η := fun _ ↦ 1) (θ := fun _ ↦ 0)
  · intro n θ
    unfold sumLoss
    fun_prop
  · intro n g w
    exact Equiv.sum_comp g w

/-- For the backward pass sending a weight to its residual from one, doubling the readout
and halving the parameter rate and initial draw preserves the trained weight law.
Both implementations pass the residual back unchanged. -/
theorem doubled_readout_same_law (T : Tableau) (μ : Measure ℝ) (t : ℕ) :
    μ.map (fun θ ↦ run T (fun _ w ↦ -(w - 1)) θ t) =
      (μ.map (fun θ ↦ 1 / 2 * θ)).map
        (fun θ ↦ 2 * run T (fun _ u ↦ -(1 / 2 * (2 * u - 1))) θ t) := by
  let I : ℝ →ₗ[ℝ] ℝ := LinearMap.id
  let A := (2 : ℝ) • I
  let M := (1 / 2 : ℝ) • I
  have rate : I ∘ₗ I ∘ₗ I = A ∘ₗ M ∘ₗ I := by
    ext
    simp [A, M, I]
  have start : μ.map I = (μ.map M).map A := by
    rw [Measure.map_map A.continuous_of_finiteDimensional.measurable
      M.continuous_of_finiteDimensional.measurable]
    congr 1
    funext x
    exact DFunLike.congr_fun rate x
  have cont : Continuous fun w : ℝ ↦ run T (fun _ w ↦ -(w - 1)) w t := by
    induction t with
    | zero => exact continuous_id
    | succ t ih =>
      exact continuous_step T (G := fun _ (w : ℝ) ↦ -(w - 1)) (by fun_prop) ih
  exact Desiderata.Constrained.implementations_same_law T (A := I) measurable_id
    A.continuous_of_finiteDimensional.measurable rate start (fun _ w ↦ w - 1) t cont.measurable

end JaxHPLean.Constrained.Examples
