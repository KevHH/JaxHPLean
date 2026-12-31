/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.Normalization.MLPForwardObservation
public import JaxHPLean.Foundations.GaussianObservation

/-! Resampling the down matrix exposes the distribution of the direction
observed in the up matrix's backward pass. The loss adjoint depends on
the down matrix only through its forward product on the training token. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory GaussianMatrix
open scoped NNReal
variable {s : Shape}

/-- The weights `θ` with the down matrix of the MLP at layer `l` replaced by `D`. -/
def installDown (θ : Weights s) (l : Layer s) (D : Channel s × Hidden s → ℝ) : Weights s
  | .down k i j => if k = l then D (i, j) else θ (.down k i j)
  | p => θ p

private theorem installed_down_prefix (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u : Token s)
    (l : Layer s) (D : Channel s × Hidden s → ℝ) :
    incoming r (installDown θ l D) sl (fun _ : Fin 1 ↦ u) (.mlp l) =
      incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) := by
  apply incoming_congr; intro p h; cases p <;> simp_all [installDown, owner]

/-- Given the initial gate vector g, the hidden loss adjoint is a linear
combination of g cubed and g times a Gaussian vector. The coefficient of
g cubed may depend on the fresh draw. Conditional on the original matrix,
all entries of the Gaussian vector have the same variance and are independent. -/
theorem gaussian_hidden_adjoint_span (r : Recipe) (v : ℝ≥0) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (a : Channel s × Hidden s → ℝ) :
    let μ := iidEntries (Channel s) (Hidden s) (hiddenVariance r s v)
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let g := fun j ↦ relu (mlpPreactivation r θ l x j)
    let h := fun j ↦ g j ^ 2
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    let base := installDown θ l a
    let b := fun i ↦ gradient f base (.downBias l i)
    let Z := fun (c : Channel s × Hidden s → ℝ) j ↦ ∑ i, b i * c (i, j)
    HasLaw Z (Measure.pi fun _ ↦ gaussianReal 0 (hiddenVariance r s v *
        (∑ i, b i ^ 2).toNNReal)) μ ∧
      ∀ c, let w := installDown θ l (refreshRows h a c)
           ∃ k : ℝ, ∀ j, 2 * g j * downPull w l (fun i ↦ gradient f w (.downBias l i)) j =
             k * g j ^ 3 + 2 * g j * Z c j := by
  intro μ x g h f base b Z
  have transpose := measurePreserving_piCongrLeft (fun _ : Hidden s × Channel s ↦
      gaussianReal 0 (hiddenVariance r s v))
    (Equiv.prodComm (Channel s) (Hidden s))
  refine ⟨probe_law μ (fun (c : Channel s × Hidden s → ℝ) p ↦ c p.swap) _ transpose.hasLaw b, ?_⟩
  intro c w
  have bias (i) : gradient f w (.downBias l i) = b i := by
    apply mlp_bias_gradient_congr
    · intro p hp; cases p <;> simp_all [w, base, installDown, owner]
    · intro i; rfl
    · dsimp only; intro i
      rw [installed_down_prefix r θ sl u l (refreshRows h a c)]
      have pre (D : Channel s × Hidden s → ℝ) (j) : mlpPreactivation r (installDown θ l D) l x j =
          mlpPreactivation r θ l x j := by rfl
      change (∑ j, (installDown θ l (refreshRows h a c)) (.down l i j) *
          relu (mlpPreactivation r w l x j) ^ 2) =
        ∑ j, base (.down l i j) * relu (mlpPreactivation r base l x j) ^ 2
      simp only [w, base, pre, installDown, ite_true]
      simpa only [h, g, mul_comm] using! refreshRow_observation h (fun j ↦ a (i, j))
          (fun j ↦ c (i, j))
  let k := projectionCoefficient h (fun j ↦ ∑ i, b i * a (i, j)) - projectionCoefficient h (Z c)
  refine ⟨2 * k, ?_⟩; intro j
  have dot : downPull w l b j = Z c j + h j * k := by
    change (∑ i, b i * (installDown θ l (refreshRows h a c) (.down l i j))) = _
    simp only [installDown, ite_true, transpose_refreshRows]
    rfl
  simp_rw [bias, dot]; dsimp only [h]; ring

end JaxHPLean.Transformer.BranchSignal
