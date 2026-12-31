/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.Normalization.MLPNormGradient

/-! The loss adjoint at a singleton MLP output only sees its up matrix
through the observed hidden preactivations. This holds at arbitrary weights
and through any number of subsequent transformer layers. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
variable {s : Shape}

/-- Hold observed preactivations in the up biases and zero the selected up
matrix. Forward evaluation on the observation token and differentiation
in its down biases then use no entries of the original up matrix. -/
def holdPreactivation (θ : Weights s) (l : Layer s) (y : Hidden s → ℝ) : Weights s
  | .up k j i => if k = l then 0 else θ (.up k j i)
  | .upBias k j => if k = l then y j else θ (.upBias k j)
  | p => θ p

/-- For one token the loss downstream of an MLP sees the weighted sum of
its hidden activations. Preserving this sum and the output biases also
preserves the loss derivative in those biases. -/
theorem mlp_bias_gradient_congr (r : Recipe) (θ ζ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (agree : ∀ p, owner p ≠ some (.mlp l) → θ p = ζ p)
    (bias : ∀ k, θ (.downBias l k) = ζ (.downBias l k))
    (sum : let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
           ∀ k, (∑ j, θ (.down l k j) * relu (mlpPreactivation r θ l x j) ^ 2) =
             ∑ j, ζ (.down l k j) * relu (mlpPreactivation r ζ l x j) ^ 2) (i : Channel s) :
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    gradient f θ (.downBias l i) = gradient f ζ (.downBias l i) := by
  intro f
  let tok := fun _ : Fin 1 ↦ u
  let g := ResidualGroup.mlp l
  let p := Parameter.downBias l i
  let x := incoming r θ sl tok g 0
  have paths (a : ℝ) : f (Function.update θ p a) = f (Function.update ζ p a) := by
    have ne (q : Parameter s) (h : owner q ≠ some g) : q ≠ p := fun eq ↦ h (eq ▸ rfl)
    have frozen := incoming_congr r (Function.update θ p a) θ sl tok g (fun q h ↦
        Function.update_of_ne (ne q h) ..)
    have pred := logits_congr_at_group r (Function.update θ p a) (Function.update ζ p a) sl tok g
      (by
        intro q h
        rw [Function.update_of_ne (ne q h), Function.update_of_ne (ne q h), agree q h])
      (by
        rw [frozen]; funext t k; obtain rfl := Subsingleton.elim t (0 : Fin 1)
        have pre (w : Weights s) (j) : mlpPreactivation r (Function.update w p a) l x j =
            mlpPreactivation r w l x j := by
          simp [mlpPreactivation, affine, normalize, p, Function.update_of_ne]
        change _ + _ * ((Function.update θ p a) (.downBias l k) +
          ∑ j, (Function.update θ p a) (.down l k j) *
              relu (mlpPreactivation r (Function.update θ p a) l x j) ^ 2) =
          _ + _ * ((Function.update ζ p a) (.downBias l k) +
          ∑ j, (Function.update ζ p a) (.down l k j) *
              relu (mlpPreactivation r (Function.update ζ p a) l x j) ^ 2)
        have down (w : Weights s) (j) : (Function.update w p a) (.down l k j) = w (.down l k j) :=
            by simp [p]
        have beq : Function.update θ p a (.downBias l k) =
            Function.update ζ p a (.downBias l k) := by
          by_cases eq : k = i
          · subst k; simp [p]
          · simp [p, Function.update_of_ne, eq, bias]
        simp only [pre, down, beq]; rw [sum k])
    change average (fun _ : Fin 1 ↦ average (fun t : Fin 1 ↦
      Real.log (∑ j, Real.exp (logits r (Function.update θ p a) sl tok t j)) -
      logits r (Function.update θ p a) sl tok t target)) = _
    rw [pred]; rfl
  change deriv (fun a ↦ f (Function.update θ p a)) (θ p) =
      deriv (fun a ↦ f (Function.update ζ p a)) (ζ p)
  rw [funext paths, bias i]

theorem holdPreactivation_bias_gradient (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (i : Channel s) :
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let held := holdPreactivation θ l (mlpPreactivation r θ l x)
    gradient f θ (.downBias l i) = gradient f held (.downBias l i) := by
  intro f x held
  apply mlp_bias_gradient_congr
  · intro p h; cases p <;> simp_all [held, holdPreactivation, owner]
  · intro k; rfl
  · dsimp only; intro k
    have pre (j) : mlpPreactivation r held l x j = mlpPreactivation r θ l x j := by
      simp [held, holdPreactivation, mlpPreactivation, affine]
    change (∑ j, θ (.down l k j) * relu (mlpPreactivation r θ l x j) ^ 2) =
          ∑ j, θ (.down l k j) * relu (mlpPreactivation r held l x j) ^ 2
    simp only [pre]

/-- On one observation, the backward hidden signal can be computed with
the selected up matrix zeroed after recording its forward preactivations.
The original matrix enters the input adjoint a second time by transposition. -/
theorem mlp_norm_gradients_of_forward_observation (r : Recipe) (θ : Weights s)
    (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (i : Channel s) :
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let y := mlpPreactivation r θ l x
    let held := holdPreactivation θ l y
    let q := fun j ↦ 2 * relu (y j) * downPull held l (fun k ↦ gradient f held (.downBias l k)) j
    let pull := ∑ j, θ (.up l j i) * q j
    gradient f θ (.shift (.mlp l) i) = pull ∧ gradient f θ (.gain (.mlp l) i) =
        standardizedInput r x i * pull := by
  intro f x y held q pull
  have bias (k) : gradient f θ (.downBias l k) = gradient f held (.downBias l k) :=
    holdPreactivation_bias_gradient r θ sl u target l k
  have h := mlp_norm_gradients r θ sl u target l i
  change gradient f θ _ = mlpInputAdjoint θ l y (fun k ↦ gradient f θ (.downBias l k)) i ∧
    gradient f θ _ = _ * mlpInputAdjoint θ l y (fun k ↦ gradient f θ (.downBias l k)) i at h
  simp_rw [bias] at h
  exact h

end JaxHPLean.Transformer.BranchSignal
