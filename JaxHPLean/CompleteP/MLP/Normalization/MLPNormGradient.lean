/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.MLPRemainder
public import JaxHPLean.CompleteP.Signal.LocalSensitivity

/-! Backpropagate the singleton loss through a squared-ReLU MLP to its learned
input normalization. This expresses the observed fourth-moment statistic in
terms of the original weights and the loss adjoint at the branch output. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix
variable {s : Shape}

/-- The input coordinate before applying the learned gain and shift. -/
def standardizedInput (r : Recipe) (x : Channel s → ℝ) (i : Channel s) :=
  LayerNorm.center x i / Real.sqrt (average (fun k ↦ LayerNorm.center x k ^ 2) + r.normEps)

/-- Transpose the two affine maps, with the squared-ReLU derivative between
them. The output adjoint b includes the loss, downstream layers and depth multiplier. -/
def mlpInputAdjoint (θ : Weights s) (l : Layer s) (y : Hidden s → ℝ) (b : Channel s → ℝ)
    (i : Channel s) :=
  ∑ j, θ (.up l j i) * ((2 * relu (y j)) * downPull θ l b j)

/-- The loss gradient in a gain (`gain`) or shift of the MLP's input normalization at
coordinate `i`. It is the standardized input (for a gain) or one (for a shift) times the MLP input
adjoint of the output-bias gradient. -/
private theorem norm_gradient (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s)
    (l : Layer s) (i : Channel s) (gain : Bool) :
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let p := if gain then Parameter.gain (.mlp l) i else Parameter.shift (.mlp l) i
    let factor := if gain then standardizedInput r x i else 1
    gradient f θ p = factor * mlpInputAdjoint θ l (mlpPreactivation r θ l x)
        (fun k ↦ gradient f θ (.downBias l k)) i := by
  classical
  intro f x p factor
  let g := ResidualGroup.mlp l
  let next : Weights s := θ + Pi.single p 1
  let d := groupDirection g θ next
  have own : owner p = some g := by cases gain <;> rfl
  have dir : d = Pi.single p 1 := by
    ext q
    by_cases e : q = p
    · subst q; simp [d, groupDirection, next, own]
    · simp [d, groupDirection, next, Pi.single_eq_of_ne e]
  let path := groupPath g θ next
  have atp (a : ℝ) (q : Parameter s) : path a q = θ q + a * ((Pi.single p 1 : Weights s) q) := by
    have h := congrFun dir q
    simp only [d, groupDirection] at h
    rw [← h]; by_cases e : owner q = some g <;> simp [path, groupPath, e]
  have zeq (a : ℝ) (k : Channel s) : normalize r (path a) (.mlp l) x k =
      normalize r θ (.mlp l) x k + a * (if k = i then factor else 0) := by
    by_cases eq : k = i
    · subst k
      cases gain <;> simp [normalize, atp, p, factor, standardizedInput, LayerNorm.center] <;> ring
    · cases gain <;> simp [normalize, atp, p, eq]
  have up (a : ℝ) (j k) : path a (.up l j k) = θ (.up l j k) := by cases gain <;> simp [atp, p]
  have ub (a : ℝ) (j) : path a (.upBias l j) = θ (.upBias l j) := by cases gain <;> simp [atp, p]
  have down (a : ℝ) (k j) : path a (.down l k j) = θ (.down l k j) :=
      by cases gain <;> simp [atp, p]
  have db (a : ℝ) (k) : path a (.downBias l k) = θ (.downBias l k) :=
      by cases gain <;> simp [atp, p]
  let y := mlpPreactivation r θ l x
  let v := fun j ↦ θ (.up l j i) * factor
  have pre (a : ℝ) (j) : mlpPreactivation r (path a) l x j = y j + a * v j := by
    simp only [y, mlpPreactivation, affine, ub, up, zeq, mul_add, Finset.sum_add_distrib, mul_ite,
      mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true, v]
    ring
  let b := fun k ↦ gradient f θ (.downBias l k)
  let raw := fun a ↦ rawBranch r g (path a) sl (incoming r θ sl (fun _ : Fin 1 ↦ u) g) 0
  have slope (k) : tangent raw k = ∑ j, θ (.down l k j) * (2 * relu (y j) * v j) := by
    have dz (j) : HasDerivAt (fun a : ℝ ↦ y j + a * v j) (v j) 0 := by
      simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (v j)).const_add (y j)
    have act (j) : HasDerivAt (fun a : ℝ ↦ relu (y j + a * v j) ^ 2) (2 * relu (y j) * v j) 0 := by
      have gate : HasDerivAt (fun z ↦ relu z ^ 2) (2 * relu (y j)) (y j + 0 * v j) :=
          by simpa using reluSq_deriv (y j)
      exact gate.comp 0 (dz j)
    have hd := (HasDerivAt.fun_sum (u := Finset.univ) (fun j _ ↦
        (act j).const_mul (θ (.down l k j)))).const_add (θ (.downBias l k))
    have formula (a) : raw a k =
        θ (.downBias l k) + ∑ j, θ (.down l k j) * relu (y j + a * v j) ^ 2 := by
      change path a (.downBias l k) + ∑ j, path a (.down l k j) *
          relu (mlpPreactivation r (path a) l x j) ^ 2 = _
      simp only [db, down, pre]
    simp only [tangent, formula]; simpa [Function.comp_def] using hd.deriv
  have chain := loss_slope_at_branch r θ next sl u target g
  have fd := loss_differentiable (B := 1) (T := 1) r sl (fun _ _ ↦ u) (fun _ _ ↦ target) θ
  have fp := (group_deriv g θ next (f := f) fd).deriv
  change deriv (fun a ↦ f (path a)) 0 = fderiv ℝ f θ d at fp
  change deriv (fun a ↦ f (path a)) 0 = ∑ k, tangent raw k * b k at chain
  rw [gradient_eq_fderiv θ fd, ← dir, ← fp, chain]
  simp only [slope, Finset.sum_mul, mlpInputAdjoint, downPull, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl; intro j _
  apply Finset.sum_congr rfl; intro k _
  dsimp only [v, b]; ring

/-- Actual singleton gradients of both normalization tensors at any layer,
for any finite weights, input token, target and vocabulary. -/
theorem mlp_norm_gradients (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (i : Channel s) :
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let g := mlpInputAdjoint θ l (mlpPreactivation r θ l x)
        (fun k ↦ gradient f θ (.downBias l k)) i
    gradient f θ (.shift (.mlp l) i) = g ∧ gradient f θ (.gain (.mlp l) i) =
        standardizedInput r x i * g := by
  exact ⟨by simpa using norm_gradient r θ sl u target l i false,
    norm_gradient r θ sl u target l i true⟩

end JaxHPLean.Transformer.BranchSignal
