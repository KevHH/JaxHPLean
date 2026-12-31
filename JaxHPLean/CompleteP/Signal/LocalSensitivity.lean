/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.Incoming

/-! Backpropagation at a whole branch, using only the model's existing coordinate
gradients. A bias perturbation reproduces any one-token change in a branch's
unscaled output. This identifies the derivative for all its parameters at once. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
variable {s : Shape} {T : ℕ}

private def injectBias (g : ResidualGroup s) (v : Channel s → ℝ) : Weights s :=
  ∑ i, v i • (Pi.single (outputBias g i) 1 : Weights s)

private theorem inject_at (g : ResidualGroup s) (v : Channel s → ℝ) (j : Channel s) :
    injectBias g v (outputBias g j) = v j := by
  simp [injectBias, Finset.sum_apply, Pi.single_apply, bias_eq, mul_ite]

private theorem inject_outside (g : ResidualGroup s) (v : Channel s → ℝ) (p : Parameter s)
    (hp : p ∉ Set.range (outputBias g)) : injectBias g v p = 0 := by
  have ne (j) : p ≠ outputBias g j := fun eq ↦ hp ⟨j, eq.symm⟩
  simp [injectBias, Finset.sum_apply, ne]

private theorem shift_branch (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (x : Stream s T)
    (g : ResidualGroup s) (v : Channel s → ℝ) (t : Fin T) (i : Channel s) :
    residualBranch r g (θ + injectBias g v) sl x t i = residualBranch r g θ sl x t i + v i /
        depthRatio r s := by
  have inner (k) : projectInput r g (θ + injectBias g v) sl x t k = projectInput r g θ sl x t k :=
    inner_ignores r g (Set.range (outputBias g)) (by rintro _ ⟨j, rfl⟩; exact Or.inl ⟨j, rfl⟩) sl
      (x := fun _ ↦ x) (fun _ _ _ ↦ rfl) t k _ _ (fun p hp ↦ by simp [inject_outside g v p hp])
  have row (k) := inject_outside g v (outputRow g i k)
      (by rintro ⟨j, eq⟩; exact bias_ne_row g i j k eq)
  simp only [branch_row, inner, Pi.add_apply, inject_at, row, add_zero]
  ring

/-- Replace the whole changed branch by the bias displacement giving exactly
its new residual output on the given token. All other weights remain fixed. -/
private theorem loss_as_bias (r : Recipe) (θ ζ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (g : ResidualGroup s) (agree : ∀ p, owner p ≠ some g → ζ p = θ p) :
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) g
    let v := rawBranch r g ζ sl x 0 - rawBranch r g θ sl x 0
    loss (B := 1) (T := 1) r ζ sl (fun _ _ ↦ u) (fun _ _ ↦ target) =
      loss (B := 1) (T := 1) r (θ + injectBias g v) sl (fun _ _ ↦ u) (fun _ _ ↦ target) := by
  let tokens := fun _ : Fin 1 ↦ u
  let x := incoming r θ sl tokens g
  let v := rawBranch r g ζ sl x 0 - rawBranch r g θ sl x 0
  have eq := logits_congr_at_group r ζ (θ + injectBias g v) sl tokens g (by
    intro p hp; have out : p ∉ Set.range (outputBias g) := by
      rintro ⟨i, rfl⟩; apply hp; cases g <;> rfl
    simp only [Pi.add_apply, inject_outside g v p out, add_zero, agree p hp]) (by
      rw [incoming_congr r ζ θ sl tokens g agree]
      funext t i; obtain rfl := Subsingleton.elim t (0 : Fin 1)
      change residualBranch r g ζ sl x 0 i = residualBranch r g (θ + injectBias g v) sl x 0 i
      rw [shift_branch]; simp only [residualBranch, v, Pi.sub_apply]; ring)
  unfold loss
  change average (fun _ : Fin 1 ↦ average (fun t : Fin 1 ↦
    Real.log (∑ j, Real.exp (logits r ζ sl tokens t j)) - logits r ζ sl tokens t target)) = _
  rw [eq]; rfl

/-- Exact local chain rule. In the full model the raw bias gradient is the
adjoint for the unscaled branch output, because the bias enters additively. -/
theorem loss_slope_at_branch (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (g : ResidualGroup s) :
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) g
    let branch := fun a ↦ rawBranch r g (groupPath g θ next a) sl x 0
    deriv (fun a ↦ f (groupPath g θ next a)) 0 = ∑ i, tangent branch i *
        gradient f θ (outputBias g i) := by
  classical
  let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) g
  let path := groupPath g θ next
  let y := fun a ↦ rawBranch r g (path a) sl x 0
  have start : path 0 = θ := by funext p; simp [path, groupPath]
  have smooth (i : Channel s) : ContDiff ℝ 1 (fun w ↦ rawBranch r g w sl x 0 i) := by
    have n site t j :=
        contDiff_normalize (θ := id) r (fun p ↦ contDiff_apply _ _ p) site (x := fun _ ↦ x t)
            (fun _ ↦ contDiff_const) j
    cases g with
    | attention l =>
      exact contDiff_attention (θ := id) (fun p ↦ contDiff_apply _ _ p) l sl (n (.attention l)) 0 i
    | mlp l => exact contDiff_mlp (θ := id) (fun p ↦ contDiff_apply _ _ p) l (n (.mlp l) 0) i
  have dy (i) : HasDerivAt (fun a ↦ y a i) (tangent y i) 0 :=
    (group_deriv g θ next ((smooth i).differentiable (by decide) θ)).differentiableAt.hasDerivAt
  let lifted := fun a ↦ θ + injectBias g (y a - y 0)
  have dz : HasDerivAt lifted (injectBias g (tangent y)) 0 := by
    apply hasDerivAt_pi.mpr; intro p
    have sum := HasDerivAt.fun_sum (u := Finset.univ) fun j _ ↦
      ((dy j).sub_const (y 0 j)).mul_const ((Pi.single (outputBias g j) 1 : Weights s) p)
    simpa only [lifted, Pi.add_apply, Pi.sub_apply, injectBias, Finset.sum_apply, Pi.smul_apply,
        smul_eq_mul] using sum.const_add (θ p)
  have z0 : lifted 0 = θ := by simp [lifted, injectBias]
  have diff : DifferentiableAt ℝ f θ := loss_differentiable r sl _ _ θ
  have fd : HasFDerivAt f (fderiv ℝ f θ) (lifted 0) := by rw [z0]; exact diff.hasFDerivAt
  have same (a) : f (path a) = f (lifted a) := by
    have eq := loss_as_bias r θ (path a) sl u target g (fun p hp ↦ by simp [path, groupPath, hp])
    simpa only [lifted, y, start, x] using eq
  change deriv (fun a ↦ f (path a)) 0 = ∑ i, tangent y i * gradient f θ (outputBias g i)
  simp_rw [same]
  change deriv (f ∘ lifted) 0 = _
  rw [(fd.comp_hasDerivAt 0 dz).deriv]
  simp only [injectBias, map_sum, map_smul, smul_eq_mul, gradient_eq_fderiv θ diff]

end JaxHPLean.Transformer.BranchSignal
