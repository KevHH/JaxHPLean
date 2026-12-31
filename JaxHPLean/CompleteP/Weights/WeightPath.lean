/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.MLPRemainder
public import JaxHPLean.CompleteP.Signal.Incoming
public import JaxHPLean.CompleteP.Signal.LocalSensitivity

/-! The four weight tensors of one MLP: both matrices and both biases, with
the input LayerNorm of the branch held fixed. Along any segment in these
tensors the branch output is explicit, and so are its tangent and its Taylor
remainder. The same formula gives the loss gradient of every such weight. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
variable {s : Shape}

/-- Take the new value of every parameter except LayerNorm gains and shifts. -/
def keepNorm (θ next : Weights s) : Weights s
  | .gain site i => θ (.gain site i)
  | .shift site i => θ (.shift site i)
  | p => next p

/-- Change of a hidden preactivation when the up matrix and up bias move from `θ` to `next`. -/
def preMove (r : Recipe) (θ next : Weights s) (l : Layer s) (x : Channel s → ℝ) (j : Hidden s) :=
  next (.upBias l j) - θ (.upBias l j) + ∑ i, (next (.up l j i) - θ (.up l j i)) *
      normalize r θ (.mlp l) x i

/-- The branch output along a segment that leaves the input LayerNorm fixed. -/
theorem weight_path (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ) (x : Stream s 1)
    (l : Layer s)
    (gain : ∀ i, next (.gain (.mlp l) i) = θ (.gain (.mlp l) i))
    (shift : ∀ i, next (.shift (.mlp l) i) = θ (.shift (.mlp l) i)) (a : ℝ) (k : Channel s) :
    rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0 k =
      θ (.downBias l k) + a * (next (.downBias l k) - θ (.downBias l k)) +
        ∑ j, (θ (.down l k j) + a * (next (.down l k j) - θ (.down l k j))) *
          relu (mlpPreactivation r θ l (x 0) j + a * preMove r θ next l (x 0) j) ^ 2 := by
  let p := groupPath (.mlp l) θ next a
  have pg (q : Parameter s) (hq : owner q = some (.mlp l)) : p q = θ q + a * (next q - θ q) := by
    simp [p, groupPath, hq]
  have zeq : normalize r p (.mlp l) (x 0) = normalize r θ (.mlp l) (x 0) := by
    funext i
    simp only [normalize, pg (.gain (.mlp l) i) rfl, pg (.shift (.mlp l) i) rfl, gain, shift,
        sub_self, mul_zero, add_zero]
  have pre (j) : mlpPreactivation r p l (x 0) j =
      mlpPreactivation r θ l (x 0) j + a * preMove r θ next l (x 0) j := by
    simp only [mlpPreactivation, affine, zeq, pg (.upBias l j) rfl, pg (.up l j _) rfl, preMove,
        add_mul,
      Finset.sum_add_distrib, mul_add, Finset.mul_sum]
    have assoc (i : Channel s) : a * (next (.up l j i) - θ (.up l j i)) * normalize r θ (.mlp l)
        (x 0) i =
        a * ((next (.up l j i) - θ (.up l j i)) * normalize r θ (.mlp l) (x 0) i) := by ring
    simp only [assoc]; ring
  change p (.downBias l k) + ∑ j, p (.down l k j) * relu (mlpPreactivation r p l (x 0) j) ^ 2 = _
  simp only [pre, pg (.downBias l k) rfl, pg (.down l k _) rfl]

/-- Tangent and Taylor remainder of the branch output along such a segment.
The remainder pairs the old down matrix with the gate remainder and the
change of the down matrix with the whole gate change. -/
theorem weight_response (r : Recipe) (θ next : Weights s) (sl : Fin s.heads → ℝ) (x : Stream s 1)
    (l : Layer s)
    (gain : ∀ i, next (.gain (.mlp l) i) = θ (.gain (.mlp l) i))
    (shift : ∀ i, next (.shift (.mlp l) i) = θ (.shift (.mlp l) i)) (k : Channel s) :
    let f := fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ next a) sl x 0
    let y := mlpPreactivation r θ l (x 0)
    let v := preMove r θ next l (x 0)
    tangent f k = next (.downBias l k) - θ (.downBias l k) +
        ∑ j, ((next (.down l k j) - θ (.down l k j)) * relu (y j) ^ 2 + θ (.down l k j) *
            (2 * relu (y j) * v j)) ∧
      remainder f k = ∑ j, (θ (.down l k j) * (relu (y j + v j) ^ 2 - relu (y j) ^ 2 - 2 *
          relu (y j) * v j) +
        (next (.down l k j) - θ (.down l k j)) * (relu (y j + v j) ^ 2 - relu (y j) ^ 2)) := by
  intro f y v
  have formula (a) := weight_path r θ next sl x l gain shift a k
  have act (j) : HasDerivAt (fun a : ℝ ↦ relu (y j + a * v j) ^ 2) (2 * relu (y j) * v j) 0 := by
    have dz : HasDerivAt (fun a : ℝ ↦ y j + a * v j) (v j) 0 := by
      simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (v j)).const_add (y j)
    have gate : HasDerivAt (fun z ↦ relu z ^ 2) (2 * relu (y j)) (y j + 0 * v j) :=
        by simpa using reluSq_deriv (y j)
    exact gate.comp 0 dz
  have lin (j) : HasDerivAt (fun a : ℝ ↦ θ (.down l k j) + a *
      (next (.down l k j) - θ (.down l k j)))
      (next (.down l k j) - θ (.down l k j)) 0 := by
    simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (next (.down l k j) -
        θ (.down l k j))).const_add (θ (.down l k j))
  have bias : HasDerivAt (fun a : ℝ ↦ θ (.downBias l k) + a *
      (next (.downBias l k) - θ (.downBias l k)))
      (next (.downBias l k) - θ (.downBias l k)) 0 := by
    simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (next (.downBias l k) -
        θ (.downBias l k))).const_add (θ (.downBias l k))
  have total := bias.fun_add (HasDerivAt.fun_sum (u := Finset.univ) (fun j _ ↦
      (lin j).fun_mul (act j)))
  have tan : tangent f k = next (.downBias l k) - θ (.downBias l k) +
      ∑ j, ((next (.down l k j) - θ (.down l k j)) * relu (y j) ^ 2 + θ (.down l k j) *
          (2 * relu (y j) * v j)) := by
    simp only [tangent, f, formula]
    rw [total.deriv]
    simp only [zero_mul, add_zero]
  refine ⟨tan, ?_⟩
  simp only [remainder, netChange, tan]
  simp only [f, formula, one_mul, zero_mul, add_zero]
  have split : ∀ A B C D E : ℝ, A + B + C - (A + D) - (B + E) = C - D - E := fun _ _ _ _ _ ↦
      by ring
  rw [split, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl; intro j _; ring

/-- For one token, the loss gradient in any coordinate of an MLP pairs the
output-bias gradients with the branch tangent of that coordinate. -/
private theorem coordinate_gradient (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s)
    (l : Layer s) (p : Parameter s) (own : owner p = some (.mlp l)) :
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    let raw := fun a ↦ rawBranch r (.mlp l) (groupPath (.mlp l) θ (θ + Pi.single p 1) a) sl
      (incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l)) 0
    gradient f θ p = ∑ k, tangent raw k * gradient f θ (.downBias l k) := by
  classical
  intro f raw
  let g := ResidualGroup.mlp l
  let next : Weights s := θ + Pi.single p 1
  have dir : groupDirection g θ next = Pi.single p 1 := by
    ext q
    by_cases e : q = p
    · subst q; simp [groupDirection, next, own, g]
    · simp [groupDirection, next, Pi.single_eq_of_ne e]
  have chain := loss_slope_at_branch r θ next sl u target g
  have fd := loss_differentiable (B := 1) (T := 1) r sl (fun _ _ ↦ u) (fun _ _ ↦ target) θ
  have fp := (group_deriv g θ next (f := f) fd).deriv
  rw [gradient_eq_fderiv θ fd, ← dir, ← fp]
  exact chain

/-- Loss gradients of the two matrices and the up bias of an MLP on one
token, at arbitrary weights. `b` is the gradient in the output biases, and
`A` is the gradient in the hidden preactivations. -/
theorem weight_gradients (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s) :
    let f := fun w ↦ loss (B := 1) (T := 1) r w sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let y := mlpPreactivation r θ l x
    let b := fun k ↦ gradient f θ (.downBias l k)
    let A := fun j ↦ 2 * relu (y j) * downPull θ l b j
    (∀ k j, gradient f θ (.down l k j) = b k * relu (y j) ^ 2) ∧
    (∀ j, gradient f θ (.upBias l j) = A j) ∧
    (∀ j i, gradient f θ (.up l j i) = A j * normalize r θ (.mlp l) x i) := by
  classical
  intro f x y b A
  let st := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l)
  refine ⟨fun k₀ j₀ ↦ ?_, fun j₀ ↦ ?_, fun j₀ i₀ ↦ ?_⟩
  · have cg := coordinate_gradient r θ sl u target l (.down l k₀ j₀) rfl
    have tr (k) :=
        (weight_response r θ (θ + Pi.single (.down l k₀ j₀) 1) sl st l (by simp) (by simp) k).1
    have pm (j) : preMove r θ (θ + Pi.single (.down l k₀ j₀) 1) l (st 0) j = 0 := by simp [preMove]
    dsimp only [st] at tr pm cg
    rw [cg]; simp only [tr, pm, mul_zero, add_zero, Pi.add_apply, add_sub_cancel_left]
    simp [Pi.single_apply, b, y, x, f, ite_and, mul_comm]
  · have cg := coordinate_gradient r θ sl u target l (.upBias l j₀) rfl
    have tr (k) :=
        (weight_response r θ (θ + Pi.single (.upBias l j₀) 1) sl st l (by simp) (by simp) k).1
    have pm (j) : preMove r θ (θ + Pi.single (.upBias l j₀) 1) l (st 0) j = if j =
        j₀ then 1 else 0 := by
      simp [preMove, Pi.single_apply]
    dsimp only [st] at tr pm cg
    rw [cg]; simp only [tr, pm, Pi.add_apply, add_sub_cancel_left]
    simp [A, downPull, b, y, x, f, Finset.mul_sum, mul_comm, mul_left_comm]
    exact Finset.sum_congr rfl fun _ _ ↦ by ring
  · have cg := coordinate_gradient r θ sl u target l (.up l j₀ i₀) rfl
    have tr (k) :=
        (weight_response r θ (θ + Pi.single (.up l j₀ i₀) 1) sl st l (by simp) (by simp) k).1
    have pm (j) : preMove r θ (θ + Pi.single (.up l j₀ i₀) 1) l (st 0) j =
        if j = j₀ then normalize r θ (.mlp l) (st 0) i₀ else 0 := by
      by_cases e : j = j₀
      · subst j; simp [preMove, Pi.single_apply]
      · simp [preMove, e]
    dsimp only [st] at tr pm cg
    rw [cg]; simp only [tr, pm, Pi.add_apply, add_sub_cancel_left]
    simp [A, downPull, b, y, x, f, Finset.mul_sum, mul_comm, mul_left_comm]
    exact Finset.sum_congr rfl fun _ _ ↦ by ring

end JaxHPLean.Transformer.BranchSignal
