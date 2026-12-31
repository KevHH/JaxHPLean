/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Optimizers.RungeKutta
public import Mathlib.Analysis.Calculus.Deriv.CompMul
public import Mathlib.Analysis.Calculus.Deriv.Pi
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.GroupTheory.GroupAction.Quotient
public import Mathlib.Topology.Algebra.Module.FiniteDimension
public import Mathlib.MeasureTheory.Measure.Map

/-!
# Training with linear constraints on the parameters

A linear map sends free parameters to the weights a model uses. We follow those
weights through explicit Runge–Kutta steps, including rescaling and tying along
group orbits. Nothing here is about a network: the field, the constraint and the
method are arbitrary.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.Constrained
open RungeKutta MeasureTheory Filter

/-! ## Training with linear constraints -/

section
variable {E E' F : Type*} [AddCommGroup E] [Module ℝ E] [AddCommGroup E'] [Module ℝ E']
  [AddCommGroup F] [Module ℝ F]

/-- **Constrained training factors through the constraint.** If the field of the free
parameters depends on them only through the weights `A θ`, training them moves the weights
exactly as training the weights with the field `A ∘ P t`, for any explicit Runge–Kutta
method. `P t` may be any map, linear or not, and may change with `t`. -/
theorem constrained_factor (T : Tableau) (A : E →ₗ[ℝ] F) (P : ℕ → F → E) (θ : E) (t : ℕ) :
    A (run T (fun t θ ↦ P t (A θ)) θ t) = run T (fun t w ↦ A (P t w)) (A θ) t := by
  symm
  exact run_map A T (fun _ _ ↦ rfl) θ t

/-- For linear maps `A`, `M` and `B`, training the free parameters with the field
`-M (B (g t (A θ)))` moves the weights `A θ` exactly as training them directly with
preconditioner `A M B`. This holds for any backward pass `g` and explicit Runge–Kutta method. -/
theorem constrained_run (T : Tableau) (A : E →ₗ[ℝ] F) (M : E →ₗ[ℝ] E) (B : F →ₗ[ℝ] E)
    (g : ℕ → F → F) (θ : E) (t : ℕ) :
    A (run T (fun t θ ↦ -(M (B (g t (A θ))))) θ t) =
      run T (fun t w ↦ -((A ∘ₗ M ∘ₗ B) (g t w))) (A θ) t := by
  simpa only [map_neg, LinearMap.comp_apply] using
    constrained_factor T A (fun t w ↦ -(M (B (g t w)))) θ t

/-- Two linear constraints with the same preconditioner and initial weight law give the
same weight law after any number of steps with the same method and backward pass. Both
parameter-to-weight maps and the resulting map from initial to final weights must be measurable. -/
theorem same_law [MeasurableSpace E] [MeasurableSpace E'] [MeasurableSpace F] (T : Tableau)
    {A : E →ₗ[ℝ] F} {M : E →ₗ[ℝ] E} {B : F →ₗ[ℝ] E} {A' : E' →ₗ[ℝ] F} {M' : E' →ₗ[ℝ] E'}
    {B' : F →ₗ[ℝ] E'} {μ : Measure E} {μ' : Measure E'} (hA : Measurable A) (hA' : Measurable A')
    (rate : A ∘ₗ M ∘ₗ B = A' ∘ₗ M' ∘ₗ B') (init : μ.map A = μ'.map A') (g : ℕ → F → F) (t : ℕ)
    (hm : Measurable fun w ↦ run T (fun t w ↦ -((A ∘ₗ M ∘ₗ B) (g t w))) w t) :
    μ.map (fun θ ↦ A (run T (fun t θ ↦ -(M (B (g t (A θ))))) θ t)) =
      μ'.map (fun θ ↦ A' (run T (fun t θ ↦ -(M' (B' (g t (A' θ))))) θ t)) := by
  simp_rw [constrained_run]
  rw [← rate]
  change μ.map ((fun w ↦ run T (fun t w ↦ -((A ∘ₗ M ∘ₗ B) (g t w))) w t) ∘ A) =
    μ'.map ((fun w ↦ run T (fun t w ↦ -((A ∘ₗ M ∘ₗ B) (g t w))) w t) ∘ A')
  rw [← Measure.map_map hm hA, ← Measure.map_map hm hA', init]

/-- The same for every explicit Runge–Kutta method with one final weight per stage whose
final weights do not sum to zero: agreement after one step for every constant backward pass
forces equal preconditioners. -/
theorem rate_necessary_of {A : E →ₗ[ℝ] F} {M : E →ₗ[ℝ] E} {B : F →ₗ[ℝ] E} {A' : E' →ₗ[ℝ] F}
    {M' : E' →ₗ[ℝ] E'} {B' : F →ₗ[ℝ] E'} (T : Tableau) (hb : T.b.length = T.a.length)
    (hs : T.b.sum ≠ 0) (θ : E) (θ' : E') (start : A θ = A' θ')
    (h : ∀ c : F, A (run T (fun _ _θ ↦ -(M (B c))) θ 1) =
      A' (run T (fun _ _θ ↦ -(M' (B' c))) θ' 1)) :
    A ∘ₗ M ∘ₗ B = A' ∘ₗ M' ∘ₗ B' := by
  ext c
  have hs' : (T.b.sum : ℝ) ≠ 0 := by exact_mod_cast hs
  apply smul_right_injective F hs'
  simpa [run, step_const T hb, start] using h c
end

/-! ## Tying weights along group orbits -/

open scoped Classical

variable {J : Type*}

/-- The partial derivative of the loss in weight `i`, holding the rest fixed.
It equals `lineDeriv ℝ ℓ w (Pi.single i 1)`. -/
def partialDeriv (ℓ : (J → ℝ) → ℝ) (w : J → ℝ) (i : J) : ℝ :=
  deriv (fun t ↦ ℓ (Function.update w i t)) (w i)

/-- Training field with one rate per weight. -/
def field (ℓ : (J → ℝ) → ℝ) (η : J → ℝ) (w : J → ℝ) : J → ℝ :=
  fun i ↦ -(η i * partialDeriv ℓ w i)

variable {I Γ : Type*} [Group Γ] [MulAction Γ I]

/-- The orbits of weights, one free parameter each. -/
abbrev Orb (Γ I : Type*) [Group Γ] [MulAction Γ I] := MulAction.orbitRel.Quotient Γ I

/-- Tie the weights along the orbits. -/
def tie : (Orb Γ I → ℝ) →ₗ[ℝ] (I → ℝ) where
  toFun θ i := θ (Quotient.mk'' i)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- The weights of one orbit in a finite index set. -/
def fiber [Fintype I] (o : Orb Γ I) : Finset I := Finset.univ.filter fun i ↦ Quotient.mk'' i = o

/-- The number of weights sharing one parameter in a finite index set. -/
def mult [Fintype I] (o : Orb Γ I) : ℕ := (fiber o).card

/-- At tied weights an invariant loss has the same partial derivative along each orbit. -/
theorem partialDeriv_smul {ℓ : (I → ℝ) → ℝ} (inv : ∀ (g : Γ) w, ℓ (fun i ↦ w (g • i)) = ℓ w)
    (θ : Orb Γ I → ℝ) (g : Γ) (i : I) :
    partialDeriv ℓ (tie θ) (g • i) = partialDeriv ℓ (tie θ) i := by
  have fixed : tie θ (g • i) = tie θ i := congrArg θ (Quotient.sound' ⟨g, rfl⟩)
  rw [partialDeriv, partialDeriv, fixed]
  congr 1
  funext t
  rw [← inv g]
  congr 1
  funext j
  by_cases hj : j = i
  · subst hj; simp
  · have : g • j ≠ g • i := fun h ↦ hj (smul_left_cancel g h)
    rw [Function.update_of_ne this, Function.update_of_ne hj]
    exact congrArg θ (Quotient.sound' ⟨g, rfl⟩)

/-- At a differentiable point in finite dimensions, each partial derivative is the
derivative on a basis vector. -/
private theorem partialDeriv_eq [Fintype J] {ℓ : (J → ℝ) → ℝ} {w : J → ℝ}
    (hd : DifferentiableAt ℝ ℓ w) (i : J) : partialDeriv ℓ w i = fderiv ℝ ℓ w (Pi.single i 1) := by
  have hd' : HasFDerivAt ℓ (fderiv ℝ ℓ w) (Function.update w i (w i)) := by
    rw [Function.update_eq_self]; exact hd.hasFDerivAt
  exact (hd'.comp_hasDerivAt (w i) (hasDerivAt_update w i (w i))).deriv

variable [Fintype I]

/-- For a differentiable invariant loss on finitely many weights, the partial derivative in a shared
parameter is the orbit size times the common partial derivative of the weights in that orbit. -/
theorem partialDeriv_tie {ℓ : (I → ℝ) → ℝ} (hd : ∀ θ : Orb Γ I → ℝ, DifferentiableAt ℝ ℓ (tie θ))
    (inv : ∀ (g : Γ) w, ℓ (fun i ↦ w (g • i)) = ℓ w) (θ : Orb Γ I → ℝ) (i : I) :
    partialDeriv (fun θ ↦ ℓ (tie θ)) θ (Quotient.mk'' i) =
      mult (Quotient.mk'' i : Orb Γ I) * partialDeriv ℓ (tie θ) i := by
  let L := LinearMap.toContinuousLinearMap (tie (Γ := Γ) (I := I))
  have hc : fderiv ℝ (fun θ ↦ ℓ (tie θ)) θ = (fderiv ℝ ℓ (tie θ)).comp L :=
    ((hd _).hasFDerivAt.comp θ L.hasFDerivAt).fderiv
  have hL : DifferentiableAt ℝ (fun θ ↦ ℓ (tie θ)) θ := (hd _).comp θ L.differentiableAt
  rw [partialDeriv_eq hL, hc]
  have e (d : DecidableEq (Orb Γ I)) :
      L (@Pi.single (Orb Γ I) (fun _ ↦ ℝ) _ d (Quotient.mk'' i) 1) =
        ∑ j ∈ fiber (Quotient.mk'' i : Orb Γ I), Pi.single j (1 : ℝ) := by
    funext k
    change @Pi.single (Orb Γ I) (fun _ ↦ ℝ) _ d (Quotient.mk'' i) 1 (Quotient.mk'' k) = _
    rw [Finset.sum_apply]
    simp only [fiber, Pi.single_apply, Finset.sum_ite_eq, Finset.mem_filter,
      Finset.mem_univ, true_and]
  have same : ∀ j ∈ fiber (Quotient.mk'' i : Orb Γ I),
      fderiv ℝ ℓ (tie θ) (Pi.single j 1) = partialDeriv ℓ (tie θ) i := by
    intro j hj
    obtain ⟨g, rfl⟩ := Quotient.exact' (Finset.mem_filter.mp hj).2
    rw [← partialDeriv_eq (hd _), partialDeriv_smul inv]
  rw [ContinuousLinearMap.comp_apply, e, map_sum, Finset.sum_congr rfl same, Finset.sum_const,
    nsmul_eq_mul, mult]

/-- For differentiable invariant losses on finitely many weights, tied training agrees
with untied training from the same tied weights with each orbit's rate multiplied by its
size. This holds after any number of steps of any explicit Runge–Kutta method. -/
theorem tied_training (T : Tableau) {ℓ : ℕ → (I → ℝ) → ℝ}
    (hd : ∀ t (θ : Orb Γ I → ℝ), DifferentiableAt ℝ (ℓ t) (tie θ))
    (inv : ∀ t (g : Γ) w, ℓ t (fun i ↦ w (g • i)) = ℓ t w)
    (η : Orb Γ I → ℝ) (θ : Orb Γ I → ℝ) (t : ℕ) :
    run T (fun t ↦ field (ℓ t)
        fun i ↦ mult (Quotient.mk'' i : Orb Γ I) * η (Quotient.mk'' i)) (tie θ) t =
      tie (run T (fun t ↦ field (fun θ ↦ ℓ t (tie θ)) η) θ t) := by
  refine run_map tie T (fun t θ ↦ ?_) θ t
  funext i
  change _ = -(η (Quotient.mk'' i) * partialDeriv (fun θ ↦ ℓ t (tie θ)) θ (Quotient.mk'' i))
  rw [partialDeriv_tie (hd t) (inv t), field]
  ring

/-! ## Gradients of constrained weights -/

omit [Fintype I] in
/-- **The backward pass of a constraint is its transpose.** At free parameters `θ` where the
loss is differentiable at the weights `A θ`, the partial derivative of the constrained loss in
parameter `a` is the sum over weights of the entry of `A` times the partial derivative in that
weight. -/
theorem partialDeriv_comp {K : Type*} [Fintype J] [Fintype K] (A : (K → ℝ) →ₗ[ℝ] (J → ℝ))
    {ℓ : (J → ℝ) → ℝ} {θ : K → ℝ} (hd : DifferentiableAt ℝ ℓ (A θ)) (a : K) :
    partialDeriv (fun θ ↦ ℓ (A θ)) θ a = ∑ i, A (Pi.single a 1) i * partialDeriv ℓ (A θ) i := by
  have hc : HasFDerivAt (fun θ ↦ ℓ (A θ))
      ((fderiv ℝ ℓ (A θ)).comp A.toContinuousLinearMap) θ :=
    hd.hasFDerivAt.comp θ A.toContinuousLinearMap.hasFDerivAt
  have expand (v : J → ℝ) : v = ∑ i, v i • Pi.single i (1 : ℝ) := by
    funext j
    simp [Finset.sum_apply, Pi.single_apply]
  rw [partialDeriv_eq hc.differentiableAt, hc.fderiv, ContinuousLinearMap.comp_apply,
    expand (A.toContinuousLinearMap _), map_sum]
  simp only [map_smul, smul_eq_mul, partialDeriv_eq hd, LinearMap.coe_toContinuousLinearMap']

omit [Fintype I] in
/-- **Gradient training of constrained weights.** Training the free parameters `θ` of a loss
`ℓ t ∘ A` by gradient descent with rates `η`, under any explicit Runge–Kutta method, moves the
weights `A θ` exactly as preconditioned training of the weights: the field at `w` is minus
`A diag(η) Aᵀ` applied to the partial derivatives of `ℓ t` at `w`. Only differentiability at weights
in the image of `A` is assumed. No symmetry of the loss is needed: for tied weights `A` is `tie`
and `Aᵀ` sums over each orbit. -/
theorem gradient_constrained_training {K : Type*} [Fintype J] [Fintype K] (T : Tableau)
    (A : (K → ℝ) →ₗ[ℝ] (J → ℝ)) {ℓ : ℕ → (J → ℝ) → ℝ}
    (hd : ∀ t θ, DifferentiableAt ℝ (ℓ t) (A θ)) (η : K → ℝ) (θ : K → ℝ) (t : ℕ) :
    A (run T (fun t ↦ field (fun θ ↦ ℓ t (A θ)) η) θ t) =
      run T (fun t w ↦ -(A fun a ↦ η a * ∑ i, A (Pi.single a 1) i * partialDeriv (ℓ t) w i))
        (A θ) t := by
  unfold field
  simp_rw [partialDeriv_comp A (hd _ _)]
  simpa only [map_neg] using! constrained_factor T A
    (fun t w ↦ -(fun a ↦ η a * ∑ i, A (Pi.single a 1) i * partialDeriv (ℓ t) w i)) θ t

omit [Fintype I] in
/-- Tied training cannot drop the invariance: for the loss `w ↦ w 0` on two weights tied by
swapping them, one Euler step of tied training differs from untied training with the rate
multiplied by the orbit size. -/
theorem tied_training_needs_invariance :
    ∃ ℓ : (Fin 2 → ℝ) → ℝ, Differentiable ℝ ℓ ∧
      run euler (fun _ ↦ field ℓ fun i ↦
          mult (Γ := Equiv.Perm (Fin 2)) (Quotient.mk'' i : Orb (Equiv.Perm (Fin 2)) (Fin 2)) *
            (1 : ℝ)) (tie (Γ := Equiv.Perm (Fin 2)) fun _ ↦ 0) 1 ≠
        tie (Γ := Equiv.Perm (Fin 2))
          (run euler (fun _ ↦ field (fun θ ↦ ℓ (tie (Γ := Equiv.Perm (Fin 2)) θ)) fun _ ↦ 1)
            (fun _ ↦ 0) 1) := by
  refine ⟨fun w ↦ w 0, by fun_prop, fun h ↦ ?_⟩
  have same : (Quotient.mk'' (0 : Fin 2) : Orb (Equiv.Perm (Fin 2)) (Fin 2)) =
      Quotient.mk'' (1 : Fin 2) :=
    Quotient.sound' ⟨Equiv.swap 0 1, Equiv.swap_apply_right _ _⟩
  have e := congrFun h 1
  simp [run, euler_step, field, partialDeriv, tie, same] at e

end JaxHPLean.Constrained
