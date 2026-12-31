/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.MuP.LinearNetwork.Model
public import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# A scalar loss for a linear network on vectors

With one copy of an irreducible representation at input and output, the network
considered here multiplies the input vector by a scalar learned through `n` hidden copies.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.MuP

/-! ## Projecting the target onto the input direction -/

/-- For a nonzero input `x` and any target `y` in a real inner product space, the loss of
the network that scales `x` by its learned coefficient equals the scalar network's loss on
`(‖x‖, inner ℝ x y / ‖x‖)` plus half the squared norm of the part of `y` orthogonal to `x`. -/
theorem irrep_loss {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] {n : ℕ}
    (p : Param) (θ : Net n) {x : V} (hx : x ≠ 0) (y : V) :
    ‖(p.mult * ∑ i, (θ i).1 * (θ i).2) • x - y‖ ^ 2 / 2 =
      loss p θ (‖x‖, inner ℝ x y / ‖x‖) + (‖y‖ ^ 2 - (inner ℝ x y / ‖x‖) ^ 2) / 2 := by
  have h : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
  rw [norm_sub_sq_real, norm_smul, inner_smul_left, loss, out, mul_pow,
    Real.norm_eq_abs, sq_abs]
  simp only [conj_trivial]
  field_simp
  ring

end JaxHPLean.MuP
