/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Positivity

/-! Explicit sums avoid the sup norm on `Fin n → ℝ`. The useful network statements
require positive width; the algebraic identities also hold at width zero. -/

@[expose] public section

noncomputable section

namespace JaxHPLean

/-- A vector of `n` real coordinates, such as the activations of a layer of width `n`. -/
abbrev Vec (n : ℕ) := Fin n → ℝ

/-- A residual update: the stream `x` plus `a` times the branch output `b`. -/
def residual {n : ℕ} (a : ℝ) (x b : Vec n) : Vec n := fun i ↦ x i + a * b i

/-- The rectified linear unit `x ↦ max x 0`. -/
def relu (x : ℝ) : ℝ := max x 0

theorem relu_sq_split (x : ℝ) : relu x ^ 2 + relu (-x) ^ 2 = x ^ 2 := by
  unfold relu
  rcases le_total 0 x with h | h
  · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
    ring
  · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]
    ring

end JaxHPLean
