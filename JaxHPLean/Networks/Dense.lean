/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.DenseSyntax
public import JaxHPLean.Foundations.Vectors
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Algebra.BigOperators.Field

/-! Real-valued semantics of the dense-chain IR of `IR/DenseSyntax.lean`. -/

@[expose] public section

namespace JaxHPLean.FC

noncomputable section

/-- The factor `√n ^ e` that an exponent `e` of the IR stands for at width `n`. -/
def scale (e : Int) (n : Nat) : ℝ := Real.sqrt n ^ e

/-- The activation as a real function: the identity, or ReLU `x ↦ max x 0`. -/
def Activation.eval : Activation → ℝ → ℝ
  | .identity => id
  | .relu => JaxHPLean.relu

/-- Matrices use (output,input) order. Only the bounded indices are read. -/
def Layer.eval (l : Layer) (n : Nat) (w : Nat → Nat → ℝ) (x : Nat → ℝ) : Nat → ℝ :=
  fun i ↦ if i < l.output.size n then
    l.activation.eval (scale l.forward n *
      ∑ j : Fin (l.input.size n), w i j * x j)
  else 0

/-- The output at width `n` of the chain, read as the layers from number `k` on of a larger
network, so that its `j`-th layer uses the matrix `weights (k + j)`. -/
def evalFrom (n : Nat) (weights : Nat → Nat → Nat → ℝ) :
    Nat → Network → (Nat → ℝ) → (Nat → ℝ)
  | _, [], x => x
  | k, l :: ls, x => evalFrom n weights (k + 1) ls (l.eval n (weights k) x)

/-- The output of the chain `net` at width `n` on input `x`, where layer `k` uses the matrix
`weights k`, indexed (output, input). -/
def eval (net : Network) (n : Nat) (weights : Nat → Nat → Nat → ℝ)
    (x : Nat → ℝ) : Nat → ℝ := evalFrom n weights 0 net x

/-- Every dense chain sends the zero input to zero, for any weights and starting layer. -/
theorem evalFrom_zero (n : Nat) (weights : Nat → Nat → Nat → ℝ) (k : Nat) (net : Network) :
    evalFrom n weights k net (fun _ ↦ 0) = fun _ ↦ 0 := by
  induction net generalizing k with
  | nil => rfl
  | cons l ls ih =>
    have hl : l.eval n (weights k) (fun _ ↦ 0) = fun _ ↦ 0 := by
      funext i
      simp [Layer.eval]
      cases l.activation <;> simp [Activation.eval, JaxHPLean.relu]
    rw [evalFrom, hl, ih]

end
end JaxHPLean.FC
