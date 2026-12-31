/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Ring

/-! Bias-corrected AdamW in raw parameter coordinates. The time index counts
completed updates. Epsilon is outside the square root. Decay acts on the raw
weight separately from the gradient. All arithmetic is over the reals. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.AdamW

/-- The AdamW state of one scalar parameter: the raw weight and the running averages of its
gradient and of its squared gradient. -/
structure State where
  /-- The raw weight. -/
  weight : ℝ
  /-- The running average of the gradient, without bias correction. -/
  first : ℝ
  /-- The running average of the squared gradient, without bias correction. -/
  second : ℝ

/-- The hyperparameters of a parameter group: learning rate, the `ε` added outside the square
root, and the decoupled weight decay. -/
structure Group where
  /-- The learning rate. -/
  rate : ℝ
  /-- The `ε` added outside the square root. -/
  epsilon : ℝ
  /-- The decoupled weight decay, applied as the factor `1 - rate * decay`. -/
  decay : ℝ

/-- One AdamW update after `t` earlier updates: update both averages, divide the bias-corrected
first by the square root of the bias-corrected second plus `ε`, and apply the decay to the weight
separately, as the factor `1 - rate * decay`. -/
def step (β₁ β₂ : ℝ) (t : ℕ) (p : Group) (s : State) (gradient : ℝ) : State :=
  let m := β₁ * s.first + (1 - β₁) * gradient
  let v := β₂ * s.second + (1 - β₂) * gradient ^ 2
  let direction := (m / (1 - β₁ ^ (t + 1))) /
    (Real.sqrt (v / (1 - β₂ ^ (t + 1))) + p.epsilon)
  ⟨(1 - p.rate * p.decay) * s.weight - p.rate * direction, m, v⟩

/-- Zero initial moments cancel both bias corrections at the first step. -/
theorem first_step {β₁ β₂ : ℝ} (h₁ : β₁ < 1) (h₂ : β₂ < 1) (p : Group) (w g : ℝ) :
    (step β₁ β₂ 0 p ⟨w, 0, 0⟩ g).weight =
      (1 - p.rate * p.decay) * w - p.rate * (g / (|g| + p.epsilon)) := by
  simp [step, mul_div_cancel_left₀ _ (sub_ne_zero.mpr h₁.ne'),
    mul_div_cancel_left₀ _ (sub_ne_zero.mpr h₂.ne'), Real.sqrt_sq_eq_abs]

/-- Use the larger forward multiplier c and store the same effective parameter
as weight/c. The raw gradient is consequently multiplied by c. -/
def rescale (c : ℝ) (s : State) : State := ⟨s.weight / c, c * s.first, c ^ 2 * s.second⟩

/-- The hyperparameters that make the state `rescale c s` follow the same effective trajectory:
rate divided by `c`, `ε` and decay multiplied by `c` (`step_rescale`). -/
def rescaleGroup (c : ℝ) (p : Group) : Group := ⟨p.rate / c, c * p.epsilon, c * p.decay⟩

theorem step_rescale (β₁ β₂ : ℝ) (t : ℕ) (p : Group) (s : State) (g c : ℝ) (hc : 0 < c) :
    step β₁ β₂ t (rescaleGroup c p) (rescale c s) (c * g) =
      rescale c (step β₁ β₂ t p s g) := by
  have hm : β₁ * (c * s.first) + (1 - β₁) * (c * g) =
      c * (β₁ * s.first + (1 - β₁) * g) := by ring
  have hv : β₂ * (c ^ 2 * s.second) + (1 - β₂) * (c * g) ^ 2 =
      c ^ 2 * (β₂ * s.second + (1 - β₂) * g ^ 2) := by ring
  have decay : p.rate / c * (c * p.decay) = p.rate * p.decay := by field_simp
  unfold step rescaleGroup rescale
  simp only [hm, hv, mul_div_assoc, ← mul_add, Real.sqrt_mul (sq_nonneg c),
    Real.sqrt_sq hc.le, mul_div_mul_left _ _ hc.ne', decay]
  congr 1
  ring

variable {ι : Type*}

/-- A schedule can vary by time and parameter. Gradients are evaluated on the
whole effective parameter vector, allowing arbitrary dependence across layers. -/
def train (β₁ β₂ : ℝ) (group : ℕ → ι → Group) (scale : ι → ℝ)
    (gradient : ℕ → (ι → ℝ) → ι → ℝ) (initial : ι → State) : ℕ → ι → State
  | 0 => initial
  | t + 1 =>
    let s := train β₁ β₂ group scale gradient initial t
    let g := gradient t (fun i ↦ scale i * (s i).weight)
    fun i ↦ step β₁ β₂ t (group t i) (s i) (scale i * g i)

theorem train_rescale (β₁ β₂ : ℝ) (group : ℕ → ι → Group) (scale c : ι → ℝ)
    (hc : ∀ i, 0 < c i) (gradient : ℕ → (ι → ℝ) → ι → ℝ) (initial : ι → State) (t : ℕ) :
    train β₁ β₂ (fun k i ↦ rescaleGroup (c i) (group k i)) (fun i ↦ c i * scale i)
      gradient (fun i ↦ rescale (c i) (initial i)) t =
      fun i ↦ rescale (c i) (train β₁ β₂ group scale gradient initial t i) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simp only [train, ih]
    have invariant (s : ι → State) :
        (fun i ↦ c i * scale i * (rescale (c i) (s i)).weight) =
        fun i ↦ scale i * (s i).weight := by
      funext i
      dsimp [rescale]
      field_simp [(hc i).ne']
    rw [invariant]
    simp only [mul_assoc, step_rescale _ _ _ _ _ _ _ (hc _)]

end JaxHPLean.AdamW
