/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Ring

/-!
# A one-hidden-layer linear network under SGD: model and exact algebra

The network has scalar input and output and `n` hidden units. Unit `i` holds an
input weight `(θ i).1` and an output weight `(θ i).2`, and

  `out p θ x = p.mult * x * ∑ i, (θ i).1 * (θ i).2`.

This file is deterministic. It defines the standard, neural-tangent and
maximal-update parametrizations, the SGD step taken from the actual derivative
of the squared loss, and proves that training is a closed recursion in three
statistics of the weights (`stats_step`). The probability is in `Limit.lean`
and the headline theorems are in `Theory.lean`.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.MuP

variable {n : ℕ}

/-- A parametrization at one width. Input weights are drawn with standard
deviation one and output weights with standard deviation `std`. -/
structure Param where
  /-- Forward multiplier on the output. -/
  mult : ℝ
  /-- Standard deviation of the output weights at initialization. -/
  std : ℝ
  /-- SGD learning rate of the input weights. -/
  lrIn : ℝ
  /-- SGD learning rate of the output weights. -/
  lrOut : ℝ

/-- Standard parametrization: fan-in variance `1/n` on the output layer, one
learning rate. -/
def sp (η : ℝ) (n : ℕ) : Param := ⟨1, 1 / √n, η, η⟩

/-- Neural tangent parametrization: unit variances, multiplier `1/√n`. -/
def ntp (η : ℝ) (n : ℕ) : Param := ⟨1 / √n, 1, η, η⟩

/-- Maximal update parametrization (Yang and Hu, Tensor Programs IV, Table 1):
output variance `1/n²`, input learning rate `η n`, output learning rate `η/n`. -/
def mup (η : ℝ) (n : ℕ) : Param := ⟨1, 1 / n, η * n, η / n⟩

/-- The weights: unit `i` holds its input weight and its output weight. -/
abbrev Net (n : ℕ) := Fin n → ℝ × ℝ

/-- The output on input `x`: the multiplier times `x` times the sum over hidden units of input
weight times output weight. -/
def out (p : Param) (θ : Net n) (x : ℝ) : ℝ := p.mult * x * ∑ i, (θ i).1 * (θ i).2

/-- Half the squared error on one sample `d = (input, target)`. -/
def loss (p : Param) (θ : Net n) (d : ℝ × ℝ) : ℝ := (out p θ d.1 - d.2) ^ 2 / 2

/-- One SGD step. Each weight moves against the derivative of the loss in that
weight, all other weights held fixed. -/
def step (p : Param) (d : ℝ × ℝ) (θ : Net n) : Net n := fun i ↦
  ((θ i).1 - p.lrIn * deriv (fun t ↦ loss p (Function.update θ i (t, (θ i).2)) d) (θ i).1,
   (θ i).2 - p.lrOut * deriv (fun t ↦ loss p (Function.update θ i ((θ i).1, t)) d) (θ i).2)

/-- Online SGD: step `t` uses the sample `data t`. -/
def train (p : Param) (data : ℕ → ℝ × ℝ) : ℕ → Net n → Net n
  | 0, θ => θ
  | t + 1, θ => step p (data t) (train p data t θ)

/-! ## The SGD step in closed form -/

theorem sum_update (θ : Net n) (i : Fin n) (z : ℝ × ℝ) :
    ∑ j, (Function.update θ i z j).1 * (Function.update θ i z j).2 =
      z.1 * z.2 + (∑ j, (θ j).1 * (θ j).2 - (θ i).1 * (θ i).2) := by
  have rest : ∑ j ∈ Finset.univ.erase i, (Function.update θ i z j).1 * (Function.update θ i z j).2 =
      ∑ j ∈ Finset.univ.erase i, (θ j).1 * (θ j).2 :=
    Finset.sum_congr rfl fun j hj ↦ by rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), rest,
    ← Finset.add_sum_erase _ (fun j ↦ (θ j).1 * (θ j).2) (Finset.mem_univ i)]
  simp

/-- The derivative of `(c (t b + R) - y)² / 2` in `t`. -/
theorem hasDerivAt_loss (c b R y a : ℝ) :
    HasDerivAt (fun t : ℝ ↦ (c * (t * b + R) - y) ^ 2 / 2)
        ((c * (a * b + R) - y) * (c * b)) a := by
  have inner : HasDerivAt (fun t : ℝ ↦ c * (t * b + R) - y) (c * b) a := by
    simpa using ((((hasDerivAt_id a).mul_const b).add_const R).const_mul c).sub_const y
  convert (inner.pow 2).div_const 2 using 1
  simp
  ring

/-- The step is gradient descent on the squared loss: with residual
`χ = out p θ x - y`, each unit moves by `χ p.mult x` times its other weight. -/
theorem step_eq (p : Param) (d : ℝ × ℝ) (θ : Net n) (i : Fin n) :
    step p d θ i =
      ((θ i).1 - p.lrIn * ((out p θ d.1 - d.2) * (p.mult * d.1)) * (θ i).2,
       (θ i).2 - p.lrOut * ((out p θ d.1 - d.2) * (p.mult * d.1)) * (θ i).1) := by
  let R := ∑ j, (θ j).1 * (θ j).2 - (θ i).1 * (θ i).2
  have whole : out p θ d.1 = p.mult * d.1 * ((θ i).1 * (θ i).2 + R) := by simp [out, R]
  have first : deriv (fun t ↦ loss p (Function.update θ i (t, (θ i).2)) d) (θ i).1 =
      (out p θ d.1 - d.2) * (p.mult * d.1 * (θ i).2) := by
    have e : (fun t ↦ loss p (Function.update θ i (t, (θ i).2)) d) =
        fun t : ℝ ↦ (p.mult * d.1 * (t * (θ i).2 + R) - d.2) ^ 2 / 2 := by
      funext t; simp only [loss, out, sum_update, R]
    rw [e, (hasDerivAt_loss _ _ _ _ _).deriv, whole]
  have second : deriv (fun t ↦ loss p (Function.update θ i ((θ i).1, t)) d) (θ i).2 =
      (out p θ d.1 - d.2) * (p.mult * d.1 * (θ i).1) := by
    have e : (fun t ↦ loss p (Function.update θ i ((θ i).1, t)) d) =
        fun t : ℝ ↦ (p.mult * d.1 * (t * (θ i).1 + R) - d.2) ^ 2 / 2 := by
      funext t; simp only [loss, out, sum_update, R, mul_comm t]
    rw [e, (hasDerivAt_loss _ _ _ _ _).deriv, whole, mul_comm (θ i).2 (θ i).1]
  simp only [step, first, second]
  ext <;> simp <;> ring

/-! ## Three statistics close the dynamics -/

/-- Hidden mean square `A = (∑ u²)/n`, normalized readout mean square
`B = (∑ v²)/(n std²)` and the function value at input one, `F`. At
initialization `A` and `B` are both near one. -/
def stats (p : Param) (θ : Net n) : ℝ × ℝ × ℝ :=
  ((∑ i, (θ i).1 ^ 2) / n, (∑ i, (θ i).2 ^ 2) / (n * p.std ^ 2), out p θ 1)

/-- The seven effective coefficients of a parametrization at width `n`. -/
structure Coef where
  /-- The coefficient linear in the residual `χ` in the step of the hidden mean square `A`. -/
  a₁ : ℝ
  /-- The coefficient quadratic in `χ` in the step of `A`. -/
  a₂ : ℝ
  /-- The coefficient linear in `χ` in the step of the normalized readout mean square `B`. -/
  b₁ : ℝ
  /-- The coefficient quadratic in `χ` in the step of `B`. -/
  b₂ : ℝ
  /-- The gain on `B` in the step of the function value `F`. -/
  k₁ : ℝ
  /-- The gain on `A` in the step of `F`. -/
  k₂ : ℝ
  /-- The cross term: the coefficient quadratic in `χ` in the step of `F`. -/
  r : ℝ

/-- The seven coefficients of `statsStep` for the parametrization `p` at width `n`: the combinations
of rates, multiplier, standard deviation and width through which one SGD step changes the
statistics (`stats_step`). -/
def coef (p : Param) (n : ℕ) : Coef where
  a₁ := p.lrIn / n
  a₂ := (p.lrIn * p.mult * p.std) ^ 2
  b₁ := p.lrOut / (n * p.std ^ 2)
  b₂ := (p.lrOut * p.mult / p.std) ^ 2
  k₁ := p.mult ^ 2 * p.std ^ 2 * n * p.lrIn
  k₂ := p.mult ^ 2 * n * p.lrOut
  r := p.lrIn * p.lrOut * p.mult ^ 2

/-- One training step on the statistics `S = (A, B, F)`, with residual
`χ = x F - y` on the sample `d = (x, y)`. -/
def statsStep (c : Coef) (d : ℝ × ℝ) (S : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  let χ := d.1 * S.2.2 - d.2
  (S.1 - 2 * c.a₁ * χ * d.1 * S.2.2 + c.a₂ * χ ^ 2 * d.1 ^ 2 * S.2.1,
   S.2.1 - 2 * c.b₁ * χ * d.1 * S.2.2 + c.b₂ * χ ^ 2 * d.1 ^ 2 * S.1,
   S.2.2 - χ * d.1 * (c.k₁ * S.2.1 + c.k₂ * S.1) + c.r * χ ^ 2 * d.1 ^ 2 * S.2.2)

/-- `t` steps of `statsStep` on the samples `data 0, …, data (t-1)`. -/
def statsTrain (c : Coef) (data : ℕ → ℝ × ℝ) : ℕ → ℝ × ℝ × ℝ → ℝ × ℝ × ℝ
  | 0, S => S
  | t + 1, S => statsStep c (data t) (statsTrain c data t S)

theorem out_eq (p : Param) (θ : Net n) (x : ℝ) : out p θ x = x * (stats p θ).2.2 := by
  simp [stats, out]; ring

/-- The three raw sums after a step, with `s` and `t` the two step sizes. -/
theorem sums_step (p : Param) (d : ℝ × ℝ) (θ : Net n) :
    let s := p.lrIn * ((out p θ d.1 - d.2) * (p.mult * d.1))
    let t := p.lrOut * ((out p θ d.1 - d.2) * (p.mult * d.1))
    let A := ∑ i, (θ i).1 ^ 2
    let B := ∑ i, (θ i).2 ^ 2
    let C := ∑ i, (θ i).1 * (θ i).2
    (∑ i, (step p d θ i).1 ^ 2 = A - 2 * s * C + s ^ 2 * B) ∧
    (∑ i, (step p d θ i).2 ^ 2 = B - 2 * t * C + t ^ 2 * A) ∧
    (∑ i, (step p d θ i).1 * (step p d θ i).2 = (1 + s * t) * C - s * B - t * A) := by
  intro s t A B C
  have e₁ (i) : (step p d θ i).1 ^ 2 = (θ i).1 ^ 2 - 2 * s * ((θ i).1 * (θ i).2) + s ^ 2 *
      (θ i).2 ^ 2 := by
    rw [step_eq]; ring
  have e₂ (i) : (step p d θ i).2 ^ 2 = (θ i).2 ^ 2 - 2 * t * ((θ i).1 * (θ i).2) + t ^ 2 *
      (θ i).1 ^ 2 := by
    rw [step_eq]; ring
  have e₃ (i) : (step p d θ i).1 * (step p d θ i).2 =
      (1 + s * t) * ((θ i).1 * (θ i).2) - s * (θ i).2 ^ 2 - t * (θ i).1 ^ 2 := by
    rw [step_eq]; ring
  simp only [e₁, e₂, e₃, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  exact ⟨rfl, rfl, rfl⟩

/-- Training is closed in the three statistics. This identity is exact at every
finite width; the width enters only through the coefficients. -/
theorem stats_step (p : Param) (d : ℝ × ℝ) (θ : Net n) (hn : n ≠ 0) (hs : p.std ≠ 0) :
    stats p (step p d θ) = statsStep (coef p n) d (stats p θ) := by
  obtain ⟨hA, hB, hC⟩ := sums_step p d θ
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  simp only [stats, statsStep, coef, out, hA, hB, hC]
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> simp only
  · field_simp
  · field_simp
  · field_simp
    ring

theorem stats_train (p : Param) (data : ℕ → ℝ × ℝ) (θ : Net n) (hn : n ≠ 0) (hs : p.std ≠ 0)
    (t : ℕ) : stats p (train p data t θ) = statsTrain (coef p n) data t (stats p θ) := by
  induction t with
  | zero => rfl
  | succ t ih => rw [train, statsTrain, stats_step p _ _ hn hs, ih]

/-! ## Movement, tangent and remainder of one step -/

/-- Mean squared change of the hidden features at input one. -/
def movement (θ θ' : Net n) : ℝ := (∑ i, ((θ' i).1 - (θ i).1) ^ 2) / n

/-- The output at input `x` along the segment from `θ` to `θ'`. -/
def path (p : Param) (θ θ' : Net n) (x τ : ℝ) : ℝ :=
  out p (fun i ↦ ((θ i).1 + τ * ((θ' i).1 - (θ i).1), (θ i).2 + τ * ((θ' i).2 - (θ i).2))) x

/-- The linear part of the output change. -/
def tangent (p : Param) (θ θ' : Net n) (x : ℝ) : ℝ := deriv (path p θ θ' x) 0

/-- What the linearization misses: actual change minus `tangent`. -/
def remainder (p : Param) (θ θ' : Net n) (x : ℝ) : ℝ :=
  path p θ θ' x 1 - path p θ θ' x 0 - tangent p θ θ' x

theorem path_eq (p : Param) (θ θ' : Net n) (x τ : ℝ) :
    path p θ θ' x τ = out p θ x +
      τ * (p.mult * x * ∑ i, ((θ i).1 * ((θ' i).2 - (θ i).2) + ((θ' i).1 - (θ i).1) * (θ i).2)) +
      τ ^ 2 * (p.mult * x * ∑ i, ((θ' i).1 - (θ i).1) * ((θ' i).2 - (θ i).2)) := by
  have e (i : Fin n) : ((θ i).1 + τ * ((θ' i).1 - (θ i).1)) * ((θ i).2 + τ * ((θ' i).2 - (θ i).2)) =
      (θ i).1 * (θ i).2 + τ * ((θ i).1 * ((θ' i).2 - (θ i).2) + ((θ' i).1 - (θ i).1) * (θ i).2) +
        τ ^ 2 * (((θ' i).1 - (θ i).1) * ((θ' i).2 - (θ i).2)) := by ring
  simp only [path, out, e, Finset.sum_add_distrib, ← Finset.mul_sum]
  ring

theorem tangent_eq (p : Param) (θ θ' : Net n) (x : ℝ) :
    tangent p θ θ' x =
      p.mult * x * ∑ i, ((θ i).1 * ((θ' i).2 - (θ i).2) + ((θ' i).1 - (θ i).1) * (θ i).2) := by
  have h (c₀ c₁ c₂ : ℝ) : HasDerivAt (fun τ : ℝ ↦ c₀ + τ * c₁ + τ ^ 2 * c₂) c₁ 0 := by
    simpa using! (((hasDerivAt_id (0 : ℝ)).mul_const c₁).const_add c₀).add
      (((hasDerivAt_id (0 : ℝ)).pow 2).mul_const c₂)
  rw [tangent, show path p θ θ' x = _ from funext (path_eq p θ θ' x)]
  exact (h _ _ _).deriv

theorem remainder_eq (p : Param) (θ θ' : Net n) (x : ℝ) :
    remainder p θ θ' x = p.mult * x * ∑ i, ((θ' i).1 - (θ i).1) * ((θ' i).2 - (θ i).2) := by
  rw [remainder, tangent_eq, path_eq, path_eq]; ring

/-- The three observables of one SGD step, in the statistics `S = (A, B, F)`
before the step and the residual `χ = x F - y`. -/
theorem step_observables (p : Param) (d : ℝ × ℝ) (θ : Net n) (x : ℝ) (hn : n ≠ 0)
    (hs : p.std ≠ 0) :
    let S := stats p θ
    let χ := d.1 * S.2.2 - d.2
    let c := coef p n
    movement θ (step p d θ) = c.a₂ * χ ^ 2 * d.1 ^ 2 * S.2.1 ∧
    tangent p θ (step p d θ) x = -(x * d.1 * χ * (c.k₁ * S.2.1 + c.k₂ * S.1)) ∧
    remainder p θ (step p d θ) x = c.r * χ ^ 2 * d.1 ^ 2 * x * S.2.2 := by
  intro S χ c
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  have hχ : out p θ d.1 - d.2 = χ := by rw [out_eq]
  let s := p.lrIn * (χ * (p.mult * d.1))
  let t := p.lrOut * (χ * (p.mult * d.1))
  have m (i : Fin n) : ((step p d θ i).1 - (θ i).1) ^ 2 = s ^ 2 * (θ i).2 ^ 2 := by
    rw [step_eq, hχ]; ring
  have tg (i : Fin n) : (θ i).1 * ((step p d θ i).2 - (θ i).2) + ((step p d θ i).1 - (θ i).1) *
      (θ i).2 =
      -(t * (θ i).1 ^ 2) - s * (θ i).2 ^ 2 := by
    rw [step_eq, hχ]; ring
  have rm (i : Fin n) : ((step p d θ i).1 - (θ i).1) * ((step p d θ i).2 - (θ i).2) =
      s * t * ((θ i).1 * (θ i).2) := by
    rw [step_eq, hχ]; ring
  refine ⟨?_, ?_, ?_⟩
  · simp only [movement, m, ← Finset.mul_sum, S, stats, c, coef, s]
    field_simp
  · simp only [tangent_eq, tg, Finset.sum_sub_distrib, Finset.sum_neg_distrib, ← Finset.mul_sum,
      S, stats, c, coef, s, t]
    field_simp
    ring
  · simp only [remainder_eq, rm, ← Finset.mul_sum, S, stats, c, coef, out, s, t]
    ring

end JaxHPLean.MuP
