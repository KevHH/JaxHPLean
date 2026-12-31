/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.MuP.ScalarReLU.Moments
public import JaxHPLean.MuP.LinearNetwork.DenseBridge

/-! The actual first squared-loss SGD step of a scalar ReLU network, with Gaussian
initialization and muP rates. Input is fixed to 1.
Feature movement here means normalized squared preactivation movement. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.FC.ReLU
open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

/-- The output at input one: the sum over hidden units of output weight times the ReLU of input
weight. -/
def out {n : Nat} (θ : MuP.Net n) : ℝ := ∑ i, (θ i).2 * JaxHPLean.relu (θ i).1

theorem eval_eq {n : Nat} (θ : MuP.Net n) :
    eval network n (scalarWeights θ) (fun _ ↦ 1) 0 = out θ := by
  simp [eval, evalFrom, network, Layer.eval, Dim.size, Activation.eval,
    scalarWeights, scale, out]
  erw [Finset.card_univ, Fintype.card_fin]
  simp
  rfl

/-- Half the squared error of the IR chain `network` with weights `θ`, at input one and target
`y`. -/
def loss {n : Nat} (θ : MuP.Net n) (y : ℝ) : ℝ :=
  (eval network n (scalarWeights θ) (fun _ ↦ 1) 0 - y) ^ 2 / 2

/-- One SGD step on `loss` at the maximal update rates: `η n` for the input weights and `η / n`
for the output weights. -/
def step (η y : ℝ) {n : Nat} (θ : MuP.Net n) : MuP.Net n := fun i ↦
  ((θ i).1 - η * n * deriv (fun t ↦ loss (Function.update θ i (t, (θ i).2)) y) (θ i).1,
   (θ i).2 - (η / n) * deriv (fun t ↦ loss (Function.update θ i ((θ i).1, t)) y) (θ i).2)

theorem relu_deriv {x : ℝ} (hx : x ≠ 0) :
    HasDerivAt JaxHPLean.relu (gate x) x := by
  rcases lt_or_gt_of_ne hx with h | h
  · simp only [gate, not_lt.mpr h.le, ↓reduceIte]
    apply (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq
    filter_upwards [gt_mem_nhds h] with y hy
    simp [JaxHPLean.relu, max_eq_right hy.le]
  · simp only [gate, h, ↓reduceIte]
    apply (hasDerivAt_id x).congr_of_eventuallyEq
    filter_upwards [lt_mem_nhds h] with y hy
    simp [JaxHPLean.relu, max_eq_left hy.le]

theorem out_update {n : Nat} (θ : MuP.Net n) (i : Fin n) (z : ℝ × ℝ) :
    out (Function.update θ i z) = z.2 * JaxHPLean.relu z.1 +
      (out θ - (θ i).2 * JaxHPLean.relu (θ i).1) := by
  have rest : ∑ j ∈ Finset.univ.erase i,
      (Function.update θ i z j).2 * JaxHPLean.relu (Function.update θ i z j).1 =
      ∑ j ∈ Finset.univ.erase i, (θ j).2 * JaxHPLean.relu (θ j).1 :=
    Finset.sum_congr rfl fun j hj ↦ by rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
  unfold out
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), rest,
    ← Finset.add_sum_erase _ (fun j ↦ (θ j).2 * JaxHPLean.relu (θ j).1) (Finset.mem_univ i)]
  simp

theorem loss_deriv_in {n : Nat} (θ : MuP.Net n) (i : Fin n) (y : ℝ)
    (hi : (θ i).1 ≠ 0) :
    deriv (fun t ↦ loss (Function.update θ i (t, (θ i).2)) y) (θ i).1 =
      (out θ - y) * (θ i).2 * gate (θ i).1 := by
  let R := out θ - (θ i).2 * JaxHPLean.relu (θ i).1
  have e : (fun t ↦ loss (Function.update θ i (t, (θ i).2)) y) =
      fun t ↦ ((θ i).2 * JaxHPLean.relu t + R - y) ^ 2 / 2 := by
    funext t
    simp [loss, eval_eq, out_update, R]
  have inner := (((relu_deriv hi).const_mul (θ i).2).add_const R).sub_const y
  have hd : HasDerivAt (fun t ↦ ((θ i).2 * JaxHPLean.relu t + R - y) ^ 2 / 2)
      ((out θ - y) * (θ i).2 * gate (θ i).1) (θ i).1 := by
    convert (inner.pow 2).div_const 2 using 1
    dsimp [R]
    ring
  rw [e]
  exact hd.deriv

theorem step_in {n : Nat} (θ : MuP.Net n) (η y : ℝ) (i : Fin n)
    (hi : (θ i).1 ≠ 0) :
    (step η y θ i).1 = (θ i).1 - η * n * (out θ - y) * (θ i).2 * gate (θ i).1 := by
  simp only [step, loss_deriv_in θ i y hi]
  ring

/-- The initial weights from a standard draw `z`: input weights as drawn, output weights divided
by `n`, so of standard deviation `1/n`. -/
def init {n : Nat} (z : MuP.Net n) : MuP.Net n := fun i ↦ ((z i).1, (z i).2 / n)

theorem out_init {n : Nat} (z : MuP.Net n) : out (init z) = average cross z := by
  simp only [out, init, average, cross, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem initial_nonzero (n : Nat) : ∀ᵐ z ∂MuP.drawLaw n, ∀ i, (z i).1 ≠ 0 := by
  have : NullSingletonClass (gaussianReal (0 : ℝ) 1) :=
      nullSingletonClass_gaussianReal (by norm_num)
  have unit : ∀ᵐ z : ℝ × ℝ ∂MuP.unitLaw, z.1 ≠ 0 :=
    (measurePreserving_fst (μ := gaussianReal 0 1) (ν :=
        gaussianReal 0 1)).quasiMeasurePreserving.ae
      ((gaussianReal (0 : ℝ) 1).ae_ne 0)
  exact ae_all_iff.mpr fun i ↦
    (measurePreserving_eval (fun _ : Fin n ↦ MuP.unitLaw) i).quasiMeasurePreserving.ae unit

theorem movement_init {n : Nat} (hn : n ≠ 0) (z : MuP.Net n)
    (hz : ∀ i, (z i).1 ≠ 0) (η y : ℝ) :
    MuP.movement (init z) (step η y (init z)) =
      η ^ 2 * (average cross z - y) ^ 2 * average gatedSquare z := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  have coord (i : Fin n) :
      ((step η y (init z) i).1 - (init z i).1) ^ 2 =
        η ^ 2 * (average cross z - y) ^ 2 * gatedSquare (z i) := by
    rw [step_in (init z) η y i (hz i), out_init]
    dsimp [init, gatedSquare]
    by_cases h : 0 < (z i).1
    · simp only [gate, h, ↓reduceIte]
      field_simp
      ring
    · simp [gate, h]
  simp only [MuP.movement, coord, average, ← Finset.mul_sum]
  ring

/-- Nonlinear, first-step muP feature learning, with the actual IR loss gradient.
The exceptional ReLU kinks have probability zero under the initial Gaussian law. -/
theorem feature_learning (η y : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
      δ ≤ |MuP.movement (init z) (step η y (init z)) - η ^ 2 * y ^ 2 / 2|})
      atTop (𝓝 0) := by
  apply (first_update_observable η y hδ).congr'
  filter_upwards [eventually_ne_atTop 0] with n hn
  apply measureReal_congr
  filter_upwards [initial_nonzero n] with z hz
  rw [movement_init hn z hz]

theorem stable_initialization {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
      δ ≤ |eval network n (scalarWeights (init z)) (fun _ ↦ 1) 0|}) atTop (𝓝 0) := by
  have hc : ContinuousAt (fun p : ℝ × ℝ ↦ p.1) (0, 1 / 2) := by fun_prop
  have h := pair_limit cross gatedSquare cross_memLp gatedSquare_memLp 0 (1 / 2)
    cross_mean gatedSquare_mean (fun p ↦ p.1) hc (δ := δ) hδ
  simpa only [eval_eq, out_init, sub_zero] using h

end JaxHPLean.FC.ReLU
