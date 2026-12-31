/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Networks.Dense
public import JaxHPLean.Foundations.GaussianLaws

/-! Exact conditional initialization mean squares for dense IR layers. Fresh product
measures enforce independence. Both identity and ReLU are supported. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.FC
open MeasureTheory ProbabilityTheory GaussianMatrix
open scoped NNReal

/-- The ratio of the mean square of the activation to that of its input, for a centered Gaussian
input: 1 for the identity and 1/2 for ReLU (`activation_mean`). -/
def Activation.meanSquareFactor : Activation → ℝ
  | .identity => 1
  | .relu => 1 / 2

theorem activation_mean (act : Activation) (v : ℝ≥0) :
    HasMean (gaussianReal 0 v) (fun z ↦ act.eval z ^ 2) (act.meanSquareFactor * v) := by
  cases act with
  | identity =>
    simpa [Activation.eval, Activation.meanSquareFactor] using
      (show HasMean (gaussianReal 0 v) (fun z : ℝ ↦ z ^ 2) (v : ℝ) from
        ⟨(memLp_id_gaussianReal 2).integrable_sq, gaussian_second_moment v⟩)
  | relu =>
    simpa [Activation.eval, Activation.meanSquareFactor,
      div_eq_mul_inv, mul_comm] using mean_relu_sq v

theorem scaled_activation_mean (act : Activation) (a : ℝ) (v : ℝ≥0) :
    HasMean (gaussianReal 0 v) (fun z ↦ act.eval (a * z) ^ 2)
      (act.meanSquareFactor * a ^ 2 * v) := by
  let v' : ℝ≥0 := ⟨a ^ 2, sq_nonneg _⟩ * v
  have law : HasLaw (fun z : ℝ ↦ a * z) (gaussianReal 0 v') (gaussianReal 0 v) := by
    refine ⟨by fun_prop, ?_⟩
    rw [gaussianReal_map_const_mul]
    simp [v']
    rfl
  simpa [Function.comp_def, v', mul_assoc] using! mean_comp law (activation_mean act v')

/-- A dense layer on vectors of fixed length: output `i` is `act (a * dotProduct x (w i))`, with
forward multiplier `a` and weight rows `w i`. -/
def denseApply {m d : Nat} (act : Activation) (a : ℝ)
    (w : Weights m d) (x : Vec d) : Vec m :=
  fun i ↦ act.eval (a * dotProduct x (w i))

theorem denseApply_mean {m d : Nat} [NeZero m] (act : Activation) (a : ℝ)
    (v : ℝ≥0) (x : Vec d) :
    HasMean (matrixLaw m d v) (fun w ↦ meanSquare (denseApply act a w x))
      (act.meanSquareFactor * a ^ 2 * v * meanSquare x) := by
  have row := mean_comp (row_hasLaw v x) (scaled_activation_mean act a _)
  have rows (i : Fin m) := mean_comp
    (measurePreserving_eval (fun _ : Fin m ↦ rowLaw d v) i).hasLaw row
  have each (i : Fin m) : HasMean (matrixLaw m d v)
      (fun w ↦ (denseApply act a w x i) ^ 2)
      (act.meanSquareFactor * a ^ 2 * v * meanSquare x) := by
    simpa [Function.comp_def, denseApply, mul_assoc] using rows i
  convert! mean_average each using 1
  · simp only [meanSquare, average, Fintype.card_fin]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [NeZero.ne (m : ℝ)]

/-- Variance before the fan-in division used by the shared Gaussian library. -/
def Layer.varianceBudget (l : Layer) (n : Nat) : ℝ≥0 :=
  (l.input.size n : ℝ≥0) * ⟨scale l.initStd n ^ 2, sq_nonneg _⟩

/-- The initial law of the layer's matrix at width `n`: independent centered Gaussian entries of
standard deviation `√n ^ l.initStd`. -/
def Layer.weightLaw (l : Layer) (n : Nat) : Measure (Weights (l.output.size n) (l.input.size n)) :=
  matrixLaw (l.output.size n) (l.input.size n) (l.varianceBudget n)

instance (l : Layer) (n : Nat) : IsProbabilityMeasure (l.weightLaw n) := by
  unfold Layer.weightLaw
  infer_instance

/-- The factor by which the layer multiplies the mean square of a fixed input in expectation
over its initial weights: activation factor times multiplier squared times fan-in times variance
(`layer_initialization_meanSquare`). -/
def Layer.meanSquareMultiplier (l : Layer) (n : Nat) : ℝ :=
  l.activation.meanSquareFactor * scale l.forward n ^ 2 *
    (l.input.size n : ℝ) * scale l.initStd n ^ 2

/-- A vector of length `d` as a sequence, continued by zeros, the form the IR semantics read. -/
def pad {d : Nat} (x : Vec d) : Nat → ℝ :=
  fun i ↦ if hi : i < d then x ⟨i, hi⟩ else 0

/-- An `m × d` matrix as a function of two natural numbers, continued by zeros. -/
def padMatrix {m d : Nat} (w : Weights m d) : Nat → Nat → ℝ :=
  fun i j ↦ if hi : i < m then if hj : j < d then w ⟨i, hi⟩ ⟨j, hj⟩ else 0 else 0

theorem layer_eval (l : Layer) (n : Nat) (w : Weights (l.output.size n) (l.input.size n))
    (x : Nat → ℝ) :
    l.eval n (padMatrix w) x =
      pad (denseApply l.activation (scale l.forward n) w (fun j ↦ x j)) := by
  funext i
  by_cases hi : i < l.output.size n
  · simp [Layer.eval, pad, padMatrix, denseApply, dotProduct, hi, mul_comm]
  · simp [Layer.eval, pad, hi]

/-- The mean square of the first `d` coordinates of a sequence. -/
def vectorMeanSquare (d : Nat) (x : Nat → ℝ) : ℝ := meanSquare (fun i : Fin d ↦ x i)

/-- For a fixed input, the expected output mean square is the layer multiplier times the input
mean square. -/
theorem layer_initialization_meanSquare (l : Layer) (n : Nat) [NeZero (l.output.size n)]
    (x : Nat → ℝ) :
    HasMean (l.weightLaw n)
      (fun w ↦ vectorMeanSquare (l.output.size n) (l.eval n (padMatrix w) x))
      (l.meanSquareMultiplier n * vectorMeanSquare (l.input.size n) x) := by
  have h := denseApply_mean (m := l.output.size n) (d := l.input.size n)
    l.activation (scale l.forward n) (l.varianceBudget n)
    (fun j ↦ x j)
  have hv : (l.varianceBudget n : ℝ) = l.input.size n * scale l.initStd n ^ 2 := rfl
  simpa [layer_eval, vectorMeanSquare, meanSquare, average, pad, Layer.weightLaw,
    Layer.meanSquareMultiplier, hv, mul_assoc] using h

theorem layer_measurable (l : Layer) (n : Nat) :
    Measurable (fun z : (Nat → ℝ) × Weights (l.output.size n) (l.input.size n) ↦
      l.eval n (padMatrix z.2) z.1) := by
  simp_rw [layer_eval]
  apply Measurable.of_eval
  intro i
  dsimp only [pad]
  split_ifs
  · cases l.activation <;>
      simp only [denseApply, Activation.eval, JaxHPLean.relu, dotProduct] <;> fun_prop
  · fun_prop

/-- The law of the layer's output at width `n` when its input has law `μ` and its weights are
drawn from `Layer.weightLaw` independently of the input. -/
def advanceLaw (l : Layer) (n : Nat) (μ : Measure (Nat → ℝ)) : Measure (Nat → ℝ) :=
  (μ.prod (l.weightLaw n)).map (fun z ↦ l.eval n (padMatrix z.2) z.1)

instance (l : Layer) (n : Nat) (μ : Measure (Nat → ℝ)) [IsProbabilityMeasure μ] :
    IsProbabilityMeasure (advanceLaw l n μ) :=
  by unfold advanceLaw; infer_instance

/-- Applying a fresh layer scales the expected input mean square by its layer multiplier. -/
theorem advance_meanSquare (l : Layer) (n : Nat) [NeZero (l.output.size n)]
    (μ : Measure (Nat → ℝ)) [IsProbabilityMeasure μ] (q : ℝ)
    (h : HasMean μ (vectorMeanSquare (l.input.size n)) q) :
    HasMean (advanceLaw l n μ) (vectorMeanSquare (l.output.size n))
      (l.meanSquareMultiplier n * q) := by
  let f := fun z : (Nat → ℝ) × Weights (l.output.size n) (l.input.size n) ↦
    vectorMeanSquare (l.output.size n) (l.eval n (padMatrix z.2) z.1)
  have em : Measurable (vectorMeanSquare (l.output.size n)) := by
    unfold vectorMeanSquare meanSquare average
    fun_prop
  have fm : Measurable f := em.comp (layer_measurable l n)
  have inner (x : Nat → ℝ) := layer_initialization_meanSquare l n x
  have outer : HasMean μ (fun x ↦ l.meanSquareMultiplier n * vectorMeanSquare (l.input.size n) x)
      (l.meanSquareMultiplier n * q) :=
    ⟨h.1.const_mul _, by rw [integral_const_mul, h.2]⟩
  have joint := mean_prod fm (fun _ ↦ meanSquare_nonneg _) inner outer
  exact ⟨(integrable_map_measure em.aestronglyMeasurable
      (layer_measurable l n).aemeasurable).2 joint.1,
    (integral_map (layer_measurable l n).aemeasurable em.aestronglyMeasurable).trans joint.2⟩

/-- The law at initialization of the output of the chain at width `n` on an input of law `μ`,
each layer drawing fresh weights independently of everything before it. -/
def runLaw (n : Nat) : Network → Measure (Nat → ℝ) → Measure (Nat → ℝ)
  | [], μ => μ
  | l :: ls, μ => runLaw n ls (advanceLaw l n μ)

/-- The output size of a chain on an input of the given size: that of its last layer, or the
input size if the chain is empty. -/
def outputDim : Dim → Network → Dim
  | d, [] => d
  | _, l :: ls => outputDim l.output ls

/-- The product of the layers' `Layer.meanSquareMultiplier` at width `n`: the factor by which the
chain multiplies the expected mean square at initialization (`chain_initialization`). -/
def meanSquareProduct (n : Nat) : Network → ℝ
  | [] => 1
  | l :: ls => meanSquareProduct n ls * l.meanSquareMultiplier n

/-- The part of a size that does not grow with the width: `d` for a fixed size `d`, and 1 for the
width, so that the size is `base * √n ^ growth` (`dim_scale`). -/
def Dim.base : Dim → ℝ
  | .fixed d => d
  | .width => 1

/-- The width-independent part of `meanSquareProduct`: the product over the layers of
the activation factor and the fixed part of the fan-in (`meanSquareProduct_scale`). -/
def meanSquareConstant : Network → ℝ
  | [] => 1
  | l :: ls => meanSquareConstant ls * (l.activation.meanSquareFactor * l.input.base)

theorem scale_add (n : Nat) (hn : n ≠ 0) (a b : Int) :
    scale (a + b) n = scale a n * scale b n := by
  apply zpow_add₀
  exact ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)))

theorem scale_twice (n : Nat) (a : Int) : scale (2 * a) n = scale a n ^ 2 := by
  rw [mul_comm (2 : Int), scale, zpow_mul]
  rfl

theorem dim_scale (d : Dim) (n : Nat) : (d.size n : ℝ) = d.base * scale d.growth n := by
  cases d <;> simp [Dim.size, Dim.base, Dim.growth, scale, zpow_ofNat,
    Real.sq_sqrt (Nat.cast_nonneg n)]

theorem layer_multiplier_scale (l : Layer) (n : Nat) (hn : n ≠ 0) :
    l.meanSquareMultiplier n = (l.activation.meanSquareFactor * l.input.base) *
      scale l.meanSquareExponent n := by
  rw [Layer.meanSquareMultiplier, dim_scale l.input n]
  simp only [Layer.meanSquareExponent, scale_add n hn, scale_twice]
  ring

/-- The extracted total width exponent has an exact meaning for independent
Gaussian initialization, including every ReLU factor of one half. -/
theorem meanSquareProduct_scale (net : Network) (n : Nat) (hn : n ≠ 0) :
    meanSquareProduct n net = meanSquareConstant net * scale (totalMeanSquareExponent net) n := by
  induction net with
  | nil => simp [meanSquareProduct, meanSquareConstant, totalMeanSquareExponent, scale]
  | cons l ls ih =>
    simp only [meanSquareProduct, meanSquareConstant, totalMeanSquareExponent,
      ih, layer_multiplier_scale l n hn, scale_add n hn]
    ring

/-- Exact finite-width expected mean square for any connected identity/ReLU chain.
The successive product measures draw each layer independently of its input.
This is an initialization theorem, not a training-time independence assertion. -/
theorem chain_initialization (net : Network) (input : Dim) (hc : connected input net = true)
    (n : Nat) (hp : ∀ l ∈ net, l.output.size n ≠ 0)
    (μ : Measure (Nat → ℝ)) [IsProbabilityMeasure μ] (q : ℝ)
    (h : HasMean μ (vectorMeanSquare (input.size n)) q) :
    HasMean (runLaw n net μ) (vectorMeanSquare ((outputDim input net).size n))
      (meanSquareProduct n net * q) := by
  induction net generalizing input μ q with
  | nil => simpa [runLaw, outputDim, meanSquareProduct] using h
  | cons l ls ih =>
    have hh : l.input = input ∧ connected l.output ls = true := by simpa [connected] using hc
    have : NeZero (l.output.size n) := ⟨hp l (by simp)⟩
    have next := advance_meanSquare l n μ q (by simpa [hh.1] using h)
    have tail := ih l.output hh.2 (fun a ha ↦ hp a (by simp [ha]))
      (advanceLaw l n μ) (l.meanSquareMultiplier n * q) next
    simpa [runLaw, outputDim, meanSquareProduct, mul_assoc] using tail

/-- Deterministic input specialization: no input moment contract is left to the
caller. The exact width power is extracted from the network declaration. -/
theorem chain_initialization_fixed (net : Network) (input : Dim)
    (hc : connected input net = true) (n : Nat) (hn : n ≠ 0)
    (hp : ∀ l ∈ net, l.output.size n ≠ 0) (x : Nat → ℝ) :
    HasMean (runLaw n net (Measure.dirac x)) (vectorMeanSquare ((outputDim input net).size n))
      (meanSquareConstant net * scale (totalMeanSquareExponent net) n *
        vectorMeanSquare (input.size n) x) := by
  have hx : HasMean (Measure.dirac x) (vectorMeanSquare (input.size n))
      (vectorMeanSquare (input.size n) x) :=
    ⟨integrable_dirac (by simp), by simp⟩
  have h := chain_initialization net input hc n hp (Measure.dirac x) _ hx
  rw [meanSquareProduct_scale net n hn] at h
  exact h

end JaxHPLean.FC
