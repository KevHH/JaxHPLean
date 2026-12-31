/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.GaussianLaws

/-! Finite-width Gaussian residual networks. Variance parameters denote variances
before division by fan-in. Every product measure introduces fresh random weights. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.GaussianNetwork
open MeasureTheory ProbabilityTheory GaussianMatrix
open scoped NNReal

/-- The hidden layer of a residual block: coordinate `j` is `relu (dotProduct x (u j))`, for row
`u j` of the first matrix. -/
def hidden {n m : ℕ} (x : Vec n) (u : Weights m n) : Vec m :=
  fun j ↦ relu (dotProduct x (u j))

/-- The stream after a residual block: the skip connection `x` plus `a` times the second matrix
`w` applied to the hidden layer `y`. -/
def output {n m : ℕ} (a : ℝ) (x : Vec n) (y : Vec m) (w : Weights n m) : Vec n :=
  fun i ↦ x i + a * dotProduct y (w i)

/-- The first Gaussian matrix and ReLU multiply the input mean square by half the variance in
expectation. -/
theorem hidden_meanSquare {m n : ℕ} [NeZero m] (uVar : ℝ≥0) (x : Vec n) :
    HasMean (matrixLaw m n uVar) (fun u ↦ meanSquare (hidden x u)) (uVar * meanSquare x / 2) := by
  have row := mean_comp (row_hasLaw uVar x) (mean_relu_sq _)
  have allRows := mean_average (fun (i : Fin m) ↦
    mean_comp (measurePreserving_eval (fun _ : Fin m ↦ rowLaw n uVar) i).hasLaw row)
  simpa [Function.comp_def, hidden, meanSquare, average, mul_div_cancel_left₀,
    NeZero.ne (m : ℝ)] using allRows

/-- The output adds the scaled second moment of a fresh Gaussian branch to the stream mean square.
-/
theorem output_meanSquare {m n : ℕ} [NeZero n] (vVar : ℝ≥0) (a : ℝ) (x : Vec n) (y : Vec m) :
    HasMean (matrixLaw n m vVar) (fun w ↦ meanSquare (output a x y w))
      (meanSquare x + a ^ 2 * vVar * meanSquare y) := by
  have rows (i : Fin n) := mean_comp (measurePreserving_eval (fun _ : Fin n ↦
      rowLaw m vVar) i).hasLaw
    (mean_comp (row_hasLaw vVar y) (mean_affine_sq (x i) a _))
  convert! mean_average rows using 1
  · simp only [meanSquare, average, Fintype.card_fin]
    rfl
  change meanSquare x + a ^ 2 * vVar * meanSquare y =
    (∑ i, (x i ^ 2 + a ^ 2 * (vVar * meanSquare y))) / n
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, add_div, meanSquare, average]
  field_simp [NeZero.ne (n : ℝ)]

/-- Apply a fresh pair of independent matrices to the current residual stream. -/
def block {m n : ℕ} (a : ℝ) (x : Vec n) (w : Weights m n × Weights n m) : Vec n :=
  output a x (hidden x w.1) w.2

theorem block_displacement {m n : ℕ} [NeZero m] [NeZero n] (u v : ℝ≥0) (a : ℝ) (x z : Vec n) :
    HasMean ((matrixLaw m n u).prod (matrixLaw n m v))
      (fun w ↦ meanSquare (block a x w - z))
      (meanSquare (x - z) + a ^ 2 * (u * v / 2 : ℝ) * meanSquare x) := by
  have h := hidden_meanSquare (m := m) u x
  apply mean_prod (g := fun w ↦ meanSquare (x - z) + a ^ 2 * v * meanSquare (hidden x w))
  · unfold meanSquare average block output hidden relu dotProduct
    fun_prop
  · exact fun _ ↦ meanSquare_nonneg _
  · intro w
    have shift (W : Weights n m) : block a x (w, W) - z = output a (x - z) (hidden x w) W := by
      funext i
      simp [block, output]
      ring
    simpa only [shift] using output_meanSquare v a (x - z) (hidden x w)
  · have scaled := h.1.const_mul (a ^ 2 * v)
    refine ⟨(integrable_const _).add scaled, ?_⟩
    rw [integral_add (integrable_const _) scaled, integral_const_mul, h.2]
    simp
    ring

variable {n : ℕ} (u v : ℝ≥0) (a : ℝ)

/-- The next stream law is the pushforward of the independent product of the
current stream law and both new weight matrices. -/
def advance (m : ℕ) (μ : Measure (Vec n)) : Measure (Vec n) :=
  (μ.prod ((matrixLaw m n u).prod (matrixLaw n m v))).map (fun z ↦ block a z.1 z.2)

private theorem block_measurable (m n : ℕ) :
    Measurable (fun z : Vec n × Weights m n × Weights n m ↦ block a z.1 z.2) := by
  unfold block output hidden relu dotProduct
  fun_prop

instance (m : ℕ) (μ : Measure (Vec n)) [IsProbabilityMeasure μ] :
    IsProbabilityMeasure (advance u v a m μ) :=
  by unfold advance; infer_instance

theorem advance_displacement [NeZero n] (m : ℕ) [NeZero m] {μ : Measure (Vec n)}
    [IsProbabilityMeasure μ] (z : Vec n) {q d : ℝ} (h : HasMean μ meanSquare q)
    (hd : HasMean μ (fun x ↦ meanSquare (x - z)) d) :
    HasMean (advance u v a m μ) (fun x ↦ meanSquare (x - z))
      (d + a ^ 2 * (u * v / 2 : ℝ) * q) := by
  let k := a ^ 2 * (u * v / 2 : ℝ)
  have em : Measurable (fun x ↦ meanSquare (x - z)) := by
    unfold meanSquare average; fun_prop
  have joint := mean_prod (em.comp (block_measurable a m n)) (fun _ ↦ meanSquare_nonneg _)
    (fun x ↦ block_displacement (m := m) u v a x z)
    (show HasMean μ (fun x ↦ meanSquare (x - z) + k * meanSquare x) (d + k * q) from
      ⟨hd.1.add (h.1.const_mul k), by rw [integral_add hd.1 (h.1.const_mul k),
        integral_const_mul, hd.2, h.2]⟩)
  exact ⟨(integrable_map_measure em.aestronglyMeasurable
      (block_measurable a m n).aemeasurable).2 joint.1,
    (integral_map (block_measurable a m n).aemeasurable em.aestronglyMeasurable).trans joint.2⟩

/-- One fresh block multiplies the expected mean square of a random stream by the block factor. -/
theorem advance_meanSquare [NeZero n] (m : ℕ) [NeZero m] {μ : Measure (Vec n)}
    [IsProbabilityMeasure μ] {q : ℝ} (h : HasMean μ meanSquare q) :
    HasMean (advance u v a m μ) meanSquare ((1 + a ^ 2 * (u * v / 2 : ℝ)) * q) := by
  simpa [add_mul] using advance_displacement u v a m 0 h (by simpa using h)

/-- Bottlenecks are listed in execution order. Each width can differ. -/
def runLaw : List ℕ+ → Measure (Vec n) → Measure (Vec n)
  | [], μ => μ
  | m :: rest, μ => runLaw rest (advance u v a m μ)

/-- `L` fresh blocks `x ↦ x + a V ReLU(U x)` with entry variances `u/n` and
`v/m` multiply expected mean square by `(1 + a² u v / 2)^L`. The stream width `n`
and every bottleneck width in `widths` are arbitrary positive integers.
The input law may be any probability law of finite expected mean square, including a point mass. -/
theorem network_meanSquare [NeZero n] (widths : List ℕ+) (μ : Measure (Vec n))
    [IsProbabilityMeasure μ] {q : ℝ} (h : HasMean μ meanSquare q) :
    HasMean (runLaw u v a widths μ) meanSquare
      ((1 + a ^ 2 * (u * v / 2 : ℝ)) ^ widths.length * q) := by
  induction widths generalizing μ q with
  | nil => simpa [runLaw] using h
  | cons m rest ih =>
    have step := ih _ (advance_meanSquare u v a m h)
    simpa only [runLaw, List.length_cons, pow_succ, mul_assoc] using step

/-- Starting at a fixed reference, the expected squared displacement equals
the increase in expected mean square. The identity retains the input-output coupling. -/
theorem network_displacement [NeZero n] (widths : List ℕ+) (z : Vec n) :
    HasMean (runLaw u v a widths (Measure.dirac z)) (fun x ↦ meanSquare (x - z))
      (((1 + a ^ 2 * (u * v / 2 : ℝ)) ^ widths.length - 1) * meanSquare z) := by
  let k := a ^ 2 * (u * v / 2 : ℝ)
  have walk (ws : List ℕ+) (μ : Measure (Vec n)) [IsProbabilityMeasure μ]
      (q d : ℝ) (h : HasMean μ meanSquare q) (hd : HasMean μ (fun x ↦ meanSquare (x - z)) d) :
      HasMean (runLaw u v a ws μ) (fun x ↦ meanSquare (x - z))
          (d + ((1 + k) ^ ws.length - 1) * q) := by
    induction ws generalizing μ q d with
    | nil => simpa [runLaw] using hd
    | cons m rest ih =>
      have moved := advance_displacement u v a m z h hd
      convert! ih _ _ _ (advance_meanSquare u v a m h) moved using 1
      simp only [List.length_cons, pow_succ]
      dsimp [k]
      ring
  have initial : HasMean (Measure.dirac z) meanSquare (meanSquare z) := by
    exact ⟨integrable_dirac (by simp), by simp⟩
  have zero : HasMean (Measure.dirac z) (fun x ↦ meanSquare (x - z)) 0 := by
    exact ⟨integrable_dirac (by simp), by simp [meanSquare, average]⟩
  simpa [k] using walk widths (Measure.dirac z) _ _ initial zero

end JaxHPLean.GaussianNetwork
