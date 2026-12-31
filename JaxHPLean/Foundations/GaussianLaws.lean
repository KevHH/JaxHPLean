/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Averages
public import JaxHPLean.Foundations.Gaussian
public import Mathlib.Data.Matrix.Mul
public import Mathlib.MeasureTheory.Integral.Pi
public import Mathlib.MeasureTheory.Integral.Prod
public import Mathlib.Probability.HasLaw

/-! Gaussian laws of rows, matrices and pairs, with integrable expectations.
Flattening a matrix of independent entries gives the product law on index pairs.
The fan-in normalization in `rowLaw` and `matrixLaw` divides the variance by the input width.
An integrable expectation passes through a law, an average of finitely many quantities and a
product measure; it is computed for the square of an affine function and of the ReLU of a
centered Gaussian. -/

@[expose] public section

noncomputable section
namespace JaxHPLean
open MeasureTheory ProbabilityTheory
open scoped NNReal

namespace GaussianMatrix

/-- A weight matrix as its rows: row `i` makes output coordinate `i` from an input of length
`cols`. -/
abbrev Weights (rows cols : ℕ) := Fin rows → Vec cols

/-- The law of one row of fan-in `n`: independent centered Gaussian entries of variance `v / n`. -/
abbrev rowLaw (n : ℕ) (v : ℝ≥0) : Measure (Vec n) :=
  Measure.pi fun _ ↦ gaussianReal 0 (v / n)

/-- The law of an `m × n` weight matrix: independent rows, each of law `rowLaw n v`. -/
abbrev matrixLaw (m n : ℕ) (v : ℝ≥0) : Measure (Weights m n) :=
  Measure.pi fun _ ↦ rowLaw n v

/-- A row applied to a fixed input has variance exactly v times mean square. -/
theorem row_hasLaw {n : ℕ} (v : ℝ≥0) (x : Vec n) :
    HasLaw (dotProduct x) (gaussianReal 0
      (NNReal.mk (v * meanSquare x) (mul_nonneg v.2 (meanSquare_nonneg x))))
      (rowLaw n v) := by
  let X := fun (i : Fin n) (w : Vec n) ↦ x i * w i
  let variance : Fin n → ℝ≥0 := fun i ↦ NNReal.mk (x i ^ 2) (sq_nonneg _) * (v / n)
  have entry (i) : (rowLaw n v).map (X i) = gaussianReal 0 (variance i) := by
    change (rowLaw n v).map ((x i * ·) ∘ (fun w ↦ w i)) = _
    rw [← Measure.map_map (measurable_const_mul (x i)) (measurable_pi_apply i),
      (measurePreserving_eval _ i).map_eq, gaussianReal_map_const_mul]
    simp [variance]
  have indep : iIndepFun X (rowLaw n v) :=
    iIndepFun_pi (X := fun i t ↦ x i * t) (fun _ ↦ by fun_prop)
  have sum_law (s : Finset (Fin n)) :
      (rowLaw n v).map (∑ i ∈ s, X i) = gaussianReal 0 (∑ i ∈ s, variance i) := by
    induction s using Finset.induction_on with
    | empty => simp [Pi.zero_def, gaussianReal_zero_var]
    | insert i s hi ih =>
      have meas (j) : Measurable (X j) := by dsimp [X]; fun_prop
      have fresh := indep.indepFun_finsetSum_of_notMem (i := i) (s := s)
        meas hi
      simpa [Finset.sum_insert, hi] using
        gaussianReal_add_gaussianReal_of_indepFun fresh.symm
          ⟨(meas i).aemeasurable, entry i⟩ ⟨s.aemeasurable_sum fun j _ ↦ (meas j).aemeasurable, ih⟩
  refine ⟨(show Measurable (dotProduct x) by unfold dotProduct; fun_prop).aemeasurable, ?_⟩
  convert sum_law Finset.univ using 2
  · ext w
    simp [dotProduct, X]
  · apply NNReal.eq
    simp [variance, meanSquare, average, ← Finset.sum_mul]
    ring

open Set

/-- A fixed combination `∑ j, x j * w j` of independent `N(0, u)` entries has law
`N(0, u ∑ j, x j ^ 2)`, for any finite index type. -/
theorem row_law {ι : Type*} [Fintype ι] [Nonempty ι] (u : ℝ≥0) (x : ι → ℝ) :
    HasLaw (fun (w : ι → ℝ) ↦ ∑ j, x j * w j) (gaussianReal 0 (u * (∑ j, x j ^ 2).toNNReal))
      (Measure.pi fun _ ↦ gaussianReal 0 u) := by
  classical
  let n := Fintype.card ι
  let e := (Fintype.equivFin ι).symm
  let ν := gaussianReal 0 u
  have nn : (n : ℝ≥0) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have nr : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have law : HasLaw (fun (w : ι → ℝ) i ↦ w (e i)) (rowLaw n (n * u)) (Measure.pi fun _ ↦ ν) := by
    have indep := (iIndepFun_pi (μ := fun _ : ι ↦ ν) (X := fun _ ↦ id) fun _ ↦
        aemeasurable_id).precomp e.injective
    simpa only [rowLaw, mul_div_cancel_left₀ _ nn] using indep.hasLaw_pi (fun i ↦
        (measurePreserving_eval (fun _ : ι ↦ ν) (e i)).hasLaw)
  have row := (row_hasLaw (n * u) (x ∘ e)).comp law
  have eq : NNReal.mk ((↑((n : ℝ≥0) * u) : ℝ) * meanSquare (x ∘ e))
      (mul_nonneg (by positivity) (meanSquare_nonneg _)) = u * (∑ j, x j ^ 2).toNNReal := by
    apply NNReal.eq
    simp only [NNReal.coe_mk, NNReal.coe_mul, NNReal.coe_natCast, meanSquare, average,
      Fintype.card_fin, Function.comp_apply,
      Real.coe_toNNReal _ (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _), e.sum_comp (fun j ↦ x j ^ 2)]
    change ((n : ℝ) * u) * (_ / n) = _; field_simp
  rw [eq] at row
  exact row.congr (.of_forall fun w ↦ (e.sum_comp (fun i ↦ x i * w i)).symm)

/-- Uncurrying independent rows of independent entries gives the finite
product law on all pairs of indices. -/
theorem flat_law {ι κ : Type*} [Fintype ι] [Fintype κ] (ν : Measure ℝ) [IsProbabilityMeasure ν] :
    HasLaw (fun (A : ι → κ → ℝ) (ij : ι × κ) ↦ A ij.1 ij.2) (Measure.pi fun _ ↦ ν)
      (Measure.pi fun _ ↦ Measure.pi fun _ ↦ ν) := by
  let flat := fun (A : ι → κ → ℝ) (ij : ι × κ) ↦ A ij.1 ij.2
  have mf : Measurable flat := Measurable.of_eval fun ij ↦
      (measurable_pi_apply _).comp (measurable_pi_apply _)
  refine ⟨mf.aemeasurable, (Measure.pi_eq fun sets msets ↦ ?_).symm⟩
  rw [Measure.map_apply mf (MeasurableSet.univ_pi msets)]
  have pre : flat ⁻¹' (univ.pi sets) = univ.pi (fun i ↦ univ.pi (fun j ↦ sets (i, j))) := by
    ext A; simp [flat, Set.mem_pi, Prod.forall]
  rw [pre, Measure.pi_pi]; simp_rw [Measure.pi_pi]
  exact (Fintype.prod_prod_type (fun ij ↦ ν (sets ij))).symm

end GaussianMatrix

/-- One unit's draw: two independent standard normal numbers. -/
abbrev MuP.unitLaw : Measure (ℝ × ℝ) := (gaussianReal 0 1).prod (gaussianReal 0 1)

/-- Keep integrability together with every evaluated expectation. This prevents a
totalized Bochner integral from passing a zero-moment test by default. -/
def HasMean {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (f : Ω → ℝ) (q : ℝ) : Prop :=
  Integrable f μ ∧ (∫ ω, f ω ∂μ) = q

/-- A quantity with a given law has the same integrable expectations as that law. -/
theorem mean_comp {Ω T : Type*} [MeasurableSpace Ω] [MeasurableSpace T]
    {μ : Measure Ω} {ν : Measure T} {X : Ω → T} {f : T → ℝ} {q : ℝ}
    (law : HasLaw X ν μ) (h : HasMean ν f q) : HasMean μ (f ∘ X) q := by
  constructor
  · apply Integrable.comp_aemeasurable _ law.aemeasurable
    exact law.map_eq.symm ▸ h.1
  · exact (law.integral_comp h.1.aestronglyMeasurable).trans h.2

/-- The second moment of an affine function of a centered Gaussian. -/
theorem mean_affine_sq (b a : ℝ) (v : ℝ≥0) :
    HasMean (gaussianReal 0 v) (fun z ↦ (b + a * z) ^ 2) (b ^ 2 + a ^ 2 * v) := by
  have linear := ((memLp_id_gaussianReal (μ := 0) (v := v) 1).integrable (by norm_num)).const_mul
    (2 * b * a)
  have quadratic := ((memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq).const_mul (a ^ 2)
  simp only [id_eq] at linear quadratic
  have expansion (z : ℝ) : (b + a * z) ^ 2 = b ^ 2 + (2 * b * a) * z + a ^ 2 * z ^ 2 := by ring
  unfold HasMean
  simp_rw [expansion]
  have affine : Integrable (fun z : ℝ ↦ b ^ 2 + (2 * b * a) * z) (gaussianReal 0 v) :=
    (integrable_const _).add linear
  refine ⟨affine.add quadratic, ?_⟩
  rw [integral_add affine quadratic, integral_add (integrable_const _) linear,
    integral_const_mul, integral_const_mul, gaussian_second_moment]
  simp

/-- The average of `n` quantities with integrable expectations `q i` has the average of the `q i`
as its integrable expectation. -/
theorem mean_average {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {n : ℕ}
    {f : Fin n → Ω → ℝ} {q : Fin n → ℝ} (h : ∀ i, HasMean μ (f i) (q i)) :
    HasMean μ (fun ω ↦ (∑ i, f i ω) / n) ((∑ i, q i) / n) := by
  constructor
  · exact (integrable_finsetSum _ (fun i _ ↦ (h i).1)).div_const _
  · rw [integral_div, integral_finsetSum _ (fun i _ ↦ (h i).1)]
    simp only [(h _).2]

/-- Fubini for a nonnegative observable whose conditional mean has already
been evaluated. The same identity proves finiteness of the joint integral. -/
theorem mean_prod {S T : Type*} [MeasurableSpace S] [MeasurableSpace T]
    {μ : Measure S} {ν : Measure T} [SFinite μ] [SFinite ν] {f : S × T → ℝ} {g : S → ℝ} {q : ℝ}
    (meas : Measurable f) (pos : ∀ z, 0 ≤ f z)
    (inner : ∀ s, HasMean ν (fun t ↦ f (s, t)) (g s)) (outer : HasMean μ g q) :
    HasMean (μ.prod ν) f q := by
  have joint : Integrable f (μ.prod ν) := by
    apply (integrable_prod_iff meas.aestronglyMeasurable).2
    refine ⟨.of_forall fun s ↦ (inner s).1, ?_⟩
    simpa only [Real.norm_eq_abs, abs_of_nonneg (pos _), (inner _).2] using outer.1
  refine ⟨joint, ?_⟩
  simpa only [integral_prod f joint, (inner _).2] using outer.2

/-- The squared ReLU of a centered Gaussian of variance `v` has integrable expectation `v / 2`:
half the second moment of the Gaussian. -/
theorem mean_relu_sq (v : ℝ≥0) :
    HasMean (gaussianReal 0 v) (fun z ↦ relu z ^ 2) (v / 2 : ℝ) :=
  ⟨integrable_relu_sq (memLp_id_gaussianReal 2).integrable_sq, gaussian_relu_second_moment v⟩

end JaxHPLean
