/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Averages
public import JaxHPLean.Foundations.GaussianLaws

/-! Exponential moments and dimension-uniform bounds on a Gaussian projection acting on a bounded
input chosen after observing the weights. The finite sign test avoids any
independence assumption between the input and the projection. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.GaussianMatrix
open MeasureTheory ProbabilityTheory Set
open scoped NNReal

theorem exp_square_mean (v : ℝ≥0) (hv : 0 < v) :
    HasMean (gaussianReal 0 v) (fun x ↦ Real.exp (x ^ 2 / (4 * v))) (Real.sqrt 2) := by
  have vp : 0 < (v : ℝ) := hv
  have vp' : (2 * v : ℝ≥0) ≠ 0 := ne_of_gt (by positivity)
  have dens (x : ℝ) : gaussianPDFReal 0 v x * Real.exp (x ^ 2 / (4 * v)) =
      Real.sqrt 2 * gaussianPDFReal 0 (2 * v) x := by
    simp only [gaussianPDFReal, sub_zero, NNReal.coe_mul, NNReal.coe_ofNat]
    rw [mul_assoc, ← Real.exp_add,
        show -x ^ 2 / (2 * v) + x ^ 2 / (4 * v) = -x ^ 2 / (2 * (2 * v)) by ring,
      show 2 * Real.pi * (2 * (v : ℝ)) = 2 * (2 * Real.pi * v) by ring,
      Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2)]
    field_simp
  constructor
  · rw [gaussianReal_of_var_ne_zero _ hv.ne', integrable_withDensity_iff_integrable_smul'
      (measurable_gaussianPDF _ _) (.of_forall fun _ ↦ gaussianPDF_lt_top)]
    simpa only [toReal_gaussianPDF, smul_eq_mul, dens] using
      (integrable_gaussianPDFReal 0 (2 * v)).const_mul (Real.sqrt 2)
  · rw [integral_gaussianReal_eq_integral_smul hv.ne']
    simp only [smul_eq_mul, dens, integral_const_mul, integral_gaussianPDFReal_eq_one 0 vp',
        mul_one]

variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]

/-- The image `W σ` of the sign vector whose entry `j` is `1` if `σ j` and `-1` otherwise. A
bound on all `2ⁿ` sign images bounds `W` on every coordinatewise bounded input
(`cube_rms`). -/
def signImage (W : ι × ι → ℝ) (σ : ι → Bool) (i : ι) :=
  ∑ j, (if σ j then (1 : ℝ) else -1) * W (i, j)

/-- A fixed test vector has independent entries at output, each of variance
u times its unnormalized squared length. -/
theorem probe_law {κ : Type*} [Fintype κ] (μ : Measure Ω) (W : Ω → κ × ι → ℝ) (u : ℝ≥0)
    (law : HasLaw W (Measure.pi fun _ ↦ gaussianReal 0 u) μ) (x : ι → ℝ) :
    HasLaw (fun ω i ↦ ∑ j, x j * W ω (i, j)) (Measure.pi fun _ ↦
        gaussianReal 0 (u * (∑ j, x j ^ 2).toNNReal)) μ := by
  let row := fun (w : ι → ℝ) ↦ ∑ j, x j * w j
  have mr : Measurable row := by dsimp [row]; fun_prop
  have rows := (measurePreserving_pi (fun _ : κ ↦ Measure.pi fun _ : ι ↦ gaussianReal 0 u) _
    (fun _ ↦ (row_law u x).measurePreserving mr)).hasLaw
  apply HasLaw.comp_of_hasLaw_comp (f := fun M : κ × ι → ℝ ↦ fun i ↦ ∑ j, x j * M (i, j)) _
    (flat_law _) law rows
  apply Measurable.aemeasurable; fun_prop

/-- Upper tail of the empirical second moment of n independent Gaussian
coordinates, by exponential Markov at 1/(4K). -/
theorem meanSquare_tail (μ : Measure Ω) [IsProbabilityMeasure μ] {K : ℝ≥0} (kp : 0 < K)
    (X : Ω → ι → ℝ) (distr : HasLaw X (Measure.pi fun _ ↦ gaussianReal 0 K) μ) :
    μ.real {ω | 16 * (K : ℝ) ≤ meanSquare (X ω)} ≤ (1 / 8 : ℝ) ^ Fintype.card ι := by
  let n := Fintype.card ι
  have kr : (0 : ℝ) < K := kp
  let f := fun x : ℝ ↦ Real.exp (x ^ 2 / (4 * K))
  have moment := exp_square_mean K kp
  have joint : HasMean (Measure.pi fun _ : ι ↦ gaussianReal 0 K) (fun z ↦ ∏ i, f (z i))
      ((Real.sqrt 2) ^ n) :=
    ⟨Integrable.fintype_prod (fun _ ↦ moment.1),
        (integral_fintype_prod_eq_pow f).trans (congrArg (· ^ n) moment.2)⟩
  let Z := fun ω ↦ ∏ i, f (X ω i)
  have ex : HasMean μ Z ((Real.sqrt 2) ^ n) :=
    mean_comp (f := fun z : ι → ℝ ↦ ∏ i, f (z i)) distr joint
  have tail := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := Z)
    (.of_forall fun _ ↦ Finset.prod_nonneg fun _ _ ↦ (Real.exp_pos _).le) ex.1 ((16 : ℝ) ^ n)
  rw [ex.2] at tail
  have sixteen : 16 ≤ Real.exp 4 := by
    have two : (2 : ℝ) ≤ Real.exp 1 := by linarith [Real.add_one_le_exp 1]
    convert (show (2 : ℝ) ^ 4 ≤ (Real.exp 1) ^ 4 from pow_le_pow_left₀ (by norm_num) two 4)
      |>.trans_eq (Real.exp_natCast_mul 4 1).symm using 1 <;> norm_num
  have sub : {ω | 16 * (K : ℝ) ≤ meanSquare (X ω)} ⊆ {ω | (16 : ℝ) ^ n ≤ Z ω} := by
    intro ω big
    change 16 * (K : ℝ) ≤ (∑ i, X ω i ^ 2) / (n : ℝ) at big
    have sumSqBound := (le_div_iff₀ (Nat.cast_pos.mpr Fintype.card_pos : (0 : ℝ) < n)).mp big
    change _ ≤ ∏ i, Real.exp (X ω i ^ 2 / (4 * K))
    rw [← Real.exp_sum, ← Finset.sum_div]
    calc _ ≤ (Real.exp 4) ^ n := pow_le_pow_left₀ (by norm_num) sixteen n
         _ = Real.exp ((n : ℝ) * 4) := (Real.exp_natCast_mul n 4).symm
         _ ≤ _ := Real.exp_le_exp.mpr
           ((le_div_iff₀ (mul_pos (by norm_num) kr)).mpr (by linarith only [sumSqBound]))
  apply (measureReal_mono sub (measure_ne_top _ _)).trans
  apply ((le_div_iff₀' (by positivity : 0 < (16 : ℝ) ^ n)).mpr tail).trans
  rw [← div_pow]
  apply pow_le_pow_left₀ (by positivity)
  nlinarith [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), Real.sqrt_nonneg 2]

/-- All sign vectors are tested on the same draw of the matrix. For entries of
variance u the threshold is 16 n u in mean-square units and the failure
probability decays exponentially in n. -/
theorem sign_tail (μ : Measure Ω) [IsProbabilityMeasure μ] (W : Ω → ι × ι → ℝ)
    (u : ℝ≥0) (hu : 0 < u) (law : HasLaw W (Measure.pi fun _ ↦ gaussianReal 0 u) μ) :
    μ.real {ω | ∃ σ : ι → Bool, 16 * ((Fintype.card ι : ℝ) * u) ≤ meanSquare (signImage (W ω) σ)} ≤
      (1 / 2 : ℝ) ^ (Fintype.card ι) := by
  classical
  let n := Fintype.card ι
  let K := (n : ℝ≥0) * u
  have kp : 0 < K := mul_pos (Nat.cast_pos.mpr Fintype.card_pos) hu
  let event := fun σ ↦ {ω | 16 * (K : ℝ) ≤ meanSquare (signImage (W ω) σ)}
  have single (σ : ι → Bool) : μ.real (event σ) ≤ (1 / 4 : ℝ) ^ n := by
    let x := fun j ↦ if σ j then (1 : ℝ) else -1
    have sq (j) : x j ^ 2 = 1 := by dsimp [x]; split <;> norm_num
    have law' := probe_law μ W u law x
    have var : u * (∑ j, x j ^ 2).toNNReal = K := by
      simp only [sq, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_one,
        Real.toNNReal_natCast, K, n, mul_comm]
    rw [var] at law'
    exact (meanSquare_tail μ kp _ law').trans (pow_le_pow_left₀ (by norm_num) (by norm_num) n)
  have union : {ω | ∃ σ : ι → Bool, 16 * ((Fintype.card ι : ℝ) * u) ≤
      meanSquare (signImage (W ω) σ)} = ⋃ σ, event σ := by
    ext ω; simp only [Set.mem_ofPred_eq, Set.mem_iUnion, event, K, NNReal.coe_mul,
        NNReal.coe_natCast, n]
  rw [union]
  apply (measureReal_iUnion_fintype_le _).trans
    ((Finset.sum_le_sum fun σ _ ↦ single σ).trans_eq ?_)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool, nsmul_eq_mul,
      Nat.cast_pow, Nat.cast_ofNat, n, ← mul_pow]
  norm_num

end JaxHPLean.GaussianMatrix
