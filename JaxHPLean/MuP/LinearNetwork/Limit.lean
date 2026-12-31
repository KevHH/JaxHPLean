/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.MuP.LinearNetwork.Model
public import JaxHPLean.Foundations.GaussianLaws
public import Mathlib.Probability.Moments.Variance
public import Mathlib.MeasureTheory.Constructions.Pi
public import Mathlib.Topology.UniformSpace.HeineCantor

/-!
# The Gaussian draw and two limit lemmas

Each hidden unit draws an independent pair of standard normal numbers. The
three averages `gram` of such a draw concentrate at rate `1/n` by Chebyshev's
inequality, and two lemmas turn that into limits in probability for any
continuous function of the statistics.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.MuP
open MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology

variable {n : ℕ}

/-- The draw of all `n` units, independent across units. -/
abbrev drawLaw (n : ℕ) : Measure (Net n) := Measure.pi fun _ ↦ unitLaw

/-- Initial weights from a standard draw: the output weights are scaled to
standard deviation `p.std`. -/
def init (p : Param) (z : Net n) : Net n := fun i ↦ ((z i).1, p.std * (z i).2)

/-- The initial weights have the intended law: input weights are standard
normal, output weights are normal with variance `p.std ^ 2`, all independent. -/
theorem init_law (p : Param) :
    (drawLaw n).map (init p) = Measure.pi fun _ : Fin n ↦
      (gaussianReal 0 1).prod (gaussianReal 0 ⟨p.std ^ 2, sq_nonneg _⟩) := by
  have unit : unitLaw.map (Prod.map id (p.std * ·)) =
      (gaussianReal 0 1).prod (gaussianReal 0 ⟨p.std ^ 2, sq_nonneg _⟩) := by
    rw [← Measure.map_prod_map _ _ measurable_id (measurable_const_mul _), Measure.map_id,
      gaussianReal_map_const_mul]
    simp
    rfl
  have : ∀ _ : Fin n, SigmaFinite (unitLaw.map (Prod.map id (p.std * ·))) := fun _ ↦ by
    infer_instance
  have all : (drawLaw n).map (init p) =
      Measure.pi fun _ : Fin n ↦ unitLaw.map (Prod.map id (p.std * ·)) :=
    Measure.pi_map_pi (μ := fun _ : Fin n ↦ unitLaw)
      (f := fun _ ↦ Prod.map id (p.std * ·)) fun _ ↦ by fun_prop
  rw [all, unit]

/-- The three averages of a draw: `(∑ u²)/n`, `(∑ w²)/n` and `(∑ u w)/n`. -/
def gram (z : Net n) : ℝ × ℝ × ℝ :=
  ((∑ i, (z i).1 ^ 2) / n, (∑ i, (z i).2 ^ 2) / n, (∑ i, (z i).1 * (z i).2) / n)

/-- The initial statistics are the three averages, the third scaled by the
gain `p.mult * p.std * n`. -/
theorem stats_init (p : Param) (z : Net n) (hn : n ≠ 0) (hs : p.std ≠ 0) :
    stats p (init p z) = ((gram z).1, (gram z).2.1, p.mult * p.std * n * (gram z).2.2) := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  have e₂ (i : Fin n) : (p.std * (z i).2) ^ 2 = p.std ^ 2 * (z i).2 ^ 2 := by ring
  have e₃ (i : Fin n) : (z i).1 * (p.std * (z i).2) = p.std * ((z i).1 * (z i).2) := by ring
  simp only [stats, init, gram, out, e₂, e₃, ← Finset.mul_sum]
  refine Prod.ext rfl (Prod.ext ?_ ?_) <;> simp only <;> field_simp

/-! ## Moments of one unit -/

theorem sq_memLp : MemLp (fun x : ℝ ↦ x ^ 2) 2 (gaussianReal 0 1) := by
  apply (memLp_two_iff_integrable_sq (by fun_prop)).2
  simpa [← pow_mul, Real.norm_eq_abs, Even.pow_abs (by decide : Even 4)] using
    (memLp_id_gaussianReal (μ := 0) (v := 1) 4).integrable_norm_pow' (p := 4)

theorem sq_mean : ∫ x : ℝ, x ^ 2 ∂gaussianReal 0 1 = 1 := by
  simpa using gaussian_second_moment 1

theorem sq_variance : Var[fun x : ℝ ↦ x ^ 2; gaussianReal 0 1] = 2 := by
  rw [variance_eq_sub sq_memLp]
  change (∫ x : ℝ, (x ^ 2) ^ 2 ∂gaussianReal 0 1) - (∫ x : ℝ, x ^ 2 ∂gaussianReal 0 1) ^ 2 = 2
  have fourth : ∫ x : ℝ, (x ^ 2) ^ 2 ∂gaussianReal 0 1 = 3 := by
    simpa [← pow_mul] using gaussian_fourth_moment 1
  rw [fourth, sq_mean]
  norm_num

theorem cross_memLp : MemLp (fun z : ℝ × ℝ ↦ z.1 * z.2) 2 unitLaw := by
  apply (memLp_two_iff_integrable_sq (by fun_prop)).2
  have h := (sq_memLp.integrable (by norm_num)).mul_prod (sq_memLp.integrable (by norm_num))
  simpa [mul_pow] using h

theorem cross_mean : ∫ z : ℝ × ℝ, z.1 * z.2 ∂unitLaw = 0 := by
  rw [integral_prod_mul (fun x : ℝ ↦ x) (fun y : ℝ ↦ y)]
  simp [integral_id_gaussianReal]

theorem cross_variance : Var[fun z : ℝ × ℝ ↦ z.1 * z.2; unitLaw] = 1 := by
  rw [variance_eq_sub cross_memLp]
  change (∫ z : ℝ × ℝ, (z.1 * z.2) ^ 2 ∂unitLaw) - (∫ z : ℝ × ℝ, z.1 * z.2 ∂unitLaw) ^ 2 = 1
  have second : ∫ z : ℝ × ℝ, (z.1 * z.2) ^ 2 ∂unitLaw = 1 := by
    simp_rw [mul_pow]
    rw [integral_prod_mul (fun x : ℝ ↦ x ^ 2) (fun y : ℝ ↦ y ^ 2), sq_mean]
    norm_num
  rw [second, cross_mean]
  norm_num

/-! ## Chebyshev's inequality for an average over units -/

/-- Chebyshev's inequality for an observable averaged over the `n` independent units: the
average of `φ` is at least `δ` away from its mean `m` with probability at most `v / (n δ²)`,
where `v` is the variance of `φ` for one unit. -/
theorem unit_tail (φ : ℝ × ℝ → ℝ) (hφ : MemLp φ 2 unitLaw) {m v δ : ℝ}
    (mean : ∫ z, φ z ∂unitLaw = m) (var : Var[φ; unitLaw] = v) (hn : n ≠ 0) (hδ : 0 < δ) :
    (drawLaw n).real {z | δ ≤ |(∑ i, φ (z i)) / n - m|} ≤ v / (n * δ ^ 2) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  let X : Fin n → Net n → ℝ := fun i z ↦ φ (z i)
  have coord (i : Fin n) := measurePreserving_eval (fun _ : Fin n ↦ unitLaw) i
  have lp (i : Fin n) : MemLp (X i) 2 (drawLaw n) := hφ.comp_measurePreserving (coord i)
  have hS : MemLp (∑ i, X i) 2 (drawLaw n) := memLp_finsetSum' _ fun i _ ↦ lp i
  have hmean : (∫ z, (∑ i, X i) z ∂drawLaw n) = n * m := by
    simp only [Finset.sum_apply]
    rw [integral_finsetSum _ fun i _ ↦ (lp i).integrable (by norm_num)]
    have each (i : Fin n) : (∫ z, X i z ∂drawLaw n) = m :=
      ((coord i).hasLaw.integral_comp hφ.aestronglyMeasurable).trans mean
    simp [each]
  have hvar : Var[∑ i, X i; drawLaw n] = n * v := by
    have h := variance_sum_pi (ι := Fin n) (μ := fun _ ↦ unitLaw) (X := fun _ ↦ φ) fun _ ↦ hφ
    simpa [var] using h
  have cheb := meas_ge_le_variance_div_sq hS (mul_pos hn' hδ)
  have sub : {z : Net n | δ ≤ |(∑ i, φ (z i)) / n - m|} ⊆
      {z | n * δ ≤ |(∑ i, X i) z - ∫ z, (∑ i, X i) z ∂drawLaw n|} := by
    intro z hz
    have hm : (∫ z : Net n, ∑ i, φ (z i) ∂drawLaw n) = n * m := by
      simpa only [Finset.sum_apply, X] using hmean
    simp only [mem_ofPred_eq, Finset.sum_apply, X, hm] at hz ⊢
    have e : (∑ i, φ (z i)) / n - m = ((∑ i, φ (z i)) - n * m) / n := by field_simp
    rw [e, abs_div, abs_of_pos hn', le_div_iff₀ hn'] at hz
    linarith
  have nonneg : 0 ≤ Var[∑ i, X i; drawLaw n] / (n * δ) ^ 2 := by
    have := variance_nonneg (∑ i, X i) (drawLaw n)
    positivity
  calc (drawLaw n).real {z | δ ≤ |(∑ i, φ (z i)) / n - m|}
      ≤ (drawLaw n).real {z | n * δ ≤ |(∑ i, X i) z - ∫ z, (∑ i, X i) z ∂drawLaw n|} :=
        measureReal_mono sub
    _ ≤ (ENNReal.ofReal (Var[∑ i, X i; drawLaw n] / (n * δ) ^ 2)).toReal :=
        ENNReal.toReal_mono ENNReal.ofReal_ne_top cheb
    _ = v / (n * δ ^ 2) := by
        rw [ENNReal.toReal_ofReal nonneg, hvar]
        field_simp

/-- The three averages concentrate: hidden and readout mean square at one, the
cross term at zero, each with a `1/n` tail. -/
theorem gram_tail (hn : n ≠ 0) {δ : ℝ} (hδ : 0 < δ) :
    (drawLaw n).real {z | δ ≤ |(gram z).1 - 1|} ≤ 2 / (n * δ ^ 2) ∧
    (drawLaw n).real {z | δ ≤ |(gram z).2.1 - 1|} ≤ 2 / (n * δ ^ 2) ∧
    (drawLaw n).real {z | δ ≤ |(gram z).2.2|} ≤ 1 / (n * δ ^ 2) := by
  have fst := measurePreserving_fst (μ := gaussianReal 0 1) (ν := gaussianReal 0 1)
  have snd := measurePreserving_snd (μ := gaussianReal 0 1) (ν := gaussianReal 0 1)
  refine ⟨?_, ?_, ?_⟩
  · exact unit_tail (fun z ↦ z.1 ^ 2) (sq_memLp.comp_measurePreserving fst)
      ((fst.hasLaw.integral_comp sq_memLp.aestronglyMeasurable).trans sq_mean)
      ((fst.variance_fun_comp sq_memLp.aemeasurable).trans sq_variance) hn hδ
  · exact unit_tail (fun z ↦ z.2 ^ 2) (sq_memLp.comp_measurePreserving snd)
      ((snd.hasLaw.integral_comp sq_memLp.aestronglyMeasurable).trans sq_mean)
      ((snd.variance_fun_comp sq_memLp.aemeasurable).trans sq_variance) hn hδ
  · simpa using! unit_tail (fun z ↦ z.1 * z.2) cross_memLp cross_mean cross_variance hn hδ

/-- The scaled cross term `√n (∑ u w)/n` does not concentrate, but it is
bounded in probability uniformly in the width. -/
theorem cross_tail (hn : n ≠ 0) {R : ℝ} (hR : 0 < R) :
    (drawLaw n).real {z | R ≤ |√n * (gram z).2.2|} ≤ 1 / R ^ 2 := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have root : (0 : ℝ) < √n := Real.sqrt_pos.mpr hn'
  have sub : {z : Net n | R ≤ |√n * (gram z).2.2|} ⊆ {z | R / √n ≤ |(gram z).2.2|} := by
    intro z hz
    simp only [mem_ofPred_eq, abs_mul, abs_of_pos root] at hz ⊢
    rw [div_le_iff₀ root]
    linarith
  refine (measureReal_mono sub).trans ((gram_tail hn (div_pos hR root)).2.2.trans_eq ?_)
  rw [div_pow, Real.sq_sqrt hn'.le]
  field_simp

/-- A level `R` whose Chebyshev tail `1/R²` is below `ρ`. -/
theorem exists_bound {ρ : ℝ} (hρ : 0 < ρ) : ∃ R : ℝ, 1 ≤ R ∧ 1 / R ^ 2 < ρ := by
  have hR1 : 1 ≤ 1 + 1 / ρ := le_add_of_nonneg_right (by positivity)
  have hR : 0 < 1 + 1 / ρ := zero_lt_one.trans_le hR1
  refine ⟨1 + 1 / ρ, hR1, ?_⟩
  have one : 1 < ρ * (1 + 1 / ρ) := by
    have e : ρ * (1 + 1 / ρ) = ρ + 1 := by field_simp
    rw [e]; linarith
  rw [div_lt_iff₀ (pow_pos hR 2)]
  calc 1 < ρ * (1 + 1 / ρ) := one
    _ ≤ ρ * (1 + 1 / ρ) * (1 + 1 / ρ) := le_mul_of_one_le_right (by positivity) hR1
    _ = ρ * (1 + 1 / ρ) ^ 2 := by ring

/-! ## The scaled cross term is not concentrated near any point

Given the input weights `u`, the sum `∑ u w` is Gaussian with variance `∑ u²`.
Its density is bounded, so `√n (∑ u w)/n` puts little mass on a short interval. -/

/-- Standard normal vectors, used when conditioning on the input weights. -/
abbrev vecLaw (n : ℕ) : Measure (Fin n → ℝ) := Measure.pi fun _ ↦ gaussianReal 0 1

theorem dot_law (hn : n ≠ 0) (u : Fin n → ℝ) :
    (vecLaw n).map (fun w ↦ ∑ i, u i * w i) =
      gaussianReal 0 ⟨∑ i, u i ^ 2, Finset.sum_nonneg fun _ _ ↦ sq_nonneg _⟩ := by
  have law := GaussianMatrix.row_hasLaw (n := n) (n : ℝ≥0) u
  have e : GaussianMatrix.rowLaw n (n : ℝ≥0) = vecLaw n := by
    simp [GaussianMatrix.rowLaw, div_self (Nat.cast_ne_zero.mpr hn : (n : ℝ≥0) ≠ 0)]
  rw [e] at law
  rw [show (fun w : Fin n → ℝ ↦ ∑ i, u i * w i) = dotProduct u from rfl, law.map_eq]
  congr 1
  apply NNReal.eq
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  simp only [NNReal.coe_mk, NNReal.coe_natCast, meanSquare, average, Fintype.card_fin]
  field_simp
  rfl

/-- An interval carries Gaussian mass at most its length times the peak density. -/
theorem gaussian_interval {v : ℝ≥0} (hv : v ≠ 0) (a b : ℝ) :
    gaussianReal 0 v (Ioo a b) ≤ ENNReal.ofReal ((b - a) / √(2 * Real.pi * v)) := by
  have peak : 0 ≤ (√(2 * Real.pi * v))⁻¹ := inv_nonneg.mpr (Real.sqrt_nonneg _)
  rw [gaussianReal_apply 0 hv]
  calc ∫⁻ x in Ioo a b, gaussianPDF 0 v x
      ≤ ∫⁻ _ in Ioo a b, ENNReal.ofReal (√(2 * Real.pi * v))⁻¹ := by
        refine lintegral_mono fun x ↦ ENNReal.ofReal_le_ofReal ?_
        exact mul_le_of_le_one_right peak (Real.exp_le_one_iff.mpr
          (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (sq_nonneg _)) (by positivity)))
    _ = ENNReal.ofReal (√(2 * Real.pi * v))⁻¹ * ENNReal.ofReal (b - a) := by
        rw [setLIntegral_const, Real.volume_Ioo]
    _ = ENNReal.ofReal ((b - a) / √(2 * Real.pi * v)) := by
        rw [← ENNReal.ofReal_mul peak, div_eq_inv_mul]

/-- Anti-concentration: when the hidden mean square is at least one half, the scaled
cross term lies within `κ` of a given point `c` with probability at most `2κ`. -/
theorem cross_small (hn : n ≠ 0) (c : ℝ) {κ : ℝ} (hκ : 0 < κ) :
    (drawLaw n).real {z | |√n * (gram z).2.2 - c| < κ ∧ 1 / 2 ≤ (gram z).1} ≤ 2 * κ := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have root : (0 : ℝ) < √n := Real.sqrt_pos.mpr hn'
  have scale (S : ℝ) : √n * (S / n) = S / √n := by
    calc √n * (S / n) = √n * S / (√n * √n) := by rw [Real.mul_self_sqrt hn'.le, mul_div_assoc]
      _ = S / √n := by field_simp
  let e := MeasurableEquiv.arrowProdEquivProdArrow ℝ ℝ (Fin n)
  have mp : MeasurePreserving e (drawLaw n) ((vecLaw n).prod (vecLaw n)) :=
    measurePreserving_arrowProdEquivProdArrow ℝ ℝ (Fin n) (fun _ ↦ gaussianReal 0 1)
      (fun _ ↦ gaussianReal 0 1)
  let E : Set ((Fin n → ℝ) × (Fin n → ℝ)) :=
    {p | |(∑ i, p.1 i * p.2 i) / √n - c| < κ ∧ 1 / 2 ≤ (∑ i, p.1 i ^ 2) / n}
  have mE : MeasurableSet E := by
    have m₁ : Measurable fun p : (Fin n → ℝ) × (Fin n → ℝ) ↦
        |(∑ i, p.1 i * p.2 i) / √n - c| := by fun_prop
    have m₂ : Measurable fun p : (Fin n → ℝ) × (Fin n → ℝ) ↦ (∑ i, p.1 i ^ 2) / n := by fun_prop
    exact (measurableSet_lt m₁ measurable_const).inter (measurableSet_le measurable_const m₂)
  have pre : {z : Net n | |√n * (gram z).2.2 - c| < κ ∧ 1 / 2 ≤ (gram z).1} = e ⁻¹' E := by
    ext z
    have ez : e z = (fun i ↦ (z i).1, fun i ↦ (z i).2) := rfl
    simp only [mem_ofPred_eq, mem_preimage, E, gram, ez, scale]
  have slice (u : Fin n → ℝ) : vecLaw n (Prod.mk u ⁻¹' E) ≤ ENNReal.ofReal (2 * κ) := by
    by_cases hu : 1 / 2 ≤ (∑ i, u i ^ 2) / n
    · have sumBound : (n : ℝ) / 2 ≤ ∑ i, u i ^ 2 := by
        rw [le_div_iff₀ hn'] at hu; linarith
      let V : ℝ≥0 := ⟨∑ i, u i ^ 2, Finset.sum_nonneg fun _ _ ↦ sq_nonneg _⟩
      have hV : V ≠ 0 := fun h ↦ by
        have : (V : ℝ) = 0 := by rw [h]; rfl
        change ∑ i, u i ^ 2 = 0 at this
        linarith
      have sub : Prod.mk u ⁻¹' E ⊆
          (fun w ↦ ∑ i, u i * w i) ⁻¹' Ioo (√n * (c - κ)) (√n * (c + κ)) := by
        intro w hw
        obtain ⟨lo, hi⟩ := abs_lt.mp hw.1
        change √n * (c - κ) < ∑ i, u i * w i ∧ ∑ i, u i * w i < √n * (c + κ)
        constructor
        · have : c - κ < (∑ i, u i * w i) / √n := by linarith
          rw [lt_div_iff₀ root] at this; linarith
        · have : (∑ i, u i * w i) / √n < c + κ := by linarith
          rw [div_lt_iff₀ root] at this; linarith
      have wide : √(n : ℝ) ≤ √(2 * Real.pi * V) := by
        apply Real.sqrt_le_sqrt
        change (n : ℝ) ≤ 2 * Real.pi * ∑ i, u i ^ 2
        have := mul_le_mul Real.two_le_pi sumBound (by positivity) Real.pi_pos.le
        linarith
      calc vecLaw n (Prod.mk u ⁻¹' E)
          ≤ vecLaw n ((fun w ↦ ∑ i, u i * w i) ⁻¹' Ioo (√n * (c - κ)) (√n * (c + κ))) :=
            measure_mono sub
        _ = gaussianReal 0 V (Ioo (√n * (c - κ)) (√n * (c + κ))) := by
            rw [← dot_law hn u, Measure.map_apply (by fun_prop) measurableSet_Ioo]
        _ ≤ ENNReal.ofReal ((√n * (c + κ) - √n * (c - κ)) / √(2 * Real.pi * V)) :=
            gaussian_interval hV _ _
        _ ≤ ENNReal.ofReal (2 * κ) := by
            apply ENNReal.ofReal_le_ofReal
            rw [div_le_iff₀ (root.trans_le wide)]
            have := mul_le_mul_of_nonneg_left wide (by positivity : (0 : ℝ) ≤ 2 * κ)
            linarith
    · have empty : Prod.mk u ⁻¹' E = ∅ := by
        ext w; simp only [mem_preimage, E, mem_ofPred_eq, mem_empty_iff_false, iff_false]
        exact fun h ↦ hu h.2
      simp [empty]
  have whole : ((vecLaw n).prod (vecLaw n)) E ≤ ENNReal.ofReal (2 * κ) := by
    rw [Measure.prod_apply mE]
    calc ∫⁻ u, vecLaw n (Prod.mk u ⁻¹' E) ∂vecLaw n
        ≤ ∫⁻ _, ENNReal.ofReal (2 * κ) ∂vecLaw n := lintegral_mono slice
      _ = ENNReal.ofReal (2 * κ) := by simp
  rw [pre, measureReal_def, mp.measure_preimage mE.nullMeasurableSet]
  exact ENNReal.toReal_le_of_le_ofReal (by positivity) whole

/-! ## Continuity of the statistics update -/

/-- A family of coefficients is continuous when each of the seven is. -/
def ContinuousCoef {X : Type*} [TopologicalSpace X] (c : X → Coef) : Prop :=
  Continuous (fun x ↦ (c x).a₁) ∧ Continuous (fun x ↦ (c x).a₂) ∧
  Continuous (fun x ↦ (c x).b₁) ∧ Continuous (fun x ↦ (c x).b₂) ∧
  Continuous (fun x ↦ (c x).k₁) ∧ Continuous (fun x ↦ (c x).k₂) ∧ Continuous (fun x ↦ (c x).r)

theorem continuous_statsTrain {X : Type*} [TopologicalSpace X] {c : X → Coef}
    (hc : ContinuousCoef c) {S : X → ℝ × ℝ × ℝ} (hS : Continuous S) (data : ℕ → ℝ × ℝ) (t : ℕ) :
    Continuous fun x ↦ statsTrain (c x) data t (S x) := by
  obtain ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩ := hc
  induction t with
  | zero => exact hS
  | succ t ih =>
    simp only [statsTrain, statsStep]
    fun_prop

/-! ## Two limit lemmas -/

theorem tendsto_const_div_nat (C r : ℝ) :
    Tendsto (fun n : ℕ ↦ C / ((n : ℝ) * r ^ 2)) atTop (𝓝 0) :=
  (tendsto_const_div_atTop_nhds_zero_nat (C / r ^ 2)).congr fun n ↦ by rw [div_div, mul_comm]

/-- Continuous mapping at the point `(1, 1, 0)` where the averages concentrate. -/
theorem tendsto_gram {H : ℝ × ℝ × ℝ → ℝ} (hH : ContinuousAt H (1, 1, 0)) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z | δ ≤ |H (gram z) - H (1, 1, 0)|}) atTop (𝓝 0) := by
  obtain ⟨r, hr, close⟩ := Metric.continuousAt_iff.mp hH δ hδ
  have bound : ∀ᶠ n : ℕ in atTop,
      (drawLaw n).real {z | δ ≤ |H (gram z) - H (1, 1, 0)|} ≤ 5 / ((n : ℝ) * r ^ 2) := by
    filter_upwards [eventually_ne_atTop 0] with n hn
    obtain ⟨tA, tB, tC⟩ := gram_tail hn hr
    have sub : {z : Net n | δ ≤ |H (gram z) - H (1, 1, 0)|} ⊆
        ({z | r ≤ |(gram z).1 - 1|} ∪ {z | r ≤ |(gram z).2.1 - 1|}) ∪ {z | r ≤ |(gram z).2.2|} := by
      intro z hz
      by_contra miss
      simp only [mem_union, mem_ofPred_eq, not_or, not_le] at miss
      have near : dist (gram z) (1, 1, 0) < r := by
        simp only [Prod.dist_eq, Real.dist_eq, sub_zero]
        exact max_lt miss.1.1 (max_lt miss.1.2 miss.2)
      have small := close near
      rw [Real.dist_eq] at small
      exact absurd hz (not_le.mpr small)
    calc (drawLaw n).real {z | δ ≤ |H (gram z) - H (1, 1, 0)|}
        ≤ (drawLaw n).real (({z | r ≤ |(gram z).1 - 1|} ∪ {z | r ≤ |(gram z).2.1 - 1|}) ∪
            {z | r ≤ |(gram z).2.2|}) := measureReal_mono sub
      _ ≤ 2 / ((n : ℝ) * r ^ 2) + 2 / ((n : ℝ) * r ^ 2) + 1 / ((n : ℝ) * r ^ 2) :=
        (measureReal_union_le _ _).trans
          (add_le_add ((measureReal_union_le _ _).trans (add_le_add tA tB)) tC)
      _ = 5 / ((n : ℝ) * r ^ 2) := by ring
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (tendsto_const_div_nat 5 r)
    (Eventually.of_forall fun _ ↦ measureReal_nonneg) bound

/-- Continuous mapping with a bounded nuisance. The third argument
`F = √n (∑ u w)/n` does not converge, yet if `H` vanishes at `(1, 1, F, 0)` for
every `F`, then `H` at the statistics and at `1/n` tends to zero in probability. -/
theorem tendsto_zero_of_tight {H : ℝ × ℝ × ℝ × ℝ → ℝ} (hH : Continuous H)
    (zero : ∀ F, H (1, 1, F, 0) = 0) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n : ℕ ↦ (drawLaw n).real
      {z | δ ≤ |H ((gram z).1, (gram z).2.1, √n * (gram z).2.2, 1 / (n : ℝ))|}) atTop (𝓝 0) := by
  refine tendsto_order.2 ⟨fun a ha ↦ Eventually.of_forall fun _ ↦ ha.trans_le measureReal_nonneg,
    fun ρ hρ ↦ ?_⟩
  -- a bound `R` on the nuisance that fails with probability below `ρ/2`
  obtain ⟨R, hR1, tailR⟩ := exists_bound (half_pos hρ)
  have hR : 0 < R := zero_lt_one.trans_le hR1
  -- uniform continuity on a box that contains every typical statistic
  let K : Set (ℝ × ℝ × ℝ × ℝ) := Icc 0 2 ×ˢ Icc 0 2 ×ˢ Icc (-R) R ×ˢ Icc 0 1
  have hK : IsCompact K :=
      isCompact_Icc.prod (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc))
  obtain ⟨r₀, hr₀, close⟩ :=
    Metric.uniformContinuousOn_iff.mp (hK.uniformContinuousOn_of_continuous hH.continuousOn) δ hδ
  let r := min r₀ 1
  have hr : 0 < r := lt_min hr₀ one_pos
  have small : ∀ᶠ n : ℕ in atTop, 1 / (n : ℝ) < r :=
    tendsto_one_div_atTop_nhds_zero_nat.eventually (gt_mem_nhds hr)
  have rare : ∀ᶠ n : ℕ in atTop, 4 / ((n : ℝ) * r ^ 2) < ρ / 2 :=
    (tendsto_const_div_nat 4 r).eventually (gt_mem_nhds (half_pos hρ))
  filter_upwards [eventually_ne_atTop 0, small, rare] with n hn hsmall hrare
  obtain ⟨tA, tB, -⟩ := gram_tail hn hr
  have tF := cross_tail hn hR
  have sub : {z : Net n | δ ≤ |H ((gram z).1, (gram z).2.1, √n * (gram z).2.2, 1 / (n : ℝ))|} ⊆
      ({z | r ≤ |(gram z).1 - 1|} ∪ {z | r ≤ |(gram z).2.1 - 1|}) ∪
        {z | R ≤ |√n * (gram z).2.2|} := by
    intro z hz
    by_contra miss
    simp only [mem_union, mem_ofPred_eq, not_or, not_le] at miss
    obtain ⟨⟨mA, mB⟩, mF⟩ := miss
    have r1 : r ≤ 1 := min_le_right _ _
    have inv : (0 : ℝ) ≤ 1 / n := by positivity
    have hA := abs_lt.mp mA
    have hB := abs_lt.mp mB
    have hF := abs_lt.mp mF
    have inK : ((gram z).1, (gram z).2.1, √n * (gram z).2.2, 1 / (n : ℝ)) ∈ K :=
      ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, ⟨hF.1.le, hF.2.le⟩, inv, by linarith⟩
    have refK : ((1 : ℝ), (1 : ℝ), √n * (gram z).2.2, (0 : ℝ)) ∈ K :=
      ⟨⟨by norm_num, by norm_num⟩, ⟨by norm_num, by norm_num⟩, ⟨hF.1.le, hF.2.le⟩, le_rfl,
        by norm_num⟩
    have near : dist ((gram z).1, (gram z).2.1, √n * (gram z).2.2, 1 / (n : ℝ))
        ((1 : ℝ), (1 : ℝ), √n * (gram z).2.2, (0 : ℝ)) < r₀ := by
      simp only [Prod.dist_eq, Real.dist_eq, sub_self, abs_zero, sub_zero]
      have r0 : r ≤ r₀ := min_le_left _ _
      exact max_lt (mA.trans_le r0) (max_lt (mB.trans_le r0)
        (max_lt hr₀ (by rw [abs_of_nonneg inv]; exact hsmall.trans_le r0)))
    have bad := close _ inK _ refK near
    rw [Real.dist_eq, zero, sub_zero] at bad
    exact absurd hz (not_le.mpr bad)
  calc (drawLaw n).real {z | δ ≤ |H ((gram z).1, (gram z).2.1, √n * (gram z).2.2, 1 / (n : ℝ))|}
      ≤ (drawLaw n).real (({z | r ≤ |(gram z).1 - 1|} ∪ {z | r ≤ |(gram z).2.1 - 1|}) ∪
          {z | R ≤ |√n * (gram z).2.2|}) := measureReal_mono sub
    _ ≤ 2 / ((n : ℝ) * r ^ 2) + 2 / ((n : ℝ) * r ^ 2) + 1 / R ^ 2 :=
      (measureReal_union_le _ _).trans
        (add_le_add ((measureReal_union_le _ _).trans (add_le_add tA tB)) tF)
    _ = 4 / ((n : ℝ) * r ^ 2) + 1 / R ^ 2 := by ring
    _ < ρ := by linarith

end JaxHPLean.MuP
