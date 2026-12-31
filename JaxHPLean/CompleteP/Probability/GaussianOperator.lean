/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Probability.MatrixBounds
public import Mathlib.MeasureTheory.Covering.BesicovitchVectorSpace
public import Mathlib.Analysis.InnerProductSpace.PiL2

/-! A finite Euclidean covering transfers fixed-direction Gaussian estimates
to the spectral norm, uniformly over inputs selected after initialization. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.GaussianMatrix
open MeasureTheory ProbabilityTheory
open scoped NNReal
variable {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
local notation "E" => EuclideanSpace ℝ ι

/-- A one-net for the sphere of radius two. Each center has squared length
four, so all tests have precisely the same Gaussian variance. -/
theorem sphere_net (F : Type*) [NormedAddCommGroup F] [NormedSpace ℝ F] [FiniteDimensional ℝ F] :
    ∃ centers : Finset F, centers.card ≤ 5 ^ Module.finrank ℝ F ∧
    (∀ z ∈ centers, ‖z‖ = 2) ∧ ∀ x : F, ‖x‖ = 2 → ∃ z ∈ centers, ‖x - z‖ < 1 := by
  classical
  let good := fun (s : Finset F) ↦ (∀ z ∈ s, ‖z‖ = 2) ∧ ∀ x ∈ s, ∀ y ∈ s, x ≠ y → 1 ≤ ‖x - y‖
  let cards := {n : ℕ | ∃ s : Finset F, good s ∧ s.card = n}
  have cap (s : Finset F) (ok : good s) : s.card ≤ 5 ^ Module.finrank ℝ F := by
    simpa using Besicovitch.card_le_of_separated s (fun z hz ↦ (ok.1 z hz).le) ok.2
  have bound : BddAbove cards := by
    refine ⟨5 ^ Module.finrank ℝ F, ?_⟩
    rintro n ⟨s, hs, eq⟩; exact eq ▸ cap s hs
  have seed : cards.Nonempty := ⟨0, ∅, by simp [good], rfl⟩
  obtain ⟨s, hs, largest⟩ := Nat.sSup_mem seed bound
  refine ⟨s, cap s hs, hs.1, ?_⟩
  intro x hx
  by_contra! far
  have absent : x ∉ s := by intro mem; have := far x mem; norm_num at this
  have larger : good (insert x s) := by
    constructor
    · intro z hz; rcases Finset.mem_insert.mp hz with rfl | hz; exact hx; exact hs.1 _ hz
    · intro y hy z hz ne
      rcases Finset.mem_insert.mp hy with eq | ymem
      · subst y; rcases Finset.mem_insert.mp hz with eq | zmem
        · exact (ne eq.symm).elim
        · exact far _ zmem
      · rcases Finset.mem_insert.mp hz with eq | zmem
        · subst z; rw [norm_sub_rev]; exact far y ymem
        · exact hs.2 _ ymem _ zmem ne
  have bigger := le_csSup bound (show (insert x s).card ∈ cards from ⟨_, larger, rfl⟩)
  rw [Finset.card_insert_of_notMem absent, largest] at bigger; omega

/-- The matrix `W`, indexed by (row, column), as a continuous linear map of Euclidean space. Its
operator norm is the spectral norm of `W`. -/
def matrixOperator (W : ι × ι → ℝ) : E →L[ℝ] E := by
  classical
  exact LinearMap.toContinuousLinearMap (Matrix.toEuclideanLin (fun i j ↦ W (i, j)))

omit [Nonempty ι] in
theorem continuous_matrixOperator : Continuous (matrixOperator (ι := ι)) := by
  let L : (ι × ι → ℝ) →ₗ[ℝ] (E →L[ℝ] E) := {
    toFun := matrixOperator
    map_add' := by
      intro W V
      apply ContinuousLinearMap.ext; intro x
      ext i
      change (∑ j, (W (i, j) + V (i, j)) * x j) = (∑ j, W (i, j) * x j) + ∑ j, V (i, j) * x j
      simp only [add_mul, Finset.sum_add_distrib]
    map_smul' := by
      intro a W
      apply ContinuousLinearMap.ext; intro x
      ext i
      change (∑ j, (a * W (i, j)) * x j) = a * ∑ j, W (i, j) * x j
      simp only [mul_assoc, Finset.mul_sum] }
  exact L.continuous_of_finiteDimensional

theorem net_bound {F G : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] [NormedAddCommGroup G]
    [NormedSpace ℝ G]
    (A : F →L[ℝ] G) (centers : Finset F) (cover : ∀ x : F, ‖x‖ = 2 → ∃ z ∈ centers, ‖x - z‖ < 1)
    {b : ℝ} (hb : 0 ≤ b) (tested : ∀ z ∈ centers, ‖A z‖ ≤ b) : ‖A‖ ≤ b := by
  have estimate : ‖A‖ ≤ (b + ‖A‖) / 2 := by
    apply ContinuousLinearMap.opNorm_le_of_unit_norm (by positivity)
    intro x unit
    let y := (2 : ℝ) • x
    have yn : ‖y‖ = 2 := by simp [y, norm_smul, unit]
    obtain ⟨z, mem, near⟩ := cover y yn
    have dist := (A.le_opNorm (y - z)).trans (mul_le_mul_of_nonneg_left near.le (norm_nonneg A))
    have norm : ‖A y‖ = 2 * ‖A x‖ := by simp [y, norm_smul]
    have tri : ‖A y‖ ≤ ‖A (y - z)‖ + ‖A z‖ := by
      simpa only [map_sub, sub_add_cancel] using norm_add_le (A (y - z)) (A z)
    linarith only [dist, tri, norm, tested z mem]
  linarith

/-- The spectral norm of an n-by-n Gaussian matrix with entry variance u
exceeds 8√(nu) with probability at most (5/8)^n. -/
theorem operator_tail (μ : Measure Ω) [IsProbabilityMeasure μ] (W : Ω → ι × ι → ℝ) (u : ℝ≥0)
    (hu : 0 < u)
    (law : HasLaw W (Measure.pi fun _ ↦ gaussianReal 0 u) μ) :
    μ.real {ω | 8 * Real.sqrt ((Fintype.card ι : ℝ) * u) < ‖matrixOperator (W ω)‖} ≤
      (5 / 8 : ℝ) ^ Fintype.card ι := by
  classical
  obtain ⟨centers, size, unit, cover⟩ := sphere_net (EuclideanSpace ℝ ι)
  rw [finrank_euclideanSpace] at size
  let n := Fintype.card ι
  let C := 8 * Real.sqrt ((n : ℝ) * u)
  have cp : 0 ≤ C := by dsimp [C]; positivity
  let event := fun (z : E) ↦ {ω | C < ‖matrixOperator (W ω) z‖}
  have test (z : E) (hz : z ∈ centers) : μ.real (event z) ≤ (1 / 8 : ℝ) ^ n := by
    let X := fun ω i ↦ ∑ j, (z j) * W ω (i, j)
    have law' := probe_law μ W u law (fun j ↦ z j)
    have len : (∑ j, z j ^ 2) = 4 := by rw [← EuclideanSpace.real_norm_sq_eq, unit z hz]; norm_num
    rw [len, show ((4 : ℝ).toNNReal) = 4 by norm_num] at law'
    apply (measureReal_mono (μ := μ) (s₂ := {ω | 16 * (((u * 4 : ℝ≥0) : ℝ)) ≤
        meanSquare (X ω)}) ?_ (measure_ne_top _ _)).trans
      (meanSquare_tail μ (mul_pos hu (by norm_num)) X law')
    intro ω large
    change C < ‖matrixOperator (W ω) z‖ at large
    have sq := pow_le_pow_left₀ cp large.le 2
    rw [EuclideanSpace.real_norm_sq_eq] at sq
    have same (i) : (matrixOperator (W ω) z) i = X ω i := by
      change ∑ j, W ω (i, j) * z j = ∑ j, z j * W ω (i, j); simp only [mul_comm]
    simp only [same, C, mul_pow] at sq
    rw [Real.sq_sqrt (show (0 : ℝ) ≤ (n : ℝ) * u by positivity)] at sq
    change 16 * (((u * 4 : ℝ≥0) : ℝ)) ≤ (∑ i, X ω i ^ 2) / (n : ℝ)
    apply (le_div_iff₀ (Nat.cast_pos.mpr Fintype.card_pos)).mpr
    simp only [NNReal.coe_mul, NNReal.coe_ofNat]; linarith only [sq]
  have sub : {ω | C < ‖matrixOperator (W ω)‖} ⊆ ⋃ z : centers, event z.val := by
    intro ω big; by_contra miss
    exact (not_lt_of_ge (net_bound _ centers cover cp (fun z hz ↦ le_of_not_gt fun h ↦
        miss (Set.mem_iUnion.mpr ⟨⟨z, hz⟩, h⟩)))) big
  apply (measureReal_mono sub (measure_ne_top _ _)).trans
    ((measureReal_iUnion_fintype_le _).trans ?_)
  apply (Finset.sum_le_sum (s := Finset.univ) (fun z _ ↦ test z.val z.property)).trans
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_coe, nsmul_eq_mul]
  have cap : (centers.card : ℝ) ≤ (5 : ℝ) ^ n := by exact_mod_cast size
  exact (mul_le_mul_of_nonneg_right cap (by positivity)).trans_eq (by rw [← mul_pow]; norm_num [n])

omit [Nonempty ι] in
/-- The Euclidean spectral norm also bounds RMS gain because the input and
output have the same number of channels. -/
theorem rms_operator (W : ι × ι → ℝ) (x : ι → ℝ) :
    rms (applyMatrix W x) ≤ ‖matrixOperator W‖ * rms x := by
  let z := WithLp.toLp 2 x
  have h := pow_le_pow_left₀ (norm_nonneg _) ((matrixOperator W).le_opNorm z) 2
  rw [mul_pow, EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq] at h
  change (∑ i, applyMatrix W x i ^ 2) ≤ ‖matrixOperator W‖ ^ 2 * (∑ i, x i ^ 2) at h
  apply (sq_le_sq₀ (show 0 ≤ rms _ from Real.sqrt_nonneg _)
    (mul_nonneg (norm_nonneg _) (show 0 ≤ rms x from Real.sqrt_nonneg _))).mp
  rw [mul_pow, rms_sq, rms_sq]; unfold meanSquare average; rw [← mul_div_assoc]
  exact div_le_div_of_nonneg_right h (Nat.cast_nonneg _)

end JaxHPLean.GaussianMatrix
