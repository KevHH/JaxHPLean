/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Probability.GaussianOperator
public import JaxHPLean.CompleteP.Model.InitializationLaw

/-! Control of a Gaussian readout along the span of an adaptively selected
small set of hidden-unit columns. At a fixed dictionary this estimate uses
only the number of columns and support size. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.GaussianMatrix
open MeasureTheory ProbabilityTheory Finset
open scoped NNReal
variable {ι κ Ω : Type*} [Fintype ι] [Nonempty ι] [Fintype κ] [MeasurableSpace Ω]
local notation "E" => EuclideanSpace ℝ ι

/-- A radius-two test direction has Gaussian variance 4v. -/
private theorem direction_tail (μ : Measure Ω) [IsProbabilityMeasure μ] (w : Ω → ι → ℝ) (v : ℝ≥0)
    (hv : 0 < v) (law : HasLaw w (Measure.pi fun _ ↦ gaussianReal 0 v) μ) (z : E) (unit : ‖z‖ = 2)
    {t : ℝ} (ht : 0 ≤ t) :
    μ.real {ω | t < |∑ i, z i * w ω i|} ≤ 2 * Real.exp (-t ^ 2 / (16 * v)) := by
  let f := fun ω ↦ ∑ i, z i * w ω i
  have Z := (row_law v (fun i ↦ z i)).comp law
  have len : (∑ j, z j ^ 2) = 4 := by rw [← EuclideanSpace.real_norm_sq_eq, unit]; norm_num
  rw [len, show ((4 : ℝ).toNNReal) = 4 by norm_num] at Z
  have m := mean_comp (f := fun x : ℝ ↦ Real.exp (x ^ 2 / (4 * (v * 4 : ℝ≥0)))) Z
    (exp_square_mean (v * 4) (mul_pos hv (by norm_num)))
  let a := Real.exp (t ^ 2 / (16 * v))
  let X := fun ω ↦ Real.exp ((f ω) ^ 2 / (16 * v))
  have simpvar : 4 * ((v * 4 : ℝ≥0) : ℝ) = 16 * (v : ℝ) := by push_cast; ring
  simp only [simpvar, Function.comp_def] at m
  have tail := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := X)
      (.of_forall fun _ ↦ (Real.exp_pos _).le) m.1 a
  rw [m.2] at tail
  have ap : 0 < a := Real.exp_pos _
  have sm := (le_div_iff₀' ap).mpr tail
  apply (measureReal_mono (μ := μ) (s₂ := {ω | a ≤ X ω}) _ (measure_ne_top _ _)).trans
  · rw [show 2 * Real.exp (-t ^ 2 / (16 * v)) = 2 / a by simp [a, Real.exp_neg, div_eq_mul_inv]]
    have root : Real.sqrt 2 ≤ 2 := (Real.sqrt_le_iff).mpr ⟨by norm_num, by norm_num⟩
    exact sm.trans (div_le_div_of_nonneg_right root ap.le)
  intro ω large
  apply Real.exp_le_exp.mpr
  apply div_le_div_of_nonneg_right _ (by positivity)
  simpa only [sq_abs] using pow_le_pow_left₀ ht (le_of_lt large) 2

private def readoutForm (w : ι → ℝ) := innerSL ℝ (WithLp.toLp 2 w : E)

omit [Nonempty ι] in
private theorem form_apply (w : ι → ℝ) (z : E) : readoutForm w z = ∑ i, z i * w i := by
  simp [readoutForm, innerSL_apply_apply, PiLp.inner_apply]

/-- Tail for a fixed subspace of any rank, including rank zero. -/
theorem subspace_tail (μ : Measure Ω) [IsProbabilityMeasure μ] (w : Ω → ι → ℝ) (v : ℝ≥0)
    (hv : 0 < v) (law : HasLaw w (Measure.pi fun _ ↦ gaussianReal 0 v) μ) (V : Submodule ℝ E)
    {t : ℝ} (ht : 0 ≤ t) :
    μ.real {ω | ∃ z ∈ V, t * ‖z‖ < |∑ i, z i * w ω i|} ≤
      (5 : ℝ) ^ Module.finrank ℝ V * (2 * Real.exp (-t ^ 2 / (16 * v))) := by
  classical
  obtain ⟨centers, size, unit, cover⟩ := sphere_net V
  let A := fun ω ↦ (readoutForm (w ω)).comp V.subtypeL
  let event := fun (z : V) ↦ {ω | t < ‖A ω z‖}
  have tail (z : centers) : μ.real (event z.val) ≤ 2 * Real.exp (-t ^ 2 / (16 * v)) := by
    simpa only [event, A, ContinuousLinearMap.comp_apply, Submodule.subtypeL_apply, form_apply,
        Real.norm_eq_abs] using
      direction_tail μ w v hv law (z.val : E) (unit _ z.property) ht
  apply (measureReal_mono (μ := μ) (s₂ := ⋃ z : centers, event z.val) _ (measure_ne_top _ _)).trans
  · apply (measureReal_iUnion_fintype_le _).trans ((sum_le_sum fun z _ ↦ tail z).trans ?_)
    simp only [sum_const, Finset.card_univ, Fintype.card_coe, nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast size) (by positivity)
  rintro ω ⟨z, hz, fail⟩
  by_contra miss
  have op := net_bound (A ω) centers cover ht (fun z mem ↦ le_of_not_gt fun h ↦
      miss (Set.mem_iUnion.mpr ⟨⟨z, mem⟩, h⟩))
  have le := (A ω).le_of_opNorm_le op (⟨z, hz⟩ : V)
  have small : |∑ i, z i * w ω i| ≤ t * ‖z‖ := by
    simpa only [A, ContinuousLinearMap.comp_apply, Submodule.subtypeL_apply, form_apply,
      Real.norm_eq_abs] using! le
  exact not_lt_of_ge small fail

/-- A linear combination of at most m dictionary columns has excessive
alignment with the readout. Coefficients and support may depend on the readout. -/
def sparseReadout (D : κ → ι → ℝ) (w : ι → ℝ) (m : ℕ) (t : ℝ) : Prop :=
  ∃ P : Finset κ, P.card ≤ m ∧ ∃ a : κ → ℝ,
    let z := fun i ↦ ∑ j ∈ P, a j * D j i
    t * Real.sqrt (∑ i, z i ^ 2) < |∑ i, z i * w i|

omit [Nonempty ι] [Fintype κ] in
theorem isOpen_sparseReadout (m : ℕ) (t : ℝ) :
    IsOpen {p : (κ → ι → ℝ) × (ι → ℝ) | sparseReadout p.1 p.2 m t} := by
  let U := fun (P : Finset κ) (a : κ → ℝ) ↦ {p : (κ → ι → ℝ) × (ι → ℝ) |
    t * Real.sqrt (∑ i, (∑ j ∈ P, a j * p.1 j i) ^ 2) < |∑ i, (∑ j ∈ P, a j * p.1 j i) * p.2 i|}
  have eq : {p : (κ → ι → ℝ) × (ι → ℝ) | sparseReadout p.1 p.2 m t} =
      ⋃ (P : Finset κ) (_ : P.card ≤ m) (a : κ → ℝ), U P a := by
    ext p
    simp [sparseReadout, U]
  rw [eq]
  exact isOpen_iUnion fun P ↦ isOpen_iUnion fun _ ↦ isOpen_iUnion fun a ↦
    isOpen_lt (by fun_prop) (by fun_prop)

omit [Nonempty ι] in
private theorem support_count (m : ℕ) {A : ℝ} (hA : 1 ≤ A) :
    (∑ P ∈ ((univ : Finset κ).powerset.filter fun P ↦ P.card ≤ m), (5 : ℝ) ^ P.card) ≤
      A ^ m * (1 + 5 / A) ^ Fintype.card κ := by
  classical
  have pos : 0 < A := lt_of_lt_of_le zero_lt_one hA
  let S := (univ : Finset κ).powerset.filter fun P ↦ P.card ≤ m
  calc
    _ ≤ ∑ P ∈ S, A ^ m * (5 / A) ^ P.card := by
      apply sum_le_sum
      intro P mem
      have size := (mem_filter.mp mem).2
      have eq : (5 : ℝ) ^ P.card = A ^ P.card * (5 / A) ^ P.card := by rw [← mul_pow]; field_simp
      rw [eq]
      exact mul_le_mul_of_nonneg_right (pow_le_pow_right₀ hA size) (by positivity)
    _ = A ^ m * ∑ P ∈ S, (5 / A) ^ P.card := (mul_sum ..).symm
    _ ≤ A ^ m * ∑ P ∈ (univ : Finset κ).powerset, (5 / A) ^ P.card :=
      mul_le_mul_of_nonneg_left
        (sum_le_sum_of_subset_of_nonneg (filter_subset ..) (by intros; positivity)) (by positivity)
    _ = _ := by
      have eq := prod_one_add (f := fun _ : κ ↦ 5 / A) univ
      simpa only [prod_const, card_univ] using congrArg (fun x : ℝ ↦ A ^ m * x) eq.symm

/-- Uniform finite-sample bound over all supports and all real coefficients.
A trades off the size of the dictionary and the number of selected columns. -/
theorem sparseReadout_tail (μ : Measure Ω) [IsProbabilityMeasure μ] (w : Ω → ι → ℝ) (v : ℝ≥0)
    (hv : 0 < v) (law : HasLaw w (Measure.pi fun _ ↦ gaussianReal 0 v) μ)
    (D : κ → ι → ℝ) (m : ℕ) {t A : ℝ} (ht : 0 ≤ t) (hA : 1 ≤ A) :
    μ.real {ω | sparseReadout D (w ω) m t} ≤
      A ^ m * (1 + 5 / A) ^ Fintype.card κ * (2 * Real.exp (-t ^ 2 / (16 * v))) := by
  classical
  let cols := fun j ↦ (WithLp.toLp 2 (D j) : E)
  let spanP := fun (P : Finset κ) ↦ Submodule.span ℝ (↑(P.image cols) : Set E)
  let S := (univ : Finset κ).powerset.filter fun P ↦ P.card ≤ m
  let bad := fun (P : Finset κ) ↦ {ω | ∃ z ∈ spanP P, t * ‖z‖ < |∑ i, z i * w ω i|}
  let b := 2 * Real.exp (-t ^ 2 / (16 * v))
  have tail (P : S) : μ.real (bad P) ≤ (5 : ℝ) ^ P.val.card * b := by
    apply (subspace_tail μ w v hv law (spanP P) ht).trans
    apply mul_le_mul_of_nonneg_right _ (by positivity)
    apply pow_le_pow_right₀ (by norm_num)
    exact (finrank_span_finset_le_card (R := ℝ) (P.val.image cols)).trans card_image_le
  apply (measureReal_mono (μ := μ) (s₂ := ⋃ P : S, bad P.val) _ (measure_ne_top _ _)).trans
  · apply (measureReal_iUnion_fintype_le _).trans ((sum_le_sum fun P _ ↦ tail P).trans ?_)
    rw [← sum_mul, Finset.sum_coe_sort S (fun P ↦ (5 : ℝ) ^ P.card)]
    exact mul_le_mul_of_nonneg_right (support_count (κ := κ) m hA) (by positivity)
  rintro ω ⟨P, sz, a, fail⟩
  have mem : P ∈ S := mem_filter.mpr ⟨mem_powerset.mpr (subset_univ _), sz⟩
  let z : E := ∑ j ∈ P, a j • cols j
  have zs : z ∈ spanP P := Submodule.sum_mem _ fun j hj ↦
    Submodule.smul_mem _ _ (Submodule.subset_span (mem_image_of_mem cols hj))
  have zi (i : ι) : z i = ∑ j ∈ P, a j * D j i := by simp [z, cols]
  have len : Real.sqrt (∑ i, z i ^ 2) = ‖z‖ :=
      by rw [← EuclideanSpace.real_norm_sq_eq, Real.sqrt_sq (norm_nonneg _)]
  exact Set.mem_iUnion.mpr ⟨⟨P, mem⟩, z, zs, by simpa only [← len, zi] using fail⟩

end JaxHPLean.GaussianMatrix

namespace JaxHPLean.Transformer
open MeasureTheory ProbabilityTheory GaussianMatrix
open scoped NNReal
variable {s : Shape}

/-- Include the stream coordinate axes alongside the hidden columns. A vector
supported on a few channels can then be removed in the same subspace test. -/
def withAxes {ι κ : Type*} [DecidableEq ι] (D : κ → ι → ℝ) : κ ⊕ ι → ι → ℝ
  | .inl j, i => D j i
  | .inr j, i => if j = i then 1 else 0

theorem sparseReadout_withAxes {ι κ : Type*} [Fintype ι] [DecidableEq ι] (D : κ → ι → ℝ)
    (w : ι → ℝ) (m : ℕ) (t : ℝ) (bad : sparseReadout D w m t) :
    sparseReadout (withAxes D) w m t := by
  obtain ⟨P, sz, a, hit⟩ := bad
  refine ⟨P.map (Function.Embedding.inl (β := ι)), by simpa using sz, Sum.elim a (fun _ ↦ 0), ?_⟩
  simpa only [Finset.sum_map, Function.Embedding.inl_apply, Sum.elim_inl, withAxes] using hit

/-- `sparseReadout_tail` for the readout row of `word` against a dictionary built measurably
from the down-projection of layer `l`. The readout row is independent of the down-projection, so
the proof resamples the readout with every other weight held fixed (`refresh_bounds`). -/
private theorem dictionary_readout {κ : Type*} [Fintype κ] (r : Recipe)
    (extend : (Hidden s → Channel s → ℝ) → κ → Channel s → ℝ) (meas : Measurable extend)
    {v : ℝ≥0} (hv : 0 < v)
    (l : Layer s) (word : Token s) (m : ℕ) {t A : ℝ} (ht : 0 ≤ t) (hA : 1 ≤ A) :
    (standardLaw s r v).real {θ | sparseReadout (extend (fun j i ↦ θ (.down l i j)))
        (fun i ↦ θ (.readout word i)) m t} ≤
      A ^ m * (1 + 5 / A) ^ Fintype.card κ * (2 * Real.exp (-t ^ 2 / (16 * v))) := by
  classical
  let μ := standardLaw s r v
  let D := fun (θ : Weights s) ↦ extend (fun j i ↦ θ (.down l i j))
  let w := fun (θ : Weights s) (i : Channel s) ↦ θ (.readout word i)
  let bad := fun (d : κ → Channel s → ℝ) ↦ {θ | sparseReadout d (w θ) m t}
  let U := {θ : Weights s | sparseReadout (D θ) (w θ) m t}
  let B := A ^ m * (1 + 5 / A) ^ Fintype.card κ * (2 * Real.exp (-t ^ 2 / (16 * v)))
  have openSet := (isOpen_sparseReadout (κ := κ) (ι := Channel s) m t).measurableSet
  have measurableU : MeasurableSet U := openSet.preimage (f := fun θ ↦ (D θ, w θ))
      ((meas.comp (by fun_prop)).prodMk (by dsimp [w]; fun_prop))
  have mbad (d : κ → Channel s → ℝ) : MeasurableSet (bad d) :=
    openSet.preimage (f := fun θ ↦ (d, w θ)) (by dsimp [w]; fun_prop)
  have init := init_laws s r v (Measure.dirac 1)
  have inj : Function.Injective (Parameter.readout (s := s) word) := fun _ _ h ↦
      (Parameter.readout.inj h).2
  have law : HasLaw w (Measure.pi fun _ ↦ gaussianReal 0 v) μ :=
    (init.2.precomp inj).hasLaw_pi fun i ↦ by
      simpa [marginal, CompleteP.multiplier] using init.1 (.readout word i)
  let choose : Parameter s → Bool := fun p ↦ match p with | .readout .. => true | _ => false
  let f := U.indicator (1 : Weights s → ℝ)
  have bounds := refresh_bounds (marginal (s := s) r v (Measure.dirac 1)) choose f
    (fun _ ↦ 0) (fun _ ↦ B) (measurable_const.indicator measurableU)
    (fun θ ↦ Set.indicator_nonneg (fun _ _ ↦ zero_le_one) θ) (integrable_const _)
    (integrable_const _) (by
      intro θ
      have eq : (fun ζ ↦ f (refresh choose θ ζ)) = (bad (D θ)).indicator (1 : Weights s → ℝ) := by
        funext ζ
        change (if sparseReadout (D θ) (w ζ) m t then 1 else 0) = _
        rfl
      rw [eq]
      refine ⟨(integrable_const _).indicator (mbad _), ?_, ?_⟩
      · rw [integral_indicator_one (mbad _)]
        exact measureReal_nonneg
      · rw [integral_indicator_one (mbad _)]
        exact sparseReadout_tail μ w v hv law (D θ) m ht hA)
  simpa only [f, integral_indicator_one measurableU, integral_const, probReal_univ,
      one_smul] using bounds.upper

/-- Fraction of stream width allowed by the finite support count at
readout tolerance ε and per-coordinate variance v. -/
def sparseFraction (v : ℝ≥0) (ε : ℝ) :=
  let c := ε ^ 2 / (64 * v)
  c / (1 + Real.log (1 + 20 / c))

/-- For each alignment tolerance there is a positive hidden-support fraction
with exponentially small failure, independent of width, depth, and layer. Here
the support budget is a fraction of the stream width; the tests use 4N hidden columns and N
coordinate axes. -/
theorem sparse_axes_fraction_explicit {v : ℝ≥0} (hv : 0 < v) {ε : ℝ} (he : 0 < ε) :
    let p := sparseFraction v ε
    ∃ c : ℝ, 0 < p ∧ 0 < c ∧ ∀ (s : Shape) (r : Recipe) (l : Layer s) (word : Token s) (m : ℕ),
      let N : ℝ := Fintype.card (Channel s)
      (m : ℝ) ≤ p * N → (standardLaw s r v).real {θ |
        sparseReadout (withAxes (fun j i ↦ θ (.down l i j))) (fun i ↦ θ (.readout word i)) m
          (ε * Real.sqrt N)} ≤ 2 * Real.exp (-c * N) := by
  let c := ε ^ 2 / (64 * v)
  have cp : 0 < c := by dsimp [c]; positivity
  let A := 1 + 20 / c
  have hA : 1 ≤ A := le_add_of_nonneg_right (by positivity)
  have Ap : 0 < A := lt_of_lt_of_le zero_lt_one hA
  have lp := Real.log_nonneg hA
  let p := c / (1 + Real.log A)
  have pp : 0 < p := div_pos cp (by positivity)
  have pl : p * Real.log A ≤ c := calc
    _ ≤ p * (1 + Real.log A) := mul_le_mul_of_nonneg_left (by linarith) pp.le
    _ = c := div_mul_cancel₀ _ (by positivity)
  have four : 4 * Real.log (1 + 5 / A) ≤ c := by
    have le := Real.log_le_sub_one_of_pos (show 0 < 1 + 5 / A by positivity)
    have ac : 20 ≤ c * A := by dsimp [A]; rw [mul_add, mul_one, mul_div_cancel₀ _ cp.ne']; linarith
    calc
      _ ≤ 4 * (5 / A) := by linarith
      _ = 20 / A := by ring
      _ ≤ c := (div_le_iff₀ Ap).mpr ac
  refine ⟨c, pp, cp, ?_⟩
  intro s r l word m N size
  have N0 : 0 ≤ N := Nat.cast_nonneg _
  have card : (Fintype.card (Hidden s ⊕ Channel s) : ℝ) = 5 * N := by
    dsimp [N, Hidden, Channel]; simp [Fintype.card_prod]; ring
  have sumsize : (m : ℝ) * Real.log A ≤ c * N := calc
    _ ≤ p * N * Real.log A := mul_le_mul_of_nonneg_right size lp
    _ = p * Real.log A * N := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right pl N0
  have expPow (b : ℝ) (pos : 0 < b) (k : ℕ) : b ^ k = Real.exp ((k : ℝ) * Real.log b) := by
    rw [Real.exp_natCast_mul, Real.exp_log pos]
  have cost : (ε * Real.sqrt N) ^ 2 / (16 * v) = 4 * c * N := by
    rw [mul_pow, Real.sq_sqrt N0]
    dsimp [c]; ring
  have meas : Measurable (withAxes (ι := Channel s) (κ := Hidden s)) := by
    apply Measurable.of_eval; intro j
    cases j with
    | inl j => exact measurable_pi_apply j
    | inr j => apply Measurable.of_eval; intro i; exact measurable_const
  apply (dictionary_readout r withAxes meas hv l word m
    (mul_nonneg he.le (Real.sqrt_nonneg _)) hA).trans
  rw [expPow A Ap, expPow (1 + 5 / A) (by positivity), card, ← Real.exp_add,
    show -(ε * Real.sqrt N) ^ 2 / (16 * v) = -(4 * c * N) by rw [neg_div, cost],
    mul_left_comm, ← Real.exp_add]
  apply mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (by norm_num)
  nlinarith only [sumsize, mul_le_mul_of_nonneg_right four N0, mul_nonneg cp.le N0]

/-- A polynomial lower bound on the support fraction is convenient when
the tolerated alignment decreases with a truncation threshold. -/
theorem sparseFraction_lower {v : ℝ≥0} (hv : 0 < v) {t : ℝ} (ht : 0 < t) (one : t ≤ 1) :
    t ^ 4 / ((64 * (v : ℝ)) ^ 2 * (1 / (64 * v) + 20)) ≤ sparseFraction v t := by
  let q := 64 * (v : ℝ)
  let c := t ^ 2 / q
  have qp : 0 < q := by dsimp [q]; positivity
  have cp : 0 < c := by dsimp [c]; positivity
  have le : c ≤ 1 / q :=
      div_le_div_of_nonneg_right (by nlinarith [mul_nonneg ht.le (sub_nonneg.mpr one)]) qp.le
  have log := Real.log_le_sub_one_of_pos (show 0 < 1 + 20 / c by positivity)
  have den : 0 < 1 + Real.log (1 + 20 / c) := by
    have one : 1 ≤ 1 + 20 / c := by linarith [div_pos (by norm_num : (0 : ℝ) < 20) cp]
    have := Real.log_nonneg one
    positivity
  change t ^ 4 / (q ^ 2 * (1 / q + 20)) ≤ c / (1 + Real.log (1 + 20 / c))
  calc
    _ = c ^ 2 / (1 / q + 20) := by dsimp [c]; rw [div_pow, ← div_div]; ring_nf
    _ ≤ c ^ 2 / (c + 20) := div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (by linarith)
    _ = c / (1 + 20 / c) := by field_simp
    _ ≤ _ := div_le_div_of_nonneg_left cp.le den (by linarith)

end JaxHPLean.Transformer
