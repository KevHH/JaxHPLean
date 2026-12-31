/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Probability.GaussianGateSpan

/-! Transferring the two-vector estimate when the scale of the second
Gaussian is chosen by the forward pass. Both scales may vanish. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Set
open scoped NNReal
variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Some combination `a * relu (y i) ^ 3 + b * (relu (y i) * z i)` of the cubed gate and the gate
times the noise `z` breaks the kurtosis bound `K`. This is the bad event of `gaussian_gate_span`,
with the coefficients chosen after the draw. -/
def badGateSpan (K : ℝ) (y z : ι → ℝ) : Prop :=
  ∃ a b : ℝ, ¬fourthControlled K (fun i ↦ a * relu (y i) ^ 3 + b * (relu (y i) * z i))

omit [Nonempty ι] in
theorem measurable_fourthControlled_bad (K : ℝ) :
    MeasurableSet {x : ι → ℝ | ¬fourthControlled K x} := by
  simp only [fourthControlled, not_le, meanSquare, average]
  apply measurableSet_lt <;> fun_prop

omit [Nonempty ι] in
private theorem badGateSpan_open (K : ℝ) :
    IsOpen {p : (ι → ℝ) × (ι → ℝ) | badGateSpan K p.1 p.2} := by
  let f := fun a b (p : (ι → ℝ) × (ι → ℝ)) i ↦ a * relu (p.1 i) ^ 3 + b * (relu (p.1 i) * p.2 i)
  have eq : {p : (ι → ℝ) × (ι → ℝ) | badGateSpan K p.1 p.2} =
      ⋃ a : ℝ, ⋃ b : ℝ, {p | K * (meanSquare (f a b p)) ^ 2 <
          average (fun i ↦ (f a b p i) ^ 4)} := by
    ext p; simp [badGateSpan, fourthControlled, not_le, f]
  rw [eq]; apply isOpen_iUnion; intro a; apply isOpen_iUnion; intro b
  apply isOpen_lt <;> dsimp only [meanSquare, average, f, relu] <;> fun_prop

omit [Nonempty ι] in
private theorem scale_bad (K : ℝ) (y z : ι → ℝ) {s : ℝ} (sp : 0 ≤ s) (t : ℝ) :
    badGateSpan K (fun i ↦ s * y i) (fun i ↦ t * z i) → badGateSpan K y z := by
  rintro ⟨a, b, fail⟩
  refine ⟨a * s ^ 3, b * s * t, ?_⟩
  have eq : (fun i ↦ a * relu (s * y i) ^ 3 + b * (relu (s * y i) * (t * z i))) =
      fun i ↦ a * s ^ 3 * relu (y i) ^ 3 + (b * s * t) * (relu (y i) * z i) := by
    have scale (i) : relu (s * y i) = s * relu (y i) := by
      unfold relu; rw [mul_max_of_nonneg _ _ sp, mul_zero]
    ext i; rw [scale]; ring
  rwa [← eq]

omit [Nonempty ι] in
theorem gaussianVector_scale (v : ℝ≥0) :
    MeasurePreserving (fun (z : ι → ℝ) i ↦ Real.sqrt (v : ℝ) * z i)
      (Measure.pi fun _ ↦ gaussianReal 0 1) (Measure.pi fun _ ↦ gaussianReal 0 v) := by
  apply measurePreserving_pi
  intro i
  refine ⟨by fun_prop, ?_⟩
  rw [gaussianReal_map_const_mul, mul_zero, mul_one]
  congr 1
  exact NNReal.eq (Real.sq_sqrt v.coe_nonneg)

private theorem compare_sections {X Y Z : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    [MeasurableSpace Z]
    (μ : Measure X) (ν : Measure Y) (η : Measure Z) [IsProbabilityMeasure μ]
        [IsProbabilityMeasure ν] [IsProbabilityMeasure η]
    {A : Set (X × Y)} {B : Set (X × Z)} (ma : MeasurableSet A) (mb : MeasurableSet B)
    (h : ∀ x, ν.real (Prod.mk x ⁻¹' A) ≤ η.real (Prod.mk x ⁻¹' B)) :
    (μ.prod ν).real A ≤ (μ.prod η).real B := by
  apply ENNReal.toReal_mono (measure_ne_top _ _)
  rw [Measure.prod_apply ma, Measure.prod_apply mb]
  exact lintegral_mono (fun x ↦
      (ENNReal.toReal_le_toReal (measure_ne_top _ _) (measure_ne_top _ _)).mp (h x))

/-- A conditional failure bound needs to hold only outside a bad event
in the first draw. Both probability terms keep their original measures. -/
theorem sections_le_add {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    (μ : Measure X) (ν : Measure Y) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {E : Set (X × Y)} (mE : MeasurableSet E) {A : Set X} (mA : MeasurableSet A)
    {b : ℝ} (bp : 0 ≤ b) (h : ∀ x ∉ A, ν.real (Prod.mk x ⁻¹' E) ≤ b) :
    (μ.prod ν).real E ≤ μ.real A + b := by
  let P := A ×ˢ (univ : Set Y)
  let S := E \ P
  have ms : MeasurableSet S := mE.diff (mA.prod MeasurableSet.univ)
  have each (x) : ν (Prod.mk x ⁻¹' S) ≤ ENNReal.ofReal b := by
    by_cases e : x ∈ A
    · have eq : Prod.mk x ⁻¹' S = ∅ := by ext y; simp [S, P, e]
      simp [eq]
    · apply (ENNReal.toReal_le_toReal (measure_ne_top _ _) ENNReal.ofReal_ne_top).mp
      rw [ENNReal.toReal_ofReal bp]
      exact (measureReal_mono (preimage_mono sdiff_subset) (measure_ne_top _ _)).trans (h x e)
  have mono : (μ.prod ν) S ≤ ENNReal.ofReal b := by
    rw [Measure.prod_apply ms]; simpa using lintegral_mono (μ := μ) each
  have out : (μ.prod ν).real S ≤ b :=
      (ENNReal.toReal_mono ENNReal.ofReal_ne_top mono).trans_eq (ENNReal.toReal_ofReal bp)
  have cover : E ⊆ P ∪ S := by
    intro p hp
    by_cases e : p ∈ P
    · exact Or.inl e
    · exact Or.inr ⟨hp, e⟩
  apply (measureReal_mono cover (measure_ne_top _ _)).trans
  apply (measureReal_union_le _ _).trans
  simpa only [P, measureReal_prod_prod, probReal_univ,
      mul_one] using add_le_add_right out ((μ.prod ν).real P)

omit [Nonempty ι] in
/-- A Gaussian forward vector may reveal arbitrary additional information.
Given that information, the second probe needs only an iid centered Gaussian
law with some conditional variance. The two coefficients of the actual
signal are completely unrestricted. -/
theorem gaussian_gate_transfer {K C : ℝ}
    (base : (Measure.pi fun _ : ι ↦ MuP.unitLaw).real
      {p | badGateSpan K (fun i ↦ (p i).1) (fun i ↦ (p i).2)} ≤ C / Fintype.card ι)
    {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    (μ : Measure X) (ν : Measure Y) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (y : X → ι → ℝ) (my : Measurable y) (v : ℝ≥0)
    (ylaw : HasLaw y (Measure.pi fun _ ↦ gaussianReal 0 v) μ)
    (noise : X → Y → ι → ℝ) (zlaw : ∀ x, ∃ u : ℝ≥0,
        HasLaw (noise x) (Measure.pi fun _ ↦ gaussianReal 0 u) ν)
    (g : X × Y → ι → ℝ) (mg : Measurable g)
    (span : ∀ x w, ∃ a b : ℝ, ∀ i, g (x, w) i = a * relu (y x i) ^ 3 + b *
        (relu (y x i) * noise x w i)) :
    (μ.prod ν).real {p | ¬fourthControlled K (g p)} ≤ C / Fintype.card ι := by
  let γ := Measure.pi fun _ : ι ↦ gaussianReal 0 1
  let ψ := Measure.pi fun _ : ι ↦ gaussianReal 0 v
  let S := {p : (ι → ℝ) × (ι → ℝ) | badGateSpan K p.1 p.2}
  have ms := (badGateSpan_open (ι := ι) K).measurableSet
  let A := {p : X × Y | ¬fourthControlled K (g p)}
  let B := {p : X × (ι → ℝ) | badGateSpan K (y p.1) p.2}
  have ma : MeasurableSet A := (measurable_fourthControlled_bad K).preimage mg
  have mb : MeasurableSet B := by
    let select := fun p : X × (ι → ℝ) ↦ (y p.1, p.2)
    have m : Measurable select := (my.comp measurable_fst).prodMk measurable_snd
    exact (m ms : MeasurableSet (select ⁻¹' S))
  have first : (μ.prod ν).real A ≤ (μ.prod γ).real B := by
    apply compare_sections μ ν γ ma mb
    intro x
    obtain ⟨u, law⟩ := zlaw x
    have sec : MeasurableSet {w : ι → ℝ | badGateSpan K (y x) w} :=
      (measurable_prodMk_left : Measurable (Prod.mk (y x) : (ι → ℝ) → _)) ms
    apply (measureReal_mono (s₂ :=
        {w | badGateSpan K (y x) (noise x w)}) _ (measure_ne_top _ _)).trans
    · rw [law.measureReal_eq sec, ← (gaussianVector_scale u).hasLaw.measureReal_eq sec]
      apply measureReal_mono _ (measure_ne_top _ _)
      intro z bad
      apply scale_bad K (y x) z zero_le_one (Real.sqrt u)
      simpa using bad
    rintro w fail
    obtain ⟨a, b, form⟩ := span x w
    exact ⟨a, b, fun h ↦ fail ((funext form).symm ▸ h)⟩
  have applyY : (μ.prod γ).real B = (ψ.prod γ).real S :=
    ((ylaw.measurePreserving my).prod (MeasurePreserving.id γ)).hasLaw.measureReal_eq ms
  have scale := ((gaussianVector_scale (ι := ι) v).prod (MeasurePreserving.id γ)).hasLaw
  have clean : (ψ.prod γ).real S ≤ (γ.prod γ).real S := by
    change ((Measure.pi fun _ : ι ↦ gaussianReal 0 v).prod γ).real {p | p ∈ S} ≤ _
    rw [← scale.measureReal_eq (p := fun p ↦ p ∈ S) ms]
    apply measureReal_mono _ (measure_ne_top _ _)
    rintro ⟨y', z⟩ bad
    apply scale_bad K y' z (Real.sqrt_nonneg _) 1; simpa using! bad
  have pair := measurePreserving_arrowProdEquivProdArrow ℝ ℝ ι (fun _ ↦ gaussianReal 0 1)
      (fun _ ↦ gaussianReal 0 1)
  exact first.trans (applyY.le.trans (clean.trans
    ((pair.hasLaw.measureReal_eq (p := fun p ↦ p ∈ S) ms).symm.le.trans base)))

end JaxHPLean.Transformer.BranchSignal
