/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.Normalization.HiddenAdjointLaw
public import JaxHPLean.CompleteP.MLP.Normalization.MLPObservedCenter
public import JaxHPLean.CompleteP.MLP.Normalization.MLPNormTraining
public import JaxHPLean.CompleteP.MLP.Normalization.MLPObservedTail
public import JaxHPLean.CompleteP.Probability.GroupCoverage

/-! Uniform control of the actual singleton normalization update at any
selected MLP. All probabilities are under the finite transformer law. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory GaussianMatrix Filter Set
open scoped NNReal Topology
variable {s : Shape}

/-- Unit-rate normalization statistic on the training token itself. -/
def singletonNormMoment (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (ε finalε : ℝ) :=
  unitNormMoment (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ target) ε finalε l
    (incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0)

theorem measurable_singletonNormMoment (r : Recipe) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (ε finalε : ℝ) :
    Measurable (fun θ ↦ singletonNormMoment r θ sl u target l ε finalε) := by
  let next := fun θ ↦ firstWeights (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ target)
    1 ε finalε 0 0
  let x := fun θ ↦ incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
  have mn : Measurable next := trained_measurable (B := 1) (T := 1) r sl _ _ _ _ _ _ _ _ 1
  have mx : Measurable x := (measurable_pi_apply 0).comp (streamAt_measurable r sl _ _)
  change Measurable (fun θ ↦ rms (fun j ↦ normInputImage r θ (next θ) l (x θ) j ^ 2))
  dsimp only [normInputImage, normalize, rms, meanSquare, average]
  fun_prop

private theorem probe_caps {κ ι Ω : Type*} [Fintype κ] [Nonempty κ] [Fintype ι] [Nonempty ι]
    [MeasurableSpace Ω] (μ : Measure Ω) (W : Ω → κ × ι → ℝ)
    (v : ℝ≥0) (law : HasLaw W (iidEntries κ ι v) μ) (x : ι → ℝ) :
    let F := 1 + eighthCap 1
    let S := (v : ℝ) * ∑ i, x i ^ 2
    let y := fun w j ↦ ∑ i, x i * W w (j, i)
    μ.real {w | F * S < meanSquare (y w) ∨ F * S ^ 2 < average (fun j ↦ y w j ^ 4)} ≤
        eighthVariance / Fintype.card κ := by
  intro F S y
  have base := gaussian_relative_moments μ _ y (probe_law μ W v law x)
  simpa only [NNReal.coe_mul, Real.coe_toNNReal _ (Finset.sum_nonneg fun _ _ ↦
      sq_nonneg _)] using base

private def centerCap (V K : ℝ) := 8 * ((1 + eighthCap 1) + K * (1 + eighthCap 1) ^ 2) * V ^ 2
private def momentCap (V K : ℝ) := Real.sqrt (8 * (centerCap V K + 8 * (2 + eighthCap V)))

private theorem norm_good_event (r : Recipe) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (ε finalε K J : ℝ) :
    MeasurableSet {θ : Weights s | fourthControlled K (hiddenAdjoint r θ sl u target l) ∧
      J < singletonNormMoment r θ sl u target l ε finalε} := by
  have mg := (measurable_fourthControlled_bad K).preimage (measurable_hiddenAdjoint r sl u target l)
  have ok :
      MeasurableSet {θ : Weights s | fourthControlled K (hiddenAdjoint r θ sl u target l)} := by
    convert mg.compl using 1; ext θ; exact (Classical.not_not).symm
  exact ok.inter (measurableSet_lt measurable_const (measurable_singletonNormMoment ..))

/-- With every weight outside the up matrix of the MLP at layer `l` fixed at an initialized
draw, redraw the up matrix from its iid law. The probability that the hidden adjoint is
fourth-moment controlled while the singleton normalization moment exceeds `momentCap` is
`O(1 / N)`. -/
private theorem norm_fixed_up (r : Recipe) (v : ℝ≥0) (θ : Weights s) (fixed : initialized θ = θ)
    (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s) {ε finalε K : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) (kp : 0 ≤ K) :
    let var := hiddenVariance r s v
    let μ := iidEntries (Hidden s) (Channel s) var
    let V := 4 * (v : ℝ) * r.baseWidth
    μ.real {U | let w := installUp θ l U
      fourthControlled K (hiddenAdjoint r w sl u target l) ∧
        momentCap V K < singletonNormMoment r w sl u target l ε finalε} ≤
      eighthVariance / Fintype.card (Hidden s) + (eighthVariance / Fintype.card (Channel s) +
        (eighthVariance + 3 * V ^ 2) / Fintype.card (Hidden s)) := by
  intro var μ V
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
  let z := normalize r θ (.mlp l) x
  let Q := hiddenObservation r θ sl u target l
  let R := fun p : UMat s × UMat s × UMat s ↦ refreshObserved z Q p.1 p.2.1 p.2.2
  let y := fun (a : UMat s) j ↦ ∑ i, z i * a (j, i)
  let F := 1 + eighthCap 1
  let cap := momentCap V K
  let E := {U : UMat s | let w := installUp θ l U
    fourthControlled K (hiddenAdjoint r w sl u target l) ∧ cap <
        singletonNormMoment r w sl u target l ε finalε}
  have law : MeasurePreserving R (μ.prod (μ.prod μ)) μ :=
    (gaussian_observed_norm_step r v θ sl u target l 1 ε finalε zero_lt_one zero_lt_one).1
  have mi : Measurable (installUp θ l) := by
    apply Measurable.of_eval
    intro p
    cases p <;> dsimp only [installUp] <;> first | exact measurable_const | split <;> fun_prop
  have mE : MeasurableSet E := (norm_good_event r sl u target l ε finalε K cap).preimage mi
  have mr : MeasurableSet (R ⁻¹' E) := mE.preimage law.measurable
  let A := {a : UMat s | F * ((var : ℝ) * ∑ i, z i ^ 2) ^ 2 < average (fun j ↦ y a j ^ 4)}
  have ma : MeasurableSet A :=
      measurableSet_lt measurable_const (by dsimp only [y, average]; fun_prop)
  have fa : μ.real A ≤ eighthVariance / Fintype.card (Hidden s) :=
    (measureReal_mono (fun _ h ↦ Or.inr h) (measure_ne_top _ _)).trans
      (probe_caps μ id var (MeasurePreserving.id μ).hasLaw z)
  have ev : 0 ≤ eighthVariance := variance_nonneg _ _
  have residual : 0 ≤ (eighthVariance + 3 * V ^ 2) / Fintype.card (Hidden s) := by positivity
  have noise : 0 ≤ eighthVariance / Fintype.card (Channel s) := by positivity
  apply (law.hasLaw.measureReal_eq (p := fun U ↦ U ∈ E) mE).symm.le.trans
  apply (sections_le_add μ (μ.prod μ) mr ma (add_nonneg noise residual) _).trans
      (add_le_add_left fa _)
  intro a goodA
  let q := Q (y a)
  let g := fun (b : UMat s) i ↦ ∑ j, q j * b (j, i)
  let B := {b : UMat s | F * ((var : ℝ) * ∑ j, q j ^ 2) < meanSquare (g b)}
  have mb : MeasurableSet B :=
      measurableSet_lt measurable_const
        (by dsimp only [g, meanSquare, average]; fun_prop)
  have tr := measurePreserving_piCongrLeft (fun _ : Channel s × Hidden s ↦ gaussianReal 0 var)
      (Equiv.prodComm (Hidden s) (Channel s))
  have fb : μ.real B ≤ eighthVariance / Fintype.card (Channel s) :=
    (measureReal_mono (fun _ h ↦ Or.inl h)
        (measure_ne_top _ _)).trans (probe_caps μ (fun b p ↦ b p.swap) var tr.hasLaw q)
  apply (sections_le_add μ μ (mr.preimage measurable_prodMk_left) mb residual _).trans
    (add_le_add_left fb _)
  intro b goodB
  obtain ⟨d, size, dir⟩ := observed_normalization_direction r θ fixed sl u target l he hf a b
  let action := fun (c : UMat s) j ↦ ∑ i, d i * refreshObserved z Q a b c (j, i)
  let w := fun c ↦ installUp θ l (refreshObserved z Q a b c)
  let next := fun c ↦ firstWeights (B := 1) (T := 1) r (w c) sl (fun _ _ ↦ u)
    (fun _ _ ↦ target) 1 ε finalε 0 0
  change ∀ c j, normInputImage r (w c) (next c) l x j = action c j at dir
  have budget : (var : ℝ) * ∑ i, d i ^ 2 ≤ V := by
    apply (mul_le_mul_of_nonneg_left size var.coe_nonneg).trans_eq
    rw [mul_left_comm, fan_variance]; dsimp only [V]; ring
  apply (measureReal_mono (s₂ := {c | 8 * (2 + eighthCap V) <
      average (fun j ↦ (action c j - action 0 j) ^ 4)})
    _ (measure_ne_top _ _)).trans (refreshObserved_fourth_tail var z d Q a b budget)
  intro c hit
  obtain ⟨spread, large⟩ : fourthControlled K (hiddenAdjoint r (w c) sl u target l) ∧
    cap < singletonNormMoment r (w c) sl u target l ε finalε := hit
  have obs := hiddenObservation_at_up r θ sl u target l (refreshObserved z Q a b c)
  dsimp only at obs
  change Q (fun j ↦ ∑ i, z i * refreshObserved z Q a b c (j, i)) =
      hiddenAdjoint r (w c) sl u target l at obs
  rw [funext (refreshObserved_products z Q a b c).1] at obs
  have fp : 0 ≤ F := by dsimp only [F]; positivity [eighthCap_nonneg 1]
  have width : Fintype.card (Channel s) ≤ Fintype.card (Hidden s) := by simp [Channel, Hidden]
  have cf := observed_center_fourth z d Q a b var.coe_nonneg fp kp width (le_of_not_gt goodA)
      (le_of_not_gt goodB) (obs.symm ▸ spread)
  have center : average (fun j ↦ action 0 j ^ 4) ≤ centerCap V K := cf.trans
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) budget 2) (by positivity))
  by_contra small
  have resid : average (fun j ↦ (action c j - action 0 j) ^ 4) ≤ 8 * (2 + eighthCap V) :=
      le_of_not_gt small
  have sum := fourth_add (action 0) (fun j ↦ action c j - action 0 j)
  simp only [add_sub_cancel] at sum
  have moment : average (fun j ↦ action c j ^ 4) ≤ 8 * (centerCap V K + 8 * (2 + eighthCap V)) :=
    sum.trans (mul_le_mul_of_nonneg_left (add_le_add center resid) (by norm_num))
  change cap < unitNormMoment _ _ _ _ _ _ _ _ _ at large
  unfold unitNormMoment at large
  rw [installed_up_prefix] at large
  change cap < rms (fun j ↦ normInputImage r (w c) (next c) l x j ^ 2) at large
  simp_rw [dir] at large
  exact (not_lt_of_ge (show rms (fun j ↦ action c j ^ 2) ≤ cap from
    by simpa only [rms, meanSquare, ← pow_mul] using! Real.sqrt_le_sqrt moment)) large


/-- For any vocabulary, token, label and selected MLP, the unit-rate
statistic of the actual singleton gradient is bounded by one constant
with failure at most C/N. Both constants are independent of depth. -/
theorem gaussian_singleton_norm_moment (r : Recipe) (v : ℝ≥0) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) :
    ∃ J ≥ (0 : ℝ), ∃ C : ℝ, ∀ (s : Shape) (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s),
      (standardLaw s r v).real {θ | J < singletonNormMoment r θ sl u target l ε finalε} ≤ C /
          Fintype.card (Channel s) := by
  obtain ⟨K, kp, Cq, back⟩ := gaussian_hidden_adjoint r v
  let V := 4 * (v : ℝ) * r.baseWidth
  let J := momentCap V K
  refine ⟨J, Real.sqrt_nonneg _, (Cq + 2 * eighthVariance + 3 * V ^ 2) / 4 + eighthVariance, ?_⟩
  intro s sl u target l
  let N := (Fintype.card (Channel s) : ℝ)
  let H := (Fintype.card (Hidden s) : ℝ)
  let b := eighthVariance / H + (eighthVariance / N + (eighthVariance + 3 * V ^ 2) / H)
  let good := fun θ ↦ fourthControlled K (hiddenAdjoint r θ sl u target l)
  let E := {θ : Weights s | good θ ∧ J < singletonNormMoment r θ sl u target l ε finalε}
  have me : MeasurableSet E := norm_good_event ..
  have joint : (standardLaw s r v).real E ≤ b := by
    apply mlp_matrix_bound r v l E me
    intro θ fixed var
    let μ := iidEntries (Hidden s) (Channel s) var
    let ν := iidEntries (Channel s) (Hidden s) var
    let pair := fun p : (Hidden s × Channel s → ℝ) × (Channel s × Hidden s → ℝ) ↦
        installDown (installUp θ l p.1) l p.2
    have mp : MeasurableSet (pair ⁻¹' E) := me.preimage (measurable_installMatrices θ l)
    have swap := Measure.measurePreserving_swap (μ := ν) (ν := μ)
    have ev : 0 ≤ eighthVariance := variance_nonneg _ _
    have bp : 0 ≤ b := by dsimp only [b, H, N]; positivity
    apply (swap.hasLaw.measureReal_eq (p := fun p ↦ p ∈ pair ⁻¹' E) mp).symm.le.trans
    apply (sections_le_add ν μ (mp.preimage swap.measurable)
        (A := ∅) MeasurableSet.empty bp _).trans_eq
      (by simp)
    intro D _
    let w := installDown θ l D
    have fw : initialized w = w :=
        by ext p; have h := congrFun fixed p; cases p <;> first | rfl | exact h
    have commute (U) : pair (U, D) = installUp w l U := by ext p; cases p <;> rfl
    have secEq : Prod.mk D ⁻¹' (Prod.swap ⁻¹' (pair ⁻¹' E)) = {U | installUp w l U ∈ E} := by
      ext U; change pair (U, D) ∈ E ↔ _; rw [commute]; rfl
    rw [secEq]
    exact norm_fixed_up r v w fw sl u target l he hf kp.le
  apply (measureReal_mono (s₂ := {θ | ¬good θ} ∪ E) (by
    intro θ h; by_cases e : good θ; exact Or.inr ⟨e, h⟩; exact Or.inl e) (measure_ne_top _ _)).trans
      ((measureReal_union_le _ _).trans ((add_le_add (back s sl u target l) joint).trans_eq _))
  have shape : H = 4 * N := hidden_card s
  change Cq / H + b = _ / N
  dsimp only [b]; rw [shape]; ring

/-- At a single training token with any vocabulary and label, the whole
MLP's raw output moves at most Kη in RMS for all first-step rates up to
one on one event. The local residual adds the factor 1/depthRatio. -/
theorem gaussian_singleton_mlp_upper (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) :
    ∃ K > (0 : ℝ), ∃ C : ℝ, ∀ (s : Shape) (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s),
      (standardLaw s r v).real {θ | let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
        ∃ η ∈ Ioc (0 : ℝ) 1, ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
          let next := firstWeights (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ target)
            η ε finalε β₁ β₂
          η * K < rms (mlp next l (normalize r next (.mlp l) x) -
              mlp θ l (normalize r θ (.mlp l) x))} ≤
            8 * (5 / 8 : ℝ) ^ Fintype.card (Channel s) + C / Fintype.card (Channel s) := by
  obtain ⟨J, jp, C, law⟩ := gaussian_singleton_norm_moment r v he hf
  let B := (r.baseWidth : ℝ)
  let D := 8 * Real.sqrt ((v : ℝ) * B)
  let Y := 1 + eighthCap ((v : ℝ) * B)
  let K := normMovementCap B D Y J
  have bp : 0 ≤ B := Nat.cast_nonneg _
  have dn : 0 ≤ D := by dsimp only [D]; positivity
  have yp : 0 ≤ Y := by dsimp only [Y]; positivity [eighthCap_nonneg ((v : ℝ) * B)]
  have kp : 0 < K := by dsimp only [K, normMovementCap]; positivity
  refine ⟨K, kp, C + eighthVariance / 4, ?_⟩
  intro s sl u target l
  let x := fun θ ↦ incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
  let A := {θ : Weights s | J < singletonNormMoment r θ sl u target l ε finalε}
  let E := {θ : Weights s | ∃ (ins outs : Batch s 1 1), ∃ η ∈ Ioc (0 : ℝ) 1,
      ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
      let next := firstWeights (B := 1) (T := 1) r θ sl ins outs η ε finalε β₁ β₂
      η * normMovementCap B D Y (unitNormMoment (B := 1)
          (T := 1) r θ sl ins outs ε finalε l (x θ)) <
        rms (mlp next l (normalize r next (.mlp l) (x θ)) - mlp θ l (normalize r θ (.mlp l) (x θ)))}
  have conditional := gaussian_mlp_norm_upper (B := 1)
      (T := 1) r v hv sl (fun _ : Fin 1 ↦ u) l 0 he hf
  apply (measureReal_mono (s₂ := A ∪ E) _ (measure_ne_top _ _)).trans
      ((measureReal_union_le _ _).trans ((add_le_add (law s sl u target l) conditional).trans_eq _))
  · rintro θ ⟨η, rate, β₁, h₁, β₂, h₂, large⟩
    by_cases hot : θ ∈ A
    · exact Or.inl hot
    · have cap : singletonNormMoment r θ sl u target l ε finalε ≤ J := le_of_not_gt hot
      have mono : normMovementCap B D Y (singletonNormMoment r θ sl u target l ε finalε) ≤ K := by
        dsimp only [K, normMovementCap]; gcongr
      exact Or.inr ⟨(fun _ _ ↦ u), (fun _ _ ↦ target), η, rate, β₁, h₁, β₂, h₂,
        (mul_le_mul_of_nonneg_left mono rate.1.le).trans_lt large⟩
  · rw [hidden_card]
    ring

/-- A positive fraction of channels of any preselected whole MLP moves
between cη/d and Cη/d under the first binary singleton update. The
same high-probability draw covers the entire fixed learning-rate window
and all admissible betas along every joint width-depth path. -/
theorem gaussian_mlp_coordinate_band (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) :
    ∃ p > (0 : ℝ), ∃ lo > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ w > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | ∃ η ∈ Ioc (0 : ℝ) w, ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
          coordinateFraction r θ (sl k) (u k) (.mlp (l k)) η ε finalε β₁ β₂ lo hi <
              p}) atTop (𝓝 0) := by
  obtain ⟨J, jp, C, stat⟩ := gaussian_singleton_norm_moment r v he hf
  obtain ⟨p, pp, c, cp, h, hp, w, wp, band⟩ := gaussian_mlp_band_of_norm_moment r v hv he hf jp
  refine ⟨p, pp, c, cp, h, hp, w, wp, ?_⟩
  intro heads dims layers wide deep sl u l
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let A := fun k ↦ {θ : Weights (s k) | J < singletonNormMoment r θ (sl k) (u k) 0 (l k) ε finalε}
  let E := fun k ↦ {θ : Weights (s k) | ∃ η ∈ Ioc (0 : ℝ) w, ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
    coordinateFraction r θ (sl k) (u k) (.mlp (l k)) η ε finalε β₁ β₂ c h < p}
  have vanish : Tendsto (fun k ↦ (standardLaw (s k) r v).real (A k)) atTop (𝓝 0) :=
    squeeze_zero (fun _ ↦ measureReal_nonneg) (fun k ↦ stat (s k) (sl k) (u k) 0 (l k))
        (tendsto_const_nhds.div_atTop wide)
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _
    (by simpa only [add_zero] using vanish.add (band heads dims layers wide deep sl u l))
  intro k
  apply (measureReal_mono (s₂ := A k ∪ ((A k)ᶜ ∩ E k)) (by
    intro θ hθ; by_cases e : θ ∈ A k; exact Or.inl e; exact Or.inr ⟨e, hθ⟩)
        (measure_ne_top _ _)).trans
    ((measureReal_union_le _ _).trans (add_le_add_right _ _))
  apply measureReal_mono _ (measure_ne_top _ _)
  exact fun θ hθ ↦ ⟨le_of_not_gt hθ.1, hθ.2⟩

/-- At prescribed rates in the fixed window, the fraction of MLPs on one
initialization missing the two-sided coordinate band tends to zero in probability. -/
theorem gaussian_mlp_band_coverage (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) :
    ∃ p > (0 : ℝ), ∃ c > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ w > (0 : ℝ), ∀ {β₁ β₂ : ℝ}, β₁ < 1 → β₂ < 1 →
        ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (η : ℕ → ℝ),
      (∀ k, η k ∈ Ioc (0 : ℝ) w) → ∀ δ > (0 : ℝ),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | δ ≤ share (fun l : Layer s ↦ {z |
          coordinateFraction r z (sl k) (u k) (.mlp l) (η k) ε finalε β₁ β₂ c hi <
              p}) θ}) atTop (𝓝 0) := by
  obtain ⟨p, pp, c, cp, hi, hp, w, wp, lim⟩ := gaussian_mlp_coordinate_band r v hv he hf
  refine ⟨p, pp, c, cp, hi, hp, w, wp, ?_⟩
  intro β₁ β₂ h₁ h₂ heads dims layers wide deep sl u η rate δ hd
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let A := fun k (l : Layer (s k)) ↦
      {z : Weights (s k) | coordinateFraction r z (sl k) (u k) (.mlp l) (η k) ε finalε β₁ β₂ c hi <
          p}
  apply share_limit (fun k ↦ standardLaw (s k) r v) A _ _ hd
  · intro k l
    exact measurableSet_lt (coordinateFraction_measurable (d := dims k) (L := layers k)
      r (sl k) (u k) (.mlp l) (η k) c hi he hf h₁ h₂) measurable_const
  · intro l
    apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (lim heads dims layers wide deep sl u l)
    exact fun k ↦ measureReal_mono (fun θ hit ↦ ⟨η k, rate k, β₁, h₁, β₂, h₂, hit⟩)
        (measure_ne_top _ _)

end JaxHPLean.Transformer.BranchSignal
