/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Remainder.LabelFrequency
public import JaxHPLean.CompleteP.Remainder.FirstStepRemainder
public import JaxHPLean.CompleteP.Signal.BranchReadout

/-! At a fixed positive base rate, hard label counts can make an actual AdamW
update nearly linear in every whole residual group on the same draw. The
batch is chosen after initialization and uses one repeated input token. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set GaussianMatrix
open scoped Topology NNReal
variable {h d L B : ℕ+}
local notation "S" => binaryShape h d L

/-- For a differentiable two-logit map, a shrinking parameter displacement
z·v(z) has a vanishing relative remainder whenever its limiting direction
has a strictly positive margin derivative. The tangent is taken along the
actual segment at each z. -/
private theorem small_response {s : Shape} (θ : Weights s) (f : Weights s → Fin 2 → ℝ)
    (hf : ∀ j, DifferentiableAt ℝ (fun w ↦ f w j) θ)
    (v : ℝ → Weights s) (dv : DifferentiableAt ℝ v 0)
    (positive : 0 < fderiv ℝ (fun w ↦ f w 0) θ (v 0) - fderiv ℝ (fun w ↦ f w 1) θ (v 0))
    {δ : ℝ} (hd : 0 < δ) :
    let out := fun z (a : ℝ) ↦ f (θ + a • (z • v z))
    ∀ᶠ z in 𝓝[>] (0 : ℝ), 0 < tangent (out z) 0 - tangent (out z) 1 ∧
      0 < rms (tangent (out z)) ∧ rms (remainder (out z)) < δ * rms (tangent (out z)) := by
  intro out
  let lin := fun z j ↦ fderiv ℝ (fun w ↦ f w j) θ (v z)
  have angular (z : ℝ) (j : Fin 2) : tangent (out z) j = z * lin z j := by
    have d := ((hasDerivAt_id' (0 : ℝ)).smul_const (z • v z)).const_add θ
    have d' : HasDerivAt (fun a : ℝ ↦ θ + a • (z • v z)) (z • v z) 0 := by simpa using d
    have comp := (show HasFDerivAt (fun w ↦ f w j) (fderiv ℝ (fun w ↦ f w j) θ)
      (θ + (0 : ℝ) • (z • v z)) by simpa using (hf j).hasFDerivAt).comp_hasDerivAt 0 d'
    simpa only [lin, map_smul, smul_eq_mul] using! comp.deriv
  have path : HasDerivAt (fun z : ℝ ↦ θ + z • v z) (v 0) 0 := by
    simpa using (((hasDerivAt_id' (0 : ℝ)).smul dv.hasDerivAt).const_add θ)
  let normErr := fun z j ↦ (f (θ + z • v z) j - f θ j) / z - lin z j
  have linear (j) : ContinuousAt (fun z ↦ lin z j) 0 :=
    (fderiv ℝ (fun w ↦ f w j) θ).continuous.continuousAt.comp dv.continuousAt
  have error (j) : Tendsto (fun z ↦ normErr z j) (𝓝[>] 0) (𝓝 0) := by
    have comp := (show HasFDerivAt (fun w ↦ f w j) (fderiv ℝ (fun w ↦ f w j) θ)
        (θ + (0 : ℝ) • v 0) by simpa using (hf j).hasFDerivAt).comp_hasDerivAt 0 path
    have sec : Tendsto (fun z ↦ (f (θ + z • v z) j - f θ j) / z) (𝓝[>] 0) (𝓝 (lin 0 j)) := by
      have lim := comp.tendsto_slope.mono_left
        (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun _ x ↦ x.ne'))
      apply lim.congr; intro z; simp [slope_def_field]
    simpa only [sub_self] using sec.sub ((linear j).tendsto.mono_left nhdsWithin_le_nhds)
  have cr : Continuous (fun y : Fin 2 → ℝ ↦ rms y) := by unfold rms meanSquare average; fun_prop
  have err := cr.continuousAt.tendsto.comp (tendsto_pi_nhds.mpr error)
  have normLim : Tendsto (fun z ↦ rms (normErr z)) (𝓝[>] 0) (𝓝 0) := by
    simpa [Function.comp_def, rms, meanSquare, average] using err
  have tanLim : Tendsto (fun z ↦ rms (lin z)) (𝓝[>] 0) (𝓝 (rms (lin 0))) :=
    cr.continuousAt.tendsto.comp (tendsto_pi_nhds.mpr fun j ↦
        (linear j).tendsto.mono_left nhdsWithin_le_nhds)
  have gap : Tendsto (fun z ↦ lin z 0 - lin z 1) (𝓝[>] 0) (𝓝 (lin 0 0 - lin 0 1)) :=
    ((linear 0).sub (linear 1)).tendsto.mono_left nhdsWithin_le_nhds
  have nr : 0 < rms (lin 0) := by
    have le := (le_abs_self _).trans (binary_difference (lin 0))
    change 0 < lin 0 0 - lin 0 1 at positive
    linarith
  filter_upwards [self_mem_nhdsWithin, gap.eventually_const_lt positive,
    tanLim.eventually_const_lt nr, normLim.eventually_lt (tanLim.const_mul δ)
        (mul_pos hd nr)] with z hz mg tp le
  have zp : 0 < z := hz
  have tanNorm : rms (tangent (out z)) = z * rms (lin z) := by
    rw [funext (angular z), rms_scale, abs_of_pos zp]
  have rem (j) : remainder (out z) j = z * normErr z j := by
    change out z 1 j - out z 0 j - tangent (out z) j = _
    rw [angular]; dsimp [out, normErr]; simp only [one_smul, zero_smul, add_zero]; field_simp
  rw [tanNorm, funext rem, rms_scale, abs_of_pos zp, angular, angular, ← mul_sub]
  exact ⟨mul_pos zp mg, mul_pos zp tp, (mul_lt_mul_of_pos_left le zp).trans_eq (by ring)⟩

/-- Positive margin gradient in the branch gives a nonzero limiting response.
Here z is predicted class-one probability minus the observed class-one share. -/
private theorem group_response_near_match (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ)
    (u : Token S)
    (g : ResidualGroup S) {η ε finalε β₁ β₂ δ : ℝ} (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (hd : 0 < δ)
    (nz : ∃ p, owner p = some g ∧ gradient (fun w ↦ binaryMargin r w sl u) θ p ≠ 0) :
    ∀ᶠ z in 𝓝[>] (0 : ℝ), ∀ (B : ℕ+) (labels : Fin B → Fin 2),
      classOneProb (binaryMargin r θ sl u) - classOneShare labels = z →
      let out := copyStepLogits r θ sl u labels g η ε finalε β₁ β₂
      0 < tangent out 0 - tangent out 1 ∧ 0 < rms (tangent out) ∧ rms (remainder out) < δ *
          rms (tangent out) := by
  let f : Weights S → Fin 2 → ℝ := fun w ↦ logits r w sl (fun _ : Fin 1 ↦ u) 0
  let margin := fun w : Weights S ↦ binaryMargin r w sl u
  let G := gradient margin θ
  let gp := group (s := S) r η ε finalε 0
  let v := fun (z : ℝ) (p : Parameter S) ↦
    if owner p = some g then (gp p).rate * G p / (z * |G p| + (gp p).epsilon) else 0
  have ep (p) : 0 < (gp p).epsilon := group_epsilon_pos r η 0 he hf p
  have rate (p) : 0 < (gp p).rate := by
    cases p <;> (try cases ‹NormSite S›) <;>
      simp [gp, group, CompleteP.multiplier, widthRatio, depthRatio] <;> positivity
  have diff (j : Fin 2) : DifferentiableAt ℝ (fun w ↦ f w j) θ :=
    logits_differentiable r (θ := id) (z := θ) (fun _ ↦ by fun_prop) sl (fun _ : Fin 1 ↦ u) 0 j
  have dv : DifferentiableAt ℝ v 0 := by
    apply differentiableAt_pi.mpr; intro p
    by_cases own : owner p = some g
    · simp only [v, ite_eq_left own]; fun_prop (disch := simpa using (ep p).ne')
    · simp only [v, ite_eq_right own]; fun_prop
  have positive : 0 < fderiv ℝ (fun w ↦ f w 0) θ (v 0) - fderiv ℝ (fun w ↦ f w 1) θ (v 0) := by
    have md : fderiv ℝ margin θ = fderiv ℝ (fun w ↦ f w 0) θ - fderiv ℝ (fun w ↦ f w 1) θ :=
      ((diff 0).hasFDerivAt.sub (diff 1).hasFDerivAt).fderiv
    change 0 < (fderiv ℝ (fun w ↦ f w 0) θ - fderiv ℝ (fun w ↦ f w 1) θ) (v 0)
    have dm : DifferentiableAt ℝ margin θ := (diff 0).sub (diff 1)
    rw [← md, fderiv_eq_sum_gradient dm]
    have term (p) : v 0 p * G p = if owner p = some g then (gp p).rate * G p ^ 2 /
        (gp p).epsilon else 0 := by
      by_cases own : owner p = some g <;> simp [v, own]; ring
    change 0 < ∑ p, v 0 p * G p
    simp only [term, ← Finset.sum_filter]
    apply (Finset.sum_pos_iff_of_nonneg (fun p _ ↦
        div_nonneg (mul_nonneg (rate p).le (sq_nonneg _)) (ep p).le)).mpr
    obtain ⟨p, own, active⟩ := nz
    exact ⟨p, Finset.mem_filter.mpr ⟨Finset.mem_univ _, own⟩,
        div_pos (mul_pos (rate p) (sq_pos_of_ne_zero active)) (ep p)⟩
  filter_upwards [self_mem_nhdsWithin, small_response θ f diff v dv positive hd] with z hz resp
  intro B labels freq out
  let next := fun p ↦ (train (B := B) (T := 1) r θ sl (fun _ _ _ ↦ u) (fun _ b _ ↦ labels b)
    (fun _ ↦ η) ε finalε 0 β₁ β₂ 1 p).weight
  have update (p : Parameter S) : next p - θ p = z *
      ((gp p).rate * G p / (z * |G p| + (gp p).epsilon)) := by
    have decay : (gp p).decay = 0 := by cases p <;> (try cases ‹NormSite S›) <;> simp [gp, group]
    simp only [next, train, AdamW.train, one_mul, AdamW.first_step h₁ h₂,
        copy_gradient r θ sl u labels p, freq]
    change (1 - (gp p).rate * (gp p).decay) * θ p - (gp p).rate *
        ((-z * G p) / (|-z * G p| + (gp p).epsilon)) - θ p = _
    rw [decay, abs_mul, abs_neg, abs_of_pos (show 0 < z from hz)]
    ring
  have path (a : ℝ) : groupPath g θ next a = θ + a • (z • v z) := by
    ext p; by_cases own : owner p = some g <;> simp [groupPath, v, own, update]
  have eq : out = fun a ↦ f (θ + a • (z • v z)) := funext fun a ↦ congrArg f (path a)
  simpa only [eq] using! resp

/-- For almost every Gaussian initialization with at least two channels,
one batch with both hard labels makes every whole residual group arbitrarily
close to linear along its own supervised first step, at a fixed positive
base rate. All margin tangents are strictly positive, and every two-logit
path is nonlinear somewhere on its line. The batch can depend on the draw. -/
theorem gaussian_whole_group_lazy_batches (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {i j : Channel S} (ne : i ≠ j) (sl : Fin h → ℝ) {η ε finalε β₁ β₂ : ℝ}
    (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    ∀ᵐ θ ∂standardLaw S r v, ∀ (u : Token S) (δ : ℝ), 0 < δ →
      ∃ n : ℕ, ∀ B : ℕ+, n ≤ B →
        let k := lowerCount B (classOneProb (binaryMargin r θ sl u))
        0 < k ∧ k < B ∧ ∀ g : ResidualGroup S,
        let out := copyStepLogits r θ sl u (countedLabels B k) g η ε finalε β₁ β₂
        nonlinearLogitPath out ∧ 0 < tangent out 0 - tangent out 1 ∧
          0 < rms (tangent out) ∧ rms (remainder out) < δ * rms (tangent out) := by
  have slopes := gaussian_all_groups r v hv ne sl hr he hf h₁ h₂
  filter_upwards [slopes, initialized_ae S r v] with θ sig fixed
  intro u δ hd
  let q := classOneProb (binaryMargin r θ sl u)
  have qp : 0 < q := by dsimp [q, classOneProb]; positivity
  have q1 : q < 1 := (div_lt_one (by positivity)).mpr (by linarith)
  have per (g : ResidualGroup S) := group_response_near_match (β₁ := β₁)
      (β₂ := β₂) r θ sl u g hr he hf h₁ h₂ hd (by
    have neg := (margin_slope_pos_iff r θ sl u g η ε finalε β₁ β₂).mp (sig u g)
    obtain ⟨p, hp, hg⟩ :=
        (group_loss_slope_neg_iff (B := 1) (T := 1) r θ sl _ _ g hr he hf h₁ h₂).mp neg
    refine ⟨p, hp, fun z ↦ hg ?_⟩
    rw [singleton_loss_gradient, z, mul_zero])
  obtain ⟨wa, pa, attn⟩ :=
      mem_nhdsGT_iff_exists_Ioc_subset.mp (eventually_all.mpr fun l : Layer S ↦ per (.attention l))
  obtain ⟨wm, pm, mlp⟩ :=
      mem_nhdsGT_iff_exists_Ioc_subset.mp (eventually_all.mpr fun l : Layer S ↦ per (.mlp l))
  obtain ⟨n, counts⟩ := eventually_counted_share qp q1 (lt_min pa pm)
  refine ⟨n, ?_⟩
  intro B large k
  obtain ⟨hk, less, close⟩ := counts B large
  refine ⟨hk, less, ?_⟩
  intro g out
  let labels := countedLabels B k
  let z := q - classOneShare labels
  have signal : 0 < tangent out 0 - tangent out 1 ∧ 0 < rms (tangent out) ∧ rms (remainder out) <
      δ * rms (tangent out) := by
    cases g with
    | attention l => exact attn ⟨close.1, close.2.trans (min_le_left ..)⟩ l B labels rfl
    | mlp l => exact mlp ⟨close.1, close.2.trans (min_le_right ..)⟩ l B labels rfl
  refine ⟨bounded_margin_nonlinear out ((r.baseWidth : ℝ) *
      Real.sqrt (LayerNorm.cov (classDifference θ) (classDifference θ))) ?_ signal.1, signal⟩
  intro a
  let next := fun p ↦ (train (B := B) (T := 1) r θ sl (fun _ _ _ ↦ u) (fun _ b _ ↦ labels b)
    (fun _ ↦ η) ε finalε 0 β₁ β₂ 1 p).weight
  let path := groupPath g θ next a
  change |binaryMargin r path sl u| ≤ _
  have gain (i) : path (.gain .final i) = 1 := (congrFun fixed _).symm
  have shift (i) : path (.shift .final i) = 0 := (congrFun fixed _).symm
  have rows : classDifference path = classDifference θ := rfl
  rw [binary_margin_score r path sl u gain shift, abs_mul,
      abs_of_pos (by positivity : 0 < (r.baseWidth : ℝ))]
  exact rows ▸ mul_le_mul_of_nonneg_left (LayerNorm.score_bound r.normEps_pos _ _) (by positivity)

end JaxHPLean.Transformer.BranchSignal
