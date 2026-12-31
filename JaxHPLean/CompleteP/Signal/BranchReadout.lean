/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.BranchSignal
public import JaxHPLean.CompleteP.Model.BinaryHead

/-! From an internal residual derivative to observable logits and the actual
first-step optimizer. The Gaussian readout is independent of the backbone. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory
open scoped NNReal
variable {s : Shape} {T : ℕ}

/-- Unit-gain LayerNorm with positive epsilon preserves every nonconstant
input tangent as a nonzero feature tangent. The input path may be nonlinear. -/
theorem normalized_tangent_ne (r : Recipe) (θ : Weights s)
    (gain : ∀ i, θ (.gain .final i) = 1) (shift : ∀ i, θ (.shift .final i) = 0)
    {x : ℝ → Channel s → ℝ} {z : ℝ} {u : Channel s → ℝ} (dx : HasDerivAt x u z)
    {i j : Channel s} (ne : u i ≠ u j) :
    ∃ k, deriv (fun a ↦ normalize r θ .final (x a) k) z ≠ 0 := by
  let w := x z
  let f := fun (v : Channel s → ℝ) ↦ average (fun k ↦ u k * normalize r θ .final v k)
  have n (k : Channel s) : ContDiff ℝ 1 (fun v : Channel s → ℝ ↦ normalize r θ .final v k) :=
    contDiff_normalize (θ := fun _ ↦ θ) r (fun _ ↦ contDiff_const) .final (fun j ↦
        contDiff_apply _ _ j) k
  have smooth : ContDiff ℝ 1 f := by dsimp [f, average]; fun_prop
  have eq (v : Channel s → ℝ) : f v = LayerNorm.score r.normEps u v := by
    rw [LayerNorm.score_eq]; simp only [f, normalize, gain, shift, one_mul, add_zero,
        LayerNorm.center, LayerNorm.cov, ← sq]
  have line : HasDerivAt (fun a : ℝ ↦ fun k ↦ w k + a * u k) u 0 :=
    hasDerivAt_pi.mpr fun k ↦
        by simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (u k)).const_add (w k))
  have start : (fun k ↦ w k + 0 * u k) = w := by simp
  have D := (smooth.differentiable (by decide) w).hasFDerivAt
  have dl := (start.symm ▸ D).comp_hasDerivAt 0 line
  have slope := LayerNorm.score_slope r.normEps_pos u w
  have pos : 0 < deriv (fun a : ℝ ↦ f (fun k ↦ w k + a * u k)) 0 := by
    simp only [eq, slope.1.deriv]
    exact lt_of_lt_of_le (div_pos (mul_pos r.normEps_pos (LayerNorm.cov_self_pos ne))
      (pow_pos (Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (LayerNorm.cov_self_nonneg _)
        r.normEps_pos)) _)) slope.2
  have positive : 0 < fderiv ℝ f w u := by
    have eqd := dl.deriv
    simp only [start, Function.comp_def] at eqd
    exact eqd ▸ pos
  by_contra! flat
  have zero (k) : HasDerivAt (fun a ↦ normalize r θ .final (x a) k) 0 z := by
    have dk := ((n k).differentiable (by decide) w).hasFDerivAt.comp_hasDerivAt z dx
    exact flat k ▸ dk.differentiableAt.hasDerivAt
  have avg := (HasDerivAt.fun_sum (u := Finset.univ) fun k _ ↦
      (zero k).const_mul (u k)).div_const (Fintype.card (Channel s) : ℝ)
  have van : deriv (fun a ↦ f (x a)) z = 0 :=
      by simpa only [f, average, mul_zero, Finset.sum_const_zero, zero_div] using avg.deriv
  exact positive.ne' (((D.comp_hasDerivAt z dx).deriv).symm.trans van)

theorem contDiff_feature (r : Recipe) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s) (t i) :
    ContDiff ℝ 1 (fun θ ↦ features r θ sl tokens t i) := by
  simp_rw [features_stream]
  exact contDiff_normalize (θ := id) r (fun p ↦
      contDiff_apply _ _ p) .final (streamAt_contDiff r sl tokens _ t) i

/-- Any surviving contrast in a backbone coordinate derivative reaches a
normalized feature at Gaussian initialization. -/
theorem gaussian_feature_of_contrast (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s)
    (t : Fin T) (p : Parameter s) (outside : ∀ k, .gain .final k ≠ p ∧ .shift .final k ≠ p)
    {i j : Channel s} (prev : ∀ᵐ θ ∂standardLaw s r v,
        let gs := layerGroups (s := s) (List.finRange _)
      gradient (fun w ↦ streamAt r w sl tokens gs t i) θ p -
          gradient (fun w ↦ streamAt r w sl tokens gs t j) θ p ≠ 0) :
    ∀ᵐ θ ∂standardLaw s r v, ∃ k, gradient (fun w ↦ features r w sl tokens t k) θ p ≠ 0 := by
  let gs := layerGroups (s := s) (List.finRange (s.layers : ℕ))
  filter_upwards [prev, initialized_ae s r v] with θ nonzero init
  let x := fun a ↦ streamAt r (Function.update θ p a) sl tokens gs t
  let u := fun k ↦ gradient (fun w ↦ streamAt r w sl tokens gs t k) θ p
  have dx : HasDerivAt x u (θ p) := hasDerivAt_pi.mpr fun k ↦
      coordinate_deriv (streamAt_contDiff r sl tokens gs t k) θ p
  have gain (k) := (congrFun init (.gain .final k)).symm
  have shift (k) := (congrFun init (.shift .final k)).symm
  obtain ⟨k, hk⟩ := normalized_tangent_ne r θ gain shift dx (sub_ne_zero.mp nonzero)
  refine ⟨k, ?_⟩
  have eq (a : ℝ) : features r (Function.update θ p a) sl tokens t k =
      normalize r θ .final (x a) k := by
    simp only [features_stream, normalize, Function.update_of_ne (outside k).1,
        Function.update_of_ne (outside k).2, x, gs]
  change deriv (fun a ↦ features r (Function.update θ p a) sl tokens t k) (θ p) ≠ 0
  simpa only [eq] using hk

theorem feature_ignores_row (r : Recipe) (sl : Fin s.heads → ℝ) (tokens : Fin T → Token s) (t k)
    (word : Token s) : Ignores (Set.range (Parameter.readout word))
        (fun θ ↦ features r θ sl tokens t k) := by
  intro θ ζ same
  have past := stream_ignores r sl tokens (layerGroups (List.finRange _))
      (Set.range (Parameter.readout word))
    (by simp [Set.mem_range]) (by rintro _ ⟨i, rfl⟩; simp [owner])
  simp only [features_stream, past θ ζ same, normalize,
      same (.gain .final k) (by simp [Set.mem_range]),
    same (.shift .final k) (by simp [Set.mem_range])]

/-- Holding the head fixed, the logit derivative is the same readout row
applied to the derivative of the normalized features. -/
theorem logit_coordinate_deriv (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) (p : Parameter s) (word : Token s)
    (dis : ∀ k, .readout word k ≠ p) :
    let a := CompleteP.multiplier (widthRatio r s) (depthRatio r s) .unembeddingForward
    HasDerivAt (fun z ↦ logits r (Function.update θ p z) sl tokens t word)
      (a * ∑ k, θ (.readout word k) * gradient (fun w ↦ features r w sl tokens t k) θ p)
          (θ p) := by
  have h := (HasDerivAt.fun_sum (u := Finset.univ) fun k _ ↦
    (coordinate_deriv (contDiff_feature r sl tokens t k) θ p).const_mul
      (θ (.readout word k))).const_mul
      (CompleteP.multiplier (widthRatio r s) (depthRatio r s) .unembeddingForward)
  simpa only [logits, Function.update_of_ne (dis _)] using h

theorem logit_bias_deriv (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) (g : ResidualGroup s) (i : Channel s) (word : Token s) :
    let p := outputBias g i
    let a := CompleteP.multiplier (widthRatio r s) (depthRatio r s) .unembeddingForward
    HasDerivAt (fun z ↦ logits r (Function.update θ p z) sl tokens t word)
      (a * ∑ k, θ (.readout word k) * gradient (fun w ↦ features r w sl tokens t k) θ p) (θ p) :=
  logit_coordinate_deriv r θ sl tokens t _ word (by intro k; cases g <;> simp [outputBias])

/-- A nonzero backbone feature derivative has nonzero contrast under the fresh Gaussian readout. -/
theorem gaussian_margin_of_feature (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) (p : Parameter s) (dis : ∀ word k, .readout word k ≠ p)
    {first second : Token s} (words : first ≠ second)
    (featuresNZ : ∀ᵐ θ ∂standardLaw s r v, ∃ k, gradient (fun w ↦
        features r w sl tokens t k) θ p ≠ 0) :
    ∀ᵐ θ ∂standardLaw s r v, gradient (fun w ↦
        logits r w sl tokens t first - logits r w sl tokens t second) θ p ≠ 0 := by
  let a := CompleteP.multiplier (widthRatio r s) (depthRatio r s) .unembeddingForward
  let df := fun θ k ↦ gradient (fun w ↦ features r w sl tokens t k) θ p
  let addr := Parameter.readout (s := s) first
  have smooth (word : Token s) := logits_contDiff (θ := id) r (fun q ↦
      contDiff_apply _ _ q) sl tokens t word
  have hp : p ∉ Set.range addr := by rintro ⟨k, eq⟩; exact dis _ _ eq
  have fixed (k) : Ignores (Set.range addr) (fun θ ↦ df θ k) :=
      (feature_ignores_row r sl tokens t k first).gradient hp
  let base := fun θ ↦ -(a * ∑ k, θ (.readout second k) * df θ k)
  let c := fun θ k ↦ a * df θ k
  apply random_affine_ne r v v hv addr (fun _ _ eq ↦
      by simpa [addr] using eq)
      (fun _ ↦ by simp [addr, marginal, CompleteP.multiplier]) (b := base) (c := c)
  · exact (gradient_continuous ((smooth first).sub (smooth second)) p).measurable
  · intro w z agree
    have other (k) : Parameter.readout second k ∉ Set.range addr :=
        by simp [addr, Set.mem_range, words]
    simp only [base, fun k ↦ agree _ (other k), fun k ↦ fixed k w z agree]
  · intro k w z agree; exact congrArg (a * ·) (fixed k w z agree)
  · intro θ
    have eq := ((logit_coordinate_deriv r θ sl tokens t p first (dis first)).sub
      (logit_coordinate_deriv r θ sl tokens t p second (dis second))).deriv
    change gradient (fun w ↦
        logits r w sl tokens t first - logits r w sl tokens t second) θ p = _ at eq
    change gradient _ θ p = a *
        (∑ k, θ (.readout first k) * df θ k) - a * (∑ k, θ (.readout second k) * df θ k) at eq
    rw [eq]
    dsimp only [base, c, addr]
    simp only [Finset.mul_sum]
    have term (k) : a *
        (θ (.readout first k) * df θ k) = a * df θ k * θ (.readout first k) := by ring
    simp only [term]; ring
  · filter_upwards [featuresNZ] with θ sig
    intro all
    obtain ⟨k, nonzero⟩ := sig
    have pos : 0 < a := one_div_pos.mpr (widthRatio_pos r s)
    exact (nonzero ((mul_eq_zero.mp (all k)).resolve_left pos.ne')).elim

/-- Every selected output-bias coordinate has nonzero derivative on any
pairwise logit contrast, at any token position, almost surely at initialization.
The two distinct channel indices exclude the width-one LayerNorm degeneracy. -/
theorem gaussian_margin_gradient (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (t : Fin T) (b : ResidualGroup s) {i j : Channel s} (ne : i ≠ j)
    {first second : Token s} (words : first ≠ second) :
    ∀ᵐ θ ∂standardLaw s r v, gradient (fun w ↦
        logits r w sl tokens t first - logits r w sl tokens t second)
      θ (outputBias b i) ≠ 0 := by
  let gs := layerGroups (s := s) (List.finRange (s.layers : ℕ))
  have mem : b ∈ gs := by cases b <;> simp [gs, layerGroups, List.mem_flatMap, List.mem_finRange]
  apply gaussian_margin_of_feature r v hv sl tokens t _ (by intros; cases b <;> simp [outputBias])
    words
  apply gaussian_feature_of_contrast r v sl tokens t _ (by intro k; cases b <;> simp [outputBias])
  exact gaussian_prefix_contrast r v hv sl tokens gs (layerGroups_nodup _ (List.nodup_finRange _))
    b mem t ne

variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- One Gaussian draw gives a strict supervised target-margin tangent in every
whole attention branch and every whole MLP, for either input token. The
first AdamW step updates the full model using binary singleton cross-entropy. -/
theorem gaussian_all_groups (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {i j : Channel S} (ne : i ≠ j)
    (sl : Fin h → ℝ) {η ε finalε β₁ β₂ : ℝ} (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    ∀ᵐ θ ∂standardLaw S r v, ∀ (u : Token S) (g : ResidualGroup S),
      0 < marginSlope r θ sl u g η ε finalε β₁ β₂ := by
  have branch (u : Token S) (g : ResidualGroup S) :
      ∀ᵐ θ ∂standardLaw S r v, 0 < marginSlope r θ sl u g η ε finalε β₁ β₂ := by
    filter_upwards [gaussian_margin_gradient r v hv sl (fun _ : Fin 1 ↦ u) 0 g ne (first := 0)
        (second := 1) (show (0 : Fin 2) ≠ 1 by decide)] with θ nz
    apply (margin_slope_pos_iff r θ sl u g η ε finalε β₁ β₂).mpr
    apply (group_loss_slope_neg_iff (B := 1) (T := 1) r θ sl (fun _ _ ↦ u)
        (fun _ _ ↦ 0) g hr he hf h₁ h₂).mpr
    refine ⟨outputBias g i, by cases g <;> rfl, ?_⟩
    rw [singleton_loss_gradient]
    exact mul_ne_zero (neg_ne_zero.mpr (by positivity)) nz
  apply ae_all_iff.mpr; intro u
  filter_upwards [ae_all_iff.mpr (fun l ↦ branch u (.attention l)),
    ae_all_iff.mpr (fun l ↦ branch u (.mlp l))] with θ attn mlp
  intro g; cases g with
  | attention l => exact attn l
  | mlp l => exact mlp l

end JaxHPLean.Transformer.BranchSignal
