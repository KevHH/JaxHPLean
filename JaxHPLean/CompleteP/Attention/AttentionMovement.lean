/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Attention.AttentionBound
public import JaxHPLean.CompleteP.Attention.AttentionRemainder
public import JaxHPLean.CompleteP.Signal.LocalTraining

/-! A fixed positive learning-rate interval, independent of width and depth,
on which the actual whole-attention residual update has a scale-sized RMS
lower bound with probability tending to one on a binary labeled singleton. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open GaussianMatrix MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- Constant for the raw (before residual addition) RMS remainder at η ≤ 1.
B is the base width; C bounds sign-vector RMS images of O and Vᵀ. -/
def attentionErrorCap (B C : ℝ) := (2 * B) * C + B * (1 + B + 2 * C) + 2 * B ^ 2

/-- First-step coordinate caps and normalized inputs at a chosen attention layer. -/
theorem attention_step_bounds (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (l : Layer S)
    {η ε finalε β₁ β₂ : ℝ} (hr : 0 < η) (he : 0 < ε) (hf : 0 < finalε) (h₁ : β₁ < 1) (h₂ : β₂ < 1)
    (fixed : initialized θ = θ) :
    let next := singletonStep r θ sl u η ε finalε β₁ β₂
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.attention l)
    let z := normalize r θ (.attention l) (x 0)
    (∀ p i j, |next (.attn l p i j) - θ (.attn l p i j)| ≤ η * r.baseWidth /
        (Fintype.card (Channel S) : ℝ)) ∧
    (∀ p i, |next (.attnBias l p i) - θ (.attnBias l p i)| ≤ η) ∧ rms z ≤ 1 ∧
    rms (normalize r next (.attention l) (x 0) - z) ≤ 2 * η :=
  attention_update_bounds r θ _ l _ hr.le fixed
    (first_move (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) hr he hf h₁ h₂)

/-- On one draw, the nonlinear part of the first AdamW step of a one-token attention branch is
of order η². If the output matrix and the transposed value matrix map every sign vector to RMS
at most `C`, the RMS of the branch remainder is at most `η² · attentionErrorCap B C`. The proof
expands the remainder into products of the weight, bias and normalization changes
(`attention_remainder`) and bounds each with the first-step caps of `attention_step_bounds`. -/
theorem attention_error_bound (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (l : Layer S)
    {η ε finalε β₁ β₂ C : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (hc : 0 ≤ C) (fixed : initialized θ = θ)
    (out : ∀ σ, rms (signImage (attnMatrix θ l .out) σ) ≤ C)
    (val : ∀ σ, rms (signImage (attnMatrix θ l .value ∘ Prod.swap) σ) ≤ C) :
    rms (remainder (branchPath r θ sl u (.attention l) η ε finalε β₁ β₂)) ≤ η ^ 2 *
        attentionErrorCap r.baseWidth C := by
  let B := (r.baseWidth : ℝ)
  let n := (Fintype.card (Channel S) : ℝ)
  let next := singletonStep r θ sl u η ε finalε β₁ β₂
  let W := attnMatrix θ l
  let dW := fun p ↦ attnMatrix next l p - W p
  let db := fun p i ↦ next (.attnBias l p i) - θ (.attnBias l p i)
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.attention l)
  let site := NormSite.attention l
  let z := normalize r θ site (x 0)
  let dz := normalize r next site (x 0) - z
  let v₁ := db .value + applyMatrix (dW .value) z + applyMatrix (W .value) dz
  let v₂ := applyMatrix (dW .value) dz
  let f := branchPath r θ sl u (.attention l) η ε finalε β₁ β₂
  have coeff : remainder f = (applyMatrix (W .out) v₂ + applyMatrix (dW .out) v₁) +
      applyMatrix (dW .out) v₂ := by
    funext i; exact (attention_remainder r θ next l sl x i).2
  have Bp : 0 < B := by dsimp [B]; positivity
  obtain ⟨matcap, bcap, zcap, dzcap⟩ := attention_step_bounds r θ sl u l hr he hf h₁ h₂ fixed
  have entry (p y i) := entry_bound (dW p) (matcap p) y i
  have v₂sup (i) : |v₂ i| ≤ 2 * η ^ 2 * B := by
    apply (entry .value dz i).trans
    have := (avgAbs_le_rms dz).trans dzcap
    calc η * B * avgAbs dz ≤ η * B * (2 * η) := by gcongr
         _ = _ := by ring
  have v₁cap : avgAbs v₁ ≤ η * (1 + B + 2 * C) := by
    have bz := (avgAbs_le_rms z).trans zcap
    have matz (i) : |applyMatrix (dW .value) z i| ≤ η * B := by
      apply (entry .value z i).trans
      nlinarith only [mul_le_mul_of_nonneg_left bz (mul_pos hr Bp).le]
    have trans := transpose_avgAbs (W .value ∘ Prod.swap) val dz
    change avgAbs (applyMatrix (W .value) dz) ≤ C * rms dz at trans
    have lin :=
        (avgAbs_add (db .value + applyMatrix (dW .value) z) (applyMatrix (W .value) dz)).trans
      (add_le_add (avgAbs_add _ _) le_rfl)
    exact lin.trans (by linarith only [(avgAbs_le_rms _).trans (rms_sup _ hr.le (bcap .value)),
      (avgAbs_le_rms _).trans (rms_sup _ (mul_pos hr Bp).le matz), trans,
      mul_le_mul_of_nonneg_left dzcap hc])
  have quadratic := cube_rms (W .out) out (by positivity) v₂ v₂sup
  have scale : 0 ≤ η * B := (mul_pos hr Bp).le
  have v₂cap := (avgAbs_le_rms v₂).trans (rms_sup v₂ (by positivity) v₂sup)
  have dw₁ := rms_sup (applyMatrix (dW .out) v₁)
      (show 0 ≤ η * B * (η * (1 + B + 2 * C)) by positivity)
    (fun i ↦ (entry .out v₁ i).trans (mul_le_mul_of_nonneg_left v₁cap scale))
  have dw₂ := rms_sup (applyMatrix (dW .out) v₂) (show 0 ≤ η * B * (2 * η ^ 2 * B) by positivity)
    (fun i ↦ (entry .out v₂ i).trans (mul_le_mul_of_nonneg_left v₂cap scale))
  change rms (remainder f) ≤ _
  rw [coeff]
  apply (rms_add _ (applyMatrix (dW .out) v₂)).trans
  apply (add_le_add (rms_add (applyMatrix (W .out) v₂) (applyMatrix (dW .out) v₁)) le_rfl).trans
  change _ ≤ η ^ 2 * attentionErrorCap B C
  unfold attentionErrorCap
  nlinarith only [quadratic, dw₁, dw₂,
      mul_nonneg (sub_nonneg.mpr small) (mul_nonneg (sq_nonneg η) (sq_nonneg B))]

theorem attention_sign_tail {s : Shape} (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (l : Layer s)
    (p : Projection)
    (idx : Channel s × Channel s ≃ Channel s × Channel s) :
    (standardLaw s r v).real {θ | ∃ σ, 16 * ((v : ℝ) * r.baseWidth) ≤
        meanSquare (signImage (attnMatrix θ l p ∘ idx) σ)} ≤
      (1 / 2 : ℝ) ^ Fintype.card (Channel s) := by
  let addr := fun ij : Channel s × Channel s ↦ Parameter.attn l p (idx ij).1 (idx ij).2
  let var := hiddenVariance r s v
  have pos : 0 < var := hiddenVariance_pos r s hv
  have inj : Function.Injective addr := by
    intro a b eq
    apply idx.injective
    exact Prod.ext (Parameter.attn.inj eq).2.2.1 (Parameter.attn.inj eq).2.2.2
  have init := init_laws s r v (Measure.dirac 1)
  have law : HasLaw (fun (θ : Weights s) ij ↦ θ (addr ij))
      (Measure.pi fun _ ↦ gaussianReal 0 var) (standardLaw s r v) :=
    (init.2.precomp inj).hasLaw_pi (fun ij ↦ init.1 (addr ij))
  have result := sign_tail _ _ var pos law
  rwa [mul_comm (Fintype.card (Channel s) : ℝ) (var : ℝ),
      show (var : ℝ) * Fintype.card (Channel s) = _ from fan_variance r s v] at result

/-- Finite-width probability bound on the nonlinear local attention error.
The two potential failures are the outgoing and transposed-value sign tests. -/
theorem attention_error_tail (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (sl : Fin h → ℝ) (u : Token S)
    (l : Layer S)
    {η ε finalε β₁ β₂ : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hf : 0 < finalε)
        (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    let C := Real.sqrt (16 * ((v : ℝ) * r.baseWidth))
    (standardLaw S r v).real {θ | η ^ 2 * attentionErrorCap r.baseWidth C <
      rms (remainder (branchPath r θ sl u (.attention l) η ε finalε β₁ β₂))} ≤
          2 * (1 / 2 : ℝ) ^ Fintype.card (Channel S) := by
  let μ := standardLaw S r v
  let T := 16 * ((v : ℝ) * r.baseWidth)
  let bad := fun (W : Weights S → Channel S × Channel S → ℝ) ↦
      {θ | ∃ σ, T ≤ meanSquare (signImage (W θ) σ)}
  let out := bad (fun θ ↦ attnMatrix θ l .out)
  let val := bad (fun θ ↦ attnMatrix θ l .value ∘ Prod.swap)
  have bo : μ.real out ≤ _ := attention_sign_tail r v hv l .out (Equiv.refl _)
  have bv : μ.real val ≤ _ := attention_sign_tail r v hv l .value (Equiv.prodComm _ _)
  apply (ENNReal.toReal_mono (measure_ne_top μ _) (measure_mono_ae (t := out ∪ val) ?_)).trans
  · exact (measureReal_union_le _ _).trans ((add_le_add bo bv).trans_eq (by ring))
  filter_upwards [initialized_ae S r v] with θ fixed
  intro failure; by_contra outside
  have bound (W : Channel S × Channel S → ℝ) (ok : ¬ ∃ σ, T ≤ meanSquare (signImage W σ)) (σ) :
      rms (signImage W σ) ≤ Real.sqrt T := Real.sqrt_le_sqrt (le_of_not_ge fun hit ↦ ok ⟨σ, hit⟩)
  exact (not_lt_of_ge (attention_error_bound r θ sl u l hr small he hf h₁ h₂ (Real.sqrt_nonneg T)
    fixed (bound _ fun hit ↦ outside (Or.inl hit)) (bound _ fun hit ↦ outside (Or.inr hit))))
    failure

/-- For any sufficiently small fixed positive base rate, with a cutoff
independent of width, depth and head decomposition, a preselected whole
attention block moves its actual local residual stream by at least c η / d
in RMS with probability tending to one. The selected layer may vary with size.
Training uses both updated matrices, both biases and the pre-LayerNorm. -/
theorem gaussian_attention_movement (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) :
    ∃ c > (0 : ℝ), ∃ window > (0 : ℝ), ∀ {η β₁ β₂ : ℝ}, η ∈ Ioc 0 window → β₁ < 1 → β₂ < 1 →
      ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | depthRatio r (binaryShape (heads k) (dims k) (layers k)) *
          localMovement r θ (sl k) (u k) (.attention (l k)) η ε finalε β₁ β₂ <
            η * c}) atTop (𝓝 0) := by
  obtain ⟨κ, hκ, lim⟩ := gaussian_local_tangent r v hv he hf
  let C := Real.sqrt (16 * ((v : ℝ) * r.baseWidth))
  let E := attentionErrorCap r.baseWidth C
  have cp : 0 ≤ C := Real.sqrt_nonneg _
  have ep : 0 < E := by dsimp [E, attentionErrorCap]; positivity
  refine ⟨κ / 2, by positivity, min 1 (κ / (2 * E)), lt_min one_pos (by positivity), ?_⟩
  intro η β₁ β₂ rate h₁ h₂ heads dims layers wide deep sl u l
  let shape := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (shape k) r v
  let f := fun k (θ : Weights (shape k)) ↦ branchPath r θ (sl k) (u k)
      (.attention (l k)) η ε finalε β₁ β₂
  let small := fun k ↦ {θ | rms (tangent (f k θ)) < η * κ}
  let bad := fun k ↦ {θ : Weights (shape k) | η ^ 2 * E < rms (remainder (f k θ))}
  have tail : Tendsto (fun k ↦ (1 / 2 : ℝ) ^ Fintype.card (Channel (shape k))) atTop (𝓝 0) :=
    pow_channels_tendsto_zero wide (by norm_num) (by norm_num)
  have total := (lim rate.1 h₁ h₂ heads dims layers wide deep sl u (fun k ↦
      .attention (l k))).add (tail.const_mul 2)
  apply squeeze_zero (fun _ ↦
      measureReal_nonneg) _ (by simpa only [mul_zero, add_zero] using total)
  intro k
  refine (measureReal_mono (μ := μ k) (s₂ := small k ∪ bad k) ?_ (measure_ne_top _ _)).trans
    ((measureReal_union_le _ _).trans (add_le_add le_rfl
      (attention_error_tail r v hv (sl k) (u k) (l k) rate.1 (rate.2.trans (min_le_left ..)) he hf
        h₁ h₂)))
  intro θ failure; by_contra outside
  have init : η * κ ≤ rms (tangent (f k θ)) := le_of_not_gt fun miss ↦ outside (Or.inl miss)
  have err : rms (remainder (f k θ)) ≤ η ^ 2 * E := le_of_not_gt fun hit ↦ outside (Or.inr hit)
  have cap :=
      (le_div_iff₀ (mul_pos (by norm_num : (0 : ℝ) < 2) ep)).mp (rate.2.trans (min_le_right ..))
  have enough := init.trans (net_lower (f k θ))
  change rms (remainder (f k θ)) ≤ η ^ 2 * E at err
  change _ * localMovement _ _ _ _ _ _ _ _ _ _ < _ at failure
  erw [movement_eq] at failure
  change rms (netChange (f k θ)) < η * (κ / 2) at failure
  nlinarith only [failure, enough, err, mul_le_mul_of_nonneg_left cap rate.1.le]

end JaxHPLean.Transformer.BranchSignal
