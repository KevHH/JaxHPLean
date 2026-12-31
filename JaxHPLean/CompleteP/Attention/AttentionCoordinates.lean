/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Attention.AttentionScale
public import JaxHPLean.CompleteP.Signal.GradientApproximation
public import JaxHPLean.CompleteP.Probability.CoordinateMass
public import JaxHPLean.CompleteP.Probability.GroupCoverage

/-! On a binary labeled singleton, a positive fraction of the actual local
residual coordinates of a whole trained attention group move at the
CompleteP η/depth-ratio scale. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory GaussianMatrix Filter Set
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

private theorem fraction_eq (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    (η ε finalε β₁ β₂ lo hi : ℝ) :
    coordinateFraction r θ sl u g η ε finalε β₁ β₂ lo hi =
      frequency (fun i ↦ |netChange (branchPath r θ sl u g η ε finalε β₁ β₂) i|)
          (Icc (η * lo) (η * hi)) := by
  classical
  have dp : 0 < depthRatio r S := depthRatio_pos r S
  simp only [coordinateFraction, frequency, localChange_eq, abs_div, abs_of_pos dp, Set.mem_Icc,
      div_le_div_iff_of_pos_right dp]

private theorem mean_of_signal {ι : Type*} [Fintype ι] (f : ℝ → ι → ℝ) (G : ι → ℝ) {η a M E V H : ℝ}
    (hr : 0 < η) (ha : 0 < a) (hm : 0 < M) (he : 0 < E) (hv : 0 < V) (hh : 0 < H)
    (rate : η ≤ a / (4 * E * V)) (signal : η * a ≤ -pairing (tangent f) G) (grad : rms G ≤ V)
    (finite : rms (netChange f) ≤ η * M) (err : rms (remainder f) ≤ η ^ 2 * E)
    (approx : boundedApprox G H (a / (4 * M))) :
    η * (a / (2 * H)) ≤ avgAbs (netChange f) := by
  obtain ⟨b, bounded, dist⟩ := approx
  have budget := signal.trans (pairing_budget f G b bounded)
  have nonlinear := mul_le_mul err grad (Real.sqrt_nonneg _) (by positivity : 0 ≤ η ^ 2 * E)
  have close := mul_le_mul finite dist (Real.sqrt_nonneg _) (mul_pos hr hm).le
  have eq : η * M * (a / (4 * M)) = η * a / 4 := by field_simp
  rw [eq] at close
  have cap := mul_le_mul_of_nonneg_left ((le_div_iff₀ (by positivity)).mp rate) hr.le
  rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
  linarith only [budget, cap, nonlinear, close]

/-- The cutoff fraction, both movement constants and the positive learning-rate
window are independent of width, depth, optimizer betas and selected layer. -/
theorem gaussian_attention_coordinates (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) :
    ∃ p > (0 : ℝ), ∃ lo > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ window > (0 : ℝ),
      ∀ {η β₁ β₂ : ℝ}, η ∈ Ioc 0 window → β₁ < 1 → β₂ < 1 → ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | coordinateFraction r θ (sl k) (u k) (.attention (l k)) η ε finalε β₁ β₂ lo hi <
            p}) atTop (𝓝 0) := by
  obtain ⟨m, hm, U, hu, control⟩ := gaussian_local_control r v hv
  obtain ⟨c, _, M, hmv, w, hw, scale⟩ := gaussian_attention_scale r v hv he hf
  let V := Real.sqrt U
  let a := m ^ 2 / (m + ε * r.baseWidth)
  let E := attentionErrorCap r.baseWidth (Real.sqrt (16 * ((v : ℝ) * r.baseWidth)))
  have vp : 0 < V := Real.sqrt_pos.mpr hu
  have ap : 0 < a := by dsimp [a]; positivity
  have ep : 0 < E := by dsimp [E, attentionErrorCap]; positivity
  obtain ⟨H, hH, bounded⟩ :=
      gaussian_bounded_approximation r v hv (show 0 < a / (4 * M) by positivity)
  let b := a / (2 * H)
  let hi := 4 * M ^ 2 / b
  have bp : 0 < b := by dsimp [b]; positivity
  have hip : 0 < hi := by dsimp [hi]; positivity
  refine ⟨b / (2 * hi), by positivity, b / 4, by positivity, hi, hip,
      min w (min 1 (a / (4 * E * V))), lt_min hw (lt_min one_pos (by positivity)), ?_⟩
  intro η β₁ β₂ rate h₁ h₂ heads dims layers wide deep sl u l
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (s k) r v
  let g := fun k ↦ ResidualGroup.attention (s := s k) (l k)
  let f := fun k (θ : Weights (s k)) ↦ branchPath r θ (sl k) (u k) (g k) η ε finalε β₁ β₂
  let G := fun k (θ : Weights (s k)) i ↦ scaledBiasGrad r (sl k) (u k) (g k) i θ
  let Q := fun k ↦ {θ | η ^ 2 * E < rms (remainder (f k θ))}
  have qlim : Tendsto (fun k ↦ (μ k).real (Q k)) atTop (𝓝 0) := by
    have powlim := pow_channels_tendsto_zero wide (c := 1 / 2) (by norm_num) (by norm_num)
    apply squeeze_zero (fun _ ↦ measureReal_nonneg)
        (fun k ↦ attention_error_tail r v hv (sl k) (u k) (l k) rate.1
      ((rate.2.trans (min_le_right ..)).trans (min_le_left ..)) he hf h₁ h₂)
    simpa only [mul_zero] using! powlim.const_mul 2
  have controlLim := rareUnion (control heads dims layers wide deep sl u g)
    (bounded heads dims layers wide deep sl u g)
  have movement := scale ⟨rate.1, rate.2.trans (min_le_left ..)⟩ h₁ h₂ heads dims layers
    wide deep sl u l
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _
    (rareUnion (rareUnion controlLim movement) qlim)
  intro k
  refine measureReal_mono ?_ (measure_ne_top _ _)
  intro θ fail
  by_contra outside
  simp only [Set.mem_union, not_or] at outside
  obtain ⟨⟨⟨notA, notP⟩, notR⟩, notQ⟩ := outside
  obtain ⟨mass, grad⟩ := not_or.mp notA
  have signal := FinalSignal.loss_of_mass r θ (sl k) (u k)
      (g k) rate.1 he hf h₁ h₂ hm.le (le_of_not_gt mass)
  erw [mul_div_assoc, mul_neg, branch_pairing] at signal
  change η * a ≤ -pairing (tangent (f k θ)) (G k θ) at signal
  have approx : boundedApprox (G k θ) H (a / (4 * M)) := not_not.mp notP
  have upper := (not_not.mp notR).2
  erw [movement_eq] at upper
  have err : rms (remainder (f k θ)) ≤ η ^ 2 * E := le_of_not_gt notQ
  have mean := mean_of_signal (f k θ)
      (G k θ) rate.1 ap hmv ep vp hH ((rate.2.trans (min_le_right ..)).trans (min_le_right ..))
    signal (Real.sqrt_le_sqrt (le_of_not_gt grad)) upper err approx
  have count := band_of_mean _ rate.1 bp hmv mean upper
  erw [Set.mem_ofPred_eq, fraction_eq] at fail
  exact (not_lt_of_ge count) fail

/-- On one initialization, all but a vanishing share of the attention layers
have a positive share of channels with finite movement in the same band. -/
theorem gaussian_attention_coordinate_coverage (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) :
    ∃ p > (0 : ℝ), ∃ lo > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ window > (0 : ℝ),
      ∀ {η β₁ β₂ : ℝ}, η ∈ Ioc 0 window → β₁ < 1 → β₂ < 1 → ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (δ : ℝ), 0 < δ →
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | δ ≤ share (fun l : Layer s ↦ {w |
          coordinateFraction r w (sl k) (u k) (.attention l) η ε finalε β₁ β₂ lo hi <
              p}) θ}) atTop (𝓝 0) := by
  obtain ⟨p, hp, lo, hlo, hi, hhi, w, hw, lim⟩ := gaussian_attention_coordinates r v hv he hf
  refine ⟨p, hp, lo, hlo, hi, hhi, w, hw, ?_⟩
  intro η β₁ β₂ rate h₁ h₂ heads dims layers wide deep sl u δ hd
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let A := fun k (l : Layer (s k)) ↦ {θ : Weights (s k) | coordinateFraction r θ (sl k) (u k)
    (.attention l) η ε finalε β₁ β₂ lo hi < p}
  have meas (k l) : MeasurableSet (A k l) := measurableSet_lt
    (coordinateFraction_measurable (d := dims k) (L := layers k) r (sl k) (u k)
      (.attention l) η lo hi he hf h₁ h₂) measurable_const
  exact share_limit (fun k ↦
      standardLaw (s k) r v) A meas (lim rate h₁ h₂ heads dims layers wide deep sl u) hd

end JaxHPLean.Transformer.BranchSignal
