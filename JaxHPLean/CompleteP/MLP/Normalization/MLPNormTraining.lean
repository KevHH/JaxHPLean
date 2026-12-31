/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.Normalization.MLPNormMovement
public import JaxHPLean.CompleteP.Model.RepeatedTraining
public import JaxHPLean.CompleteP.MLP.FinalMLPMovement
public import JaxHPLean.CompleteP.Signal.LocalTraining

/-! One gradient evaluation controls the normalization-image statistic at
every first-step learning rate. The initialization exception is independent
of the training minibatch, for a preselected evaluation token and MLP. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory GaussianMatrix Filter Set
open scoped NNReal Topology
variable {s : Shape} {B T : ℕ+}

/-- Evaluate once at unit rate and zero betas, at the same input x as the
finite update. Only the updated gains and shifts enter this statistic. -/
def unitNormMoment (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T)
    (ε finalε : ℝ) (l : Layer s) (x : Channel s → ℝ) :=
  let unit := firstWeights r θ sl inputs targets 1 ε finalε 0 0
  rms (fun j ↦ normInputImage r θ unit l x j ^ 2)

theorem trained_norm_image_scale (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (inputs targets : Batch s B T)
    (η ε finalε : ℝ) {β₁ β₂ : ℝ} (h₁ : β₁ < 1) (h₂ : β₂ < 1) (l : Layer s) (x : Channel s → ℝ) :
    let next := fun p ↦
        (train r θ sl (fun _ ↦ inputs) (fun _ ↦ targets) (fun _ ↦ η) ε finalε 0 β₁ β₂ 1 p).weight
    rms (fun j ↦ normInputImage r θ next l x j ^ 2) = η ^ 2 *
        unitNormMoment r θ sl inputs targets ε finalε l x := by
  let next := firstWeights r θ sl inputs targets η ε finalε β₁ β₂
  let unit := firstWeights r θ sl inputs targets 1 ε finalε 0 0
  have diff (i) : normalize r next (.mlp l) x i - normalize r θ (.mlp l) x i =
      η * (normalize r unit (.mlp l) x i - normalize r θ (.mlp l) x i) := by
    simp only [normalize, next, unit, firstWeights,
        RepeatedTraining.first_weight _ _ _ _ _ _ _ _ h₁ h₂,
      RepeatedTraining.first_weight _ _ _ _ _ _ _ _ zero_lt_one zero_lt_one, one_mul]
    ring
  have eq (j) : normInputImage r θ next l x j = η * normInputImage r θ unit l x j := by
    unfold normInputImage; simp only [diff,
        Finset.mul_sum]; apply Finset.sum_congr rfl; intro i _; ring
  change rms (fun j ↦ normInputImage r θ next l x j ^ 2) = η ^ 2 *
      rms (fun j ↦ normInputImage r θ unit l x j ^ 2)
  simp_rw [eq, mul_pow]; rw [rms_scale, abs_of_nonneg (sq_nonneg η)]

theorem rms_squared_of_eighth {ι : Type*} [Fintype ι] [Nonempty ι] (y : ι → ℝ) {M : ℝ} (mp : 0 ≤ M)
    (mom : average (fun i ↦ y i ^ 8) ≤ M) : rms (fun i ↦ y i ^ 2) ≤ 1 + M := by
  have cs := average_mul_le_rms_mul_rms (fun i ↦ y i ^ 4) (fun _ : ι ↦ 1)
  have one : rms (fun _ : ι ↦ (1 : ℝ)) = 1 :=
      by simp [rms, meanSquare, average, Fintype.card_ne_zero]
  simp only [mul_one, one] at cs
  have sq := rms_sq (fun i ↦ y i ^ 4)
  have sq' := rms_sq (fun i ↦ y i ^ 2)
  simp only [meanSquare, ← pow_mul] at sq sq'
  have cap : rms (fun i ↦ y i ^ 4) ^ 2 ≤ M := sq.le.trans mom
  have near : rms (fun i ↦ y i ^ 4) ≤ 1 + M :=
      by nlinarith only [cap, sq_nonneg (rms (fun i ↦ y i ^ 4) - 1 / 2)]
  apply (sq_le_sq₀ (Real.sqrt_nonneg _) (by positivity : 0 ≤ 1 + M)).mp
  change rms (fun i ↦ y i ^ 2) ^ 2 ≤ (1 + M) ^ 2
  exact (sq'.le.trans (cs.trans near)).trans (by nlinarith only [mp, sq_nonneg M])

private def initGood {T' : ℕ} (r : Recipe) (v : ℝ≥0) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (tokens : Fin T' → Token s) (l : Layer s) (t : Fin T') : Prop :=
  initialized θ = θ ∧ (∀ b, ‖matrixOperator (mlpMatrix θ l false b)‖ ≤ 8 *
      Real.sqrt ((v : ℝ) * r.baseWidth)) ∧
    rms (fun j ↦ mlpPreactivation r θ l (incoming r θ sl tokens (.mlp l) t) j ^ 2) ≤ 1 +
        eighthCap ((v : ℝ) * r.baseWidth)

private theorem init_bad_bound {T' : ℕ} (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (sl : Fin s.heads → ℝ)
    (tokens : Fin T' → Token s) (l : Layer s) (t : Fin T') :
    (standardLaw s r v).real {θ | ¬ initGood r v θ sl tokens l t} ≤
      8 * (5 / 8 : ℝ) ^ Fintype.card (Channel s) + eighthVariance / Fintype.card (Hidden s) := by
  let C := 8 * Real.sqrt ((v : ℝ) * r.baseWidth)
  let M := eighthCap ((v : ℝ) * r.baseWidth)
  let O := {θ : Weights s | ∃ up b, C < ‖matrixOperator (mlpMatrix θ l up b)‖}
  let F := {θ : Weights s | M <
      average (fun j ↦ (mlpPreactivation r θ l (incoming r θ sl tokens (.mlp l) t) j) ^ 8)}
  apply (ENNReal.toReal_mono (measure_ne_top (standardLaw s r v) _)
      (measure_mono_ae (t := O ∪ F) ?_)).trans
  · exact (measureReal_union_le O F).trans
      (add_le_add (mlp_operator_exception r v hv l) (mlp_initial_eighth r v sl tokens l t))
  filter_upwards [initialized_ae s r v] with θ fixed
  intro fail; by_contra outside
  exact fail ⟨fixed, fun b ↦ le_of_not_gt fun hit ↦ outside (Or.inl ⟨false, b, hit⟩),
    rms_squared_of_eighth _ (eighthCap_nonneg _) (le_of_not_gt fun hit ↦ outside (Or.inr hit))⟩

/-- At every finite shape, except on a set of the displayed Gaussian mass,
the upper bound applies to all minibatches of the given dimensions,
positive rates up to one and admissible betas on the same draw. Evaluation
uses the selected causal input and the actual stream reaching that MLP. -/
theorem gaussian_mlp_norm_upper {T' : ℕ} (r : Recipe) (v : ℝ≥0) (hv : 0 < v) (sl : Fin s.heads → ℝ)
    (tokens : Fin T' → Token s) (l : Layer s) (t : Fin T') {ε finalε : ℝ} (he : 0 < ε)
        (hf : 0 < finalε) :
    let C := 8 * Real.sqrt ((v : ℝ) * r.baseWidth)
    let Y := 1 + eighthCap ((v : ℝ) * r.baseWidth)
    (standardLaw s r v).real {θ | let x := incoming r θ sl tokens (.mlp l) t
      ∃ (inputs targets : Batch s B T), ∃ η ∈ Ioc (0 : ℝ) 1, ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
        let next := fun p ↦
            (train r θ sl (fun _ ↦ inputs) (fun _ ↦ targets)
                (fun _ ↦ η) ε finalε 0 β₁ β₂ 1 p).weight
        let J := unitNormMoment r θ sl inputs targets ε finalε l x
        η * normMovementCap r.baseWidth C Y J <
          rms (mlp next l (normalize r next (.mlp l) x) - mlp θ l (normalize r θ (.mlp l) x))} ≤
      8 * (5 / 8 : ℝ) ^ Fintype.card (Channel s) + eighthVariance / Fintype.card (Hidden s) := by
  apply (measureReal_mono (s₂ := {θ | ¬ initGood r v θ sl tokens l t}) _
    (measure_ne_top _ _)).trans (init_bad_bound r v hv sl tokens l t)
  rintro θ ⟨inputs, targets, η, rate, β₁, h₁, β₂, h₂, fail⟩ ⟨fixed, op, old⟩
  apply (not_lt_of_ge (mlp_norm_movement_upper r θ _ l _ rate.1 rate.2 (by positivity)
    (by positivity [eighthCap_nonneg ((v : ℝ) * r.baseWidth)]) (Real.sqrt_nonneg _) fixed
    (first_move r θ sl inputs targets rate.1 he hf h₁ h₂) op old
    (trained_norm_image_scale r θ sl inputs targets η ε finalε h₁ h₂ l _).le)) fail

/-- If a fraction at least `p` of the coordinates have `|x i| ≥ lo` and the mean square of `x` is
at most `(p / 2) hi²`, then a fraction at least `p / 2` lie in `[lo, hi]`. By Markov, at most
`p / 2` exceed `hi`. -/
private theorem band_from_tail {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ) {p lo hi : ℝ}
    (hp : 0 < hi) (count : p ≤ frequency (fun i ↦ |x i|) (Ici lo))
    (meanSquareBound : meanSquare x ≤ (p / 2) * hi ^ 2) : p / 2 ≤
        frequency (fun i ↦ |x i|) (Icc lo hi) := by
  classical
  let A := Finset.univ.filter fun i ↦ lo ≤ |x i|
  let S := Finset.univ.filter fun i ↦ |x i| ∈ Icc lo hi
  let H := Finset.univ.filter fun i ↦ hi < |x i|
  let N := (Fintype.card ι : ℝ)
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have sub : A ⊆ S ∪ H := by
    intro i large
    by_cases big : hi < |x i|
    · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _, big⟩)
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _,
        (Finset.mem_filter.mp large).2, le_of_not_gt big⟩)
  have num : (A.card : ℝ) ≤ S.card + H.card :=
      by exact_mod_cast (Finset.card_le_card sub).trans (Finset.card_union_le S H)
  have tail := Finset.sum_le_sum (s := H) (fun i hi' ↦
      pow_le_pow_left₀ hp.le (Finset.mem_filter.mp hi').2.le 2)
  simp only [Finset.sum_const, nsmul_eq_mul, sq_abs] at tail
  have sum :=
      tail.trans (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ H) (fun i _ _ ↦
          sq_nonneg (x i)))
  have upper : (H.card : ℝ) * hi ^ 2 ≤ ((p / 2) * hi ^ 2) * N :=
      sum.trans ((div_le_iff₀ np).mp meanSquareBound)
  have fewer : (H.card : ℝ) ≤ p / 2 * N :=
      (le_of_mul_le_mul_right (by linarith only [upper]) (sq_pos_of_pos hp))
  have fc : frequency (fun i ↦ |x i|) (Icc lo hi) = (S.card : ℝ) / N := by
    unfold frequency; dsimp only [S, N]; congr 2
    apply congrArg Finset.card; ext i; simp
  rw [fc, le_div_iff₀ np]
  have lower : p * N ≤ A.card := (le_div_iff₀ np).mp count
  linarith only [num, fewer, lower]

/-- On the real first binary singleton update, a bound on one unit-rate
normalization statistic is sufficient for both sides of the coordinate band.
The probability is of a failed implication, so a separate estimate on the
statistic is needed to claim unconditional two-sided movement. -/
theorem gaussian_mlp_band_of_norm_moment (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε J : ℝ} (he : 0 < ε) (hf : 0 < finalε) (jp : 0 ≤ J) :
    ∃ p > (0 : ℝ), ∃ lo > (0 : ℝ), ∃ hi > (0 : ℝ), ∃ w > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ |
          let x := incoming r θ (sl k) (fun _ : Fin 1 ↦ u k) (.mlp (l k)) 0
          unitNormMoment (B := 1) (T := 1) r θ (sl k) (fun _ _ ↦ u k)
              (fun _ _ ↦ 0) ε finalε (l k) x ≤ J ∧
          ∃ η ∈ Ioc (0 : ℝ) w, ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
            coordinateFraction r θ (sl k) (u k) (.mlp (l k)) η ε finalε β₁ β₂ lo hi <
                p}) atTop (𝓝 0) := by
  obtain ⟨p, pp, c, cp, w, wp, law⟩ := gaussian_mlp_moving_coordinates r v hv he hf
  let B := (r.baseWidth : ℝ)
  let C := 8 * Real.sqrt ((v : ℝ) * B)
  let Y := 1 + eighthCap ((v : ℝ) * B)
  let K := normMovementCap B C Y J
  let hi := 2 * K / Real.sqrt p
  have bp : 0 ≤ B := Nat.cast_nonneg _
  have cn : 0 ≤ C := by dsimp [C]; positivity
  have yp : 0 ≤ Y := by dsimp only [Y]; positivity [eighthCap_nonneg ((v : ℝ) * B)]
  have kp : 0 < K := by dsimp only [K, normMovementCap]; positivity
  have hip : 0 < hi := div_pos (by positivity) (Real.sqrt_pos.mpr pp)
  refine ⟨p / 2, half_pos pp, c, cp, hi, hip, min w 1, lt_min wp one_pos, ?_⟩
  intro heads dims layers wide deep sl u l
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let g := fun k ↦ ResidualGroup.mlp (s := s k) (l k)
  let μ := fun k ↦ standardLaw (s k) r v
  let F := fun k ↦ {θ : Weights (s k) | ¬ initGood r v θ (sl k) (fun _ : Fin 1 ↦ u k) (l k) 0}
  let A := fun k ↦ {θ : Weights (s k) | ∃ η ∈ Ioc (0 : ℝ) w, ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
    mlpMovingFraction r θ (sl k) (u k) (l k) η ε finalε β₁ β₂ c < p}
  have powLim : Tendsto (fun k ↦ (5 / 8 : ℝ) ^ Fintype.card (Channel (s k))) atTop (𝓝 0) :=
    pow_channels_tendsto_zero wide (by norm_num) (by norm_num)
  have limF : Tendsto (fun k ↦ (μ k).real (F k)) atTop (𝓝 0) := by
    apply squeeze_zero (fun _ ↦ measureReal_nonneg)
        (fun k ↦ init_bad_bound (s := s k) r v hv (sl k) (fun _ : Fin 1 ↦ u k) (l k) 0)
    simp_rw [hidden_card]
    simpa only [mul_zero, add_zero] using (powLim.const_mul 8).add
      (tendsto_const_nhds.div_atTop (Tendsto.const_mul_atTop (by norm_num : (0 : ℝ) < 4) wide))
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _
    (by simpa only [add_zero] using limF.add (law heads dims layers wide deep sl u l))
  intro k
  apply (measureReal_mono (s₂ := F k ∪ A k) _ (measure_ne_top _ _)).trans (measureReal_union_le _ _)
  rintro θ ⟨moment, η, rate, β₁, h₁, β₂, h₂, fail⟩
  by_contra outside
  have data : initGood r v θ (sl k) (fun _ : Fin 1 ↦ u k) (l k) 0 :=
      Classical.not_not.mp fun bad ↦ outside (Or.inl bad)
  have count : p ≤ mlpMovingFraction r θ (sl k) (u k) (l k) η ε finalε β₁ β₂ c :=
    le_of_not_gt fun bad ↦ outside (Or.inr ⟨η, ⟨rate.1, rate.2.trans (min_le_left ..)⟩, β₁, h₁,
        β₂, h₂, bad⟩)
  let x := incoming r θ (sl k) (fun _ : Fin 1 ↦ u k) (g k) 0
  let next := singletonStep r θ (sl k) (u k) η ε finalε β₁ β₂
  let D := depthRatio r (s k)
  let z := localChange r θ (sl k) (u k) (g k) η ε finalε β₁ β₂
  have dp : 0 < D := depthRatio_pos r (s k)
  have move := first_move (B := 1) (T := 1) r θ (sl k) (fun _ _ ↦ u k)
      (fun _ _ ↦ 0) rate.1 he hf h₁ h₂
  have img := trained_norm_image_scale (B := 1) (T := 1) r θ (sl k) (fun _ _ ↦ u k) (fun _ _ ↦ 0)
    η ε finalε h₁ h₂ (l k) x
  have upper :=
      mlp_norm_movement_upper r θ next (l k) x rate.1 (rate.2.trans (min_le_right ..)) cn yp jp
    data.1 move data.2.1 data.2.2 (img.le.trans (mul_le_mul_of_nonneg_left moment (sq_nonneg η)))
  have ends : netChange (branchPath r θ (sl k) (u k) (g k) η ε finalε β₁ β₂) =
      mlp next (l k) (normalize r next (.mlp (l k)) x) - mlp θ (l k)
          (normalize r θ (.mlp (l k)) x) :=
    mlp_path_change r θ next (sl k) _ (l k)
  have mag := movement_eq r θ (sl k) (u k) (g k) η ε finalε β₁ β₂
  rw [ends] at mag
  have rmsCap : rms z ≤ η * K / D := (le_div_iff₀' dp).mpr (mag.le.trans upper)
  apply (not_lt_of_ge (band_from_tail z (div_pos (mul_pos rate.1 hip) dp) count _)) fail
  rw [← rms_sq]; apply (pow_le_pow_left₀ (Real.sqrt_nonneg _) rmsCap 2).trans
  have shape : K ^ 2 ≤ (p / 2) * hi ^ 2 := by
    dsimp only [hi]; rw [div_pow,
        Real.sq_sqrt pp.le]; field_simp; nlinarith only [mul_nonneg pp.le (sq_nonneg K)]
  calc
    _ = (η / D) ^ 2 * K ^ 2 := by ring
    _ ≤ (η / D) ^ 2 * ((p / 2) * hi ^ 2) := mul_le_mul_of_nonneg_left shape (sq_nonneg _)
    _ = _ := by ring

end JaxHPLean.Transformer.BranchSignal
