/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.MLPGates
public import JaxHPLean.CompleteP.MLP.MLPAlignment
public import JaxHPLean.CompleteP.MLP.MLPGradientDrift
public import JaxHPLean.CompleteP.MLP.MLPGradientMoments
public import JaxHPLean.CompleteP.Signal.LocalTraining

/-! Finite movement at any preselected whole MLP under standard Gaussian
initialization. Forward and backward moment estimates pay for removing the
largest hidden units from the linear prediction. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set GaussianMatrix Finset
open scoped NNReal Topology

/-- Pick an old-gate cutoff and a signed alignment tolerance together.
The support bound allows a fraction at least proportional to 1/Y⁴.
The forward moment bounds the fraction of large gates by a multiple of 1/Y⁸. -/
private theorem gate_cutoff (v : ℝ≥0) (hv : 0 < v) {H a T K R M : ℝ} (hp : 0 < H) (ap : 0 < a)
    (tp : 0 < T) :
    ∃ Y τ : ℝ, 1 ≤ Y ∧ 0 < τ ∧
      let p := sparseFraction v (τ / (4 * H))
      0 < p ∧ τ * (T * Y) ≤ a / 8 ∧ 8 * K * R / Y ≤ a / 8 ∧ 8 * M ≤ p * Y ^ 8 := by
  let t := min (4 * H) (a / (8 * T))
  let b := t / (4 * H)
  let den := (64 * (v : ℝ)) ^ 2 * (1 / (64 * v) + 20)
  let p₀ := b ^ 4 / den
  have tpos : 0 < t := lt_min (by positivity) (by positivity)
  have bp : 0 < b := div_pos tpos (by positivity)
  have denp : 0 < den := by dsimp [den]; positivity
  have pp : 0 < p₀ := div_pos (pow_pos bp _) denp
  let Y := max 1 (max (8 * M / p₀) (64 * K * R / a))
  have one : 1 ≤ Y := le_max_left ..
  have yp := zero_lt_one.trans_le one
  have yM : 8 * M / p₀ ≤ Y := (le_max_left ..).trans (le_max_right ..)
  have yR : 64 * K * R / a ≤ Y := (le_max_right ..).trans (le_max_right ..)
  have b1 : b ≤ 1 := (div_le_one (by positivity)).mpr (min_le_left ..)
  have bY : b / Y ≤ 1 := (div_le_one yp).mpr (b1.trans one)
  let τ := t / Y
  have ident : τ / (4 * H) = b / Y := by dsimp [τ, b]; ring
  have low := sparseFraction_lower hv (div_pos bp yp) bY
  rw [← ident] at low
  have bound : p₀ / Y ^ 4 ≤ sparseFraction v (τ / (4 * H)) := by
    apply le_trans _ low
    rw [ident]
    change b ^ 4 / den / Y ^ 4 ≤ (b / Y) ^ 4 / den
    rw [div_pow]; apply le_of_eq; ring
  have cut : t * (8 * T) ≤ a := (le_div_iff₀ (by positivity)).mp (min_le_right ..)
  obtain ⟨_, pos, _, _⟩ :=
      sparse_axes_fraction_explicit hv (div_pos (div_pos tpos yp) (by positivity : 0 < 4 * H))
  refine ⟨Y, τ, one, div_pos tpos yp, pos, ?_, ?_, ?_⟩
  · have eq : τ * Y = t := div_mul_cancel₀ _ yp.ne'
    nlinarith only [cut, congrArg (fun z : ℝ ↦ z * T) eq]
  · apply (div_le_iff₀ yp).mpr
    linarith only [(div_le_iff₀ ap).mp yR]
  · have y4 : Y ≤ Y ^ 4 := by
      simpa only [pow_one] using pow_le_pow_right₀ one (show 1 ≤ 4 by decide)
    have large := ((div_le_iff₀ pp).mp yM).trans (mul_le_mul_of_nonneg_right y4 pp.le)
    have lift := mul_le_mul_of_nonneg_right ((div_le_iff₀ (pow_pos yp 4)).mp bound)
        (pow_nonneg yp.le 4)
    linarith only [large, lift]

/-- The vector `x` with its coordinates in the mask `I` set to zero. -/
def outsideChannels {ι : Type*} [DecidableEq ι] (I : Finset ι) (x : ι → ℝ) (i : ι) :=
  if i ∈ I then 0 else x i

private theorem masked_pairing {ι κ : Type*} [Fintype ι] [Nonempty ι] [DecidableEq ι]
    [DecidableEq κ]
    (D : κ → ι → ℝ) (G : ι → ℝ) {m : ℕ} {τ : ℝ} (control :
        ¬ sparseReadout (withAxes D) G m (τ * Real.sqrt (Fintype.card ι)))
    (P S : Finset κ) (I : Finset ι) (size : (P ∪ S).card + I.card ≤ m) (a b : κ → ℝ) (x : ι → ℝ) :
    let z := (fun i ↦ ∑ j ∈ P, a j * D j i) + (fun i ↦ ∑ j ∈ S, b j * D j i)
    pairing (z - (x - outsideChannels I x)) G ≤ τ * rms (z - (x - outsideChannels I x)) := by
  classical
  let c := fun j ↦ (if j ∈ P then a j else 0) + (if j ∈ S then b j else 0)
  have sum_on (T U : Finset κ) (sub : T ⊆ U) (v : κ → ℝ) (i : ι) :
      ∑ j ∈ U, (if j ∈ T then v j else 0) * D j i = ∑ j ∈ T, v j * D j i := by
    rw [show (∑ j ∈ U, (if j ∈ T then v j else 0) * D j i) =
        ∑ j ∈ U.filter (· ∈ T), v j * D j i by simp only [sum_filter, ite_mul, zero_mul]]
    congr 1; ext j; simp only [mem_filter]; exact ⟨And.right, fun h ↦ ⟨sub h, h⟩⟩
  have eq : (fun i ↦ ∑ j ∈ P ∪ S, c j * D j i) =
      (fun i ↦ ∑ j ∈ P, a j * D j i) + (fun i ↦ ∑ j ∈ S, b j * D j i) := by
    ext i; simp only [c, add_mul, sum_add_distrib, Pi.add_apply]
    rw [sum_on P _ subset_union_left, sum_on S _ subset_union_right]
  let coeff := Sum.elim c (fun i ↦ -x i)
  have represent : (fun i ↦ ∑ j ∈ (P ∪ S).disjSum I, coeff j * withAxes D j i) =
      ((fun i ↦ ∑ j ∈ P, a j * D j i) + (fun i ↦ ∑ j ∈ S, b j * D j i)) -
          (x - outsideChannels I x) := by
    rw [← eq]; ext i
    simp only [sum_disjSum, coeff, Sum.elim_inl, Sum.elim_inr, withAxes, mul_ite, mul_one,
      mul_zero, sum_ite_eq', Pi.sub_apply, outsideChannels]
    by_cases hi : i ∈ I <;> simp [hi]; ring
  simpa only [represent] using sparse_pairing (withAxes D) G control ((P ∪ S).disjSum I)
    (by simpa only [card_disjSum] using size) coeff

section
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- Bounds on one draw under which the first AdamW step moves the MLP at layer `l`. The
output-bias gradients have mass at least `m` and their scaled form has mean square at most `U`.
Each of the eight `N × N` blocks, four in each MLP matrix, has operator norm at most `C`, and the
hidden preactivations have eighth moment at most `M`. The squared coordinates of the scaled
output-bias gradient of the last MLP, pulled back through this layer's down projection, have RMS
at most `Q`, and the gate-weighted drift of the hidden backward signal from that pull-back is
at most `δ`. Finally, no `n` down-projection columns and stream axes together read the bias
gradient beyond `τ √N`. -/
structure MovementData (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Fin 2) (l : Fin L)
    (m U C M Q δ τ : ℝ) (n : ℕ) : Prop where
  /-- The gains are one and the biases and shifts zero, as at initialization. -/
  fixed : initialized θ = θ
  /-- The output-bias gradients of the MLP have mass at least `m`. -/
  mass : m ≤ biasMass (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) (.mlp l)
  /-- The scaled output-bias gradients have mean square at most `U`. -/
  second : meanSquare (fun i ↦ scaledBiasGrad r sl u (.mlp l) i θ) ≤ U
  /-- Each of the eight `N × N` blocks, four in each MLP matrix, has operator norm at most `C`. -/
  op : ∀ up b, ‖matrixOperator (mlpMatrix θ l up b)‖ ≤ C
  /-- The hidden preactivations have eighth moment at most `M`. -/
  forward : average (fun j ↦
    (mlpPreactivation r θ l (incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0) j) ^ 8) ≤ M
  /-- The RMS of the squared coordinates of the last MLP's scaled output-bias gradient, pulled
  back through this layer's down projection, is at most `Q`. -/
  back : rms (fun j ↦
    (downPull θ l (fun i ↦ scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ) j) ^ 2) ≤ Q
  /-- The gate-weighted change of the hidden backward signal, from the final loss gradient to
  the MLP's own, has RMS at most `δ`. -/
  drift : rms (fun j ↦
    mlpPreactivation r θ l (incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0) j *
      downPull θ l ((fun i ↦ scaledBiasGrad r sl u (.mlp l) i θ) -
        fun i ↦ scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ) j) ≤ δ
  /-- No `n` down-projection columns and stream axes read the bias gradient beyond `τ √N`. -/
  spread : ¬ sparseReadout (withAxes fun j i ↦ θ (.down l i j))
    (fun i ↦ scaledBiasGrad r sl u (.mlp l) i θ) n (τ * Real.sqrt (Fintype.card (Channel S)))

/-- Outside the bad events, the first step moves the MLP output on every large set of channels.
Let a draw satisfy `MovementData` with budget `⌊p N⌋₊`, and let the cutoff `Y` and the
tolerances `τ` and `δ` meet the caps that `gate_cutoff` provides. Then for every rate `η` in
the window of `gaussian_mlp_masked_movement`, all `β₁ β₂ < 1` and every mask `I` of at most
`p N / 4` channels, the first-step change of the MLP output has RMS at least `η c` outside `I`.
The proof splits the change into a sparse remainder, a trimmed tangent and a few large hidden
units, and pairs it with the bias gradient. -/
theorem masked_movement_of_data (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Fin 2)
    (l : Fin L) {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) {m U C M Q δ τ Y p : ℝ}
    (hm : 0 < m) (hu : 0 < U) (cp : 0 < C) (tp : 0 < τ) (y1 : 1 ≤ Y) (pp : 0 < p)
    (data : MovementData r θ sl u l m U C M Q δ τ ⌊p * Fintype.card (Channel S)⌋₊) :
    let B := (r.baseWidth : ℝ)
    let a := m ^ 2 / (m + ε * B)
    let K := 1 + 3 * B + 2 * C
    let K₀ := 1 + B + 2 * C
    let T := 1 + 4 * B * C ^ 2 + 8 * C * K₀
    let c := a / (8 * (Real.sqrt U + τ))
    let ρ := c / (1 + 4 * C * K)
    τ * (T * Y) ≤ a / 8 → 8 * K₀ * Real.sqrt (Real.sqrt M * Q) / Y ≤ a / 8 →
    8 * K₀ * δ ≤ a / 8 → 8 * M ≤ p * Y ^ 8 →
    ∀ {η β₁ β₂ : ℝ}, 0 < η → η ≤ 1 → η ≤ c / (1 + mlpErrorCap B C 0) →
      η ≤ ρ * Real.sqrt (p / 4) / (2 * K) → β₁ < 1 → β₂ < 1 →
      ∀ I : Finset (Channel S), (I.card : ℝ) ≤ p / 4 * Fintype.card (Channel S) →
        η * c ≤
          rms (outsideChannels I (netChange (branchPath r θ sl u (.mlp l) η ε finalε β₁ β₂))) := by
  intro B a K K₀ T c ρ alignCap hotCap driftCap countCap η β₁ β₂ hr small lr sr h₁ h₂ I sizeI
  obtain ⟨fixed, mass, grad, op, forward, back, drift, spread⟩ := data
  let N := (Fintype.card (Channel S) : ℝ)
  let V := Real.sqrt U
  let E := mlpErrorCap B C 0
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l)
  let G := fun i ↦ scaledBiasGrad r sl u (.mlp l) i θ
  let terminal := fun i ↦ scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ
  let D := fun j i ↦ θ (.down l i j)
  have bp : 0 < B := by positivity
  have ap : 0 < a := by positivity
  have vp : 0 < V := Real.sqrt_pos.mpr hu
  have kp : 0 < K := by positivity
  have k₀p : 0 ≤ K₀ := by positivity
  have ep : 0 ≤ E := by dsimp [E, mlpErrorCap]; positivity
  have yp := zero_lt_one.trans_le y1
  have lp : 0 < c := by positivity
  have rp : 0 < ρ := by positivity
  have ph : 0 < p / 4 := by positivity
  have nn : 0 ≤ N := Nat.cast_nonneg _
  let f := branchPath r θ sl u (.mlp l) η ε finalε β₁ β₂
  let next := singletonStep r θ sl u η ε finalε β₁ β₂
  have move := first_move (B := 1) (T := 1) r θ sl (fun _ _ ↦ u)
      (fun _ _ ↦ 0) hr he hf h₁ h₂
  obtain ⟨P, sizeP, coef, regular⟩ := mlp_sparse_remainder r θ next sl x l hr small cp.le rp
    fixed move op
  obtain ⟨J, sizeJ, amp, trim, signed⟩ := mlp_trim_tangent_proxy r θ next sl x l G terminal
    hr.le small cp.le yp fixed move op forward back drift
  let zs := fun i ↦ ∑ j ∈ P, coef j * D j i
  let zh := fun i ↦ ∑ j ∈ J, amp j * D j i
  have budgetOk : (P ∪ J).card + I.card ≤ ⌊p * N⌋₊ := by
    have szP : (P.card : ℝ) ≤ (p / 4) * N := by
      apply (mul_le_mul_iff_left₀ (sq_pos_of_pos rp)).mp
      have sq := pow_le_pow_left₀ (mul_nonneg hr.le (by positivity : 0 ≤ 2 * K))
        ((le_div_iff₀ (by positivity : 0 < 2 * K)).mp sr) 2
      simp only [mul_pow, Real.sq_sqrt ph.le] at sq
      change (P.card : ℝ) * ρ ^ 2 ≤ 4 * N * (η * K) ^ 2 at sizeP
      nlinarith only [sizeP, mul_le_mul_of_nonneg_left sq nn]
    have szJ : (J.card : ℝ) ≤ (p / 2) * N := by
      apply (mul_le_mul_iff_left₀ (pow_pos yp 8)).mp
      change (J.card : ℝ) * Y ^ 8 ≤ 4 * N * M at sizeJ
      nlinarith only [sizeJ, mul_le_mul_of_nonneg_left countCap nn]
    apply Nat.le_floor
    have card : ((P ∪ J).card : ℝ) ≤ (P.card : ℝ) + J.card := by exact_mod_cast card_union_le P J
    push_cast
    linarith only [card, szP, szJ, sizeI]
  let rest := outsideChannels I (netChange f)
  let z := zs + zh - (netChange f - rest)
  have paired := masked_pairing D G spread P J I budgetOk coef amp (netChange f)
  have geom := pairing_with_sparse_error rest (tangent f - zh) G z tp.le paired
  have cancel : rest - (tangent f - zh) - z = remainder f - zs := by
    ext i; simp only [z, remainder, Pi.sub_apply, Pi.add_apply]; ring
  rw [cancel] at geom
  have signal := FinalSignal.loss_of_mass r θ sl u (.mlp l) hr he hf h₁ h₂ hm.le mass
  erw [mul_div_assoc, mul_neg, branch_pairing] at signal
  change η * a ≤ -pairing (tangent f) G at signal
  have qcap : rms (remainder f - zs) ≤ η * (2 * c) := by
    change rms (remainder f - zs) ≤ η * (4 * C * ρ * K) + η ^ 2 * E at regular
    have cρ : ρ * (1 + 4 * C * K) = c := div_mul_cancel₀ _ (by positivity)
    have cη := (le_div_iff₀ (by positivity : 0 < 1 + E)).mp lr
    nlinarith only [regular, mul_le_mul_of_nonneg_left cη hr.le,
      congrArg (fun t : ℝ ↦ η * t) cρ, mul_nonneg hr.le rp.le, sq_nonneg η]
  have clean : rms (tangent f - zh) ≤ η * (T * Y) := by
    change rms (tangent f - zh) ≤ η * (1 + 4 * B * C ^ 2 + 8 * C * K₀ * Y) at trim
    apply trim.trans (mul_le_mul_of_nonneg_left _ hr.le)
    dsimp only [T]
    nlinarith only [mul_le_mul_of_nonneg_right y1 (by positivity : 0 ≤ 1 + 4 * B * C ^ 2)]
  have loss : |pairing zh G| ≤ η * (a / 4) := by
    change |pairing zh G| ≤ η * 8 * K₀ * (Real.sqrt (Real.sqrt M * Q) / Y + δ) at signed
    apply signed.trans
    rw [show η * 8 * K₀ * (Real.sqrt (Real.sqrt M * Q) / Y + δ) =
        η * (8 * K₀ * Real.sqrt (Real.sqrt M * Q) / Y + 8 * K₀ * δ) by ring]
    exact mul_le_mul_of_nonneg_left (by linarith only [hotCap, driftCap]) hr.le
  refine le_of_not_gt fun fail ↦ ?_
  change rms rest < η * c at fail
  have cg : rms G ≤ V := Real.sqrt_le_sqrt grad
  have bound := mul_le_mul (add_le_add cg (le_refl τ)) (add_le_add (le_refl (rms rest)) qcap)
    (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)) (add_nonneg vp.le tp.le)
  have strict := mul_lt_mul_of_pos_left (add_lt_add_of_lt_of_le fail (le_refl (η * (2 * c))))
      (add_pos vp tp)
  have cleanLoss := (mul_le_mul_of_nonneg_left clean tp.le).trans
    (show τ * (η * (T * Y)) ≤ η * (a / 8) by
      linarith only [mul_le_mul_of_nonneg_left alignCap hr.le])
  have cEq : c * (8 * (V + τ)) = a := div_mul_cancel₀ _ (by positivity)
  rw [pairing_sub_left] at geom
  linarith only [signal, geom, bound, strict, cleanLoss,
      (neg_le_abs (pairing zh G)).trans loss,
    congrArg (fun z : ℝ ↦ η * z) cEq, mul_pos hr ap]

end

/-- At a preselected MLP, the gate-weighted change of the hidden backward signal, from the final
loss gradient to the MLP's own, exceeds any fixed `δ > 0` in RMS with probability tending to
zero as the depth grows. -/
theorem weighted_drift_tendsto (r : Recipe) (v : ℝ≥0) {δ : ℝ} (δp : 0 < δ)
    (heads dims layers : ℕ → ℕ+) (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop)
    (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)) :
    Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
      (standardLaw s r v).real {θ | δ < rms (fun j ↦
        mlpPreactivation r θ (l k) (incoming r θ (sl k) (fun _ : Fin 1 ↦ u k) (.mlp (l k)) 0) j *
          downPull θ (l k) ((fun i ↦ scaledBiasGrad r (sl k) (u k) (.mlp (l k)) i θ) -
            fun i ↦ scaledBiasGrad r (sl k) (u k) (.mlp (finalLayer s)) i θ) j)}) atTop (𝓝 0) := by
  let c₀ := 4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps
  let vB := (v : ℝ) * r.baseWidth
  have lim := (((depth_factor_tendsto r v deep).const_mul c₀).mul_const (vB ^ 2)).div_const (δ ^ 2)
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (by
    simpa only [mul_zero, zero_mul, zero_div] using lim)
  intro k
  let s := binaryShape (heads k) (dims k) (layers k)
  let μ := standardLaw s r v
  let weighted := fun (θ : Weights s) j ↦
    mlpPreactivation r θ (l k) (incoming r θ (sl k) (fun _ : Fin 1 ↦ u k) (.mlp (l k)) 0) j *
      downPull θ (l k) ((fun i ↦ scaledBiasGrad r (sl k) (u k) (.mlp (l k)) i θ) -
        fun i ↦ scaledBiasGrad r (sl k) (u k) (.mlp (finalLayer s)) i θ) j
  have est := mlp_weighted_gradient_drift (d := dims k) r v (sl k) (u k) (l k)
  have mk := mul_meas_ge_le_integral_of_nonneg (μ := μ)
      (f := fun θ ↦ meanSquare (weighted θ))
    (.of_forall fun θ ↦ meanSquare_nonneg (weighted θ)) est.integrable (δ ^ 2)
  apply (measureReal_mono (μ := μ) (s₂ := {θ | δ ^ 2 ≤ meanSquare (weighted θ)}) _).trans
  · exact (le_div_iff₀' (sq_pos_of_pos δp)).mpr (mk.trans est.upper)
  intro θ bad
  change δ ^ 2 ≤ meanSquare (weighted θ)
  rw [← rms_sq]
  exact pow_le_pow_left₀ δp.le (le_of_lt bad) 2

/-- Along a growing width and depth, the draws that violate `MovementData` have vanishing
probability. The mass `m`, second moment `U` and backward moment `Q` come from
`gaussian_local_control` and `gaussian_down_final_gradient_moment`, `C` and `M` are the operator
and eighth-moment bounds of the Gaussian initialization, and the drift tolerance `δ` and the
alignment tolerance `τ` are arbitrary. The budget is the sparse fraction of
`gaussian_sparse_axes_gradient`. -/
theorem movement_data_tendsto (r : Recipe) (v : ℝ≥0) (hv : 0 < v) :
    ∃ m > (0 : ℝ), ∃ U > (0 : ℝ), ∃ Q : ℝ, ∀ {δ τ : ℝ}, 0 < δ → 0 < τ →
      ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        let B := (r.baseWidth : ℝ)
        let p := sparseFraction v (τ / (4 * (B / Real.sqrt r.normEps)))
        (standardLaw s r v).real {θ | ¬ MovementData r θ (sl k) (u k) (l k) m U
          (8 * Real.sqrt ((v : ℝ) * B)) (eighthCap ((v : ℝ) * B)) Q δ τ
          ⌊p * Fintype.card (Channel s)⌋₊}) atTop (𝓝 0) := by
  obtain ⟨m, hm, U, hu, control⟩ := gaussian_local_control r v hv
  obtain ⟨Q, -, backward⟩ := gaussian_down_final_gradient_moment r v hv
  refine ⟨m, hm, U, hu, Q, ?_⟩
  intro δ τ δp tp heads dims layers wide deep sl u l
  let B := (r.baseWidth : ℝ)
  let C := 8 * Real.sqrt ((v : ℝ) * B)
  let M := eighthCap ((v : ℝ) * B)
  let p := sparseFraction v (τ / (4 * (B / Real.sqrt r.normEps)))
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (s k) r v
  let N := fun k ↦ (Fintype.card (Channel (s k)) : ℝ)
  let g := fun k ↦ ResidualGroup.mlp (s := s k) (l k)
  let x := fun k (θ : Weights (s k)) ↦ incoming r θ (sl k) (fun _ : Fin 1 ↦ u k) (g k)
  let G := fun k (θ : Weights (s k)) i ↦ scaledBiasGrad r (sl k) (u k) (g k) i θ
  let terminal := fun k (θ : Weights (s k)) i ↦ scaledBiasGrad r (sl k) (u k)
      (.mlp (finalLayer (s k))) i θ
  let budget := fun k ↦ ⌊p * N k⌋₊
  let O := fun k ↦ {θ : Weights (s k) | ∃ up b, C < ‖matrixOperator (mlpMatrix θ (l k) up b)‖}
  let F := fun k ↦ {θ | M < average (fun j ↦ (mlpPreactivation r θ (l k) (x k θ 0) j) ^ 8)}
  let Bwd := fun k ↦ {θ | Q < rms (fun j ↦ (downPull θ (l k) (terminal k θ) j) ^ 2)}
  let lost := fun k ↦ {θ : Weights (s k) | δ < rms (fun j ↦
    mlpPreactivation r θ (l k) (x k θ 0) j * downPull θ (l k) (G k θ - terminal k θ) j)}
  obtain ⟨pp, align⟩ := gaussian_sparse_axes_gradient r v hv tp
  have spread := align heads dims layers wide deep sl u l budget
    (fun k ↦ Nat.floor_le (mul_nonneg pp.le (Nat.cast_nonneg _)))
  have ops : Tendsto (fun k ↦ (μ k).real (O k)) atTop (𝓝 0) :=
    mlp_operator_exception_tendsto r v hv wide l
  have fwd : Tendsto (fun k ↦ (μ k).real (F k)) atTop (𝓝 0) :=
    mlp_initial_eighth_tendsto r v wide sl u l
  have drift : Tendsto (fun k ↦ (μ k).real (lost k)) atTop (𝓝 0) :=
    weighted_drift_tendsto r v δp heads dims layers deep sl u l
  have bwd : Tendsto (fun k ↦ (μ k).real (Bwd k ∪ lost k)) atTop (𝓝 0) :=
    rareUnion (backward heads dims layers wide sl u l) drift
  have fwdControl := rareUnion (rareUnion (control heads dims layers wide deep sl u g) ops) fwd
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (rareUnion (rareUnion fwdControl bwd) spread)
  intro k
  refine ENNReal.toReal_mono (measure_ne_top (μ k) _) (measure_mono_ae ?_)
  filter_upwards [initialized_ae (s k) r v] with θ fixed
  intro bad
  by_contra outside
  simp only [Set.mem_union, not_or] at outside
  obtain ⟨⟨⟨⟨noA, noO⟩, noF⟩, noBwd, noLost⟩, noS⟩ := outside
  obtain ⟨mass, grad⟩ := not_or.mp noA
  exact bad ⟨fixed, le_of_not_gt mass, le_of_not_gt grad,
    fun up b ↦ le_of_not_gt fun hit ↦ noO ⟨up, b, hit⟩, le_of_not_gt noF, le_of_not_gt noBwd,
    le_of_not_gt noLost, noS⟩

/-- Removing any sufficiently small fraction of coordinates leaves a
shape-independent first-step RMS lower bound. The mask may depend on the draw
and the update. This is the common estimate behind RMS and channel counts. -/
theorem gaussian_mlp_masked_movement (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) :
    ∃ p > (0 : ℝ), ∃ c > (0 : ℝ), ∃ w > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | ∃ η ∈ Ioc (0 : ℝ) w, ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
          ∃ I : Finset (Channel s), (I.card : ℝ) ≤ p * (Fintype.card (Channel s) : ℝ) ∧
          rms (outsideChannels I (netChange (branchPath r θ (sl k) (u k) (.mlp (l k)) η ε finalε
            β₁ β₂))) < η * c}) atTop (𝓝 0) := by
  obtain ⟨m, hm, U, hu, Q, good⟩ := movement_data_tendsto r v hv
  let B := (r.baseWidth : ℝ)
  let H := B / Real.sqrt r.normEps
  let a := m ^ 2 / (m + ε * B)
  let V := Real.sqrt U
  let M := eighthCap ((v : ℝ) * B)
  let C := 8 * Real.sqrt ((v : ℝ) * B)
  let K := 1 + 3 * B + 2 * C
  let K₀ := 1 + B + 2 * C
  let T := 1 + 4 * B * C ^ 2 + 8 * C * K₀
  let E := mlpErrorCap B C 0
  have bp : 0 < B := by dsimp [B]; positivity
  have hp : 0 < H := div_pos bp (Real.sqrt_pos.mpr r.normEps_pos)
  have ap : 0 < a := by dsimp [a]; positivity
  have vp : 0 < V := Real.sqrt_pos.mpr hu
  have cp : 0 < C := by dsimp [C]; positivity
  have kp : 0 < K := by dsimp [K]; positivity
  have k₀p : 0 ≤ K₀ := by dsimp [K₀]; positivity
  have ep : 0 ≤ E := by dsimp [E, mlpErrorCap]; positivity
  obtain ⟨Y, τ, y1, tp, pp, alignCap, hotCap, countCap⟩ := gate_cutoff (K := K₀)
      (R := Real.sqrt (Real.sqrt M * Q)) (M := M) v hv hp ap
    (by dsimp [T]; positivity : 0 < T)
  let δ := a / (64 * (1 + K₀))
  have δp : 0 < δ := by dsimp [δ]; positivity
  have driftCap : 8 * K₀ * δ ≤ a / 8 := by
    have dEq : δ * (64 * (1 + K₀)) = a := div_mul_cancel₀ _ (by positivity)
    linarith only [dEq, δp]
  let p := sparseFraction v (τ / (4 * H))
  let c := a / (8 * (V + τ))
  let ρ := c / (1 + 4 * C * K)
  have lp : 0 < c := by dsimp [c]; positivity
  have rp : 0 < ρ := by dsimp [ρ]; positivity
  let w := min 1 (min (c / (1 + E)) (ρ * Real.sqrt (p / 4) / (2 * K)))
  have ph : 0 < p / 4 := by positivity
  have wp : 0 < w := by dsimp [w]; positivity
  refine ⟨p / 4, ph, c, lp, w, wp, ?_⟩
  intro heads dims layers wide deep sl u l
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (good δp tp heads dims layers wide deep sl u l)
  intro k
  apply measureReal_mono _ (measure_ne_top _ _)
  rintro θ ⟨η, rate, β₁, h₁, β₂, h₂, I, sizeI, fail⟩ data
  have small := rate.2.trans (min_le_left ..)
  have lr := (rate.2.trans (min_le_right ..)).trans (min_le_left ..)
  have sr := (rate.2.trans (min_le_right ..)).trans (min_le_right ..)
  exact absurd fail (not_lt.mpr (masked_movement_of_data r θ (sl k) (u k) (l k) he hf hm hu cp tp
    y1 pp data alignCap hotCap driftCap countCap rate.1 small lr sr h₁ h₂ I sizeI))

/-- Fraction of local residual coordinates moved by at least cη/d when
the whole MLP and its incoming normalization take their trained values. -/
def mlpMovingFraction {h d L : ℕ+} (r : Recipe) (θ : Weights (binaryShape h d L)) (sl : Fin h → ℝ)
    (u : Fin 2) (l : Fin L) (η ε finalε β₁ β₂ c : ℝ) :=
  frequency (fun i ↦ |localChange r θ sl u (.mlp l) η ε finalε β₁ β₂ i|)
    (Ici (η * c / depthRatio r (binaryShape h d L)))

/-- A fixed positive fraction of the channels of any preselected whole MLP
move by at least cη/d with high probability. One Gaussian draw works
throughout a positive rate window independent of width and depth. -/
theorem gaussian_mlp_moving_coordinates (r : Recipe) (v : ℝ≥0) (hv : 0 < v)
    {ε finalε : ℝ} (he : 0 < ε) (hf : 0 < finalε) :
    ∃ p > (0 : ℝ), ∃ c > (0 : ℝ), ∃ w > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | ∃ η ∈ Ioc (0 : ℝ) w, ∃ β₁ < (1 : ℝ), ∃ β₂ < (1 : ℝ),
          mlpMovingFraction r θ (sl k) (u k) (l k) η ε finalε β₁ β₂ c < p}) atTop (𝓝 0) := by
  classical
  obtain ⟨p, pp, c, cp, w, wp, law⟩ := gaussian_mlp_masked_movement r v hv he hf
  refine ⟨p, pp, c / 2, half_pos cp, w, wp, ?_⟩
  intro heads dims layers wide deep sl u l
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (law heads dims layers wide deep sl u l)
  intro k
  apply measureReal_mono _ (measure_ne_top _ _)
  rintro θ ⟨η, rate, β₁, h₁, β₂, h₂, fail⟩
  let s := binaryShape (heads k) (dims k) (layers k)
  let f := branchPath r θ (sl k) (u k) (.mlp (l k)) η ε finalε β₁ β₂
  let t := η * (c / 2)
  let I := univ.filter fun i ↦ t ≤ |netChange f i|
  have dp : 0 < depthRatio r s := depthRatio_pos r s
  change 0 < depthRatio r (binaryShape (heads k) (dims k) (layers k)) at dp
  have tp : 0 ≤ t := mul_nonneg rate.1.le (half_pos cp).le
  have count : (I.card : ℝ) ≤ p * (Fintype.card (Channel s) : ℝ) := by
    simp only [mlpMovingFraction, frequency, localChange_eq r θ (sl k) (u k), abs_div,
        abs_of_pos dp, Set.mem_Ici, div_le_div_iff_of_pos_right dp] at fail
    exact ((div_lt_iff₀ (Nat.cast_pos.mpr Fintype.card_pos)).mp fail).le
  refine ⟨η, rate, β₁, h₁, β₂, h₂, I, count, (rms_sup _ tp ?_).trans_lt ?_⟩
  · intro i
    by_cases hi : i ∈ I
    · simpa only [outsideChannels, ite_eq_left hi, abs_zero] using tp
    · have same : |outsideChannels I (netChange f) i| = |netChange f i| := by
        simp [outsideChannels, hi]
      exact same.le.trans (le_of_not_ge fun big ↦ hi (mem_filter.mpr ⟨mem_univ _, big⟩))
  · exact mul_lt_mul_of_pos_left (half_lt_self cp) rate.1

end JaxHPLean.Transformer.BranchSignal
