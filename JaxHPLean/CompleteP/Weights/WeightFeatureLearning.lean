/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Weights.WeightStats
public import JaxHPLean.CompleteP.Remainder.FinalLogitTraining
public import Mathlib.Algebra.Order.Chebyshev

/-! A fixed-rate lower bound for Eq. 4 of CompleteP. Train one binary token
with target zero and install the first AdamW step of the four weight tensors
of the last MLP: both matrices and both biases, with the input LayerNorm of
the branch held fixed. At each fixed rate `0 < η ≤ 1`, as width and depth grow,
the probability tends to zero that a draw meets `HiddenActive` and `Decoupled`
and yet the Taylor remainder of the branch output, before the `1/depth` factor,
is below a constant times `η³` or its tangent is above a constant times `η`
(`gaussian_weight_step_lower`). -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set GaussianMatrix
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- Output of the last MLP along the first step of its four weight tensors,
at the incoming stream of the initial model. -/
def weightStepBranch (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (η ε finalε β₁ β₂ : ℝ)
    (a : ℝ) : Channel S → ℝ :=
  rawBranch r (.mlp (finalLayer S)) (groupPath (.mlp (finalLayer S)) θ
    (keepNorm θ (singletonStep r θ sl u η ε finalε β₁ β₂)) a) sl
    (incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp (finalLayer S))) 0

/-- A large negative dot product with the loss gradient forces a large remainder. -/
theorem remainder_of_dot (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    {η ε finalε β₁ β₂ U₀ m : ℝ} (h₁ : β₁ < 1) (h₂ : β₂ < 1) (hU : 0 < U₀)
    (second : (Fintype.card (Channel S) : ℝ) * depthRatio r S ^ 2 * ∑ k,
        unitB r θ sl u 0 (finalLayer S) k ^ 2 ≤ U₀)
    (big : m / 4 ≤ remainderDot r θ sl u 0 (finalLayer S) η ε) :
    m / 4 * depthRatio r S / Real.sqrt U₀ ≤
        rms (remainder (weightStepBranch r θ sl u η ε finalε β₁ β₂)) := by
  let l := finalLayer S
  let N := (Fintype.card (Channel S) : ℝ)
  let D := depthRatio r S
  let b := unitB r θ sl u 0 l
  let R := remainder (weightStepBranch r θ sl u η ε finalε β₁ β₂)
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have dp : 0 < D := depthRatio_pos r S
  have eq : remainderDot r θ sl u 0 l η ε = -(∑ k, b k * R k) :=
      (weight_step_dot r θ sl u 0 l η ε finalε h₁ h₂).2.symm
  have cs := average_mul_le_rms_mul_rms (fun k ↦ -b k) R
  have avg : average (fun k ↦ -b k * R k) = (-(∑ k, b k * R k)) / N := by
    simp only [average, neg_mul, Finset.sum_neg_distrib]; rfl
  have rb : rms (fun k ↦ -b k) ≤ Real.sqrt U₀ / (N * D) := by
    have ms : meanSquare (fun k ↦ -b k) = (∑ k, b k ^ 2) / N := by
      simp only [meanSquare, average, neg_sq]; rfl
    unfold rms; rw [ms]
    rw [show Real.sqrt U₀ / (N * D) = Real.sqrt (U₀ / (N * D) ^ 2) by
      rw [Real.sqrt_div hU.le, Real.sqrt_sq (by positivity)]]
    apply Real.sqrt_le_sqrt
    rw [div_le_div_iff₀ np (by positivity)]
    nlinarith [second]
  have rn : 0 ≤ rms R := Real.sqrt_nonneg _
  have chain : m / 4 ≤ N * (Real.sqrt U₀ / (N * D) * rms R) := by
    have h1 : (-(∑ k, b k * R k)) / N ≤ Real.sqrt U₀ / (N * D) * rms R :=
      (avg ▸ cs).trans (mul_le_mul_of_nonneg_right rb rn)
    rw [div_le_iff₀ np] at h1
    linarith [big, eq]
  have su : 0 < Real.sqrt U₀ := Real.sqrt_pos.mpr hU
  rw [div_le_iff₀ su]
  calc m / 4 * D ≤ N * (Real.sqrt U₀ / (N * D) * rms R) * D :=
      mul_le_mul_of_nonneg_right chain dp.le
    _ = rms R * Real.sqrt U₀ := by field_simp

theorem lbLip_pos (r : Recipe) {ε U₀ E8 : ℝ} (he : 0 < ε) (hE : 0 ≤ E8) : 0 < lbLip r ε U₀ E8 := by
  have := Real.sqrt_nonneg U₀
  unfold lbLip; positivity

theorem lbMean_pos (r : Recipe) {v ε m₀ c₄ E8 : ℝ} (hv : 0 < v) (he : 0 < ε) (hm : 0 < m₀)
    (hc : 0 < c₄) :
    0 < lbMean r v ε m₀ c₄ E8 := by
  have : (0 : ℝ) < max 1 (2 * E8 / c₄) := lt_of_lt_of_le one_pos (le_max_left _ _)
  unfold lbMean; positivity

/-- On a typical draw the tangent of the weight step is at most a constant times `η`. -/
theorem weight_tangent_upper (r : Recipe) (v : ℝ≥0) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    {η ε finalε β₁ β₂ m : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hf : 0 < finalε)
    (h₁ : β₁ < 1) (h₂ : β₂ < 1) (data : FinalData r v θ sl u m) :
    let B := (r.baseWidth : ℝ)
    let C := 8 * Real.sqrt ((v : ℝ) * B)
    rms (tangent (weightStepBranch r θ sl u η ε finalε β₁ β₂)) ≤
      η * (normMovementCap B C (1 + eighthCap ((v : ℝ) * B)) 0 +
          mlpErrorCap B C (4 * 0 + 4 * (1 + 3 * B) ^ 2)) := by
  intro B C
  let l := finalLayer S
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l)
  let next := keepNorm θ (singletonStep r θ sl u η ε finalε β₁ β₂)
  let f := weightStepBranch r θ sl u η ε finalε β₁ β₂
  have move (p : Parameter S) : |next p - θ p| ≤ (group r η 1 1 0 p).rate := by
    have fm := first_move (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ 0) hr he hf h₁ h₂ p
    cases p <;> first
      | exact fm
      | (simp only [next, keepNorm, sub_self, abs_zero]; exact (abs_nonneg _).trans fm)
  have image : rms (fun j ↦ normInputImage r θ next l (x 0) j ^ 2) ≤ η ^ 2 * 0 := by
    have z : (fun j ↦ normInputImage r θ next l (x 0) j ^ 2) = fun _ ↦ 0 := by
      funext j
      have same (i) : normalize r next (.mlp l) (x 0) i = normalize r θ (.mlp l) (x 0) i := rfl
      simp only [normInputImage, same, sub_self, mul_zero, Finset.sum_const_zero, ne_eq,
          OfNat.ofNat_ne_zero,
        not_false_eq_true, zero_pow]
    rw [z]; simp [rms, meanSquare, average]
  have bounds := mlp_norm_rate_bounds r θ next sl x l hr small (show 0 ≤ C by dsimp [C]; positivity)
    (by positivity [eighthCap_nonneg ((v : ℝ) * B)] : (0 : ℝ) ≤ 1 + eighthCap ((v : ℝ) * B))
    le_rfl data.fixed move data.op
    (rms_squared_of_eighth _ (eighthCap_nonneg _) data.moment) image
  obtain ⟨net, rem⟩ := bounds
  change rms (netChange f) ≤ _ at net
  change rms (remainder f) ≤ _ at rem
  have split : tangent f = netChange f + fun i ↦ -remainder f i := by
    funext i; simp only [remainder, Pi.add_apply]; ring
  have negr : rms (fun i ↦ -remainder f i) = rms (remainder f) := by simp [rms, meanSquare]
  have errn : 0 ≤ mlpErrorCap B C (4 * 0 + 4 * (1 + 3 * B) ^ 2) := by
    by_contra neg
    have : η ^ 2 * mlpErrorCap B C (4 * 0 + 4 * (1 + 3 * B) ^ 2) < 0 :=
        mul_neg_of_pos_of_neg (by positivity) (lt_of_not_ge neg)
    linarith [Real.sqrt_nonneg (meanSquare (remainder f)),
        show rms (remainder f) = Real.sqrt (meanSquare (remainder f)) from rfl]
  have rem' : rms (remainder f) ≤ η * mlpErrorCap B C (4 * 0 + 4 * (1 + 3 * B) ^ 2) :=
    rem.trans (mul_le_mul_of_nonneg_right (by nlinarith) errn)
  calc rms (tangent f) ≤ rms (netChange f) + rms (fun i ↦ -remainder f i) := split ▸ rms_add _ _
    _ ≤ η * normMovementCap B C (1 + eighthCap ((v : ℝ) * B)) 0 + η *
        mlpErrorCap B C (4 * 0 + 4 * (1 + 3 * B) ^ 2) := by
      rw [negr]; exact add_le_add net rem'
    _ = _ := by ring

/-- Typical statistics of the last MLP give the event `WeightData`. `active`
says that the hidden units are active on average. `decoupled` says that the
loss gradient is nearly orthogonal to the output of the branch. -/
theorem weight_data_of_final (r : Recipe) (v : ℝ≥0) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    {η ε m₀ U₀ c₄ : ℝ} (hr : 0 < η) (small : η ≤ 1) (he : 0 < ε) (hm : 0 < m₀) (hc : 0 < c₄)
    (data : FinalData r v θ sl u m₀)
    (second : meanSquare (fun i ↦ scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ) ≤ U₀)
    (active : c₄ ≤ average fun j ↦ relu (unitY r θ sl u (finalLayer S) j) ^ 4)
    (decoupled : depthRatio r S * |∑ j, relu (unitY r θ sl u (finalLayer S) j) ^ 2 *
        unitK r θ sl u 0 (finalLayer S) j| ≤
      lbMean r v ε m₀ c₄ (eighthCap ((v : ℝ) * r.baseWidth)) * c₄ * η /
          (8 * lbLip r ε U₀ (eighthCap ((v : ℝ) * r.baseWidth)))) :
    let E8 := eighthCap ((v : ℝ) * r.baseWidth)
    let H := (Fintype.card (Hidden S) : ℝ)
    let sc := rawScale r S
    let m := lbMean r v ε m₀ c₄ E8 * η ^ 3 / depthRatio r S
    let Lc := η ^ 2 * H * lbLip r ε U₀ E8
    WeightData r v θ sl u 0 (finalLayer S) η ε m (η ^ 4 * sc ^ 2 * H *
        lbVar r v U₀ E8) Lc (m / (4 * Lc)) (H * c₄)
      (v * U₀ / r.baseWidth * sc ^ 2) := by
  intro E8 H sc m Lc
  let l := finalLayer S
  let N := (Fintype.card (Channel S) : ℝ)
  let D := depthRatio r S
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have dp : 0 < D := depthRatio_pos r S
  have Hp : 0 < H := Nat.cast_pos.mpr Fintype.card_pos
  have hE : 0 ≤ E8 := eighthCap_nonneg _
  have lp := lbLip_pos r (U₀ := U₀) he hE
  have second' : N * D ^ 2 * ∑ k, unitB r θ sl u 0 l k ^ 2 ≤ U₀ := by
    refine le_trans (le_of_eq ?_) second
    have each (i : Channel S) : scaledBiasGrad r sl u (.mlp l) i θ ^ 2 = D ^ 2 * N ^ 2 *
        unitB r θ sl u 0 l i ^ 2 := by
      change (D * N * unitB r θ sl u 0 l i) ^ 2 = _; ring
    show N * D ^ 2 * ∑ k, unitB r θ sl u 0 l k ^ 2 =
      (∑ i, scaledBiasGrad r sl u (.mlp l) i θ ^ 2) / N
    rw [Finset.sum_congr rfl fun i _ ↦ each i, ← Finset.mul_sum]
    field_simp
  have gain (i) : θ (.gain (.mlp l) i) = 1 := (congrFun data.fixed (.gain (.mlp l) i)).symm
  have shift (i) : θ (.shift (.mlp l) i) = 0 := (congrFun data.fixed (.shift (.mlp l) i)).symm
  have zsq : ∑ i, unitZ r θ sl u l i ^ 2 ≤ N := normalize_sum_sq_le r θ (.mlp l) gain shift _
  have zabs : ∑ i, |unitZ r θ sl u l i| ≤ N := by
    have cs := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun i ↦ |unitZ r θ sl u l i|)
    simp only [sq_abs, Finset.card_univ] at cs
    have sn : 0 ≤ ∑ i, |unitZ r θ sl u l i| := Finset.sum_nonneg fun _ _ ↦ abs_nonneg _
    have : (∑ i, |unitZ r θ sl u l i|) ^ 2 ≤ N ^ 2 := by
      calc _ ≤ N * ∑ i, unitZ r θ sl u l i ^ 2 := cs
        _ ≤ N * N := mul_le_mul_of_nonneg_left zsq np.le
        _ = N ^ 2 := by ring
    exact abs_le_of_sq_le_sq' this np.le |>.2
  apply weight_data_of_stats r v θ sl u 0 l hr small he hm hc hE
    { mass := data.mass, second := second', zabs, zsq, fourth := active, eighth := data.moment }
  have eq : m / (4 * Lc) / 2 * (H * c₄) = lbMean r v ε m₀ c₄ E8 * c₄ * η / (8 * lbLip r ε U₀ E8) /
      D := by
    simp only [m, Lc, D]; field_simp; ring
  rw [eq, le_div_iff₀ dp, mul_comm]
  exact decoupled

/-- The failure bound of `weight_dot_law` at the explicit parameters is of order `1/N`. -/
theorem tail_bound_eq (η B N D lbV lbM lbL vU c₄ : ℝ) (hη : η ≠ 0) (hB : B ≠ 0) (hN : N ≠ 0)
    (hD : D ≠ 0)
    (hM : lbM ≠ 0) (hc : c₄ ≠ 0) :
    (η ^ 4 * (B / (N * D)) ^ 2 * (4 * N) * lbV) / ((lbM * η ^ 3 / D) / 2) ^ 2 +
        4 * (vU / B * (B / (N * D)) ^ 2) /
            (((lbM * η ^ 3 / D) / (4 * (η ^ 2 * (4 * N) * lbL))) ^ 2 * ((4 * N) * c₄)) =
      (16 * B ^ 2 * lbV + 256 * vU * B * lbL ^ 2 / c₄) / (lbM ^ 2 * η ^ 2) / N := by
  field_simp; ring

/-- The hidden units of the last MLP are active on average. -/
def HiddenActive (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) (c₄ : ℝ) : Prop :=
  c₄ ≤ average fun j ↦ relu (unitY r θ sl u (finalLayer S) j) ^ 4

/-- The loss gradient at the output of the last MLP is nearly orthogonal to that output. -/
def Decoupled (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) (δ : ℝ) : Prop :=
  depthRatio r S * |∑ j, relu (unitY r θ sl u (finalLayer S) j) ^ 2 *
      unitK r θ sl u 0 (finalLayer S) j| ≤ δ

/-- A fixed-rate lower bound for the weight tensors of the last MLP. Along every
joint width and depth path, the probability tends to zero that a draw has active
hidden units and a loss gradient decoupled from the branch output, and yet the
first AdamW step has a Taylor remainder below `c η³` in the branch output or a
tangent above `K η`. The constants do not depend on width or depth. -/
theorem gaussian_weight_step_lower (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ} (he : 0 < ε)
    (hf : 0 < finalε) :
    ∃ m₀ > (0 : ℝ), ∃ U₀ > (0 : ℝ), ∃ K : ℝ, ∀ {c₄ η β₁ β₂ : ℝ}, 0 < c₄ → 0 < η → η ≤ 1 → β₁ < 1 →
        β₂ < 1 →
      ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      let E8 := eighthCap ((v : ℝ) * r.baseWidth)
      let cm := lbMean r v ε m₀ c₄ E8
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | HiddenActive r θ (sl k) (u k) c₄ ∧ Decoupled r θ (sl k) (u k) (cm * c₄ * η /
            (8 * lbLip r ε U₀ E8)) ∧
          (rms (remainder (weightStepBranch r θ (sl k) (u k) η ε finalε β₁ β₂)) < cm * η ^ 3 /
              (4 * Real.sqrt U₀) ∨
            K * η < rms (tangent (weightStepBranch r θ (sl k) (u k) η ε finalε β₁ β₂)))})
        atTop (𝓝 0) := by
  obtain ⟨m₀, hm₀, dataLaw⟩ := final_data_law r v hv
  obtain ⟨m₁, _, U₀, hU, ctl⟩ := gaussian_local_control r v hv
  let B := (r.baseWidth : ℝ)
  let C := 8 * Real.sqrt ((v : ℝ) * B)
  let E8 := eighthCap ((v : ℝ) * B)
  let K := normMovementCap B C (1 + E8) 0 + mlpErrorCap B C (4 * 0 + 4 * (1 + 3 * B) ^ 2)
  refine ⟨m₀, hm₀, U₀, hU, K, ?_⟩
  intro c₄ η β₁ β₂ hc hr small h₁ h₂ heads dims layers wide deep sl u E8' cm
  have hE : 0 ≤ E8 := eighthCap_nonneg _
  have vp : (0 : ℝ) < v := hv
  have cmp : 0 < cm := lbMean_pos r vp he hm₀ hc
  have lp : 0 < lbLip r ε U₀ E8 := lbLip_pos r he hE
  have bp : 0 < B := by positivity
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (s k) r v
  let l := fun k ↦ finalLayer (s k)
  let N := fun k ↦ (Fintype.card (Channel (s k)) : ℝ)
  let D := fun k ↦ depthRatio r (s k)
  let H := fun k ↦ (Fintype.card (Hidden (s k)) : ℝ)
  let sc := fun k ↦ rawScale r (s k)
  let m := fun k ↦ cm * η ^ 3 / D k
  let Lc := fun k ↦ η ^ 2 * H k * lbLip r ε U₀ E8
  let V := fun k ↦ η ^ 4 * sc k ^ 2 * H k * lbVar r v U₀ E8
  let vmax := fun k ↦ (v : ℝ) * U₀ / B * sc k ^ 2
  have np (k) : 0 < N k := Nat.cast_pos.mpr Fintype.card_pos
  have dp (k) : 0 < D k := by simp only [D, depthRatio]; positivity
  have Hp (k) : 0 < H k := Nat.cast_pos.mpr Fintype.card_pos
  have mp (k) : 0 < m k := by have := dp k; simp only [m]; positivity
  have Lp (k) : 0 < Lc k := by have := Hp k; simp only [Lc]; positivity
  let bad := fun k ↦ {θ : Weights (s k) | ¬ FinalData r v θ (sl k) (u k) m₀}
  let big := fun k ↦
      {θ : Weights (s k) | biasMass (B := 1) (T := 1) r θ (sl k) (fun _ _ ↦ u k) (fun _ _ ↦ 0)
      (.mlp (l k)) < m₁ ∨ U₀ < meanSquare (fun i ↦ scaledBiasGrad r (sl k) (u k) (.mlp (l k)) i θ)}
  let low := fun k ↦
      {θ : Weights (s k) | WeightData r v θ (sl k) (u k) 0 (l k) η ε (m k) (V k) (Lc k)
      (m k / (4 * Lc k)) (H k * c₄) (vmax k) ∧ remainderDot r θ (sl k) (u k) 0 (l k) η ε < m k / 4}
  let cst := (16 * B ^ 2 * lbVar r v U₀ E8 + 256 * ((v : ℝ) * U₀) * B * lbLip r ε U₀ E8 ^ 2 / c₄) /
      (cm ^ 2 * η ^ 2)
  have lowBound (k) : (μ k).real (low k) ≤ cst / N k := by
    have τp : 0 < m k / (4 * Lc k) := div_pos (mp k) (by have := Lp k; positivity)
    have law := weight_dot_law (s := s k) r v (sl k) (u k) 0 (l k) (η := η) (ε := ε) (m := m k)
        (V := V k)
      (L := Lc k) (τ := m k / (4 * Lc k)) (hm := H k * c₄) (vmax := vmax k) hr.le he (mp k) τp
      (mul_pos (Hp k) hc) (by have := Hp k; have := lbLip_pos r (U₀ := U₀) he hE
                              have hV : 0 ≤ lbVar r v U₀ E8 := by unfold lbVar; positivity
                              simp only [V]; positivity)
      (by simp only [vmax]; positivity)
      (le_of_eq (by rw [div_mul_eq_mul_div, mul_div_mul_right _ _ (Lp k).ne']))
    refine law.trans (le_of_eq ?_)
    have scE : sc k = B / (N k * D k) := rawScale_eq r (s k)
    have HN : H k = 4 * N k := hidden_card (s k)
    simp only [V, vmax, m, Lc, cst]
    rw [scE, HN]
    exact tail_bound_eq η B (N k) (D k) (lbVar r v U₀ E8) cm (lbLip r ε U₀ E8)
        ((v : ℝ) * U₀) c₄ hr.ne' bp.ne'
      (np k).ne' (dp k).ne' cmp.ne' hc.ne'
  have limLow : Tendsto (fun k ↦ cst / N k) atTop (𝓝 0) := tendsto_const_nhds.div_atTop wide
  have limBad := dataLaw heads dims layers wide deep sl u
  have limBig := ctl heads dims layers wide deep sl u (fun k ↦ .mlp (l k))
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _
    (by simpa only [add_zero] using (limBad.add limBig).add limLow)
  intro k
  refine (measureReal_mono (h₂ := measure_ne_top _ _) (s₂ := bad k ∪ big k ∪ low k) ?_).trans
    ((measureReal_union_le _ _).trans (add_le_add (measureReal_union_le _ _) (lowBound k)))
  rintro θ ⟨active, dec, fail⟩
  by_contra out
  simp only [Set.mem_union, not_or] at out
  obtain ⟨⟨nb, ng⟩, nl⟩ := out
  have data : FinalData r v θ (sl k) (u k) m₀ := not_not.mp nb
  have second : meanSquare (fun i ↦ scaledBiasGrad r (sl k) (u k) (.mlp (l k)) i θ) ≤ U₀ :=
    le_of_not_gt fun hit ↦ ng (Or.inr hit)
  have wd := weight_data_of_final r v θ (sl k) (u k) hr small he hm₀ hc data second active dec
  have large : m k / 4 ≤ remainderDot r θ (sl k) (u k) 0 (l k) η ε := le_of_not_gt fun hit ↦
      nl ⟨wd, hit⟩
  have second' : N k * D k ^ 2 * ∑ i, unitB r θ (sl k) (u k) 0 (l k) i ^ 2 ≤ U₀ := by
    refine le_trans (le_of_eq ?_) second
    have each (i : Channel (s k)) : scaledBiasGrad r (sl k) (u k) (.mlp (l k)) i θ ^ 2 =
        D k ^ 2 * N k ^ 2 * unitB r θ (sl k) (u k) 0 (l k) i ^ 2 := by
      change (D k * N k * unitB r θ (sl k) (u k) 0 (l k) i) ^ 2 = _; ring
    show N k * D k ^ 2 * ∑ i, unitB r θ (sl k) (u k) 0 (l k) i ^ 2 =
      (∑ i, scaledBiasGrad r (sl k) (u k) (.mlp (l k)) i θ ^ 2) / N k
    rw [Finset.sum_congr rfl fun i _ ↦ each i, ← Finset.mul_sum]
    have := (np k).ne'
    field_simp
  have rem := remainder_of_dot r θ (sl k) (u k) (finalε := finalε) h₁ h₂ hU second' large
  have tan := weight_tangent_upper r v θ (sl k) (u k) hr small he hf h₁ h₂ data
  have scale : m k / 4 * D k / Real.sqrt U₀ = cm * η ^ 3 / (4 * Real.sqrt U₀) := by
    have := (dp k).ne'; have := (Real.sqrt_pos.mpr hU).ne'
    simp only [m]; field_simp
  rw [scale] at rem
  rcases fail with small' | large'
  · exact absurd rem (not_le.mpr small')
  · exact absurd (tan.trans_eq (mul_comm _ _)) (not_le.mpr large')

end JaxHPLean.Transformer.BranchSignal
