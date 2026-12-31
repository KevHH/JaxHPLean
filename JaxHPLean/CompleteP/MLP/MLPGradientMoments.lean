/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.MLPInitialization
public import JaxHPLean.CompleteP.MLP.MLPMovement
public import JaxHPLean.CompleteP.Signal.SparseGradient
public import JaxHPLean.CompleteP.Signal.FinalResponse

/-! Control of the actual backward signal arriving at the last MLP.
Errors from centering and the supervised margin must survive multiplication
by a width-dependent factor to control hidden fourth moments. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set GaussianMatrix
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- At the final MLP the uncentered readout approximation has RMS error
at most N^(-1/4) with failure O(N^(-1/2)), uniformly in depth. -/
theorem final_readout_proxy_tail (r : Recipe) (v : ℝ≥0) (sl : Fin h → ℝ) (u : Token S) :
    let e := Real.sqrt r.normEps
    let H := (r.baseWidth : ℝ) / e
    let N := (Fintype.card (Channel S) : ℝ)
    let G := fun (θ : Weights S) i ↦ scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ
    (standardLaw S r v).real {θ | ¬ ∃ a : ℝ, |a| ≤ H ∧
      Real.sqrt (Real.sqrt N) * rms (G θ - fun i ↦ a * classDifference θ i) ≤ 1} ≤
      ((2 * H) ^ 2 * variance id (contrastLaw v) + 32 * (v : ℝ) * r.baseWidth ^ 2 / e ^ 2) /
          Real.sqrt N := by
  let μ := standardLaw S r v
  let N := (Fintype.card (Channel S) : ℝ)
  let R := Real.sqrt (Real.sqrt N)
  let e := Real.sqrt r.normEps
  let H := (r.baseWidth : ℝ) / e
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have rp : 0 < R := Real.sqrt_pos.mpr (Real.sqrt_pos.mpr np)
  have ep : 0 < e := Real.sqrt_pos.mpr r.normEps_pos
  have hp : 0 < H := by dsimp [H]; positivity
  have R2 : R ^ 2 = Real.sqrt N := Real.sq_sqrt (Real.sqrt_nonneg _)
  have R4 : (Real.sqrt N) ^ 2 = N := Real.sq_sqrt np.le
  let τ := 1 / (2 * H * R)
  let δ := e / (4 * R)
  let mean := {θ : Weights S | τ ≤ |average (classDifference θ)|}
  let score := fun (j : Fin 2) (θ : Weights S) ↦ logits r θ sl (fun _ : Fin 1 ↦ u) 0 j
  let bad := fun j ↦ {θ | δ ^ 2 ≤ score j θ ^ 2}
  have tp : 0 < τ := by dsimp [τ]; positivity
  have dp : 0 < δ := by dsimp [δ]; positivity
  have mt : μ.real mean ≤ (2 * H) ^ 2 * variance id (contrastLaw v) / Real.sqrt N := by
    apply (contrast_mean_tail r v tp).trans_eq
    change _ / τ ^ 2 / N = _
    dsimp [τ]; rw [div_pow, mul_pow, R2]
    field_simp
    rw [R4]
  have st (j) : μ.real (bad j) ≤ 16 * (v : ℝ) * r.baseWidth ^ 2 / e ^ 2 / Real.sqrt N := by
    have mom := initial_logit_bound r v sl (fun _ : Fin 1 ↦ u) 0 j
    have mark := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := fun θ ↦ score j θ ^ 2)
      (.of_forall fun _ ↦ sq_nonneg _) mom.integrable (δ ^ 2)
    apply ((le_div_iff₀' (sq_pos_of_pos dp)).mpr (mark.trans mom.upper)).trans_eq
    change _ / N / δ ^ 2 = _
    dsimp [δ]
    rw [div_pow, mul_pow, R2]
    field_simp
    ring_nf
    rw [R4]
  apply (ENNReal.toReal_mono (measure_ne_top μ _) (measure_mono_ae (t :=
      mean ∪ bad 0 ∪ bad 1) ?_)).trans
  · have cover := (measureReal_union_le (μ := μ) (mean ∪ bad 0) (bad 1)).trans
      (add_le_add (measureReal_union_le _ _) le_rfl)
    exact (cover.trans (add_le_add (add_le_add mt (st 0)) (st 1))).trans_eq (by ring)
  filter_upwards [initialized_ae S r v] with θ fixed
  intro fail
  by_contra outside
  apply fail
  obtain ⟨a, ha, re⟩ := readout_proxy_bound r θ sl u (.mlp (finalLayer S)) fixed
  have zero : gradientError r sl u (.mlp (finalLayer S)) θ = 0 :=
      by simp [gradientError, meanSquare, average]
  rw [zero, Real.sqrt_zero, zero_add] at re
  have term (j) (miss : θ ∉ bad j) : |score j θ| ≤ δ := by
    have h : score j θ ^ 2 ≤ δ ^ 2 := le_of_not_ge miss
    exact (sq_le_sq.mp h).trans_eq (abs_of_pos dp)
  have logitsBound := (abs_sub (score 0 θ) (score 1 θ)).trans (add_le_add
    (term 0 (fun h ↦ outside (Or.inl (Or.inr h)))) (term 1 (fun h ↦ outside (Or.inr h))))
  have margin : |binaryMargin r θ sl u| / e ≤ (δ + δ) / e :=
      div_le_div_of_nonneg_right logitsBound ep.le
  have av : |average (classDifference θ)| ≤ τ := le_of_not_ge fun h ↦ outside (Or.inl (Or.inl h))
  refine ⟨a, ha,
      (mul_le_mul_of_nonneg_left (re.trans (add_le_add margin (mul_le_mul_of_nonneg_left av hp.le)))
        rp.le).trans_eq ?_⟩
  dsimp only [τ, δ]
  field_simp
  ring

/-- Pulling a channel vector `G` back through the down matrix of the MLP at layer `l` gives
squared hidden entries of RMS at most `2 (H² √(1 + M) + 2 C²)`. This holds when `G` lies within
`N^(-1/4)` in RMS of a multiple `a w` with `|a| ≤ H`, the pull-back of `w` has eighth moment at
most `M`, and every down block has operator norm at most `C`. -/
private theorem pull_moment {s : Shape} (θ : Weights s) (l : Layer s) (w G : Channel s → ℝ)
    {a H C M : ℝ}
    (ha : |a| ≤ H) (cp : 0 ≤ C) (op : ∀ b, ‖matrixOperator (mlpMatrix θ l false b)‖ ≤ C)
    (eighth : average (fun j ↦ (downPull θ l w j) ^ 8) ≤ M)
    (close : Real.sqrt (Real.sqrt (Fintype.card (Channel s))) * rms (G - fun i ↦ a * w i) ≤ 1) :
    rms (fun j ↦ (downPull θ l G j) ^ 2) ≤ 2 * (H ^ 2 * Real.sqrt (1 + M) + 2 * C ^ 2) := by
  let n := (Fintype.card (Channel s) : ℝ)
  let d := G - fun i ↦ a * w i
  let q := downPull θ l w
  let e := downPull θ l d
  have card : (Fintype.card (Hidden s) : ℝ) = 4 * n := hidden_card s
  have width : Real.sqrt (Fintype.card (Hidden s)) = 2 * Real.sqrt n := by
    have four : Real.sqrt 4 = (2 : ℝ) := by
      rw [Real.sqrt_eq_iff_mul_self_eq_of_pos (by norm_num)]
      norm_num
    rw [card, Real.sqrt_mul (by norm_num), four]
  have scale := pow_le_pow_left₀ (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)) close 2
  change (Real.sqrt (Real.sqrt n) * rms d) ^ 2 ≤ 1 ^ 2 at scale
  rw [mul_pow, Real.sq_sqrt (Real.sqrt_nonneg _), one_pow] at scale
  have pe := (square_rms_bound e).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (Real.sqrt_nonneg _) (rms_pull θ l d cp op) 2) (Real.sqrt_nonneg _))
  have ee : rms (fun j ↦ (e j) ^ 2) ≤ 2 * C ^ 2 := by
    rw [width] at pe
    nlinarith only [pe, mul_le_mul_of_nonneg_left scale (sq_nonneg C)]
  have qq : rms (fun j ↦ (q j) ^ 2) ≤ Real.sqrt (1 + M) := by
    apply Real.sqrt_le_sqrt
    have point (j) : (q j ^ 2) ^ 2 ≤ 1 + q j ^ 8 := by nlinarith [sq_nonneg (q j ^ 4 - 1 / 2)]
    have sum := div_le_div_of_nonneg_right (Finset.sum_le_sum (s := Finset.univ) fun j _ ↦ point j)
      (Nat.cast_nonneg (Fintype.card (Hidden s)) : (0 : ℝ) ≤ _)
    simp only [Finset.sum_add_distrib, add_div, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
        mul_one,
      div_self (Nat.cast_ne_zero.mpr Fintype.card_ne_zero : (Fintype.card (Hidden s) : ℝ) ≠
          0)] at sum
    exact sum.trans (add_le_add le_rfl eighth)
  have split (j) : downPull θ l G j = a * q j + e j := by
    simp only [downPull, q, e, d, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib, mul_assoc,
        ← Finset.mul_sum]; ring
  let x := fun j ↦ a ^ 2 * q j ^ 2
  let y := fun j ↦ e j ^ 2
  have bound (j) : |(downPull θ l G j) ^ 2| ≤ 2 * |(x + y) j| := by
    simp only [Pi.add_apply]
    rw [abs_of_nonneg (sq_nonneg _),
        abs_of_nonneg (add_nonneg (mul_nonneg (sq_nonneg _) (sq_nonneg _)) (sq_nonneg _) : 0 ≤
            (x + y) j), split]
    change _ ≤ 2 * (a ^ 2 * q j ^ 2 + e j ^ 2)
    nlinarith [sq_nonneg (a * q j - e j)]
  have tri := (rms_dominate _ (x + y) (by norm_num : (0 : ℝ) ≤ 2) bound).trans
    (mul_le_mul_of_nonneg_left (rms_add x y) (by norm_num))
  have ex : rms x ≤ H ^ 2 * Real.sqrt (1 + M) := by
    rw [show rms x = |a ^ 2| * rms (fun j ↦ q j ^ 2) from rms_scale ..,
      abs_of_nonneg (sq_nonneg _)]
    apply mul_le_mul _ qq (Real.sqrt_nonneg _) (sq_nonneg _)
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) ha 2
  exact tri.trans (mul_le_mul_of_nonneg_left (add_le_add ex ee) (by norm_num))

/-- At any preselected MLP, the down projection tested against the final
loss gradient has bounded empirical fourth moment at arbitrary depth. -/
theorem gaussian_down_final_gradient_moment (r : Recipe) (v : ℝ≥0) (hv : 0 < v) :
    ∃ Q > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k)),
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | Q < rms (fun j ↦
          (downPull θ (l k)
              (fun i ↦ scaledBiasGrad r (sl k) (u k)
                  (.mlp (finalLayer s)) i θ) j) ^ 2)}) atTop (𝓝 0) := by
  let B := (r.baseWidth : ℝ)
  let H := B / Real.sqrt r.normEps
  let M := eighthCap ((v : ℝ) * B * (8 * v))
  let C := 8 * Real.sqrt ((v : ℝ) * B)
  let Q := 2 * (H ^ 2 * Real.sqrt (1 + M) + 2 * C ^ 2)
  have cp : 0 < C := by dsimp [C, B]; positivity
  refine ⟨Q, by dsimp [Q]; positivity, ?_⟩
  intro heads dims layers wide sl u l
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let N := fun k ↦ (Fintype.card (Channel (s k)) : ℝ)
  let μ := fun k ↦ standardLaw (s k) r v
  let G := fun k (θ : Weights (s k)) i ↦
    scaledBiasGrad r (sl k) (u k) (.mlp (finalLayer (s k))) i θ
  let E := fun k ↦ {θ | ¬ ∃ a : ℝ, |a| ≤ H ∧ Real.sqrt (Real.sqrt (N k)) *
      rms (G k θ - fun i ↦ a * classDifference θ i) ≤ 1}
  let O := fun k ↦ {θ : Weights (s k) | ∃ up b, C < ‖matrixOperator (mlpMatrix θ (l k) up b)‖}
  let Z := fun k ↦ {θ : Weights (s k) | eighthCap ((v : ℝ) * B * meanSquare (classDifference θ)) <
    average (fun j ↦ (downPull θ (l k) (classDifference θ) j) ^ 8)}
  have proxy : Tendsto (fun k ↦ (μ k).real (E k)) atTop (𝓝 0) :=
    squeeze_zero (fun _ ↦ measureReal_nonneg) (fun k ↦ final_readout_proxy_tail r v (sl k) (u k))
      (tendsto_const_nhds.div_atTop (Real.tendsto_sqrt_atTop.comp wide))
  have ops : Tendsto (fun k ↦ (μ k).real (O k)) atTop (𝓝 0) :=
    mlp_operator_exception_tendsto r v hv wide l
  have rows := FinalSignal.row_tail_tendsto r v hv wide
  have moments : Tendsto (fun k ↦ (μ k).real (Z k)) atTop (𝓝 0) :=
    squeeze_zero (fun _ ↦ measureReal_nonneg)
      (fun k ↦ mlp_down_contrast_eighth (h := heads k) (d := dims k) r v (l k))
      (eighth_bound_tendsto wide)
  have both := rareUnion (rareUnion (rareUnion proxy ops) (rows 0)) (rows 1)
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (rareUnion both moments)
  intro k
  refine measureReal_mono ?_ (measure_ne_top _ _)
  intro θ fail
  by_contra outside
  simp only [Set.mem_union, not_or] at outside
  obtain ⟨⟨⟨⟨e, ops⟩, row0⟩, row1⟩, moment⟩ := outside
  obtain ⟨a, ha, close⟩ := Classical.not_not.mp e
  have op (b) : ‖matrixOperator (mlpMatrix θ (l k) false b)‖ ≤ C := le_of_not_gt fun hit ↦
      ops ⟨false, b, hit⟩
  have nms := FinalSignal.classDifference_meanSquare θ (le_of_not_gt row0) (le_of_not_gt row1)
  have ze : average (fun j ↦ (downPull θ (l k) (classDifference θ) j) ^ 8) ≤
      eighthCap ((v : ℝ) * B * meanSquare (classDifference θ)) :=
    le_of_not_gt moment
  have nn := meanSquare_nonneg (classDifference θ)
  have cap :=
      ze.trans (eighthCap_mono (mul_nonneg (by dsimp [B]; positivity) nn)
        (mul_le_mul_of_nonneg_left nms (by dsimp [B]; positivity)))
  exact (not_lt_of_ge (pull_moment θ (l k) (classDifference θ) (G k θ) ha cp.le op cap close)) fail

end JaxHPLean.Transformer.BranchSignal
