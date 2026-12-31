/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.Foundations.Events
public import JaxHPLean.CompleteP.Probability.ReadoutFrequency
public import JaxHPLean.CompleteP.Initialization.TransformerStability

/-! Quantitative training signal for a single labeled token in the final MLP.
The same Gaussian initialization supplies the backbone and the head. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.FinalSignal
open MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- If each binary readout row has mean square at most `2v`, their contrast has at most `8v`. -/
theorem classDifference_meanSquare (θ : Weights S) {v : ℝ}
    (h₀ : meanSquare (fun i ↦ θ (.readout 0 i)) ≤ 2 * v)
    (h₁ : meanSquare (fun i ↦ θ (.readout 1 i)) ≤ 2 * v) :
    meanSquare (classDifference θ) ≤ 8 * v := by
  have cmp := (square_comparison (classDifference θ) (fun i ↦ θ (.readout 0 i))).1
  simp only [classDifference, sub_sub_cancel_left, meanSquare, neg_sq] at cmp
  change meanSquare (classDifference θ) ≤ 2 * meanSquare (fun i ↦ θ (.readout 0 i)) +
    2 * meanSquare (fun i ↦ θ (.readout 1 i)) at cmp
  linarith only [cmp, h₀, h₁]

/-- The depth and width factors removed here are exactly those in the raw
Adam epsilon of an MLP output bias. -/
def scaledGrad (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) (i : Channel S) :=
  depthRatio r S * Fintype.card (Channel S) *
    |gradient (fun z ↦ loss (B := 1) (T := 1) r z sl (fun _ _ ↦ u) (fun _ _ ↦ 0)) θ
      (.downBias (finalLayer S) i)|

/-- Fraction of channels with enough loss gradient to move their bias. -/
def fraction (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) (a : ℝ) :=
  frequency (scaledGrad r θ sl u) (Ici a)

/-- A deterministic lower bound for one output-bias gradient of the last MLP. Suppose the final
LayerNorm's denominator `√(Var x + ε)` is at most `R`, the initial margin is small, the centered
readout contrast `classDifference θ` has size at least one at channel `i`, and the centered
terminal input has size at most `K` there. Then `scaledGrad` at `i` is at least
`N₀ / (2R (1 + e))`: the readout term dominates the margin term, and the softmax weight is at
least `1 / (1 + e)`. -/
private theorem channel_bound (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (fixed : initialized θ = θ) {K R : ℝ} (hk : 0 < K) (hr : 0 < R)
    (norm : Real.sqrt (LayerNorm.cov (terminalInput r θ sl u) (terminalInput r θ sl u) +
        r.normEps) ≤ R)
    (small : |binaryMargin r θ sl u| ≤ min 1 (r.baseWidth * r.normEps / (2 * R * K)))
    (i : Channel S) (contrast : 1 ≤ |LayerNorm.center (classDifference θ) i|)
    (hidden : |LayerNorm.center (terminalInput r θ sl u) i| ≤ K) :
    r.baseWidth / (2 * R * (1 + Real.exp 1)) ≤ scaledGrad r θ sl u i := by
  let x := terminalInput r θ sl u
  let w := classDifference θ
  let D := Real.sqrt (LayerNorm.cov x x + r.normEps)
  let B := (r.baseWidth : ℝ)
  let m := binaryMargin r θ sl u
  let q := Real.exp (-m) / (1 + Real.exp (-m))
  have dp : 0 < D :=
      Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (LayerNorm.cov_self_nonneg _) r.normEps_pos)
  have bp : 0 < B := by dsimp [B]; positivity
  have dsq : r.normEps ≤ D ^ 2 := by
    rw [show D ^ 2 = LayerNorm.cov x x + r.normEps from
      Real.sq_sqrt (by linarith [LayerNorm.cov_self_nonneg x, r.normEps_pos])]
    linarith [LayerNorm.cov_self_nonneg x]
  have signal : B / R ≤ |B * LayerNorm.center w i / D| := by
    rw [abs_div, abs_mul, abs_of_pos bp, abs_of_pos dp]
    exact (div_le_div_of_nonneg_left bp.le dp norm).trans (div_le_div_of_nonneg_right
      (by nlinarith [mul_le_mul_of_nonneg_left contrast bp.le]) dp.le)
  have noise : |m * LayerNorm.center x i / D ^ 2| ≤ B / (2 * R) := by
    rw [abs_div, abs_mul, abs_of_nonneg (sq_nonneg D), div_le_iff₀ (sq_pos_of_pos dp)]
    have hm : |m| ≤ B * r.normEps / (2 * R * K) := small.trans (min_le_right ..)
    have bound := mul_le_mul hm hidden (abs_nonneg _) ((abs_nonneg m).trans hm)
    refine bound.trans ?_
    calc
      B * r.normEps / (2 * R * K) * K = B / (2 * R) * r.normEps := by field_simp
      _ ≤ _ := mul_le_mul_of_nonneg_left dsq (by positivity)
  have gap : B / (2 * R) ≤ |B * LayerNorm.center w i / D - m * LayerNorm.center x i / D ^ 2| := by
    linarith only [signal, noise, show 2 * (B / (2 * R)) = B / R by ring,
      abs_sub_abs_le_abs_sub (B * LayerNorm.center w i / D) (m * LayerNorm.center x i / D ^ 2)]
  have soft : 1 / (1 + Real.exp 1) ≤ q := by
    have eq : q = 1 / (1 + Real.exp m) :=
        by dsimp [q]; rw [Real.exp_neg]; field_simp [Real.exp_ne_zero]; ring
    rw [eq]
    exact one_div_le_one_div_of_le (by positivity)
      (by gcongr; exact (le_abs_self m).trans (small.trans (min_le_left ..)))
  have grad := congrArg abs (final_bias_gradient r θ sl u
    (fun k ↦ (congrFun fixed (.gain .final k)).symm)
        (fun k ↦ (congrFun fixed (.shift .final k)).symm) i)
  have depth : 0 < depthRatio r S := depthRatio_pos r S
  simp only [abs_mul, abs_neg, abs_of_pos depth,
      abs_of_nonneg (Nat.cast_nonneg (α := ℝ) (Fintype.card (Channel S)))] at grad
  change scaledGrad r θ sl u i = |q| * |B * LayerNorm.center w i / D - m * LayerNorm.center x i /
      D ^ 2| at grad
  rw [grad, abs_of_nonneg (by dsimp [q]; positivity)]
  convert mul_le_mul soft gap (by positivity) (by dsimp [q]; positivity) using 1
  dsimp only [B]
  field_simp

/-- Two tails on opposite sides of the origin force a fixed fraction of the
coordinates to differ from the empirical mean by at least one. -/
theorem centered_spread {ι : Type*} [Fintype ι] [Nonempty ι] (w : ι → ℝ) {p : ℝ}
    (low : p ≤ frequency w (Iio (-1))) (high : p ≤ frequency w (Ioi 1)) :
    p * (Fintype.card ι : ℝ) ≤ (Finset.univ.filter (fun i ↦ 1 ≤ |LayerNorm.center w i|)).card := by
  classical
  let spread := Finset.univ.filter (fun i ↦ 1 ≤ |LayerNorm.center w i|)
  have hn : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  by_cases mean : 0 ≤ average w
  · have sub : Finset.univ.filter (fun i ↦ w i ∈ Iio (-1)) ⊆ spread := by
      intro i hi
      have := (Finset.mem_filter.mp hi).2
      apply Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      refine ((le_abs_self (-(LayerNorm.center w i))).trans' ?_).trans_eq (abs_neg _)
      unfold LayerNorm.center
      change w i < -1 at this
      linarith
    exact ((le_div_iff₀ hn).mp low).trans (Nat.cast_le.mpr (Finset.card_le_card sub))
  · have sub : Finset.univ.filter (fun i ↦ w i ∈ Ioi 1) ⊆ spread := by
      intro i hi
      have := (Finset.mem_filter.mp hi).2
      apply Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
      exact (le_abs_self _).trans' (by unfold LayerNorm.center; change 1 < w i at this; linarith)
    exact ((le_div_iff₀ hn).mp high).trans (Nat.cast_le.mpr (Finset.card_le_card sub))

/-- A finite deterministic certificate. A two-sided spread in the readout,
a bounded residual variance, and a small initial margin force a positive
fraction of sufficiently large output-bias gradients. -/
theorem fraction_of_spread (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (fixed : initialized θ = θ) {p K R : ℝ} (hk : 0 < K) (hr : 0 < R)
    (low : p ≤ frequency (classDifference θ) (Iio (-1)))
    (high : p ≤ frequency (classDifference θ) (Ioi 1))
    (var : LayerNorm.cov (terminalInput r θ sl u) (terminalInput r θ sl u) ≤ p * K ^ 2 / 2)
    (norm : Real.sqrt (LayerNorm.cov (terminalInput r θ sl u) (terminalInput r θ sl u) +
        r.normEps) ≤ R)
    (small : |binaryMargin r θ sl u| ≤ min 1 (r.baseWidth * r.normEps / (2 * R * K))) :
    p / 2 ≤ fraction r θ sl u (r.baseWidth / (2 * R * (1 + Real.exp 1))) := by
  classical
  let x := terminalInput r θ sl u
  let w := classDifference θ
  let N := (Fintype.card (Channel S) : ℝ)
  have hn : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  let a := (r.baseWidth : ℝ) / (2 * R * (1 + Real.exp 1))
  let spread := Finset.univ.filter (fun i ↦ 1 ≤ |LayerNorm.center w i|)
  let large := Finset.univ.filter (fun i ↦ K < |LayerNorm.center x i|)
  let moved := Finset.univ.filter (fun i ↦ a ≤ scaledGrad r θ sl u i)
  have many : p * N ≤ spread.card := centered_spread w low high
  have few : (large.card : ℝ) * K ^ 2 ≤ N * LayerNorm.cov x x := by
    have lo := Finset.sum_le_sum (s := large) (fun i hi ↦
      (sq_le_sq₀ hk.le (abs_nonneg _)).mpr ((Finset.mem_filter.mp hi).2.le))
    have hi := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ large)
        (fun i _ _ ↦ sq_nonneg (LayerNorm.center x i))
    simp only [Finset.sum_const, nsmul_eq_mul, sq_abs] at lo
    have eq : N * LayerNorm.cov x x = ∑ i, LayerNorm.center x i ^ 2 := by
      simp only [LayerNorm.cov, average, ← sq]; change N * (_ / N) = _; field_simp
    rw [eq]
    exact lo.trans hi
  have sub : spread ⊆ moved ∪ large := by
    intro i hi
    by_cases big : K < |LayerNorm.center x i|
    · exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _, big⟩)
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _,
        channel_bound r θ sl u fixed hk hr norm small i (Finset.mem_filter.mp hi).2
          (le_of_not_gt big)⟩)
  have both := (Finset.card_le_card sub).trans (Finset.card_union_le moved large)
  have bound := few.trans (mul_le_mul_of_nonneg_left var hn.le)
  have atMost : (large.card : ℝ) ≤ N * p / 2 := le_of_mul_le_mul_right
    (by linarith : (large.card : ℝ) * K ^ 2 ≤ (N * p / 2) * K ^ 2) (sq_pos_of_pos hk)
  change p / 2 ≤ (moved.card : ℝ) / N
  rw [le_div_iff₀ hn]
  have cast : (spread.card : ℝ) ≤ moved.card + large.card := by exact_mod_cast both
  linarith

theorem terminalInput_eq (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) :
    terminalInput r θ sl u = streamAt r θ sl (fun _ : Fin 1 ↦ u)
        (layerGroups (List.finRange (L : ℕ))) 0 := by
  unfold terminalInput streamAt
  rw [fold_blocks]

theorem terminal_control (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) (v δ : ℝ)
    (good : θ ∉ initializationFailure r v δ sl (fun _ : Fin 1 ↦ u)) :
    LayerNorm.cov (terminalInput r θ sl u) (terminalInput r θ sl u) ≤ 13 * v / 4 ∧
      |binaryMargin r θ sl u| ≤ 2 * δ := by
  let G := layerGroups (s := S) (List.finRange (L : ℕ))
  have hidden : ¬ 13 * v / 4 <
      meanSquare (streamAt r θ sl (fun _ : Fin 1 ↦ u) (G.take G.length) 0) := by
    intro bad
    exact good (Or.inl (mem_iUnion.mpr ⟨0, G.length, Or.inr bad⟩))
  have score (i : Token S) : |logits r θ sl (fun _ : Fin 1 ↦ u) 0 i| < δ :=
    lt_of_not_ge fun bad ↦ good (Or.inr (mem_iUnion.mpr ⟨(0, i), bad⟩))
  constructor
  · rw [LayerNorm.cov_self_eq, terminalInput_eq]
    simpa only [List.take_length] using (sub_le_self _ (sq_nonneg _)).trans (le_of_not_gt hidden)
  · unfold binaryMargin
    exact (abs_sub _ _).trans (by linarith [score 0, score 1])

theorem contrast_tail_pos {v : ℝ≥0} (hv : 0 < v) (A : Set ℝ) (ho : IsOpen A) (hn : A.Nonempty) :
    0 < (contrastLaw v).real A := by
  have abscont := gaussianReal_absolutelyContinuous' 0 (show (2 * v : ℝ≥0) ≠ 0 by positivity)
  exact ENNReal.toReal_pos (fun null ↦ (ho.measure_pos volume hn).ne' (abscont null))
      (measure_ne_top _ _)

open Filter in
/-- A fixed positive fraction of the actual final-MLP bias gradients reach
a fixed positive multiple of 1/(width × depth ratio), with probability tending
to one along any joint width/depth path. The thresholds are independent of shape. -/
theorem gaussian_gradient_scale (r : Recipe) (v : ℝ≥0) (hv : 0 < v) :
    ∃ p > (0 : ℝ), ∃ a > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | fraction r θ (sl k) (u k) a < p}) atTop (𝓝 0) := by
  let A := Iio (-1 : ℝ)
  let B := Ioi (1 : ℝ)
  let P := (contrastLaw v).real
  have pa : 0 < P A := contrast_tail_pos hv _ isOpen_Iio nonempty_Iio
  have pb : 0 < P B := contrast_tail_pos hv _ isOpen_Ioi nonempty_Ioi
  let p := min (P A) (P B) / 2
  let H := 13 * (v : ℝ) / 4
  let K := Real.sqrt (2 * H / p)
  let R := Real.sqrt (H + r.normEps)
  have hp : 0 < p := div_pos (lt_min pa pb) (by norm_num)
  have hh : 0 < H := by dsimp [H]; positivity
  have hk : 0 < K := Real.sqrt_pos.mpr (by positivity)
  have hr : 0 < R := Real.sqrt_pos.mpr (add_pos hh r.normEps_pos)
  let δ := min 1 ((r.baseWidth : ℝ) * r.normEps / (2 * R * K)) / 2
  have hδ : 0 < δ := by
    have ratio : 0 < (r.baseWidth : ℝ) * r.normEps / (2 * R * K) :=
      div_pos (mul_pos (by positivity) r.normEps_pos) (by positivity)
    exact div_pos (lt_min one_pos ratio) (by norm_num)
  let a := (r.baseWidth : ℝ) / (2 * R * (1 + Real.exp 1))
  refine ⟨p / 2, by positivity, a, by dsimp [a]; positivity, ?_⟩
  intro heads dims layers wide deep sl u
  let shape := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (shape k) r v
  let rare := fun (C : Set ℝ) k ↦
      {θ : Weights (shape k) | frequency (classDifference θ) C < P C / 2}
  have limit := full_initialization_limit (T := 1) shape 2 (fun _ ↦ rfl)
      wide deep r v hv δ hδ sl (fun k _ ↦ u k)
  have tail (C : Set ℝ) (hC : MeasurableSet C) (pos : 0 < P C) :
      Tendsto (fun k ↦ (μ k).real (rare C k)) atTop (𝓝 0) :=
    squeeze_zero (fun _ ↦ measureReal_nonneg) (fun k ↦ frequency_lower_tail r v C hC pos)
      (tendsto_const_nhds.div_atTop wide)
  have total := rareUnion (rareUnion limit (tail A measurableSet_Iio pa))
    (tail B measurableSet_Ioi pb)
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ total
  intro k
  refine ENNReal.toReal_mono (measure_ne_top (μ k) _) (measure_mono_ae ?_)
  filter_upwards [initialized_ae (shape k) r v] with θ fixed
  intro fail
  by_contra outside
  have h := terminal_control r θ (sl k) (u k) v δ (fun mem ↦ outside (Or.inl (Or.inl mem)))
  have low : P A / 2 ≤ frequency (classDifference θ) A := le_of_not_gt fun mem ↦
      outside (Or.inl (Or.inr mem))
  have high : P B / 2 ≤ frequency (classDifference θ) B := le_of_not_gt fun mem ↦
      outside (Or.inr mem)
  have ksq : K ^ 2 = 2 * H / p := Real.sq_sqrt (by positivity)
  have eq : p * K ^ 2 / 2 = H := by rw [ksq]; field_simp
  have ok := fraction_of_spread r θ (sl k) (u k) fixed hk hr
    (low.trans' (div_le_div_of_nonneg_right (min_le_left ..) (by norm_num)) : p ≤ _)
    (high.trans' (div_le_div_of_nonneg_right (min_le_right ..) (by norm_num)) : p ≤ _)
    (eq ▸ h.1) (Real.sqrt_le_sqrt (add_le_add h.1 (le_refl r.normEps)))
    (h.2.trans (by dsimp [δ]; linarith))
  exact (not_lt_of_ge ok) fail

end JaxHPLean.Transformer.FinalSignal
