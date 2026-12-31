/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Weights.WeightFeatureLearning
public import JaxHPLean.CompleteP.Signal.ReadoutProjection
public import JaxHPLean.CompleteP.Initialization.TransformerStability

/-! The second condition of the fixed-rate lower bound holds with probability
tending to one: `decoupled_law`. The decoupling statistic of one draw is bounded by
the covariance between the readout contrast and the branch output, and by the initial
margin. `gaussian_weight_lower_active` states the lower bound without that condition. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set GaussianMatrix
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

/-- Covariance pairs the centered first argument with the raw second argument. -/
theorem cov_eq_center_pairing {ι : Type*} [Fintype ι] [Nonempty ι] (w o : ι → ℝ) :
    LayerNorm.cov w o = average fun k ↦ LayerNorm.center w k * o k := by
  have np : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  have zero : ∑ k, LayerNorm.center w k = 0 := by
    have h := LayerNorm.center_mean w
    unfold average at h
    exact (div_eq_zero_iff.mp h).resolve_right np.ne'
  unfold LayerNorm.cov average
  congr 1
  have expand (k) : LayerNorm.center w k * LayerNorm.center o k =
      LayerNorm.center w k * o k - average o * LayerNorm.center w k := by
    simp only [LayerNorm.center]; ring
  rw [Finset.sum_congr rfl fun k _ ↦ expand k, Finset.sum_sub_distrib, ← Finset.mul_sum, zero,
      mul_zero, sub_zero]

/-- The decoupling statistic of the last MLP at an initialized draw. The
loss gradient at the branch output is a readout contrast plus a multiple of
the margin, both seen through the final LayerNorm. -/
theorem decoupling_bound (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (fixed : initialized θ = θ) :
    let o := rawBranch r (.mlp (finalLayer S)) θ sl (incoming r θ sl (fun _ : Fin 1 ↦ u)
        (.mlp (finalLayer S))) 0
    depthRatio r S * |∑ j, relu (unitY r θ sl u (finalLayer S) j) ^ 2 *
        unitK r θ sl u 0 (finalLayer S) j| ≤
      ((r.baseWidth : ℝ) * |LayerNorm.cov (classDifference θ) o| + |binaryMargin r θ sl u| *
          rms o) / Real.sqrt r.normEps := by
  intro o
  let l := finalLayer S
  let N := (Fintype.card (Channel S) : ℝ)
  let D := depthRatio r S
  let B := (r.baseWidth : ℝ)
  let b := unitB r θ sl u 0 l
  let y := unitY r θ sl u l
  let x := terminalInput r θ sl u
  let cd := classDifference θ
  let m := binaryMargin r θ sl u
  let Dn := Real.sqrt (LayerNorm.cov x x + r.normEps)
  let q := Real.exp (-m) / (1 + Real.exp (-m))
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have dp : 0 < D := depthRatio_pos r S
  have se : 0 < Real.sqrt r.normEps := Real.sqrt_pos.mpr r.normEps_pos
  have dn : Real.sqrt r.normEps ≤ Dn :=
    Real.sqrt_le_sqrt (by linarith [LayerNorm.cov_self_nonneg x])
  have dnp : 0 < Dn := se.trans_le dn
  have qp : 0 < q := by dsimp [q]; positivity
  have q1 : q ≤ 1 := (div_le_one (by positivity)).mpr (by linarith [Real.exp_pos (-m)])
  have ok (k) : o k = ∑ j, θ (.down l k j) * relu (y j) ^ 2 := by
    have zero : θ (.downBias l k) = 0 := (congrFun fixed (.downBias l k)).symm
    change θ (.downBias l k) + ∑ j, θ (.down l k j) * relu (y j) ^ 2 = _
    rw [zero, zero_add]
  have s1 : ∑ j, relu (y j) ^ 2 * unitK r θ sl u 0 l j = -(∑ k, b k * o k) := by
    simp only [unitK, downPull, ok, Finset.mul_sum, mul_neg, Finset.sum_neg_distrib]
    rw [Finset.sum_comm]
    congr 1
    exact Finset.sum_congr rfl fun k _ ↦ Finset.sum_congr rfl fun j _ ↦ by ring
  have grad (k) : D * b k = -(q / N) * (B * LayerNorm.center cd k / Dn - m * LayerNorm.center x k /
      Dn ^ 2) := by
    have fb := final_bias_gradient r θ sl u (fun i ↦ (congrFun fixed (.gain .final i)).symm)
      (fun i ↦ (congrFun fixed (.shift .final i)).symm) k
    change (-(D * N)) * b k =
        q * (B * LayerNorm.center cd k / Dn - m * LayerNorm.center x k / Dn ^ 2) at fb
    have : D * b k = -((-(D * N)) * b k) / N := by field_simp
    rw [this, fb]; ring
  have s2 : D * ∑ k, b k * o k =
      -q * (B * LayerNorm.cov cd o / Dn - m * LayerNorm.cov x o / Dn ^ 2) := by
    rw [cov_eq_center_pairing cd o, cov_eq_center_pairing x o]
    simp only [average]
    change _ = -q * (B * ((∑ k, LayerNorm.center cd k * o k) / N) / Dn - m *
        ((∑ k, LayerNorm.center x k * o k) / N) / Dn ^ 2)
    rw [Finset.mul_sum]
    have each (k) : D * (b k * o k) = -(q / N) * (B * (LayerNorm.center cd k * o k) / Dn - m *
        (LayerNorm.center x k * o k) / Dn ^ 2) := by
      rw [← mul_assoc, grad k]; ring
    rw [Finset.sum_congr rfl fun k _ ↦ each k, ← Finset.mul_sum, Finset.sum_sub_distrib,
      ← Finset.sum_div, ← Finset.sum_div, ← Finset.mul_sum, ← Finset.mul_sum]
    field_simp
  have covx : |LayerNorm.cov x o| ≤ Dn * rms o := by
    refine (LayerNorm.abs_cov_le x o).trans
      (mul_le_mul ?_ (LayerNorm.sqrt_cov_le o) (Real.sqrt_nonneg _) dnp.le)
    exact Real.sqrt_le_sqrt (by linarith [r.normEps_pos])
  have key : D * |∑ k, b k * o k| =
      q * |B * LayerNorm.cov cd o / Dn - m * LayerNorm.cov x o / Dn ^ 2| := by
    calc D * |∑ k, b k * o k| = |D * ∑ k, b k * o k| := by rw [abs_mul, abs_of_pos dp]
      _ = _ := by rw [s2, abs_mul, abs_neg, abs_of_pos qp]
  rw [s1, abs_neg]
  change D * |∑ k, b k * o k| ≤ (B * |LayerNorm.cov cd o| + |m| * rms o) / Real.sqrt r.normEps
  rw [key]
  have t1 : |B * LayerNorm.cov cd o / Dn| ≤ B * |LayerNorm.cov cd o| / Real.sqrt r.normEps := by
    rw [abs_div, abs_mul, abs_of_pos (by positivity : 0 < B), abs_of_pos dnp]
    exact div_le_div_of_nonneg_left (by positivity) se dn
  have t2 : |m * LayerNorm.cov x o / Dn ^ 2| ≤ |m| * rms o / Real.sqrt r.normEps := by
    rw [abs_div, abs_mul, abs_of_pos (by positivity : 0 < Dn ^ 2)]
    have rn : 0 ≤ rms o := Real.sqrt_nonneg _
    calc |m| * |LayerNorm.cov x o| / Dn ^ 2 ≤ |m| * (Dn * rms o) / Dn ^ 2 :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left covx (abs_nonneg m)) (by positivity)
      _ = |m| * rms o / Dn := by field_simp
      _ ≤ _ := div_le_div_of_nonneg_left (by positivity) se dn
  calc q * |B * LayerNorm.cov cd o / Dn - m * LayerNorm.cov x o / Dn ^ 2| ≤
        1 * (|B * LayerNorm.cov cd o / Dn| + |m * LayerNorm.cov x o / Dn ^ 2|) :=
          mul_le_mul q1 (abs_sub _ _) (abs_nonneg _) zero_le_one
    _ ≤ B * |LayerNorm.cov cd o| / Real.sqrt r.normEps + |m| * rms o / Real.sqrt r.normEps := by
      rw [one_mul]; exact add_le_add t1 t2
    _ = _ := by ring

/-- Raw output of the last MLP at the initial weights. -/
def finalRaw (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) : Channel S → ℝ :=
  rawBranch r (.mlp (finalLayer S)) θ sl (incoming r θ sl (fun _ : Fin 1 ↦ u)
      (.mlp (finalLayer S))) 0

/-- On a typical draw the raw output of the last MLP is bounded in RMS. -/
theorem finalRaw_rms (r : Recipe) (v : ℝ≥0) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S) {m : ℝ}
    (data : FinalData r v θ sl u m) :
    rms (finalRaw r θ sl u) ≤ 4 * (8 * Real.sqrt ((v : ℝ) * r.baseWidth)) *
        (1 + eighthCap ((v : ℝ) * r.baseWidth)) := by
  let l := finalLayer S
  let y := unitY r θ sl u l
  have eq : finalRaw r θ sl u = downImage θ l (fun j ↦ relu (y j) ^ 2) := by
    funext k
    have zero : θ (.downBias l k) = 0 := (congrFun data.fixed (.downBias l k)).symm
    change θ (.downBias l k) + ∑ j, θ (.down l k j) * relu (y j) ^ 2 = ∑ j, relu (y j) ^ 2 *
        θ (.down l k j)
    rw [zero, zero_add]; exact Finset.sum_congr rfl fun j _ ↦ mul_comm _ _
  have down := rms_down θ l (fun j ↦ relu (y j) ^ 2) (C := 8 * Real.sqrt ((v : ℝ) * r.baseWidth))
      (by positivity)
    (fun b ↦ data.op false b)
  have gate : rms (fun j ↦ relu (y j) ^ 2) ≤ rms (fun j ↦ y j ^ 2) := by
    apply Real.sqrt_le_sqrt
    unfold meanSquare average
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    refine Finset.sum_le_sum fun j _ ↦ ?_
    have r0 : 0 ≤ relu (y j) := le_max_right _ _
    have rle : relu (y j) ≤ |y j| := max_le (le_abs_self _) (abs_nonneg _)
    have : relu (y j) ^ 2 ≤ y j ^ 2 := by rw [← sq_abs (y j)]; exact pow_le_pow_left₀ r0 rle 2
    exact pow_le_pow_left₀ (sq_nonneg _) this 2
  have old : rms (fun j ↦ y j ^ 2) ≤ 1 + eighthCap ((v : ℝ) * r.baseWidth) :=
    rms_squared_of_eighth _ (eighthCap_nonneg _) data.moment
  rw [eq]
  exact down.trans (mul_le_mul_of_nonneg_left (gate.trans old) (by positivity))

private theorem finalRaw_measurable (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (k : Channel S) :
    Measurable fun θ : Weights S ↦ finalRaw r θ sl u k := by
  obtain ⟨my, -, -⟩ := stats_measurable r sl u 0 (finalLayer S)
  have eq : (fun θ : Weights S ↦ finalRaw r θ sl u k) = fun θ ↦ θ (.downBias (finalLayer S) k) +
      ∑ j, θ (.down (finalLayer S) k j) * relu (unitY r θ sl u (finalLayer S) j) ^ 2 := rfl
  rw [eq]; unfold relu; fun_prop

private theorem finalRaw_ignores (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (word : Token S) :
    Ignores (Set.range (Parameter.readout word)) (fun θ : Weights S ↦ finalRaw r θ sl u) := by
  intro θ ζ agree
  have inc : incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp (finalLayer S)) =
      incoming r ζ sl (fun _ : Fin 1 ↦ u) (.mlp (finalLayer S)) := by
    apply stream_congr
    · intro t i; exact agree _ (by simp)
    · intro g hg q hq; exact agree _ (by rintro ⟨i, rfl⟩; simp [owner] at hq)
  have pdb (k) : θ (.downBias (finalLayer S) k) = ζ (.downBias (finalLayer S) k) :=
      agree _ (by simp)
  have pd (k j) : θ (.down (finalLayer S) k j) = ζ (.down (finalLayer S) k j) := agree _ (by simp)
  have pu (j i) : θ (.up (finalLayer S) j i) = ζ (.up (finalLayer S) j i) := agree _ (by simp)
  have pub (j) : θ (.upBias (finalLayer S) j) = ζ (.upBias (finalLayer S) j) := agree _ (by simp)
  have pg (i) : θ (.gain (.mlp (finalLayer S)) i) = ζ (.gain (.mlp (finalLayer S)) i) :=
      agree _ (by simp)
  have ps (i) : θ (.shift (.mlp (finalLayer S)) i) = ζ (.shift (.mlp (finalLayer S)) i) :=
      agree _ (by simp)
  funext k
  show finalRaw r θ sl u k = finalRaw r ζ sl u k
  unfold finalRaw
  rw [inc]
  simp only [rawBranch, mlp, affine, normalize, pdb, pd, pu, pub, pg, ps]

/-- The readout contrast is independent of the backbone. Its covariance with
the raw output of the last MLP is of order `1/√N` while that output is bounded. -/
theorem contrast_cov_tail (r : Recipe) (v : ℝ≥0) (sl : Fin h → ℝ) (u : Token S) {A δ : ℝ}
    (hδ : 0 < δ) :
    (standardLaw S r v).real {θ | rms (finalRaw r θ sl u) ≤ A ∧
      δ < |LayerNorm.cov (classDifference θ) (finalRaw r θ sl u)|} ≤
      8 * v * A ^ 2 / ((Fintype.card (Channel S) : ℝ) * δ ^ 2) := by
  classical
  let μ := standardLaw S r v
  let N := (Fintype.card (Channel S) : ℝ)
  have np : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  let o := fun θ : Weights S ↦ finalRaw r θ sl u
  let y := fun (θ : Weights S) (k : Channel S) ↦ if rms (o θ) ≤
      A then LayerNorm.center (o θ) k else 0
  have mo (k) : Measurable fun θ ↦ o θ k := finalRaw_measurable r sl u k
  have mr : Measurable fun θ ↦ rms (o θ) := by unfold rms meanSquare average; fun_prop
  have my : Measurable y := by
    apply Measurable.of_eval; intro k
    exact Measurable.ite (measurableSet_le mr measurable_const)
      (by unfold LayerNorm.center average; fun_prop) measurable_const
  have msy (θ) : meanSquare (y θ) ≤ A ^ 2 := by
    by_cases ok : rms (o θ) ≤ A
    · have eq : y θ = LayerNorm.center (o θ) := by funext k; simp [y, ok]
      rw [eq]
      have c : meanSquare (LayerNorm.center (o θ)) = LayerNorm.cov (o θ) (o θ) := by
        simp only [meanSquare, LayerNorm.cov, sq]
      rw [c, LayerNorm.cov_self_eq]
      have h1 : meanSquare (o θ) ≤ A ^ 2 := by
        rw [← rms_sq]; exact pow_le_pow_left₀ (Real.sqrt_nonneg _) ok 2
      linarith [sq_nonneg (average (o θ))]
    · have eq : y θ = fun _ ↦ 0 := by funext k; simp [y, ok]
      rw [eq]; simp [meanSquare, average]; positivity
  have meanSquareInt : Integrable (fun θ ↦ meanSquare (y θ)) μ := by
    have hk (k : Channel S) : Measurable fun θ ↦ y θ k := (measurable_pi_apply k).comp my
    have mms : Measurable fun θ ↦ meanSquare (y θ) := by
      simp only [meanSquare, average]; fun_prop
    refine Integrable.of_bound mms.aestronglyMeasurable (A ^ 2) (.of_forall fun θ ↦ ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by unfold meanSquare average; positivity)]; exact msy θ
  have tail (word : Token S) :
      μ.real {θ | (N * δ / 2) ^ 2 ≤ (∑ k, y θ k * θ (.readout word k)) ^ 2} ≤
          4 * v * A ^ 2 / (N * δ ^ 2) := by
    have fresh : Ignores (Set.range (Parameter.readout word)) y := by
      intro θ ζ agree
      have same : o θ = o ζ := finalRaw_ignores r sl u word θ ζ agree
      funext k; simp only [y, same]
    have proj := readout_projection r v word y my fresh meanSquareInt
    have markov := mul_meas_ge_le_integral_of_nonneg (μ := μ)
      (f := fun θ ↦ (∑ k, y θ k * θ (.readout word k)) ^ 2)
          (.of_forall fun _ ↦ sq_nonneg _) proj.1 ((N * δ / 2) ^ 2)
    rw [proj.2] at markov
    have int : (∫ θ, meanSquare (y θ) ∂μ) ≤ A ^ 2 := by
      calc (∫ θ, meanSquare (y θ) ∂μ) ≤ ∫ _, A ^ 2 ∂μ :=
          integral_mono meanSquareInt (integrable_const _) msy
        _ = A ^ 2 := by simp
    have pos : 0 < (N * δ / 2) ^ 2 := by positivity
    rw [le_div_iff₀ (by positivity)]
    have vn : 0 ≤ (v : ℝ) := v.coe_nonneg
    nlinarith [mul_le_mul_of_nonneg_left int (mul_nonneg vn np.le), markov,
        measureReal_nonneg (μ := μ)
      (s := {θ | (N * δ / 2) ^ 2 ≤ (∑ k, y θ k * θ (.readout word k)) ^ 2})]
  have sub : {θ | rms (o θ) ≤ A ∧ δ < |LayerNorm.cov (classDifference θ) (o θ)|} ⊆
      {θ | (N * δ / 2) ^ 2 ≤ (∑ k, y θ k * θ (.readout 0 k)) ^ 2} ∪ {θ | (N * δ / 2) ^ 2 ≤
          (∑ k, y θ k * θ (.readout 1 k)) ^ 2} := by
    rintro θ ⟨ok, big⟩
    have eq : y θ = LayerNorm.center (o θ) := by funext k; simp [y, ok]
    have sym : LayerNorm.cov (classDifference θ) (o θ) =
        LayerNorm.cov (o θ) (classDifference θ) := by
      simp only [LayerNorm.cov, mul_comm]
    have split : N * LayerNorm.cov (classDifference θ) (o θ) =
        (∑ k, y θ k * θ (.readout 0 k)) - ∑ k, y θ k * θ (.readout 1 k) := by
      rw [sym, cov_eq_center_pairing, eq, ← Finset.sum_sub_distrib]
      simp only [average, classDifference, mul_sub]
      change N * ((∑ k, (LayerNorm.center (o θ) k * θ (.readout 0 k) - LayerNorm.center (o θ) k *
          θ (.readout 1 k))) / N) = _
      field_simp
    by_contra out
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at out
    obtain ⟨a0, a1⟩ := out
    have h0 := abs_lt_of_sq_lt_sq a0 (by positivity)
    have h1 := abs_lt_of_sq_lt_sq a1 (by positivity)
    have : N * |LayerNorm.cov (classDifference θ) (o θ)| < N * δ := by
      rw [← abs_of_pos np, ← abs_mul, split, abs_of_pos np]
      exact (abs_sub _ _).trans_lt (by linarith)
    exact absurd (lt_of_mul_lt_mul_left this np.le) (not_lt.mpr big.le)
  calc μ.real {θ | rms (o θ) ≤ A ∧ δ < |LayerNorm.cov (classDifference θ) (o θ)|} ≤
      μ.real (_ ∪ _) := measureReal_mono sub
    _ ≤ 4 * v * A ^ 2 / (N * δ ^ 2) + 4 * v * A ^ 2 / (N * δ ^ 2) :=
        (measureReal_union_le _ _).trans (add_le_add (tail 0) (tail 1))
    _ = _ := by ring

/-- The loss gradient at the output of the last MLP decouples from that
output: for every fixed `δ > 0` the condition `Decoupled δ` holds with
probability tending to one. The readout rows are independent of the backbone
and the initial margin is small. -/
theorem decoupled_law (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {δ : ℝ} (hδ : 0 < δ)
    (heads dims layers : ℕ → ℕ+)
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
        ℝ)) atTop atTop)
    (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop)
    (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) :
    Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
      {θ | ¬Decoupled r θ (sl k) (u k) δ}) atTop (𝓝 0) := by
  obtain ⟨m₀, -, dataLaw⟩ := final_data_law r v hv
  let B := (r.baseWidth : ℝ)
  let A := 4 * (8 * Real.sqrt ((v : ℝ) * B)) * (1 + eighthCap ((v : ℝ) * B))
  let se := Real.sqrt r.normEps
  have sep : 0 < se := Real.sqrt_pos.mpr r.normEps_pos
  have bp : 0 < B := by positivity
  have An : 0 ≤ A := by have := eighthCap_nonneg ((v : ℝ) * B); positivity
  let δ₁ := δ * se / (2 * B)
  let δ₂ := δ * se / (4 * (A + 1))
  have d1 : 0 < δ₁ := by positivity
  have d2 : 0 < δ₂ := by positivity
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (s k) r v
  let N := fun k ↦ (Fintype.card (Channel (s k)) : ℝ)
  let bad := fun k ↦ {θ : Weights (s k) | ¬ FinalData r v θ (sl k) (u k) m₀}
  let cv := fun k ↦ {θ : Weights (s k) | rms (finalRaw r θ (sl k) (u k)) ≤ A ∧
    δ₁ < |LayerNorm.cov (classDifference θ) (finalRaw r θ (sl k) (u k))|}
  let lg := fun k ↦ initializationFailure (s := s k) r v δ₂ (sl k) (fun _ : Fin 1 ↦ u k)
  have limBad := dataLaw heads dims layers wide deep sl u
  have limCv : Tendsto (fun k ↦ 8 * (v : ℝ) * A ^ 2 / (N k * δ₁ ^ 2)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (wide.atTop_mul_const (by positivity))
  have limLg := full_initialization_limit (T := 1) s 2 (fun _ ↦ rfl)
      wide deep r v hv δ₂ d2 sl (fun k _ ↦ u k)
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _
    (by simpa only [add_zero] using (limBad.add limCv).add limLg)
  intro k
  refine (measureReal_mono (h₂ := measure_ne_top _ _) (s₂ := bad k ∪ cv k ∪ lg k) ?_).trans
    ((measureReal_union_le _ _).trans (add_le_add ((measureReal_union_le _ _).trans
      (add_le_add le_rfl (contrast_cov_tail r v (sl k) (u k) d1))) le_rfl))
  intro θ fail
  by_contra out
  simp only [Set.mem_union, not_or] at out
  obtain ⟨⟨nb, nc⟩, nl⟩ := out
  have data : FinalData r v θ (sl k) (u k) m₀ := not_not.mp nb
  have ro := finalRaw_rms r v θ (sl k) (u k) data
  have covs : |LayerNorm.cov (classDifference θ) (finalRaw r θ (sl k) (u k))| ≤ δ₁ :=
    le_of_not_gt fun hit ↦ nc ⟨ro, hit⟩
  have logit (j : Fin 2) : |logits r θ (sl k) (fun _ : Fin 1 ↦ u k) 0 j| < δ₂ := by
    by_contra big
    exact nl (Or.inr (Set.mem_iUnion.mpr ⟨(0, j), le_of_not_gt big⟩))
  have margin : |binaryMargin r θ (sl k) (u k)| ≤ 2 * δ₂ := by
    have e : binaryMargin r θ (sl k) (u k) = logits r θ (sl k) (fun _ : Fin 1 ↦ u k) 0 0 -
        logits r θ (sl k) (fun _ : Fin 1 ↦ u k) 0 1 := rfl
    rw [e]; exact (abs_sub _ _).trans ((add_le_add (logit 0).le (logit 1).le).trans_eq (by ring))
  have bound := decoupling_bound r θ (sl k) (u k) data.fixed
  apply fail
  refine bound.trans ?_
  change (B * |LayerNorm.cov (classDifference θ) (finalRaw r θ (sl k) (u k))| +
    |binaryMargin r θ (sl k) (u k)| * rms (finalRaw r θ (sl k) (u k))) / se ≤ δ
  rw [div_le_iff₀ sep]
  have t1 : B * |LayerNorm.cov (classDifference θ) (finalRaw r θ (sl k) (u k))| ≤ B * δ₁ :=
    mul_le_mul_of_nonneg_left covs bp.le
  have t2 : |binaryMargin r θ (sl k) (u k)| * rms (finalRaw r θ (sl k) (u k)) ≤ 2 * δ₂ * A :=
    mul_le_mul margin ro (Real.sqrt_nonneg _) (by positivity)
  have e1 : B * δ₁ = δ * se / 2 := by simp only [δ₁]; field_simp
  have e2 : 2 * δ₂ * A ≤ δ * se / 2 := by
    simp only [δ₂]
    rw [show 2 * (δ * se / (4 * (A + 1))) * A = δ * se / 2 * (A / (A + 1)) by field_simp; ring]
    exact mul_le_of_le_one_right (by positivity) ((div_le_one (by positivity)).mpr (by linarith))
  linarith

/-- The lower bound with the decoupling condition discharged. Only the
activity of the hidden units remains as a condition on the draw. -/
theorem gaussian_weight_lower_active (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {ε finalε : ℝ}
    (he : 0 < ε) (hf : 0 < finalε) :
    ∃ m₀ > (0 : ℝ), ∃ U₀ > (0 : ℝ), ∃ K : ℝ, ∀ {c₄ η β₁ β₂ : ℝ}, 0 < c₄ → 0 < η → η ≤ 1 → β₁ < 1 →
        β₂ < 1 →
      ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2),
      let cm := lbMean r v ε m₀ c₄ (eighthCap ((v : ℝ) * r.baseWidth))
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | HiddenActive r θ (sl k) (u k) c₄ ∧
          (rms (remainder (weightStepBranch r θ (sl k) (u k) η ε finalε β₁ β₂)) < cm * η ^ 3 /
              (4 * Real.sqrt U₀) ∨
            K * η < rms (tangent (weightStepBranch r θ (sl k) (u k) η ε finalε β₁ β₂)))})
        atTop (𝓝 0) := by
  obtain ⟨m₀, hm₀, U₀, hU, K, main⟩ := gaussian_weight_step_lower r v hv he hf
  refine ⟨m₀, hm₀, U₀, hU, K, ?_⟩
  intro c₄ η β₁ β₂ hc hr small h₁ h₂ heads dims layers wide deep sl u cm
  let E8 := eighthCap ((v : ℝ) * r.baseWidth)
  have vp : (0 : ℝ) < v := hv
  have δp : 0 < cm * c₄ * η / (8 * lbLip r ε U₀ E8) := by
    have := lbMean_pos r (E8 := E8) vp he hm₀ hc
    have := lbLip_pos r (U₀ := U₀) he (eighthCap_nonneg ((v : ℝ) * r.baseWidth))
    positivity
  have l1 := main hc hr small h₁ h₂ heads dims layers wide deep sl u
  have l2 := decoupled_law r v hv δp heads dims layers wide deep sl u
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (by simpa only [add_zero] using l1.add l2)
  intro k
  refine (measureReal_mono (h₂ := measure_ne_top _ _) ?_).trans (measureReal_union_le _ _)
  rintro θ ⟨active, fail⟩
  by_cases dec : Decoupled r θ (sl k) (u k) (cm * c₄ * η / (8 * lbLip r ε U₀ E8))
  · exact Or.inl ⟨active, dec, fail⟩
  · exact Or.inr dec

end JaxHPLean.Transformer.BranchSignal
