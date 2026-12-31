/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.InteriorTraining

/-! The backpropagated bias gradient at a selected layer is close in RMS to
a bounded vector. This prevents a few unusually large readout coordinates
from explaining the whole signed local training signal. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

private def fourth (θ : Weights S) := average (fun i ↦ classDifference θ i ^ 4)

private theorem fourth_tail (r : Recipe) (v : ℝ≥0) :
    (standardLaw S r v).real {θ | 3 * ((2 * v : ℝ≥0) : ℝ) ^ 2 + 1 < fourth θ} ≤
      variance (fun z : ℝ ↦ z ^ 4) (contrastLaw v) / Fintype.card (Channel S) := by
  let f := fun z : ℝ ↦ z ^ 4
  have mf : MemLp f 2 (contrastLaw v) := by
    apply (memLp_two_iff_integrable_sq (by dsimp [f]; fun_prop)).2
    simpa only [f, Real.norm_eq_abs, abs_pow, ← pow_mul,
        show 4 * 2 = 8 by decide, Even.pow_abs (by decide : Even 8)] using!
      (memLp_id_gaussianReal (μ := 0) (v := 2 * v) 8).integrable_norm_pow' (p := 8)
  let m := 3 * ((2 * v : ℝ≥0) : ℝ) ^ 2
  have mom := contrast_observable_mse (h := h) (d := d) (L := L) r v f (by dsimp [f]; fun_prop) mf
  dsimp only at mom
  rw [show (∫ z, f z ∂contrastLaw v) = m from gaussian_fourth_moment (2 * v)] at mom
  let μ := standardLaw S r v
  have tail := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := fun θ ↦ (fourth θ - m) ^ 2)
    (.of_forall fun _ ↦ sq_nonneg _) mom.1 1
  change HasMean μ (fun θ ↦ (fourth θ - m) ^ 2) _ at mom
  rw [one_mul, mom.2] at tail
  exact (measureReal_mono (μ := μ) (s₂ := {θ | 1 ≤ (fourth θ - m) ^ 2}) (fun θ big ↦ by
    change m + 1 < fourth θ at big
    change 1 ≤ (fourth θ - m) ^ 2
    nlinarith [sq_nonneg (fourth θ - m - 1)]) (measure_ne_top _ _)).trans tail

private def cut (K z : ℝ) := if |z| ≤ K then z else 0

/-- A fourth moment bound controls the RMS error of clipping a gradient at height `K`. -/
private theorem cut_rms {ι : Type*} [Fintype ι] (w : ι → ℝ) {K A : ℝ} (hk : 0 < K)
    (a : 0 ≤ A)
    (moment : average (fun i ↦ w i ^ 4) ≤ A) :
    rms (fun i ↦ w i - cut K (w i)) ≤ Real.sqrt A / K := by
  have point (i) : (w i - cut K (w i)) ^ 2 ≤ w i ^ 4 / K ^ 2 := by
    by_cases h : |w i| ≤ K
    · simp [cut, h, div_nonneg (by positivity : 0 ≤ w i ^ 4) (sq_nonneg K)]
    · simp only [cut, ite_eq_right h, sub_zero]
      apply (le_div_iff₀ (sq_pos_of_pos hk)).mpr
      have le := pow_le_pow_left₀ hk.le (le_of_not_ge h) 2
      rw [sq_abs] at le; nlinarith only [mul_le_mul_of_nonneg_left le (sq_nonneg (w i))]
  have sum := div_le_div_of_nonneg_right (Finset.sum_le_sum (s := Finset.univ) fun i _ ↦ point i)
    (Nat.cast_nonneg (Fintype.card ι) : (0 : ℝ) ≤ _)
  rw [← Finset.sum_div, div_right_comm] at sum
  apply (sq_le_sq₀ (show 0 ≤ rms _ from Real.sqrt_nonneg _)
    (div_nonneg (Real.sqrt_nonneg A) hk.le)).mp
  rw [rms_sq, div_pow, Real.sq_sqrt a]
  exact sum.trans (div_le_div_of_nonneg_right moment (sq_nonneg K))

/-- Centering is a contraction in empirical RMS. -/
private theorem center_rms {ι : Type*} [Fintype ι] [Nonempty ι] (w : ι → ℝ) :
    rms (LayerNorm.center w) ≤ rms w := by
  apply Real.sqrt_le_sqrt
  change average (fun i ↦ LayerNorm.center w i ^ 2) ≤ _
  simp only [sq]
  exact (LayerNorm.cov_self_eq w).le.trans (sub_le_self _ (sq_nonneg _))

/-- After transport through the suffix, the loss covector is close to a scalar
multiple of the centered, untied readout contrast. The two errors are the
suffix Jacobian drift and the initial supervised margin. -/
theorem centered_readout_proxy (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S) (fixed : initialized θ = θ) :
    let e := Real.sqrt r.normEps
    let G := fun i ↦ scaledBiasGrad r sl u g i θ
    ∃ a : ℝ, |a| ≤ r.baseWidth / e ∧
      rms (G - fun i ↦ a * LayerNorm.center (classDifference θ) i) ≤
        Real.sqrt (gradientError r sl u g θ) + |binaryMargin r θ sl u| / e := by
  let e := Real.sqrt r.normEps
  let B := (r.baseWidth : ℝ)
  let w := classDifference θ
  let x := terminalInput r θ sl u
  let m := binaryMargin r θ sl u
  let q := Real.exp (-m) / (1 + Real.exp (-m))
  let Z := Real.sqrt (LayerNorm.cov x x + r.normEps)
  let a := -q * B / Z
  let d := q * m / Z ^ 2
  let G := fun i ↦ scaledBiasGrad r sl u g i θ
  let F := fun i ↦ scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ
  have ep : 0 < e := Real.sqrt_pos.mpr r.normEps_pos
  have ez : e ≤ Z := Real.sqrt_le_sqrt (le_add_of_nonneg_left (LayerNorm.cov_self_nonneg _))
  have zp := ep.trans_le ez
  have q0 : 0 ≤ q := by dsimp [q]; positivity
  have q1 : q ≤ 1 := (div_le_one (by positivity)).mpr (by linarith)
  have ap : |a| ≤ B / e := by
    simp only [a, abs_div, abs_mul, abs_neg, abs_of_nonneg q0,
        abs_of_nonneg (show 0 ≤ B by positivity), abs_of_pos zp]
    exact div_le_div₀ (by positivity)
      (by simpa using mul_le_mul_of_nonneg_right q1 (show 0 ≤ B by positivity)) ep ez
  have eq (i) : F i = a * LayerNorm.center w i + d * LayerNorm.center x i := by
    unfold F
    rw [final_scaledBiasGrad r θ sl u fixed i]
    change -(q * (B * LayerNorm.center w i / Z - m * LayerNorm.center x i / Z ^ 2)) = _
    dsimp only [a, d]; ring
  have rx : rms (LayerNorm.center x) ≤ Z := by
    apply Real.sqrt_le_sqrt
    change average (fun i ↦ LayerNorm.center x i ^ 2) ≤ LayerNorm.cov x x + _
    simpa only [LayerNorm.cov, sq] using le_add_of_nonneg_right r.normEps_pos.le (a :=
        LayerNorm.cov x x)
  have corr : |d| * rms (LayerNorm.center x) ≤ |m| / e := by
    rw [show |d| = q * |m| / Z ^ 2 by simp [d, abs_mul, abs_div, abs_of_nonneg q0, abs_of_pos zp]]
    calc _ ≤ (q * |m| / Z ^ 2) * Z := by gcongr
         _ = q * |m| / Z := by field_simp
         _ ≤ |m| / e := div_le_div₀ (abs_nonneg _)
             (by simpa using mul_le_mul_of_nonneg_right q1 (abs_nonneg m)) ep ez
  refine ⟨a, ap, ?_⟩
  change rms (G - fun i ↦ a * LayerNorm.center w i) ≤ _
  have split : (G - fun i ↦ a * LayerNorm.center w i) = (G - F) + fun i ↦ d *
      LayerNorm.center x i := by
    funext i; simp only [Pi.sub_apply, Pi.add_apply, eq]; ring
  rw [split]
  exact (rms_add _ _).trans (add_le_add le_rfl (by rw [rms_scale]; exact corr))

/-- Existence of a bounded proxy constructed by truncating the readout
contrast and centering it. The error includes suffix drift, truncated
readout tails, and the supervised margin correction in the final LayerNorm. -/
private theorem approximate (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S)
    {A K : ℝ} (ha : 0 ≤ A) (hk : 0 < K) (moment : fourth θ ≤ A) (fixed : initialized θ = θ) :
    let e := Real.sqrt r.normEps
    let B := (r.baseWidth : ℝ)
    let G := fun i ↦ scaledBiasGrad r sl u g i θ
    ∃ b : Channel S → ℝ, (∀ i, |b i| ≤ B / e * (2 * K)) ∧
      rms (G - b) ≤ Real.sqrt (gradientError r sl u g θ) + B / e * (Real.sqrt A / K) +
          |binaryMargin r θ sl u| / e := by
  let e := Real.sqrt r.normEps
  let B := (r.baseWidth : ℝ)
  let w := classDifference θ
  let hcut := fun i ↦ cut K (w i)
  let G := fun i ↦ scaledBiasGrad r sl u g i θ
  obtain ⟨a, ap, proxy⟩ := centered_readout_proxy r θ sl u g fixed
  let b := fun i ↦ a * LayerNorm.center hcut i
  have cap (i) : |hcut i| ≤ K := by dsimp [hcut, cut]; split <;> simp_all only [abs_zero, le_of_lt]
  have mean : |average hcut| ≤ K := by
    have pos : (0 : ℝ) < Fintype.card (Channel S) := Nat.cast_pos.mpr Fintype.card_pos
    rw [average, abs_div, abs_of_pos pos, div_le_iff₀ pos]
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    simpa only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
        mul_comm K] using Finset.sum_le_sum (s := Finset.univ) fun i _ ↦ cap i
  refine ⟨b, fun i ↦ ?_, ?_⟩
  · rw [show b i = a * LayerNorm.center hcut i from rfl, abs_mul]
    apply mul_le_mul ap _ (abs_nonneg _) (by positivity)
    exact (abs_sub _ _).trans (by linarith only [cap i, mean])
  have center_sub (i) : LayerNorm.center (w - hcut) i = LayerNorm.center w i -
      LayerNorm.center hcut i := by
    simp only [LayerNorm.center, average, Pi.sub_apply, Finset.sum_sub_distrib, sub_div]; ring
  have split : G - b = (G - fun i ↦ a * LayerNorm.center w i) + fun i ↦ a *
      LayerNorm.center (w - hcut) i := by
    funext i; simp only [Pi.sub_apply, Pi.add_apply, b, center_sub]; ring
  have tail := (center_rms (w - hcut)).trans (cut_rms w hk ha moment)
  change rms (G - b) ≤ _
  rw [split]
  apply (rms_add _ _).trans
  rw [rms_scale]
  linarith only [proxy, mul_le_mul ap tail (Real.sqrt_nonneg _) (by positivity : 0 ≤ B / e)]

/-- A covector admits an RMS approximation within t by a vector bounded
by H at every channel. -/
def boundedApprox {ι : Type*} [Fintype ι] (G : ι → ℝ) (H t : ℝ) :=
  ∃ b : ι → ℝ, (∀ i, |b i| ≤ H) ∧ rms (G - b) ≤ t

/-- Given any fixed RMS error tolerance there is a single coordinate cutoff
that works with probability tending to one along any joint scaling path.
The branch may vary with shape and is chosen before the weights are drawn. -/
theorem gaussian_bounded_approximation (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {t : ℝ} (ht : 0 < t) :
    ∃ H > (0 : ℝ), ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2)
        (g : (k : ℕ) → ResidualGroup (binaryShape (heads k) (dims k) (layers k))),
      Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
        {θ | ¬ boundedApprox (fun i ↦ scaledBiasGrad r (sl k) (u k) (g k) i θ) H t})
        atTop (𝓝 0) := by
  let A := 3 * (((2 * v : ℝ≥0) : ℝ)) ^ 2 + 1
  let B := (r.baseWidth : ℝ)
  let e := Real.sqrt r.normEps
  let K := 3 * (B / e) * Real.sqrt A / t
  let δ := t * e / 6
  have ep : 0 < e := Real.sqrt_pos.mpr r.normEps_pos
  have ap : 0 < A := by dsimp [A]; positivity
  have bp : 0 < B := by dsimp [B]; positivity
  have kp : 0 < K := by dsimp [K]; positivity
  have dp : 0 < δ := by dsimp [δ]; positivity
  refine ⟨B / e * (2 * K), by positivity, ?_⟩
  intro heads dims layers wide deep sl u g
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (s k) r v
  let big := fun k ↦ {θ : Weights (s k) | A < fourth θ}
  let err := fun k ↦ {θ | (t / 3) ^ 2 ≤ gradientError r (sl k) (u k) (g k) θ}
  have fm : Tendsto (fun k ↦ (μ k).real (big k)) atTop (𝓝 0) :=
    squeeze_zero (fun _ ↦ measureReal_nonneg) (fun _ ↦ fourth_tail r v)
        (tendsto_const_nhds.div_atTop wide)
  have initLim := full_initialization_limit (T := 1) s 2 (fun _ ↦ rfl)
      wide deep r v hv δ dp sl (fun k _ ↦ u k)
  have pos : 0 < (t / 3) ^ 2 := by positivity
  have errLim : Tendsto (fun k ↦ (μ k).real (err k)) atTop (𝓝 0) :=
    gradient_error_tendsto r v pos deep sl u g
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (rareUnion (rareUnion initLim fm) errLim)
  intro k
  refine ENNReal.toReal_mono (measure_ne_top (μ k) _) (measure_mono_ae ?_)
  filter_upwards [initialized_ae (s k) r v] with θ fixed
  intro fail; by_contra outside; apply fail
  have moment : fourth θ ≤ A := le_of_not_gt fun hit ↦ outside (Or.inl (Or.inr hit))
  have margin := (FinalSignal.terminal_control r θ (sl k) (u k) v δ (fun hit ↦
      outside (Or.inl (Or.inl hit)))).2
  have drift : gradientError r (sl k) (u k) (g k) θ ≤ (t / 3) ^ 2 := le_of_not_ge fun hit ↦
      outside (Or.inr hit)
  obtain ⟨b, cap, approx⟩ := approximate r θ (sl k) (u k) (g k) ap.le kp moment fixed
  refine ⟨b, cap, approx.trans ?_⟩
  have drift' := (Real.sqrt_le_sqrt drift).trans_eq (Real.sqrt_sq (by positivity : 0 ≤ t / 3))
  have head : B / e * (Real.sqrt A / K) = t / 3 := by dsimp only [K]; field_simp
  have m := div_le_div_of_nonneg_right margin ep.le
  have right : 2 * δ / e = t / 3 := by dsimp [δ]; field_simp; ring
  change _ + B / e * (Real.sqrt A / K) + |binaryMargin r θ (sl k) (u k)| / e ≤ t
  rw [head]; linarith only [drift', m, right]

end JaxHPLean.Transformer.BranchSignal
