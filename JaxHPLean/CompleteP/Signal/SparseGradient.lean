/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Probability.GaussianSubspaces
public import JaxHPLean.CompleteP.Signal.GradientApproximation

/-! Readout alignment for the actual supervised loss at a preselected
residual branch. Both the support and the amplitudes of a hidden-unit
disturbance may be chosen after inspecting the gradient. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set GaussianMatrix
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

theorem contrast_mean_tail (r : Recipe) (v : ℝ≥0) {t : ℝ} (ht : 0 < t) :
    (standardLaw S r v).real {θ | t ≤ |average (classDifference θ)|} ≤
      (variance id (contrastLaw v) / t ^ 2) / Fintype.card (Channel S) := by
  have M := contrast_observable_mse (h := h) (d := d) (L := L) r v id measurable_id
    (memLp_id_gaussianReal 2)
  dsimp only [id_eq] at M
  rw [show (∫ z, z ∂contrastLaw v) = 0 from integral_id_gaussianReal] at M
  simp only [sub_zero] at M
  have bound := mul_meas_ge_le_integral_of_nonneg (μ := standardLaw S r v)
    (f := fun θ ↦ (average (classDifference θ)) ^ 2) (.of_forall fun _ ↦ sq_nonneg _) M.1 (t ^ 2)
  rw [M.2] at bound
  apply (measureReal_mono (μ := standardLaw S r v) (s₂ :=
      {θ | t ^ 2 ≤ (average (classDifference θ)) ^ 2}) _).trans
  · exact ((le_div_iff₀' (sq_pos_of_pos ht)).mpr bound).trans_eq (by ring)
  intro θ high
  simpa only [sq_abs] using! pow_le_pow_left₀ ht.le high 2

/-- The uncentered approximation has one additional scalar error, the
empirical readout mean removed by the final LayerNorm. -/
theorem readout_proxy_bound (r : Recipe) (θ : Weights S) (sl : Fin h → ℝ) (u : Token S)
    (g : ResidualGroup S) (fixed : initialized θ = θ) :
    let e := Real.sqrt r.normEps
    let H := (r.baseWidth : ℝ) / e
    let w := classDifference θ
    let G := fun i ↦ scaledBiasGrad r sl u g i θ
    ∃ a : ℝ, |a| ≤ H ∧ rms (G - fun i ↦ a * w i) ≤
      Real.sqrt (gradientError r sl u g θ) + |binaryMargin r θ sl u| / e + H * |average w| := by
  let H := (r.baseWidth : ℝ) / Real.sqrt r.normEps
  let w := classDifference θ
  let G := fun i ↦ scaledBiasGrad r sl u g i θ
  obtain ⟨a, ha, proxy⟩ := centered_readout_proxy r θ sl u g fixed
  have grad : G - (fun i ↦ a * w i) = (G - fun i ↦ a * LayerNorm.center w i) +
      (fun _ ↦ -(a * average w)) := by
    funext i; simp only [Pi.sub_apply, Pi.add_apply, LayerNorm.center]; ring
  have avgErr := rms_sup (fun _ : Channel S ↦ -(a * average w))
      (mul_nonneg ((abs_nonneg a).trans ha) (abs_nonneg (average w)))
    (fun _ ↦ by rw [abs_neg, abs_mul]; exact mul_le_mul_of_nonneg_right ha (abs_nonneg _))
  refine ⟨a, ha, ?_⟩
  change rms (G - fun i ↦ a * w i) ≤ _
  rw [grad]
  exact (rms_add _ _).trans (add_le_add proxy avgErr)

/-- A single scalar times the two-class readout approximates the actual
backpropagated loss covector in RMS at any preselected branch. -/
theorem gaussian_readout_proxy (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {t : ℝ} (ht : 0 < t)
    (heads dims layers : ℕ → ℕ+)
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
        ℝ)) atTop atTop)
    (deep : Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop)
    (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2)
    (g : (k : ℕ) → ResidualGroup (binaryShape (heads k) (dims k) (layers k))) :
    Tendsto (fun k ↦ (standardLaw (binaryShape (heads k) (dims k) (layers k)) r v).real
      {θ | ¬ ∃ a : ℝ, |a| ≤ r.baseWidth / Real.sqrt r.normEps ∧
        rms ((fun i ↦ scaledBiasGrad r (sl k) (u k) (g k) i θ) -
          fun i ↦ a * classDifference θ i) ≤
            t}) atTop (𝓝 0) := by
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (s k) r v
  let e := Real.sqrt r.normEps
  let H := (r.baseWidth : ℝ) / e
  have ep : 0 < e := Real.sqrt_pos.mpr r.normEps_pos
  have hp : 0 < H := div_pos (by positivity) ep
  let δ := t * e / 6
  let τ := t / (3 * H)
  have dp : 0 < δ := by dsimp [δ]; positivity
  have tp : 0 < τ := by dsimp [τ]; positivity
  let meanBad := fun k ↦ {θ : Weights (s k) | τ ≤ |average (classDifference θ)|}
  let err := fun k ↦ {θ | (t / 3) ^ 2 ≤ gradientError r (sl k) (u k) (g k) θ}
  have lm : Tendsto (fun k ↦ (μ k).real (meanBad k)) atTop (𝓝 0) :=
    squeeze_zero (fun _ ↦ measureReal_nonneg) (fun _ ↦ contrast_mean_tail r v tp)
        (tendsto_const_nhds.div_atTop wide)
  have li := full_initialization_limit (T := 1) s 2 (fun _ ↦ rfl)
      wide deep r v hv δ dp sl (fun k _ ↦ u k)
  have pos : 0 < (t / 3) ^ 2 := by positivity
  have le : Tendsto (fun k ↦ (μ k).real (err k)) atTop (𝓝 0) :=
    gradient_error_tendsto r v pos deep sl u g
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ (rareUnion (rareUnion li lm) le)
  intro k
  refine ENNReal.toReal_mono (measure_ne_top (μ k) _) (measure_mono_ae ?_)
  filter_upwards [initialized_ae (s k) r v] with θ fixed
  intro fail
  by_contra outside
  apply fail
  obtain ⟨a, ha, proxy⟩ := readout_proxy_bound r θ (sl k) (u k) (g k) fixed
  let w := classDifference θ
  have me : |average w| ≤ τ := le_of_not_ge fun hit ↦ outside (Or.inl (Or.inr hit))
  have margin := (FinalSignal.terminal_control r θ (sl k) (u k) v δ (fun hit ↦
      outside (Or.inl (Or.inl hit)))).2
  have small : gradientError r (sl k) (u k) (g k) θ ≤ (t / 3) ^ 2 := le_of_not_ge fun hit ↦
      outside (Or.inr hit)
  have ss := (Real.sqrt_le_sqrt small).trans_eq (Real.sqrt_sq (by positivity))
  refine ⟨a, ha, proxy.trans ?_⟩
  have size : H * τ = t / 3 := by dsimp [τ]; field_simp
  have mg : |binaryMargin r θ (sl k) (u k)| / e ≤ t / 3 :=
      (div_le_iff₀ ep).mpr (by dsimp [δ] at margin; linarith)
  linarith only [mg, ss, size, mul_le_mul_of_nonneg_left me hp.le]

/-- Sparse alignment passes from the two readout rows to an approximation of their scaled
difference. Suppose no combination of at most `m` dictionary columns has normalized alignment
above `b √n` with `w₀` or with `w₁`, and `G` is within RMS `δ` of `a (w₀ - w₁)` with
`|a| ≤ H`. Then no such combination has normalized alignment above `(2Hb + δ) √n` with `G`. -/
private theorem sparse_transfer {ι κ : Type*} [Fintype ι] [Nonempty ι] (D : κ → ι → ℝ)
    (w₀ w₁ G : ι → ℝ) (m : ℕ) {a H b δ : ℝ} (ha : |a| ≤ H)
    (err : rms (G - fun i ↦ a * (w₀ i - w₁ i)) ≤ δ)
    (first : ¬ sparseReadout D w₀ m (b * Real.sqrt (Fintype.card ι)))
    (second : ¬ sparseReadout D w₁ m (b * Real.sqrt (Fintype.card ι))) :
    ¬ sparseReadout D G m ((2 * H * b + δ) * Real.sqrt (Fintype.card ι)) := by
  rintro ⟨P, sz, coeff, excess⟩
  let z := fun i ↦ ∑ j ∈ P, coeff j * D j i
  let R := G - fun i ↦ a * (w₀ i - w₁ i)
  let n := Real.sqrt (Fintype.card ι)
  let len := Real.sqrt (∑ i, z i ^ 2)
  let dot := fun (g : ι → ℝ) ↦ ∑ i, z i * g i
  have np : 0 < n := Real.sqrt_pos.mpr (Nat.cast_pos.mpr Fintype.card_pos)
  have lp : 0 ≤ len := Real.sqrt_nonneg _
  have row₀ : |dot w₀| ≤ b * n * len := le_of_not_gt fun e ↦ first ⟨P, sz, coeff, e⟩
  have row₁ : |dot w₁| ≤ b * n * len := le_of_not_gt fun e ↦ second ⟨P, sz, coeff, e⟩
  have rd : |dot R| ≤ len * (δ * n) := by
    have cs := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun i ↦ |z i|) (fun i ↦ |R i|)
    simp only [sq_abs, ← abs_mul] at cs
    apply ((Finset.abs_sum_le_sum_abs _ _).trans cs).trans
    have eq : Real.sqrt (∑ i, R i ^ 2) = rms R * n := by
      rw [rms, meanSquare, average, Real.sqrt_div (Finset.sum_nonneg fun i _ ↦ sq_nonneg _)]
      exact (div_mul_cancel₀ _ np.ne').symm
    rw [eq]
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right err np.le) lp
  have split : dot G = dot R + a * (dot w₀ - dot w₁) := by
    unfold dot
    rw [← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro i _
    simp only [R, Pi.sub_apply]
    ring
  have d := (abs_sub (dot w₀) (dot w₁)).trans (add_le_add row₀ row₁)
  change (2 * H * b + δ) * n * len < |dot G| at excess
  rw [split] at excess
  have upper := (abs_add_le (dot R) _).trans (add_le_add rd
    ((abs_mul a _).le.trans (mul_le_mul ha d (abs_nonneg _) ((abs_nonneg a).trans ha))))
  linarith only [upper, excess]

/-- For any tolerance, some positive fraction of hidden units is small
enough that the true loss covector has at most that normalized alignment
with every disturbance their down-projection columns and a sparse set of stream coordinates can
produce. -/
theorem gaussian_sparse_axes_gradient (r : Recipe) (v : ℝ≥0) (hv : 0 < v) {t : ℝ} (ht : 0 < t) :
    let p := sparseFraction v (t / (4 * ((r.baseWidth : ℝ) / Real.sqrt r.normEps)))
    0 < p ∧ ∀ (heads dims layers : ℕ → ℕ+),
      Tendsto (fun k ↦ (Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k))) :
          ℝ)) atTop atTop →
      Tendsto (fun k ↦ (layers k : ℝ)) atTop atTop →
      ∀ (sl : (k : ℕ) → Fin (heads k) → ℝ) (u : ℕ → Fin 2) (l : (k : ℕ) → Fin (layers k))
          (m : ℕ → ℕ),
      (∀ k, (m k : ℝ) ≤ p * Fintype.card (Channel (binaryShape (heads k) (dims k) (layers k)))) →
      Tendsto (fun k ↦ let s := binaryShape (heads k) (dims k) (layers k)
        (standardLaw s r v).real {θ | sparseReadout (withAxes (fun j i ↦ θ (.down (l k) i j)))
          (fun i ↦ scaledBiasGrad r (sl k) (u k) (.mlp (l k)) i θ) (m k)
              (t * Real.sqrt (Fintype.card (Channel s)))}) atTop (𝓝 0) := by
  let H := (r.baseWidth : ℝ) / Real.sqrt r.normEps
  have hp : 0 < H := div_pos (by positivity) (Real.sqrt_pos.mpr r.normEps_pos)
  let b := t / (4 * H)
  have bp : 0 < b := by dsimp [b]; positivity
  let p := sparseFraction v b
  obtain ⟨c, pp, cp, rows⟩ := sparse_axes_fraction_explicit hv bp
  refine ⟨pp, ?_⟩
  intro heads dims layers wide deep sl u l m size
  let s := fun k ↦ binaryShape (heads k) (dims k) (layers k)
  let μ := fun k ↦ standardLaw (s k) r v
  let D := fun k (θ : Weights (s k)) ↦ withAxes (fun j i ↦ θ (.down (l k) i j))
  let G := fun k (θ : Weights (s k)) i ↦ scaledBiasGrad r (sl k) (u k) (.mlp (l k)) i θ
  let N := fun k ↦ (Fintype.card (Channel (s k)) : ℝ)
  let bad := fun (word : Fin 2) k ↦ {θ | sparseReadout (D k θ) (fun i ↦
      θ (.readout word i)) (m k) (b * Real.sqrt (N k))}
  let E := fun k ↦
      {θ | ¬ ∃ a : ℝ, |a| ≤ H ∧ rms (G k θ - fun i ↦ a * classDifference θ i) ≤ t / 2}
  have expLim : Tendsto (fun k ↦ 2 * Real.exp (-c * N k)) atTop (𝓝 0) := by
    simpa only [Function.comp_def, neg_mul, mul_zero] using (Real.tendsto_exp_atBot.comp
      (tendsto_neg_atTop_atBot.comp (Tendsto.const_mul_atTop cp wide))).const_mul 2
  have rowLim (i : Fin 2) : Tendsto (fun k ↦ (μ k).real (bad i k)) atTop (𝓝 0) :=
    squeeze_zero (fun _ ↦ measureReal_nonneg) (fun k ↦ rows (s k) r (l k) i (m k) (size k)) expLim
  have proxy := gaussian_readout_proxy r v hv (half_pos ht) heads dims layers wide deep sl u
      (fun k ↦ .mlp (l k))
  have total := rareUnion (rareUnion (rowLim 0) (rowLim 1)) proxy
  apply squeeze_zero (fun _ ↦ measureReal_nonneg) _ total
  intro k
  refine measureReal_mono ?_ (measure_ne_top _ _)
  intro θ fail
  by_contra outside
  have good : ¬ θ ∈ E k := fun e ↦ outside (Or.inr e)
  obtain ⟨a, ha, small⟩ := Classical.not_not.mp good
  have res := sparse_transfer (D k θ) (fun i ↦ θ (.readout 0 i)) (fun i ↦ θ (.readout 1 i))
      (G k θ) (m k) ha small
    (fun x ↦ outside (Or.inl (Or.inl x))) (fun x ↦ outside (Or.inl (Or.inr x)))
  exact res (by simpa only [show 2 * H * b + t / 2 = t by dsimp [b]; field_simp; ring] using! fail)

end JaxHPLean.Transformer.BranchSignal
