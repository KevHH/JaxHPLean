/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Weights.UnitLaw
public import JaxHPLean.CompleteP.Weights.WeightRemainder
public import JaxHPLean.CompleteP.MLP.Normalization.MLPDownObservation
public import JaxHPLean.CompleteP.MLP.Normalization.MLPObservedUpdate
public import JaxHPLean.CompleteP.MLP.Normalization.MLPMatrixLaw
public import JaxHPLean.CompleteP.Probability.GaussianGateTransfer

/-! The dot product of the loss gradient and the Taylor remainder of the weight step
under the transformer's Gaussian law. Resample the down matrix of the chosen MLP while keeping its
forward product. The output-bias gradients do not change, and the backward
signals of the hidden units become independent Gaussians plus one multiple of
the squared activations. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory GaussianMatrix
open scoped NNReal
variable {s : Shape}

/-- Hidden preactivations of the MLP at layer `l` on the training token. -/
def unitY (r : Recipe) (w : Weights s) (sl : Fin s.heads → ℝ) (u : Token s) (l : Layer s)
    (j : Hidden s) :=
  mlpPreactivation r w l (incoming r w sl (fun _ : Fin 1 ↦ u) (.mlp l) 0) j

/-- Normalized input of that MLP. -/
def unitZ (r : Recipe) (w : Weights s) (sl : Fin s.heads → ℝ) (u : Token s) (l : Layer s)
    (i : Channel s) :=
  normalize r w (.mlp l) (incoming r w sl (fun _ : Fin 1 ↦ u) (.mlp l) 0) i

/-- Loss gradient in the output biases of that MLP. -/
def unitB (r : Recipe) (w : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s)
    (k : Channel s) :=
  gradient (fun θ ↦
      loss (B := 1) (T := 1) r θ sl (fun _ _ ↦ u) (fun _ _ ↦ target)) w (.downBias l k)

/-- AdamW epsilon of a residual block in raw coordinates. -/
def rawEps (r : Recipe) (s : Shape) (ε : ℝ) := ε / (widthRatio r s * depthRatio r s)

/-- Minus the dot product of the loss gradient with the first-step change of one down column. -/
def unitT (r : Recipe) (w : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s)
    (η ε : ℝ)
    (j : Hidden s) :=
  (η / widthRatio r s) * ∑ k, unitB r w sl u target l k *
    adamUnit (rawEps r s ε) (unitB r w sl u target l k * relu (unitY r w sl u l j) ^ 2)

/-- Minus the loss gradient in the output of one hidden unit. -/
def unitK (r : Recipe) (w : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s)
    (j : Hidden s) :=
  -downPull w l (unitB r w sl u target l) j

/-- Minus the dot product of the loss gradient with the Taylor remainder of the
branch along the first step of its four weight tensors. See `weight_step_dot`. -/
def remainderDot (r : Recipe) (w : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s) (η ε : ℝ) :=
  ∑ j, unitRem (unitY r w sl u l j) (unitT r w sl u target l η ε j) (unitK r w sl u target l j)
    (unitMove η (widthRatio r s) (rawEps r s ε) (unitZ r w sl u l) (2 * relu (unitY r w sl u l j) *
        unitK r w sl u target l j))

/-- Variance of the backward signals after the down matrix is resampled. -/
def signalVar (r : Recipe) (v : ℝ≥0) (w : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s) : ℝ :=
  (hiddenVariance r s v : ℝ) * ∑ k, unitB r w sl u target l k ^ 2

/-- Statistics of one draw that make the negative dot product large. They do not
change when the down matrix is resampled with its forward product kept. -/
def WeightData (r : Recipe) (v : ℝ≥0) (w : Weights s) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s)
    (η ε m V L τ hm vmax : ℝ) : Prop :=
  let y := unitY r w sl u l
  let T := unitT r w sl u target l η ε
  let e := rawEps r s ε
  let M := moveCap η (widthRatio r s) (unitZ r w sl u l)
  let S := moveSlope η (widthRatio r s) e (unitZ r w sl u l)
  let vZ := signalVar r v w sl u target l
  (m ≤ ∑ j, T j * η ^ 2 * (relu (y j) ^ 2 * vZ) / (2 * (24 * (relu (y j) ^ 2 * vZ) + e ^ 2))) ∧
  (∑ j, (2 * (M ^ 2) ^ 2 * vZ + 2 * (2 * T j * relu (y j) * M + T j * M ^ 2) ^ 2) ≤ V) ∧
  (∑ j, relu (y j) ^ 2 * (5 * M ^ 2 + 2 * T j * relu (y j) * (S * (2 * relu (y j))) + 2 * M * T j *
      (S * (2 * relu (y j)))) ≤ L) ∧
  (|∑ j, relu (y j) ^ 2 * unitK r w sl u target l j| ≤ τ / 2 * ∑ j, (relu (y j) ^ 2) ^ 2) ∧
  (hm ≤ ∑ j, (relu (y j) ^ 2) ^ 2) ∧ vZ ≤ vmax

theorem stats_measurable (r : Recipe) (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s) :
    (∀ j, Measurable fun w ↦ unitY r w sl u l j) ∧ (∀ i, Measurable fun w ↦ unitZ r w sl u l i) ∧
      (∀ k, Measurable fun w ↦ unitB r w sl u target l k) := by
  have mx : Measurable fun w ↦ incoming r w sl (fun _ : Fin 1 ↦ u) (.mlp l) 0 :=
    (measurable_pi_apply 0).comp (streamAt_measurable r sl (fun _ : Fin 1 ↦ u) _)
  have mxi (i) : Measurable fun w ↦ incoming r w sl (fun _ : Fin 1 ↦ u) (.mlp l) 0 i :=
      (measurable_pi_apply i).comp mx
  refine ⟨fun j ↦ ?_, fun i ↦ ?_, fun k ↦ ?_⟩
  · unfold unitY mlpPreactivation normalize affine average; fun_prop
  · unfold unitZ normalize average; fun_prop
  · exact (gradient_continuous (loss_contDiff (B := 1) (T := 1) r sl _ _) _).measurable

theorem weight_event_measurable (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s)
    (η ε m V L τ hm vmax c : ℝ) :
    MeasurableSet {w : Weights s | WeightData r v w sl u target l η ε m V L τ hm vmax ∧
      remainderDot r w sl u target l η ε < c} := by
  obtain ⟨my, mz, mb⟩ := stats_measurable r sl u target l
  have mT (j) : Measurable fun w ↦ unitT r w sl u target l η ε j := by
    unfold unitT adamUnit relu; fun_prop
  have mK (j) : Measurable fun w ↦ unitK r w sl u target l j := by
    unfold unitK downPull; fun_prop
  have mM : Measurable fun w ↦ moveCap η (widthRatio r s) (unitZ r w sl u l) := by
    unfold moveCap; fun_prop
  have mS : Measurable fun w ↦ moveSlope η (widthRatio r s) (rawEps r s ε) (unitZ r w sl u l) := by
    unfold moveSlope; fun_prop
  have mV : Measurable fun w ↦ signalVar r v w sl u target l := by
    unfold signalVar; fun_prop
  have mP : Measurable fun w ↦ remainderDot r w sl u target l η ε := by
    unfold remainderDot unitRem unitMove adamUnit relu; fun_prop
  simp only [WeightData, Set.ofPred_and]
  refine MeasurableSet.inter (MeasurableSet.inter ?_ (MeasurableSet.inter ?_ (MeasurableSet.inter ?_
    (MeasurableSet.inter ?_ (MeasurableSet.inter ?_ ?_))))) (measurableSet_lt mP measurable_const)
  · exact measurableSet_le measurable_const (by unfold relu; fun_prop)
  · exact measurableSet_le (by unfold relu; fun_prop) measurable_const
  · exact measurableSet_le (by unfold relu; fun_prop) measurable_const
  · exact measurableSet_le (by unfold relu; fun_prop) (by unfold relu; fun_prop)
  · exact measurableSet_le measurable_const (by unfold relu; fun_prop)
  · exact measurableSet_le mV measurable_const

/-- The statistics of the model after its down matrix is resampled with the
forward product kept. Only the backward signals change. -/
private theorem refreshed_stats (r : Recipe) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s)
    (l : Layer s) (zero : ∀ j, θ (.upBias l j) = 0) (U : UMat s) (a c : DMat s) :
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let z := normalize r θ (.mlp l) x
    let y := fun j ↦ ∑ i, z i * U (j, i)
    let h := fun j ↦ relu (y j) ^ 2
    let base := installDown (installUp θ l U) l a
    let w := installDown (installUp θ l U) l (refreshRows h a c)
    let b := unitB r base sl u target l
    let Z := fun j ↦ ∑ i, b i * c (i, j)
    unitY r w sl u l = y ∧ unitZ r w sl u l = z ∧ unitB r w sl u target l = b ∧
      unitK r w sl u target l = fun j ↦ -(Z j + h j *
          (projectionCoefficient h (fun j ↦ ∑ i, b i * a (i, j)) -
        projectionCoefficient h Z)) := by
  intro x z y h base w b Z
  have inc (D : DMat s) : incoming r (installDown (installUp θ l U) l D) sl (fun _ : Fin 1 ↦ u)
      (.mlp l) =
      incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) :=
    incoming_congr _ _ _ _ _ _ (by intro q hq; cases q <;> simp_all [installDown, installUp, owner])
  have eY (D : DMat s) : unitY r (installDown (installUp θ l U) l D) sl u l = y := by
    funext j
    unfold unitY; rw [inc]
    simp only [y, z, x, mlpPreactivation, affine, normalize, installUp, installDown, ite_true,
        zero, zero_add, mul_comm]
  have eZ (D : DMat s) : unitZ r (installDown (installUp θ l U) l D) sl u l = z := by
    funext i; unfold unitZ; rw [inc]; rfl
  have eB : unitB r w sl u target l = b := by
    funext i
    apply mlp_bias_gradient_congr
    · intro q hq; cases q <;> simp_all [w, base, installDown, installUp, owner]
    · intro k; rfl
    · dsimp only; intro k
      have iw : incoming r w sl (fun _ : Fin 1 ↦ u) (.mlp l) =
          incoming r base sl (fun _ : Fin 1 ↦ u) (.mlp l) :=
        (inc _).trans (inc _).symm
      have pw (j) : mlpPreactivation r w l (incoming r w sl (fun _ : Fin 1 ↦ u) (.mlp l) 0) j =
          y j :=
        congrFun (eY (refreshRows h a c)) j
      have pb (j) : mlpPreactivation r base l (incoming r w sl (fun _ : Fin 1 ↦ u) (.mlp l) 0) j =
          y j := by
        rw [iw]; exact congrFun (eY a) j
      simp only [pw, pb]
      change (∑ j, (installDown (installUp θ l U) l (refreshRows h a c)) (.down l k j) *
          relu (y j) ^ 2) =
        ∑ j, (installDown (installUp θ l U) l a) (.down l k j) * relu (y j) ^ 2
      simp only [installDown, ite_true]
      simpa only [h, mul_comm] using! refreshRow_observation h (fun j ↦ a (k, j))
          (fun j ↦ c (k, j))
  refine ⟨eY _, eZ _, eB, ?_⟩
  funext j
  unfold unitK; rw [eB]
  change -(∑ i, b i * (installDown (installUp θ l U) l (refreshRows h a c) (.down l i j))) = _
  simp only [installDown, ite_true, transpose_refreshRows]
  rfl

theorem rawEps_pos (r : Recipe) (s : Shape) {ε : ℝ} (he : 0 < ε) : 0 < rawEps r s ε := by
  unfold rawEps widthRatio depthRatio; positivity

/-- The Gaussian readout `∑ g j ζ j` of a vector with independent variance-`vN` entries reaches
`τ/2 · ∑ g²` with probability at most `4 vmax / (τ² hm)`, once `vN ≤ vmax` and `hm ≤ ∑ g²`. -/
theorem gaussian_readout_tail {ι : Type*} [Fintype ι] (vN : ℝ≥0) (g : ι → ℝ) {τ hm vmax : ℝ}
    (tp : 0 < τ) (hp : 0 < hm) (vz : (vN : ℝ) ≤ vmax) (hmin : hm ≤ ∑ j, g j ^ 2) :
    (Measure.pi fun _ : ι ↦ gaussianReal 0 vN).real
        {ζ | τ / 2 * ∑ j, g j ^ 2 ≤ |∑ j, g j * ζ j|} ≤ 4 * vmax / (τ ^ 2 * hm) := by
  let S2 := ∑ j, g j ^ 2
  have s2p : 0 < S2 := hp.trans_le hmin
  refine (gaussian_linear_tail vN g (by positivity : 0 < τ / 2 * S2)).trans ?_
  change (vN : ℝ) * S2 / (τ / 2 * S2) ^ 2 ≤ _
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have : (vN : ℝ) * S2 * (τ ^ 2 * hm) ≤ vmax * S2 * (τ ^ 2 * S2) := by
    have xn : 0 ≤ vmax := vN.coe_nonneg.trans vz
    exact mul_le_mul (mul_le_mul_of_nonneg_right vz s2p.le)
        (mul_le_mul_of_nonneg_left hmin (sq_nonneg τ))
      (by positivity) (by positivity)
  nlinarith [this]

/-- Fix the up matrix `U` and the down matrix `a` of the chosen MLP, and refresh `a` by a fresh
Gaussian matrix `c` while keeping its forward product. The refreshed model lies in the event of
`weight_dot_fixed` with probability at most `V/(m/2)² + 4 vmax/(τ² hm)` over `c`. On that
event either the readout of the fresh backward signals along the squared activations is large,
or their unit sum falls below half its mean; each has a Gaussian tail bound. -/
private theorem refreshed_dot_bound (r : Recipe) (v : ℝ≥0) (θ : Weights s)
    (sl : Fin s.heads → ℝ) (u target : Token s) (l : Layer s) (zero : ∀ j, θ (.upBias l j) = 0)
    {η ε m V L τ hm vmax : ℝ} (hr : 0 ≤ η) (he : 0 < ε) (mp : 0 < m) (tp : 0 < τ) (hp : 0 < hm)
    (vp : 0 ≤ V) (xp : 0 ≤ vmax) (budget : τ * L ≤ m / 4) (U : UMat s) (a : DMat s) :
    let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
    let z := normalize r θ (.mlp l) x
    let h := fun j ↦ relu (∑ i, z i * U (j, i)) ^ 2
    let w := fun c ↦ installDown (installUp θ l U) l (refreshRows h a c)
    (iidEntries (Channel s) (Hidden s) (hiddenVariance r s v)).real
        {c | WeightData r v (w c) sl u target l η ε m V L τ hm vmax ∧
          remainderDot r (w c) sl u target l η ε < m / 4} ≤
      V / (m / 2) ^ 2 + 4 * vmax / (τ ^ 2 * hm) := by
  intro x z h w
  let ν := iidEntries (Channel s) (Hidden s) (hiddenVariance r s v)
  let W := widthRatio r s
  let e := rawEps r s ε
  have wp : 0 < W := widthRatio_pos r s
  have ep : 0 < e := rawEps_pos r s he
  let yj := fun j ↦ ∑ i, z i * U (j, i)
  let base := installDown (installUp θ l U) l a
  let b := unitB r base sl u target l
  let Z := fun (c : DMat s) j ↦ ∑ i, b i * c (i, j)
  let T := fun j ↦ (η / W) * ∑ k, b k * adamUnit e (b k * relu (yj j) ^ 2)
  let vN : ℝ≥0 := hiddenVariance r s v * (∑ i, b i ^ 2).toNNReal
  have vNr : (vN : ℝ) = (hiddenVariance r s v : ℝ) * ∑ k, b k ^ 2 := by
    simp only [vN, NNReal.coe_mul, Real.coe_toNNReal _ (Finset.sum_nonneg fun i _ ↦
        sq_nonneg (b i))]
  have law : HasLaw Z (Measure.pi fun _ ↦ gaussianReal 0 vN) ν :=
    (gaussian_hidden_adjoint_span r v (installUp θ l U) sl u target l a).1
  have hT (j) : 0 ≤ T j := mul_nonneg (div_nonneg hr wp.le)
    (Finset.sum_nonneg fun k _ ↦ mul_adamUnit_mul_nonneg ep _ (sq_nonneg _))
  let S2 := ∑ j, (relu (yj j) ^ 2) ^ 2
  let F := fun (j : Hidden s) (κ : ℝ) ↦
    unitOdd η W e z (yj j) (T j) κ + unitEven η W e z (yj j) (T j) κ
  let setA : Set (DMat s) := {c | τ / 2 * S2 ≤ |∑ j, relu (yj j) ^ 2 * Z c j|}
  let setB : Set (DMat s) := {c | ∑ j, F j (-1 * Z c j) < m / 2}
  let bad : Set (DMat s) := {c | WeightData r v (w c) sl u target l η ε m V L τ hm vmax ∧
    remainderDot r (w c) sl u target l η ε < m / 4}
  have bp : 0 ≤ V / (m / 2) ^ 2 + 4 * vmax / (τ ^ 2 * hm) := by positivity
  change ν.real bad ≤ _
  by_cases ne : bad.Nonempty
  swap
  · rw [Set.not_nonempty_iff_eq_empty.mp ne]; simpa using bp
  -- every bad draw of the fresh matrix lies in one of two Gaussian tail events
  have facts (c : DMat s) (hc : c ∈ bad) :
      (m ≤ ∑ j, T j * η ^ 2 * (relu (yj j) ^ 2 * vN) /
          (2 * (24 * (relu (yj j) ^ 2 * vN) + e ^ 2))) ∧
      (∑ j, (2 * (moveCap η W z ^ 2) ^ 2 * vN + 2 *
          (2 * T j * relu (yj j) * moveCap η W z + T j * moveCap η W z ^ 2) ^ 2) ≤ V) ∧
      hm ≤ S2 ∧ (vN : ℝ) ≤ vmax ∧ (c ∈ setA ∪ setB) := by
    obtain ⟨eY0, eZ0, eB0, eK0⟩ := refreshed_stats r θ sl u target l zero U a c
    have eY : unitY r (w c) sl u l = yj := eY0
    have eZ : unitZ r (w c) sl u l = z := eZ0
    have eB : unitB r (w c) sl u target l = b := eB0
    let k := projectionCoefficient h (fun j ↦ ∑ i, b i * a (i, j)) -
        projectionCoefficient h (Z c)
    have eK : unitK r (w c) sl u target l = fun j ↦ -(Z c j + h j * k) := eK0
    obtain ⟨⟨mean, var, lip, beta, hmin, vz⟩, small⟩ := hc
    simp only [unitT, signalVar, eY, eB, eZ, eK] at mean var lip beta hmin vz
    refine ⟨by rw [vNr]; exact mean, by rw [vNr]; exact var, hmin, by rw [vNr]; exact vz, ?_⟩
    by_contra out
    simp only [Set.mem_union, not_or] at out
    obtain ⟨na, nb⟩ := out
    have lower : ∑ j, F j (-(Z c j + h j * k)) ≤ remainderDot r (w c) sl u target l η ε := by
      simp only [remainderDot, unitT, eY, eB, eZ, eK]
      exact Finset.sum_le_sum fun j _ ↦ unit_lower hr wp ep z (hT j) _
    exact nb (unit_sum_of_shift hr wp ep z yj T (Z c) hT k tp (hp.trans_le hmin) beta
      (lt_of_not_ge na) lip budget (lower.trans_lt small))
  obtain ⟨c₀, hc₀⟩ := ne
  obtain ⟨mean, var, hmin, vz, -⟩ := facts c₀ hc₀
  have sub : bad ⊆ setA ∪ setB := fun c hc ↦ (facts c hc).2.2.2.2
  have boundA : ν.real setA ≤ 4 * vmax / (τ ^ 2 * hm) := by
    have mA : MeasurableSet {ζ : Hidden s → ℝ | τ / 2 * S2 ≤ |∑ j, relu (yj j) ^ 2 * ζ j|} :=
      measurableSet_le measurable_const (by fun_prop)
    change ν.real {c | τ / 2 * S2 ≤ |∑ j, relu (yj j) ^ 2 * Z c j|} ≤ _
    rw [law.measureReal_eq (p := fun ζ ↦ τ / 2 * S2 ≤ |∑ j, relu (yj j) ^ 2 * ζ j|) mA]
    exact gaussian_readout_tail vN (fun j ↦ relu (yj j) ^ 2) tp hp vz hmin
  have boundB : ν.real setB ≤ V / (m / 2) ^ 2 := by
    have mB : MeasurableSet {ζ : Hidden s → ℝ | ∑ j, F j (-1 * ζ j) < m / 2} := by
      refine measurableSet_lt (Finset.measurable_sum _ fun j _ ↦ ?_) measurable_const
      exact (measurable_unit η W ep z (yj j) (T j) (-1)).comp (measurable_pi_apply j)
    have tail := unit_sum_tail hr wp ep z yj T hT vN (σ := -1) (Or.inr rfl) mp mean
    change ν.real {c | ∑ j, F j (-1 * Z c j) < m / 2} ≤ _
    rw [law.measureReal_eq (p := fun ζ ↦ ∑ j, F j (-1 * ζ j) < m / 2) mB]
    exact tail.trans (div_le_div_of_nonneg_right var (sq_nonneg _))
  calc ν.real bad ≤ ν.real (setA ∪ setB) := measureReal_mono sub
    _ ≤ ν.real setA + ν.real setB := measureReal_union_le _ _
    _ ≤ 4 * vmax / (τ ^ 2 * hm) + V / (m / 2) ^ 2 := add_le_add boundA boundB
    _ = _ := add_comm _ _

/-- Fix every weight outside the two matrices of the chosen MLP and draw
those matrices from their Gaussian law. On the event `WeightData`, the negative
dot product of the weight step is at least `m/4` except with the stated probability. -/
theorem weight_dot_fixed (r : Recipe) (v : ℝ≥0) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (u target : Token s) (l : Layer s) (zero : ∀ j, θ (.upBias l j) = 0)
    {η ε m V L τ hm vmax : ℝ} (hr : 0 ≤ η) (he : 0 < ε) (mp : 0 < m) (tp : 0 < τ) (hp : 0 < hm)
    (vp : 0 ≤ V) (xp : 0 ≤ vmax) (budget : τ * L ≤ m / 4) :
    let hv := hiddenVariance r s v
    ((iidEntries (Hidden s) (Channel s) hv).prod (iidEntries (Channel s) (Hidden s) hv)).real
      {p | WeightData r v (installDown (installUp θ l p.1) l p.2) sl u target l η ε m V L τ hm
          vmax ∧
        remainderDot r (installDown (installUp θ l p.1) l p.2) sl u target l η ε < m / 4} ≤
      V / (m / 2) ^ 2 + 4 * vmax / (τ ^ 2 * hm) := by
  intro hv
  let X := UMat s × DMat s
  let ν := iidEntries (Channel s) (Hidden s) hv
  let μU := iidEntries (Hidden s) (Channel s) hv
  let μ := μU.prod ν
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
  let z := normalize r θ (.mlp l) x
  let y := fun (U : UMat s) j ↦ ∑ i, z i * U (j, i)
  let h := fun U j ↦ relu (y U j) ^ 2
  let model := fun (p : X) ↦ installDown (installUp θ l p.1) l p.2
  let swapD := fun (p : X × DMat s) ↦ ((p.1.1, refreshRows (h p.1.1) p.1.2 p.2) : X)
  let E : Set (Weights s) := {w | WeightData r v w sl u target l η ε m V L τ hm vmax ∧
    remainderDot r w sl u target l η ε < m / 4}
  have mE : MeasurableSet E := weight_event_measurable r v sl u target l η ε m V L τ hm vmax (m / 4)
  have my : Measurable y := by unfold y; fun_prop
  have mh : Measurable h := by unfold h relu; fun_prop
  have lawD : MeasurePreserving swapD (μ.prod ν) μ := refreshDown_preserves hv h mh
  have mm : Measurable model := measurable_installMatrices θ l
  have bp : 0 ≤ V / (m / 2) ^ 2 + 4 * vmax / (τ ^ 2 * hm) := by positivity
  change μ.real {p | model p ∈ E} ≤ _
  rw [← lawD.hasLaw.measureReal_eq (p := fun p ↦ model p ∈ E) (mm mE)]
  refine (sections_le_add μ ν (E := {q | model (swapD q) ∈ E}) ((mm mE).preimage lawD.measurable)
    (A := ∅) MeasurableSet.empty bp ?_).trans_eq (by simp)
  intro p _
  exact refreshed_dot_bound r v θ sl u target l zero hr he mp tp hp vp xp budget p.1 p.2

/-- The same bound under the full initialization law of the transformer, for
any layer, token and target. -/
theorem weight_dot_law (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ) (u target : Token s)
    (l : Layer s)
    {η ε m V L τ hm vmax : ℝ} (hr : 0 ≤ η) (he : 0 < ε) (mp : 0 < m) (tp : 0 < τ) (hp : 0 < hm)
        (vp : 0 ≤ V)
    (xp : 0 ≤ vmax) (budget : τ * L ≤ m / 4) :
    (standardLaw s r v).real {w | WeightData r v w sl u target l η ε m V L τ hm vmax ∧
      remainderDot r w sl u target l η ε < m / 4} ≤ V / (m / 2) ^ 2 + 4 * vmax / (τ ^ 2 * hm) :=
  mlp_matrix_bound r v l _ (weight_event_measurable r v sl u target l η ε m V L τ hm vmax (m / 4))
    fun θ fixed ↦ weight_dot_fixed r v θ sl u target l (fun j ↦
        (congrFun fixed (.upBias l j)).symm)
      hr he mp tp hp vp xp budget

end JaxHPLean.Transformer.BranchSignal
