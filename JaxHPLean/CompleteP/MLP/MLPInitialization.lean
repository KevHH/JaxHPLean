/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.MLP.MLPRemainder
public import JaxHPLean.CompleteP.Signal.Incoming
public import JaxHPLean.CompleteP.Model.BinaryHead
public import JaxHPLean.Foundations.SampleMean

/-! Empirical moments of the actual MLP hidden preactivations and of
down-projection columns tested against a readout row. The arriving stream
may be random since it only uses earlier residual branches. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set GaussianMatrix
open scoped NNReal Topology

/-- The standard one-dimensional normal law `N(0, 1)`. -/
abbrev normal := gaussianReal 0 1
/-- The eighth power, as the function whose `normal` mean enters `eighthCap`. -/
def eighth (x : ℝ) := x ^ 8

/-- A shape-independent moment cap from a standard one-dimensional normal. -/
def eighthCap (V : ℝ) := V ^ 4 * ((∫ x, eighth x ∂normal) + 1)

theorem eighthCap_nonneg (V : ℝ) : 0 ≤ eighthCap V :=
  mul_nonneg (by positivity)
    (add_nonneg (integral_nonneg fun z ↦ by unfold eighth; positivity) zero_le_one)

/-- Chebyshev for the empirical eighth moment of `n` iid `N(0, v)` coordinates. For any
`V ≥ v`, their average eighth power exceeds `eighthCap V` with probability at most the variance of
`x⁸` under `normal`, divided by `n`. -/
theorem empirical_eighth {ι Ω : Type*} [Fintype ι] [Nonempty ι] [MeasurableSpace Ω]
    (μ : Measure Ω) (X : Ω → ι → ℝ) (v : ℝ≥0) (law :
        HasLaw X (Measure.pi fun _ ↦ gaussianReal 0 v) μ)
    {V : ℝ} (cap : (v : ℝ) ≤ V) :
    μ.real {ω | eighthCap V < average (fun i ↦ (X ω i) ^ 8)} ≤ variance eighth normal /
        Fintype.card ι := by
  let ν := Measure.pi fun _ : ι ↦ normal
  let M := ∫ z, eighth z ∂normal
  have lp : MemLp eighth 2 normal := by
    apply (memLp_two_iff_integrable_sq (by unfold eighth; fun_prop)).2
    simpa only [eighth, Real.norm_eq_abs, abs_pow, ← pow_mul,
        show 8 * 2 = 16 by decide, Even.pow_abs (by decide : Even 16)] using!
      (memLp_id_gaussianReal (μ := 0) (v := 1) 16).integrable_norm_pow' (p := 16)
  let Y := fun (i : ι) (z : ι → ℝ) ↦ eighth (z i)
  have Yi (i) : MemLp (Y i) 2 ν := lp.comp_measurePreserving (measurePreserving_eval _ i)
  have mean (i) : (∫ z, Y i z ∂ν) = M :=
      (measurePreserving_eval (fun _ : ι ↦ normal) i).hasLaw.integral_comp lp.aestronglyMeasurable
  have var : variance (∑ i, Y i) ν = (Fintype.card ι : ℝ) * variance eighth normal := by
    simpa only [Y, ν, Finset.sum_const, Finset.card_univ,
        nsmul_eq_mul] using variance_sum_pi (ι := ι) (fun _ ↦ lp)
  have mom := empirical_mse (μ := ν) Y Yi mean var
  let F := fun (z : ι → ℝ) ↦ average (fun i ↦ eighth (z i))
  have lim := mul_meas_ge_le_integral_of_nonneg (μ := ν) (f := fun z ↦ (F z - M) ^ 2)
    (.of_forall fun _ ↦ sq_nonneg _) mom.1 1
  rw [one_mul, mom.2] at lim
  have normalTail : ν.real {z | M + 1 < F z} ≤ variance eighth normal / Fintype.card ι := by
    apply (measureReal_mono (μ := ν) (s₂ := {z | 1 ≤ (F z - M) ^ 2}) _).trans lim
    intro z hit
    have diff : 1 ≤ F z - M := by change M + 1 < F z at hit; linarith
    simpa only [one_pow] using! pow_le_pow_left₀ zero_le_one diff 2
  let σ := Real.sqrt (v : ℝ)
  have scale : MeasurePreserving (fun z : ℝ ↦ σ * z) normal (gaussianReal 0 v) := by
    refine ⟨by fun_prop, ?_⟩
    rw [gaussianReal_map_const_mul, mul_zero, mul_one]
    congr 1
    exact NNReal.eq (Real.sq_sqrt v.coe_nonneg)
  have rows := (measurePreserving_pi (fun _ : ι ↦ normal) _ (fun _ ↦ scale)).hasLaw
  let bad := fun (z : ι → ℝ) ↦ eighthCap V < average (fun i ↦ (z i) ^ 8)
  have mb : MeasurableSet {z | bad z} :=
      measurableSet_lt measurable_const (by unfold average; fun_prop)
  rw [law.measureReal_eq (p := bad) mb, ← rows.measureReal_eq (p := bad) mb]
  apply (measureReal_mono (μ := ν) (s₂ := {z | M + 1 < F z}) _).trans normalTail
  intro z excess
  by_contra small
  have vv := pow_le_pow_left₀ v.coe_nonneg cap 4
  have bound := mul_le_mul vv (le_of_not_gt small) (show 0 ≤ F z from
    div_nonneg (Finset.sum_nonneg (fun _ _ ↦
        by unfold eighth; positivity)) (Nat.cast_nonneg _)) (by positivity : 0 ≤ V ^ 4)
  have scalePow : σ ^ 8 = (v : ℝ) ^ 4 :=
      by rw [show (8 : ℕ) = 2 * 4 by decide, pow_mul, Real.sq_sqrt v.coe_nonneg]
  change eighthCap V < average (fun i ↦ (σ * z i) ^ 8) at excess
  simp only [average, mul_pow, ← Finset.mul_sum, mul_div_assoc, scalePow] at excess
  exact (not_lt_of_ge bound) excess

/-- Variance of the eighth power of a standard normal. -/
def eighthVariance := variance eighth normal

theorem eighthCap_mono {u V : ℝ} (h0 : 0 ≤ u) (h : u ≤ V) : eighthCap u ≤ eighthCap V :=
  mul_le_mul_of_nonneg_right (pow_le_pow_left₀ h0 h 4)
    (add_nonneg (integral_nonneg fun z ↦ by unfold eighth; positivity) zero_le_one)

/-- Condition on a fresh rectangular matrix. The incoming vector may
depend on every parameter outside its refreshed group. -/
theorem fresh_projection_eighth {s : Shape} (r : Recipe) (v : ℝ≥0)
    (addr : Hidden s × Channel s → Parameter s) (inj : Function.Injective addr)
    (marg : ∀ ij, marginal r v (Measure.dirac 1) (addr ij) = gaussianReal 0 (hiddenVariance r s v))
    (pick : Parameter s → Bool) (picked : ∀ ij, pick (addr ij) = true)
    (z : Weights s → Channel s → ℝ) (meas : ∀ i, Measurable (fun θ ↦ z θ i))
    (freeze : ∀ θ ζ, z (refresh pick θ ζ) = z θ) :
    let u := hiddenVariance r s v
    let Y := fun (θ : Weights s) (j : Hidden s) ↦ ∑ i, z θ i * θ (addr (j, i))
    (standardLaw s r v).real {θ | eighthCap ((u : ℝ) * ∑ i, (z θ i) ^ 2) <
        average (fun j ↦ (Y θ j) ^ 8)} ≤
      eighthVariance / Fintype.card (Hidden s) := by
  classical
  let μ := standardLaw s r v
  let u := hiddenVariance r s v
  let bad := fun (x : Channel s → ℝ) ↦ {θ : Weights s |
    eighthCap ((u : ℝ) * ∑ i, (x i) ^ 2) < average (fun j ↦ (∑ i, x i * θ (addr (j, i))) ^ 8)}
  let U := {θ : Weights s | θ ∈ bad (z θ)}
  have mU : MeasurableSet U := by
    simp only [U, bad, mem_ofPred_eq]
    apply measurableSet_lt <;> dsimp only [eighthCap, average] <;> fun_prop
  have mb (x : Channel s → ℝ) : MeasurableSet (bad x) := by
    refine measurableSet_lt measurable_const ?_
    dsimp only [average]; fun_prop
  have init := init_laws s r v (Measure.dirac 1)
  have law : HasLaw (fun (θ : Weights s) ij ↦ θ (addr ij))
      (Measure.pi fun _ ↦ gaussianReal 0 u) μ :=
    (init.2.precomp inj).hasLaw_pi (fun ij ↦ (marg ij) ▸ init.1 (addr ij))
  have fixedTail (x : Channel s → ℝ) : μ.real (bad x) ≤
      eighthVariance / Fintype.card (Hidden s) := by
    have varEq : ((u * (∑ i, x i ^ 2).toNNReal : ℝ≥0) : ℝ) = (u : ℝ) * ∑ i, x i ^ 2 := by
      rw [NNReal.coe_mul, Real.coe_toNNReal _ (Finset.sum_nonneg fun i _ ↦ sq_nonneg _)]
    exact empirical_eighth μ _ _ (probe_law μ _ u law x) varEq.le
  let f := U.indicator (1 : Weights s → ℝ)
  have bounds := refresh_bounds (marginal (s := s) r v (Measure.dirac 1)) pick f
    (fun _ ↦ 0) (fun _ ↦ eighthVariance / Fintype.card (Hidden s)) (measurable_const.indicator mU)
    (fun θ ↦ Set.indicator_nonneg (fun _ _ ↦ zero_le_one) θ) (integrable_const _)
        (integrable_const _) (by
      intro θ
      have eq : (fun ζ ↦ f (refresh pick θ ζ)) = (bad (z θ)).indicator (1 : Weights s → ℝ) := by
        funext ζ
        have iff : refresh pick θ ζ ∈ U ↔ ζ ∈ bad (z θ) := by
          simp only [U, bad, mem_ofPred_eq, freeze, refresh, picked, ite_true]
        by_cases good : ζ ∈ bad (z θ)
        · simp only [f, Set.indicator_of_mem (iff.mpr good), Set.indicator_of_mem good,
            Pi.one_apply]
        · exact (Set.indicator_of_notMem (iff.not.mpr good) _).trans
            (Set.indicator_of_notMem good _).symm
      rw [eq]
      exact ⟨(integrable_const _).indicator (mb _),
          (integral_indicator_one (mb _)) ▸ measureReal_nonneg,
        (integral_indicator_one (mb _)) ▸ fixedTail _⟩)
  simpa only [f, integral_indicator_one mU, integral_const, probReal_univ,
      one_smul] using! bounds.upper

/-- At any token of a causal sequence, the true initial preactivations
at a preselected MLP have uniformly bounded empirical eighth moment with
failure O(1/N). The 4N rows share their actual incoming random stream. -/
theorem mlp_initial_eighth {s : Shape} {T : ℕ} (r : Recipe) (v : ℝ≥0) (sl : Fin s.heads → ℝ)
    (tokens : Fin T → Token s) (l : Layer s) (t : Fin T) :
    let x := fun θ ↦ incoming r θ sl tokens (.mlp l) t
    (standardLaw s r v).real {θ | eighthCap ((v : ℝ) * r.baseWidth) <
      average (fun j ↦ (mlpPreactivation r θ l (x θ) j) ^ 8)} ≤ eighthVariance /
          Fintype.card (Hidden s) := by
  let x := fun θ ↦ incoming r θ sl tokens (.mlp l) t
  let z := fun θ ↦ normalize r (initialized 0) (.mlp l) (x θ)
  let pick := fun p : Parameter s ↦ decide (owner p = some (.mlp l))
  let addr := fun ij : Hidden s × Channel s ↦ Parameter.up l ij.1 ij.2
  have mx := streamAt_measurable r sl tokens (beforeGroup (.mlp l))
  have mz (i : Channel s) : Measurable (fun θ ↦ z θ i) := by
    have xi (j : Channel s) : Measurable (fun θ ↦ x θ j) :=
      (measurable_pi_apply _).comp ((measurable_pi_apply _).comp mx)
    dsimp only [z, normalize, average]; fun_prop
  have frozen (θ ζ) : z (refresh pick θ ζ) = z θ := by
    have eq := incoming_congr r (refresh pick θ ζ) θ sl tokens (.mlp l)
        (fun p ne ↦ by simp [refresh, pick, ne])
    exact congrArg (fun y : Stream s T ↦ normalize r (initialized 0) (.mlp l) (y t)) eq
  have tail := fresh_projection_eighth r v addr (fun a b h ↦
      Prod.ext (Parameter.up.inj h).2.1 (Parameter.up.inj h).2.2)
    (fun _ ↦ rfl) pick (fun _ ↦ by simp [addr, pick, owner]) z mz frozen
  apply (ENNReal.toReal_mono (measure_ne_top (standardLaw s r v) _) (measure_mono_ae ?_)).trans tail
  filter_upwards [initialized_ae s r v] with θ fixed
  intro fail
  have var := norm_variance r v (.mlp l) (x θ)
  dsimp only at var
  rw [NNReal.coe_mul, Real.coe_toNNReal _ (Finset.sum_nonneg fun i _ ↦ sq_nonneg _)] at var
  have same (i) : normalize r θ (.mlp l) (x θ) i = z θ i := by
    unfold normalize
    dsimp only
    rw [← congrFun fixed (.gain (.mlp l) i), ← congrFun fixed (.shift (.mlp l) i)]; rfl
  have pre (j) : mlpPreactivation r θ l (x θ) j = ∑ i, z θ i * θ (addr (j, i)) := by
    simp only [mlpPreactivation, affine, same, ← congrFun fixed (.upBias l j), initialized,
        zero_add, addr]
    simp only [mul_comm]
  change eighthCap ((v : ℝ) * r.baseWidth) <
      average (fun j ↦ (mlpPreactivation r θ l (x θ) j) ^ 8) at fail
  change eighthCap _ < average _
  simpa only [pre] using lt_of_le_of_lt (eighthCap_mono (by positivity) var) fail

/-- Along shapes whose channel count grows without bound, the failure bound
`eighthVariance / H` of the eighth-moment estimates tends to zero, where `H = 4N` is the hidden
width. -/
theorem eighth_bound_tendsto {s : ℕ → Shape}
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (s k)) : ℝ)) atTop atTop) :
    Tendsto (fun k ↦ eighthVariance / (Fintype.card (Hidden (s k)) : ℝ)) atTop (𝓝 0) := by
  simp_rw [hidden_card]
  exact tendsto_const_nhds.div_atTop (wide.const_mul_atTop (by norm_num))

/-- Along shapes whose channel count grows without bound, the probability that the initial
preactivations at a preselected MLP have empirical eighth moment above the cap of
`mlp_initial_eighth` tends to zero. -/
theorem mlp_initial_eighth_tendsto (r : Recipe) (v : ℝ≥0) {s : ℕ → Shape}
    (wide : Tendsto (fun k ↦ (Fintype.card (Channel (s k)) : ℝ)) atTop atTop)
    (sl : (k : ℕ) → Fin (s k).heads → ℝ) (u : (k : ℕ) → Token (s k))
    (l : (k : ℕ) → Layer (s k)) :
    Tendsto (fun k ↦ (standardLaw (s k) r v).real {θ | eighthCap ((v : ℝ) * r.baseWidth) <
      average (fun j ↦ (mlpPreactivation r θ (l k)
        (incoming r θ (sl k) (fun _ : Fin 1 ↦ u k) (.mlp (l k)) 0) j) ^ 8)}) atTop (𝓝 0) :=
  squeeze_zero (fun _ ↦ measureReal_nonneg)
    (fun k ↦ mlp_initial_eighth r v (sl k) (fun _ : Fin 1 ↦ u k) (l k) 0)
    (eighth_bound_tendsto wide)

/-- The transposed initial down matrix applied to the binary readout
contrast has bounded empirical eighth moment at its observed variance
scale. Its hidden coordinates need not be independent unconditionally. -/
theorem mlp_down_contrast_eighth {h d L : ℕ+} (r : Recipe) (v : ℝ≥0) (l : Fin L) :
    let s := binaryShape h d L
    let q := fun (θ : Weights s) (j : Hidden s) ↦ ∑ i, classDifference θ i * θ (.down l i j)
    (standardLaw s r v).real {θ | eighthCap ((v : ℝ) * r.baseWidth *
        meanSquare (classDifference θ)) <
      average (fun j ↦ (q θ j) ^ 8)} ≤ eighthVariance / Fintype.card (Hidden s) := by
  let s := binaryShape h d L
  let pick : Parameter s → Bool := fun p ↦ match p with | .down .. => true | _ => false
  let addr := fun ij : Hidden s × Channel s ↦ Parameter.down l ij.2 ij.1
  have tail := fresh_projection_eighth r v addr (fun a b h ↦
      Prod.ext (Parameter.down.inj h).2.2 (Parameter.down.inj h).2.1)
    (fun _ ↦ rfl) pick (fun _ ↦ rfl) classDifference (fun i ↦
        by unfold classDifference; fun_prop) (fun _ _ ↦ rfl)
  have eq (θ : Weights s) : (hiddenVariance r s v : ℝ) * (∑ i, classDifference θ i ^ 2) =
      (v : ℝ) * r.baseWidth * meanSquare (classDifference θ) := by
    rw [← fan_variance r s v]
    dsimp only [meanSquare, average]
    field_simp
    rfl
  apply (measureReal_mono (μ := standardLaw s r v) _).trans tail
  intro θ large
  change eighthCap ((hiddenVariance r s v : ℝ) * ∑ i, classDifference θ i ^ 2) < _
  rwa [eq]

end JaxHPLean.Transformer.BranchSignal
