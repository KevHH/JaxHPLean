/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.DirectionalGradient
public import JaxHPLean.CompleteP.MLP.MLPRemainder

/-! Gate-weighted backward error at an interior MLP. A down column and its
associated incoming gate are known at the selected layer. Testing along
their product retains the 1/N variance of each output weight. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory Filter Set
open scoped NNReal Topology
variable {h d L : ℕ+}
local notation "S" => binaryShape h d L

private def initialGate (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (l : Layer S) (j : Hidden S)
    (θ : Weights S) :=
  let x := incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
  ∑ i, normalize r (initialized 0) (.mlp l) x i * θ (.up l j i)

private theorem gate_meas (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (l : Layer S) (j : Hidden S) :
    Measurable (initialGate r sl u l j) := by
  have mx := streamAt_measurable r sl (fun _ : Fin 1 ↦ u) (beforeGroup (.mlp l))
  have m (i : Channel S) := (measurable_pi_apply i).comp ((measurable_pi_apply (0 : Fin 1)).comp mx)
  change Measurable (fun θ : Weights S ↦ ∑ i, normalize r (initialized 0) (.mlp l)
    (streamAt r θ sl (fun _ : Fin 1 ↦ u) (beforeGroup (.mlp l)) 0) i * θ (.up l j i))
  dsimp only [normalize, average]
  fun_prop

/-- The initial gate has second moment bounded by the variance times the base width. -/
private theorem gate_meanSquare (r : Recipe) (v : ℝ≥0) (sl : Fin h → ℝ) (u : Token S) (l : Layer S)
    (j : Hidden S) :
    MeanBounds (standardLaw S r v) (fun θ ↦ (initialGate r sl u l j θ) ^ 2) 0 ((v : ℝ) *
        r.baseWidth) := by
  let B := (v : ℝ) * r.baseWidth
  let pick := fun p : Parameter S ↦ decide (owner p = some (.mlp l))
  let x := fun θ ↦ incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
  let z := fun θ ↦ normalize r (initialized 0) (.mlp l) (x θ)
  let obs := fun θ ↦ (initialGate r sl u l j θ) ^ 2
  have bounds := refresh_bounds (marginal (s := S) r v (Measure.dirac 1)) pick obs (fun _ ↦ 0)
      (fun _ ↦ B)
    ((gate_meas r sl u l j).pow_const _) (fun _ ↦ sq_nonneg _) (integrable_const _)
        (integrable_const _) (by
      intro θ
      have fr (ζ) : x (refresh pick θ ζ) = x θ :=
          congrFun (incoming_congr r _ θ sl (fun _ : Fin 1 ↦ u) (.mlp l)
        (fun p hp ↦ by simp [refresh, pick, hp])) 0
      have eq : (fun ζ ↦ obs (refresh pick θ ζ)) = fun ζ ↦ (∑ i, z θ i * ζ (.up l j i)) ^ 2 := by
        funext ζ; change (∑ i, z (refresh pick θ ζ) i * refresh pick θ ζ (.up l j i)) ^ 2 = _
        have frozen : z (refresh pick θ ζ) = z θ := congrArg (normalize r (initialized 0) (.mlp l))
            (fr ζ)
        rw [frozen]
        simp [refresh, pick, owner]
      have law := init_dot_law r v (hiddenVariance r S v) (Parameter.up l j)
        (fun _ _ eq ↦ (Parameter.up.inj eq).2.2) (fun _ ↦ rfl) (z θ)
      have m := mean_comp law (mean_affine_sq 0 1 _)
      simp only [zero_add, one_mul, zero_pow (by decide : 2 ≠ 0), one_pow, Function.comp_def] at m
      rw [eq]
      exact ⟨m.1, integral_nonneg (fun _ ↦ sq_nonneg _),
          m.2.le.trans (norm_variance r v (.mlp l) (x θ))⟩)
  simpa only [integral_const, probReal_univ, one_smul] using bounds

private def gateColumn (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (l : Layer S) (j : Hidden S)
    (θ : Weights S) (i : Channel S) := initialGate r sl u l j θ * θ (.down l i j)

/-- The hidden variance scales the bound on the expected mean square of a gate column. -/
private theorem gate_column_meanSquare (r : Recipe) (v : ℝ≥0) (sl : Fin h → ℝ) (u : Token S)
    (l : Layer S) (j : Hidden S) :
    MeanBounds (standardLaw S r v) (fun θ ↦ meanSquare (gateColumn r sl u l j θ)) 0
      ((hiddenVariance r S v : ℝ) * ((v : ℝ) * r.baseWidth)) := by
  let B := (v : ℝ) * r.baseWidth
  let σ := hiddenVariance r S v
  have mom := gate_meanSquare r v sl u l j
  have one (i : Channel S) : MeanBounds (standardLaw S r v)
      (fun θ ↦ (gateColumn r sl u l j θ i) ^ 2) 0 ((σ : ℝ) * B) := by
    let sel := fun p : Parameter S ↦ decide (p = .down l i j)
    have h0 := projected_residual_bounds r v σ (fun _ : Fin 1 ↦ Parameter.down l i j)
      (fun _ _ _ ↦ Subsingleton.elim ..) (fun _ ↦ rfl) sel (fun _ ↦ by simp [sel])
      (fun θ (_ : Fin 1) ↦ initialGate r sl u l j θ)
          (Measurable.of_eval fun _ ↦ gate_meas r sl u l j)
      (by intro θ ζ; funext k
          have eq := incoming_congr r (refresh sel θ ζ) θ sl (fun _ : Fin 1 ↦ u) (.mlp l) (by
            intro p hp
            have ne : p ≠ .down l i j := fun e ↦ hp (e ▸ rfl)
            simp [refresh, sel, ne])
          simp only [initialGate, eq, refresh, sel, reduceCtorEq, decide_false, ite_false])
      B 0 1 (fun _ ↦ mom)
    simpa only [Fin.sum_univ_one, gateColumn, zero_add, one_mul,
        zero_pow (by decide : 2 ≠ 0), one_pow,
      Fintype.card_fin, Nat.cast_one] using h0
  have num := integrable_finsetSum Finset.univ fun i _ ↦ (one i).integrable
  refine ⟨num.div_const _, integral_nonneg (fun _ ↦
      div_nonneg (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _) (Nat.cast_nonneg _)), ?_⟩
  rw [show (fun θ ↦ meanSquare (gateColumn r sl u l j θ)) =
      (fun θ ↦ (∑ i, (gateColumn r sl u l j θ i) ^ 2) / (Fintype.card (Channel S) : ℝ)) from rfl,
    integral_div, integral_finsetSum _ (fun i _ ↦ (one i).integrable)]
  apply (div_le_iff₀' (Nat.cast_pos.mpr Fintype.card_pos : (0 : ℝ) < Fintype.card (Channel S))).mpr
  simpa only [Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul] using Finset.sum_le_sum (s := Finset.univ) (fun i _ ↦ (one i).upper)

private theorem gate_uses_prefix (r : Recipe) (sl : Fin h → ℝ) (u : Token S) (l : Layer S)
    (j : Hidden S) :
    UsesPrefix u (.mlp l) (gateColumn r sl u l j) := by
  intro θ ζ emb past
  have x := stream_congr r θ ζ sl (fun _ : Fin 1 ↦ u) (beforeGroup (.mlp l)) (fun _ ↦ emb)
    (fun b hb ↦ past b (List.mem_append_left _ hb))
  have owned := past (.mlp l) (List.mem_append_right _ (List.mem_singleton_self _))
  funext i
  simp only [gateColumn, initialGate, incoming, x, fun k ↦ owned (.up l j k) rfl,
      owned (.down l i j) rfl]

/-- The gate-weighted change in the hidden backward signal, from the
final loss gradient to the selected MLP's actual loss gradient, has
mean-square expectation O(1/L) along every width-depth path. -/
theorem mlp_weighted_gradient_drift (r : Recipe) (v : ℝ≥0) (sl : Fin h → ℝ) (u : Token S)
    (l : Layer S) :
    let G := fun (θ : Weights S) i ↦ scaledBiasGrad r sl u (.mlp l) i θ
    let F := fun (θ : Weights S) i ↦ scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ
    let y := fun θ ↦ mlpPreactivation r θ l (incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0)
    let Δ := Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (L : ℝ)) - 1
    MeanBounds (standardLaw S r v) (fun θ ↦ meanSquare (fun j ↦ y θ j *
        downPull θ l (G θ - F θ) j)) 0
      ((4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps) * Δ * ((v : ℝ) * r.baseWidth) ^ 2) := by
  let B := (v : ℝ) * r.baseWidth
  let Δ := Real.exp (2 * r.baseDepth ^ 2 * maxCost r v / (L : ℝ)) - 1
  let C := (4 * (v : ℝ) * r.baseWidth ^ 2 / r.normEps) * Δ
  let N := (Fintype.card (Channel S) : ℝ)
  let x := fun θ ↦ incoming r θ sl (fun _ : Fin 1 ↦ u) (.mlp l) 0
  let y := fun θ ↦ mlpPreactivation r θ l (x θ)
  let G := fun (θ : Weights S) i ↦ scaledBiasGrad r sl u (.mlp l) i θ
  let F := fun (θ : Weights S) i ↦ scaledBiasGrad r sl u (.mlp (finalLayer S)) i θ
  have cp : 0 ≤ C := by
    have pos : 0 ≤ maxCost r v := div_nonneg ((sq_nonneg _).trans (le_max_left ..)) r.normEps_pos.le
    have hΔ : 0 ≤ Δ := sub_nonneg.mpr (Real.one_le_exp (by positivity))
    dsimp only [C]; positivity [r.normEps_pos]
  have each (j : Hidden S) : MeanBounds (standardLaw S r v)
      (fun θ ↦ (y θ j * downPull θ l (G θ - F θ) j) ^ 2) 0 (C * B ^ 2) := by
    let w := gateColumn r sl u l j
    have e := gate_column_meanSquare r v sl u l j
    have bound := gradient_direction_drift r v sl u (.mlp l) w
      (Measurable.of_eval fun i ↦ (gate_meas r sl u l j).mul (measurable_pi_apply _))
          (gate_uses_prefix r sl u l j) e.integrable
    have eq : (fun θ ↦ (y θ j * downPull θ l (G θ - F θ) j) ^ 2) =ᵐ[standardLaw S r v]
        (fun θ ↦ (∑ i, w θ i * (G θ i - F θ i)) ^ 2) := by
      filter_upwards [initialized_ae S r v] with θ fixed
      have gate : y θ j = initialGate r sl u l j θ := by
        have norm (i) : normalize r θ (.mlp l) (x θ) i = normalize r (initialized 0) (.mlp l)
            (x θ) i := by
          unfold normalize
          rw [← congrFun fixed (.gain (.mlp l) i), ← congrFun fixed (.shift (.mlp l) i)]; rfl
        simp only [y, mlpPreactivation, affine, norm, ← congrFun fixed (.upBias l j), initialized,
            zero_add, initialGate]
        exact Finset.sum_congr rfl fun i _ ↦ mul_comm ..
      rw [gate]
      simp only [downPull, Pi.sub_apply, Finset.mul_sum, w, gateColumn]
      congr 1
      exact Finset.sum_congr rfl fun i _ ↦ by ring
    refine ⟨bound.integrable.congr eq.symm, (integral_congr_ae eq).symm ▸ bound.lower, ?_⟩
    rw [integral_congr_ae eq]
    apply bound.upper.trans (mul_le_mul_of_nonneg_left _ cp)
    apply (mul_le_mul_of_nonneg_left e.upper (Nat.cast_nonneg _)).trans_eq
    have fan := fan_variance r S v
    change N * ((hiddenVariance r S v : ℝ) * B) = B ^ 2
    change (hiddenVariance r S v : ℝ) * N = B at fan
    linear_combination B * fan
  have int := integrable_finsetSum Finset.univ (fun j _ ↦ (each j).integrable)
  refine ⟨int.div_const _, integral_nonneg (fun _ ↦
      div_nonneg (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _) (Nat.cast_nonneg _)), ?_⟩
  change (∫ θ, (∑ j, (y θ j * downPull θ l (G θ - F θ) j) ^ 2) /
      (Fintype.card (Hidden S) : ℝ) ∂standardLaw S r v) ≤ C * B ^ 2
  rw [integral_div, integral_finsetSum _ fun j _ ↦ (each j).integrable]
  apply (div_le_iff₀' (Nat.cast_pos.mpr Fintype.card_pos : (0 : ℝ) < Fintype.card (Hidden S))).mpr
  simpa only [Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul] using Finset.sum_le_sum (s := Finset.univ) (fun j _ ↦ (each j).upper)

end JaxHPLean.Transformer.BranchSignal
