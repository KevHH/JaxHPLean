/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.InitializationLaw
public import JaxHPLean.CompleteP.Model.GroupResponse

/-! Second-moment estimates for the actual causal attention and squared-ReLU
residuals at standard initialization. The input and skip reference can be
arbitrary when the block weights are fresh. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer
open MeasureTheory ProbabilityTheory
open scoped NNReal

/-- A positive base variance gives every hidden matrix entry positive variance. -/
theorem hiddenVariance_pos (r : Recipe) (s : Shape) {v : ℝ≥0} (hv : 0 < v) :
    0 < hiddenVariance r s v :=
  mul_pos hv (Real.toNNReal_pos.mpr (one_div_pos.mpr (widthRatio_pos r s)))

/-- Hidden entry variance times fan-in stays constant when width changes. -/
theorem fan_variance (r : Recipe) (s : Shape) (v : ℝ≥0) :
    (hiddenVariance r s v : ℝ) * Fintype.card (Channel s) = (v : ℝ) * r.baseWidth := by
  have w : 0 ≤ widthRatio r s := (widthRatio_pos r s).le
  rw [hiddenVariance, CompleteP.multiplier, NNReal.coe_mul,
    Real.coe_toNNReal _ (by positivity), ← mul_div_assoc, mul_one]
  simp [widthRatio, Channel]
  field_simp

/-- Marks the outgoing matrix of each residual branch: the MLP down projection and the attention
output projection. `projected_residual_bounds` redraws these entries, which the branch's hidden
activations do not depend on. -/
def outgoing {s : Shape} : Parameter s → Bool
  | .down .. | .attn _ .out .. => true
  | _ => false

theorem norm_variance {s : Shape} (r : Recipe) (v : ℝ≥0) (site : NormSite s)
    (x : Channel s → ℝ) :
    let z := normalize r (initialized 0) site x
    ((hiddenVariance r s v * (∑ i, z i ^ 2).toNNReal : ℝ≥0) : ℝ) ≤ v * r.baseWidth := by
  dsimp only
  rw [NNReal.coe_mul, Real.coe_toNNReal _ (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _),
      ← fan_variance r s v]
  exact mul_le_mul_of_nonneg_left (normalize_sum_sq_le r _ site (fun _ ↦ rfl) (fun _ ↦ rfl) x)
    (hiddenVariance r s v).2

/-- For every causal score vector, even one dependent on the values. -/
theorem attend_sq_le_sum {T : ℕ} (t : Fin T) (score value : Fin T → ℝ) :
    attend t score value ^ 2 ≤ ∑ k, value k ^ 2 := by
  let S := ∑ k, value k ^ 2
  let P := Finset.univ.filter (· ≤ t)
  have nonneg : 0 ≤ S := Finset.sum_nonneg fun _ _ ↦ sq_nonneg _
  have bound (k) : |value k| ≤ Real.sqrt S := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt (Finset.single_le_sum (fun k _ ↦
        sq_nonneg (value k)) (Finset.mem_univ k))
  have h : |∑ k ∈ P, Real.exp (score k) * value k| ≤
      (∑ k ∈ P, Real.exp (score k)) * Real.sqrt S := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun k _ ↦ by
      rw [abs_mul, abs_of_pos (Real.exp_pos _)]
      exact mul_le_mul_of_nonneg_left (bound k) (Real.exp_pos _).le
  have ha : |attend t score value| ≤ Real.sqrt S := by
    rw [attend, abs_div, abs_of_pos (partition_pos t score), div_le_iff₀ (partition_pos t score),
        mul_comm]
    exact h
  simpa [Real.sq_sqrt nonneg, sq_abs] using pow_le_pow_left₀ (abs_nonneg _) ha 2

theorem mlp_init_bounds {s : Shape} {T : ℕ} (r : Recipe) (v : ℝ≥0) (l : Layer s)
    (sl : Fin s.heads → ℝ) (x : Stream s T) (t : Fin T) (i : Channel s) (b a : ℝ) :
    let K := (v : ℝ) * r.baseWidth
    MeanBounds (standardLaw s r v)
      (fun θ ↦ (b + a * rawBranch r (.mlp l) (initialized θ) sl x t i) ^ 2)
      (b ^ 2) (b ^ 2 + a ^ 2 * (6 * K ^ 3)) := by
  let u := hiddenVariance r s v
  let z := normalize r (initialized 0) (.mlp l) (x t)
  let y := fun (θ : Weights s) (j : Hidden s) ↦ relu (∑ k, z k * θ (.up l j k)) ^ 2
  let K := (v : ℝ) * r.baseWidth
  let B := 3 * K ^ 2 / 2
  have mom (j : Hidden s) : MeanBounds (standardLaw s r v) (fun θ ↦ y θ j ^ 2) 0 B := by
    have law := init_dot_law r v u (Parameter.up l j)
        (fun _ _ h ↦ by simpa using h) (fun _ ↦ rfl) z
    have h := mean_comp law (gaussian_relu_fourth _)
    change HasMean _ (fun θ : Weights s ↦ relu (∑ k, z k * θ (.up l j k)) ^ 4) _ at h
    have hv := norm_variance r v (.mlp l) (x t)
    have le := pow_le_pow_left₀ (NNReal.coe_nonneg _) hv 2
    simp only [y, ← pow_mul]
    exact ⟨h.1, h.2.ge.trans' (by positivity), h.2.le.trans (div_le_div_of_nonneg_right
      (mul_le_mul_of_nonneg_left le (by norm_num : (0 : ℝ) ≤ 3)) (by norm_num))⟩
  have h := projected_residual_bounds r v u (Parameter.down l i) (fun _ _ h ↦ by simpa using h)
    (fun _ ↦ rfl) outgoing (fun _ ↦ rfl) y (by dsimp [y, relu]; fun_prop)
    (fun _ _ ↦ rfl) B b a mom
  have upper : b ^ 2 + a ^ 2 * u * (Fintype.card (Hidden s) * B) = b ^ 2 + a ^ 2 * (6 * K ^ 3) := by
    rw [hidden_card]
    have hu : (u : ℝ) * Fintype.card (Channel s) = K := fan_variance r s v
    dsimp only [B]
    linear_combination 6 * a ^ 2 * K ^ 2 * hu
  rw [upper] at h
  simpa [rawBranch, mlp, affine, initialized, y, z, normalize, mul_comm] using h

/-- At standard initialization, the attention branch at channel `i`, scaled by `a` and shifted
by `b`, has second moment between `b²` and `b² + a² T K²`, where `K = v N₀`. The output
projection is a fresh Gaussian row, independent of the head values. Each value coordinate has
expected square at most `K`, and the causal softmax mixes at most `T` of them
(`attend_sq_le_sum`). The input stream `x` is arbitrary. -/
theorem attention_init_bounds {s : Shape} {T : ℕ} (r : Recipe) (v : ℝ≥0) (l : Layer s)
    (sl : Fin s.heads → ℝ) (x : Stream s T) (t : Fin T) (i : Channel s) (b a : ℝ) :
    let K := (v : ℝ) * r.baseWidth
    MeanBounds (standardLaw s r v)
      (fun θ ↦ (b + a * rawBranch r (.attention l) (initialized θ) sl x t i) ^ 2)
      (b ^ 2) (b ^ 2 + a ^ 2 * (T * K ^ 2)) := by
  let μ := standardLaw s r v
  let u := hiddenVariance r s v
  let K := (v : ℝ) * r.baseWidth
  let z := fun k ↦ normalize r (initialized 0) (.attention l) (x k)
  let value := fun (θ : Weights s) k ↦ project (initialized θ) l .value (z k)
  let y := fun (θ : Weights s) ↦ headValue sl t (project (initialized θ) l .query (z t))
    (fun k ↦ project (initialized θ) l .key (z k)) (value θ)
  have my : Measurable y := by
    apply Measurable.of_eval
    intro j
    simp only [y, value, headValue, attend, project, affine, initialized]
    fun_prop
  have row (j : Channel s) (k : Fin T) : MeanBounds μ (fun θ ↦ value θ k j ^ 2) 0 K := by
    have law := init_dot_law r v u (Parameter.attn l .value j) (fun _ _ h ↦ by simpa using h)
      (fun _ ↦ rfl) (z k)
    have h := mean_comp law (mean_affine_sq 0 1 _)
    have he : HasMean μ (fun θ ↦ value θ k j ^ 2) ((u : ℝ) * ∑ i, (z k i) ^ 2) := by
      simpa [Function.comp_def, value, project, affine, initialized, mul_comm,
        Real.coe_toNNReal _ (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _)] using h
    have hv := norm_variance r v (.attention l) (x k)
    simp only [NNReal.coe_mul, Real.coe_toNNReal _ (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _)] at hv
    exact ⟨he.1, integral_nonneg fun _ ↦ sq_nonneg _, he.2.le.trans hv⟩
  have mom (j : Channel s) : MeanBounds μ (fun θ ↦ y θ j ^ 2) 0 (T * K) := by
    have upper (θ) : y θ j ^ 2 ≤ ∑ k, value θ k j ^ 2 := attend_sq_le_sum t _ _
    have int := integrable_finsetSum Finset.univ fun k _ ↦ (row j k).integrable
    have iy : Integrable (fun θ ↦ y θ j ^ 2) μ := int.mono' (by fun_prop)
      (.of_forall fun θ ↦
          by simpa only [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg (y θ j))] using upper θ)
    refine ⟨iy, integral_nonneg fun _ ↦ sq_nonneg _, (integral_mono iy int upper).trans ?_⟩
    rw [integral_finsetSum _ (fun k _ ↦ (row j k).integrable)]
    simpa using Finset.sum_le_sum (s := Finset.univ) (fun k _ ↦ (row j k).upper)
  have h := projected_residual_bounds r v u (Parameter.attn l .out i)
      (fun _ _ h ↦ by simpa using h)
    (fun _ ↦ rfl) outgoing (fun _ ↦ rfl) y my (fun _ _ ↦ rfl) (T * K) b a mom
  have upper : b ^ 2 + a ^ 2 * u * (Fintype.card (Channel s) * (T * K)) = b ^ 2 + a ^ 2 *
      (T * K ^ 2) := by
    have hu : (u : ℝ) * Fintype.card (Channel s) = K := fan_variance r s v
    linear_combination a ^ 2 * T * K * hu
  rw [upper] at h
  simpa [rawBranch, attention, project, affine, y, value, z, normalize, initialized,
      mul_comm] using! h

end JaxHPLean.Transformer
