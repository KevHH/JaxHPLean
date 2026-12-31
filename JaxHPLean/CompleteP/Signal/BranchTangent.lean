/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Signal.BranchSignal
public import JaxHPLean.CompleteP.Model.LayerNorm

/-! Second moments of actual input derivatives of single-token transformer
branches at standard initialization. The squared ReLU and its derivative
use the same Gaussian up-projection. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.BranchSignal
open MeasureTheory ProbabilityTheory
open scoped NNReal
variable {s : Shape}

/-- For centered Gaussians `X` and `Y` of variances `a` and `b`, not necessarily independent,
the second moment of `2 relu(X) Y` is at most `12 a b`. This is the squared-ReLU derivative at
`X` times `Y`. By Cauchy–Schwarz the moment is at most `4 √(𝔼 X⁴ 𝔼 Y⁴) = 12 a b`. -/
private theorem product_bound {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {X Y : Ω → ℝ} {a b : ℝ≥0} (hx : HasLaw X (gaussianReal 0 a) μ)
        (hy : HasLaw Y (gaussianReal 0 b) μ) :
    MeanBounds μ (fun ω ↦ (2 * relu (X ω) * Y ω) ^ 2) 0 (12 * (a : ℝ) * b) := by
  have fourth (v : ℝ≥0) : HasMean (gaussianReal 0 v) (fun t ↦ t ^ 4) (3 * (v : ℝ) ^ 2) := by
    refine ⟨?_, gaussian_fourth_moment v⟩
    simpa [Real.norm_eq_abs, Even.pow_abs (by decide : Even 4)] using
      (memLp_id_gaussianReal (μ := 0) (v := v) 4).integrable_norm_pow' (p := 4)
  let f := fun ω ↦ X ω ^ 2
  let g := fun ω ↦ Y ω ^ 2
  have mx := mean_comp hx (fourth a)
  have my := mean_comp hy (fourth b)
  have lp (Z : Ω → ℝ) {v : ℝ≥0} (law : HasLaw Z (gaussianReal 0 v) μ) :
      MemLp (fun ω ↦ Z ω ^ 2) 2 μ := by
    apply (memLp_two_iff_integrable_sq (law.aemeasurable.pow_const 2).aestronglyMeasurable).mpr
    simpa only [← pow_mul, Function.comp_def] using (mean_comp law (fourth v)).1
  have lf : MemLp f 2 μ := lp X hx
  have lg : MemLp g 2 μ := lp Y hy
  have bound := integral_mul_le_Lp_mul_Lq_of_nonneg (μ := μ) Real.HolderConjugate.two_two
    (f := f) (g := g) (.of_forall fun _ ↦ sq_nonneg _) (.of_forall fun _ ↦ sq_nonneg _)
    (by simpa using lf) (by simpa using lg)
  have root (v : ℝ≥0) : Real.sqrt (3 * (v : ℝ) ^ 2) = Real.sqrt 3 * v := by
    rw [Real.sqrt_mul (by norm_num), Real.sqrt_sq (by positivity)]
  norm_num only [one_div, ← Real.sqrt_eq_rpow, Real.rpow_two, f, g, ← pow_mul] at bound
  change (∫ ω, f ω * g ω ∂μ) ≤ Real.sqrt (∫ ω, (X ω) ^ 4 ∂μ) *
      Real.sqrt (∫ ω, (Y ω) ^ 4 ∂μ) at bound
  have ex : (∫ ω, (X ω) ^ 4 ∂μ) = 3 * (a : ℝ) ^ 2 := mx.2
  have ey : (∫ ω, (Y ω) ^ 4 ∂μ) = 3 * (b : ℝ) ^ 2 := my.2
  rw [ex, ey, root, root] at bound
  have upper : Integrable (fun ω ↦ 4 * (f ω * g ω)) μ := (lf.integrable_mul lg).const_mul _
  have point (ω) : (2 * relu (X ω) * Y ω) ^ 2 ≤ 4 * (f ω * g ω) := by
    have hr : relu (X ω) ^ 2 ≤ (X ω) ^ 2 := by
      rcases le_total (X ω) 0 with h|h <;> simp [relu, max_eq_right h, max_eq_left h, sq_nonneg]
    dsimp [f, g]; nlinarith only [mul_le_mul_of_nonneg_right hr (sq_nonneg (Y ω))]
  have meas : AEStronglyMeasurable (fun ω ↦ (2 * relu (X ω) * Y ω) ^ 2) μ := by
    have mx := hx.aemeasurable
    have my := hy.aemeasurable
    unfold relu; fun_prop
  have dom := upper.mono' meas (.of_forall fun ω ↦ by
    simpa only [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg (2 * relu (X ω) * Y ω))] using point ω)
  refine ⟨dom, integral_nonneg (fun _ ↦ sq_nonneg _), (integral_mono dom upper point).trans ?_⟩
  rw [integral_const_mul]
  have factor : Real.sqrt 3 * (a : ℝ) * (Real.sqrt 3 * (b : ℝ)) = 3 * a * b := by
    linear_combination (a : ℝ) * b * Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)
  linarith only [bound, factor]

/-- The input derivative of a branch's hidden vector at initialization, at the incoming state
`x` in direction `u`. With `du` the derivative of the unit-gain LayerNorm, it is the value
projection of `du` for attention (one token, so softmax passes the value through), and the
squared-ReLU derivative `2 relu(W z) · (W du)` for the MLP. -/
def innerTangent (r : Recipe) (g : ResidualGroup s) (θ : Weights s) (x u : Channel s → ℝ) :
    Inputs g → ℝ :=
  let du := LayerNorm.push r.normEps x u
  match g with
  | .attention l => fun k ↦ ∑ i, du i * θ (.attn l .value k i)
  | .mlp l =>
    let z := normalize r (initialized 0) (.mlp l) x
    fun k ↦ 2 * relu (∑ i, z i * θ (.up l k i)) * ∑ i, du i * θ (.up l k i)

/-- Input derivative of the unscaled branch at a fixed incoming state and
direction, evaluated on the actual initialized projection matrices. -/
def rawTangent (r : Recipe) (g : ResidualGroup s) (θ : Weights s) (x u : Channel s → ℝ)
    (i : Channel s) :=
  ∑ k, innerTangent r g θ x u k * θ (outputRow g i k)

private theorem push_variance (r : Recipe) (v : ℝ≥0) (x u : Channel s → ℝ) :
    (hiddenVariance r s v * (∑ i, LayerNorm.push r.normEps x u i ^ 2).toNNReal : ℝ≥0) ≤
      (v : ℝ) * r.baseWidth * (meanSquare u / r.normEps) := by
  let N := (Fintype.card (Channel s) : ℝ)
  have npos : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have h := LayerNorm.push_meanSquare r.normEps_pos x u
  rw [← fan_variance r s v]
  have eq : (∑ i, LayerNorm.push r.normEps x u i ^ 2) = N *
      meanSquare (LayerNorm.push r.normEps x u) := by
    unfold meanSquare average; change _ = N * (_ / N); field_simp
  change ((hiddenVariance r s v * (∑ i, LayerNorm.push r.normEps x u i ^ 2).toNNReal : ℝ≥0) : ℝ) ≤ _
  rw [NNReal.coe_mul, Real.coe_toNNReal _ (Finset.sum_nonneg fun _ _ ↦ sq_nonneg _), eq, mul_assoc]
  gcongr

/-- Along the input line `x + a u`, the unscaled one-token branch at initialized weights has
derivative `rawTangent r g θ x u i` at `a = 0`: the LayerNorm moves along its derivative, the
hidden vector along `innerTangent`, and the outgoing row is applied to that. -/
theorem rawTangent_deriv (r : Recipe) (g : ResidualGroup s) (θ : Weights s) (sl : Fin s.heads → ℝ)
    (x u : Channel s → ℝ) (i : Channel s) :
    HasDerivAt (fun a ↦ rawBranch r g (initialized θ) sl (fun (_ : Fin 1) k ↦ x k + a * u k) 0 i)
      (rawTangent r g θ x u i) 0 := by
  let du := LayerNorm.push r.normEps x u
  have dn (site : NormSite s) (k : Channel s) := LayerNorm.normalize_line r (initialized θ) site
    (fun _ ↦ rfl) (fun _ ↦ rfl) x u k
  have linear (site : NormSite s) (w : Channel s → ℝ) : HasDerivAt
      (fun a : ℝ ↦ ∑ k, w k * normalize r (initialized θ) site (fun j ↦ x j + a * u j) k)
      (∑ k, du k * w k) 0 := by
    simpa only [mul_comm (du _) _, du] using
      (HasDerivAt.fun_sum (u := Finset.univ) (fun k _ ↦ (dn site k).const_mul (w k)))
  cases g with
  | attention l =>
    have dv (k : Channel s) := linear (.attention l) (fun j ↦ θ (.attn l .value k j))
    have out := HasDerivAt.fun_sum (u := Finset.univ) fun k _ ↦
        (dv k).const_mul (θ (.attn l .out i k))
    simpa only [rawBranch, attention, project, headValue, attend_first, affine, initialized,
      zero_add, rawTangent, innerTangent, outputRow, du, fun k ↦ mul_comm (θ (.attn l .out i k))
        (∑ j, LayerNorm.push r.normEps x u j * θ (.attn l .value k j))] using out
  | mlp l =>
    let z := normalize r (initialized 0) (.mlp l) x
    have hidden (k : Hidden s) := linear (.mlp l) (fun j ↦ θ (.up l k j))
    let pre := fun (a : ℝ) (k : Hidden s) ↦ ∑ j, θ (.up l k j) *
      normalize r (initialized θ) (.mlp l) (fun c ↦ x c + a * u c) j
    have at0 (k) : pre 0 k = ∑ j, z j * θ (.up l k j) := by
      simp only [pre, zero_mul, add_zero]; simp only [z, normalize, initialized, mul_comm]
    have act (k) :
        HasDerivAt (fun a ↦ relu (pre a k) ^ 2) (innerTangent r (.mlp l) θ x u k) 0 := by
      have ch := (reluSq_deriv (pre 0 k)).comp 0 (hidden k)
      simpa only [at0] using! ch
    have out := HasDerivAt.fun_sum (u := Finset.univ) fun k _ ↦ (act k).const_mul (θ (.down l i k))
    simpa only [rawBranch, mlp, affine, initialized, zero_add, rawTangent, outputRow, pre,
        mul_comm (innerTangent ..) _] using out

/-- At initialization, a bound on the expected square of each coordinate of a branch's input
derivative, per unit mean square of the input direction: `K² / ε` for attention and `48 K³ / ε`
for the MLP, where `K = v N₀` and `ε` is the LayerNorm epsilon (`rawTangent_bounds`). -/
def tangentCost (r : Recipe) (v : ℝ≥0) (g : ResidualGroup s) :=
  let K := (v : ℝ) * r.baseWidth
  (match g with | .attention _ => K ^ 2 | .mlp _ => 48 * K ^ 3) / r.normEps

/-- The skip reference b and residual multiplier a can be arbitrary. Fresh
Gaussian output rows cancel the cross term. The upper bound on excess second
moment is uniform in stream width, head decomposition, depth and input x. -/
theorem rawTangent_bounds (r : Recipe) (v : ℝ≥0) (g : ResidualGroup s) (x u : Channel s → ℝ)
    (i : Channel s) (b a : ℝ) :
    MeanBounds (standardLaw s r v) (fun θ ↦ (b + a * rawTangent r g θ x u i) ^ 2)
      (b ^ 2) (b ^ 2 + a ^ 2 * tangentCost r v g * meanSquare u) := by
  let σ := hiddenVariance r s v
  let K := (v : ℝ) * r.baseWidth
  let H := meanSquare u / r.normEps
  let du := LayerNorm.push r.normEps x u
  let B := fun (z : ResidualGroup s) ↦
      match z with | .attention _ => K * H | .mlp _ => 12 * K * (K * H)
  let y := fun θ ↦ innerTangent r g θ x u
  have var := push_variance r v x u
  have mom (k : Inputs g) : MeanBounds (standardLaw s r v) (fun θ ↦ y θ k ^ 2) 0 (B g) := by
    cases g with
    | attention l =>
      have law := init_dot_law r v σ (fun c ↦ Parameter.attn l .value k c)
          (fun _ _ eq ↦ by simpa using eq) (fun _ ↦ rfl) du
      have obs := mean_comp law (mean_affine_sq 0 1 _)
      simp only [zero_add, one_mul, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
          one_pow, Function.comp_def] at obs
      exact ⟨obs.1, integral_nonneg (fun _ ↦ sq_nonneg _), obs.2.le.trans var⟩
    | mlp l =>
      let addr := Parameter.up l k
      have law (z : Channel s → ℝ) := init_dot_law r v σ addr (fun _ _ eq ↦
          by simpa [addr] using eq) (fun _ ↦ rfl) z
      have est := product_bound (law (normalize r (initialized 0) (.mlp l) x)) (law du)
      refine ⟨est.integrable, est.lower, est.upper.trans ?_⟩
      exact mul_le_mul (mul_le_mul_of_nonneg_left (norm_variance r v (.mlp l) x) (by norm_num)) var
        (by positivity) (by dsimp [K]; positivity)
  have my : Measurable y := by cases g <;> dsimp [y, innerTangent, relu] <;> fun_prop
  have h := projected_residual_bounds r v σ (outputRow g i) (row_injective ..)
      (by cases g <;> exact fun _ ↦ rfl) outgoing (by cases g <;> exact fun _ ↦ rfl) y my
      (by cases g <;> exact fun _ _ ↦ rfl) (B g) b a mom
  have fan : (σ : ℝ) * Fintype.card (Channel s) = K := fan_variance r s v
  refine ⟨h.integrable, h.lower, h.upper.trans_eq ?_⟩
  cases g with
  | attention l =>
    change b ^ 2 + a ^ 2 * σ * (Fintype.card (Channel s) * (K * H)) = b ^ 2 + a ^ 2 *
        (K ^ 2 / r.normEps) * meanSquare u
    dsimp only [H]; linear_combination a ^ 2 * K * (meanSquare u / r.normEps) * fan
  | mlp l =>
    change b ^ 2 + a ^ 2 * σ * (Fintype.card (Hidden s) * (12 * K * (K * H))) = b ^ 2 + a ^ 2 *
        (48 * K ^ 3 / r.normEps) * meanSquare u
    rw [hidden_card]
    dsimp only [H]
    linear_combination 48 * a ^ 2 * K ^ 2 * (meanSquare u / r.normEps) * fan

end JaxHPLean.Transformer.BranchSignal
