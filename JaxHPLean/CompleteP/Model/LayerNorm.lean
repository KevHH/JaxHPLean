/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.CompleteP.Model.TransformerCalculus
public import Mathlib.Analysis.Calculus.Deriv.Prod

/-! Sensitivity of unit-gain, zero-shift LayerNorm in a readout direction.
A positive normalization epsilon gives an explicit lower bound on the slope. -/

@[expose] public section

noncomputable section
namespace JaxHPLean.Transformer.LayerNorm
open Finset
variable {ι : Type*} [Fintype ι]

/-- The vector `x` minus its mean over coordinates. -/
def center (x : ι → ℝ) (i : ι) := x i - average x
/-- The empirical covariance of `x` and `y` over coordinates: the mean of the products of their
centered entries. `cov x x` is the variance in the LayerNorm denominator `√(cov x x + ε)`. -/
def cov (x y : ι → ℝ) := average fun i ↦ center x i * center y i
/-- The readout `w` applied to the unit-gain, zero-shift LayerNorm of `x` and averaged over
coordinates, `cov w x / √(cov x x + ε)` (`score_eq`). With `w` the readout difference, `N₀` times
this score is the binary margin (`binary_margin_score`). -/
def score (ε : ℝ) (w x : ι → ℝ) := cov w x / Real.sqrt (cov x x + ε)

private theorem avg_add (x y : ι → ℝ) : average (fun i ↦ x i + y i) = average x + average y := by
  simp [average, Finset.sum_add_distrib, add_div]

private theorem avg_scale (a : ℝ) (x : ι → ℝ) : average (fun i ↦ a * x i) = a * average x := by
  simp [average, ← Finset.mul_sum, mul_div_assoc]

variable [Nonempty ι]

theorem center_mean (x : ι → ℝ) : average (center x) = 0 := by
  simp [center, average, Finset.sum_sub_distrib]
  field_simp
  ring

/-- Centering the readout row preserves its dot product with a centered feature. -/
theorem score_eq {ε : ℝ} (w x : ι → ℝ) :
    score ε w x = average (fun i ↦ w i * (center x i / Real.sqrt (cov x x + ε))) := by
  have eq (i) : center w i * center x i = w i * center x i - average w * center x i := by
    unfold center; ring
  simp only [score, cov] at *
  simp only [eq, average, Finset.sum_sub_distrib, ← Finset.mul_sum, ← mul_div_assoc,
      ← Finset.sum_div]
  have zero : ∑ i, center x i = 0 :=
      (div_eq_zero_iff.mp (center_mean x)).resolve_right (by positivity)
  rw [zero, mul_zero, sub_zero]
  ring

theorem cov_self_nonneg (x : ι → ℝ) : 0 ≤ cov x x := by
  unfold cov average
  exact div_nonneg (Finset.sum_nonneg fun _ _ ↦ mul_self_nonneg _) (by positivity)

theorem cov_self_pos {x : ι → ℝ} {i j : ι} (hne : x i ≠ x j) : 0 < cov x x := by
  apply div_pos _ (Nat.cast_pos.mpr Fintype.card_pos)
  apply (Finset.sum_pos_iff_of_nonneg (fun k _ ↦ mul_self_nonneg (center x k))).mpr
  have h : center x i ≠ 0 ∨ center x j ≠ 0 := by
    by_contra! hh
    exact hne ((sub_eq_zero.mp hh.1).trans (sub_eq_zero.mp hh.2).symm)
  rcases h with h | h
  · exact ⟨i, Finset.mem_univ _, mul_self_pos.mpr h⟩
  · exact ⟨j, Finset.mem_univ _, mul_self_pos.mpr h⟩

omit [Nonempty ι] in
theorem cov_sq_le (w x : ι → ℝ) : cov w x ^ 2 ≤ cov w w * cov x x := by
  simp only [cov, average, ← sq, div_pow, div_mul_div_comm]
  exact div_le_div_of_nonneg_right
    (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (center w) (center x)) (sq_nonneg _)

theorem cov_self_eq (x : ι → ℝ) : cov x x = meanSquare x - (average x) ^ 2 := by
  have line (i) :
      center x i * center x i = x i ^ 2 + (-(2 * average x)) * x i + (average x) ^ 2 := by
    unfold center; ring
  simp only [cov, line, avg_add, avg_scale, meanSquare]
  rw [show average (fun _ : ι ↦ (average x) ^ 2) = (average x) ^ 2 by simp [average]]
  ring

theorem cov_single [DecidableEq ι] (x : ι → ℝ) (i : ι) :
    cov x (Pi.single i 1) = center x i / Fintype.card ι := by
  have z : (∑ j, center x j) = 0 :=
      (div_eq_zero_iff.mp (center_mean x)).resolve_right (by positivity)
  unfold cov average
  change (∑ j, center x j * ((Pi.single i 1 : ι → ℝ) j - average (Pi.single i 1 : ι → ℝ))) / _ = _
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, z, zero_mul, sub_zero]
  simp [Pi.single_apply, mul_ite]

/-- Differentiate the normalized readout in any incoming direction. -/
theorem score_directional {ε : ℝ} (he : 0 < ε) (w x u : ι → ℝ) :
    let D := Real.sqrt (cov x x + ε)
    HasDerivAt (fun a : ℝ ↦ score ε w (fun i ↦ x i + a * u i))
      ((cov w u * (cov x x + ε) - cov w x * cov x u) / D ^ 3) 0 := by
  let A := cov w u
  let C := cov w x
  let V := cov x x
  let U := cov x u
  let D := Real.sqrt (V + ε)
  have pos : 0 < V + ε := add_pos_of_nonneg_of_pos (cov_self_nonneg x) he
  have dp : 0 < D := Real.sqrt_pos.mpr pos
  have centerLine (a : ℝ) (i : ι) : center (fun j ↦ x j + a * u j) i = center x i + a *
      center u i := by
    simp only [center, avg_add, avg_scale]; ring
  have num (a : ℝ) : cov w (fun i ↦ x i + a * u i) = C + a * A := by
    have h (i) : center w i * (center x i + a * center u i) =
        center w i * center x i + a * (center w i * center u i) := by ring
    simp only [cov, centerLine, h, avg_add, avg_scale, C, A]
  have var (a : ℝ) : cov (fun i ↦ x i + a * u i) (fun i ↦ x i + a * u i) =
      V + (2 * a) * U + a ^ 2 * cov u u := by
    have h (i) : (center x i + a * center u i) * (center x i + a * center u i) =
        (center x i * center x i + (2 * a) * (center x i * center u i)) + a ^ 2 *
            (center u i * center u i) := by ring
    simp only [cov, centerLine, h, avg_add, avg_scale, V, U]
  simp only [score, num, var]
  have lin := (hasDerivAt_id (0 : ℝ)).mul_const A |>.const_add C
  have quad := (((hasDerivAt_id (0 : ℝ)).const_mul 2).mul_const U |>.const_add V).add
    (((hasDerivAt_id (0 : ℝ)).pow 2).mul_const (cov u u)) |>.add_const ε
  have root := quad.sqrt (by simpa using pos.ne')
  have h := lin.div root (by simpa using dp.ne')
  convert! h using 1
  norm_num [Pi.add_apply, Pi.pow_apply]
  change (A * (V + ε) - C * U) / D ^ 3 = (A * D - C * ((2 * U) / (2 * D))) / D ^ 2
  field_simp [dp.ne']
  nlinarith [congrArg (fun t : ℝ ↦ A * t) (show D ^ 2 = V + ε from Real.sq_sqrt pos.le)]

/-- Move the input in the readout direction. For a nonconstant row the slope
is strictly positive even if the incoming stream is constant. -/
theorem score_slope {ε : ℝ} (he : 0 < ε) (w x : ι → ℝ) :
    let A := cov w w
    let C := cov w x
    let V := cov x x
    let D := Real.sqrt (V + ε)
    HasDerivAt (fun a : ℝ ↦ score ε w (fun i ↦ x i + a * w i)) ((A * (V + ε) - C ^ 2) / D ^ 3) 0 ∧
      ε * A / D ^ 3 ≤ (A * (V + ε) - C ^ 2) / D ^ 3 := by
  have comm : cov x w = cov w x := by simp only [cov, mul_comm]
  refine ⟨by simpa only [comm, sq] using score_directional he w x w, ?_⟩
  apply div_le_div_of_nonneg_right _ (pow_nonneg (Real.sqrt_nonneg _) _)
  linarith [cov_sq_le w x]

/-- Directional derivative of unit-gain, zero-shift LayerNorm. -/
def push (ε : ℝ) (x u : ι → ℝ) (i : ι) :=
  let D := Real.sqrt (cov x x + ε)
  center u i / D - cov x u * center x i / D ^ 3

omit [Fintype ι] [Nonempty ι] in
/-- Derivative along an input line in actual normalized coordinates. -/
theorem normalize_line {s : Shape} (r : Recipe) (θ : Weights s) (site : NormSite s)
    (gain : ∀ k, θ (.gain site k) = 1) (shift : ∀ k, θ (.shift site k) = 0) (x u : Channel s → ℝ)
        (i : Channel s) :
    HasDerivAt (fun a : ℝ ↦ normalize r θ site (fun k ↦ x k + a * u k) i)
      (push r.normEps x u i) 0 := by
  let w : Channel s → ℝ := Pi.single i 1
  let N := (Fintype.card (Channel s) : ℝ)
  let D := Real.sqrt (cov x x + r.normEps)
  have hp : 0 < D := Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (cov_self_nonneg _) r.normEps_pos)
  have npos : 0 < N := Nat.cast_pos.mpr Fintype.card_pos
  have eq (z : Channel s → ℝ) : N * score r.normEps w z = normalize r θ site z i := by
    rw [score_eq]; simp [average, w, Pi.single_apply, ite_mul, N, normalize, shift, gain, cov,
        center, ← sq]
    field_simp
  have sym (z : Channel s → ℝ) : cov w z = center z i / N := by
    rw [show cov w z = cov z w by simp only [cov, mul_comm]]; exact cov_single ..
  have d := (score_directional r.normEps_pos w x u).const_mul N
  simp only [eq, sym] at d
  convert d using 1
  change center u i / D - cov x u * center x i / D ^ 3 =
    N * ((center u i / N * (cov x x + r.normEps) - center x i / N * cov x u) / D ^ 3)
  rw [show cov x x + r.normEps = D ^ 2 from
    (Real.sq_sqrt (add_nonneg (cov_self_nonneg _) r.normEps_pos.le)).symm]
  field_simp

/-- The Jacobian contracts centered mean square by at most the inverse
normalizing variance. This bound is uniform over the incoming stream. -/
theorem push_meanSquare {ε : ℝ} (he : 0 < ε) (x u : ι → ℝ) :
    meanSquare (push ε x u) ≤ meanSquare u / ε := by
  let D := Real.sqrt (cov x x + ε)
  let C := cov x u
  have dp : 0 < D := Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (cov_self_nonneg _) he)
  have dsq : D ^ 2 = cov x x + ε := Real.sq_sqrt (add_nonneg (cov_self_nonneg _) he.le)
  have point (i) : push ε x u i ^ 2 = (1 / D ^ 2) * (center u i * center u i) +
      (-(2 * C) / D ^ 4) * (center x i * center u i) + (C ^ 2 / D ^ 6) *
          (center x i * center x i) := by
    dsimp [push, D, C]; ring
  have meanSquareBound : meanSquare (push ε x u) =
      cov u u / D ^ 2 - (2 * C ^ 2) / D ^ 4 + (C ^ 2 * cov x x) / D ^ 6 := by
    simp only [meanSquare, point, avg_add, avg_scale]
    change (1 / D ^ 2) * cov u u + (-(2 * C) / D ^ 4) * C + (C ^ 2 / D ^ 6) * cov x x = _
    ring
  calc
    _ ≤ cov u u / D ^ 2 := by
      rw [meanSquareBound]
      have le : C ^ 2 * cov x x ≤ 2 * C ^ 2 * D ^ 2 := by
        rw [dsq]; nlinarith [mul_nonneg (sq_nonneg C) (cov_self_nonneg x),
            mul_nonneg (sq_nonneg C) he.le]
      have pow : D ^ 6 = D ^ 4 * D ^ 2 := by ring
      have bound : C ^ 2 * cov x x / D ^ 6 ≤ 2 * C ^ 2 / D ^ 4 := by
        rw [div_le_div_iff₀ (by positivity) (by positivity), pow]
        nlinarith only [mul_le_mul_of_nonneg_left le (by positivity : 0 ≤ D ^ 4)]
      linarith
    _ ≤ cov u u / ε :=
        div_le_div_of_nonneg_left (cov_self_nonneg _) he (by rw [dsq]; linarith [cov_self_nonneg x])
    _ ≤ _ :=
        div_le_div_of_nonneg_right (by rw [cov_self_eq]; linarith [sq_nonneg (average u)]) he.le

theorem abs_cov_le (w x : ι → ℝ) :
    |cov w x| ≤ Real.sqrt (cov w w) * Real.sqrt (cov x x) := by
  simpa only [Real.sqrt_sq_eq_abs,
      Real.sqrt_mul (cov_self_nonneg w)] using Real.sqrt_le_sqrt (cov_sq_le w x)

omit [Nonempty ι] in
theorem cov_sub_right (v x y : ι → ℝ) : cov v (y - x) = cov v y - cov v x := by
  have cu (i) : center (y - x) i = center y i - center x i := by
    simp [center, average, Finset.sum_sub_distrib, sub_div]; ring
  simp only [cov, cu, mul_sub, average, Finset.sum_sub_distrib, sub_div]

omit [Nonempty ι] in
private theorem cov_distance (x y : ι → ℝ) :
    cov (y - x) (y - x) = cov x x + cov y y - 2 * cov x y := by
  have comm (v z : ι → ℝ) : cov v z = cov z v := by simp only [cov, mul_comm]
  rw [cov_sub_right, comm (y - x) y, comm (y - x) x, cov_sub_right, cov_sub_right, comm y x]; ring

/-- The normalization denominator changes by at most the centered RMS displacement. -/
theorem scale_lipschitz {ε : ℝ} (he : 0 < ε) (x y : ι → ℝ) :
    |Real.sqrt (cov y y + ε) - Real.sqrt (cov x x + ε)| ≤ Real.sqrt (cov (y - x) (y - x)) := by
  let X := Real.sqrt (cov x x + ε)
  let Y := Real.sqrt (cov y y + ε)
  have px : 0 < X := Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (cov_self_nonneg x) he)
  have py : 0 < Y := Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (cov_self_nonneg y) he)
  have sx : X ^ 2 = cov x x + ε := Real.sq_sqrt (by linarith [cov_self_nonneg x])
  have sy : Y ^ 2 = cov y y + ε := Real.sq_sqrt (by linarith [cov_self_nonneg y])
  have dist := cov_distance x y
  have aug : cov x y + ε ≤ X * Y := by
    have upper : (cov x y + ε) ^ 2 ≤ (X * Y) ^ 2 := by
      rw [mul_pow, sx, sy]
      nlinarith [cov_sq_le x y, mul_nonneg he.le
        (show 0 ≤ cov x x + cov y y - 2 * cov x y from dist ▸ cov_self_nonneg (y - x))]
    nlinarith [mul_pos px py, sq_nonneg (cov x y + ε - X * Y)]
  have sq : (Y - X) ^ 2 ≤ cov (y - x) (y - x) := by rw [dist]; nlinarith only [sx, sy, aug]
  exact (sq_le_sq₀ (abs_nonneg (Y - X)) (Real.sqrt_nonneg _)).mp
    (by simpa only [sq_abs, Real.sq_sqrt (cov_self_nonneg _)] using sq)

theorem score_bound {ε : ℝ} (he : 0 < ε) (w x : ι → ℝ) :
    |score ε w x| ≤ Real.sqrt (cov w w) := by
  have px : 0 < Real.sqrt (cov x x + ε) :=
      Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (cov_self_nonneg x) he)
  rw [score, abs_div, abs_of_pos px, div_le_iff₀ px]
  exact (abs_cov_le w x).trans (mul_le_mul_of_nonneg_left
    (Real.sqrt_le_sqrt (by linarith : cov x x ≤ cov x x + ε)) (Real.sqrt_nonneg _))

theorem sqrt_cov_le (x : ι → ℝ) : Real.sqrt (cov x x) ≤ Real.sqrt (meanSquare x) := by
  apply Real.sqrt_le_sqrt; rw [cov_self_eq]; linarith [sq_nonneg (average x)]

theorem score_differentiable {ε : ℝ} (he : 0 < ε) (w : ι → ℝ) : Differentiable ℝ (score ε w) := by
  have num : ContDiff ℝ 1 (fun z : ι → ℝ ↦ cov w z) := by unfold cov center average; fun_prop
  have den : ContDiff ℝ 1 (fun z : ι → ℝ ↦ cov z z + ε) := by unfold cov center average; fun_prop
  have pos (z : ι → ℝ) := add_pos_of_nonneg_of_pos (cov_self_nonneg z) he
  exact (num.div (den.sqrt (fun z ↦ (pos z).ne')) (fun z ↦
      (Real.sqrt_pos.mpr (pos z)).ne')).differentiable (by decide)

/-- Derivative of a frozen normalized readout, acting on an arbitrary
terminal-stream perturbation. -/
theorem score_fderiv {ε : ℝ} (he : 0 < ε) (w x u : ι → ℝ) :
    let X := Real.sqrt (cov x x + ε)
    fderiv ℝ (score ε w) x u = (cov w u - score ε w x * (cov x u / X)) / X := by
  let line := fun a : ℝ ↦ fun i ↦ x i + a * u i
  have dl : HasDerivAt line u 0 := hasDerivAt_pi.mpr fun i ↦ by
    simpa [line] using (((hasDerivAt_id (0 : ℝ)).mul_const (u i)).const_add (x i))
  have dx := (score_differentiable he w (line 0)).hasFDerivAt.comp_hasDerivAt 0 dl
  have eq := dx.unique (score_directional he w x u)
  have origin : line 0 = x := by simp [line]
  rw [origin] at eq
  rw [eq]
  let X := Real.sqrt (cov x x + ε)
  have xp : 0 < X := Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (cov_self_nonneg x) he)
  have sq : X ^ 2 = cov x x + ε := Real.sq_sqrt (add_nonneg (cov_self_nonneg x) he.le)
  change (cov w u * (cov x x + ε) - cov w x * cov x u) / X ^ 3 =
    (cov w u - cov w x / X * (cov x u / X)) / X
  rw [← sq]; field_simp

private theorem slope_times_scale {ε : ℝ} (he : 0 < ε) (w x u : ι → ℝ) :
    |fderiv ℝ (score ε w) x u| * Real.sqrt (cov x x + ε) ≤ 2 *
        (Real.sqrt (cov w w) * Real.sqrt (cov u u)) := by
  let X := Real.sqrt (cov x x + ε)
  have xp : 0 < X := Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (cov_self_nonneg x) he)
  have inner : |cov x u / X| ≤ Real.sqrt (cov u u) := by
    rw [abs_div, abs_of_pos xp, div_le_iff₀' xp]
    exact (abs_cov_le x u).trans (mul_le_mul_of_nonneg_right
      (Real.sqrt_le_sqrt (by linarith : cov x x ≤ cov x x + ε)) (Real.sqrt_nonneg _))
  have b := mul_le_mul (score_bound he w x) inner (abs_nonneg _) (Real.sqrt_nonneg _)
  rw [← abs_mul] at b
  rw [score_fderiv he]
  change |_ / X| * X ≤ _
  rw [abs_div, abs_of_pos xp, div_mul_cancel₀ _ xp.ne']
  linarith only [abs_sub (cov w u) (score ε w x * (cov x u / X)), abs_cov_le w u, b]

theorem score_slope_bound {ε : ℝ} (he : 0 < ε) (w x u : ι → ℝ) :
    |fderiv ℝ (score ε w) x u| ≤ 2 * Real.sqrt (meanSquare w) * Real.sqrt (meanSquare u) /
        Real.sqrt ε := by
  apply (le_div_iff₀ (Real.sqrt_pos.mpr he)).mpr
  apply ((mul_le_mul_of_nonneg_left
      (Real.sqrt_le_sqrt (le_add_of_nonneg_left (cov_self_nonneg x))) (abs_nonneg _)).trans
    (slope_times_scale he w x u)).trans
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left
    (mul_le_mul (sqrt_cov_le w) (sqrt_cov_le u) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
    (by norm_num)

/-- Uniform second-order error through the final normalization. The
constant uses only the normalization epsilon and the RMS readout weight. -/
theorem score_taylor {ε : ℝ} (he : 0 < ε) (w x y : ι → ℝ) :
    |score ε w y - score ε w x - fderiv ℝ (score ε w) x (y - x)| ≤
      3 * Real.sqrt (meanSquare w) * meanSquare (y - x) / ε := by
  let u := y - x
  let X := Real.sqrt (cov x x + ε)
  let Y := Real.sqrt (cov y y + ε)
  let W := Real.sqrt (cov w w)
  let U := Real.sqrt (cov u u)
  let s := score ε w x
  let p := cov x u / X
  let z := fderiv ℝ (score ε w) x u
  have xp : 0 < X := Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (cov_self_nonneg x) he)
  have yp : 0 < Y := Real.sqrt_pos.mpr (add_pos_of_nonneg_of_pos (cov_self_nonneg y) he)
  have ep := Real.sqrt_pos.mpr he
  have sx : X ^ 2 = cov x x + ε := Real.sq_sqrt (add_nonneg (cov_self_nonneg x) he.le)
  have sy : Y ^ 2 = cov y y + ε := Real.sq_sqrt (add_nonneg (cov_self_nonneg y) he.le)
  have su : U ^ 2 = cov u u := Real.sq_sqrt (cov_self_nonneg u)
  have wp : 0 ≤ W := Real.sqrt_nonneg _
  have up : 0 ≤ U := Real.sqrt_nonneg _
  have su₀ : 0 ≤ cov u u := cov_self_nonneg _
  have lip : |Y - X| ≤ U := scale_lipschitz he x y
  have head : |s| ≤ W := score_bound he w x
  have dx : z * X = cov w u - s * p := by
    change fderiv ℝ (score ε w) x u * X = _
    rw [score_fderiv he]; exact div_mul_cancel₀ _ xp.ne'
  have slope : |z| * X ≤ 2 * (W * U) := slope_times_scale he w x u
  have normId : 2 * X * (Y - X - p) = cov u u - (Y - X) ^ 2 := by
    have dist := cov_distance x y
    change cov u u = _ at dist
    have ip : p * X = cov x u := div_mul_cancel₀ _ xp.ne'
    have vu : cov x u = cov x y - cov x x := cov_sub_right x x y
    linarith only [dist, ip, sx, sy, vu]
  have remPos : 0 ≤ Y - X - p := by
    have h := pow_le_pow_left₀ (abs_nonneg _) lip 2
    rw [sq_abs, su] at h
    exact nonneg_of_mul_nonneg_right (normId.symm ▸ sub_nonneg.mpr h) (by positivity : 0 < 2 * X)
  have normRem : X * |Y - X - p| ≤ cov u u := by
    rw [abs_of_nonneg remPos]; linarith only [normId, sq_nonneg (Y - X), su₀]
  have net : (score ε w y - s) * Y = cov w u - s * (Y - X) := by
    have nx : s * X = cov w x := div_mul_cancel₀ _ xp.ne'
    have ny : score ε w y * Y = cov w y := div_mul_cancel₀ _ yp.ne'
    have vu : cov w u = cov w y - cov w x := cov_sub_right w x y
    linarith only [nx, ny, vu]
  let R := score ε w y - s - z
  have ident : R * Y = -s * (Y - X - p) - z * (Y - X) := by dsimp only [R]; linarith only [net, dx]
  have tri : |R| * Y ≤ |s| * |Y - X - p| + |z| * |Y - X| := by
    rw [show |R| * Y = |R * Y| by rw [abs_mul, abs_of_pos yp], ident]
    simpa only [abs_mul, abs_neg] using abs_sub (-s * (Y - X - p)) (z * (Y - X))
  have bound : |R| * (X * Y) ≤ 3 * W * cov u u := by
    have first := mul_le_mul head normRem (mul_nonneg xp.le (abs_nonneg _)) wp
    have second := mul_le_mul slope lip (abs_nonneg _) (by positivity : 0 ≤ 2 * (W * U))
    rw [show 2 * (W * U) * U = 2 * W * cov u u by rw [← su]; ring] at second
    linarith only [mul_le_mul_of_nonneg_right tri xp.le, first, second]
  apply (le_div_iff₀ he).mpr
  have prod : ε ≤ X * Y := by
    have ex : Real.sqrt ε ≤ X := Real.sqrt_le_sqrt (by linarith [cov_self_nonneg x])
    have ey : Real.sqrt ε ≤ Y := Real.sqrt_le_sqrt (by linarith [cov_self_nonneg y])
    simpa only [← sq, Real.sq_sqrt he.le] using mul_le_mul ex ey ep.le xp.le
  apply ((mul_le_mul_of_nonneg_left prod (abs_nonneg R)).trans bound).trans
  exact mul_le_mul (mul_le_mul_of_nonneg_left (sqrt_cov_le w) (by norm_num))
    (by rw [cov_self_eq]; linarith [sq_nonneg (average u)]) su₀ (by positivity)

end JaxHPLean.Transformer.LayerNorm
