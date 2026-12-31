/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.IR.ScalarModel
public import JaxHPLean.MuP.LinearNetwork.Constraints
public import JaxHPLean.Foundations.Events

/-!
# Every parametrization whose steps stay bounded

The scalar model `s : ScalarSpec` has width exponents for the forward multiplier, the
standard deviation of the output weights and the two learning rates. Training closes in
three statistics at every width (`MuP.stats_rkTrain`), and the width enters only through
the seven step coefficients `MuP.coef`. Each is `η` or `η²` times a power of `√n`, and the
initial output at input one is `√n` to a power times a variable that stays bounded in
probability. `ScalarSpec.stepExponents` and `ScalarSpec.outputExponent` are those powers.

If none of them is positive (`ScalarSpec.boundedSteps`), training has an exact limit as
the width grows, under every explicit Runge–Kutta method and on every sequence of samples:
the same three-statistic recursion with each coefficient replaced by its limit, started
from both mean squares equal to one and the network's own initial output (`bounded_output_limit`,
`bounded_movement_limit`). The maximal update and neural tangent recipes are two members of
this class (`spec_mup_boundedSteps`, `spec_nt_boundedSteps`); the standard recipe is not.
The condition is sufficient for a bounded output. Whether it is necessary is open.

When the cross exponent `lrIn + lrOut + 2 * forward` is negative as well, every repeated sample
has a fixed residual factor under every tableau (`ScalarSpec.residualFactor_of`). The recipe
results are cases of these classes. muP feature learning under any method
(`mup_features_move_iff`) is a case of the bounded class; its cross exponent is zero. The
neural tangent factor (`nt_residual_factor`) is a case of the class with a negative cross
exponent.

This is about the one-hidden-layer identity network only. Yang and Hu's classification
(arXiv:2011.14522) is not used: its theorems assume a nonlinear activation.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.FC
open MeasureTheory ProbabilityTheory Filter Set
open JaxHPLean.RungeKutta
open scoped Topology

/-! ## The limiting coefficients -/

/-- The limit of `√n ^ e` as `n` grows, for `e ≤ 0`. -/
def survives (e : Int) : ℝ := if e = 0 then 1 else 0

/-- The limits of the seven step coefficients `MuP.coef (s.param η n) n`, when no step exponent
is positive. A positive exponent also gives `0` here; for `η ≠ 0` its coefficient then grows
with the width. -/
def ScalarSpec.limitCoef (s : ScalarSpec) (η : ℝ) : MuP.Coef :=
  ⟨η * survives (s.lrIn - 2), η ^ 2 * survives (2 * (s.lrIn + s.forward + s.initStd)),
    η * survives (s.lrOut - 2 - 2 * s.initStd),
    η ^ 2 * survives (2 * (s.lrOut + s.forward - s.initStd)),
    η * survives (2 * s.forward + 2 * s.initStd + 2 + s.lrIn),
    η * survives (2 * s.forward + 2 + s.lrOut),
    η ^ 2 * survives (s.lrIn + s.lrOut + 2 * s.forward)⟩

/-- The seven rational coefficients as real numbers. -/
def RatCoef.cast (c : RatCoef) : MuP.Coef := ⟨c.a₁, c.a₂, c.b₁, c.b₂, c.k₁, c.k₂, c.r⟩

/-- The rational limits of the coefficients are the real ones. -/
theorem limitCoefRat_cast (s : ScalarSpec) (η : ℚ) :
    (s.limitCoefRat η).cast = s.limitCoef η := by
  simp [RatCoef.cast, ScalarSpec.limitCoefRat, ScalarSpec.limitCoef, survivesRat,
    survives, apply_ite Rat.cast, sq]

/-- Casting a polynomial evaluation: for a rational rate and input `x`, if the rational
stability polynomial at `-(k₂ + k₁) x²` with the rational limiting coefficients has the value
`κ`, then the real stability polynomial at the same point with the real limiting coefficients
has the value `κ`. This needs no hypothesis on the exponents. That this value is the residual
factor is `ScalarSpec.residualFactor_of`, for bounded steps and a negative cross exponent. -/
theorem residualFactor_cast (s : ScalarSpec) (T : Tableau) (η x κ : ℚ)
    (e : T.stabilityRat (-(((s.limitCoefRat η).k₂ + (s.limitCoefRat η).k₁) * (x * x))) = κ) :
    T.stability (-(((s.limitCoef η).k₂ + (s.limitCoef η).k₁) * (x : ℝ) ^ 2)) = κ := by
  rw [← e, ← stability_cast, ← limitCoefRat_cast]
  simp [RatCoef.cast, sq]

/-- Cast the four rational matrix entries to real numbers. -/
private def realQuad (m : Quad) : ℝ × ℝ × ℝ × ℝ := (m.1, m.2.1, m.2.2.1, m.2.2.2)

/-- Combining rational stages commutes with casting their entries. -/
private theorem combine_realQuad (c : List ℚ) (ks : List Quad) :
    combine c (ks.map realQuad) = realQuad (combineQuad c ks) := by
  induction c generalizing ks with
  | nil => simp [combine, combineQuad, realQuad, dot]; rfl
  | cons a c ih =>
    cases ks with
    | nil => simp [combine, combineQuad, realQuad, dot]; rfl
    | cons k ks =>
      rw [List.map_cons, show combine (a :: c) (realQuad k :: ks.map realQuad) =
        (a : ℝ) • realQuad k + combine c (ks.map realQuad) by simp [combine], ih]
      simp [combineQuad, realQuad, dot, Prod.smul_mk, Prod.mk_add_mk]

/-- Cast the three rational statistics to real numbers. -/
private def realStats (S : Triple) : ℝ × ℝ × ℝ := (S.1, S.2.1, S.2.2)

/-- Lifting the unit map to statistics commutes with casting. -/
private theorem ratLift_cast (c : RatCoef) (m : Quad) (S : Triple) :
    MuP.lift c.cast (realQuad m) (realStats S) = realStats (ratLift c m S) := by
  simp [MuP.lift, realQuad, realStats, RatCoef.cast, ratLift, sq]

/-- A rational step and a real step have the same unit map. -/
private theorem ratStep_cast (c : RatCoef) (T : Tableau) (x y : ℚ) (S : Triple) :
    T.step (MuP.unitField c.cast (x, y) (realStats S)) (1, 0, 0, 1) =
      realQuad (ratStep c T x y S) := by
  have add (m : Quad) : (1, 0, 0, 1) + realQuad m = realQuad (addQuad (1, 0, 0, 1) m) := by
    simp [realQuad, addQuad, Prod.mk_add_mk]
  have field (m : Quad) : MuP.unitField c.cast (x, y) (realStats S) (realQuad m) =
      realQuad (ratUnitField c x y S m) := by
    rw [MuP.unitField, ratLift_cast]
    simp [realQuad, realStats, RatCoef.cast, ratUnitField, Prod.smul_mk]
  have stages_eq (rows : List (List ℚ)) (ks : List Quad) :
      stages (MuP.unitField c.cast (x, y) (realStats S)) (1, 0, 0, 1) rows (ks.map realQuad) =
        (stagesQuad (ratUnitField c x y S) (1, 0, 0, 1) rows ks).map realQuad := by
    induction rows generalizing ks with
    | nil => rfl
    | cons row rows ih =>
      rw [stages, stagesQuad, combine_realQuad, add, field, ← ih]
      simp
  have e := stages_eq T.a []
  rw [List.map_nil] at e
  rw [Tableau.step, e, combine_realQuad, add, ratStep]

/-- The rational recursion is the real one, on the repeated sample. -/
theorem ratStatsTrain_cast (c : RatCoef) (T : Tableau) (x y : ℚ) (t : ℕ) (S : Triple) :
    MuP.rkStatsTrain c.cast T (fun _ ↦ ((x : ℝ), (y : ℝ))) t
      ((S.1 : ℝ), (S.2.1 : ℝ), (S.2.2 : ℝ)) =
      (((ratStatsTrain c T x y t S).1 : ℝ), ((ratStatsTrain c T x y t S).2.1 : ℝ),
        ((ratStatsTrain c T x y t S).2.2 : ℝ)) := by
  change MuP.rkStatsTrain c.cast T _ t (realStats S) = realStats (ratStatsTrain c T x y t S)
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [MuP.rkStatsTrain, ratStatsTrain, ih, MuP.rkStatsStep, ratStep_cast, ratLift_cast]

/-- The rational limit of the first movement is the real one. -/
theorem ratMovement_cast (c : RatCoef) (T : Tableau) (x y : ℚ) (S : Triple) :
    MuP.rkMovement c.cast T ((x : ℝ), (y : ℝ)) ((S.1 : ℝ), (S.2.1 : ℝ), (S.2.2 : ℝ)) =
      (ratMovement c T x y S : ℝ) := by
  change MuP.rkMovement c.cast T _ (realStats S) = _
  rw [MuP.rkMovement, ratStep_cast]
  simp [ratMovement, realQuad, realStats, RatCoef.cast, sq]

/-! ## The recipes -/

/-- The maximal update recipe has bounded steps. -/
theorem spec_mup_boundedSteps : (spec .maximalUpdate).boundedSteps = true := by
  decide

/-- The neural tangent recipe has bounded steps. -/
theorem spec_nt_boundedSteps : (spec .neuralTangent).boundedSteps = true := by
  decide

/-- The standard recipe does not: the kernel of its output weights grows with the width. -/
theorem spec_sp_not_boundedSteps : (spec .standard).boundedSteps = false := by
  decide

/-- Under maximal update every coefficient survives. -/
theorem limitCoef_mup (η : ℝ) : (spec .maximalUpdate).limitCoef η = MuP.mupCoef η := by
  norm_num [spec, ScalarSpec.limitCoef, survives, MuP.mupCoef]

/-- Under neural tangent only the two kernel coefficients survive. -/
theorem limitCoef_nt (η : ℝ) : (spec .neuralTangent).limitCoef η = MuP.ntpCoef η 0 := by
  norm_num [spec, ScalarSpec.limitCoef, survives, MuP.ntpCoef]

/-- A model whose steps stay bounded and whose features do not freeze has a vanishing initial
output, so `ScalarSpec.features_move_iff` applies to it. -/
theorem ScalarSpec.outputExponent_neg {s : ScalarSpec} (hs : s.boundedSteps = true)
    (hf : s.freezes = false) : s.outputExponent < 0 := by
  simp only [ScalarSpec.boundedSteps, ScalarSpec.stepExponents, ScalarSpec.freezes,
    ScalarSpec.outputExponent, List.all_cons, List.all_nil, Bool.and_eq_true, Bool.and_eq_false_iff,
    decide_eq_true_eq, decide_eq_false_iff_not, and_true] at hs hf ⊢
  omega

/-! ## The limit -/

open MuP

/-- The seven coefficients as polynomials in inverse square root width. -/
private def coefAt (s : ScalarSpec) (η ε : ℝ) : Coef :=
  ⟨η * ε ^ (s.lrIn - 2).natAbs, η ^ 2 * ε ^ (2 * (s.lrIn + s.forward + s.initStd)).natAbs,
    η * ε ^ (s.lrOut - 2 - 2 * s.initStd).natAbs,
    η ^ 2 * ε ^ (2 * (s.lrOut + s.forward - s.initStd)).natAbs,
    η * ε ^ (2 * s.forward + 2 * s.initStd + 2 + s.lrIn).natAbs,
    η * ε ^ (2 * s.forward + 2 + s.lrOut).natAbs,
    η ^ 2 * ε ^ (s.lrIn + s.lrOut + 2 * s.forward).natAbs⟩

/-- At zero only the constant coefficients survive. -/
private theorem coefAt_zero (s : ScalarSpec) (η : ℝ) : coefAt s η 0 = s.limitCoef η := by
  have power (e : ℤ) : (0 : ℝ) ^ e.natAbs = survives e := by
    by_cases h : e = 0
    · simp [survives, h]
    · simp [survives, h, zero_pow (mt Int.natAbs_eq_zero.mp h)]
  simp only [coefAt, power, ScalarSpec.limitCoef]

/-- Nonpositive powers of the width scale are natural powers of its inverse. -/
private theorem inverse_power {e : ℤ} (he : e ≤ 0) (n : ℕ) :
    (√(1 / (n : ℝ))) ^ e.natAbs = scale e n := by
  rw [one_div, Real.sqrt_inv, ← zpow_natCast, inv_zpow', Int.ofNat_natAbs_of_nonpos he,
    neg_neg, scale]

/-- At positive width the polynomials recover the exact training coefficients. -/
private theorem coefAt_width {s : ScalarSpec} (hs : s.boundedSteps = true) (η : ℝ)
    {n : ℕ} (hn : n ≠ 0) : coefAt s η (√(1 / (n : ℝ))) = coef (s.param η n) n := by
  simp only [ScalarSpec.boundedSteps, ScalarSpec.stepExponents, List.all_cons, List.all_nil,
    Bool.and_eq_true, decide_eq_true_eq, and_true] at hs
  obtain ⟨⟨a, b, c, d, e, f, g⟩, -⟩ := hs
  have sub (i j : ℤ) : scale (i - j) n = scale i n / scale j n := by
    simp [sub_eq_add_neg, scale_add n hn, div_eq_mul_inv, show scale (-j) n =
      (scale j n)⁻¹ from zpow_neg _ _]
  have two : scale 2 n = n := by simp [scale, zpow_ofNat, Real.sq_sqrt]
  simp only [coefAt, inverse_power a, inverse_power b, inverse_power c, inverse_power d,
    inverse_power e, inverse_power f, inverse_power g]
  simp only [sub, scale_twice, scale_add n hn, two, coef, ScalarSpec.param]
  simp only [div_eq_mul_inv, mul_inv, sq, mul_assoc, mul_comm, mul_left_comm]

/-- Every power of a positive width scale is positive. -/
private theorem scale_pos {n : ℕ} (hn : n ≠ 0) (e : ℤ) : 0 < scale e n :=
  zpow_pos (Real.sqrt_pos.mpr (Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn))) _

/-- The initial output is a power of the width scale times the scaled cross term. -/
private theorem initial_stats (s : ScalarSpec) (η : ℝ) {n : ℕ} (hn : n ≠ 0) (z : Net n) :
    stats (s.param η n) (init (s.param η n) z) =
      ((gram z).1, (gram z).2.1, scale s.outputExponent n * (√n * (gram z).2.2)) := by
  rw [stats_init _ _ hn (scale_pos hn s.initStd).ne']
  simp only [ScalarSpec.param, ScalarSpec.outputExponent, scale_add n hn,
    show scale 1 n = √n from zpow_one _, mul_assoc, ← mul_assoc (√n) (√n),
    Real.mul_self_sqrt (Nat.cast_nonneg n)]

/-- At output exponent zero the initial output equals that of the neural tangent recipe on
the same draw. -/
theorem initial_output_eq_nt {s : ScalarSpec} (h0 : s.outputExponent = 0) (T : Tableau)
    (η : ℝ) (d : ℝ × ℝ) {n : ℕ} (hn : n ≠ 0) (z : Net n) :
    s.output T η d 0 d.1 z = (spec .neuralTangent).output T η d 0 d.1 z := by
  rw [scalar_output, scalar_output, rkTrain, rkTrain, out_eq, out_eq, initial_stats s η hn,
    initial_stats _ η hn, h0]
  rfl

/-- Each polynomial coefficient is continuous. -/
private theorem continuous_coefAt {X : Type*} [TopologicalSpace X] (s : ScalarSpec) (η : ℝ)
    {ε : X → ℝ} (hε : Continuous ε) : ContinuousCoef fun q ↦ coefAt s η (ε q) := by
  simp only [ContinuousCoef, coefAt]
  exact ⟨by fun_prop, by fun_prop, by fun_prop, by fun_prop, by fun_prop, by fun_prop, by fun_prop⟩

/-- Apply tightness to a continuous error in inverse square root width and initial statistics. -/
private theorem width_limit {s : ScalarSpec} (hs : s.boundedSteps = true) (η : ℝ)
    {H : ℝ × ℝ × ℝ × ℝ → ℝ} (hH : Continuous H)
    (zero : ∀ F, H (0, 1, 1, (0 : ℝ) ^ s.outputExponent.natAbs * F) = 0)
    {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |H (√(1 / (n : ℝ)), stats (s.param η n) (init (s.param η n) z))|}) atTop (𝓝 0) := by
  let q := fun v : ℝ × ℝ × ℝ × ℝ ↦
    (√v.2.2.2, v.1, v.2.1, (√v.2.2.2) ^ s.outputExponent.natAbs * v.2.2.1)
  have he := of_decide_eq_true (Bool.and_eq_true_iff.mp hs).2
  refine tendsto_zero_of_gram_tight (hH.comp (show Continuous q by fun_prop)) ?_ ?_ hδ
  · intro F
    simpa only [Function.comp_apply, q, Real.sqrt_zero] using zero F
  · intro n hn z
    simp only [Function.comp_apply, q, initial_stats s η hn, inverse_power he]

/-- Output and movement use the same continuous recursion from the initial statistics. -/
private theorem train_cont (s : ScalarSpec) (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) :
    Continuous fun q : ℝ × ℝ × ℝ × ℝ ↦ rkStatsTrain (coefAt s η q.1) T data t q.2 :=
  continuous_rkStatsTrain (continuous_coefAt s η continuous_fst) continuous_snd T data t

/-- The output at positive width is exactly the third trained statistic times the input. -/
private theorem width_output {s : ScalarSpec} (hs : s.boundedSteps = true) (η : ℝ)
    (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ) {n : ℕ} (hn : n ≠ 0) (z : Net n) :
    out (s.param η n) (rkTrain (s.param η n) T data t (init (s.param η n) z)) x =
      x * (rkStatsTrain (coefAt s η (√(1 / (n : ℝ)))) T data t
        (stats (s.param η n) (init (s.param η n) z))).2.2 := by
  rw [out_eq, stats_rkTrain _ _ _ _ hn (scale_pos hn s.initStd).ne', coefAt_width hs η hn]

/-- The movement at positive width is exactly the movement given by the statistics. -/
private theorem width_move {s : ScalarSpec} (hs : s.boundedSteps = true) (η : ℝ)
    (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) {n : ℕ} (hn : n ≠ 0) (z : Net n) :
    movement (rkTrain (s.param η n) T data t (init (s.param η n) z))
      (rkTrain (s.param η n) T data (t + 1) (init (s.param η n) z)) =
      let c := coefAt s η (√(1 / (n : ℝ)))
      rkMovement c T (data t) (rkStatsTrain c T data t
        (stats (s.param η n) (init (s.param η n) z))) := by
  have hp : (s.param η n).std ≠ 0 := (scale_pos hn s.initStd).ne'
  rw [rkTrain, movement_rkStep _ _ _ _ hn hp, stats_rkTrain _ _ _ _ hn hp, coefAt_width hs η hn]

/-- **The infinite-width limit of every bounded parametrization.** After `t` steps of any
explicit Runge–Kutta method on any samples, the output at `x` is, up to an error that
vanishes in probability as the width grows, `x` times the third statistic of the limiting
recursion started from `(1, 1, F₀)`, where `F₀` is the network's own initial output at
input one. -/
theorem bounded_output_limit {s : ScalarSpec} (hs : s.boundedSteps = true) (η : ℝ)
    (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
      δ ≤ |MuP.out (s.param η n)
          (MuP.rkTrain (s.param η n) T data t (MuP.init (s.param η n) z)) x -
        x * (MuP.rkStatsTrain (s.limitCoef η) T data t
          (1, 1, MuP.out (s.param η n) (MuP.init (s.param η n) z) 1)).2.2|}) atTop (𝓝 0) := by
  have h := (continuous_const (y := x)).mul (train_cont s η T data t).snd.snd
  have ref : Continuous fun q : ℝ × ℝ × ℝ × ℝ ↦ ((0 : ℝ), (1 : ℝ), (1 : ℝ), q.2.2.2) :=
    by fun_prop
  refine (width_limit hs η (h.sub (h.comp ref)) (fun _ ↦ sub_self _) hδ).congr' ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  simp only [width_output hs η T data t x hn, Pi.mul_apply, Pi.sub_apply,
    Function.comp_apply, coefAt_zero]
  rfl

/-- The same for the mean squared movement of the hidden features in step `t`. -/
theorem bounded_movement_limit {s : ScalarSpec} (hs : s.boundedSteps = true) (η : ℝ)
    (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
      δ ≤ |MuP.movement (MuP.rkTrain (s.param η n) T data t (MuP.init (s.param η n) z))
          (MuP.rkTrain (s.param η n) T data (t + 1) (MuP.init (s.param η n) z)) -
        MuP.rkMovement (s.limitCoef η) T (data t) (MuP.rkStatsTrain (s.limitCoef η) T data t
          (1, 1, MuP.out (s.param η n) (MuP.init (s.param η n) z) 1))|}) atTop (𝓝 0) := by
  have h := continuous_rkMovement (continuous_coefAt s η continuous_fst)
    (train_cont s η T data t) T (data t)
  have ref : Continuous fun q : ℝ × ℝ × ℝ × ℝ ↦ ((0 : ℝ), (1 : ℝ), (1 : ℝ), q.2.2.2) :=
    by fun_prop
  refine (width_limit hs η (h.sub (h.comp ref)) (fun _ ↦ sub_self _) hδ).congr' ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  simp only [width_move hs η T data t hn, Pi.sub_apply, Function.comp_apply, coefAt_zero]
  rfl

/-- If the initial output vanishes as the width grows, the limit is deterministic: the
recursion started from `(1, 1, 0)`. -/
theorem bounded_output_deterministic {s : ScalarSpec} (hs : s.boundedSteps = true)
    (h0 : s.outputExponent < 0) (η : ℝ) (T : Tableau) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ)
    {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (MuP.drawLaw n).real {z |
      δ ≤ |MuP.out (s.param η n)
          (MuP.rkTrain (s.param η n) T data t (MuP.init (s.param η n) z)) x -
        x * (MuP.rkStatsTrain (s.limitCoef η) T data t (1, 1, 0)).2.2|}) atTop (𝓝 0) := by
  have h := (continuous_const (y := x)).mul (train_cont s η T data t).snd.snd
  let L := x * (rkStatsTrain (s.limitCoef η) T data t (1, 1, 0)).2.2
  refine (width_limit hs η (h.sub (continuous_const (y := L))) ?_ hδ).congr' ?_
  · intro F
    simp [zero_pow (mt Int.natAbs_eq_zero.mp h0.ne), coefAt_zero, L]
  · filter_upwards [eventually_ne_atTop 0] with n hn
    simp only [width_output hs η T data t x hn, Pi.sub_apply, Pi.mul_apply, L]

/-! ## The desiderata of the scalar model -/

/-- Every bounded parametrization stays bounded, under every method, rate and sample. -/
theorem ScalarSpec.bounded_of {s : ScalarSpec} (hs : s.boundedSteps = true) (T : Tableau)
    (η : ℝ) (d : ℝ × ℝ) : s.Bounded T η d := by
  intro t x ρ hρ
  let f := fun F ↦ x * (rkStatsTrain (s.limitCoef η) T (fun _ ↦ d) t (1, 1, F)).2.2
  have hf : Continuous f := by
    have h := continuous_rkStatsTrain (continuous_coefAt s η (continuous_const (y := 0)))
      (show Continuous fun F : ℝ ↦ ((1 : ℝ), (1 : ℝ), F) by fun_prop) T (fun _ ↦ d) t
    simpa only [coefAt_zero] using! (continuous_const (y := x)).mul h.snd.snd
  obtain ⟨R, hR, tail⟩ := exists_bound (half_pos hρ)
  obtain ⟨M, bound⟩ := (isCompact_Icc (a := -R) (b := R)).bddAbove_image hf.abs.continuousOn
  have close := bounded_output_limit hs η T (fun _ ↦ d) t x one_pos
  refine ⟨M + 1, ?_⟩
  filter_upwards [eventually_ne_atTop 0, close.eventually (gt_mem_nhds (half_pos hρ))]
    with n hn rare
  have cross := (cross_tail hn (zero_lt_one.trans_le hR)).trans tail.le
  refine le_trans (measureReal_mono ?_) ((measureReal_union_le _ _).trans
    ((add_le_add rare.le cross).trans_eq (add_halves ρ)))
  intro z hz
  apply or_iff_not_imp_right.mpr
  intro small
  rw [mem_ofPred_eq, not_le] at small
  let F := out (s.param η n) (init (s.param η n) z) 1
  have hF : |F| ≤ R := by
    change |(stats (s.param η n) (init (s.param η n) z)).2.2| ≤ R
    rw [initial_stats s η hn, abs_mul, abs_of_pos (scale_pos hn _)]
    refine (mul_le_of_le_one_left (abs_nonneg _) ?_).trans small.le
    have root : 1 ≤ √(n : ℝ) :=
      Real.one_le_sqrt.mpr (by exact_mod_cast Nat.one_le_iff_ne_zero.mpr hn)
    exact zpow_le_one_of_nonpos₀ root (of_decide_eq_true (Bool.and_eq_true_iff.mp hs).2)
  have le : |f F| ≤ M := bound ⟨_, abs_le.mp hF, rfl⟩
  rw [mem_ofPred_eq, scalar_output] at hz
  rw [mem_ofPred_eq]
  refine le_trans ?_ (abs_sub_abs_le_abs_sub _ _)
  exact le_sub_iff_add_le'.mpr ((add_le_add_left le 1).trans hz)

/-- If the steps stay bounded and neither `a₂` nor `r` survives in the limit, the hidden
features are frozen. Without bounded steps, `freezes` alone does not give this. -/
theorem ScalarSpec.frozen_of {s : ScalarSpec} (hs : s.boundedSteps = true)
    (hf : s.freezes = true) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) : s.FeaturesFrozen T η d := by
  simp [ScalarSpec.freezes] at hf
  have ha : (s.limitCoef η).a₂ = 0 := by simp [ScalarSpec.limitCoef, survives, hf.1.ne]
  have hr : (s.limitCoef η).r = 0 := by simp [ScalarSpec.limitCoef, survives, hf.2.ne]
  intro t δ hδ
  have lim := bounded_movement_limit hs η T (fun _ ↦ d) t hδ
  simp only [rkMovement_zero _ ha hr, sub_zero] at lim
  refine tendsto_of_subset lim (Eventually.of_forall fun n z hz ↦ ?_)
  simp only [mem_ofPred_eq, scalar_weights] at hz
  exact hz.trans (le_abs_self _)

/-- A real observable of the draws has at most one constant limit in probability. -/
theorem draw_limit_unique {X : (n : ℕ) → Net n → ℝ} {a b : ℝ}
    (ha : ∀ δ > (0 : ℝ), Tendsto (fun n ↦ (drawLaw n).real {z | δ ≤ |X n z - a|})
      atTop (𝓝 0))
    (hb : ∀ δ > (0 : ℝ), Tendsto (fun n ↦ (drawLaw n).real {z | δ ≤ |X n z - b|})
      atTop (𝓝 0)) : a = b := by
  by_contra ne
  have pos := half_pos (abs_pos.mpr (sub_ne_zero.mpr ne))
  refine rare_not_cover (ha _ pos) (hb _ pos) fun n z ↦ ?_
  simp only [mem_ofPred_eq]
  have tri := abs_sub_le a (X n z) b
  rw [abs_sub_comm a (X n z)] at tri
  by_contra! h
  linarith

/-- If the initial output vanishes in the limit, the features move at the first step exactly
when the limiting movement from `(1, 1, 0)` is not zero. -/
theorem ScalarSpec.features_move_iff {s : ScalarSpec} (hs : s.boundedSteps = true)
    (h0 : s.outputExponent < 0) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) :
    s.FeaturesMove T η d ↔ MuP.rkMovement (s.limitCoef η) T d (1, 1, 0) ≠ 0 := by
  let L := rkMovement (s.limitCoef η) T d (1, 1, 0)
  let X := fun (n : ℕ) (z : Net n) ↦ movement (s.weights T η d 0 z) (s.weights T η d 1 z)
  have lim (δ : ℝ) (hδ : 0 < δ) :
      Tendsto (fun n ↦ (drawLaw n).real {z | δ ≤ |X n z - L|}) atTop (𝓝 0) := by
    have h := continuous_rkMovement
      (continuous_coefAt s η (continuous_fst (X := ℝ) (Y := ℝ × ℝ × ℝ))) continuous_snd T d
    refine (width_limit hs η (h.sub (continuous_const (y := L))) ?_ hδ).congr' ?_
    · intro F
      simp [zero_pow (mt Int.natAbs_eq_zero.mp h0.ne), coefAt_zero, L]
    · filter_upwards [eventually_ne_atTop 0] with n hn
      simp only [X, scalar_weights, width_move hs η T (fun _ ↦ d) 0 hn, rkStatsTrain,
        Pi.sub_apply]
  constructor
  · rintro ⟨m, hm, moves⟩
    exact (draw_limit_unique (X := X) lim moves).trans_ne hm.ne'
  · intro ne
    have nonneg : 0 ≤ L := by
      have ha : 0 ≤ (s.limitCoef η).a₂ := by
        simp only [ScalarSpec.limitCoef, survives]
        split <;> positivity
      simp only [L, rkMovement, mul_zero, add_zero, mul_one]
      positivity
    exact ⟨L, lt_of_le_of_ne nonneg (Ne.symm ne), lim⟩

/-- With vanishing initial output and rational data, the rational limit decides whether
the first step moves the features. -/
theorem ScalarSpec.features_move_iff_rat {s : ScalarSpec} (hs : s.boundedSteps = true)
    (h0 : s.outputExponent < 0) (T : Tableau) (η x y : ℚ) :
    s.FeaturesMove T η (x, y) ↔ ratMovement (s.limitCoefRat η) T x y (1, 1, 0) ≠ 0 := by
  rw [ScalarSpec.features_move_iff hs h0]
  have cast := ratMovement_cast (s.limitCoefRat η) T x y (1, 1, 0)
  simp only [limitCoefRat_cast, Rat.cast_one, Rat.cast_zero] at cast
  rw [cast]
  exact_mod_cast Iff.rfl

/-- The general rational movement at maximal update is the recipe's first movement. -/
theorem ratMovement_mup (T : Tableau) (η x y : ℚ) :
    ratMovement ((spec .maximalUpdate).limitCoefRat η) T x y (1, 1, 0) =
      T.firstMovement η x y := by
  have e : ratUnitField ((spec .maximalUpdate).limitCoefRat η) x y (1, 1, 0) =
      firstField η x y := by
    funext m
    norm_num [ratUnitField, ratLift, spec, ScalarSpec.limitCoefRat, survivesRat, firstField]
  unfold ratMovement ratStep
  rw [e]
  norm_num [spec, ScalarSpec.limitCoefRat, survivesRat, Tableau.firstMovement, addQuad]

/-- Feature learning under any method: the hidden features move at the first step exactly
when the rational number `T.firstMovement` is not zero. -/
theorem mup_features_move_iff (T : Tableau) (η x y : ℚ) :
    (spec .maximalUpdate).FeaturesMove T η (x, y) ↔ T.firstMovement η x y ≠ 0 := by
  rw [← ratMovement_mup]
  exact ScalarSpec.features_move_iff_rat spec_mup_boundedSteps (by decide) T η x y

/-- For bounded steps with negative cross exponent, every repeated sample has a fixed
residual factor under any tableau. Only the two limiting kernel coefficients `k₂` and `k₁`
enter the factor, and either may be zero. This holds even when some features move or the
initial output remains random. -/
theorem ScalarSpec.residualFactor_of {s : ScalarSpec} (hs : s.boundedSteps = true)
    (hr : s.lrIn + s.lrOut + 2 * s.forward < 0) (T : Tableau) (η : ℝ) (d : ℝ × ℝ) :
    s.ResidualFactor T η d
      (T.stability (-(((s.limitCoef η).k₂ + (s.limitCoef η).k₁) * d.1 ^ 2))) := by
  let c := s.limitCoef η
  have ex := hs
  simp only [ScalarSpec.boundedSteps, ScalarSpec.stepExponents, List.all_cons,
    List.all_nil, Bool.and_eq_true, decide_eq_true_eq, and_true] at ex
  have zero : c.r = 0 := by simp [c, ScalarSpec.limitCoef, survives, hr.ne]
  -- A mean square can change only if its coefficient in the gain vanishes.
  have a : c.k₂ = 0 ∨ c.a₁ = 0 ∧ c.a₂ = 0 := by
    by_cases e : 2 * s.forward + 2 + s.lrOut = 0
    · have h : s.lrIn - 2 ≠ 0 := by omega
      have h' : 2 * (s.lrIn + s.forward + s.initStd) ≠ 0 := by omega
      right
      simp [c, ScalarSpec.limitCoef, survives, h, h']
    · left
      simp [c, ScalarSpec.limitCoef, survives, e]
  have b : c.k₁ = 0 ∨ c.b₁ = 0 ∧ c.b₂ = 0 := by
    by_cases e : 2 * s.forward + 2 * s.initStd + 2 + s.lrIn = 0
    · have h : s.lrOut - 2 - 2 * s.initStd ≠ 0 := by omega
      have h' : 2 * (s.lrOut + s.forward - s.initStd) ≠ 0 := by omega
      right
      simp [c, ScalarSpec.limitCoef, survives, h, h']
    · left
      simp [c, ScalarSpec.limitCoef, survives, e]
  intro t δ hδ
  refine (bounded_output_limit hs η T (fun _ ↦ d) t d.1 hδ).congr' ?_
  filter_upwards with n
  congr 1
  ext z
  have law := rkStatsTrain_residual (s.limitCoef η) zero a b T d t
    (out (s.param η n) (init (s.param η n) z) 1)
  simp only [mem_ofPred_eq, scalar_output, MuP.rkTrain]
  rw [out_eq _ (init _ z) d.1]
  rw [out_eq _ (init _ z) 1, one_mul] at law
  rw [← law, sub_sub_sub_cancel_right, out_eq _ (init _ z) 1, one_mul]

/-- Neural tangent has two equal kernel coefficients, each equal to the base rate. -/
theorem nt_residual_factor (T : Tableau) (η : ℝ) (d : ℝ × ℝ) :
    (spec .neuralTangent).ResidualFactor T η d (T.stability (-(2 * η * d.1 ^ 2))) := by
  simpa only [limitCoef_nt, ntpCoef, two_mul] using
    ScalarSpec.residualFactor_of spec_nt_boundedSteps (by decide) T η d

/-- Once the statistics fit the sample, a step leaves all three statistics unchanged. -/
private theorem rkStatsStep_of_fit (c : Coef) (T : Tableau) (d : ℝ × ℝ) (S : ℝ × ℝ × ℝ)
    (fit : d.1 * S.2.2 - d.2 = 0) : rkStatsStep c T d S = S := by
  have idLift : MuP.lift c (1, 0, 0, 1) S = S := by simp [MuP.lift]
  have rest : unitField c d S (1, 0, 0, 1) = 0 := by
    simp [unitField, idLift, fit]
  have step := step_eigen T (H := unitField c d S) (y := (1, 0, 0, 1)) (v := 0) (z := 0)
    (fun _ ↦ by simp [rest])
  simp only [smul_zero, add_zero] at step
  rw [rkStatsStep, step, idLift]

/-- With bounded steps and vanishing initial output, a fit after one limiting step gives
residual factor zero on the repeated sample. -/
theorem ScalarSpec.residualFactor_of_fit {s : ScalarSpec} (hs : s.boundedSteps = true)
    (h0 : s.outputExponent < 0) (T : Tableau) (η : ℝ) (d : ℝ × ℝ)
    (fit : d.1 * (rkStatsTrain (s.limitCoef η) T (fun _ ↦ d) 1 (1, 1, 0)).2.2 - d.2 = 0) :
    s.ResidualFactor T η d 0 := by
  have fitted (t : ℕ) :
      d.1 * (rkStatsTrain (s.limitCoef η) T (fun _ ↦ d) (t + 1) (1, 1, 0)).2.2 = d.2 := by
    induction t with
    | zero => exact sub_eq_zero.mp fit
    | succ t ih =>
      rw [rkStatsTrain, rkStatsStep_of_fit _ _ d _ (sub_eq_zero.mpr ih)]
      exact ih
  intro t δ hδ
  cases t with
  | zero => simp [not_le.mpr hδ]
  | succ t =>
    simpa only [scalar_output, zero_pow (Nat.succ_ne_zero t), zero_mul, sub_zero, fitted t]
      using bounded_output_deterministic hs h0 η T (fun _ ↦ d) (t + 1) d.1 hδ

/-- If the initial output vanishes in the limit, the residual has a deterministic limit at
every step. If those limits at steps zero, one and two are not in geometric progression, no
fixed factor describes the training. -/
theorem ScalarSpec.not_residualFactor {s : ScalarSpec} (hs : s.boundedSteps = true)
    (h0 : s.outputExponent < 0) (T : Tableau) (η : ℝ) (d : ℝ × ℝ)
    (hk : let r := fun t ↦ d.1 * (MuP.rkStatsTrain (s.limitCoef η) T (fun _ ↦ d) t
        (1, 1, 0)).2.2 - d.2
      r 0 * r 2 ≠ r 1 ^ 2) (κ : ℝ) :
    ¬ s.ResidualFactor T η d κ := by
  intro factor
  let r := fun t ↦ d.1 * (rkStatsTrain (s.limitCoef η) T (fun _ ↦ d) t (1, 1, 0)).2.2 - d.2
  have law (t : ℕ) : r t = κ ^ t * r 0 := by
    let X := fun (n : ℕ) (z : Net n) ↦
      (s.output T η d t d.1 z - d.2) - κ ^ t * (s.output T η d 0 d.1 z - d.2)
    apply sub_eq_zero.mp
    refine draw_limit_unique (X := X) ?_ (by simpa only [sub_zero, X] using factor t)
    intro δ hδ
    have h k := ((continuous_const (y := d.1)).mul
      (train_cont s η T (fun _ ↦ d) k).snd.snd).sub (continuous_const (y := d.2))
    have err := (h t).sub ((continuous_const (y := κ ^ t)).mul (h 0))
    refine (width_limit hs η (err.sub (continuous_const (y := r t - κ ^ t * r 0))) ?_
      hδ).congr' ?_
    · intro F
      simp only [Pi.sub_apply, Pi.mul_apply, zero_pow (mt Int.natAbs_eq_zero.mp h0.ne),
        zero_mul, coefAt_zero, r, sub_self]
    · filter_upwards [eventually_ne_atTop 0] with n hn
      simp only [Pi.sub_apply, Pi.mul_apply, X, scalar_output, width_output hs η T _ _ _ hn]
  apply hk
  change r 0 * r 2 = r 1 ^ 2
  rw [law 2, law 1]
  ring

/-- If the initial output grows with the width, the output explodes under every method, rate and
sample. The proof takes step zero and input one. -/
theorem ScalarSpec.explodes_of {s : ScalarSpec} (hs : 0 < s.outputExponent) (T : Tableau)
    (η : ℝ) (d : ℝ × ℝ) : s.Explodes T η d := by
  refine ⟨0, 1, fun M ↦ ?_⟩
  let κ := fun n ↦ (|M| + 1) / scale s.outputExponent n
  have small : Tendsto κ atTop (𝓝 0) := by
    have root := tendsto_one_div_atTop_nhds_zero_nat.sqrt
    have h := (root.pow (-s.outputExponent).natAbs).const_mul (|M| + 1)
    rw [Real.sqrt_zero, zero_pow (mt Int.natAbs_eq_zero.mp (neg_ne_zero.mpr hs.ne')),
      mul_zero] at h
    exact h.congr fun n ↦ by
      rw [inverse_power (neg_nonpos.mpr hs.le), scale, zpow_neg, ← div_eq_mul_inv]
      rfl
  have lim := (tendsto_const_div_nat 2 (1 / 2)).add (small.const_mul 2)
  rw [mul_zero, add_zero] at lim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds lim
    (Eventually.of_forall fun _ ↦ measureReal_nonneg) ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  have pos := scale_pos hn s.outputExponent
  have rare := cross_small hn 0 (show 0 < κ n from div_pos (by positivity) pos)
  have tail := (gram_tail hn (by norm_num : (0 : ℝ) < 1 / 2)).1
  refine le_trans (measureReal_mono ?_) ((measureReal_union_le _ _).trans (add_le_add tail rare))
  intro z hz
  apply or_iff_not_imp_left.mpr
  intro typical
  rw [mem_ofPred_eq, not_le] at typical
  rw [mem_ofPred_eq, scalar_output, MuP.rkTrain] at hz
  change |(stats (s.param η n) (init (s.param η n) z)).2.2| ≤ M at hz
  rw [initial_stats s η hn, abs_mul, abs_of_pos pos] at hz
  refine ⟨?_, by linarith [(abs_lt.mp typical).1]⟩
  rw [sub_zero, lt_div_iff₀ pos, mul_comm]
  exact hz.trans_lt (lt_add_of_le_of_pos (le_abs_self M) one_pos)

end JaxHPLean.FC
