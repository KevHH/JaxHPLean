/-
Copyright (c) 2026 The JaxHPLean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: The JaxHPLean contributors
-/
module

public import JaxHPLean.MuP.LinearNetwork.Limit
public import JaxHPLean.Foundations.Events

/-!
# Maximal update parametrization: the headline statements

The model is the one-hidden-layer linear network of `Model.lean`, of width `n`,
trained by online SGD on the squared loss from a Gaussian draw. This is the
motivating example of Yang and Hu, "Feature learning in infinite-width neural
networks" (Tensor Programs IV). Every statement is about the actual weights
`train p data t (init p z)` with `z` drawn from `drawLaw n`, and every limit is
a limit in probability as the width grows, at a fixed learning rate `η`.

* Under the maximal update parametrization `mup`, training has a deterministic
  infinite-width limit at every step, the hidden features move by a fixed
  amount, and wherever the limit of the Taylor remainder of a step is not zero,
  the remainder stays above a fixed fraction of the linear part. At the first step
  that limit is zero.
* Under the neural tangent parametrization `ntp`, the function follows kernel
  gradient descent with a fixed kernel, the hidden features do not move, and
  every step is linear in the limit.
* Under the standard parametrization `sp` with a width-independent nonzero learning
  rate and a nonzero training input, the output diverges after one step.

Nothing here is conditional on the draw and nothing is left open.
-/

@[expose] public section

noncomputable section
namespace JaxHPLean.MuP
open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

variable {n : ℕ}

/-- Shrinking the event keeps a vanishing probability. -/
theorem tendsto_of_subset {P Q : (n : ℕ) → Set (Net n)}
    (h : Tendsto (fun n ↦ (drawLaw n).real (Q n)) atTop (𝓝 0)) (sub : ∀ᶠ n in atTop, P n ⊆ Q n) :
    Tendsto (fun n ↦ (drawLaw n).real (P n)) atTop (𝓝 0) :=
  tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h
    (Eventually.of_forall fun _ ↦ measureReal_nonneg) (sub.mono fun _ s ↦ measureReal_mono s)

/-! ## Maximal update parametrization -/

/-- Under `mup` the seven coefficients do not depend on the width. -/
def mupCoef (η : ℝ) : Coef := ⟨η, η ^ 2, η, η ^ 2, η, η, η ^ 2⟩

theorem coef_mup (η : ℝ) (hn : n ≠ 0) : coef (mup η n) n = mupCoef η := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  simp only [coef, mup, mupCoef, Coef.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> field_simp

theorem mup_stats (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (z : Net n) (hn : n ≠ 0) :
    stats (mup η n) (train (mup η n) data t (init (mup η n) z)) =
      statsTrain (mupCoef η) data t (gram z) := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  have hs : (mup η n).std ≠ 0 := by simp [mup, hn]
  have gain : (mup η n).mult * (mup η n).std * n = 1 := by simp [mup, hn']
  rw [stats_train _ _ _ hn hs, coef_mup η hn, stats_init _ _ hn hs, gain, one_mul]

/-- The infinite-width limit of the statistics `(A, B, F)` after `t` steps:
the same recursion, started from `(1, 1, 0)`. -/
def mupLimit (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) : ℝ × ℝ × ℝ :=
  statsTrain (mupCoef η) data t (1, 1, 0)

/-- Any observable that is a continuous function of the statistics after `t`
steps converges in probability to its value on the limit. -/
theorem mup_limit (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) {H : ℝ × ℝ × ℝ → ℝ} (hH : Continuous H)
    {O : (n : ℕ) → Net n → ℝ}
    (eq : ∀ n ≠ 0, ∀ z : Net n,
      O n z = H (stats (mup η n) (train (mup η n) data t (init (mup η n) z))))
    {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z | δ ≤ |O n z - H (mupLimit η data t)|}) atTop (𝓝 0) := by
  have cont : Continuous fun S ↦ H (statsTrain (mupCoef η) data t S) :=
    hH.comp (continuous_statsTrain (c := fun _ ↦ mupCoef η)
      ⟨continuous_const, continuous_const, continuous_const, continuous_const, continuous_const,
        continuous_const, continuous_const⟩ continuous_id data t)
  refine (tendsto_gram cont.continuousAt hδ).congr' ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  simp only [eq n hn, mup_stats η data t _ hn, mupLimit]

/-- Stable initialization: the output vanishes and the hidden mean square is one. -/
theorem mup_stable_init (η : ℝ) (x : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z | δ ≤ |out (mup η n) (init (mup η n) z) x|})
      atTop (𝓝 0) ∧
    Tendsto (fun n ↦ (drawLaw n).real {z | δ ≤ |(stats (mup η n) (init (mup η n) z)).1 - 1|})
      atTop (𝓝 0) := by
  constructor
  · simpa [mupLimit, statsTrain] using mup_limit η (fun _ ↦ (0, 0)) 0 (H := fun S ↦ x * S.2.2)
      (by fun_prop) (O := fun n z ↦ out (mup η n) (init (mup η n) z) x)
      (fun n _ z ↦ out_eq _ _ _) hδ
  · simpa [mupLimit, statsTrain] using mup_limit η (fun _ ↦ (0, 0)) 0 (H := fun S ↦ S.1)
      (by fun_prop) (O := fun n z ↦ (stats (mup η n) (init (mup η n) z)).1) (fun n _ z ↦ rfl) hδ

/-- Training has an infinite-width limit: after any number of steps the output
at any input `x` converges to `x` times the third limit statistic. -/
theorem mup_training_limit (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |out (mup η n) (train (mup η n) data t (init (mup η n) z)) x -
        x * (mupLimit η data t).2.2|}) atTop (𝓝 0) :=
  mup_limit η data t (H := fun S ↦ x * S.2.2) (by fun_prop) (fun n _ z ↦ out_eq _ _ _) hδ

/-- Limit of the mean squared feature movement of step `t`. -/
def mupMovement (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) : ℝ :=
  let S := mupLimit η data t
  η ^ 2 * ((data t).1 * S.2.2 - (data t).2) ^ 2 * (data t).1 ^ 2 * S.2.1

/-- Limit of the linear part of step `t`, at input `x`. -/
def mupTangent (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ) : ℝ :=
  let S := mupLimit η data t
  Neg.neg (x * (data t).1 * ((data t).1 * S.2.2 - (data t).2) * (η * S.2.1 + η * S.1))

/-- Limit of the Taylor remainder of step `t`, at input `x`. -/
def mupRemainder (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ) : ℝ :=
  let S := mupLimit η data t
  η ^ 2 * ((data t).1 * S.2.2 - (data t).2) ^ 2 * (data t).1 ^ 2 * x * S.2.2

/-- Feature learning: the hidden features move by a deterministic amount at
every step. `mupMovement_zero` evaluates it at the first step. -/
theorem mup_feature_movement (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |movement (train (mup η n) data t (init (mup η n) z))
          (train (mup η n) data (t + 1) (init (mup η n) z)) - mupMovement η data t|})
      atTop (𝓝 0) := by
  refine mup_limit η data t
    (H := fun S ↦ η ^ 2 * ((data t).1 * S.2.2 - (data t).2) ^ 2 * (data t).1 ^ 2 * S.2.1)
    (by fun_prop) (fun n hn z ↦ ?_) hδ
  have hs : (mup η n).std ≠ 0 := by simp [mup, hn]
  rw [train, (step_observables (mup η n) (data t) _ 0 hn hs).1, coef_mup η hn]
  rfl

/-- At the first step the features move by `(η x y)²` in mean square. -/
theorem mupMovement_zero (η : ℝ) (data : ℕ → ℝ × ℝ) :
    mupMovement η data 0 = (η * (data 0).1 * (data 0).2) ^ 2 := by
  simp [mupMovement, mupLimit, statsTrain]; ring

/-- The linear part and the Taylor remainder of every step converge. -/
theorem mup_step_limit (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |tangent (mup η n) (train (mup η n) data t (init (mup η n) z))
          (train (mup η n) data (t + 1) (init (mup η n) z)) x - mupTangent η data t x|})
      atTop (𝓝 0) ∧
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |remainder (mup η n) (train (mup η n) data t (init (mup η n) z))
          (train (mup η n) data (t + 1) (init (mup η n) z)) x - mupRemainder η data t x|})
      atTop (𝓝 0) := by
  constructor
  · refine mup_limit η data t (H := fun S ↦
      -(x * (data t).1 * ((data t).1 * S.2.2 - (data t).2) * (η * S.2.1 + η * S.1)))
      (by fun_prop) (fun n hn z ↦ ?_) hδ
    have hs : (mup η n).std ≠ 0 := by simp [mup, hn]
    rw [train, (step_observables (mup η n) (data t) _ x hn hs).2.1, coef_mup η hn]
    rfl
  · refine mup_limit η data t (H := fun S ↦
      η ^ 2 * ((data t).1 * S.2.2 - (data t).2) ^ 2 * (data t).1 ^ 2 * x * S.2.2)
      (by fun_prop) (fun n hn z ↦ ?_) hδ
    have hs : (mup η n).std ≠ 0 := by simp [mup, hn]
    rw [train, (step_observables (mup η n) (data t) _ x hn hs).2.2, coef_mup η hn]
    rfl

/-- The first step is linear in the limit: input and output weights are
independent at initialization, so the bilinear term has mean zero. -/
theorem mupRemainder_zero (η : ℝ) (data : ℕ → ℝ × ℝ) (x : ℝ) : mupRemainder η data 0 x = 0 := by
  simp [mupRemainder, mupLimit, statsTrain]

/-- If `r` is near `R ≠ 0` and `τ` is near `T`, then `r` is not small against `τ`. -/
theorem not_small_of_near {R T r τ : ℝ} (hR : R ≠ 0) (hr : |r - R| < |R| / 4)
    (hτ : |τ - T| < 1 / 2) : ¬ |r| < |R| / (2 * (|T| + 1)) * |τ| := by
  have pos : 0 < |R| := abs_pos.mpr hR
  have big : 3 / 4 * |R| < |r| := by
    have := abs_sub_abs_le_abs_sub R r
    rw [abs_sub_comm] at this
    linarith
  have small : |τ| < |T| + 1 := by
    have := abs_sub_abs_le_abs_sub τ T
    linarith
  have bound : |R| / (2 * (|T| + 1)) * |τ| ≤ |R| / 2 := by
    rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num)]
    nlinarith [abs_nonneg τ, abs_nonneg T]
  linarith

/-- Not lazy. Whenever the limiting remainder of step `t` is nonzero, the
actual remainder stays above a fixed fraction of the actual linear part, with
probability tending to one. -/
theorem mup_not_lazy (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ)
    (nonzero : mupRemainder η data t x ≠ 0) :
    ∃ c > (0 : ℝ), Tendsto (fun n ↦ (drawLaw n).real {z |
      |remainder (mup η n) (train (mup η n) data t (init (mup η n) z))
          (train (mup η n) data (t + 1) (init (mup η n) z)) x| <
        c * |tangent (mup η n) (train (mup η n) data t (init (mup η n) z))
          (train (mup η n) data (t + 1) (init (mup η n) z)) x|}) atTop (𝓝 0) := by
  have hR : 0 < |mupRemainder η data t x| := abs_pos.mpr nonzero
  refine ⟨|mupRemainder η data t x| / (2 * (|mupTangent η data t x| + 1)), by positivity, ?_⟩
  have tan := (mup_step_limit η data t x (δ := 1 / 2) (by norm_num)).1
  have rem := (mup_step_limit η data t x (δ := |mupRemainder η data t x| / 4) (by positivity)).2
  refine tendsto_of_subset (rareUnion rem tan) (Eventually.of_forall fun n z hz ↦ ?_)
  by_contra miss
  simp only [mem_union, mem_ofPred_eq, not_or, not_le] at miss
  exact not_small_of_near nonzero miss.1 miss.2 hz

/-- The limit after one step on the sample `(1, y)`. -/
theorem mupLimit_one (η y : ℝ) :
    mupLimit η (fun _ ↦ (1, y)) 1 = (1 + η ^ 2 * y ^ 2, 1 + η ^ 2 * y ^ 2, 2 * η * y) := by
  simp [mupLimit, statsTrain, statsStep, mupCoef]; ring

/-- On a single repeated sample `(1, y)` with `y ≠ 0` the second step is not lazy, for
every learning rate except `0` and `1/2`. At `η = 1/2` the first step already fits
the sample in the limit, so the second step does not move. -/
theorem mup_second_step_not_lazy (η y : ℝ) (hη : η ≠ 0) (hy : y ≠ 0) (half : η ≠ 1 / 2) :
    ∃ c > (0 : ℝ), Tendsto (fun n ↦ (drawLaw n).real {z |
      |remainder (mup η n) (train (mup η n) (fun _ ↦ (1, y)) 1 (init (mup η n) z))
          (train (mup η n) (fun _ ↦ (1, y)) 2 (init (mup η n) z)) 1| <
        c * |tangent (mup η n) (train (mup η n) (fun _ ↦ (1, y)) 1 (init (mup η n) z))
          (train (mup η n) (fun _ ↦ (1, y)) 2 (init (mup η n) z)) 1|}) atTop (𝓝 0) := by
  apply mup_not_lazy η (fun _ ↦ (1, y)) 1 1
  have value : mupRemainder η (fun _ ↦ (1, y)) 1 1 = 2 * η ^ 3 * y ^ 3 * (2 * η - 1) ^ 2 := by
    simp only [mupRemainder, mupLimit_one]; ring
  rw [value]
  have : 2 * η - 1 ≠ 0 := fun h ↦ half (by linarith)
  positivity

/-! ## Neural tangent parametrization -/

/-- Under `ntp` the coefficients are polynomials in `ε = 1/n`. -/
def ntpCoef (η ε : ℝ) : Coef := ⟨η * ε, η ^ 2 * ε, η * ε, η ^ 2 * ε, η, η, η ^ 2 * ε⟩

theorem coef_ntp (η : ℝ) (hn : n ≠ 0) : coef (ntp η n) n = ntpCoef η (1 / n) := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn
  have root : (1 / √(n : ℝ)) ^ 2 = 1 / n := by
    rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg n), one_pow]
  simp only [coef, ntp, ntpCoef, Coef.mk.injEq]
  refine ⟨by ring, ?_, by ring, ?_, ?_, ?_, ?_⟩
  · rw [show (η * (1 / √(n : ℝ)) * 1) ^ 2 = η ^ 2 * (1 / √(n : ℝ)) ^ 2 by ring, root]
  · rw [show (η * (1 / √(n : ℝ)) / 1) ^ 2 = η ^ 2 * (1 / √(n : ℝ)) ^ 2 by ring, root]
  · rw [root]; field_simp
  · rw [root]; field_simp
  · rw [root]; ring

theorem ntp_stats (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (z : Net n) (hn : n ≠ 0) :
    stats (ntp η n) (train (ntp η n) data t (init (ntp η n) z)) =
      statsTrain (ntpCoef η (1 / n)) data t ((gram z).1, (gram z).2.1, √n * (gram z).2.2) := by
  have hs : (ntp η n).std ≠ 0 := by simp [ntp]
  have gain : (ntp η n).mult * (ntp η n).std * n = √n := by
    simp only [ntp, mul_one]
    rw [one_div, inv_mul_eq_div, Real.div_sqrt]
  rw [stats_train _ _ _ hn hs, coef_ntp η hn, stats_init _ _ hn hs, gain]

/-- The statistics after `t` steps as a function of `(A, B, F, ε)`. -/
def ntpStatsStep (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (q : ℝ × ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  statsTrain (ntpCoef η q.2.2.2) data t (q.1, q.2.1, q.2.2.1)

theorem continuous_ntpStatsStep (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) :
    Continuous (ntpStatsStep η data t) :=
  continuous_statsTrain (c := fun q : ℝ × ℝ × ℝ × ℝ ↦ ntpCoef η q.2.2.2)
    ⟨by simp only [ntpCoef]; fun_prop, by simp only [ntpCoef]; fun_prop,
      by simp only [ntpCoef]; fun_prop, by simp only [ntpCoef]; fun_prop, continuous_const,
      continuous_const, by simp only [ntpCoef]; fun_prop⟩ (by fun_prop) data t

/-- At `ε = 0` the two mean squares never move. -/
theorem ntpStatsStep_zero (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (F : ℝ) :
    (ntpStatsStep η data t (1, 1, F, 0)).1 = 1 ∧ (ntpStatsStep η data t (1, 1, F, 0)).2.1 = 1 := by
  induction t with
  | zero => exact ⟨rfl, rfl⟩
  | succ t ih =>
    simp only [ntpStatsStep, statsTrain, ntpCoef, mul_zero] at ih ⊢
    simp [statsStep, ih.1, ih.2]

/-- Any continuous observable that vanishes when the mean squares are one and
`1/n` is zero tends to zero in probability. -/
theorem tendsto_zero_of_gram_tight {H : ℝ × ℝ × ℝ × ℝ → ℝ} (hH : Continuous H)
    (zero : ∀ F, H (1, 1, F, 0) = 0)
    {O : (n : ℕ) → Net n → ℝ}
    (eq : ∀ n ≠ 0, ∀ z : Net n,
      O n z = H ((gram z).1, (gram z).2.1, √n * (gram z).2.2, 1 / (n : ℝ)))
    {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z | δ ≤ |O n z|}) atTop (𝓝 0) := by
  refine (tendsto_zero_of_tight hH zero hδ).congr' ?_
  filter_upwards [eventually_ne_atTop 0] with n hn
  simp only [eq n hn]

/-- Stable initialization: the output at input one is bounded in probability,
uniformly in the width. It does not vanish. -/
theorem ntp_init_bounded (η : ℝ) (hn : n ≠ 0) {R : ℝ} (hR : 0 < R) :
    (drawLaw n).real {z | R ≤ |out (ntp η n) (init (ntp η n) z) 1|} ≤ 1 / R ^ 2 := by
  have e (z : Net n) : out (ntp η n) (init (ntp η n) z) 1 = √n * (gram z).2.2 := by
    have h : stats (ntp η n) (init (ntp η n) z) =
        ((gram z).1, (gram z).2.1, √n * (gram z).2.2) := ntp_stats η (fun _ ↦ (0, 0)) 0 z hn
    rw [out_eq, one_mul, h]
  simpa only [e] using cross_tail hn hR

/-- Kernel regime: each step changes the output at `x` as gradient descent on
a linear model with the fixed kernel `2 x x'` would, up to an error that
vanishes in probability. -/
theorem ntp_kernel_regime (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ |out (ntp η n) (train (ntp η n) data (t + 1) (init (ntp η n) z)) x -
        (out (ntp η n) (train (ntp η n) data t (init (ntp η n) z)) x -
          η * (2 * x * (data t).1) *
            (out (ntp η n) (train (ntp η n) data t (init (ntp η n) z)) (data t).1 - (data t).2))|})
      atTop (𝓝 0) := by
  let H : ℝ × ℝ × ℝ × ℝ → ℝ := fun q ↦
    x * (ntpStatsStep η data (t + 1) q).2.2 - (x * (ntpStatsStep η data t q).2.2 -
      η * (2 * x * (data t).1) * ((data t).1 * (ntpStatsStep η data t q).2.2 - (data t).2))
  have hH : Continuous H :=
    Continuous.comp (g := fun p : (ℝ × ℝ × ℝ) × (ℝ × ℝ × ℝ) ↦
      x * p.1.2.2 - (x * p.2.2.2 - η * (2 * x * (data t).1) * ((data t).1 * p.2.2.2 - (data t).2)))
      (by fun_prop)
      ((continuous_ntpStatsStep η data (t + 1)).prodMk (continuous_ntpStatsStep η data t))
  refine tendsto_zero_of_gram_tight hH (fun F ↦ ?_) (fun n hn z ↦ ?_) hδ
  · obtain ⟨hA, hB⟩ := ntpStatsStep_zero η data t F
    have next : (ntpStatsStep η data (t + 1) (1, 1, F, 0)).2.2 =
        (ntpStatsStep η data t (1, 1, F, 0)).2.2 -
          ((data t).1 * (ntpStatsStep η data t (1, 1, F, 0)).2.2 -
          (data t).2) * (data t).1 * (η * 1 + η * 1) := by
      simp only [ntpStatsStep, statsTrain, ntpCoef, mul_zero] at hA hB ⊢
      simp only [statsStep, hA, hB]
      ring
    simp only [H, next]
    ring
  · simp only [out_eq, ntp_stats η data _ z hn, H, ntpStatsStep]

/-- Frozen features: the mean squared feature movement of every step tends to zero. -/
theorem ntp_features_frozen (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ ≤ movement (train (ntp η n) data t (init (ntp η n) z))
        (train (ntp η n) data (t + 1) (init (ntp η n) z))}) atTop (𝓝 0) := by
  let H : ℝ × ℝ × ℝ × ℝ → ℝ := fun q ↦
    η ^ 2 * q.2.2.2 * ((data t).1 * (ntpStatsStep η data t q).2.2 - (data t).2) ^ 2 *
      (data t).1 ^ 2 * (ntpStatsStep η data t q).2.1
  have hH : Continuous H :=
    Continuous.comp (g := fun p : (ℝ × ℝ × ℝ × ℝ) × (ℝ × ℝ × ℝ) ↦
      η ^ 2 * p.1.2.2.2 * ((data t).1 * p.2.2.2 - (data t).2) ^ 2 * (data t).1 ^ 2 * p.2.2.1)
      (by fun_prop) (continuous_id.prodMk (continuous_ntpStatsStep η data t))
  have lim := tendsto_zero_of_gram_tight hH (fun F ↦ by simp [H])
    (O := fun n z ↦ movement (train (ntp η n) data t (init (ntp η n) z))
      (train (ntp η n) data (t + 1) (init (ntp η n) z))) (fun n hn z ↦ ?_) hδ
  · refine tendsto_of_subset lim (Eventually.of_forall fun n z hz ↦ ?_)
    simp only [mem_ofPred_eq] at hz ⊢
    exact hz.trans (le_abs_self _)
  · have hs : (ntp η n).std ≠ 0 := by simp [ntp]
    change movement _ (step (ntp η n) (data t) (train (ntp η n) data t (init (ntp η n) z))) = _
    rw [(step_observables (ntp η n) (data t) _ 0 hn hs).1, coef_ntp η hn,
      ntp_stats η data t z hn]
    simp only [H, ntpStatsStep, ntpCoef]

/-- Lazy: at every step the Taylor remainder is eventually below any fixed
fraction `δ` of the linear part. -/
theorem ntp_lazy (η : ℝ) (data : ℕ → ℝ × ℝ) (t : ℕ) (x : ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n ↦ (drawLaw n).real {z |
      δ * |tangent (ntp η n) (train (ntp η n) data t (init (ntp η n) z))
          (train (ntp η n) data (t + 1) (init (ntp η n) z)) x| <
        |remainder (ntp η n) (train (ntp η n) data t (init (ntp η n) z))
          (train (ntp η n) data (t + 1) (init (ntp η n) z)) x|}) atTop (𝓝 0) := by
  -- the two mean squares stay near one
  let H₁ : ℝ × ℝ × ℝ × ℝ → ℝ := fun q ↦
    (ntpStatsStep η data t q).1 + (ntpStatsStep η data t q).2.1 - 2
  have hH₁ : Continuous H₁ :=
    Continuous.comp (g := fun p : ℝ × ℝ × ℝ ↦ p.1 + p.2.1 - 2) (by fun_prop)
      (continuous_ntpStatsStep η data t)
  have lim₁ := tendsto_zero_of_gram_tight hH₁
    (fun F ↦ by obtain ⟨hA, hB⟩ := ntpStatsStep_zero η data t F; simp only [H₁, hA, hB]; norm_num)
    (O := fun n z ↦ H₁ ((gram z).1, (gram z).2.1, √n * (gram z).2.2, 1 / (n : ℝ)))
    (fun _ _ _ ↦ rfl) (δ := 1) one_pos
  -- the remainder carries one more factor `1/n` than the linear part
  let H₂ : ℝ × ℝ × ℝ × ℝ → ℝ := fun q ↦
    η * q.2.2.2 * ((data t).1 * (ntpStatsStep η data t q).2.2 - (data t).2) * (data t).1 *
      (ntpStatsStep η data t q).2.2
  have hH₂ : Continuous H₂ :=
    Continuous.comp (g := fun p : (ℝ × ℝ × ℝ × ℝ) × (ℝ × ℝ × ℝ) ↦
      η * p.1.2.2.2 * ((data t).1 * p.2.2.2 - (data t).2) * (data t).1 * p.2.2.2)
      (by fun_prop) (continuous_id.prodMk (continuous_ntpStatsStep η data t))
  have lim₂ := tendsto_zero_of_gram_tight hH₂ (fun F ↦ by simp [H₂])
    (O := fun n z ↦ H₂ ((gram z).1, (gram z).2.1, √n * (gram z).2.2, 1 / (n : ℝ)))
    (fun _ _ _ ↦ rfl) hδ
  refine tendsto_of_subset (rareUnion lim₁ lim₂) ?_
  filter_upwards [eventually_ne_atTop 0] with n hn z hz
  have hs : (ntp η n).std ≠ 0 := by simp [ntp]
  obtain ⟨-, tan, rem⟩ := step_observables (ntp η n) (data t)
    (train (ntp η n) data t (init (ntp η n) z)) x hn hs
  simp only [mem_ofPred_eq, mem_union] at hz ⊢
  rw [train, tan, rem, coef_ntp η hn, ntp_stats η data t z hn] at hz
  set q : ℝ × ℝ × ℝ × ℝ := ((gram z).1, (gram z).2.1, √n * (gram z).2.2, 1 / (n : ℝ))
  set S := ntpStatsStep η data t q
  set χ := (data t).1 * S.2.2 - (data t).2
  by_contra miss
  simp only [not_or, not_le] at miss
  obtain ⟨m₁, m₂⟩ := miss
  have meanSquares : 1 < |S.2.1 + S.1| := by
    have h := abs_lt.mp m₁
    simp only [H₁] at h
    change -1 < S.1 + S.2.1 - 2 ∧ S.1 + S.2.1 - 2 < 1 at h
    rw [abs_of_pos (by linarith)]
    linarith
  have factor : |η ^ 2 * (1 / (n : ℝ)) * χ ^ 2 * (data t).1 ^ 2 * x * S.2.2| =
      |x * (data t).1 * χ * η| * |H₂ q| := by
    rw [← abs_mul]; congr 1; simp only [H₂, q, S, χ]; ring
  have linear : |-(x * (data t).1 * χ * (η * S.2.1 + η * S.1))| =
      |x * (data t).1 * χ * η| * |S.2.1 + S.1| := by
    rw [abs_neg, ← abs_mul]; congr 1; ring
  change δ * |-(x * (data t).1 * χ * (η * S.2.1 + η * S.1))| <
    |η ^ 2 * (1 / (n : ℝ)) * χ ^ 2 * (data t).1 ^ 2 * x * S.2.2| at hz
  rw [factor, linear] at hz
  have gap : 0 ≤ δ * |S.2.1 + S.1| - |H₂ q| := by
    have := lt_mul_of_one_lt_right hδ meanSquares
    linarith
  have := mul_nonneg (abs_nonneg (x * (data t).1 * χ * η)) gap
  linarith

/-! ## Standard parametrization -/

/-- The output after one step, in the statistics of the draw. The hidden
mean square `A` enters the update with a factor `n`. -/
theorem sp_first_step (η : ℝ) (d : ℝ × ℝ) (x : ℝ) (z : Net n) (hn : n ≠ 0) :
    out (sp η n) (step (sp η n) d (init (sp η n) z)) x =
      x * (√n * (gram z).2.2 -
        (d.1 * (√n * (gram z).2.2) - d.2) * d.1 * (η * (gram z).2.1 + η * n * (gram z).1) +
        η ^ 2 * (d.1 * (√n * (gram z).2.2) - d.2) ^ 2 * d.1 ^ 2 * (√n * (gram z).2.2)) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have root : (1 / √(n : ℝ)) ^ 2 = 1 / n := by rw [div_pow, Real.sq_sqrt hn'.le, one_pow]
  have hs : (sp η n).std ≠ 0 := by simp [sp, hn'.ne']
  have gain : (sp η n).mult * (sp η n).std * n = √n := by
    simp only [sp, one_mul]
    rw [one_div, inv_mul_eq_div, Real.div_sqrt]
  rw [out_eq, stats_step _ _ _ hn hs, stats_init _ _ hn hs, gain]
  simp only [statsStep, coef, sp, root]
  field_simp

/-- A deterministic escape estimate. When the two mean squares are typical, the
initial output `F` is at most `R` and the initial residual is at least `κ`,
the output after one step exceeds `M` once the width `N` is large. -/
theorem sp_escape {η d₁ d₂ x A B F κ R M N : ℝ} (hη : η ≠ 0) (hd : d₁ ≠ 0) (hx : x ≠ 0)
    (hA : |A - 1| < 1 / 2) (hB : |B - 1| < 1 / 2) (hF : |F| < R) (hκ : 0 < κ)
    (hχ : κ ≤ |d₁ * F - d₂|)
    (hN : (|M| / |x| + R + 3 / 2 * |η| * (|d₁| * R + |d₂|) * |d₁| +
      η ^ 2 * (|d₁| * R + |d₂|) ^ 2 * d₁ ^ 2 * R) * 2 / (|η| * κ * |d₁|) < N) :
    M < |x * (F - (d₁ * F - d₂) * d₁ * (η * B + η * N * A) +
      η ^ 2 * (d₁ * F - d₂) ^ 2 * d₁ ^ 2 * F)| := by
  have a := abs_pos.mpr hη
  have b := abs_pos.mpr hd
  have xx := abs_pos.mpr hx
  obtain ⟨A1, -⟩ := abs_lt.mp hA
  obtain ⟨B1, B2⟩ := abs_lt.mp hB
  have hR : 0 < R := (abs_nonneg F).trans_lt hF
  generalize hχdef : d₁ * F - d₂ = χ at hχ ⊢
  generalize hXdef : |d₁| * R + |d₂| = X at hN
  have χX : |χ| ≤ X := by
    have := mul_le_mul_of_nonneg_left hF.le b.le
    calc |χ| ≤ |d₁ * F| + |d₂| := by rw [← hχdef]; exact abs_sub _ _
      _ = |d₁| * |F| + |d₂| := by rw [abs_mul]
      _ ≤ X := by linarith
  have Xnn : 0 ≤ X := (abs_nonneg χ).trans χX
  have χsq : χ ^ 2 ≤ X ^ 2 := by
    rw [← sq_abs χ]; exact pow_le_pow_left₀ (abs_nonneg χ) χX 2
  have tail : 0 ≤ R + 3 / 2 * |η| * X * |d₁| + η ^ 2 * X ^ 2 * d₁ ^ 2 * R := by positivity
  have hN' : |M| / |x| + (R + 3 / 2 * |η| * X * |d₁| + η ^ 2 * X ^ 2 * d₁ ^ 2 * R) <
      |η| * κ * |d₁| * N / 2 := by
    rw [div_lt_iff₀ (by positivity)] at hN
    linarith
  have Npos : 0 < N := by
    have : 0 ≤ |M| / |x| := by positivity
    have : 0 < |η| * κ * |d₁| * N := by linarith
    exact (pos_iff_pos_of_mul_pos this).mp (by positivity)
  have split : F - χ * d₁ * (η * B + η * N * A) + η ^ 2 * χ ^ 2 * d₁ ^ 2 * F =
      (F - χ * d₁ * (η * B) + η ^ 2 * χ ^ 2 * d₁ ^ 2 * F) - χ * d₁ * (η * N * A) := by ring
  have main : |η| * κ * |d₁| * N / 2 ≤ |χ * d₁ * (η * N * A)| := by
    have e : |χ * d₁ * (η * N * A)| = |χ| * (|d₁| * |η| * N) * A := by
      rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_pos Npos, abs_of_pos (by linarith : 0 < A)]
      ring
    have h₁ : κ * (|d₁| * |η| * N) ≤ |χ| * (|d₁| * |η| * N) :=
      mul_le_mul_of_nonneg_right hχ (by positivity)
    have h₂ : |χ| * (|d₁| * |η| * N) * (1 / 2) ≤ |χ| * (|d₁| * |η| * N) * A :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    rw [e]; linarith
  have rest : |F - χ * d₁ * (η * B) + η ^ 2 * χ ^ 2 * d₁ ^ 2 * F| ≤
      R + 3 / 2 * |η| * X * |d₁| + η ^ 2 * X ^ 2 * d₁ ^ 2 * R := by
    have t₁ : |χ * d₁ * (η * B)| ≤ 3 / 2 * |η| * X * |d₁| := by
      have e : |χ * d₁ * (η * B)| = |χ| * |d₁| * (|η| * B) := by
        rw [abs_mul, abs_mul, abs_mul, abs_of_pos (by linarith : 0 < B)]
      have := mul_le_mul (mul_le_mul_of_nonneg_right χX b.le)
        (mul_le_mul_of_nonneg_left (by linarith : B ≤ 3 / 2) a.le) (by nlinarith) (by positivity)
      rw [e]; linarith
    have t₂ : |η ^ 2 * χ ^ 2 * d₁ ^ 2 * F| ≤ η ^ 2 * X ^ 2 * d₁ ^ 2 * R := by
      have e : |η ^ 2 * χ ^ 2 * d₁ ^ 2 * F| = η ^ 2 * χ ^ 2 * d₁ ^ 2 * |F| := by
        rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℝ) ≤ η ^ 2 * χ ^ 2 * d₁ ^ 2)]
      rw [e]
      exact mul_le_mul (mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left χsq (sq_nonneg η)) (sq_nonneg d₁)) hF.le (abs_nonneg F)
        (by positivity)
    calc |F - χ * d₁ * (η * B) + η ^ 2 * χ ^ 2 * d₁ ^ 2 * F|
        ≤ |F - χ * d₁ * (η * B)| + |η ^ 2 * χ ^ 2 * d₁ ^ 2 * F| := abs_add_le _ _
      _ ≤ |F| + |χ * d₁ * (η * B)| + |η ^ 2 * χ ^ 2 * d₁ ^ 2 * F| :=
        add_le_add (abs_sub _ _) le_rfl
      _ ≤ R + 3 / 2 * |η| * X * |d₁| + η ^ 2 * X ^ 2 * d₁ ^ 2 * R := by linarith
  have gap : |M| / |x| < |F - χ * d₁ * (η * B + η * N * A) + η ^ 2 * χ ^ 2 * d₁ ^ 2 * F| := by
    rw [split]
    have := abs_sub_abs_le_abs_sub (χ * d₁ * (η * N * A))
      (F - χ * d₁ * (η * B) + η ^ 2 * χ ^ 2 * d₁ ^ 2 * F)
    rw [abs_sub_comm] at this
    linarith
  rw [abs_mul]
  calc M ≤ |M| := le_abs_self M
    _ = |x| * (|M| / |x|) := by field_simp
    _ < |x| * |F - χ * d₁ * (η * B + η * N * A) + η ^ 2 * χ ^ 2 * d₁ ^ 2 * F| :=
      mul_lt_mul_of_pos_left gap xx

/-- Unstable: with a nonzero learning rate that does not shrink with the width and a
sample whose input is not zero, the output at every nonzero input `x` after one step
exceeds every bound `M`, with probability tending to one. -/
theorem sp_unstable (η : ℝ) (d : ℝ × ℝ) (x : ℝ) (hη : η ≠ 0) (hd : d.1 ≠ 0) (hx : x ≠ 0) (M : ℝ) :
    Tendsto (fun n ↦ (drawLaw n).real
      {z | |out (sp η n) (step (sp η n) d (init (sp η n) z)) x| ≤ M}) atTop (𝓝 0) := by
  refine tendsto_order.2 ⟨fun a ha ↦ Eventually.of_forall fun _ ↦ ha.trans_le measureReal_nonneg,
    fun ρ hρ ↦ ?_⟩
  obtain ⟨R, hR1, tailR⟩ := exists_bound (show 0 < ρ / 4 by positivity)
  have hR : 0 < R := zero_lt_one.trans_le hR1
  have b := abs_pos.mpr hd
  obtain ⟨κ, hκdef⟩ : ∃ κ : ℝ, κ = ρ * |d.1| / 8 := ⟨_, rfl⟩
  have hκ : 0 < κ := by rw [hκdef]; positivity
  have large : ∀ᶠ n : ℕ in atTop,
      (|M| / |x| + R + 3 / 2 * |η| * (|d.1| * R + |d.2|) * |d.1| +
        η ^ 2 * (|d.1| * R + |d.2|) ^ 2 * d.1 ^ 2 * R) * 2 / (|η| * κ * |d.1|) < (n : ℝ) :=
    tendsto_natCast_atTop_atTop.eventually_gt_atTop _
  have rare : ∀ᶠ n : ℕ in atTop, 4 / ((n : ℝ) * (1 / 2) ^ 2) < ρ / 4 :=
    (tendsto_const_div_nat 4 (1 / 2)).eventually (gt_mem_nhds (by positivity))
  filter_upwards [eventually_ne_atTop 0, large, rare] with n hn hlarge hrare
  obtain ⟨tA, tB, -⟩ := gram_tail hn (δ := 1 / 2) (by norm_num)
  have tF := cross_tail hn hR
  have tχ := cross_small hn (d.2 / d.1) (κ := κ / |d.1|) (by positivity)
  have sub : {z : Net n | |out (sp η n) (step (sp η n) d (init (sp η n) z)) x| ≤ M} ⊆
      (({z | 1 / 2 ≤ |(gram z).1 - 1|} ∪ {z | 1 / 2 ≤ |(gram z).2.1 - 1|}) ∪
        {z | R ≤ |√n * (gram z).2.2|}) ∪
        {z | |√n * (gram z).2.2 - d.2 / d.1| < κ / |d.1| ∧ 1 / 2 ≤ (gram z).1} := by
    intro z hz
    by_contra miss
    simp only [mem_union, mem_ofPred_eq, not_or, not_le, not_and] at miss
    obtain ⟨⟨⟨mA, mB⟩, mF⟩, mχ⟩ := miss
    have Ahalf : 1 / 2 ≤ (gram z).1 := by have := abs_lt.mp mA; linarith
    have far : κ / |d.1| ≤ |√n * (gram z).2.2 - d.2 / d.1| := 
      le_of_not_gt fun h ↦ absurd Ahalf (not_le.mpr (mχ h))
    have hχ : κ ≤ |d.1 * (√n * (gram z).2.2) - d.2| := by
      have e : d.1 * (√n * (gram z).2.2) - d.2 = d.1 * (√n * (gram z).2.2 - d.2 / d.1) := by
        field_simp
      rw [e, abs_mul]
      rw [div_le_iff₀ b] at far
      linarith
    have esc := sp_escape (M := M) hη hd hx mA mB mF hκ hχ hlarge
    rw [mem_ofPred_eq, sp_first_step η d x z hn] at hz
    exact absurd hz (not_le.mpr esc)
  have last : 2 * (κ / |d.1|) = ρ / 4 := by rw [hκdef]; field_simp; ring
  refine lt_of_le_of_lt (measureReal_mono sub) ?_
  calc
    _ ≤ 2 / ((n : ℝ) * (1 / 2) ^ 2) + 2 / ((n : ℝ) * (1 / 2) ^ 2) + 1 / R ^ 2 +
          2 * (κ / |d.1|) :=
        (measureReal_union_le _ _).trans (add_le_add ((measureReal_union_le _ _).trans
          (add_le_add ((measureReal_union_le _ _).trans (add_le_add tA tB)) tF)) tχ)
    _ = 4 / ((n : ℝ) * (1 / 2) ^ 2) + 1 / R ^ 2 + ρ / 4 := by rw [last]; ring
    _ < ρ := by linarith

end JaxHPLean.MuP
